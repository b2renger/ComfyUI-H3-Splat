#!/usr/bin/env python3
"""Upgraded Gaussian Splat trainer (gsplat 1.5.3) supporting MCMC 3DGS, 2DGS, and AbsGrad Default.

Usage (inside comfyui-container3 with ComfyUI-H3-Splat/lib on PYTHONPATH):
  python train_gsplat_v2.py <data_dir> <out_dir>

Key improvements over v1:
  - 3D Statistical Outlier Removal (SOR) on initial VGGT point cloud (kills silhouette halo seeds)
  - Strategy options: STRAT=mcmc (default) | 2dgs | default (with absgrad + revised_opacity)
  - Mip-Splatting anti-aliased rasterization (rasterize_mode="antialiased")
  - Low SH degree (default SH=1) + L2 regularization on shN -> prevents mottled view-dependent blotches
  - Direct silhouette/alpha L1 supervision + opacity & scale regularization -> kills floaters/fog
  - Pose optimization warmup + LR decay + SAVES poses_refined.json & cams_refined_w2c.npy
  - Post-train floater pruning + upright-aligned splat_upright.ply export
"""
import json, math, os, struct, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import gsplat
from gsplat.strategy import DefaultStrategy, MCMCStrategy

data, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
E = os.environ.get

STRAT = E("STRAT", "mcmc").lower()         # mcmc | 2dgs | default
STEPS = int(E("STEPS", "20000"))
SH = int(E("SH", "1"))
BGMODE = E("BG", "random")                 # random | grey | white
ALL = E("ALL", "0") == "1"
POSEOPT = E("POSEOPT", "1") == "1"
POSE_START = int(E("POSE_START", "500"))
POSE_LR = float(E("POSE_LR", "1e-4"))
CAP_MAX = int(E("CAP_MAX", "350000"))
NOISE_LR = float(E("NOISE_LR", "5e5"))
GROW = float(E("GROW", "0.0004"))          # for default/2dgs with absgrad
ALPHA_W = float(E("ALPHA_W", "0.15"))
OPAC_REG = float(E("OPAC_REG", "0.01" if STRAT == "mcmc" else "0.002"))
SCALE_REG = float(E("SCALE_REG", "0.01" if STRAT == "mcmc" else "0.005"))
SH_REG = float(E("SH_REG", "0.002"))
ANISO_W = float(E("ANISO_W", "0.005"))     # penalize extreme needle/pancake aspect ratios
NORMAL_W = float(E("NORMAL_W", "0.05"))    # 2DGS normal consistency
DIST_W = float(E("DIST_W", "0.01"))        # 2DGS depth distortion
SOR = E("SOR", "1") == "1"
INIT_PLY = E("INIT_PLY", "")
FT_GROW = E("FT_GROW", "")
USE_MASK = E("NOMASK", "0") != "1"
TAKE_PATH = E("TAKE_VIDEO", "")
MATTE_PATH = E("MATTE_VIDEO", "")
PRUNE_OPA = float(E("PRUNE_OPA", "0.01"))
PRUNE_SCALE_MAX = float(E("PRUNE_SCALE_MAX", "0.15"))  # relative to scene_scale

dev = "cuda"
torch.manual_seed(0)
np.random.seed(0)
log = open(os.path.join(out, "train_log.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def rodrigues(a):
    th = a.norm() + 1e-12
    k = a / th
    z = torch.zeros((), device=a.device)
    Kx = torch.stack([
        torch.stack([z, -k[2], k[1]]),
        torch.stack([k[2], z, -k[0]]),
        torch.stack([-k[1], k[0], z]),
    ])
    return torch.eye(3, device=a.device) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


def slerp_pose(Va, Vb, t):
    if t == 0:
        return Va
    Ra, Rb = Va[:3, :3], Vb[:3, :3]
    ca, cb = -Ra.T @ Va[:3, 3], -Rb.T @ Vb[:3, 3]
    Rrel = Rb @ Ra.T
    ang = torch.arccos(((torch.trace(Rrel) - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7))
    if float(ang) < 1e-6:
        R = Ra
    else:
        axis = torch.stack([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]]) / (2 * torch.sin(ang))
        R = rodrigues(axis * ang * t) @ Ra
    c = ca * (1 - t) + cb * t
    M = torch.eye(4, device=Va.device)
    M = torch.cat([torch.cat([R, (-R @ c)[:, None]], 1), M[3:]], 0)
    return M


def read_video(path, w, h, gray=False):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "gray" if gray else "rgb24", "-"],
        capture_output=True, check=True
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w) if gray else np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def knn_dist(x, k=3, chunk=4096):
    d = []
    for i in range(0, len(x), chunk):
        d.append(torch.cdist(x[i:i + chunk], x).topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(d)


def sor_filter(pts, rgb, k=8, mad_mult=2.5):
    """Remove statistical 3D outlier points (silhouette depth-edge halos)."""
    d = knn_dist(pts, k=k)
    med = d.median()
    mad = (d - med).abs().median().clamp_min(1e-6)
    keep = d <= med + mad_mult * 1.4826 * mad
    # Also drop extreme radial outliers from robust median center
    c_med = pts[keep].median(dim=0).values
    rad = (pts - c_med).norm(dim=1)
    r_med = rad[keep].median()
    r_mad = (rad[keep] - r_med).abs().median().clamp_min(1e-6)
    keep &= rad <= r_med + 4.0 * 1.4826 * r_mad
    return pts[keep], rgb[keep], int(keep.sum()), len(pts)


# ---------------- Load Data ----------------
poses_file = os.path.join(data, "poses_refined.json") if os.path.exists(os.path.join(data, "poses_refined.json")) else os.path.join(data, "poses.json")
P = json.load(open(poses_file))
W, H, keys = P["W"], P["H"], P["frames"]
key_idx = [int(n.split("_")[1].split(".")[0]) for n in keys]
STEP_SRC = key_idx[1] - key_idx[0] if len(key_idx) > 1 else 1
K = torch.tensor([[P["fx"], 0, W / 2], [0, P["fy"], H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
Vk = torch.eye(4).repeat(len(keys), 1, 1)
Vk[:, :3, :] = torch.tensor(np.array(P["extrinsics_w2c"]), dtype=torch.float32)
Vk = Vk.to(dev)

parent_dir = os.path.dirname(os.path.abspath(data))
take_vid = TAKE_PATH or os.path.join(parent_dir, "take.mp4")
matte_vid = MATTE_PATH or os.path.join(parent_dir, "matte.mp4")
take_frames = read_video(take_vid, W, H, gray=False)
matte_frames = read_video(matte_vid, W, H, gray=True)
NF = len(take_frames)
assert len(matte_frames) >= NF, f"matte has {len(matte_frames)} < take {NF}"
matte_frames = matte_frames[:NF]

CAMS = None
if os.path.exists(os.path.join(data, "cams_w2c.npy")):
    CAMS = torch.from_numpy(np.load(os.path.join(data, "cams_w2c.npy"))).to(dev)
    assert len(CAMS) == NF, f"cams_w2c.npy has {len(CAMS)} != {NF}"


def base_pose(f):
    if CAMS is not None:
        return CAMS[f]
    # Find nearest key frame <= f within same ring (assume ring size 243 if multiple takes)
    pos = np.searchsorted(key_idx, f, side="right") - 1
    pos = max(0, min(pos, len(keys) - 1))
    if key_idx[pos] == f:
        return Vk[pos]
    nxt = min(pos + 1, len(keys) - 1)
    gap = key_idx[nxt] - key_idx[pos]
    if gap <= 0 or gap > STEP_SRC * 2:
        return Vk[pos]
    t = (f - key_idx[pos]) / gap
    return slerp_pose(Vk[pos], Vk[nxt], t)


HELD = [f for f in range(NF) if f % 12 == 1 and f < key_idx[-1]]
TRAIN = [f for f in range(NF) if (ALL or f in key_idx) and f not in HELD and (CAMS is not None or f <= key_idx[-1] + (STEP_SRC - 1 if ALL else 0))]
with torch.no_grad():
    Vt = torch.stack([base_pose(f) for f in TRAIN])

imgs = torch.from_numpy(take_frames[TRAIN].copy()).to(dev)
msk = torch.from_numpy(matte_frames[TRAIN].copy()).to(dev)[..., None]

# Load initial point cloud
raw = open(os.path.join(data, "sparse/0/points3D.bin"), "rb").read()
npts = struct.unpack("<Q", raw[:8])[0]
rec = struct.Struct("<Q3d3BdQ")
arr = np.array([rec.unpack_from(raw, 8 + i * rec.size)[1:7] for i in range(npts)], dtype=np.float32)
pts = torch.from_numpy(arr[:, :3]).to(dev)
rgb = torch.from_numpy(arr[:, 3:6] / 255.0).to(dev)

if SOR and not INIT_PLY:
    pts, rgb, kept, orig = sor_filter(pts, rgb)
    say(f"SOR filtered point cloud: {orig} -> {kept} points ({100.0 * kept / max(1, orig):.1f}% kept)")

centers = torch.linalg.inv(Vk)[:, :3, 3]
c0 = pts.median(dim=0).values
scene_scale = float((centers - c0).norm(dim=1).max()) * 1.1

say(f"strat={STRAT} steps={STEPS} SH={SH} cap_max={CAP_MAX} frames={len(TRAIN)} ({'all' if ALL else 'key'}) "
    f"held={len(HELD)} res={W}x{H} init_pts={len(pts)} scale={scene_scale:.3f} poseopt={POSEOPT} "
    f"alpha_w={ALPHA_W} opac_reg={OPAC_REG} scale_reg={SCALE_REG} sh_reg={SH_REG}")

# ---------------- Initialize Gaussians ----------------
C0 = 0.28209479177387814
nsh = (SH + 1) ** 2

if INIT_PLY:
    with open(INIT_PLY, "rb") as fh:
        pn, pc = [], 0
        while True:
            l = fh.readline().decode().strip()
            if l.startswith("element vertex"): pc = int(l.split()[-1])
            if l.startswith("property"): pn.append(l.split()[-1])
            if l == "end_header": break
        PA = torch.from_numpy(np.frombuffer(fh.read(), np.float32).reshape(pc, len(pn)).copy()).to(dev)
    col = {k: i for i, k in enumerate(pn)}
    g_ = lambda *ks: PA[:, [col[k] for k in ks]]
    nrest = sum(1 for k in pn if k.startswith("f_rest_"))
    sh_in_rest = nrest // 3
    shN_init = torch.zeros(pc, nsh - 1, 3, device=dev)
    if sh_in_rest > 0 and nsh > 1:
        raw_rest = g_(*[f"f_rest_{j}" for j in range(nrest)]).reshape(pc, 3, sh_in_rest).transpose(1, 2)
        k_copy = min(sh_in_rest, nsh - 1)
        shN_init[:, :k_copy, :] = raw_rest[:, :k_copy, :]
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(g_("x", "y", "z").contiguous()),
        "scales": torch.nn.Parameter(g_("scale_0", "scale_1", "scale_2").contiguous()),
        "quats": torch.nn.Parameter(g_("rot_0", "rot_1", "rot_2", "rot_3").contiguous()),
        "opacities": torch.nn.Parameter(g_("opacity")[:, 0].contiguous()),
        "sh0": torch.nn.Parameter(g_("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :].contiguous()),
        "shN": torch.nn.Parameter(shN_init.contiguous()),
    })
    say(f"loaded INIT_PLY {INIT_PLY} ({pc} gaussians)")
else:
    init_opac = 0.5 if STRAT == "mcmc" else 0.1
    scale_mult = 0.5 if STRAT == "mcmc" else 1.0
    dist_init = (knn_dist(pts) * scale_mult).clamp_min(1e-6)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts.clone()),
        "scales": torch.nn.Parameter(torch.log(dist_init)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(F.normalize(torch.rand(len(pts), 4, device=dev), dim=-1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((len(pts),), init_opac, device=dev))),
        "sh0": torch.nn.Parameter(((rgb - 0.5) / C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(len(pts), max(0, nsh - 1), 3, device=dev)),
    })

init_lr_mult = float(E("INIT_LR_MULT", "0.4" if FT_GROW else "0.15"))
means_lr = 1.6e-4 * scene_scale * (init_lr_mult if INIT_PLY else 1.0)
lrs = {
    "means": means_lr,
    "scales": 5e-3,
    "quats": 1e-3,
    "opacities": 5e-2,
    "sh0": 2.5e-3,
    "shN": 2.5e-3 / 20.0,
}
opt = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / STEPS))

DENS = (not INIT_PLY) or bool(FT_GROW)
if STRAT == "mcmc":
    strategy = MCMCStrategy(
        cap_max=CAP_MAX,
        noise_lr=NOISE_LR,
        refine_start_iter=500 if not INIT_PLY else 200,
        refine_stop_iter=int(STEPS * 0.8),
        refine_every=100,
        min_opacity=0.005,
        verbose=False,
    )
    strategy.check_sanity(params, opt)
    state = strategy.initialize_state()
elif STRAT == "2dgs":
    strategy = DefaultStrategy(
        refine_start_iter=500 if not INIT_PLY else 200,
        refine_stop_iter=int(STEPS * 0.6),
        reset_every=3000 if not INIT_PLY else 10**9,
        grow_grad2d=float(FT_GROW) if FT_GROW else float(E("GROW", "0.0002")),
        absgrad=False,
        revised_opacity=True,
        key_for_gradient="gradient_2dgs",
        verbose=False,
    )
    strategy.check_sanity(params, opt)
    state = strategy.initialize_state(scene_scale=scene_scale)
else:
    strategy = DefaultStrategy(
        refine_start_iter=500 if not INIT_PLY else 200,
        refine_stop_iter=int(STEPS * 0.6),
        reset_every=3000 if not INIT_PLY else 10**9,
        grow_grad2d=float(FT_GROW) if FT_GROW else GROW,
        absgrad=True,
        revised_opacity=True,
        verbose=False,
    )
    strategy.check_sanity(params, opt)
    state = strategy.initialize_state(scene_scale=scene_scale)

pose_d = torch.zeros(len(TRAIN), 6, device=dev, requires_grad=True)
pose_opt = torch.optim.Adam([pose_d], lr=POSE_LR, weight_decay=1e-5) if POSEOPT else None
pose_sched = torch.optim.lr_scheduler.ExponentialLR(pose_opt, gamma=0.1 ** (1.0 / max(1, STEPS - POSE_START))) if POSEOPT else None


def train_pose(i, use_opt=True):
    if not POSEOPT or not use_opt:
        return Vt[i]
    D = torch.eye(4, device=dev)
    D = torch.cat([torch.cat([rodrigues(pose_d[i, 3:]), pose_d[i, :3, None]], 1), D[3:]], 0)
    return D @ Vt[i]


def get_colors():
    return torch.cat([params["sh0"], params["shN"]], 1) if nsh > 1 else params["sh0"]


def render_frame(vm, sh_deg, bg=None, w=W, h=H, K_mat=None, training=False):
    Km = K if K_mat is None else K_mat
    if STRAT == "2dgs":
        colors, alphas, normals, normals_d, distort, _, info = gsplat.rasterization_2dgs(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            get_colors(), vm, Km[None], w, h,
            sh_degree=sh_deg, backgrounds=bg,
            render_mode="RGB+ED" if training else "RGB",
            absgrad=False, distloss=training, packed=False,
        )
        rgb_out = colors[..., :3]
        return rgb_out, alphas, info, normals, normals_d, distort
    else:
        colors, alphas, info = gsplat.rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            get_colors(), vm, Km[None], w, h,
            sh_degree=sh_deg, backgrounds=bg,
            rasterize_mode="antialiased",
            absgrad=(STRAT == "default"),
            packed=False,
        )
        return colors, alphas, info, None, None, None


# Precompute SSIM kernel once (faster than rebuilding every step!)
_g1d = torch.exp(-((torch.arange(11, device=dev) - 5.0) ** 2) / (2 * 1.5 ** 2))
_g1d = _g1d / _g1d.sum()
_ssim_w = (_g1d[:, None] * _g1d[None, :]).expand(3, 1, 11, 11).contiguous()


def ssim(a, b):
    f = lambda x: F.conv2d(x, _ssim_w, padding=5, groups=3)
    ma, mb = f(a), f(b)
    sa, sb, sab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * sab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (sa + sb + 9e-4))).mean()


def bg_color():
    if BGMODE == "white":
        return torch.ones(3, device=dev)
    if BGMODE == "grey":
        return torch.full((3,), 0.59, device=dev)
    return torch.rand(3, device=dev)


# ---------------- Train Loop ----------------
t0 = time.time()
psnrs = []
for step in range(STEPS):
    i = int(torch.randint(len(TRAIN), (1,)))
    bg = bg_color() if USE_MASK else torch.zeros(3, device=dev)
    im_i = imgs[i].float().div(255.0)
    mk_i = msk[i].float().div(255.0)
    gt = im_i * mk_i + bg * (1.0 - mk_i) if USE_MASK else im_i

    cur_sh = SH if INIT_PLY else min(SH, step // 1000)
    use_p = POSEOPT and (step >= POSE_START)
    img, alpha, info, normals, normals_d, distort = render_frame(train_pose(i, use_opt=use_p)[None], cur_sh, training=True)

    if DENS and STRAT != "mcmc":
        strategy.step_pre_backward(params, opt, state, step, info)

    pred = img[0] + bg * (1.0 - alpha[0])
    l1 = (pred - gt).abs().mean()
    l_ssim = 1.0 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
    loss = 0.8 * l1 + 0.2 * l_ssim

    # Direct silhouette / alpha loss (kills semi-transparent background fog!)
    if USE_MASK and ALPHA_W > 0:
        loss = loss + ALPHA_W * (alpha[0] - mk_i).abs().mean()

    # Opacity & scale regularization (essential for MCMC and clean floaters!)
    if OPAC_REG > 0:
        loss = loss + OPAC_REG * torch.sigmoid(params["opacities"]).mean()
    if SCALE_REG > 0:
        sc_exp = torch.exp(params["scales"])
        loss = loss + SCALE_REG * sc_exp.mean()
        # Anisotropy / needle penalty (cap ratio of max/min axis to <= 8x)
        if ANISO_W > 0 and STRAT != "2dgs":
            ratio = sc_exp.max(dim=-1).values / sc_exp.min(dim=-1).values.clamp_min(1e-6)
            loss = loss + ANISO_W * F.relu(ratio - 8.0).mean()

    # SH regularization (prevents view-dependent mottling on inconsistent views)
    if SH > 0 and SH_REG > 0 and params["shN"].numel() > 0:
        loss = loss + SH_REG * (params["shN"] ** 2).mean()

    # 2DGS geometric regularizers (surface smoothness + thin surfel alignment)
    if STRAT == "2dgs" and step >= 2000:
        if DIST_W > 0 and distort is not None:
            loss = loss + DIST_W * distort.mean()
        if NORMAL_W > 0 and normals is not None and normals_d is not None:
            n_err = (1.0 - (normals * normals_d).sum(dim=-1)) * alpha.squeeze(-1).detach()
            loss = loss + NORMAL_W * n_err.mean()

    loss.backward()
    for o in opt.values():
        o.step()
        o.zero_grad(set_to_none=True)
    if use_p:
        pose_opt.step()
        pose_opt.zero_grad(set_to_none=True)
        pose_sched.step()
    sched.step()

    if DENS:
        if STRAT == "mcmc":
            strategy.step_post_backward(params, opt, state, step, info, lr=opt["means"].param_groups[0]["lr"])
        else:
            strategy.step_post_backward(params, opt, state, step, info, packed=False)

    psnrs.append(float(-10 * torch.log10(((pred.detach() - gt) ** 2).mean().clamp_min(1e-12))))
    if step % 2000 == 0 or step == STEPS - 1:
        p_info = f"  pose {float(pose_d.detach()[:, :3].norm(dim=1).mean()):.4f}" if POSEOPT else ""
        say(f"step {step:5d}  psnr {np.mean(psnrs[-300:]):.2f}  gs {len(params['means'])}  "
            f"{time.time() - t0:.0f}s  vram {torch.cuda.max_memory_allocated() / 1e9:.1f} GB{p_info}")

train_s = time.time() - t0

# ---------------- Post-Train Floater Pruning ----------------
with torch.no_grad():
    n_before = len(params["means"])
    opac = torch.sigmoid(params["opacities"])
    sc = torch.exp(params["scales"])
    keep = opac >= PRUNE_OPA
    keep &= sc.max(dim=-1).values <= PRUNE_SCALE_MAX * scene_scale
    # Distance from subject center sanity cap (3x scene_scale)
    keep &= (params["means"] - c0).norm(dim=-1) <= 2.5 * scene_scale
    n_after = int(keep.sum())
    say(f"pruned floaters: {n_before} -> {n_after} ({n_before - n_after} removed)")


def save_ply(path, means, quats, scales, opacities, sh0, shN):
    N = len(means)
    # Pad shN to SH=3 (45 rest coeffs) or exact SH? Standard 3DGS viewers support any SH degree (0, 1, 2, 3)
    cols = [means, torch.zeros(N, 3, device=means.device), sh0.reshape(N, -1)]
    nrest = 0
    if shN.numel() > 0:
        rest = shN.transpose(1, 2).reshape(N, -1)
        cols.append(rest)
        nrest = rest.shape[1]
    cols += [opacities[:, None], scales, F.normalize(quats, dim=-1)]
    A = torch.cat(cols, 1).cpu().numpy().astype(np.float32)
    names_ply = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{j}" for j in range(3)]
        + [f"f_rest_{j}" for j in range(nrest)]
        + ["opacity"]
        + [f"scale_{j}" for j in range(3)]
        + [f"rot_{j}" for j in range(4)]
    )
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {N}\n"
                 + "".join(f"property float {n}\n" for n in names_ply) + "end_header\n").encode())
        f.write(A.tobytes())


with torch.no_grad():
    m_k = params["means"][keep]
    q_k = F.normalize(params["quats"][keep], dim=-1)
    s_k = params["scales"][keep]
    o_k = params["opacities"][keep]
    sh0_k = params["sh0"][keep]
    shN_k = params["shN"][keep]
    save_ply(os.path.join(out, "splat.ply"), m_k, q_k, s_k, o_k, sh0_k, shN_k)
    say(f"wrote splat.ply ({os.path.getsize(os.path.join(out, 'splat.ply')) / 1e6:.1f} MB, {n_after} gs)")

    # ---------------- Save Refined Poses! ----------------
    Vtrain = torch.stack([train_pose(i, use_opt=POSEOPT) for i in range(len(TRAIN))])
    tpos = {f: i for i, f in enumerate(TRAIN)}
    if POSEOPT:
        ref_ext = []
        ref_cen = []
        for idx_k, kf in enumerate(key_idx):
            if kf in tpos:
                M = Vtrain[tpos[kf]].cpu().numpy()
            else:
                M = Vk[idx_k].cpu().numpy()
            R_m, t_m = M[:3, :3], M[:3, 3]
            ref_ext.append(M[:3, :].tolist())
            ref_cen.append((-R_m.T @ t_m).tolist())
        P_ref = dict(P)
        P_ref["extrinsics_w2c"] = ref_ext
        P_ref["centers"] = ref_cen
        P_ref["subject_centre"] = m_k.median(dim=0).values.cpu().tolist()
        json.dump(P_ref, open(os.path.join(out, "poses_refined.json"), "w"))
        say("saved poses_refined.json")

    # ---------------- Compute Clean Subject Frame & Export Upright PLY ----------------
    # Robust 'up' from average camera -Y axis of eye-level ring
    ring0_end = (P.get("take_lengths")[0] - 1) if P.get("take_lengths") else 242
    ring_mask = np.array([kf <= ring0_end for kf in key_idx])
    E_ref = np.array(P_ref["extrinsics_w2c"] if POSEOPT else P["extrinsics_w2c"])
    C_ref = np.array(P_ref["centers"] if POSEOPT else P["centers"])
    cam_ups = -E_ref[ring_mask, 1, :3]  # OpenCV camera -Y = world up
    up_np = cam_ups.mean(0)
    up_np /= np.linalg.norm(up_np)
    c0_np = m_k.median(dim=0).values.cpu().numpy()
    v0 = C_ref[0] - c0_np
    x0_np = v0 - (v0 @ up_np) * up_np
    x0_np /= np.linalg.norm(x0_np)
    y0_np = np.cross(up_np, x0_np)
    dist_med = float(np.median(np.linalg.norm(C_ref[ring_mask] - c0_np, axis=1)))

    # Upright OpenCV-convention PLY: world X=right (y0), Y=down (-up), Z=back (-x0), subject centered at origin
    R_align = np.stack([y0_np, -up_np, -x0_np], axis=0).astype(np.float32)  # 3x3
    R_t = torch.from_numpy(R_align).to(dev)
    c0_t = torch.from_numpy(c0_np.astype(np.float32)).to(dev)
    m_up = (m_k - c0_t) @ R_t.T
    # Rotate quaternions by R_align (left-multiply rotation)
    tr = R_align[0, 0] + R_align[1, 1] + R_align[2, 2]
    qw = math.sqrt(max(0.0, 1.0 + tr)) / 2.0
    qx = math.sqrt(max(0.0, 1.0 + R_align[0, 0] - R_align[1, 1] - R_align[2, 2])) / 2.0 * math.copysign(1.0, R_align[2, 1] - R_align[1, 2])
    qy = math.sqrt(max(0.0, 1.0 - R_align[0, 0] + R_align[1, 1] - R_align[2, 2])) / 2.0 * math.copysign(1.0, R_align[0, 2] - R_align[2, 0])
    qz = math.sqrt(max(0.0, 1.0 - R_align[0, 0] - R_align[1, 1] + R_align[2, 2])) / 2.0 * math.copysign(1.0, R_align[1, 0] - R_align[0, 1])
    qa = torch.tensor([qw, qx, qy, qz], device=dev, dtype=torch.float32)
    qa = qa / qa.norm()
    # Hamilton product qa * q_k
    w1, x1, y1, z1 = qa[0], qa[1], qa[2], qa[3]
    w2, x2, y2, z2 = q_k[:, 0], q_k[:, 1], q_k[:, 2], q_k[:, 3]
    q_up = torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)
    # Exact SH=1 rotation: shN basis order is (-y, z, -x) = P @ (x, y, z)
    shN_up = torch.zeros_like(shN_k)
    if SH == 1 and shN_k.shape[1] == 3:
        P_sh = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
        M_sh = P_sh @ R_t @ P_sh.T  # (3, 3) orthogonal
        # shN_k is (N, 3, 3) = (N, sh_basis, rgb) -> transform sh_basis axis
        shN_up = torch.einsum("ij,njc->nic", M_sh, shN_k)
    save_ply(os.path.join(out, "splat_upright.ply"), m_up, q_up, s_k, o_k, sh0_k, shN_up)

    # ---------------- Evaluation & Diagnostic Renders ----------------
    # Replace params with pruned tensors for clean check renders
    params["means"] = torch.nn.Parameter(m_k)
    params["quats"] = torch.nn.Parameter(q_k)
    params["scales"] = torch.nn.Parameter(s_k)
    params["opacities"] = torch.nn.Parameter(o_k)
    params["sh0"] = torch.nn.Parameter(sh0_k)
    params["shN"] = torch.nn.Parameter(shN_k)

    def eval_pose(f):
        if CAMS is not None and not POSEOPT:
            return CAMS[f]
        if f in tpos:
            return Vtrain[tpos[f]]
        prev = max([g for g in TRAIN if g < f], default=TRAIN[0])
        nxt = min([g for g in TRAIN if g > f], default=TRAIN[-1])
        if nxt == prev:
            return Vtrain[tpos[prev]]
        return slerp_pose(Vtrain[tpos[prev]], Vtrain[tpos[nxt]], (f - prev) / (nxt - prev))

    grey = torch.full((1, 3), 0.59, device=dev)
    held, crops = [], []
    for f in HELD:
        r_rgb, _, _, _, _, _ = render_frame(eval_pose(f)[None], SH, bg=grey)
        r = (r_rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        tk = take_frames[f]
        sel = matte_frames[f] > 127
        if sel.any():
            d_err = (r.astype(np.float32) - tk.astype(np.float32))[sel]
            held.append(float(-10 * np.log10((d_err ** 2).mean() / (255.0 ** 2) + 1e-12)))
            ys, xs = np.nonzero(sel)
            y0, y1 = ys.min(), ys.min() + int((ys.max() - ys.min()) * 0.45)
            x0, x1 = xs.min(), xs.max()
            crops.append((f, tk[y0:y1, x0:x1], r[y0:y1, x0:x1]))

    held_mean = float(np.mean(held)) if held else 0.0
    say(f"held-out PSNR (person px): {held_mean:.2f} dB over {len(held)} frames")

    if crops:
        pick = [crops[j] for j in np.linspace(0, len(crops) - 1, min(6, len(crops))).astype(int)]
        th = 320
        tiles = []
        for f, a, b in pick:
            a_, b_ = [Image.fromarray(x).resize((max(1, int(x.shape[1] * th / max(1, x.shape[0]))), th), Image.LANCZOS) for x in (a, b)]
            t = Image.new("RGB", (a_.width * 2, th + 18), (0, 0, 0))
            t.paste(a_, (0, 18)); t.paste(b_, (a_.width, 18))
            ImageDraw.Draw(t).text((4, 2), f"f{f} take | {STRAT}", fill=(255, 255, 0))
            tiles.append(t)
        sheet = Image.new("RGB", (sum(t.width for t in tiles), th + 18))
        x_off = 0
        for t in tiles:
            sheet.paste(t, (x_off, 0)); x_off += t.width
        sheet.save(os.path.join(out, "crops.png"))

    # Render diagnostic multi-elevation grid (0, 35, 65, 85, -20 deg)
    def orbit_view(az_deg, el_deg):
        a, e = math.radians(az_deg), math.radians(max(-89.0, min(89.0, el_deg)))
        hz = math.cos(a) * x0_np + math.sin(a) * y0_np
        pos = c0_np + dist_med * (math.cos(e) * hz + math.sin(e) * up_np)
        z = c0_np - pos; z /= np.linalg.norm(z)
        ref = up_np if abs(el_deg) < 88 else -hz
        x = np.cross(z, ref); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        M = np.eye(4, dtype=np.float32)
        M[:3, :3] = np.stack([x, y, z]); M[:3, 3] = -M[:3, :3] @ pos
        return torch.tensor(M, device=dev)

    rw, rh = W // 3, H // 3
    K_sm = K.clone()
    K_sm[0] *= rw / W
    K_sm[1] *= rh / H
    rows = []
    for el in (0, 35, 65, 85, -20):
        row_tiles = []
        for az in (0, 60, 120, 180, 240, 300):
            rgb_o, _, _, _, _, _ = render_frame(orbit_view(az, el)[None], SH, bg=grey, w=rw, h=rh, K_mat=K_sm)
            im_t = Image.fromarray((rgb_o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            d_t = ImageDraw.Draw(im_t)
            d_t.rectangle((0, 0, 95, 16), fill="black")
            d_t.text((3, 2), f"az{az} el{el}", fill="yellow")
            row_tiles.append(np.asarray(im_t))
        rows.append(np.concatenate(row_tiles, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, "views_grid.png"))

json.dump({
    "strat": STRAT, "sh": SH, "steps": STEPS, "gaussians": n_after,
    "held_psnr": held_mean, "train_psnr": float(np.mean(psnrs[-300:])),
    "train_s": round(train_s), "poseopt": POSEOPT, "alpha_w": ALPHA_W,
    "opac_reg": OPAC_REG, "scale_reg": SCALE_REG, "sh_reg": SH_REG,
}, open(os.path.join(out, "metrics.json"), "w"), indent=2)
say(f"DONE in {train_s:.0f}s | {n_after} gs | held {held_mean:.2f} dB")
