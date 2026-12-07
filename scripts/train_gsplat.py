#!/usr/bin/env python3
"""Train a Gaussian splat (gsplat) on a vggt_colmap.py dataset, then render checks and export a .ply.
  source apps/splat/env.sh; apps/splat/venv/bin/python tools/splat/train_gsplat.py <data dir> <out dir>
env STEPS (7000), SH (3), BG (random | white | grey: background trick for masked object capture), NOMASK=1 (train full frames)
    ALL=1      train on every frame of the take (take.mp4 + matte.mp4 next to <data>), not only the VGGT key frames;
               in-between cameras start as interpolations of the key cameras; if <data>/cams_w2c.npy exists (written by
               render_path.py for a fine-tune on renders), every frame uses its exact camera from it instead
    POSEOPT=1  refine every training camera (small se(3) correction per frame, lr POSE_LR 1e-4)
    INIT_PLY   fine-tune that splat instead of starting from the point cloud (full SH from step 0, no densify, means lr x0.1)
    GROW       densify threshold (gsplat grow_grad2d, default 0.0002); lower = more gaussians, finer detail, slower
    FT_GROW    with INIT_PLY: densify during the fine-tune too, at this threshold (e.g. 0.0001), for the first 60% of steps,
               no opacity reset (the start splat is kept); more, smaller gaussians for thin lines and eye detail
    APPEAR=1   per-frame colour correction (3x3 + bias on the splat's colour, lr 1e-3) so frame-to-frame colour drift
               of the generated video is not baked in as blur; check renders use none
Held out in every mode: take frames with f % 12 == 1 (never trained); their cameras are interpolated from the
neighbouring trained (refined) cameras, scored on person pixels (take's matte).
Outputs in <out>: splat.ply (standard 3DGS layout), train_log.txt, path.mp4 (take | splat along the whole path),
high_orbit.mp4 (30 deg higher orbit), crops.png (upper body on held-out frames: take vs splat), metrics.json."""
import json, math, os, struct, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import gsplat
from gsplat.strategy import DefaultStrategy

data, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
E = os.environ.get
STEPS, SH, BGMODE = int(E("STEPS", 7000)), int(E("SH", 3)), E("BG", "random")
ALL, POSEOPT, APPEAR = E("ALL") == "1", E("POSEOPT") == "1", E("APPEAR") == "1"
dev = "cuda"
torch.manual_seed(0)
log = open(os.path.join(out, "train_log.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); log.write(s + "\n"); log.flush()


def slerp_pose(Va, Vb, t):
    """interpolate two w2c matrices: lerp camera centre, slerp rotation (differentiable)"""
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
    M = torch.eye(4, device=dev)
    M = torch.cat([torch.cat([R, (-R @ c)[:, None]], 1), M[3:]], 0)
    return M


def rodrigues(a):
    th = a.norm() + 1e-12
    k = a / th
    z = torch.zeros((), device=a.device)
    Kx = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])])
    return torch.eye(3, device=a.device) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


def read_video(path, gray=False):
    w, h = W, H
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w) if gray else np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


# ---------------- data ----------------
P = json.load(open(f"{data}/poses.json"))
W, H, keys = P["W"], P["H"], P["frames"]
key_idx = [int(n.split("_")[1].split(".")[0]) for n in keys]
STEP_SRC = key_idx[1] - key_idx[0]
K = torch.tensor([[P["fx"], 0, W / 2], [0, P["fy"], H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
Vk = torch.eye(4).repeat(len(keys), 1, 1); Vk[:, :3, :] = torch.tensor(np.array(P["extrinsics_w2c"]), dtype=torch.float32); Vk = Vk.to(dev)
take = os.path.join(os.path.dirname(os.path.abspath(data)), "take.mp4")
take_frames = read_video(take)
matte_frames = read_video(take.replace("take.mp4", "matte.mp4"), gray=True)
NF = len(take_frames)
use_mask = E("NOMASK") != "1"


CAMS = None
if os.path.exists(f"{data}/cams_w2c.npy"):
    CAMS = torch.from_numpy(np.load(f"{data}/cams_w2c.npy")).to(dev)
    assert len(CAMS) == NF, f"cams_w2c.npy has {len(CAMS)} cameras, take has {NF} frames"


def base_pose(f):  # key camera or interpolation between the two key cameras around frame f (wraps for the loop end)
    if CAMS is not None:
        return CAMS[f]
    a = min(f // STEP_SRC, len(keys) - 1); b = (a + 1) % len(keys)
    t = (f - key_idx[a]) / STEP_SRC
    return slerp_pose(Vk[a], Vk[b], t) if t > 0 else Vk[a]


HELD = [f for f in range(NF) if f % 12 == 1 and f < key_idx[-1]]
TRAIN = [f for f in range(NF) if (ALL or f in key_idx) and f not in HELD and (CAMS is not None or f <= key_idx[-1] + (STEP_SRC - 1 if ALL else 0))]
with torch.no_grad():
    Vt = torch.stack([base_pose(f) for f in TRAIN])
imgs = torch.from_numpy(take_frames[TRAIN].copy()).to(dev)                 # uint8 on the GPU (689 frames at 2.4 MP: 5 GB, not 20)
msk = torch.from_numpy(matte_frames[TRAIN].copy()).to(dev)[..., None]       # uint8; both become float one frame per step
raw = open(f"{data}/sparse/0/points3D.bin", "rb").read()
npts = struct.unpack("<Q", raw[:8])[0]
rec = struct.Struct("<Q3d3BdQ")
arr = np.array([rec.unpack_from(raw, 8 + i * rec.size)[1:7] for i in range(npts)], dtype=np.float32)
pts, rgb = torch.from_numpy(arr[:, :3]).to(dev), torch.from_numpy(arr[:, 3:6] / 255).to(dev)
centers = torch.linalg.inv(Vk)[:, :3, 3]
c0 = pts.mean(0)
scene_scale = float((centers - c0).norm(dim=1).max()) * 1.1
say(f"{len(TRAIN)} training frames ({'all' if ALL else 'key'}), {len(HELD)} held out, {W}x{H}, {npts} init points, "
    f"scene scale {scene_scale:.3f}, poseopt {POSEOPT}, appear {APPEAR}, steps {STEPS}")

# ---------------- gaussians ----------------
def knn_dist(x, k=3, chunk=4096):
    d = []
    for i in range(0, len(x), chunk):
        d.append(torch.cdist(x[i:i + chunk], x).topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(d)


C0 = 0.28209479177387814
nsh = (SH + 1) ** 2
INIT_PLY = E("INIT_PLY")  # fine-tune an existing splat: start from its gaussians, full SH from step 0, no densify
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
    assert nrest == 3 * (nsh - 1), f"INIT_PLY has SH {nrest // 3} rest coeffs, SH={SH} needs {nsh - 1}"
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(g_("x", "y", "z").contiguous()),
        "scales": torch.nn.Parameter(g_("scale_0", "scale_1", "scale_2").contiguous()),
        "quats": torch.nn.Parameter(g_("rot_0", "rot_1", "rot_2", "rot_3").contiguous()),
        "opacities": torch.nn.Parameter(g_("opacity")[:, 0].contiguous()),
        "sh0": torch.nn.Parameter(g_("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :].contiguous()),
        "shN": torch.nn.Parameter(g_(*[f"f_rest_{j}" for j in range(nrest)]).reshape(pc, 3, nsh - 1).transpose(1, 2).contiguous()),
    })
    say(f"fine-tuning {pc} gaussians from {INIT_PLY}")
else:
  params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(pts.clone()),
    "scales": torch.nn.Parameter(torch.log(knn_dist(pts).clamp_min(1e-6))[:, None].repeat(1, 3)),
    "quats": torch.nn.Parameter(F.normalize(torch.rand(len(pts), 4, device=dev), dim=-1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((len(pts),), 0.1, device=dev))),
    "sh0": torch.nn.Parameter(((rgb - 0.5) / C0)[:, None, :]),
    "shN": torch.nn.Parameter(torch.zeros(len(pts), nsh - 1, 3, device=dev)),
})
lrs = {"means": 1.6e-4 * scene_scale * (0.1 if INIT_PLY else 1), "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
opt = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / STEPS))
FT_GROW = E("FT_GROW") if INIT_PLY else None
DENS = not INIT_PLY or bool(FT_GROW)   # densify: always from scratch; in a fine-tune only with FT_GROW
if FT_GROW:
    strategy = DefaultStrategy(refine_start_iter=200, refine_stop_iter=int(STEPS * 0.6), reset_every=10 ** 9, verbose=False,
                               grow_grad2d=float(FT_GROW))
    say(f"fine-tune densify: grow_grad2d {FT_GROW} until step {int(STEPS * 0.6)}, no opacity reset")
else:
    strategy = DefaultStrategy(refine_stop_iter=min(15000, int(STEPS * 0.5)), reset_every=3000, verbose=False,
                               grow_grad2d=float(E("GROW", "0.0002")))  # lower = more gaussians (finer detail, slower)
strategy.check_sanity(params, opt)
state = strategy.initialize_state(scene_scale=scene_scale)
extra = []
pose_d = torch.zeros(len(TRAIN), 6, device=dev, requires_grad=True)  # (translation, axis-angle) applied in camera space
if POSEOPT:
    extra.append(torch.optim.Adam([pose_d], lr=float(E("POSE_LR", 1e-4)), weight_decay=1e-6))
app = torch.zeros(len(TRAIN), 3, 4, device=dev); app[:, :, :3] = torch.eye(3); app.requires_grad_(True)
if APPEAR:
    extra.append(torch.optim.Adam([app], lr=1e-3))


def train_pose(i):
    if not POSEOPT:
        return Vt[i]
    D = torch.eye(4, device=dev)
    D = torch.cat([torch.cat([rodrigues(pose_d[i, 3:]), pose_d[i, :3, None]], 1), D[3:]], 0)
    return D @ Vt[i]


def render(vm, sh_deg, bg=None, w=W, h=H):
    return gsplat.rasterization(params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
                                torch.cat([params["sh0"], params["shN"]], 1), vm, K[None], w, h, sh_degree=sh_deg, backgrounds=bg, packed=False)


def ssim(a, b):  # a, b: (1, 3, H, W)
    g = torch.exp(-((torch.arange(11, device=dev) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = (g / g.sum())
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    f = lambda x: F.conv2d(x, w, padding=5, groups=3)
    ma, mb = f(a), f(b)
    sa, sb, sab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * sab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (sa + sb + 9e-4))).mean()


def bg_color():
    return {"white": torch.ones(3, device=dev), "grey": torch.full((3,), 0.59, device=dev)}.get(BGMODE, torch.rand(3, device=dev))


# ---------------- train ----------------
t0 = time.time()
psnrs = []
for step in range(STEPS):
    i = int(torch.randint(len(TRAIN), (1,)))
    bg = bg_color() if use_mask else torch.zeros(3, device=dev)
    im_i, mk_i = imgs[i].float().div(255), msk[i].float().div(255)
    gt = im_i * mk_i + bg * (1 - mk_i) if use_mask else im_i
    img, alpha, info = render(train_pose(i)[None], SH if INIT_PLY else min(SH, step // 1000))   # black background = premultiplied colour
    if DENS:
        strategy.step_pre_backward(params, opt, state, step, info)
    col = img[0]
    if APPEAR:
        col = col @ app[i, :, :3].T + app[i, :, 3] * alpha[0]
    pred = col + bg * (1 - alpha[0])
    loss = 0.8 * (pred - gt).abs().mean() + 0.2 * (1 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
    loss.backward()
    for o in list(opt.values()) + extra:
        o.step(); o.zero_grad(set_to_none=True)
    sched.step()
    if DENS:
        strategy.step_post_backward(params, opt, state, step, info, packed=False)
    psnrs.append(float(-10 * torch.log10(((pred.detach() - gt) ** 2).mean())))
    if step % 1000 == 0 or step == STEPS - 1:
        say(f"step {step:5d}  psnr {np.mean(psnrs[-300:]):.2f}  gaussians {len(params['means'])}  {time.time() - t0:.0f}s  "
            f"vram {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" + (f"  pose shift {float(pose_d[:, :3].norm(dim=1).mean()):.4f}" if POSEOPT else ""))
train_s = time.time() - t0
say(f"trained {STEPS} steps in {train_s:.0f}s, {len(params['means'])} gaussians")

# ---------------- export .ply (standard 3DGS attribute layout) ----------------
with torch.no_grad():
    N = len(params["means"])
    cols = [params["means"], torch.zeros(N, 3, device=dev), params["sh0"].reshape(N, -1),
            params["shN"].transpose(1, 2).reshape(N, -1), params["opacities"][:, None], params["scales"], F.normalize(params["quats"], dim=-1)]
    A = torch.cat(cols, 1).cpu().numpy().astype(np.float32)
    names_ply = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{j}" for j in range(3)] + [f"f_rest_{j}" for j in range(3 * (nsh - 1))] + \
                ["opacity"] + [f"scale_{j}" for j in range(3)] + [f"rot_{j}" for j in range(4)]
    with open(os.path.join(out, "splat.ply"), "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {N}\n" +
                 "".join(f"property float {n}\n" for n in names_ply) + "end_header\n").encode())
        f.write(A.tobytes())
say(f"wrote splat.ply ({os.path.getsize(os.path.join(out, 'splat.ply')) / 1e6:.0f} MB)")


# ---------------- check renders ----------------
def write_video(frames, path, fps=24):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()


grey = torch.full((1, 3), 0.59, device=dev)
with torch.no_grad():
    Vtrain = torch.stack([train_pose(i) for i in range(len(TRAIN))])
    tpos = {f: i for i, f in enumerate(TRAIN)}

    def eval_pose(f):  # trained frame: its refined camera; otherwise interpolate the refined cameras around it
        if CAMS is not None and not POSEOPT:
            return CAMS[f]
        if f in tpos:
            return Vtrain[tpos[f]]
        prev = max([g for g in TRAIN if g < f], default=TRAIN[-1] - NF)
        nxt = min([g for g in TRAIN if g > f], default=TRAIN[0] + NF)
        return slerp_pose(Vtrain[tpos[prev % NF]], Vtrain[tpos[nxt % NF]], (f - prev) / (nxt - prev))

    frames, held, crops = [], [], []
    for f in range(NF):
        r = (render(eval_pose(f)[None], SH, grey)[0][0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        tk = take_frames[f]
        if f in HELD:
            sel = matte_frames[f] > 127
            d = (r.astype(np.float32) - tk.astype(np.float32))[sel]
            held.append(float(-10 * np.log10((d ** 2).mean() / 255 ** 2 + 1e-12)))
            ys, xs = np.nonzero(sel)
            y0, y1 = ys.min(), ys.min() + int((ys.max() - ys.min()) * 0.42); x0, x1 = xs.min(), xs.max()
            crops.append((f, tk[y0:y1, x0:x1], r[y0:y1, x0:x1]))
        frames.append(np.concatenate([tk, r], 1))
    write_video(frames, os.path.join(out, "path.mp4"))
    say(f"held-out frames vs take, person pixels: PSNR {np.mean(held):.2f} dB over {len(held)} frames")
    # upper-body crops (face, hands, phone) on 6 held-out frames spread round the orbit
    pick = [crops[j] for j in np.linspace(0, len(crops) - 1, 6).astype(int)]
    th = 300
    tiles = []
    for f, a, b in pick:
        a_, b_ = [Image.fromarray(x).resize((int(x.shape[1] * th / x.shape[0]), th), Image.LANCZOS) for x in (a, b)]
        t = Image.new("RGB", (a_.width * 2, th + 16), (0, 0, 0)); t.paste(a_, (0, 16)); t.paste(b_, (a_.width, 16))
        ImageDraw.Draw(t).text((3, 2), f"f{f} take | splat", fill=(255, 255, 0)); tiles.append(t)
    sheet = Image.new("RGB", (sum(t.width for t in tiles), th + 16)); x = 0
    for t in tiles:
        sheet.paste(t, (x, 0)); x += t.width
    sheet.save(os.path.join(out, "crops.png"))
    # a higher orbit: tilt every key camera 30 deg up around the subject, keep looking at it
    up = -(torch.linalg.inv(Vk)[:, :3, :3] @ torch.tensor([0.0, 1.0, 0.0], device=dev)).mean(0); up = up / up.norm()
    hi = []
    for f in range(len(keys)):
        c = centers[f] - c0
        k = torch.linalg.cross(c, up); k = k / k.norm()
        for ang in (math.radians(30), -math.radians(30)):
            c_new = c * math.cos(ang) + torch.linalg.cross(k, c) * math.sin(ang) + k * (k @ c) * (1 - math.cos(ang))
            if (c_new @ up) > (c @ up):
                break
        pos = c0 + c_new
        z = (c0 - pos); z = z / z.norm()
        x = torch.linalg.cross(z, up); x = x / x.norm()       # OpenCV: x right, y down, z forward
        y = torch.linalg.cross(z, x)
        R = torch.stack([x, y, z]); M = torch.eye(4, device=dev); M[:3, :3] = R; M[:3, 3] = -R @ pos
        hi.append((render(M[None], SH, grey)[0][0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    write_video([h_ for h_ in hi for _ in range(3)], os.path.join(out, "high_orbit.mp4"))
json.dump({"held_psnr": float(np.mean(held)), "train_psnr": float(np.mean(psnrs[-300:])), "gaussians": len(params["means"]),
           "train_s": round(train_s), "steps": STEPS, "all": ALL, "poseopt": POSEOPT, "appear": APPEAR, "frames": len(TRAIN)},
          open(os.path.join(out, "metrics.json"), "w"))
say("wrote path.mp4, crops.png, high_orbit.mp4, metrics.json")
