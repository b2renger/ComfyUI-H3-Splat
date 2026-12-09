#!/usr/bin/env python3
"""Render all 4 full-sphere rings (from SAVED poses_refined.json!) + Ring 5 (Head + Hands + Chest Close-Up 360)
for clean 2 MP consistency refinement.

Usage (inside comfyui-container3):
  python render_polish_rings.py <splat.ply> <poses_refined.json> <out_dir>
Writes:
  <out_dir>/ring1.mp4 .. ring5.mp4 (at 768x1152 for fast H3RelayHires -> 1152x1728 2MP redraw)
  <out_dir>/cams_w2c.npy (exact per-frame world->camera matrices for all 5 rings in order!)
  <out_dir>/rings_meta.json
"""
import json, math, os, subprocess, sys
import numpy as np
import torch
import gsplat
from scipy.spatial.transform import Rotation, Slerp

ply_path, poses_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
dev = "cuda"

P = json.load(open(poses_path))
W, H = P["W"], P["H"]
take_lens = P.get("take_lengths", [122, 124, 124, 124])
idx = np.array([int(n.split("_")[1].split(".")[0]) for n in P["frames"]])
E = np.array(P["extrinsics_w2c"], dtype=np.float64)
R, t = E[:, :, :3], E[:, :, 3]
C = -np.einsum("nji,nj->ni", R, t)

# Render at 768x1152 (exact 2:3 aspect ratio, 32-px grid) for RelayHires x1.5 -> 1152x1728
RW = int(round((W / H) * 1152 / 32)) * 32
RH = 1152
K_r = torch.tensor(
    [[P["fx"] * RW / W, 0, RW / 2.0],
     [0, P["fy"] * RH / H, RH / 2.0],
     [0, 0, 1.0]],
    dtype=torch.float32, device=dev,
)


def load_ply(path):
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            l = f.readline().decode().strip()
            if l.startswith("element vertex"): n = int(l.split()[-1])
            if l.startswith("property"): names.append(l.split()[-1])
            if l == "end_header": break
        A = np.frombuffer(f.read(), np.float32).reshape(n, len(names)).copy()
    col = {k: i for i, k in enumerate(names)}
    g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
    rest = sorted([k for k in names if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
    nr = len(rest) // 3
    sh0 = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    shN = g(*rest).reshape(n, 3, nr).transpose(1, 2) if nr else torch.zeros(n, 0, 3, device=dev)
    deg = int(round(math.sqrt(nr + 1))) - 1
    return dict(
        means=g("x", "y", "z"),
        quats=g("rot_0", "rot_1", "rot_2", "rot_3"),
        scales=torch.exp(g("scale_0", "scale_1", "scale_2")),
        opac=torch.sigmoid(g("opacity")[:, 0]),
        sh=torch.cat([sh0, shN], 1),
        deg=deg,
    )


S = load_ply(ply_path)
bg = torch.full((1, 3), 0.59, device=dev)
cams = []


def write_ring(rnum, mats, label):
    out_mp4 = os.path.join(out_dir, f"ring{rnum}.mp4")
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{RW}x{RH}", "-r", "24", "-i", "-",
         "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p", out_mp4],
        stdin=subprocess.PIPE,
    )
    with torch.no_grad():
        for M_np in mats:
            M = torch.tensor(M_np, dtype=torch.float32, device=dev)
            cams.append(M.cpu().numpy())
            rgb, _, _ = gsplat.rasterization(
                S["means"], S["quats"], S["scales"], S["opac"], S["sh"],
                M[None], K_r[None], RW, RH,
                sh_degree=S["deg"], backgrounds=bg, rasterize_mode="antialiased", packed=False,
            )
            proc.stdin.write((rgb[0].clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"ring{rnum}: {label} ({len(mats)} frames @ {RW}x{RH})", flush=True)


# Rings 1..4: exact refined VGGT camera trajectories per ring, sampled on exact H3 124-frame (17k+5) grid!
NF_RING = 124
bounds = np.cumsum([0] + list(take_lens))
for r in range(len(take_lens)):
    f0, f1 = int(bounds[r]), int(bounds[r + 1])
    sel = np.where((idx >= f0) & (idx < f1))[0]
    ki = idx[sel]
    fq = np.clip(np.linspace(f0, f1 - 1, NF_RING), ki[0], ki[-1]).astype(np.float64)
    rots = Slerp(ki.astype(np.float64), Rotation.from_matrix(R[sel]))(fq).as_matrix()
    cen = np.stack([np.interp(fq, ki, C[sel, j]) for j in range(3)], 1)
    mats = []
    for Rf, cf in zip(rots, cen):
        M = np.eye(4, dtype=np.float32)
        M[:3, :3] = Rf
        M[:3, 3] = -Rf @ cf
        mats.append(M)
    write_ring(r + 1, mats, f"refined take {r + 1} ({NF_RING} frames, {len(ki)} keys)")

# Ring 5: Close-up Head + Necklace + Raised Peace-Sign Hands 360° orbit (124 frames, el=+5°)
ring0 = idx < bounds[1]
up = (-E[ring0, 1, :3]).mean(0)
up /= np.linalg.norm(up)
solid = S["means"][S["opac"] > 0.4].cpu().numpy()
c0 = np.median(solid, axis=0)
v0 = C[ring0][0] - c0
x0 = v0 - (v0 @ up) * up
x0 /= np.linalg.norm(x0)
y0 = np.cross(up, x0)

hgt = (solid - c0) @ up
lo, hi = np.percentile(hgt, [1.0, 99.5])
body_h = hi - lo
# Target upper body (head + neck + necklace + raised hands): top 48% of squatting height
upper_h = 0.48 * body_h
band = solid[hgt > hi - upper_h]
flat = band - np.outer((band - c0) @ up, up)
hc = np.median(flat, axis=0) + up * (hi - 0.50 * upper_h)
# Distance so upper_h fills ~58% of frame height (head, eyes, necklace, AND both peace-sign hands comfortably inside!)
d_head = (upper_h / 0.58) * (P["fy"] / H)

mats_head = []
NF_HEAD = int(os.environ.get("NF_RING", "124"))
HEAD_WAVE = os.environ.get("HEAD_WAVE", "1") == "1"
for i in range(NF_HEAD):
    az = math.radians(-360.0 * i / NF_HEAD)
    # Gentle -15°..+25° wave gives sharp close-ups of BOTH under-chin/jaw AND high face/hairline!
    el_deg = (5.0 + 20.0 * math.sin(2.0 * math.pi * i / NF_HEAD)) if HEAD_WAVE else 5.0
    el = math.radians(el_deg)
    hz = math.cos(az) * x0 + math.sin(az) * y0
    pos = hc + d_head * (math.cos(el) * hz + math.sin(el) * up)
    z = hc - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = np.stack([x, y, z])
    M[:3, 3] = -M[:3, :3] @ pos
    mats_head.append(M)
write_ring(5, mats_head, f"close-up head+hands+necklace orbit (dist={d_head:.3f})")

cams_arr = np.stack(cams).astype(np.float32)
np.save(os.path.join(out_dir, "cams_w2c.npy"), cams_arr)
json.dump({"take_lengths": [NF_RING] * 4 + [NF_HEAD], "total_frames": len(cams_arr), "rw": RW, "rh": RH}, open(os.path.join(out_dir, "rings_meta.json"), "w"), indent=2)
print(f"Saved cams_w2c.npy: {cams_arr.shape}", flush=True)
