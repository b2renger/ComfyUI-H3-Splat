#!/usr/bin/env python3
"""Render depth-clay (default) or RGB 3D camera-trajectory guide videos + frame-0 layout stills
from a trained or coarse Take-1 splat, for exact geometric camera control in MiniMax H3 Ref2VA.

Usage:
  python camera_guides.py <splat.ply> <poses.json> <out_dir>
Env:
  NF (124), GUIDE_H (480), MODE (depth_clay | rgb),
  HIGH_EL (45), OVER_LO (65), OVER_HI (84), LOW_EL (-42), START_AZ (-50)
Writes:
  <out_dir>/guide_{high,overhead,low}.mp4 (lightweight ~320x480 for <Video 1>)
  <out_dir>/f0_{high,overhead,low}.png (768x1152 layout stills for H3 Image Edit target-angle anchors)
  <out_dir>/cams_{high,overhead,low}.npy
"""
import json, math, os, subprocess, sys
import numpy as np
import torch
import gsplat
from PIL import Image

ply_path, poses_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
E = os.environ.get
NF = int(E("NF", "124"))
GUIDE_H = int(E("GUIDE_H", "480"))
MODE = E("MODE", "depth_clay").lower()
HIGH_EL = float(E("HIGH_EL", "45.0"))
OVER_LO = float(E("OVER_LO", "65.0"))
OVER_HI = float(E("OVER_HI", "84.0"))
LOW_EL = float(E("LOW_EL", "-42.0"))
START_AZ = float(E("START_AZ", "-50.0"))
dev = "cuda"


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
        n=n,
    )


S = load_ply(ply_path)
P = json.load(open(poses_path))
W, H = P["W"], P["H"]
fr = np.array([int(f.split("_")[1].split(".")[0]) for f in P["frames"]])
Em = np.array(P["extrinsics_w2c"], dtype=np.float64)
C = np.array(P["centers"], dtype=np.float64)
ring0_end = (P["take_lengths"][0] - 1) if P.get("take_lengths") else 242
ring0 = fr <= ring0_end
if not ring0.any():
    ring0 = np.ones(len(fr), dtype=bool)
up = (-Em[ring0, 1, :3]).mean(0)
up /= np.linalg.norm(up)
solid = S["means"][S["opac"] > 0.4].cpu().numpy()
c0 = np.median(solid, axis=0) if len(solid) else np.array(P["subject_centre"])
v0 = C[ring0][0] - c0
x0 = v0 - (v0 @ up) * up
x0 /= np.linalg.norm(x0)
y0 = np.cross(up, x0)
dist = float(np.median(np.linalg.norm(C[ring0] - c0, axis=1)))


def cam_mat(az_deg, el_deg, d_scale=1.0):
    a, e = math.radians(az_deg), math.radians(max(-88.0, min(88.0, el_deg)))
    hz = math.cos(a) * x0 + math.sin(a) * y0
    pos = c0 + (dist * d_scale) * (math.cos(e) * hz + math.sin(e) * up)
    z = c0 - pos
    z /= np.linalg.norm(z)
    ref = up if abs(el_deg) < 86.0 else -hz
    x = np.cross(z, ref)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = np.stack([x, y, z])
    M[:3, 3] = -M[:3, :3] @ pos
    return M


gw = max(256, int(round((W / H) * GUIDE_H / 32)) * 32)
gh = GUIDE_H
fw = max(512, int(round((W / H) * 1152 / 32)) * 32)
fh = 1152
K_g = torch.tensor([[P["fx"] * gw / W, 0, gw / 2.0], [0, P["fy"] * gh / H, gh / 2.0], [0, 0, 1.0]], dtype=torch.float32, device=dev)
K_f = torch.tensor([[P["fx"] * fw / W, 0, fw / 2.0], [0, P["fy"] * fh / H, fh / 2.0], [0, 0, 1.0]], dtype=torch.float32, device=dev)
bg = torch.full((1, 3), 0.59, device=dev)
dummy_c = torch.ones((S["n"], 3), device=dev)


def render_one(M_np, Km, rw, rh, mode):
    M = torch.tensor(M_np, dtype=torch.float32, device=dev)[None]
    if mode == "depth_clay":
        ed, alpha, _ = gsplat.rasterization(
            S["means"], S["quats"], S["scales"], S["opac"], dummy_c,
            M, Km[None], rw, rh, sh_degree=None, render_mode="ED",
            rasterize_mode="antialiased", packed=False,
        )
        d = ed[0, ..., 0]
        a = alpha[0, ..., 0].clamp(0, 1)
        sel = a > 0.3
        if sel.any():
            d_lo, d_hi = torch.quantile(d[sel], 0.02), torch.quantile(d[sel], 0.98)
            norm = (1.0 - (d - d_lo) / (d_hi - d_lo).clamp_min(1e-4)).clamp(0, 1)
            shade = 0.28 + 0.62 * norm
        else:
            shade = torch.full_like(d, 0.59)
        img = shade * a + 0.59 * (1.0 - a)
        return (img[..., None].repeat(1, 1, 3).clamp(0, 1) * 255).byte().cpu().numpy()
    rgb, _, _ = gsplat.rasterization(
        S["means"], S["quats"], S["scales"], S["opac"], S["sh"],
        M, Km[None], rw, rh, sh_degree=S["deg"], backgrounds=bg,
        rasterize_mode="antialiased", packed=False,
    )
    return (rgb[0].clamp(0, 1) * 255).byte().cpu().numpy()


presets = {
    "high": [cam_mat(START_AZ - 360.0 * i / NF, HIGH_EL, 0.96) for i in range(NF)],
    "overhead": [cam_mat(-360.0 * i / NF, OVER_LO + (OVER_HI - OVER_LO) * math.sin(math.pi * i / NF), 0.85) for i in range(NF)],
    "low": [cam_mat(START_AZ - 360.0 * i / NF, LOW_EL - 6.0 * math.sin(math.pi * i / NF), 1.04) for i in range(NF)],
}

with torch.no_grad():
    for name, mats in presets.items():
        np.save(os.path.join(out_dir, f"cams_{name}.npy"), np.stack(mats))
        # Save high-res RGB frame 0 for H3 Image Edit layout lock
        f0_rgb = render_one(mats[0], K_f, fw, fh, "rgb")
        Image.fromarray(f0_rgb).save(os.path.join(out_dir, f"f0_{name}.png"))
        # Render lightweight guide video in requested mode (depth_clay avoids muddy color leakage!)
        out_mp4 = os.path.join(out_dir, f"guide_{name}.mp4")
        proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{gw}x{gh}", "-r", "24", "-i", "-",
             "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", out_mp4],
            stdin=subprocess.PIPE,
        )
        for M_np in mats:
            proc.stdin.write(render_one(M_np, K_g, gw, gh, MODE).tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"guide_{name}: {NF} frames @ {gw}x{gh} ({MODE}) + f0 @ {fw}x{fh}", flush=True)
