#!/usr/bin/env python3
"""Render a splat along its takes' whole camera path (both orbit rings), as smooth videos for a video refine pass.
  source apps/splat/env.sh; apps/splat/venv/bin/python tools/splat/render_path.py <splat.ply> <data dir> <out dir> [ring length 243]
Cameras: the VGGT key cameras (poses.json, every 3rd frame) with the frames between them interpolated (lerp centre,
slerp rotation) inside each ring; a ring's last frames hold its last key camera (no interpolation across rings).
Writes <out>/ring<N>.mp4 (colour on grey 0.59) and <out>/ring<N>_a.mp4 (alpha), poses.json size, 24 fps, and <out>/cams_w2c.npy:
the exact world->camera matrix of every rendered frame (rings in order), so a fine-tune on all frames uses the same cameras.
env HEAD=1: one more ring (ring<N+1>) of the same length, a close orbit round the head (head + shoulders fill the frame,
8 deg above eye level), for a face-detail refine; HEAD_FILL (0.42) = head height / frame height."""
import json, os, subprocess, sys
import numpy as np
import torch
import gsplat
from scipy.spatial.transform import Rotation, Slerp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splatlib

ply, data, out = sys.argv[1:4]
RING = int(sys.argv[4]) if len(sys.argv) > 4 else 243
os.makedirs(out, exist_ok=True)
P = json.load(open(os.path.join(data, "poses.json")))
W, H = P["W"], P["H"]
K = torch.tensor([[P["fx"], 0, W / 2], [0, P["fy"], H / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")
idx = np.array([int(n.split("_")[1].split(".")[0]) for n in P["frames"]])
E = np.array(P["extrinsics_w2c"], dtype=np.float64)                    # (n, 3, 4) world -> camera
R, t = E[:, :, :3], E[:, :, 3]
C = -np.einsum("nji,nj->ni", R, t)                                       # camera centres
S = splatlib.load_ply(ply)
bg = torch.full((1, 3), 0.59, device="cuda")
nring = int(idx.max()) // RING + 1
cams = []


def writer(path, fmt):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                             "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p" if fmt == "rgb24" else "gray", path], stdin=subprocess.PIPE)


with torch.no_grad():
    for r in range(nring):
        sel = np.where((idx >= r * RING) & (idx < (r + 1) * RING))[0]
        ki = idx[sel]
        frames = np.arange(r * RING, (r + 1) * RING)
        fq = np.clip(frames, ki[0], ki[-1]).astype(np.float64)
        rots = Slerp(ki.astype(np.float64), Rotation.from_matrix(R[sel]))(fq).as_matrix()
        cen = np.stack([np.interp(fq, ki, C[sel, j]) for j in range(3)], 1)
        wc, wa = writer(os.path.join(out, f"ring{r + 1}.mp4"), "rgb24"), writer(os.path.join(out, f"ring{r + 1}_a.mp4"), "gray")
        for Rf, cf in zip(rots, cen):
            M = torch.eye(4, device="cuda")
            M[:3, :3] = torch.tensor(Rf, dtype=torch.float32, device="cuda")
            M[:3, 3] = torch.tensor(-Rf @ cf, dtype=torch.float32, device="cuda")
            cams.append(M.cpu().numpy())
            img, alpha, _ = gsplat.rasterization(S["means"], S["quats"], S["scales"], S["opac"], S["sh"], M[None], K[None], W, H,
                                                 sh_degree=S["deg"], backgrounds=bg, packed=False)
            wc.stdin.write((img[0].clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
            wa.stdin.write((alpha[0, ..., 0].clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
        for w in (wc, wa):
            w.stdin.close(); w.wait()
        print(f"ring {r + 1}: frames {frames[0]}-{frames[-1]}, keys {ki[0]}-{ki[-1]} ({len(ki)}), {W}x{H}", flush=True)
if os.environ.get("HEAD") == "1":   # close orbit round the head: the splat's own body axis gives the head's place and size
    F = splatlib.frame_of(data, RING - 1)
    m = S["means"][S["opac"].reshape(-1) > 0.5].cpu().numpy()
    hgt = (m - F["c0"]) @ F["up"]
    lo, hi = np.percentile(hgt, [0.5, 99.5]); head_h = 0.17 * (hi - lo)
    band = m[hgt > hi - head_h]
    flat = band - np.outer((band - F["c0"]) @ F["up"], F["up"])          # top band dropped onto the plane through c0
    hc = np.median(flat, 0) + F["up"] * (hi - 0.5 * head_h)                 # head centre: median of the band, half a head below the top
    d = head_h / float(os.environ.get("HEAD_FILL", 0.42)) * P["fy"] / H
    wc, wa = writer(os.path.join(out, f"ring{nring + 1}.mp4"), "rgb24"), writer(os.path.join(out, f"ring{nring + 1}_a.mp4"), "gray")
    with torch.no_grad():
        for i in range(RING):
            M = torch.tensor(splatlib.orbit_cam(F, 360.0 * i / RING, 8.0, d, hc), dtype=torch.float32, device="cuda")
            cams.append(M.cpu().numpy())
            img, alpha, _ = gsplat.rasterization(S["means"], S["quats"], S["scales"], S["opac"], S["sh"], M[None], K[None], W, H,
                                                 sh_degree=S["deg"], backgrounds=bg, packed=False)
            wc.stdin.write((img[0].clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
            wa.stdin.write((alpha[0, ..., 0].clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
    for w in (wc, wa):
        w.stdin.close(); w.wait()
    print(f"ring {nring + 1}: head orbit, head height {head_h:.3f}, distance {d:.3f}, {W}x{H}", flush=True)
np.save(os.path.join(out, "cams_w2c.npy"), np.stack(cams).astype(np.float32))
