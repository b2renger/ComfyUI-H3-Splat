#!/usr/bin/env python3
"""Orbit take -> COLMAP dataset for splat training (Brush), camera poses from VGGT-1B.
  apps/splat/venv/bin/python tools/splat/vggt_colmap.py <take.mp4> <out dir> [matte.mp4]   env STEP (3), CONF (40), MAXPTS (150000)
Writes <out>/images/*.png (full-res frames), <out>/masks/*.png (white = keep, from the matte video),
<out>/sparse/0/{cameras,images,points3D}.bin + the same as text in <out>/sparse_txt, and <out>/poses.json.
Frames are fed to VGGT whole (aspect kept, sides on the 14-px grid), so no crop/pad shifts the principal point."""
import json, os, struct, subprocess, sys
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS = os.environ.get("SPLAT_WEIGHTS", os.path.join(ROOT, "apps/splat/weights/VGGT-1B/model.safetensors"))
take, out = sys.argv[1], sys.argv[2]
matte = sys.argv[3] if len(sys.argv) > 3 else None
STEP, CONF, MAXPTS = int(os.environ.get("STEP", 3)), float(os.environ.get("CONF", 40)), int(os.environ.get("MAXPTS", 150000))


def frames(video, every):
    W, H = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
                                   capture_output=True, text=True).stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    return arr[::every]


imgs = frames(take, STEP)
if np.abs(imgs[-1].astype(int) - imgs[0].astype(int)).mean() < 6:  # orbit closes on the start view: drop the duplicate
    imgs = imgs[:-1]
N, H, W = imgs.shape[:3]
names = [f"frame_{i * STEP:04d}.png" for i in range(N)]
for d in ("images", "masks", "sparse/0", "sparse_txt"):
    os.makedirs(os.path.join(out, d), exist_ok=True)
for n, im in zip(names, imgs):
    Image.fromarray(im).save(os.path.join(out, "images", n))
masks = None
if matte:
    m = frames(matte, STEP)[:N, ..., 0]
    masks = m > 127
    for n, mk in zip(names, m):
        Image.fromarray(np.where(mk > 127, 255, 0).astype(np.uint8)).save(os.path.join(out, "masks", n))

# VGGT input: frame padded to a centred square (VGGT is trained on width >= height), 518 px; padding keeps the
# frame centre as the principal point, one scale factor maps back to full res
S0 = 518
side = max(W, H)
pl, pt = (side - W) // 2, (side - H) // 2
padv = int(os.environ.get("PAD", 255))


def to_sq(im):
    sq = Image.new("RGB", (side, side), (padv, padv, padv))
    sq.paste(Image.fromarray(im), (pl, pt))
    return np.asarray(sq.resize((S0, S0), Image.BICUBIC))


vw = vh = S0
x = torch.from_numpy(np.stack([to_sq(im) for im in imgs])).permute(0, 3, 1, 2).float() / 255

from safetensors.torch import load_file
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

model = VGGT()
model.load_state_dict(load_file(WEIGHTS))
model = model.cuda().eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    pred = model(x.cuda())
ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], (vh, vw))
ext, intr = ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
depth, dconf = pred["depth"][0].float().cpu().numpy(), pred["depth_conf"][0].float().cpu().numpy()
print(f"VGGT on {N} frames at {vw}x{vh}, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
del model, pred
torch.cuda.empty_cache()

# one shared pinhole camera at full frame size (median of VGGT's per-frame focal)
sc = side / S0
fx, fy = float(np.median(intr[:, 0, 0])) * sc, float(np.median(intr[:, 1, 1])) * sc
cx, cy = W / 2, H / 2

# points: confident depth, on the person when masks exist
pts = unproject_depth_map_to_point_map(depth, ext, intr)  # (N, vh, vw, 3)
keep = dconf >= np.percentile(dconf, CONF)
cols = (x.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
if masks is not None:
    def msq(m):
        sq = Image.new("L", (side, side), 0)
        sq.paste(Image.fromarray((m * 255).astype(np.uint8)), (pl, pt))
        return np.asarray(sq.resize((S0, S0), Image.NEAREST)) > 127
    mk = np.stack([msq(m) for m in masks])
    keep &= mk
P, C = pts[keep], cols[keep]
if len(P) > MAXPTS:
    sel = np.random.default_rng(0).choice(len(P), MAXPTS, replace=False)
    P, C = P[sel], C[sel]


def qvec(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    xq = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2 * np.sign(R[2, 1] - R[1, 2] or 1)
    yq = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2 * np.sign(R[0, 2] - R[2, 0] or 1)
    zq = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2 * np.sign(R[1, 0] - R[0, 1] or 1)
    q = np.array([w, xq, yq, zq])
    return q / np.linalg.norm(q)


sp, st = os.path.join(out, "sparse/0"), os.path.join(out, "sparse_txt")
with open(f"{st}/cameras.txt", "w") as f:
    f.write(f"1 PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n")
with open(f"{sp}/cameras.bin", "wb") as f:
    f.write(struct.pack("<Q", 1) + struct.pack("<iiQQ", 1, 1, W, H) + struct.pack("<4d", fx, fy, cx, cy))
centers = []
with open(f"{st}/images.txt", "w") as ft, open(f"{sp}/images.bin", "wb") as fb:
    fb.write(struct.pack("<Q", N))
    for i, (n, E) in enumerate(zip(names, ext)):
        R, t = E[:, :3], E[:, 3]
        q = qvec(R)
        centers.append((-R.T @ t).tolist())
        ft.write(f"{i + 1} {' '.join(map(str, q))} {' '.join(map(str, t))} 1 {n}\n\n")
        fb.write(struct.pack("<i4d3di", i + 1, *q, *t, 1) + n.encode() + b"\0" + struct.pack("<Q", 0))
with open(f"{st}/points3D.txt", "w") as ft, open(f"{sp}/points3D.bin", "wb") as fb:
    fb.write(struct.pack("<Q", len(P)))
    for i, (p, c) in enumerate(zip(P, C)):
        ft.write(f"{i + 1} {p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]} 0\n")
        fb.write(struct.pack("<Q3d3BdQ", i + 1, *map(float, p), *map(int, c), 0.0, 0))

centers = np.array(centers)
c0 = P.mean(0) if len(P) else centers.mean(0)
r = np.linalg.norm(centers - c0, axis=1)
json.dump({"frames": names, "W": W, "H": H, "fx": fx, "fy": fy, "centers": centers.tolist(), "subject_centre": c0.tolist(),
           "extrinsics_w2c": ext.tolist()}, open(os.path.join(out, "poses.json"), "w"))
# how much of a circle did the cameras cover? angle of each centre around the subject in the best-fit orbit plane
u, s_, vt = np.linalg.svd(centers - centers.mean(0))
a = np.degrees(np.unwrap(np.arctan2((centers - centers.mean(0)) @ vt[1], (centers - centers.mean(0)) @ vt[0])))
np.save(os.path.join(out, "orbit_angles.npy"), a)
print(f"{N} cameras, focal {fx:.0f}/{fy:.0f} px, {len(P)} points; camera distance {r.min():.2f}-{r.max():.2f} (median {np.median(r):.2f}); "
      f"swept {abs(a[-1] - a[0]):.0f} deg, largest step {np.abs(np.diff(a)).max():.1f} deg")
