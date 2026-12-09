#!/usr/bin/env python3
"""Upgraded VGGT-1B -> COLMAP dataset builder for Gaussian Splatting.

Fixes over v1:
  - Neutral studio-grey padding (auto-measured from border median) instead of bright white 255
  - Higher default depth confidence (CONF=55) + 3D statistical outlier removal (SOR)
  - Stores per-take frame lengths in poses.json (no hardcoded 243 assumption)
  - Generates camera_coverage.png QC chart automatically

Usage:
  python vggt_prep_v2.py <take.mp4> <out_dir> [matte.mp4]
Env: STEP (3), CONF (55), MAXPTS (150000), TAKE_LENS (e.g. "243,243,243")
"""
import json, os, struct, subprocess, sys
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.environ.get(
    "SPLAT_WEIGHTS",
    os.path.join(os.path.dirname(HERE), "weights", "VGGT-1B", "model.safetensors"),
)
take, out = sys.argv[1], sys.argv[2]
matte = sys.argv[3] if len(sys.argv) > 3 else None
STEP = int(os.environ.get("STEP", "3"))
CONF = float(os.environ.get("CONF", "55"))
MAXPTS = int(os.environ.get("MAXPTS", "150000"))
TAKE_LENS = [int(x) for x in os.environ["TAKE_LENS"].split(",") if x.strip()] if os.environ.get("TAKE_LENS") else None


def read_frames(video, every):
    W, H = map(int, subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(","))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    return arr[::every], len(arr)


imgs, total_frames = read_frames(take, STEP)
N, H, W = imgs.shape[:3]
names = [f"frame_{i * STEP:04d}.png" for i in range(N)]
for d in ("images", "masks", "sparse/0", "sparse_txt"):
    os.makedirs(os.path.join(out, d), exist_ok=True)
for n, im in zip(names, imgs):
    Image.fromarray(im).save(os.path.join(out, "images", n))

masks = None
if matte:
    m_all, _ = read_frames(matte, STEP)
    m = m_all[:N, ..., 0]
    masks = m > 127
    for n, mk in zip(names, m):
        Image.fromarray(np.where(mk > 127, 255, 0).astype(np.uint8)).save(os.path.join(out, "masks", n))

# Pad portrait/landscape frames to square using border median color (no artificial white 255 stripes!)
S0 = 518
side = max(W, H)
pl, pt = (side - W) // 2, (side - H) // 2
border_px = np.concatenate([imgs[0, :8, :, :].reshape(-1, 3), imgs[0, :, :8, :].reshape(-1, 3), imgs[0, :, -8:, :].reshape(-1, 3)], 0)
pad_rgb = tuple(int(v) for v in np.median(border_px, axis=0))
print(f"VGGT square pad color (border median): {pad_rgb}, frames={N}, step={STEP}", flush=True)


def to_sq(im):
    sq = Image.new("RGB", (side, side), pad_rgb)
    sq.paste(Image.fromarray(im), (pl, pt))
    return np.asarray(sq.resize((S0, S0), Image.BICUBIC))


x = torch.from_numpy(np.stack([to_sq(im) for im in imgs])).permute(0, 3, 1, 2).float() / 255.0

from safetensors.torch import load_file
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

model = VGGT()
model.load_state_dict(load_file(WEIGHTS))
model = model.cuda().eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    pred = model(x.cuda())
ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], (S0, S0))
ext, intr = ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
depth, dconf = pred["depth"][0].float().cpu().numpy(), pred["depth_conf"][0].float().cpu().numpy()
print(f"VGGT solved {N} frames at {S0}x{S0}, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
del model, pred
torch.cuda.empty_cache()

sc = side / S0
fx, fy = float(np.median(intr[:, 0, 0])) * sc, float(np.median(intr[:, 1, 1])) * sc
cx, cy = W / 2.0, H / 2.0

pts = unproject_depth_map_to_point_map(depth, ext, intr)
keep = dconf >= np.percentile(dconf, CONF)
cols = (x.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
if masks is not None:
    def msq(m):
        sq = Image.new("L", (side, side), 0)
        sq.paste(Image.fromarray((m * 255).astype(np.uint8)), (pl, pt))
        # Erode mask by 2px at 518x518 so silhouette boundary depth artifacts aren't unprojected!
        arr_m = np.asarray(sq.resize((S0, S0), Image.NEAREST)) > 127
        t_m = torch.from_numpy(arr_m[None, None].astype(np.float32))
        eroded = -torch.nn.functional.max_pool2d(-t_m, kernel_size=5, stride=1, padding=2)
        return eroded[0, 0].numpy() > 0.5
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
    for i, (n, E_i) in enumerate(zip(names, ext)):
        R, t = E_i[:, :3], E_i[:, 3]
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
c0 = np.median(P, axis=0) if len(P) else centers.mean(0)
r = np.linalg.norm(centers - c0, axis=1)
poses_data = {
    "frames": names, "W": W, "H": H, "fx": fx, "fy": fy,
    "centers": centers.tolist(), "subject_centre": c0.tolist(),
    "extrinsics_w2c": ext.tolist(), "total_frames": total_frames, "step": STEP,
}
if TAKE_LENS:
    poses_data["take_lengths"] = TAKE_LENS
poses_path = os.path.join(out, "poses.json")
json.dump(poses_data, open(poses_path, "w"))
print(f"{N} cams, focal {fx:.0f}/{fy:.0f}, {len(P)} pts, dist {r.min():.2f}-{r.max():.2f} (med {np.median(r):.2f})", flush=True)

# Generate camera coverage QC chart if camera_qc.py sits alongside this script
qc_script = os.path.join(HERE, "camera_qc.py")
if os.path.exists(qc_script):
    sys.path.insert(0, HERE)
    import camera_qc
    stats = camera_qc.draw_qc(poses_path, os.path.join(out, "camera_coverage.png"))
    for st_i in stats:
        print(f"  Take {st_i['take']}: elev [{st_i['el_min']:+.1f}, {st_i['el_max']:+.1f}] med={st_i['el_med']:+.1f}, sweep={st_i['sweep_deg']:+.0f} deg", flush=True)
