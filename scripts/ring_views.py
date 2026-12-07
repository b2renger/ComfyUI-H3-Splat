#!/usr/bin/env python3
"""Render splats from the same rings of heights, side by side, to compare coverage (e.g. the top of the head).
  source apps/splat/env.sh; apps/splat/venv/bin/python tools/splat/ring_views.py <out prefix> <label=splat.ply:data dir> ...
Each splat uses its own VGGT frame: up = normal of its eye-level ring (env RING=last frame of the ring, default 242),
centre = subject centre, distance = median ring radius. Writes <prefix>.mp4 (rings at env ELEVS, default 0,35,65)
and <prefix>_top.png (12 views at 65 deg + 4 near-overhead views at 85 deg)."""
import json, math, os, subprocess, sys
import numpy as np
import torch
import gsplat
from PIL import Image, ImageDraw

dev = "cuda"
out = sys.argv[1]
RING = int(os.environ.get("RING", 242))
ELEVS = [float(e) for e in os.environ.get("ELEVS", "0,35,65").split(",")]
NV = int(os.environ.get("NV", 48))


def load_ply(path):
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            l = f.readline().decode().strip()
            if l.startswith("element vertex"): n = int(l.split()[-1])
            if l.startswith("property"): names.append(l.split()[-1])
            if l == "end_header": break
        A = np.frombuffer(f.read(), np.float32).reshape(n, len(names))
    col = {k: i for i, k in enumerate(names)}
    g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
    rest = sorted([k for k in names if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
    nr = len(rest) // 3
    sh0 = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    shN = g(*rest).reshape(n, 3, nr).transpose(1, 2) if nr else torch.zeros(n, 0, 3, device=dev)
    deg = int(round(math.sqrt(nr + 1))) - 1
    return dict(means=g("x", "y", "z"), quats=g("rot_0", "rot_1", "rot_2", "rot_3"), scales=torch.exp(g("scale_0", "scale_1", "scale_2")),
                opac=torch.sigmoid(g("opacity")[:, 0]), sh=torch.cat([sh0, shN], 1), deg=deg)


def frame_of(data):
    P = json.load(open(f"{data}/poses.json"))
    fr = np.array([int(f.split("_")[1][:4]) for f in P["frames"]])
    E = np.array(P["extrinsics_w2c"]); C = np.array(P["centers"])
    ring = fr <= RING
    c0 = np.array(P["subject_centre"])
    _, _, vt = np.linalg.svd(C[ring] - C[ring].mean(0))
    up = vt[2]
    if up @ (-E[ring, 1, :3].mean(0)) < 0: up = -up  # agree with the cameras' up (image y is down)
    v0 = C[0] - c0; x0 = v0 - (v0 @ up) * up; x0 /= np.linalg.norm(x0)
    y0 = np.cross(up, x0)
    dist = float(np.median(np.linalg.norm(C[ring] - c0, axis=1)))
    K = np.array([[P["fx"], 0, P["W"] / 2], [0, P["fy"], P["H"] / 2], [0, 0, 1]], np.float32)
    return dict(c0=c0, up=up, x0=x0, y0=y0, dist=dist, K=K, W=P["W"], H=P["H"])


def view(F, az, el):
    a, e = math.radians(az), math.radians(min(el, 89.0))
    d = math.cos(e) * (math.cos(a) * F["x0"] + math.sin(a) * F["y0"]) + math.sin(e) * F["up"]
    pos = F["c0"] + F["dist"] * d
    z = F["c0"] - pos; z /= np.linalg.norm(z)
    ref = F["up"] if el < 89 else -(math.cos(a) * F["x0"] + math.sin(a) * F["y0"])
    x = np.cross(z, ref); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4, dtype=np.float32); M[:3, :3] = np.stack([x, y, z]); M[:3, 3] = -M[:3, :3] @ pos
    return torch.tensor(M, device=dev)


OUT_WH = None  # all splats render at the first one's size (same field of view), so different-res splats compare side by side


def render(S, F, az, el):
    bg = torch.full((1, 3), 0.59, device=dev)
    w, h = OUT_WH or (F["W"], F["H"])
    K = np.array(F["K"]) * np.array([[w / F["W"]], [h / F["H"]], [1]])
    img, _, _ = gsplat.rasterization(S["means"], S["quats"], S["scales"], S["opac"], S["sh"], view(F, az, el)[None],
                                     torch.tensor(K, dtype=torch.float32, device=dev)[None], w, h, sh_degree=S["deg"], backgrounds=bg, packed=False)
    return (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def label(im, t):
    p = Image.fromarray(im); d = ImageDraw.Draw(p); d.rectangle((0, 0, 8 + 7 * len(t), 16), fill="black"); d.text((3, 2), t, fill="yellow")
    return np.asarray(p)


items = []
for arg in sys.argv[2:]:
    lab, rest = arg.split("=", 1); ply, data = rest.split(":", 1)
    items.append((lab, load_ply(ply), frame_of(data)))
OUT_WH = (int(os.environ["OUTW"]), int(os.environ["OUTH"])) if os.environ.get("OUTW") else (items[0][2]["W"], items[0][2]["H"])

with torch.no_grad():
    frames = []
    for el in ELEVS:
        for i in range(NV):
            az = 360 * i / NV
            frames.append(np.concatenate([label(render(S, F, az, el), f"{lab} height {el:.0f}") for lab, S, F in items], 1))
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "16", "-i", "-",
                          "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out + ".mp4"], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    rows = []
    for lab, S, F in items:
        tiles = [label(render(S, F, az, 65), f"{lab} {az:.0f}/65") for az in range(0, 360, 60)] + \
                [label(render(S, F, az, 85), f"{lab} {az:.0f}/85") for az in (0, 180)]
        rows.append(np.concatenate([np.asarray(Image.fromarray(t).resize((t.shape[1] // 2, t.shape[0] // 2), Image.LANCZOS)) for t in tiles], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out + "_top.png")
print(out + ".mp4", out + "_top.png")
