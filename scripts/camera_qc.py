#!/usr/bin/env python3
"""Render a clean, mobile-friendly PNG camera-coverage diagnostic from poses.json / poses_refined.json.
Uses Pillow (PIL) only — no matplotlib required.

Usage:
  python3 camera_qc.py <poses.json> <out.png> [take_lengths_csv]
"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw

COLORS = [
    (37, 99, 235),    # Take 1: blue
    (234, 88, 12),    # Take 2: orange
    (22, 163, 74),    # Take 3: green
    (147, 51, 234),   # Take 4: purple
    (220, 38, 38),    # Take 5: red
    (14, 116, 144),   # Take 6: teal
]


def analyze_poses(poses_path, take_len=243):
    P = json.load(open(poses_path))
    fr = np.array([int(f.split("_")[1].split(".")[0]) for f in P["frames"]])
    E = np.array(P["extrinsics_w2c"], dtype=np.float64)
    C = np.array(P["centers"], dtype=np.float64)
    c0 = np.array(P["subject_centre"], dtype=np.float64)

    take_lens = P.get("take_lengths")
    if take_lens:
        bounds = np.cumsum([0] + list(take_lens))
        take_ids = np.searchsorted(bounds[1:], fr, side="right")
        n_takes = len(take_lens)
    else:
        take_ids = fr // take_len
        n_takes = int(take_ids.max()) + 1

    ring0 = take_ids == 0
    if not ring0.any():
        ring0 = np.ones(len(fr), dtype=bool)
    # Robust 'up' from average camera -Y axis of take 1
    up = (-E[ring0, 1, :3]).mean(0)
    up /= np.linalg.norm(up)
    v0 = C[ring0][0] - c0
    x0 = v0 - (v0 @ up) * up
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(up, x0)

    d = C - c0
    r = np.linalg.norm(d, axis=1).clip(1e-6)
    el = np.degrees(np.arcsin(np.clip((d @ up) / r, -1.0, 1.0)))
    az = np.degrees(np.arctan2(d @ y0, d @ x0)) % 360.0
    hx = d @ x0
    hy = d @ y0

    stats = []
    for t in range(n_takes):
        sel = take_ids == t
        if not sel.any():
            continue
        a_u = np.unwrap(np.radians(az[sel]))
        sweep = float(np.degrees(a_u[-1] - a_u[0]))
        max_gap = float(np.degrees(np.abs(np.diff(a_u)).max())) if sel.sum() > 1 else 0.0
        stats.append({
            "take": t + 1,
            "n": int(sel.sum()),
            "el_min": float(el[sel].min()),
            "el_max": float(el[sel].max()),
            "el_med": float(np.median(el[sel])),
            "sweep_deg": sweep,
            "max_gap_deg": max_gap,
            "dist_min": float(r[sel].min()),
            "dist_max": float(r[sel].max()),
        })
    return {"P": P, "fr": fr, "take_ids": take_ids, "az": az, "el": el, "r": r, "hx": hx, "hy": hy, "stats": stats}


def draw_qc(poses_path, out_png, take_len=243, title=None):
    info = analyze_poses(poses_path, take_len=take_len)
    az, el, tids = info["az"], info["el"], info["take_ids"]
    hx, hy, stats = info["hx"], info["hy"], info["stats"]

    W, H = 1240, 660
    im = Image.new("RGB", (W, H), (250, 250, 252))
    dr = ImageDraw.Draw(im)

    # Header
    hdr = title or f"Camera Coverage QC - {os.path.basename(os.path.dirname(os.path.dirname(poses_path)))}"
    dr.text((24, 14), hdr, fill=(20, 24, 35))

    # Left panel: Azimuth (0..360) x Elevation (-45..+90)
    px0, py0, pw, ph = 70, 56, 680, 420
    dr.rectangle((px0, py0, px0 + pw, py0 + ph), fill=(255, 255, 255), outline=(180, 185, 195), width=2)

    def map_ae(a, e):
        x = px0 + (a / 360.0) * pw
        y = py0 + ((90.0 - e) / 135.0) * ph
        return int(round(x)), int(round(y))

    # Target elevation zone shading
    zones = [
        (65, 90, (240, 249, 255), "Overhead 65-90"),
        (35, 65, (248, 250, 252), "High 35-65"),
        (-10, 15, (240, 253, 244), "Eye -10..15"),
        (-45, -15, (254, 242, 242), "Low -45..-15"),
    ]
    for e_lo, e_hi, col, lbl in zones:
        _, y_hi = map_ae(0, e_hi)
        _, y_lo = map_ae(0, e_lo)
        dr.rectangle((px0 + 1, y_hi, px0 + pw - 1, y_lo), fill=col)
        dr.text((px0 + pw - 108, y_hi + 4), lbl, fill=(110, 120, 135))

    # Grid lines
    for e_tick in (-45, -30, -15, 0, 15, 30, 45, 60, 75, 90):
        _, yy = map_ae(0, e_tick)
        c_line = (160, 165, 175) if e_tick == 0 else (225, 228, 234)
        dr.line((px0, yy, px0 + pw, yy), fill=c_line, width=2 if e_tick == 0 else 1)
        dr.text((22, yy - 6), f"{e_tick:+3d}°", fill=(70, 75, 85))
    for a_tick in (0, 60, 120, 180, 240, 300, 360):
        xx, _ = map_ae(a_tick, 0)
        dr.line((xx, py0, xx, py0 + ph), fill=(225, 228, 234), width=1)
        dr.text((xx - 12, py0 + ph + 8), f"{a_tick}°", fill=(70, 75, 85))
    dr.text((px0 + pw // 2 - 45, py0 + ph + 26), "Azimuth (deg)", fill=(40, 45, 55))

    # Plot trajectories
    for t in sorted(set(tids.tolist())):
        col = COLORS[t % len(COLORS)]
        sel = np.where(tids == t)[0]
        pts_xy = [map_ae(az[i], el[i]) for i in sel]
        for j in range(len(pts_xy) - 1):
            if abs(az[sel[j + 1]] - az[sel[j]]) < 120:  # avoid wraparound line across 0/360
                dr.line((pts_xy[j], pts_xy[j + 1]), fill=col, width=2)
        for x, y in pts_xy:
            dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col, outline=(255, 255, 255))

    # Right panel: Top-down XY orbit view
    rx0, ry0, rw, rh = 800, 56, 410, 410
    rcx, rcy = rx0 + rw // 2, ry0 + rh // 2
    dr.rectangle((rx0, ry0, rx0 + rw, ry0 + rh), fill=(255, 255, 255), outline=(180, 185, 195), width=2)
    rmax = max(float(np.hypot(hx, hy).max()) * 1.18, 0.5)
    rad_px = rw * 0.44
    for frac in (0.5, 1.0):
        rr = int(rad_px * frac)
        dr.ellipse((rcx - rr, rcy - rr, rcx + rr, rcy + rr), outline=(225, 228, 234), width=1)
    dr.line((rx0, rcy, rx0 + rw, rcy), fill=(230, 232, 236))
    dr.line((rcx, ry0, rcx, ry0 + rh), fill=(230, 232, 236))
    dr.ellipse((rcx - 6, rcy - 6, rcx + 6, rcy + 6), fill=(30, 30, 30))
    dr.text((rcx + 8, rcy - 6), "Subject", fill=(40, 40, 40))
    dr.text((rx0 + 10, ry0 + 8), "Top-down orbit (cam 0 = right)", fill=(70, 75, 85))

    for t in sorted(set(tids.tolist())):
        col = COLORS[t % len(COLORS)]
        sel = np.where(tids == t)[0]
        pts_td = [(int(rcx + hx[i] / rmax * rad_px), int(rcy - hy[i] / rmax * rad_px)) for i in sel]
        for j in range(len(pts_td) - 1):
            dr.line((pts_td[j], pts_td[j + 1]), fill=col, width=2)
        for x, y in pts_td:
            dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=col)

    # Bottom summary table
    ty = 528
    for st in stats:
        t = st["take"] - 1
        col = COLORS[t % len(COLORS)]
        dr.rectangle((30, ty + 2, 44, ty + 14), fill=col)
        txt = (f"Take {st['take']} (n={st['n']}):  elev {st['el_min']:+.1f}° .. {st['el_max']:+.1f}° "
               f"(med {st['el_med']:+.1f}°)   |   sweep {st['sweep_deg']:+.0f}°   |   "
               f"max gap {st['max_gap_deg']:.1f}°   |   dist {st['dist_min']:.2f}-{st['dist_max']:.2f}")
        dr.text((54, ty), txt, fill=(25, 30, 40))
        ty += 22

    im.save(out_png)
    return stats


if __name__ == "__main__":
    poses_path, out_png = sys.argv[1], sys.argv[2]
    tlen = int(sys.argv[3]) if len(sys.argv) > 3 else 243
    stats = draw_qc(poses_path, out_png, take_len=tlen)
    print(json.dumps(stats, indent=2))
