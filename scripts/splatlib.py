"""Shared splat helpers (run with apps/splat/venv): load a 3DGS .ply, the subject frame from VGGT poses.json, look-at cameras, render."""
import json, math
import numpy as np
import torch
import gsplat

dev = "cuda"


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
                opac=torch.sigmoid(g("opacity")[:, 0]), sh=torch.cat([sh0, shN], 1), deg=deg, n=n)


def frame_of(data, ring_last=242):
    """Subject frame from poses.json: up = normal of the eye-level ring (frames <= ring_last), x0 = towards camera 0."""
    P = json.load(open(f"{data}/poses.json"))
    fr = np.array([int(f.split("_")[1][:4]) for f in P["frames"]])
    E = np.array(P["extrinsics_w2c"]); C = np.array(P["centers"])
    ring = fr <= ring_last
    c0 = np.array(P["subject_centre"])
    _, _, vt = np.linalg.svd(C[ring] - C[ring].mean(0))
    up = vt[2]
    if up @ (-E[ring, 1, :3].mean(0)) < 0: up = -up  # agree with the cameras' up (image y is down)
    v0 = C[0] - c0; x0 = v0 - (v0 @ up) * up; x0 /= np.linalg.norm(x0)
    y0 = np.cross(up, x0)
    dist = float(np.median(np.linalg.norm(C[ring] - c0, axis=1)))
    return dict(c0=c0, up=up, x0=x0, y0=y0, dist=dist, W=P["W"], H=P["H"], fx=P["fx"], fy=P["fy"])


def orbit_cam(F, az, el, dist=None, target=None):
    """World->camera (OpenCV) for a camera at angle az / height el (deg) round target, looking at it."""
    t = F["c0"] if target is None else np.asarray(target, float)
    a, e = math.radians(az), math.radians(max(-89.0, min(89.0, el)))
    hz = math.cos(a) * F["x0"] + math.sin(a) * F["y0"]
    pos = t + (dist or F["dist"]) * (math.cos(e) * hz + math.sin(e) * F["up"])
    z = t - pos; z /= np.linalg.norm(z)
    x = np.cross(z, F["up"]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4, dtype=np.float32); M[:3, :3] = np.stack([x, y, z]); M[:3, 3] = -M[:3, :3] @ pos
    return M


def render(S, M, K, w, h, bg=(0.59, 0.59, 0.59)):
    img, _, _ = gsplat.rasterization(S["means"], S["quats"], S["scales"], S["opac"], S["sh"], torch.tensor(M, device=dev)[None],
                                     torch.tensor(K, dtype=torch.float32, device=dev)[None], w, h, sh_degree=S["deg"],
                                     backgrounds=torch.tensor([bg], dtype=torch.float32, device=dev), packed=False)
    return (img[0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
