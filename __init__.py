"""ComfyUI-H3-Splat v2: Full-sphere H3 Gaussian Splat nodes inside ComfyUI.

Major upgrades over v1:
  - H3TrainGaussianSplat: supports up to 6 rings, neutral-padded VGGT v2 + Camera Coverage QC chart,
    MCMC 3DGS (default) / 2DGS / AbsGrad Default, SH=1 + antialiased + alpha/scale/opacity reg + SOR,
    saves poses_refined.json and exports upright SH=1 splat_upright.ply (+ ply_path output).
  - H3SplatCameraGuides (NEW): renders depth-clay 3D camera guide videos (<Video 1>) and frame-0 layout
    stills from a coarse splat so Ref2VA + AddGuide hits exact +45°, +75-85° overhead, and -42° floorless
    underneath angles without muddy color leakage.
  - H3SplatReferenceViews: uses poses_refined.json, outputs front/right/back/left, sharp face crop,
    6-angle face grid, and 4-angle full-body sheet in one node.
  - H3RenderSplatOrbit: reads saved poses_refined.json (fixes v1 pose mismatch), outputs exact 124-frame
    H3-grid rings + waving (-15..+25°) close-up head/hands ring + optional floorless under-dome ring.
  - H3FinetuneSplat: accepts external BiRefNet mattes (matte_1..6) so floaters are erased instead of
    baked in, runs MCMC 3DGS with full SH=1 upright PLY export.
"""
import json, os, re, shutil, signal, subprocess, sys, sysconfig, threading, time

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import comfy.utils
import folder_paths

from . import h3_portable

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_SUB = "h3splat"
# b2renger fork: VGGT-1B is read from models/vggt/VGGT-1B/ (a `vggt` entry in extra_model_paths.yaml
# works too), so the 5 GB weight sits with the other models instead of inside the pack.
if "vggt" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("vggt", os.path.join(folder_paths.models_dir, "vggt"))
WEIGHTS = h3_portable.vggt_weights(folder_paths.models_dir, HERE)
RUNNER = os.path.join(HERE, "run_script.py")
FFMPEG = h3_portable.FFMPEG


def _script(name):
    """Command that runs scripts/<name> through run_script.py (sys.path + ffmpeg without PATH)."""
    return [sys.executable, RUNNER, os.path.join(HERE, "scripts", name)]


def _prebuilt_gsplat():
    """The fork ships gsplat's CUDA module prebuilt (lib/gsplat/csrc<EXT_SUFFIX>) for Windows,
    Python 3.12, torch 2.8 + CUDA 12.8; when it matches this Python nothing is compiled."""
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    return bool(suffix) and os.path.exists(os.path.join(HERE, "lib", "gsplat", "csrc" + suffix))


def _mp4(files, label):
    lst = files[1] if isinstance(files, (list, tuple)) and len(files) == 2 and isinstance(files[1], list) else files
    vids = [f for f in lst if str(f).endswith(".mp4") and "-audio" not in os.path.basename(str(f))]
    if not vids:
        raise ValueError(f"{label}: no .mp4 in {lst}; connect Video Combine (video/h264-mp4)")
    return vids[-1]


def _ensure_weights():
    if os.path.exists(WEIGHTS):
        return
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    print("[H3 Splat] downloading VGGT-1B weights (facebook/VGGT-1B, ~5 GB, CC-BY-NC 4.0)...", flush=True)
    from huggingface_hub import hf_hub_download
    for f in ("model.safetensors", "config.json"):
        hf_hub_download("facebook/VGGT-1B", f, local_dir=os.path.dirname(WEIGHTS))


def _find_cuda():
    cands = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    tv = (torch.version.cuda or "").split(".")
    if tv[0]:
        cands += [f"/usr/local/cuda-{tv[0]}.{tv[1]}" if len(tv) > 1 else None, f"/usr/local/cuda-{tv[0]}"]
    cands += ["/usr/local/cuda"]
    found = next((p for p in cands if p and os.path.exists(os.path.join(p, "bin", "nvcc" + (".exe" if os.name == "nt" else "")))), None)
    if found is None and shutil.which("nvcc"):
        found = os.path.dirname(os.path.dirname(shutil.which("nvcc")))
    return found


def _py_bins():
    d = os.path.dirname(sys.executable)
    return [d, os.path.join(d, "Scripts")] if os.name == "nt" else [d]


def _check_build_tools():
    if _prebuilt_gsplat():
        return
    if any(f.endswith((".so", ".pyd")) for _, _, fs in os.walk(os.path.join(HERE, "torch_ext")) for f in fs):
        return
    missing = []
    if _find_cuda() is None:
        missing.append(f"CUDA toolkit (nvcc) for CUDA {torch.version.cuda}")
    if not any(shutil.which("ninja", path=d) for d in [None, *_py_bins()]):
        missing.append("ninja: pip install ninja")
    if not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
        missing.append("Python C headers (python3-dev)")
    if missing:
        raise RuntimeError("H3 Splat compiles gsplat once on first use and needs:\n- " + "\n- ".join(missing))


def _env():
    env = dict(os.environ)
    cuda = _find_cuda()
    if cuda:
        env["CUDA_HOME"] = cuda
    maj, mnr = torch.cuda.get_device_capability()
    env.update(
        PYTHONPATH=os.path.join(HERE, "lib") + os.pathsep + os.path.join(HERE, "scripts"),
        PATH=os.pathsep.join(p for p in (os.path.join(cuda, "bin") if cuda else "", *_py_bins(), env.get("PATH", "")) if p),
        TORCH_CUDA_ARCH_LIST=f"{maj}.{mnr}",
        TORCH_EXTENSIONS_DIR=os.path.join(HERE, "torch_ext"),
        TMPDIR=os.path.join(HERE, "tmp"),
        SPLAT_WEIGHTS=WEIGHTS,
        MAX_JOBS=str(max(1, (os.cpu_count() or 4) - 2)),
        PYTHONUNBUFFERED="1",
    )
    os.makedirs(env["TMPDIR"], exist_ok=True)
    return env


def _kill_tree(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        os.killpg(p.pid, signal.SIGTERM)
    p.wait()


class _Run:
    def __init__(self, pbar):
        self.pbar, self.shown, self.log = pbar, 0, []

    def step(self, cmd, span, env, cwd, parse=None, extra_env=None):
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            cwd=cwd, env={**env, **(extra_env or {})}, start_new_session=True,
        )
        frac = [0.0]

        def read():
            for line in p.stdout:
                line = line.rstrip()
                if not line or "warn" in line.lower() or "pynvml" in line:
                    continue
                self.log = (self.log + [line])[-30:]
                print(f"[H3 Splat] {line}", flush=True)
                f = parse(line) if parse else None
                if f is not None:
                    frac[0] = f

        t = threading.Thread(target=read, daemon=True)
        t.start()
        while p.poll() is None:
            if mm.processing_interrupted():
                _kill_tree(p)
                mm.throw_exception_if_processing_interrupted()
            self._bar(span[0] + (span[1] - span[0]) * frac[0])
            time.sleep(0.5)
        t.join(5)
        if p.returncode:
            what = next((c for c in cmd[1:] if str(c).endswith(".py") and c != RUNNER), cmd[0])
            raise RuntimeError(f"{os.path.basename(str(what))} failed:\n" + "\n".join(self.log[-8:]))
        self._bar(span[1])

    def _bar(self, f):
        v = int(1000 * f)
        if v > self.shown:
            self.pbar.update(v - self.shown)
            self.shown = v


def _probe_wh_n(video):
    return h3_portable.probe_wh_n(video)


def _img_tensor(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0)[None]


def _video_tensor(path, w=None, h=None):
    W0, H0, _ = _probe_wh_n(path)
    tw, th = (w or W0), (h or H0)
    vf = f"scale={tw}:{th}:flags=lanczos" if (tw, th) != (W0, H0) else "null"
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, th, tw, 3)
    t = torch.empty(a.shape, dtype=torch.float32)
    for i in range(0, len(a), 32):
        t[i:i + 32] = torch.from_numpy(a[i:i + 32].astype(np.float32) / 255.0)
    return t


def _ply_to_splat(path):
    """Read a binary 3DGS .ply (the pack's own export) into ComfyUI's core SPLAT type, so the core
    nodes can save it (.spz/.ply), render it or mesh it. None on a ComfyUI without SPLAT."""
    try:
        from comfy_api.latest import Types
        Types.SPLAT
    except Exception:
        return None
    data = open(path, "rb").read()
    end = data.index(b"end_header") + len(b"end_header")
    end += 2 if data[end:end + 2] == b"\r\n" else 1
    head = data[:end].decode("ascii", "replace").splitlines()
    if "format binary_little_endian 1.0" not in head:
        raise ValueError(f"{path}: not a binary little-endian PLY")
    n = next(int(l.split()[2]) for l in head if l.startswith("element vertex"))
    names = [l.split()[2] for l in head if l.startswith("property float")]
    if len(names) != sum(l.startswith("property") for l in head):
        raise ValueError(f"{path}: only float properties are read")
    a = np.frombuffer(data, np.float32, count=n * len(names), offset=end).reshape(n, len(names))
    col = {k: a[:, i] for i, k in enumerate(names)}
    stack = lambda ks: np.stack([col[k] for k in ks], 1)
    xyz = stack(("x", "y", "z"))
    scale = np.exp(stack(("scale_0", "scale_1", "scale_2")))
    rot = stack(("rot_0", "rot_1", "rot_2", "rot_3"))
    rot = rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12)
    opac = 1.0 / (1.0 + np.exp(-col["opacity"]))
    dc = stack(("f_dc_0", "f_dc_1", "f_dc_2"))[:, None, :]
    rest = sorted((k for k in names if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1]))
    if rest:  # channel-major (3, K-1) per gaussian, as 3DGS writes it
        r = stack(rest).reshape(n, 3, len(rest) // 3).transpose(0, 2, 1)
        dc = np.concatenate([dc, r], 1)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return Types.SPLAT(t(xyz)[None], t(scale)[None], t(rot)[None], t(opac).reshape(1, -1, 1), t(dc)[None])


def _remove_run_dirs(*dirs):
    """Delete run folders, but only inside output/h3splat/ (never anything else)."""
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), OUT_SUB))
    for d in dirs:
        if not d:
            continue
        real = os.path.realpath(d)
        if real.startswith(root + os.sep) and os.path.isdir(real):
            shutil.rmtree(real, ignore_errors=True)
        else:
            print(f"[H3 Splat] not removed (outside output/{OUT_SUB}/ or missing): {d}", flush=True)


def _poses_file(run_dir, splat="v_pose"):
    p_ref = os.path.join(run_dir, splat, "poses_refined.json")
    return p_ref if os.path.exists(p_ref) else os.path.join(run_dir, "data", "poses.json")


class H3TrainGaussianSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "take_1": ("VHS_FILENAMES", {"tooltip": "First orbit take (eye-level 360)."}),
                "matte_1": ("VHS_FILENAMES", {"tooltip": "Clean foreground matte for take_1 (BiRefNet recommended)."}),
                "name": ("STRING", {"default": "splat"}),
                "strategy": (["mcmc", "2dgs", "default"], {"default": "mcmc", "tooltip": "mcmc = sharpest & cleanest bounded gaussian budget; 2dgs = ultra-compact smooth surfels."}),
                "steps": ("INT", {"default": 30000, "min": 2000, "max": 80000, "step": 1000, "tooltip": "Use 6000 for a 60s coarse Take-1 proxy, 30000 for full multi-ring training."}),
                "sh_degree": ("INT", {"default": 1, "min": 0, "max": 3, "tooltip": "SH=1 prevents mottled view-dependent blotches from inconsistent AI video views."}),
                "cap_max": ("INT", {"default": 450000, "min": 50000, "max": 1200000, "step": 25000, "tooltip": "Max gaussian budget for MCMC strategy."}),
            },
            "optional": {
                "take_2": ("VHS_FILENAMES",), "matte_2": ("VHS_FILENAMES",),
                "take_3": ("VHS_FILENAMES",), "matte_3": ("VHS_FILENAMES",),
                "take_4": ("VHS_FILENAMES",), "matte_4": ("VHS_FILENAMES",),
                "take_5": ("VHS_FILENAMES",), "matte_5": ("VHS_FILENAMES",),
                "take_6": ("VHS_FILENAMES",), "matte_6": ("VHS_FILENAMES",),
                "alpha_weight": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "vggt_max_frames": ("INT", {"default": 170, "min": 40, "max": 220, "step": 5, "tooltip": "Auto-selects frame stride so VGGT fits cleanly inside 24-32 GB VRAM."}),
                "keep_work_files": ("BOOLEAN", {"default": True, "tooltip": "Off: once the splat is read into the `splat` output, delete this run's folder in output/h3splat/ (and `also_remove`'s). Leave it on to polish the splat later (Workflow 2 reads run_dir); a node that still needs the folder must run before this one."}),
                "also_remove": ("STRING", {"forceInput": True, "tooltip": "Another run_dir to delete with this one when keep_work_files is off (e.g. the coarse proxy's). Only folders inside output/h3splat/ are deleted."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING", "STRING", "SPLAT")
    RETURN_NAMES = ("views", "coverage_qc", "splat_info", "run_dir", "upright_ply_path", "splat")
    FUNCTION = "train"
    OUTPUT_NODE = True
    CATEGORY = "H3/splat"

    def train(self, take_1, matte_1, name, strategy, steps, sh_degree, cap_max,
              take_2=None, matte_2=None, take_3=None, matte_3=None,
              take_4=None, matte_4=None, take_5=None, matte_5=None,
              take_6=None, matte_6=None, alpha_weight=0.15, vggt_max_frames=170,
              keep_work_files=True, also_remove=None):
        takes = [(_mp4(take_1, "take_1"), _mp4(matte_1, "matte_1"))]
        for i, (t, m) in enumerate(((take_2, matte_2), (take_3, matte_3), (take_4, matte_4), (take_5, matte_5), (take_6, matte_6)), 2):
            if t is not None:
                if m is None:
                    raise ValueError(f"take_{i} needs matte_{i}")
                takes.append((_mp4(t, f"take_{i}"), _mp4(m, f"matte_{i}")))
        name = (re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:60] or "splat") + time.strftime("_%m%d_%H%M%S")
        sub = f"{OUT_SUB}/{name}"
        _check_build_tools(); _ensure_weights()
        out = os.path.join(folder_paths.get_output_directory(), sub)
        os.makedirs(out, exist_ok=True)
        mm.unload_all_models(); mm.soft_empty_cache(True)
        env, py, sc = _env(), sys.executable, os.path.join(HERE, "scripts")
        run = _Run(comfy.utils.ProgressBar(1000))
        t0 = time.time()

        W, H, _ = _probe_wh_n(takes[0][0])
        take_lens = [_probe_wh_n(t[0])[2] for t in takes]
        total_f = sum(take_lens)
        step_v = max(1, (total_f + vggt_max_frames - 1) // vggt_max_frames)

        for k, idx in (("take", 0), ("matte", 1)):
            args, flt = [], ""
            for i, t in enumerate(takes):
                args += ["-i", t[idx]]
                flt += f"[{i}:v]scale={W}:{H}:flags={'lanczos' if idx == 0 else 'bilinear'},setsar=1,setpts=N/24/TB[v{i}];"
            flt += "".join(f"[v{i}]" for i in range(len(takes))) + f"concat=n={len(takes)}:v=1:a=0"
            run.step([FFMPEG, "-v", "error", "-y", *args, "-filter_complex", flt, "-an",
                      "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p" if idx == 0 else "gray",
                      os.path.join(out, k + ".mp4")], (0, 0.03), env, out)

        run.step(
            [*_script("vggt_prep_v2.py"), "take.mp4", "data", "matte.mp4"],
            (0.03, 0.12), env, out,
            extra_env={"STEP": str(step_v), "CONF": "55", "TAKE_LENS": ",".join(map(str, take_lens))},
        )
        stepre = re.compile(r"^step\s+(\d+)")
        run.step(
            [*_script("train_gsplat_v2.py"), "data", "v_pose"],
            (0.12, 0.98), env, out,
            parse=lambda l: (int(stepre.match(l).group(1)) + 1) / steps if stepre.match(l) else None,
            extra_env={
                "STRAT": strategy, "STEPS": str(steps), "SH": str(sh_degree),
                "CAP_MAX": str(cap_max), "POSEOPT": "1", "ALPHA_W": str(alpha_weight),
            },
        )
        for d in ("images", "masks"):
            shutil.rmtree(os.path.join(out, "data", d), ignore_errors=True)

        m = json.load(open(os.path.join(out, "v_pose", "metrics.json")))
        views_p = os.path.join(out, "v_pose", "views_grid.png")
        qc_p = os.path.join(out, "data", "camera_coverage.png")
        up_ply = os.path.join(out, "v_pose", "splat_upright.ply")
        info = (
            f"splat ({strategy}, SH={sh_degree}): output/{sub}/v_pose/splat_upright.ply "
            f"({m['gaussians']} gs, held {m['held_psnr']:.2f} dB, trained {m['train_s']}s, total {time.time()-t0:.0f}s)\n"
            f"takes: {len(takes)} rings ({take_lens}), VGGT stride {step_v}"
        )
        views_t, qc_t, splat = _img_tensor(views_p), _img_tensor(qc_p), _ply_to_splat(up_ply)
        run._bar(1.0)
        if not keep_work_files:
            _remove_run_dirs(out, also_remove)
            return {"ui": {"text": [info + "\nwork files removed (keep_work_files off)"]},
                    "result": (views_t, qc_t, info, out, up_ply, splat)}
        return {
            "ui": {"images": [{"filename": "views_grid.png", "subfolder": f"{sub}/v_pose", "type": "output"}], "text": [info]},
            "result": (views_t, qc_t, info, out, up_ply, splat),
        }


class H3SplatCameraGuides:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "run_dir": ("STRING", {"forceInput": True}),
                "splat": ("STRING", {"default": "v_pose"}),
                "length": ("INT", {"default": 124, "min": 39, "max": 362, "step": 17}),
                "guide_mode": (["depth_clay", "rgb"], {"default": "depth_clay", "tooltip": "depth_clay eliminates muddy color leakage from unseen regions while locking exact 3D camera geometry."}),
                "high_elevation": ("FLOAT", {"default": 45.0, "min": 15.0, "max": 70.0, "step": 1.0}),
                "overhead_peak": ("FLOAT", {"default": 84.0, "min": 65.0, "max": 88.0, "step": 1.0}),
                "low_elevation": ("FLOAT", {"default": -42.0, "min": -65.0, "max": -10.0, "step": 1.0, "tooltip": "-42 for floorless void under-dome; -22 for studio floor."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("high_guide", "high_f0", "overhead_guide", "overhead_f0", "low_guide", "low_f0")
    FUNCTION = "render_guides"
    CATEGORY = "H3/splat"

    def render_guides(self, run_dir, splat, length, guide_mode, high_elevation, overhead_peak, low_elevation):
        mm.unload_all_models(); mm.soft_empty_cache(True)
        gdir = os.path.join(run_dir, f"guides_{splat}")
        os.makedirs(gdir, exist_ok=True)
        run = _Run(comfy.utils.ProgressBar(1000))
        run.step(
            [*_script("camera_guides.py"),
             os.path.join(run_dir, splat, "splat.ply"), _poses_file(run_dir, splat), gdir],
            (0, 0.8), _env(), run_dir,
            extra_env={
                "NF": str(length), "MODE": guide_mode, "HIGH_EL": str(high_elevation),
                "OVER_HI": str(overhead_peak), "LOW_EL": str(low_elevation),
            },
        )
        out = (
            _video_tensor(os.path.join(gdir, "guide_high.mp4")),
            _img_tensor(os.path.join(gdir, "f0_high.png")),
            _video_tensor(os.path.join(gdir, "guide_overhead.mp4")),
            _img_tensor(os.path.join(gdir, "f0_overhead.png")),
            _video_tensor(os.path.join(gdir, "guide_low.mp4")),
            _img_tensor(os.path.join(gdir, "f0_low.png")),
        )
        run._bar(1.0)
        return out


class H3SplatReferenceViews:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "run_dir": ("STRING", {"forceInput": True}),
                "picture": ("IMAGE", {"tooltip": "Clean opening still (background removed): sharpest front/face reference."}),
                "head_size": ("FLOAT", {"default": 0.34, "min": 0.15, "max": 0.6, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",) * 7
    RETURN_NAMES = ("front", "right", "back", "left", "face_front", "face_grid", "body_sheet")
    FUNCTION = "views"
    CATEGORY = "H3/splat"

    def views(self, run_dir, picture, head_size):
        P = json.load(open(_poses_file(run_dir, "v_pose")))
        fr = np.array([int(f.split("_")[1].split(".")[0]) for f in P["frames"]])
        E = np.array(P["extrinsics_w2c"], np.float64)
        C = np.array(P["centers"], np.float64)
        c0 = np.array(P["subject_centre"], np.float64)
        r0_end = (P["take_lengths"][0] - 1) if P.get("take_lengths") else 242
        ring = fr <= r0_end
        up = (-E[ring, 1, :3]).mean(0); up /= np.linalg.norm(up)
        v0 = C[ring][0] - c0; x0 = v0 - (v0 @ up) * up; x0 /= np.linalg.norm(x0); y0 = np.cross(up, x0)
        az = np.degrees(np.arctan2((C[ring] - c0) @ y0, (C[ring] - c0) @ x0)) % 360
        near = lambda t: int(fr[ring][np.argmin(np.abs((az - t + 180) % 360 - 180))])
        pick = {k: near(a) for k, a in (("front", 0), ("q1", 315), ("right", 270), ("back", 180), ("left", 90), ("q2", 45))}

        take, matte = os.path.join(run_dir, "take.mp4"), os.path.join(run_dir, "matte.mp4")
        W, H, _ = _probe_wh_n(take)
        uniq = sorted(set(pick.values()))
        sel = "+".join(f"eq(n\\,{i})" for i in uniq)
        raw_c = subprocess.run([FFMPEG, "-v", "error", "-i", take, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        raw_m = subprocess.run([FFMPEG, "-v", "error", "-i", matte, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        imgs = dict(zip(uniq, np.frombuffer(raw_c, np.uint8).reshape(-1, H, W, 3)))
        msks = dict(zip(uniq, np.frombuffer(raw_m, np.uint8).reshape(-1, H, W)))

        def crop_head(im, mk, out_sz):
            ys, xs = np.nonzero(mk > 127)
            if len(ys) == 0:
                s = min(im.shape[:2]) // 2; x0_, y0_ = (im.shape[1] - s) // 2, 0
            else:
                top, ph = int(ys.min()), int(ys.max() - ys.min())
                s = int(head_size * ph)
                band = ys < top + s
                x0_, y0_ = int(np.median(xs[band])) - s // 2, max(0, int(top - 0.04 * ph))
            c = Image.new("RGB", (s, s), (150, 150, 150))
            c.paste(Image.fromarray(im), (-x0_, -y0_))
            return c.resize((out_sz, out_sz), Image.LANCZOS)

        pic = (picture[0].cpu().numpy() * 255).astype(np.uint8)
        m0 = msks[pick["front"]]
        ys0, xs0 = np.nonzero(m0 > 127)
        if len(ys0):
            sx, sy = pic.shape[1] / W, pic.shape[0] / H
            s0 = int(head_size * (ys0.max() - ys0.min()) * sy)
            cx0 = int(np.median(xs0[ys0 < ys0.min() + head_size * (ys0.max() - ys0.min())]) * sx)
            y0_ = max(0, int((ys0.min() - 0.04 * (ys0.max() - ys0.min())) * sy))
            face_im = Image.new("RGB", (s0, s0), (150, 150, 150)); face_im.paste(Image.fromarray(pic), (-(cx0 - s0 // 2), -y0_))
            face_im = face_im.resize((768, 768), Image.LANCZOS)
        else:
            face_im = Image.fromarray(pic).resize((768, 768), Image.LANCZOS)

        grid = Image.new("RGB", (1260, 840), (150, 150, 150))
        for n_i, k in enumerate(("front", "q1", "right", "back", "left", "q2")):
            grid.paste(crop_head(imgs[pick[k]], msks[pick[k]], 420), ((n_i % 3) * 420, (n_i // 3) * 420))

        sheet = Image.new("RGB", (1536, 576), (150, 150, 150))
        for n_i, im_p in enumerate((Image.fromarray(pic), Image.fromarray(imgs[pick["right"]]), Image.fromarray(imgs[pick["back"]]), Image.fromarray(imgs[pick["left"]]))):
            sheet.paste(im_p.resize((384, 576), Image.LANCZOS), (n_i * 384, 0))

        to_t = lambda im: torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0)[None]
        return (
            to_t(Image.fromarray(pic)),
            to_t(Image.fromarray(imgs[pick["right"]])),
            to_t(Image.fromarray(imgs[pick["back"]])),
            to_t(Image.fromarray(imgs[pick["left"]])),
            to_t(face_im),
            to_t(grid),
            to_t(sheet),
        )


class H3RenderSplatOrbit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "run_dir": ("STRING", {"forceInput": True}),
                "splat": ("STRING", {"default": "v_pose"}),
                "width": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1152, "min": 64, "max": 4096, "step": 32}),
                "ring_length": ("INT", {"default": 124, "min": 39, "max": 362, "step": 17}),
            },
            "optional": {
                "waving_head_ring": ("BOOLEAN", {"default": True, "tooltip": "Adds a close-up head/hands orbit oscillating -15°..+25° so face, chin, and upper details sharpen from all angles."}),
            },
        }

    RETURN_TYPES = ("IMAGE",) * 6
    RETURN_NAMES = ("ring_1", "ring_2", "ring_3", "ring_4", "ring_5", "ring_6")
    FUNCTION = "render"
    CATEGORY = "H3/splat"

    def render(self, run_dir, splat, width, height, ring_length, waving_head_ring=True):
        mm.unload_all_models(); mm.soft_empty_cache(True)
        rd = os.path.join(run_dir, "refine" if splat == "v_pose" else f"refine_{splat}")
        os.makedirs(rd, exist_ok=True)
        run = _Run(comfy.utils.ProgressBar(1000))
        run.step(
            [*_script("render_polish_rings.py"),
             os.path.join(run_dir, splat, "splat.ply"), _poses_file(run_dir, splat), rd],
            (0, 0.8), _env(), run_dir,
            extra_env={"NF_RING": str(ring_length), "HEAD_WAVE": "1" if waving_head_ring else "0"},
        )
        n = sum(1 for i in range(1, 7) if os.path.exists(os.path.join(rd, f"ring{i}.mp4")))
        rings = [_video_tensor(os.path.join(rd, f"ring{i}.mp4"), width, height) if i <= n else None for i in range(1, 7)]
        run._bar(1.0)
        return tuple(r if r is not None else rings[0][:1] for r in rings)


class H3FinetuneSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "run_dir": ("STRING", {"forceInput": True}),
                "refined_1": ("VHS_FILENAMES",),
                "matte_1": ("VHS_FILENAMES", {"tooltip": "BiRefNet re-matte of refined_1 (erases floaters & ghost cloth instead of baking splat alpha)."}),
                "steps": ("INT", {"default": 30000, "min": 5000, "max": 60000, "step": 1000}),
                "cap_max": ("INT", {"default": 650000, "min": 100000, "max": 1200000, "step": 25000}),
                "init": ("STRING", {"default": "v_pose"}),
                "out": ("STRING", {"default": "v_polished"}),
            },
            "optional": {
                "refined_2": ("VHS_FILENAMES",), "matte_2": ("VHS_FILENAMES",),
                "refined_3": ("VHS_FILENAMES",), "matte_3": ("VHS_FILENAMES",),
                "refined_4": ("VHS_FILENAMES",), "matte_4": ("VHS_FILENAMES",),
                "refined_5": ("VHS_FILENAMES",), "matte_5": ("VHS_FILENAMES",),
                "refined_6": ("VHS_FILENAMES",), "matte_6": ("VHS_FILENAMES",),
                "sh_degree": ("INT", {"default": 1, "min": 0, "max": 3}),
                "pose_refine": ("BOOLEAN", {"default": False, "tooltip": "Enable gentle pose_lr=5e-5 when folding in a newly generated extra ring."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "SPLAT")
    RETURN_NAMES = ("views", "splat_info", "run_dir", "upright_ply_path", "splat")
    FUNCTION = "finetune"
    OUTPUT_NODE = True
    CATEGORY = "H3/splat"

    def finetune(self, run_dir, refined_1, matte_1, steps, cap_max, init, out,
                 refined_2=None, matte_2=None, refined_3=None, matte_3=None,
                 refined_4=None, matte_4=None, refined_5=None, matte_5=None,
                 refined_6=None, matte_6=None, sh_degree=1, pose_refine=False):
        pairs = [(_mp4(refined_1, "refined_1"), _mp4(matte_1, "matte_1"))]
        for i, (r, m) in enumerate(((refined_2, matte_2), (refined_3, matte_3), (refined_4, matte_4), (refined_5, matte_5), (refined_6, matte_6)), 2):
            if r is not None:
                if m is None:
                    raise ValueError(f"refined_{i} needs matte_{i}")
                pairs.append((_mp4(r, f"refined_{i}"), _mp4(m, f"matte_{i}")))
        rd = os.path.join(run_dir, "refine" if init == "v_pose" else f"refine_{init}")
        pfile = _poses_file(run_dir, init)
        P = json.load(open(pfile))
        W, H = P["W"], P["H"]
        mm.unload_all_models(); mm.soft_empty_cache(True)
        env, py, sc = _env(), sys.executable, os.path.join(HERE, "scripts")
        run = _Run(comfy.utils.ProgressBar(1000))
        t0 = time.time()

        os.makedirs(os.path.join(rd, "data"), exist_ok=True)
        shutil.copy2(pfile, os.path.join(rd, "data", "poses_refined.json"))
        shutil.copy2(pfile, os.path.join(rd, "data", "poses.json"))
        shutil.copytree(os.path.join(run_dir, "data", "sparse"), os.path.join(rd, "data", "sparse"), dirs_exist_ok=True)
        cams_all = np.load(os.path.join(rd, "cams_w2c.npy"))
        per_ring = len(cams_all) // max(1, sum(1 for i in range(1, 10) if os.path.exists(os.path.join(rd, f"ring{i}.mp4"))))
        np.save(os.path.join(rd, "data", "cams_w2c.npy"), cams_all[:per_ring * len(pairs)])

        for k, idx, flg, pix in (("take", 0, "lanczos", "yuv444p"), ("matte", 1, "bilinear", "gray")):
            args, flt = [], ""
            for i, p in enumerate(pairs):
                args += ["-i", p[idx]]
                flt += f"[{i}:v]scale={W}:{H}:flags={flg},setsar=1,setpts=N/24/TB[v{i}];"
            flt += "".join(f"[v{i}]" for i in range(len(pairs))) + f"concat=n={len(pairs)}:v=1:a=0"
            run.step([FFMPEG, "-v", "error", "-y", *args, "-filter_complex", flt, "-an",
                      "-c:v", "libx264", "-crf", "8", "-pix_fmt", pix, os.path.join(rd, k + ".mp4")], (0, 0.04), env, rd)

        stepre = re.compile(r"^step\s+(\d+)")
        run.step(
            [*_script("train_gsplat_v2.py"), os.path.join(rd, "data"), out],
            (0.04, 0.98), env, run_dir,
            parse=lambda l: (int(stepre.match(l).group(1)) + 1) / steps if stepre.match(l) else None,
            extra_env={
                "STRAT": "mcmc", "STEPS": str(steps), "SH": str(sh_degree), "ALL": "1",
                "POSEOPT": "1" if pose_refine else "0", "POSE_LR": "5e-5", "POSE_START": "1000",
                "CAP_MAX": str(cap_max), "FT_GROW": "1", "INIT_LR_MULT": "0.35",
                "ALPHA_W": "0.20", "OPAC_REG": "0.01", "SCALE_REG": "0.01", "SH_REG": "0.002",
                "INIT_PLY": os.path.join(run_dir, init, "splat.ply"),
            },
        )
        m = json.load(open(os.path.join(run_dir, out, "metrics.json")))
        views_p = os.path.join(run_dir, out, "views_grid.png")
        up_ply = os.path.join(run_dir, out, "splat_upright.ply")
        sub = os.path.relpath(run_dir, folder_paths.get_output_directory())
        info = f"polished splat: output/{sub}/{out}/splat_upright.ply ({m['gaussians']} gs, held {m['held_psnr']:.2f} dB, {time.time()-t0:.0f}s)"
        run._bar(1.0)
        return {
            "ui": {"images": [{"filename": "views_grid.png", "subfolder": f"{sub}/{out}", "type": "output"}], "text": [info]},
            "result": (_img_tensor(views_p), info, run_dir, up_ply, _ply_to_splat(up_ply)),
        }


class H3PreviewGaussianSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "upright_ply_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Connect upright_ply_path from Train/Fine-tune Gaussian Splat, or paste any .ply path inside ComfyUI output/.",
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("ply_path",)
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = "H3/splat"
    DESCRIPTION = "Interactive WebGL2 3D Gaussian Splat viewer embedded directly inside the ComfyUI node (0 MB GPU VRAM; drag to orbit, scroll to zoom, popout fullscreen)."

    def preview(self, upright_ply_path):
        out_root = os.path.realpath(folder_paths.get_output_directory())
        p = (upright_ply_path or "").strip()
        if not p:
            raise ValueError("upright_ply_path is empty")
        cand = p if os.path.isabs(p) else os.path.join(out_root, p)
        real_p = os.path.realpath(cand)
        if not (real_p == out_root or real_p.startswith(out_root + os.sep)) or not os.path.isfile(real_p):
            raise FileNotFoundError(f"PLY not found inside ComfyUI output directory: {p}")
        rel = os.path.relpath(real_p, out_root).replace("\\", "/")
        return {"ui": {"ply_file": [rel]}, "result": (real_p,)}


# ---------------- Built-in WebGL2 3D Viewer Routes (on ComfyUI's own port, 0 MB server VRAM) ----------------
WEB_DIRECTORY = "./web"

try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/h3splat/viewer")
    async def _h3splat_viewer(request):
        return web.FileResponse(os.path.join(HERE, "web", "viewer.html"))

    @PromptServer.instance.routes.get("/h3splat/list")
    async def _h3splat_list(request):
        out_root = os.path.realpath(folder_paths.get_output_directory())
        found = []
        for sub in ("h3splat", os.path.join("gemini", "splat")):
            base = os.path.join(out_root, sub)
            if not os.path.isdir(base):
                continue
            for root, _, files in os.walk(base):
                for fn in ("splat_upright.ply", "splat.ply"):
                    if fn in files:
                        fp = os.path.join(root, fn)
                        found.append((os.path.getmtime(fp), os.path.relpath(fp, out_root).replace("\\", "/")))
        found.sort(reverse=True)
        return web.json_response([rel for _, rel in found[:50]])

    @PromptServer.instance.routes.get("/h3splat/ply")
    async def _h3splat_ply(request):
        req_f = request.query.get("file", "").strip()
        if not req_f:
            return web.Response(status=400, text="missing file param")
        out_root = os.path.realpath(folder_paths.get_output_directory())
        cand = req_f if os.path.isabs(req_f) else os.path.join(out_root, req_f)
        real_p = os.path.realpath(cand)
        if not (real_p == out_root or real_p.startswith(out_root + os.sep)) or not real_p.endswith(".ply") or not os.path.isfile(real_p):
            return web.Response(status=404, text="PLY not found")
        return web.FileResponse(real_p, headers={"Content-Type": "application/octet-stream", "Cache-Control": "no-cache"})
except Exception as _e:
    print(f"[H3 Splat] viewer routes skipped: {_e}", flush=True)


NODE_CLASS_MAPPINGS = {
    "H3TrainGaussianSplat": H3TrainGaussianSplat,
    "H3SplatCameraGuides": H3SplatCameraGuides,
    "H3SplatReferenceViews": H3SplatReferenceViews,
    "H3RenderSplatOrbit": H3RenderSplatOrbit,
    "H3FinetuneSplat": H3FinetuneSplat,
    "H3PreviewGaussianSplat": H3PreviewGaussianSplat,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3TrainGaussianSplat": "Train Gaussian Splat v2 (MCMC/2DGS + Camera QC)",
    "H3SplatCameraGuides": "Splat 3D Camera Guides (Depth-Clay + Target F0)",
    "H3SplatReferenceViews": "Splat Reference Views (4-Angle + Face Grid + Sheet)",
    "H3RenderSplatOrbit": "Render Splat Orbit v2 (Refined Poses + Waving Head)",
    "H3FinetuneSplat": "Fine-tune Splat v2 (MCMC + BiRefNet Mattes)",
    "H3PreviewGaussianSplat": "Preview Gaussian Splat 3D (Interactive)",
}
