"""ComfyUI-H3-Splat: turn H3 orbit takes into a Gaussian splat, inside ComfyUI.

Train Gaussian Splat joins the saved orbit takes + person mattes (VHS Video Combine outputs), solves the cameras with VGGT-1B and
trains a 3DGS splat with gsplat (pose refinement on). Everything it needs lives in this folder and is put on the PATH of the
training process only: lib/ (gsplat, vggt, jaxtyping, wadler_lindig), scripts/, weights/VGGT-1B (downloaded from
facebook/VGGT-1B on first use, CC-BY-NC 4.0), torch_ext/ (gsplat compiled once for this torch with nvcc, ~75 s on first use).
Nothing is installed into ComfyUI's Python. Results: output/h3splat/<run>/; open splat.ply in any 3DGS viewer."""
import json, os, re, shutil, signal, subprocess, sys, sysconfig, threading, time

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import comfy.utils
import folder_paths

HERE = os.path.dirname(os.path.abspath(__file__))


def _mp4(files, label):
    """Pick the video from a VHS_FILENAMES value: (save_output, [first-frame png, video, (audio video)])."""
    lst = files[1] if isinstance(files, (list, tuple)) and len(files) == 2 and isinstance(files[1], list) else files
    vids = [f for f in lst if str(f).endswith(".mp4") and "-audio" not in os.path.basename(str(f))]
    if not vids:
        raise ValueError(f"{label}: no .mp4 in {lst}; connect the Filenames output of a Video Combine node (format video/h264-mp4)")
    return vids[-1]


OUT_SUB = "h3splat"                                   # results go to output/h3splat/<name>_<time>/
WEIGHTS = os.path.join(HERE, "weights", "VGGT-1B", "model.safetensors")


def _ensure_weights():
    """VGGT-1B weights (facebook/VGGT-1B, CC-BY-NC 4.0, ~5 GB): downloaded into weights/VGGT-1B on first use."""
    if os.path.exists(WEIGHTS):
        return
    print("[H3 Splat] first run: downloading VGGT-1B weights (facebook/VGGT-1B, ~5 GB, CC-BY-NC 4.0) ...", flush=True)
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
    """Where pip puts tools like ninja for ComfyUI's Python: next to the interpreter, and Scripts/ on Windows."""
    d = os.path.dirname(sys.executable)
    return [d, os.path.join(d, "Scripts")] if os.name == "nt" else [d]


def _check_build_tools():
    """gsplat's CUDA code is compiled once on first use: that needs nvcc (CUDA toolkit, same major version as torch) and ninja."""
    if any(f.endswith((".so", ".pyd")) for _, _, fs in os.walk(os.path.join(HERE, "torch_ext")) for f in fs):
        return                                            # already compiled for this machine
    missing = []
    if _find_cuda() is None:
        missing.append(f"the CUDA toolkit (nvcc) for CUDA {torch.version.cuda}: install it and set CUDA_HOME")
    if not any(shutil.which("ninja", path=d) for d in [None, *_py_bins()]):
        missing.append("ninja: pip install ninja (in ComfyUI's Python)")
    if not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
        missing.append("Python's C headers (Python.h): on Linux install python3-dev; ComfyUI portable's python_embeded has none, "
                       "copy the include/ and libs/ folders of the same Python version into it")
    if os.name == "nt" and shutil.which("cl") is None:
        missing.append("the MSVC compiler (cl.exe): install Visual Studio Build Tools (C++ workload) and start ComfyUI from the "
                       "'x64 Native Tools Command Prompt'")
    if missing:
        raise RuntimeError("H3 Splat compiles gsplat once on first use and needs:\n- " + "\n- ".join(missing))


def _env():
    env = dict(os.environ)
    cuda = _find_cuda()
    if cuda:
        env["CUDA_HOME"] = cuda
    maj, mnr = torch.cuda.get_device_capability()
    env.update(PYTHONPATH=os.path.join(HERE, "lib") + os.pathsep + os.path.join(HERE, "scripts"),
               PATH=os.pathsep.join(p for p in (os.path.join(cuda, "bin") if cuda else "", *_py_bins(), env.get("PATH", "")) if p),
               TORCH_CUDA_ARCH_LIST=f"{maj}.{mnr}", TORCH_EXTENSIONS_DIR=os.path.join(HERE, "torch_ext"),
               TMPDIR=os.path.join(HERE, "tmp"), SPLAT_WEIGHTS=WEIGHTS,
               MAX_JOBS=str(max(1, (os.cpu_count() or 4) - 2)), PYTHONUNBUFFERED="1")
    os.makedirs(env["TMPDIR"], exist_ok=True)
    return env


def _kill_tree(p):
    """Stop a stage and everything it started (ninja/nvcc while compiling): its process group on Linux/macOS, taskkill /T on Windows."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        os.killpg(p.pid, signal.SIGTERM)
    p.wait()


class _Run:
    """One stage as its own process group: streams its output, maps its progress onto the node's bar, stops on Cancel."""

    def __init__(self, pbar):
        self.pbar, self.shown, self.log = pbar, 0, []

    def step(self, cmd, span, env, cwd, parse=None, extra_env=None):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd, env={**env, **(extra_env or {})},
                             start_new_session=True)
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
        t = threading.Thread(target=read, daemon=True); t.start()
        while p.poll() is None:
            if mm.processing_interrupted():
                _kill_tree(p)
                mm.throw_exception_if_processing_interrupted()
            self._bar(span[0] + (span[1] - span[0]) * frac[0])
            time.sleep(0.5)
        t.join(5)
        if p.returncode:
            raise RuntimeError(f"{os.path.basename(cmd[1] if len(cmd) > 1 else cmd[0])} failed:\n" + "\n".join(self.log[-6:]))
        self._bar(span[1])

    def _bar(self, f):
        v = int(1000 * f)
        if v > self.shown:
            self.pbar.update(v - self.shown); self.shown = v


class H3TrainGaussianSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "take_1": ("VHS_FILENAMES", {"tooltip": "Filenames from the Video Combine that saved the first orbit take (eye-level 360)."}),
                "matte_1": ("VHS_FILENAMES", {"tooltip": "Filenames from the Video Combine that saved its person matte (white = person)."}),
                "name": ("STRING", {"default": "splat", "tooltip": "Run name; a time stamp is added. Output: output/h3splat/<name>_<time>/"}),
                "steps": ("INT", {"default": 30000, "min": 1000, "max": 100000, "step": 1000, "tooltip": "Training steps (30k ~7 min for two 1 MP takes)."}),
            },
            "optional": {
                "take_2": ("VHS_FILENAMES", {"tooltip": "Second take, e.g. the over-the-top orbit: adds the views from above."}),
                "matte_2": ("VHS_FILENAMES",),
                "grow_grad2d": ("FLOAT", {"default": 0.0002, "min": 0.00002, "max": 0.002, "step": 0.00001,
                                          "tooltip": "Densify threshold: lower = more gaussians and finer detail, slower (0.0001 for 2 MP+ takes)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("views", "splat_info", "run_dir")
    FUNCTION = "train"
    OUTPUT_NODE = True
    CATEGORY = "H3/splat"
    DESCRIPTION = ("Trains a Gaussian splat from H3 orbit takes: VGGT-1B cameras + gsplat with pose refinement. Frees ComfyUI's VRAM first "
                   "(VGGT needs ~22 GB for two takes). Writes splat.ply (standard 3DGS) and preview renders to output/h3splat/.")

    def train(self, take_1, matte_1, name, steps, take_2=None, matte_2=None, grow_grad2d=0.0002):
        takes = [(_mp4(take_1, "take_1"), _mp4(matte_1, "matte_1"))]
        if take_2 is not None:
            if matte_2 is None:
                raise ValueError("take_2 needs matte_2")
            takes.append((_mp4(take_2, "take_2"), _mp4(matte_2, "matte_2")))
        name = (re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:60] or "splat") + time.strftime("_%m%d_%H%M%S")
        sub = f"{OUT_SUB}/{name}"
        _check_build_tools(); _ensure_weights()
        out = os.path.join(folder_paths.get_output_directory(), sub); os.makedirs(out)
        mm.unload_all_models(); mm.soft_empty_cache(True)
        env, py, sc = _env(), sys.executable, os.path.join(HERE, "scripts")
        run = _Run(comfy.utils.ProgressBar(1000))
        t0 = time.time()

        # 1. join the takes (and their mattes) into one clip: one camera solve for all of them
        W, H = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                                        takes[0][0]], capture_output=True, text=True).stdout.strip().split(","))
        for k, idx in (("take", 0), ("matte", 1)):
            args, f = [], ""
            for i, t in enumerate(takes):
                args += ["-i", t[idx]]; f += f"[{i}:v]scale={W}:{H}:flags={'bicubic' if idx == 0 else 'neighbor'},setsar=1[v{i}];"
            f += "".join(f"[v{i}]" for i in range(len(takes))) + f"concat=n={len(takes)}:v=1:a=0"
            run.step(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", f, "-an", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
                      os.path.join(out, k + ".mp4")], (0, 0.02), env, out)
        # 2. cameras (first run also compiles gsplat in the next step, ~75 s)
        run.step([py, os.path.join(sc, "vggt_colmap.py"), "take.mp4", "data", "matte.mp4"], (0.02, 0.10), env, out)
        # 3. train
        stepre = re.compile(r"^step\s+(\d+)")
        run.step([py, os.path.join(sc, "train_gsplat.py"), "data", "v_pose"], (0.10, 0.95), env, out,
                 parse=lambda l: (int(stepre.match(l).group(1)) + 1) / steps if stepre.match(l) else None,
                 extra_env={"POSEOPT": "1", "STEPS": str(steps), "GROW": str(grow_grad2d)})
        # 4. previews from matched heights
        run.step([py, os.path.join(sc, "ring_views.py"), "views", "splat=v_pose/splat.ply:data"], (0.95, 1.0), env, out, extra_env={"NV": "36"})
        for d in ("images", "masks"):  # training frames: rebuilt from take.mp4 if ever needed, Splat View only needs poses.json
            shutil.rmtree(os.path.join(out, "data", d), ignore_errors=True)

        m = json.load(open(os.path.join(out, "v_pose", "metrics.json")))
        img = Image.open(os.path.join(out, "views_top.png")).convert("RGB")
        views = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0)[None]
        info = (f"splat: output/{sub}/v_pose/splat.ply ({m['gaussians']} gaussians, trained {m['train_s']} s, total {time.time() - t0:.0f} s)\n"
                f"previews: views.mp4 (eye level, 35 and 65 deg rings), views_top.png, v_pose/path.mp4 (take | splat)\n"
                f"open v_pose/splat.ply in any 3D Gaussian splat viewer")
        print("[H3 Splat] " + info.replace("\n", " | "), flush=True)
        return {"ui": {"images": [{"filename": "views_top.png", "subfolder": sub, "type": "output"}], "text": [info]}, "result": (views, info, out)}


# ---------------- refine stage: reference views, splat orbit render, fine-tune ----------------

def _frames(path, idxs, gray=False, size=None):
    """Read frames idxs (sorted or not) of a video as uint8 arrays (optionally scaled to size=(w, h))."""
    W, H = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                                   capture_output=True, text=True).stdout.strip().split(","))
    w, h = size or (W, H)
    sel = "+".join(f"eq(n\\,{i})" for i in sorted(set(idxs)))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='{sel}',scale={w}:{h}", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "gray" if gray else "rgb24", "-"], capture_output=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, h, w) if gray else np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    got = dict(zip(sorted(set(idxs)), arr))
    return [got[i] for i in idxs]


def _video_tensor(path, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    t = torch.empty(a.shape, dtype=torch.float32)
    for i in range(0, len(a), 32):  # chunked: no second full-size float copy
        t[i:i + 32] = torch.from_numpy(a[i:i + 32].astype(np.float32) / 255.0)
    return t


def _ring_azimuths(run_dir, ring_last):
    """(frame index, azimuth deg) of the eye-level ring's key cameras, 0 = the opening view, from the VGGT poses."""
    P = json.load(open(os.path.join(run_dir, "data", "poses.json")))
    fr = np.array([int(f.split("_")[1][:4]) for f in P["frames"]])
    E, C, c0 = np.array(P["extrinsics_w2c"]), np.array(P["centers"]), np.array(P["subject_centre"])
    ring = fr <= ring_last
    _, _, vt = np.linalg.svd(C[ring] - C[ring].mean(0))
    up = vt[2]
    if up @ (-E[ring, 1, :3].mean(0)) < 0: up = -up
    v0 = C[ring][0] - c0; x0 = v0 - (v0 @ up) * up; x0 /= np.linalg.norm(x0); y0 = np.cross(up, x0)
    d = C[ring] - c0
    return fr[ring], np.degrees(np.arctan2(d @ y0, d @ x0)) % 360


def _nearest(fr, az, target):
    return int(fr[np.argmin(np.abs((az - target + 180) % 360 - 180))])


def _head_box(mask, frac):
    """Square box round the head from a person mask: top of the mask, side = frac x person height, centred on the mask in that band."""
    ys, xs = np.nonzero(mask > 127)
    if len(ys) == 0:
        h, w = mask.shape; s = min(h, w) // 3; return (w - s) // 2, 0, s
    top, ph = ys.min(), ys.max() - ys.min()
    s = int(frac * ph)
    band = ys < top + s
    cx = int(np.median(xs[band]))
    y0 = max(0, int(top - 0.03 * ph))
    return cx - s // 2, y0, s


def _crop(img, box, out):
    """Square crop (x, y, side); parts outside the picture become backdrop grey."""
    x, y, s = box
    c = Image.new("RGB", (s, s), (150, 150, 150)); c.paste(Image.fromarray(img), (-x, -y))
    return c.resize((out, out), Image.LANCZOS)


def _t(im):
    return torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0)[None]


class H3SplatReferenceViews:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "run_dir": ("STRING", {"forceInput": True, "tooltip": "run_dir from Train Gaussian Splat."}),
            "picture": ("IMAGE", {"tooltip": "The clean picture (background removed): its face crop is the sharpest face reference."}),
            "ring_length": ("INT", {"default": 243, "min": 17, "max": 2000, "tooltip": "Frames of the first (eye-level) take."}),
            "head_size": ("FLOAT", {"default": 0.27, "min": 0.1, "max": 0.6, "step": 0.01, "tooltip": "Head crop side as a share of the person's height."}),
        }}

    RETURN_TYPES = ("IMAGE",) * 7
    RETURN_NAMES = ("side", "back", "other_side", "face_front", "profile_a", "profile_b", "face_grid")
    FUNCTION = "views"
    CATEGORY = "H3/splat"
    DESCRIPTION = ("Picks reference views from the eye-level take by camera angle (VGGT poses): full-body side/back/other side, head crops "
                   "for both profiles, a 6-angle face grid, and the front face cropped from the clean picture. For the character sheet "
                   "and the video refine.")

    def views(self, run_dir, picture, ring_length, head_size):
        fr, az = _ring_azimuths(run_dir, ring_length - 1)
        pick = {k: _nearest(fr, az, a) for k, a in (("side", 90), ("back", 180), ("other", 270), ("q1", 45), ("q2", 315), ("front", 0))}
        take, matte = os.path.join(run_dir, "take.mp4"), os.path.join(run_dir, "matte.mp4")
        idx = list(pick.values())
        imgs, msks = dict(zip(idx, _frames(take, idx))), dict(zip(idx, _frames(matte, idx, gray=True)))
        full = {k: _t(Image.fromarray(imgs[pick[k]])) for k in ("side", "back", "other")}
        head = {k: _crop(imgs[pick[k]], _head_box(msks[pick[k]], head_size), 640) for k in pick}
        # front face from the clean picture: the take's opening frame shares its framing
        pic = (picture[0].cpu().numpy() * 255).astype(np.uint8)
        m0 = msks[pick["front"]]; x, y, s = _head_box(m0, head_size)
        sx, sy = pic.shape[1] / m0.shape[1], pic.shape[0] / m0.shape[0]
        face = _crop(pic, (int(x * sx), int(y * sy), int(s * sx)), 768)
        grid = Image.new("RGB", (1260, 840), (150, 150, 150))
        for n, k in enumerate(("front", "q1", "side", "back", "other", "q2")):
            grid.paste(head[k].resize((420, 420), Image.LANCZOS), ((n % 3) * 420, (n // 3) * 420))
        print(f"[H3 Splat] reference views: " + ", ".join(f"{k} f{v}" for k, v in pick.items()), flush=True)
        return (full["side"], full["back"], full["other"], _t(face), _t(head["side"]), _t(head["other"]), _t(grid))


def _refine_dir(run_dir, splat):
    """Where the orbit renders of a splat (and the fine-tune data built on them) live."""
    return os.path.join(run_dir, "refine" if splat == "v_pose" else "refine_" + splat)


class H3RenderSplatOrbit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "run_dir": ("STRING", {"forceInput": True}),
            "width": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 32, "tooltip": "Output size: the takes' pass-1 size, for Relay Hires."}),
            "height": ("INT", {"default": 1376, "min": 64, "max": 4096, "step": 32}),
            "ring_length": ("INT", {"default": 243, "min": 17, "max": 2000}),
        }, "optional": {
            "splat": ("STRING", {"default": "v_pose", "tooltip": "Which splat of the run to render: v_pose (the trained one) or a "
                                 "fine-tune's output name (v_refined, v_round2...) for another refine round."}),
            "head_ring": ("BOOLEAN", {"default": False, "tooltip": "Also render a close orbit round the head (ring_3): head and shoulders "
                          "fill the frame, so the refine can draw the face at full detail."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("ring_1", "ring_2", "ring_3")
    FUNCTION = "render"
    CATEGORY = "H3/splat"
    DESCRIPTION = ("Renders the trained splat along the takes' own cameras (VGGT key cameras, in-betweens interpolated per ring) at the "
                   "dataset size, saves them + their alpha to <run>/refine/ (refine_<splat>/ for another splat), returns them at width x height "
                   "for a video refine pass.")

    def render(self, run_dir, width, height, ring_length, splat="v_pose", head_ring=False):
        mm.unload_all_models(); mm.soft_empty_cache(True)
        rd = _refine_dir(run_dir, splat); os.makedirs(rd, exist_ok=True)
        run = _Run(comfy.utils.ProgressBar(1000))
        run.step([sys.executable, os.path.join(HERE, "scripts", "render_path.py"), os.path.join(run_dir, splat, "splat.ply"),
                  os.path.join(run_dir, "data"), rd, str(ring_length)], (0, 0.8), _env(), run_dir,
                 extra_env={"HEAD": "1" if head_ring else "0"})
        rings = [_video_tensor(os.path.join(rd, f"ring{i}.mp4"), width, height) if os.path.exists(os.path.join(rd, f"ring{i}.mp4")) else None
                 for i in (1, 2, 3)]
        run._bar(1.0)
        return tuple(r if r is not None else rings[0][:1] for r in rings)


class H3FinetuneSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "run_dir": ("STRING", {"forceInput": True}),
            "refined_1": ("VHS_FILENAMES", {"tooltip": "Video Combine filenames of the refined ring 1 (same frames as Render Splat Orbit's ring_1)."}),
            "steps": ("INT", {"default": 10000, "min": 1000, "max": 60000, "step": 1000}),
        }, "optional": {
            "refined_2": ("VHS_FILENAMES",),
            "refined_3": ("VHS_FILENAMES", {"tooltip": "The refined head ring (Render Splat Orbit with head_ring on)."}),
            "all_frames": ("BOOLEAN", {"default": False, "tooltip": "Train on every refined frame with its exact render camera "
                           "(3x the views of the key frames only)."}),
            "init": ("STRING", {"default": "v_pose", "tooltip": "The splat to start from (the one Render Splat Orbit rendered)."}),
            "out": ("STRING", {"default": "v_refined", "tooltip": "Output folder name in the run; use a new name per refine round."}),
            "grow": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.001, "step": 0.00001, "tooltip": "0 = keep the gaussians, only adjust them. "
                     ">0 = also densify at this threshold (0.0001: more, smaller gaussians for thin lines and eyes), no opacity reset."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("views", "splat_info", "run_dir")
    FUNCTION = "finetune"
    OUTPUT_NODE = True
    CATEGORY = "H3/splat"
    DESCRIPTION = ("Fine-tunes a splat of the run on refined renders of its own orbit (cameras fixed; densify only with grow > 0): the refined "
                   "rings become the take, the splat's own alpha the matte. Writes <run>/<out>/splat.ply and before/after previews. "
                   "Chain rounds: run_dir -> the next Render Splat Orbit with splat = this out.")

    def finetune(self, run_dir, refined_1, steps, refined_2=None, refined_3=None, all_frames=False, init="v_pose", out="v_refined", grow=0.0):
        refs = [_mp4(r, f"refined_{i + 1}") for i, r in enumerate((refined_1, refined_2, refined_3)) if r is not None]
        rd = _refine_dir(run_dir, init)
        P = json.load(open(os.path.join(run_dir, "data", "poses.json")))
        W, H = P["W"], P["H"]
        mm.unload_all_models(); mm.soft_empty_cache(True)
        env, py, sc = _env(), sys.executable, os.path.join(HERE, "scripts")
        run = _Run(comfy.utils.ProgressBar(1000))
        t0 = time.time()
        os.makedirs(os.path.join(rd, "data"), exist_ok=True)
        shutil.copy2(os.path.join(run_dir, "data", "poses.json"), os.path.join(rd, "data", "poses.json"))
        shutil.copytree(os.path.join(run_dir, "data", "sparse"), os.path.join(rd, "data", "sparse"), dirs_exist_ok=True)
        cams = os.path.join(rd, "data", "cams_w2c.npy")
        if os.path.exists(cams): os.remove(cams)
        all_frames = all_frames or len(refs) > 2   # the head ring has no VGGT key frames: it trains on all frames
        if all_frames:   # exact per-frame render cameras, rings in order; keep the ones of the rings refined here
            C = np.load(os.path.join(rd, "cams_w2c.npy"))
            nr = sum(1 for i in range(1, 10) if os.path.exists(os.path.join(rd, f"ring{i}.mp4")))
            np.save(cams, C[:len(C) // nr * len(refs)])
        for k, srcs, flags, pix in (("take", refs, "lanczos", "yuv444p"),
                                    ("matte", [os.path.join(rd, f"ring{i + 1}_a.mp4") for i in range(len(refs))], "bilinear", "gray")):
            args, f = [], ""
            for i, v in enumerate(srcs):
                args += ["-i", v]; f += f"[{i}:v]scale={W}:{H}:flags={flags},setsar=1,fps=24[v{i}];"
            f += "".join(f"[v{i}]" for i in range(len(srcs))) + f"concat=n={len(srcs)}:v=1:a=0"
            run.step(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", f, "-an", "-c:v", "libx264", "-crf", "8", "-pix_fmt", pix,
                      os.path.join(rd, k + ".mp4")], (0, 0.03), env, rd)
        stepre = re.compile(r"^step\s+(\d+)")
        fe = {"INIT_PLY": os.path.join(run_dir, init, "splat.ply"), "STEPS": str(steps), "ALL": "1" if all_frames else "0"}
        if grow > 0:
            fe["FT_GROW"] = str(grow)
        run.step([py, os.path.join(sc, "train_gsplat.py"), os.path.join(rd, "data"), out], (0.03, 0.93), env, run_dir,
                 parse=lambda l: (int(stepre.match(l).group(1)) + 1) / steps if stepre.match(l) else None, extra_env=fe)
        vname = "views_refined" if out == "v_refined" else "views_" + out
        run.step([py, os.path.join(sc, "ring_views.py"), vname, f"before={init}/splat.ply:data", f"after={out}/splat.ply:{rd}/data"],
                 (0.93, 1.0), env, run_dir, extra_env={"NV": "36"})
        sub = os.path.relpath(run_dir, folder_paths.get_output_directory())
        img = Image.open(os.path.join(run_dir, vname + "_top.png")).convert("RGB")
        m = json.load(open(os.path.join(run_dir, out, "metrics.json")))
        info = (f"refined splat: output/{sub}/{out}/splat.ply from {init} (fine-tuned {steps} steps{f', densify {grow}' if grow > 0 else ''}, "
                f"{m['gaussians']} gaussians, held-out PSNR {m['held_psnr']:.2f}, {time.time() - t0:.0f} s)\n"
                f"previews: {vname}.mp4 (before | after), {vname}_top.png\n"
                f"open {out}/splat.ply in any 3D Gaussian splat viewer")
        print("[H3 Splat] " + info.replace("\n", " | "), flush=True)
        return {"ui": {"images": [{"filename": vname + "_top.png", "subfolder": sub, "type": "output"}], "text": [info]},
                "result": (_t(img), info, run_dir)}


NODE_CLASS_MAPPINGS = {"H3TrainGaussianSplat": H3TrainGaussianSplat, "H3SplatReferenceViews": H3SplatReferenceViews,
                       "H3RenderSplatOrbit": H3RenderSplatOrbit, "H3FinetuneSplat": H3FinetuneSplat}
NODE_DISPLAY_NAME_MAPPINGS = {"H3TrainGaussianSplat": "Train Gaussian Splat (H3 orbit takes)",
                              "H3SplatReferenceViews": "Splat Reference Views (sheet + face refs from the takes)",
                              "H3RenderSplatOrbit": "Render Splat Orbit (for a video refine)",
                              "H3FinetuneSplat": "Fine-tune Splat (on the refined orbit)"}
