"""Portable helpers (b2renger fork): ffmpeg / ffprobe without anything on PATH.

The pack calls `ffmpeg` and `ffprobe` by name. A portable ComfyUI (python_embeded) has neither
on PATH, but it ships imageio-ffmpeg (an ffmpeg executable) and PyAV (which can read what ffprobe
is asked for here). When a real ffmpeg/ffprobe is on PATH it is used, as upstream does.
"""
import os
import shutil
import subprocess

_REAL_FFPROBE = shutil.which("ffprobe")


def ffmpeg_exe():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # loud: nothing else can decode the orbit videos
        raise RuntimeError("H3 Splat needs ffmpeg: put it on PATH or install imageio-ffmpeg") from e


FFMPEG = ffmpeg_exe()


def _probe_pyav(video, count_frames):
    import av
    with av.open(video) as c:
        v = c.streams.video[0]
        out = [v.codec_context.width, v.codec_context.height]
        if count_frames:
            out.append(sum(1 for _ in c.decode(v)))
    return out


def ffprobe_answer(args):
    """Answer the two ffprobe questions the pack asks: `stream=width,height[,nb_read_frames]` as csv."""
    entries = next((a for a in args if str(a).startswith("stream=")), "")
    asked = entries[len("stream="):].split(",") if entries else []
    known = {"width", "height", "nb_read_frames"}
    if not asked or not set(asked) <= known:
        raise RuntimeError(f"h3_portable: unsupported ffprobe call {list(map(str, args))}")
    w, h, *n = _probe_pyav(str(args[-1]), "nb_read_frames" in asked)
    vals = {"width": w, "height": h, "nb_read_frames": n[0] if n else None}
    return ",".join(str(vals[k]) for k in asked) + "\n"


def probe_wh_n(video):
    """(width, height, frame count) of a video's first stream."""
    if _REAL_FFPROBE:
        out = subprocess.run(
            [_REAL_FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0", video],
            capture_output=True, text=True, check=True,
        ).stdout.strip().split(",")
        return int(out[0]), int(out[1]), int(out[2])
    w, h, n = _probe_pyav(video, True)
    return w, h, n


def patch_subprocess():
    """Inside the pack's scripts: route `ffmpeg` to FFMPEG and answer `ffprobe` with PyAV."""
    if shutil.which("ffmpeg") and _REAL_FFPROBE:
        return
    real_popen, real_run = subprocess.Popen, subprocess.run

    class Popen(real_popen):
        def __init__(self, args, *a, **k):
            if isinstance(args, (list, tuple)) and args and args[0] == "ffmpeg":
                args = [FFMPEG, *args[1:]]
            super().__init__(args, *a, **k)

    def run(args, *a, **k):
        if not _REAL_FFPROBE and isinstance(args, (list, tuple)) and args and args[0] == "ffprobe":
            text = k.get("text") or k.get("universal_newlines") or k.get("encoding")
            out = ffprobe_answer(args)
            return subprocess.CompletedProcess(args, 0, stdout=out if text else out.encode(), stderr="" if text else b"")
        return real_run(args, *a, **k)

    subprocess.Popen, subprocess.run = Popen, run


def vggt_weights(models_dir, here):
    """VGGT-1B lives in models/vggt/VGGT-1B/ (any `vggt` folder from extra_model_paths.yaml first);
    upstream's place inside the pack (weights/VGGT-1B) is still read if a file is already there."""
    cands = []
    try:
        import folder_paths
        cands += [os.path.join(p, "VGGT-1B") for p in folder_paths.get_folder_paths("vggt")]
    except Exception:
        pass
    cands += [os.path.join(models_dir, "vggt", "VGGT-1B"), os.path.join(here, "weights", "VGGT-1B")]
    for d in cands:
        if os.path.exists(os.path.join(d, "model.safetensors")):
            return os.path.join(d, "model.safetensors")
    return os.path.join(models_dir, "vggt", "VGGT-1B", "model.safetensors")
