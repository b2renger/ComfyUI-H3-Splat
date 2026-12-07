# ComfyUI-H3-Splat

Turn MiniMax H3 orbit videos into a 3D Gaussian splat, inside ComfyUI: camera solve, training, and the "redraw the
splat's own renders" refine that sharpens it. Used by the 1-click **image -> Gaussian splat** workflows in
`example_workflows/` (photo / live action and anime).
Their prompts are written for people and characters: for an object or anything else, rewrite all of them (an LLM
does it quickly).

## Nodes

| Node | What it does |
|---|---|
| **Train Gaussian Splat** | Joins the saved orbit takes and their mattes, solves the cameras with VGGT-1B and trains a standard 3DGS splat with gsplat (pose refinement on, 30k steps ~8 min on an RTX 5090). Frees ComfyUI's VRAM first. |
| **Splat Reference Views** | Picks full-body side / back / other-side views and head crops from the eye-level take by camera angle, plus a face grid: references for a character sheet. |
| **Render Splat Orbit** | Renders the splat along the takes' own cameras (optionally a head close-up ring) for H3 to redraw. |
| **Fine-tune Splat** | Fine-tunes the splat on the redrawn orbit (10k steps), optionally growing more gaussians. Chain it for more rounds. |

Results: `output/h3splat/<name>_<time>/` with `v_pose/splat.ply` (first splat), `v_refined/splat.ply` (after the
refine), preview videos and metrics. The `.ply` is a standard 3D Gaussian splat and opens in any splat viewer.

> **Not fully tested.** The nodes ran end to end on my Linux machine; the example workflows are cleaned-up exports of
> those runs and haven't each been run start to finish in their shared form. Please report what breaks.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/tazmannner/ComfyUI-H3-Splat
pip install -r ComfyUI-H3-Splat/requirements.txt   # in ComfyUI's Python
```

Needs:

- an NVIDIA GPU with ~24 GB+ (VGGT-1B needs ~22 GB for two takes; tested on an RTX 5090, 32 GB) and `ffmpeg` / `ffprobe` on the PATH
- the **CUDA toolkit** (`nvcc`) with the same major version as your torch: gsplat's CUDA code is compiled once on first
  use (~75 s) into `torch_ext/`. Set `CUDA_HOME` if it isn't in `/usr/local/cuda`. The node tells you what is missing.
- tested on Linux, ComfyUI 0.45.0, torch 2.13 + CUDA 13.0
- **Windows: untested.** Compiling gsplat there also needs Visual Studio Build Tools (C++ workload, start ComfyUI from
  the "x64 Native Tools Command Prompt" so `cl.exe` is found) and Python's C headers (ComfyUI portable's
  `python_embeded` has no `include`/`libs` folders: copy them from a regular install of the same Python). The node
  checks for these and tells you what is missing. WSL2 is the safer route.

On first use the node downloads the **VGGT-1B** weights (~5 GB) from
[facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) into `weights/VGGT-1B/`.

Everything else the training process needs (gsplat 1.5.3, VGGT, jaxtyping, wadler_lindig) is vendored in `lib/` and
put on the path of the training subprocess only: nothing is installed into ComfyUI's Python besides `requirements.txt`.

## Licenses

The pack's own code (`__init__.py`, `scripts/`) is MIT. Vendored code keeps its license: gsplat (Apache-2.0),
jaxtyping (MIT), wadler_lindig (Apache-2.0), VGGT (the VGGT License, `lib/vggt/LICENSE.txt`). The VGGT-1B weights
are **CC-BY-NC 4.0 (non-commercial)**, see the model card.
