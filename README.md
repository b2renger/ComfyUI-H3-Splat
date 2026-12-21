# ComfyUI-H3-Splat (v2)

> **This fork ([b2renger/ComfyUI-H3-Splat](https://github.com/b2renger/ComfyUI-H3-Splat)) runs the pack on a portable Windows ComfyUI** (`python_embeded`, nothing installed system-wide), unchanged on Linux. Upstream: [tazmannner/ComfyUI-H3-Splat](https://github.com/tazmannner/ComfyUI-H3-Splat).
>
> - **No compiler needed:** gsplat's CUDA module ships prebuilt as `lib/gsplat/csrc.cp312-win_amd64.pyd` (Python 3.12, torch 2.8 + CUDA 12.8, GPUs sm_86 / sm_89 / sm_120 + PTX). gsplat imports it before trying to compile. Another Python or torch needs a rebuild: [tools/windows-gsplat/](tools/windows-gsplat/README.md).
> - **Scripts run through `run_script.py`**, which puts `lib/` and `scripts/` on `sys.path` (the portable build's `python312._pth` ignores `PYTHONPATH`).
> - **No `ffmpeg` / `ffprobe` on PATH needed:** `h3_portable.py` uses imageio-ffmpeg's executable and answers the two ffprobe questions with PyAV (both ship with ComfyUI). A real ffmpeg on PATH is still preferred.
> - **VGGT-1B is read from `models/vggt/VGGT-1B/`** (or a `vggt` entry in `extra_model_paths.yaml`), and downloaded there when missing, instead of inside the pack. Upstream's `weights/VGGT-1B/` is still read if present.
> - **`splat` output (core `SPLAT`)** on *Train* and *Fine-tune*, so ComfyUI's own nodes can save it (`SplatToFile3D` → `.spz` / `.ply`), render it (`RenderSplat`) or mesh it (`SplatToMesh`). Appended last, so upstream workflows keep their links.
> - **`keep_work_files`** (Train, default on): off deletes the run's folder in `output/h3splat/` once the splat is read, with the folder linked to `also_remove` (e.g. the coarse proxy's). For one-shot pipelines that keep only the final files.

Turn a single image into a **full-sphere 3D Gaussian Splat (-45° underneath to +83° overhead)** directly inside ComfyUI using MiniMax H3, BiRefNet matting, VGGT-1B camera solving, gsplat MCMC training, 2 MP consistency polishing, and a built-in Float32 WebGL2 3D viewer.

## What's New in v2

- **True full-sphere camera control (-45° to +83°):**
  - Floorless, shadowless mid-grey void background removal removes H3's solid-floor constraint so the camera can orbit cleanly underneath the subject.
  - A 60-second coarse proxy from the eye-level take feeds **Depth-Clay 3D camera guides** (`render_mode="ED"`) into `H3SplatCameraGuides` + frame `0` / `-1` target-angle anchors (`MiniMaxH3AddGuide`), eliminating front-view eye-level drift and muddy color bleed from unseen undersides.
  - Built-in **Camera Coverage QC chart** verifies elevation & 360° sweep across all rings.
- **Cleaner mattes & sharper splats:**
  - Swapped SAM3 for **ComfyUI core `LoadBackgroundRemovalModel` + `RemoveBackground`** (`BiRefNet-general.safetensors` in `models/background_removal/`), preserving fine lace, fishnets, hair, and shiny/metallic fabrics without cutout holes — with zero third-party matting custom nodes.
  - Fixed VGGT portrait border padding (neutral mid-grey `150` instead of white `255`) and saved `poses_refined.json` so Stage 2 reuses exact refined cameras.
  - Default trainer upgraded to **MCMC 3DGS + `SH=1` + antialiasing + scale/opacity regularization + SOR pruning**, eliminating view-dependent skin blotches and capping gaussian bloat (~370k base / ~530k polished, ~55 MB upright `.ply`).
  - Stage 2 **5-ring 2 MP `H3RelayHires` consistency polish** adds a **waving close-up head/upper-body ring (-15°..+25°)** and re-mattes every redrawn ring with BiRefNet to erase floaters instead of baking splat alpha.
- **Embedded live 3D viewer inside ComfyUI:**
  - New `H3PreviewGaussianSplat` node renders upright `.ply` splats directly inside ComfyUI using a full **Float32 WebGL2** splat renderer (zero float16 needle artifacts) with angle presets (`Front`, `Back`, `Side`, `+45°`, `+80°`, `-20°`, `-42°`), auto-spin, orbit, pan, and zoom.
- **Modular + 1-Click All-In-One workflows:**
  - `example_workflows/1_image_to_fullsphere_splat.json` — Stage 1 base full-sphere splat (~18–22 min on RTX 5090).
  - `example_workflows/2_polish_splat_max_quality.json` — Stage 2 5-ring 2 MP consistency polish (~18–22 min) with on-canvas setup Note.
  - `example_workflows/3_image_to_splat_AIO_1click.json` — **1-click All-In-One** running both stages with shared CLIP/VAE/Ref2VA loaders and Base + Final live 3D viewers (~38–45 min on RTX 5090).
  - `example_workflows/4_preview_existing_splat_3d.json` — Standalone 1-node 3D viewer for any saved `.ply`.

## Nodes

| Node | What it does |
|---|---|
| **Train Gaussian Splat** (`H3TrainGaussianSplat`) | Joins up to 6 orbit takes + mattes, solves cameras with neutral-padded VGGT-1B, generates a Camera Coverage QC chart, trains MCMC / 2DGS / Default 3DGS with pose refinement, saves `poses_refined.json`, and exports an upright `SH=1` `splat_upright.ply`. |
| **Splat Camera Guides** (`H3SplatCameraGuides`) | Renders depth-clay (`render_mode="ED"`) or RGB 3D camera guide videos and frame-0 layout stills from a coarse proxy splat for exact High (`+45°`), Overhead (`+65..84°`), and Floorless Under (`-42°`) orbits. |
| **Splat Reference Views** (`H3SplatReferenceViews`) | Reads `poses_refined.json` to extract front/right/back/left full-body views, a sharp face crop, a 6-angle head grid, and a 4-angle full-body sheet in one node. |
| **Render Splat Orbit** (`H3RenderSplatOrbit`) | Renders exact 124-frame refined camera rings from `poses_refined.json`, plus an optional waving close-up head/upper-body ring (`-15°..+25°`) for Stage 2 consistency redraws. |
| **Fine-tune Splat** (`H3FinetuneSplat`) | Trains MCMC 3DGS (`650k` cap default) on the 2 MP redrawn rings paired with fresh external BiRefNet mattes, exporting a polished upright `splat_upright.ply`. |
| **Preview Gaussian Splat (3D)** (`H3PreviewGaussianSplat`) | Interactive Float32 WebGL2 3D Gaussian Splat viewer embedded directly inside the ComfyUI node (`/h3splat/viewer`). |

Outputs are saved under `ComfyUI/output/h3splat/<name>_<time>/` (`v_pose/splat_upright.ply`, `v_polished/splat_upright.ply`, `data/camera_coverage.png`, metrics, and preview grids).

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/tazmannner/ComfyUI-H3-Splat
pip install -r ComfyUI-H3-Splat/requirements.txt   # in ComfyUI's Python
```

The example workflows also use:
- [ComfyUI-H3-RelayHires](https://github.com/tazmannner/ComfyUI-H3-RelayHires)
- [ComfyUI-H3-FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope)
- [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)

Background removal uses ComfyUI's built-in core `LoadBackgroundRemovalModel` + `RemoveBackground` nodes (`BiRefNet-general.safetensors` in `ComfyUI/models/background_removal/`, no extra matting custom node required).

See [huggingface.co/tazmannner/H3-Image-to-Splat](https://huggingface.co/tazmannner/H3-Image-to-Splat) for the full model download table and setup guide.

### System Requirements

- **Latest ComfyUI core** (requires built-in `MiniMaxH3*`, `RelayVSRConditioning` / `VSRDecode`, `ModelAttentionBackend`, and `LoadBackgroundRemovalModel` / `RemoveBackground` nodes).
- NVIDIA GPU with ~24–32 GB VRAM (tested on RTX 5090 32 GB, ~92 GB system RAM) and `ffmpeg` / `ffprobe` on PATH.
- **CUDA toolkit (`nvcc`)** matching your PyTorch CUDA major version: gsplat's CUDA extension compiles once on first run (~75 s) into `torch_ext/`.
- On first use, `H3TrainGaussianSplat` downloads **VGGT-1B** (~5 GB) from [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) into `weights/VGGT-1B/`.
- **Windows:** untested (requires Visual Studio Build Tools C++ workload + Python C headers; WSL2 recommended).
- *(Legacy v1 workflows are preserved in git history at commit `b165790` / `v0.1.0`.)*

## Licenses

The pack's own code (`__init__.py`, `scripts/`, `web/`) is MIT. Vendored code keeps its own license: gsplat (Apache-2.0), jaxtyping (MIT), wadler_lindig (Apache-2.0), VGGT (`lib/vggt/LICENSE.txt`). The VGGT-1B weights are **CC-BY-NC 4.0 (non-commercial)**.
