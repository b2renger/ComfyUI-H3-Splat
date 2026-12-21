# ComfyUI-H3-Splat (v2) — portable fork

> **This is a fork.** Upstream: [tazmannner/ComfyUI-H3-Splat](https://github.com/tazmannner/ComfyUI-H3-Splat), forked at `93058d1`. The fork exists for **one reason: portability**, and is meant to disappear (see [When to drop this fork](#when-to-drop-this-fork)). The pack's features are upstream's; everything below the next section is upstream's README.

## Why this fork

It runs the pack on a **portable ComfyUI**: the Windows portable build (`python_embeded`), kept on a removable drive that moves between machines and mounts under any drive letter. Such an install must work as found on a new machine:

- **nothing to compile and nothing to install** on the machine (no CUDA toolkit, no Visual Studio, no system ffmpeg, no pip at run time);
- **nothing written outside the ComfyUI folder** (no venv or cache in the user's profile or on C:);
- **no absolute path** stored anywhere (the drive letter changes).

Upstream ("Windows: untested") assumes a Linux-like setup instead: it compiles gsplat at first use, sets `PYTHONPATH`, calls `ffmpeg`/`ffprobe` from PATH and keeps VGGT inside the pack. Each change below answers one of those, and changes nothing on a machine where upstream already works (Linux, or Windows with the tools installed).

## What changed, and why

| Change | Why | Drop it when |
|---|---|---|
| **gsplat's CUDA module ships prebuilt**: `lib/gsplat/csrc.cp312-win_amd64.pyd` (47.5 MB), built from gsplat 1.5.3's unchanged sources by [tools/windows-gsplat/](tools/windows-gsplat/README.md) (the shipped file is that script's output). gsplat imports `gsplat.csrc` before it tries to compile, and `_check_build_tools()` skips its checks when the module matches the running Python. | Upstream compiles gsplat at first use with `nvcc` + Visual Studio, which no portable install has, and gsplat publishes no Windows wheel for Python 3.12 + torch 2.8. Built for compute capabilities 8.6, 8.9 and 12.0 + PTX (RTX 30, 40 and 50 series, Ampere included). | ComfyUI core can train a splat itself, or installs gsplat, or upstream ships a prebuilt Windows module. |
| **`run_script.py`** runs every script of `scripts/` (same scripts, unchanged) with `lib/` and `scripts/` put on `sys.path`. | Upstream passes them `PYTHONPATH`, which the portable build ignores (its `python312._pth` pins `sys.path`), so `import gsplat` / `import vggt` failed. | Upstream stops relying on `PYTHONPATH`. |
| **`h3_portable.py`**: `ffmpeg` is imageio-ffmpeg's executable and the two `ffprobe` questions (`width,height[,nb_read_frames]`) are answered by PyAV, in the node process and (through `run_script.py`) in the scripts. A real ffmpeg/ffprobe on PATH is still used first. | Upstream calls `ffmpeg` and `ffprobe` by name; a portable ComfyUI has neither on PATH, but ships imageio-ffmpeg and PyAV. | Upstream finds ffmpeg without PATH. |
| **VGGT-1B is read from `models/vggt/VGGT-1B/`** (any `vggt` entry of `extra_model_paths.yaml` first) and downloaded there if missing; upstream's `weights/VGGT-1B/` is still read if a file is already there. | Upstream keeps the 5 GB weight inside the pack folder, where ComfyUI's model paths, shared model folders and model audits cannot see it. | Upstream reads VGGT from ComfyUI's models folder, or ComfyUI core loads VGGT. |
| **A `splat` output (core `SPLAT`)** on *Train* and *Fine-tune*, appended last so upstream workflows keep their links. Read from the pack's own `splat_upright.ply`; checked equal to core `File3DToSplat` on the same file. | So ComfyUI's own nodes save the result (`SplatToFile3D` → `.spz` / `.ply`), render it (`RenderSplat`) or mesh it (`SplatToMesh`), instead of a path string to a file in a work folder. | Upstream outputs a core `SPLAT`. |
| **`keep_work_files`** (Train, default on, as upstream) and **`also_remove`**: off deletes the run's folder in `output/h3splat/` once the splat is read, with the folder linked to `also_remove` (e.g. the coarse proxy's). Only folders inside `output/h3splat/` are ever deleted. | A one-shot pipeline (a ComfyQ card) keeps only its final files; otherwise each run leaves its orbit videos, camera data and two copies of the splat in `output/h3splat/` (61 MB for a short one-orbit test, more for four orbits). | Upstream cleans its run folders. |

Not changed: the scripts, the vendored `lib/` sources, the node names, inputs and defaults (both new inputs are optional and off by default).

## When to drop this fork

As soon as ComfyUI (in a stable release) or upstream offers a clean, portable, official way to do what a change does, and it works on the portable build, we switch to it and drop the change; when every change is gone, the fork goes. [ComfyQ](https://github.com/b2renger/ComfyQ) checks this every night: `tools/maintenance/fork_watch.cjs` searches ComfyUI's installed release, ComfyUI master and this upstream for the signals listed in its `fork-watch.json` (core splat training, gsplat in ComfyUI's requirements, VGGT in core, upstream dropping `PYTHONPATH`, upstream finding ffmpeg, upstream reading `models/`, upstream outputting `SPLAT`), and lists the upstream commits not merged here.

## Keeping in step with upstream

```bash
git remote add upstream https://github.com/tazmannner/ComfyUI-H3-Splat   # once
git fetch upstream && git merge upstream/main
```

Our changes sit in their own files (`h3_portable.py`, `run_script.py`, `tools/windows-gsplat/`, the module in `lib/gsplat/`) plus small edits to `__init__.py`, so merges stay simple. After a merge that touches `lib/gsplat/cuda`, rebuild the module (and test it) before pushing.

Licences: our changes are MIT like the pack. The prebuilt module is gsplat (Apache-2.0, `lib/gsplat/LICENSE`), compiled from its unchanged sources.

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
