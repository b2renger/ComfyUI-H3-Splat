# Rebuilding gsplat's CUDA module on Windows

The fork ships `lib/gsplat/csrc.cp312-win_amd64.pyd`, built with this folder's script. It fits **Python 3.12 + torch 2.8.0+cu128** (ComfyUI's portable build) and GPUs of compute capability 8.6, 8.9 and 12.0 (RTX 30, 40 and 50), plus PTX for newer ones. Rebuild it when the Python or the torch version changes; gsplat would otherwise try to compile itself at run time, which needs the same tools anyway.

## What it needs

- **Visual Studio 2022 Build Tools** with the C++ workload (`vcvars64.bat`).
- **A CUDA toolkit matching torch's CUDA** (12.8 for torch 2.8.0+cu128). A full install works; so do NVIDIA's redistributable zips unpacked into one folder, from <https://developer.download.nvidia.com/compute/cuda/redist/>: `cuda_nvcc` 12.8.93, and `cuda_cudart`, `cuda_cccl`, `cuda_nvtx`, `cuda_profiler_api` 12.8.90.
- The Python that runs ComfyUI, with torch, `ninja` and `setuptools` (the portable build has them, and its Python headers and libs).

## Build

```bat
tools\windows-gsplat\build_windows.bat <python folder> <CUDA folder>
rem e.g. build_windows.bat D:\ComfyUI_windows_portable\python_embeded C:\cuda-12.8
```

It copies `lib/gsplat/cuda` to `%TEMP%\h3splat_gsplat_build` (short paths keep MSVC and ninja happy), builds there (`MAX_JOBS` 12, `TORCH_CUDA_ARCH_LIST` "8.6;8.9;12.0+PTX" unless set), and copies the module into `lib/gsplat/`. About 2-3 minutes on 12 cores.

`setup.py` is a plain `CUDAExtension('gsplat.csrc', …)` over gsplat 1.5.3's own sources, with `/DNOMINMAX /DWIN32_LEAN_AND_MEAN` (Windows headers otherwise break `std::min`/`max` in the CUDA code). Nothing in gsplat's sources is changed.
