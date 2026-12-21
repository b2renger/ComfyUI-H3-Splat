"""Runs one of the pack's scripts, unchanged, in the Python that runs ComfyUI (b2renger fork).

    python run_script.py <scripts/x.py> [args...]

1. A portable ComfyUI's python312._pth makes Python ignore PYTHONPATH, so lib/ and scripts/ are put
   on sys.path here instead.
2. `ffmpeg` / `ffprobe` are found without PATH (h3_portable.patch_subprocess).
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "scripts"), os.path.join(HERE, "lib"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import h3_portable  # noqa: E402

h3_portable.patch_subprocess()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: run_script.py <script.py> [args...]")
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    runpy.run_path(script, run_name="__main__")
