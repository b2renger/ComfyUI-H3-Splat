# Builds gsplat/csrc<EXT_SUFFIX>, the module gsplat imports first ("from gsplat import csrc as _C"),
# so nothing is compiled when the pack runs. Run by build_windows.bat from a short work folder
# holding lib/gsplat/cuda (relative paths keep the object files inside the work folder).
import glob
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

R = "lib/gsplat/cuda"
H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
src = sorted(glob.glob(R + "/csrc/*.cu")) + sorted(glob.glob(R + "/csrc/*.cpp")) + [R + "/ext.cpp"]
src = [s.replace("\\", "/") for s in src]
setup(
    name="gsplat_csrc",
    version="1.5.3",
    packages=[],
    ext_modules=[CUDAExtension(
        "gsplat.csrc", src,
        include_dirs=[f"{H}/{R}/include", f"{H}/{R}/csrc/third_party/glm"],
        extra_compile_args={
            "cxx": ["/O2", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"],
            "nvcc": ["-O3", "-use_fast_math", "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX"],
        },
    )],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
