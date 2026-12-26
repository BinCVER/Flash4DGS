"""Builds the batch rasterizer in place: python setup.py build_ext --inplace (nvcc of CUDA 12.3 to 12.9)."""
import os
import sys
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

here = Path(__file__).resolve().parent
core = here / "instantgs"
files = [path.relative_to(here).as_posix() for path in sorted(core.rglob("*"))]
host_flags = ["-O3", "-ffp-contract=off", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
              "-D__CUDA_NO_HALF2_OPERATORS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__"]
if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
    capabilities = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    if not capabilities:
        sys.exit("no visible GPU to build for: set TORCH_CUDA_ARCH_LIST, for example to 8.9")
    if min(capabilities) < (8, 0):
        sys.exit("the kernels need a GPU of compute capability 8.0 (Ampere) or newer")
setup(
    name="diff_gaussian_rasterization_batch",
    packages=["diff_gaussian_rasterization_batch"],
    ext_modules=[CUDAExtension(
        name="diff_gaussian_rasterization_batch._C",
        sources=[path for path in files if path.endswith((".cu", ".cpp"))],
        depends=[path for path in files if path.endswith((".h", ".cuh"))],
        include_dirs=[str(core)],
        extra_compile_args={"cxx": host_flags, "nvcc": ["-O3"]})],
    cmdclass={"build_ext": BuildExtension})
