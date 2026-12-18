#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# Flash4DGS CUDA rasterizer extensions (in-kernel 4D conditioning, zero-point
# 4DSH band-probe hooks, Compact Prefix Storage (CPS), and pre-baked
# forward-only 4D inference).
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

setup(
    name="flash4dgs_rasterizer",
    packages=["flash4dgs_rasterizer"],
    ext_modules=[
        CUDAExtension(
            name="flash4dgs_rasterizer._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "cuda_rasterizer/adam.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            extra_compile_args={"nvcc": ["-I" + os.path.join(ROOT, "third_party/glm/")]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
