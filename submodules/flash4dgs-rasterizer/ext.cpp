/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 */

#include <torch/extension.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("supports_per_gaussian_sh") = true;
  m.attr("native_sh_max_degree") = 5;
  m.attr("supports_packed_cps_sh") = true;
  m.attr("supports_packed_csr_sh") = true;
  m.attr("supports_inference_render") = true;
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("render_gaussians", &RenderGaussiansCUDA);
  m.def("bake_4d", &BakeFourDCUDA);
  m.def("mark_visible", &markVisible);
  m.def("adamUpdate", &adamUpdate);
}
