/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include "cuda_rasterizer/adam.h"
#include <fstream>
#include <string>
#include <functional>
#include <cstdint>

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

std::function<int*(size_t N)> resizeIntFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return t.contiguous().data_ptr<int>();
    };
    return lambda;
}

std::function<float*(size_t N)> resizeFloatFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return t.contiguous().data_ptr<float>();
    };
    return lambda;
}

// Validates the SH coefficient tensor for the layout in use. Dense: sh is
// (num_points, num_rest_coeffs, 3). Packed (non-empty sh_row_ptr): sh is
// (num_active_rows, 3) and holds only every Gaussian's active prefix, located
// by the CSR offsets; returns those offsets, or nullptr for the dense layout.
static const int* checkShLayout(
	const torch::Tensor& sh,
	const torch::Tensor& sh_row_ptr,
	const torch::Tensor& sh_degrees,
	const torch::Tensor& means3D,
	const int degree,
	const bool debug)
{
  const int P = means3D.size(0);
  TORCH_CHECK(
    sh.is_cuda() && sh.device() == means3D.device()
    && sh.scalar_type() == torch::kFloat32 && sh.is_contiguous(),
    "sh must be a contiguous CUDA float32 tensor");
  if (sh_row_ptr.numel() == 0)
  {
    TORCH_CHECK(
      sh.ndimension() == 3 && sh.size(0) == P && sh.size(2) == 3,
      "sh must be contiguous CUDA float32 with shape "
      "(num_points, num_rest_coeffs, 3)");
    if (degree > 0)
    {
      TORCH_CHECK(sh.size(1) >= degree * (degree + 2),
        "sh does not contain enough dense rows for the requested degree");
    }
    return nullptr;
  }
  TORCH_CHECK(sh.ndimension() == 2 && sh.size(1) == 3,
    "packed sh must have shape (num_active_rows, 3)");
  TORCH_CHECK(
    sh_row_ptr.is_cuda() && sh_row_ptr.device() == means3D.device()
    && sh_row_ptr.scalar_type() == torch::kInt32 && sh_row_ptr.is_contiguous()
    && sh_row_ptr.ndimension() == 1 && sh_row_ptr.size(0) == P + 1,
    "sh_row_ptr must be contiguous CUDA int32 with shape (num_points + 1,)");
  // Without its own level a Gaussian would be read at the global degree,
  // past the rows it stores.
  TORCH_CHECK(sh_degrees.numel() != 0,
    "packed sh needs per-Gaussian sh_degrees");
  if (debug)
  {
    TORCH_CHECK(P == 0 || sh_row_ptr[P].item<int>() == sh.size(0),
      "sh_row_ptr does not end at the number of packed sh rows");
  }
  return sh_row_ptr.data_ptr<int>();
}

std::tuple<int, int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& metric_map,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& dc,
	const torch::Tensor& sh,
	const torch::Tensor& sh_degrees,
	const torch::Tensor& sh_row_ptr,
	const int degree,
	const torch::Tensor& campos,
    const float mult,
	const bool prefiltered,
	const bool debug,
	const bool get_flag,
	const torch::Tensor& ts,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations_r,
	const float timestamp,
	const float time_duration,
	const int sh_degree_t,
	const float kernel_size,
	const torch::Tensor& filter_3D)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }

  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;
  const bool use_sh = colors.numel() == 0;
  const int* sh_row_ptr_ptr = nullptr;
  const uint8_t* sh_degrees_ptr = nullptr;
  if (sh_degrees.numel() != 0)
  {
    TORCH_CHECK(sh_degrees.is_cuda(),
      "sh_degrees must be a CUDA tensor");
    TORCH_CHECK(sh_degrees.scalar_type() == torch::kUInt8,
      "sh_degrees must have dtype torch.uint8");
    TORCH_CHECK(sh_degrees.is_contiguous(),
      "sh_degrees must be contiguous");
    TORCH_CHECK(sh_degrees.device() == means3D.device(),
      "sh_degrees and means3D must be on the same CUDA device");
    TORCH_CHECK(sh_degrees.ndimension() == 1 && sh_degrees.size(0) == P,
      "sh_degrees must have shape (num_points,)");
    sh_degrees_ptr = sh_degrees.data_ptr<uint8_t>();
  }
  if (use_sh)
  {
    TORCH_CHECK(degree >= 0 && degree <= 8,
      "native FastGS SH degree must be in [0, 8]");
    TORCH_CHECK(
      dc.is_cuda() && dc.device() == means3D.device()
      && dc.scalar_type() == torch::kFloat32 && dc.is_contiguous()
      && dc.ndimension() == 3 && dc.size(0) == P
      && dc.size(1) == 1 && dc.size(2) == 3,
      "dc must be contiguous CUDA float32 with shape (num_points, 1, 3)");
    sh_row_ptr_ptr = checkShLayout(sh, sh_row_ptr, sh_degrees, means3D, degree, debug);
  }

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHAFFELS, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  torch::Tensor sampleBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  std::function<char*(size_t)> sampleFunc = resizeFunctional(sampleBuffer);

  int* accum_metric_counts_ptr = nullptr;

  torch::Tensor metricCount = torch::empty({0}, int_opts);

  if(get_flag)
  {
	metricCount = torch::full({P}, 0, int_opts);
	accum_metric_counts_ptr = metricCount.contiguous().data<int>();
  }

  // 4D (RT-4DGS) path: a non-empty ts tensor switches the kernel to slice
  // 4D Gaussians at `timestamp`. out_means3D receives the shifted means
  // the projection used; backward differentiates at those positions.
  FourDParams fourd;
  fourd.kernel_size = kernel_size;
  fourd.sh_row_ptr = sh_row_ptr_ptr;
  if (filter_3D.numel() != 0)
  {
    TORCH_CHECK(filter_3D.is_contiguous() && filter_3D.numel() == P,
      "filter_3D must be contiguous with shape (num_points,)");
    fourd.filter_3D = filter_3D.data_ptr<float>();
  }
  torch::Tensor out_means3D = torch::empty({0}, float_opts);
  const bool is4d = ts.numel() != 0;
  if (is4d)
  {
    TORCH_CHECK(ts.is_cuda() && ts.scalar_type() == torch::kFloat32
      && ts.is_contiguous() && ts.size(0) == P,
      "ts must be contiguous CUDA float32 with shape (num_points, 1)");
    TORCH_CHECK(scales_t.numel() == P && scales_t.is_contiguous(),
      "scales_t must be contiguous with shape (num_points, 1)");
    TORCH_CHECK(rotations_r.numel() == P * 4 && rotations_r.is_contiguous(),
      "rotations_r must be contiguous with shape (num_points, 4)");
    TORCH_CHECK(sh_degree_t >= 0 && sh_degree_t <= 2,
      "sh_degree_t must be in [0, 2]");
    if (use_sh && sh_row_ptr_ptr == nullptr)
      // Temporal blocks only activate once the angular prefix is full
      // (degree 3), so early training legitimately passes fewer rows.
      TORCH_CHECK(sh.size(1) >= degree * (degree + 2) + 16 * sh_degree_t,
        "sh does not contain enough rest rows for the requested 4DSH "
        "temporal degree");
    out_means3D = torch::zeros({P, 3}, float_opts);
    fourd.ts = ts.contiguous().data_ptr<float>();
    fourd.scales_t = scales_t.contiguous().data_ptr<float>();
    fourd.rotations_r = rotations_r.contiguous().data_ptr<float>();
    fourd.out_means3D = out_means3D.data_ptr<float>();
    fourd.timestamp = timestamp;
    fourd.time_duration = time_duration;
    fourd.sh_degree_t = sh_degree_t;
  }

  int rendered = 0;
  int num_buckets = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(use_sh && sh_row_ptr_ptr == nullptr)
	  {
		M = sh.size(1);
      }

	  auto tup = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
		sampleFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		use_sh ? dc.data_ptr<float>() : nullptr,
		use_sh ? sh.data_ptr<float>() : nullptr,
		sh_degrees_ptr,
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(),
		metric_map.contiguous().data<int>(), 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
        mult,
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		radii.contiguous().data<int>(),
		debug,
		get_flag,
		accum_metric_counts_ptr,
		fourd);

		rendered = std::get<0>(tup);
		num_buckets = std::get<1>(tup);
  }
  return std::make_tuple(rendered, num_buckets, out_color, radii, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, metricCount, out_means3D);
}

// A float tensor the inference bindings hand to the kernel as a raw pointer:
// contiguous CUDA float32 on the device of `like`, `count` values in all.
static const float* inferenceInput(
	const torch::Tensor& t,
	const torch::Tensor& like,
	const int64_t count,
	const char* name)
{
  TORCH_CHECK(
    t.is_cuda() && t.device() == like.device()
    && t.scalar_type() == torch::kFloat32 && t.is_contiguous()
    && t.numel() == count,
    name, " must be a contiguous CUDA float32 tensor with ", count, " values");
  return t.data_ptr<float>();
}

// Frame-independent half of the 4D slice for RenderGaussiansCUDA: every
// Gaussian's temporal variance (P,), mean drift per unit time (P,3) and
// conditioned 3D covariance (P,6).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
BakeFourDCUDA(
	const torch::Tensor& scales,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations,
	const torch::Tensor& rotations_r,
	const float scale_modifier)
{
  TORCH_CHECK(scales.ndimension() == 2 && scales.size(1) == 3,
    "scales must have dimensions (num_points, 3)");
  const int64_t P = scales.size(0);
  auto float_opts = scales.options().dtype(torch::kFloat32);
  torch::Tensor cov_t = torch::empty({P}, float_opts);
  torch::Tensor drift = torch::empty({P, 3}, float_opts);
  torch::Tensor cov3D = torch::empty({P, 6}, float_opts);
  if (P != 0)
  {
	  CudaRasterizer::Rasterizer::bake4D(
		(int)P,
		inferenceInput(scales, scales, 3 * P, "scales"),
		inferenceInput(scales_t, scales, P, "scales_t"),
		scale_modifier,
		inferenceInput(rotations, scales, 4 * P, "rotations"),
		inferenceInput(rotations_r, scales, 4 * P, "rotations_r"),
		cov_t.data_ptr<float>(),
		drift.data_ptr<float>(),
		cov3D.data_ptr<float>());
  }
  return std::make_tuple(cov_t, drift, cov3D);
}

// Inference draw: the image and nothing else. No state is kept for a
// backward pass, so the call is not differentiable; training goes through
// RasterizeGaussiansCUDA, which draws the same pixels. The arguments are the
// model, which does not change between frames, followed by the frame. A 4D
// model passes either its baked slice (BakeFourDCUDA; scales, rotations,
// scales_t and rotations_r may then be empty) or those four tensors.
torch::Tensor RenderGaussiansCUDA(
	const torch::Tensor& means3D,
	const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const torch::Tensor& dc,
	const torch::Tensor& sh,
	const torch::Tensor& sh_degrees,
	const torch::Tensor& sh_row_ptr,
	const torch::Tensor& ts,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations_r,
	const torch::Tensor& baked_cov_t,
	const torch::Tensor& baked_drift,
	const torch::Tensor& baked_cov3D,
	const int degree,
	const int sh_degree_t,
	const float time_duration,
	const float scale_modifier,
	const float mult,
	const float kernel_size,
	const torch::Tensor& background,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const torch::Tensor& campos,
	const float tan_fovx,
	const float tan_fovy,
	const int image_height,
	const int image_width,
	const float timestamp)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }

  const int64_t P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;
  auto float_opts = means3D.options().dtype(torch::kFloat32);
  if (P == 0)
    return torch::full({NUM_CHAFFELS, H, W}, 0.0, float_opts);

  const float* means_ptr = inferenceInput(means3D, means3D, 3 * P, "means3D");
  const float* opacity_ptr = inferenceInput(opacity, means3D, P, "opacity");
  TORCH_CHECK(degree >= 0 && degree <= 8,
    "native FastGS SH degree must be in [0, 8]");
  TORCH_CHECK(dc.ndimension() == 3 && dc.size(1) == 1 && dc.size(2) == 3,
    "dc must have shape (num_points, 1, 3)");
  const float* dc_ptr = inferenceInput(dc, means3D, 3 * P, "dc");
  const uint8_t* sh_degrees_ptr = nullptr;
  if (sh_degrees.numel() != 0)
  {
    TORCH_CHECK(
      sh_degrees.is_cuda() && sh_degrees.device() == means3D.device()
      && sh_degrees.scalar_type() == torch::kUInt8 && sh_degrees.is_contiguous()
      && sh_degrees.ndimension() == 1 && sh_degrees.size(0) == P,
      "sh_degrees must be contiguous CUDA uint8 with shape (num_points,)");
    sh_degrees_ptr = sh_degrees.data_ptr<uint8_t>();
  }
  const int* sh_row_ptr_ptr = checkShLayout(sh, sh_row_ptr, sh_degrees, means3D, degree, false);
  const int M = sh_row_ptr_ptr == nullptr ? sh.size(1) : 0;

  FourDParams fourd;
  fourd.inference = true;
  fourd.kernel_size = kernel_size;
  fourd.sh_row_ptr = sh_row_ptr_ptr;
  const bool is4d = ts.numel() != 0;
  const bool baked = baked_cov_t.numel() != 0;
  TORCH_CHECK(is4d || !baked, "a baked slice needs a 4D model (ts)");
  const float* scales_ptr = nullptr;
  const float* rotations_ptr = nullptr;
  if (!baked)
  {
    scales_ptr = inferenceInput(scales, means3D, 3 * P, "scales");
    rotations_ptr = inferenceInput(rotations, means3D, 4 * P, "rotations");
  }
  if (is4d)
  {
    TORCH_CHECK(sh_degree_t >= 0 && sh_degree_t <= 2,
      "sh_degree_t must be in [0, 2]");
    if (sh_row_ptr_ptr == nullptr)
      TORCH_CHECK(sh.size(1) >= degree * (degree + 2) + 16 * sh_degree_t,
        "sh does not contain enough rest rows for the requested 4DSH "
        "temporal degree");
    fourd.ts = inferenceInput(ts, means3D, P, "ts");
    fourd.timestamp = timestamp;
    fourd.time_duration = time_duration;
    fourd.sh_degree_t = sh_degree_t;
    if (baked)
    {
      fourd.baked_cov_t = inferenceInput(baked_cov_t, means3D, P, "baked_cov_t");
      fourd.baked_drift = inferenceInput(baked_drift, means3D, 3 * P, "baked_drift");
      fourd.baked_cov3D = inferenceInput(baked_cov3D, means3D, 6 * P, "baked_cov3D");
    }
    else
    {
      fourd.scales_t = inferenceInput(scales_t, means3D, P, "scales_t");
      fourd.rotations_r = inferenceInput(rotations_r, means3D, 4 * P, "rotations_r");
    }
  }

  // The camera tensors are a few floats each.
  const torch::Tensor bg = background.contiguous();
  const torch::Tensor view = viewmatrix.contiguous();
  const torch::Tensor proj = projmatrix.contiguous();
  const torch::Tensor cam = campos.contiguous();

  // The render kernel writes every pixel, so the image needs no fill.
  torch::Tensor out_color = torch::empty({NUM_CHAFFELS, H, W}, float_opts);
  auto byte_opts = means3D.options().dtype(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, byte_opts);
  torch::Tensor binningBuffer = torch::empty({0}, byte_opts);
  torch::Tensor imgBuffer = torch::empty({0}, byte_opts);
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  // The inference path stores no per-bucket samples.
  std::function<char*(size_t)> sampleFunc = [](size_t) -> char* { return nullptr; };

  CudaRasterizer::Rasterizer::forward(
    geomFunc,
	binningFunc,
	imgFunc,
	sampleFunc,
    (int)P, degree, M,
	inferenceInput(bg, means3D, NUM_CHAFFELS, "background"),
	W, H,
	means_ptr,
	dc_ptr,
	sh.data_ptr<float>(),
	sh_degrees_ptr,
	nullptr,   // colors_precomp
	opacity_ptr,
	scales_ptr,
	scale_modifier,
	rotations_ptr,
	nullptr,   // cov3D_precomp
	nullptr,   // metric_map
	inferenceInput(view, means3D, 16, "viewmatrix"),
	inferenceInput(proj, means3D, 16, "projmatrix"),
	inferenceInput(cam, means3D, 3, "campos"),
	mult,
	tan_fovx,
	tan_fovy,
	false,     // prefiltered
	out_color.data_ptr<float>(),
	nullptr,   // radii
	false,     // debug
	false,     // get_flag
	nullptr,   // metricCount
	fourd);
  return out_color;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
 	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& dc,
	const torch::Tensor& sh,
	const torch::Tensor& sh_degrees,
	const torch::Tensor& sh_row_ptr,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const int B,
	const torch::Tensor& sampleBuffer,
	const bool debug,
	const torch::Tensor& opacities,
	const torch::Tensor& ts,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations_r,
	const torch::Tensor& out_means3D,
	const float timestamp,
	const float time_duration,
	const int sh_degree_t,
	const float kernel_size,
	const torch::Tensor& filter_3D)
{
  const int P = means3D.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);
  const bool use_sh = colors.numel() == 0;
  const int* sh_row_ptr_ptr = nullptr;
  const uint8_t* sh_degrees_ptr = nullptr;
  if (sh_degrees.numel() != 0)
  {
    TORCH_CHECK(sh_degrees.is_cuda(),
      "sh_degrees must be a CUDA tensor");
    TORCH_CHECK(sh_degrees.scalar_type() == torch::kUInt8,
      "sh_degrees must have dtype torch.uint8");
    TORCH_CHECK(sh_degrees.is_contiguous(),
      "sh_degrees must be contiguous");
    TORCH_CHECK(sh_degrees.device() == means3D.device(),
      "sh_degrees and means3D must be on the same CUDA device");
    TORCH_CHECK(sh_degrees.ndimension() == 1 && sh_degrees.size(0) == P,
      "sh_degrees must have shape (num_points,)");
    sh_degrees_ptr = sh_degrees.data_ptr<uint8_t>();
  }
  if (use_sh)
  {
    TORCH_CHECK(degree >= 0 && degree <= 8,
      "native FastGS SH degree must be in [0, 8]");
    TORCH_CHECK(
      dc.is_cuda() && dc.device() == means3D.device()
      && dc.scalar_type() == torch::kFloat32 && dc.is_contiguous()
      && dc.ndimension() == 3 && dc.size(0) == P
      && dc.size(1) == 1 && dc.size(2) == 3,
      "dc must be contiguous CUDA float32 with shape (num_points, 1, 3)");
    sh_row_ptr_ptr = checkShLayout(sh, sh_row_ptr, sh_degrees, means3D, degree, debug);
  }

  int M = 0;
  if(use_sh && sh_row_ptr_ptr == nullptr)
  {
	M = sh.size(1);
  }

  torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({P, 4}, means3D.options());  // abs
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHAFFELS}, means3D.options());
  torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dcov3D = torch::zeros({P, 6}, means3D.options());
  torch::Tensor dL_ddc = torch::zeros({P, 1, 3}, means3D.options());
  // The packed gradient mirrors the packed buffer; the kernel writes it
  // through the same CSR offsets.
  torch::Tensor dL_dsh = sh_row_ptr_ptr != nullptr
    ? torch::zeros({sh.size(0), 3}, means3D.options())
    : torch::zeros({P, M, 3}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());

  // 4D outputs (empty on the static path so python can pass them through).
  const bool is4d = ts.numel() != 0;
  torch::Tensor dL_dts = torch::zeros({is4d ? P : 0, 1}, means3D.options());
  torch::Tensor dL_dscales_t = torch::zeros({is4d ? P : 0, 1}, means3D.options());
  torch::Tensor dL_drotations_r = torch::zeros({is4d ? P : 0, 4}, means3D.options());

  FourDParams fourd;
  fourd.kernel_size = kernel_size;
  fourd.sh_row_ptr = sh_row_ptr_ptr;
  if (filter_3D.numel() != 0)
  {
    TORCH_CHECK(filter_3D.is_contiguous() && filter_3D.numel() == P,
      "filter_3D must be contiguous with shape (num_points,)");
    fourd.filter_3D = filter_3D.data_ptr<float>();
  }
  FourDGrads grads;
  if (is4d)
  {
    fourd.ts = ts.contiguous().data_ptr<float>();
    fourd.scales_t = scales_t.contiguous().data_ptr<float>();
    fourd.rotations_r = rotations_r.contiguous().data_ptr<float>();
    fourd.out_means3D = const_cast<float*>(out_means3D.contiguous().data_ptr<float>());
    fourd.timestamp = timestamp;
    fourd.time_duration = time_duration;
    fourd.sh_degree_t = sh_degree_t;
    grads.dL_dts = dL_dts.data_ptr<float>();
    grads.dL_dscales_t = dL_dscales_t.data_ptr<float>();
    grads.dL_drotations_r = dL_drotations_r.data_ptr<float>();
  }

  if(P != 0)
  {
	  CudaRasterizer::Rasterizer::backward(P, degree, M, R, B,
	  background.contiguous().data<float>(),
	  W, H, 
	  means3D.contiguous().data<float>(),
	  use_sh ? dc.data_ptr<float>() : nullptr,
	  use_sh ? sh.data_ptr<float>() : nullptr,
	  sh_degrees_ptr,
	  colors.contiguous().data<float>(),
	  scales.data_ptr<float>(),
	  scale_modifier,
	  rotations.data_ptr<float>(),
	  cov3D_precomp.contiguous().data<float>(),
	  viewmatrix.contiguous().data<float>(),
	  projmatrix.contiguous().data<float>(),
	  campos.contiguous().data<float>(),
	  tan_fovx,
	  tan_fovy,
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(sampleBuffer.contiguous().data_ptr()),
	  dL_dout_color.contiguous().data<float>(),
	  dL_dmeans2D.contiguous().data<float>(),
	  dL_dconic.contiguous().data<float>(),  
	  dL_dopacity.contiguous().data<float>(),
	  dL_dcolors.contiguous().data<float>(),
	  dL_dmeans3D.contiguous().data<float>(),
	  dL_dcov3D.contiguous().data<float>(),
	  dL_ddc.contiguous().data<float>(),
	  dL_dsh.contiguous().data<float>(),
	  dL_dscales.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  debug,
	  is4d ? opacities.contiguous().data_ptr<float>() : nullptr,
	  fourd,
	  grads);
  }

  return std::make_tuple(dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_ddc, dL_dsh, dL_dscales, dL_drotations, dL_dts, dL_dscales_t, dL_drotations_r);
}

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix)
{ 
  const int P = means3D.size(0);
  
  torch::Tensor present = torch::full({P}, false, means3D.options().dtype(at::kBool));
 
  if(P != 0)
  {
	CudaRasterizer::Rasterizer::markVisible(P,
		means3D.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		present.contiguous().data<bool>());
  }
  
  return present;
}

void adamUpdate(
	torch::Tensor &param,
	torch::Tensor &param_grad,
	torch::Tensor &exp_avg,
	torch::Tensor &exp_avg_sq,
	torch::Tensor &visible,
	const float lr,
	const float b1,
	const float b2,
	const float eps,
	const uint32_t N,
	const uint32_t M
){
	ADAM::adamUpdate(
		param.contiguous().data<float>(),
		param_grad.contiguous().data<float>(),
		exp_avg.contiguous().data<float>(),
		exp_avg_sq.contiguous().data<float>(),
		visible.contiguous().data<bool>(),
		lr,
		b1,
		b2,
		eps,
		N,
		M);
}
