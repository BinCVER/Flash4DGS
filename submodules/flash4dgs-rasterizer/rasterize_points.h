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

#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <cstdint>
#include <tuple>
#include <string>
	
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
	const torch::Tensor& filter_3D);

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
	const torch::Tensor& filter_3D);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
BakeFourDCUDA(
	const torch::Tensor& scales,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations,
	const torch::Tensor& rotations_r,
	const float scale_modifier);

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
	const float timestamp);

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix);

torch::Tensor conv2DForward(torch::Tensor &input);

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
	const uint32_t M);
