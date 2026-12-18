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

#include "forward.h"
#include "auxiliary.h"
#include "fourd.cuh"
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* dc, const float* shs, bool* clamped,
	int time_blocks = 0, float dir_t = 0.f, float time_duration = 1.f, const int* sh_row_ptr = nullptr)
{
	// The implementation is loosely based on code for
	// "Differentiable Point-Based Radiance Fields for
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* direct_color = ((glm::vec3*)dc) + idx;
	// Packed layout: the Gaussian's active rows sit at its CSR offset in
	// the same order as a dense row, truncated to the active prefix, so the
	// sh[...] indexing below is the same for both layouts.
	glm::vec3* sh = shs
		? ((glm::vec3*)shs) + (sh_row_ptr ? sh_row_ptr[idx] : idx * max_coeffs)
		: nullptr;
	glm::vec3 result = SH_C0 * direct_color[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[0] + SH_C1 * z * sh[1] - SH_C1 * x * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[3] +
				SH_C2[1] * yz * sh[4] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[5] +
				SH_C2[3] * xz * sh[6] +
				SH_C2[4] * (xx - yy) * sh[7];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[8] +
					SH_C3[1] * xy * z * sh[9] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[10] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[11] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[12] +
					SH_C3[5] * z * (xx - yy) * sh[13] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[14];
				if (deg > 3) {
				  result = result
				    + (2.5033429417967045f*(x*x*x)*y - 2.5033429417967045f*x*(y*y*y)) * sh[15]
				    + (-5.3103923093397916f*(x*x)*y*z + 1.7701307697799305f*(y*y*y)*z) * sh[16]
				    + (6.6232228703029201f*x*y*(z*z) - 0.94617469575756002f*x*y) * sh[17]
				    + (-4.6833258049010242f*y*(z*z*z) + 2.0071396306718675f*y*z) * sh[18]
				    + (3.7024941420321506f*(z*z*z*z) - 3.1735664074561291f*(z*z) + 0.31735664074561291f) * sh[19]
				    + (-4.6833258049010242f*x*(z*z*z) + 2.0071396306718675f*x*z) * sh[20]
				    + (3.3116114351514601f*(x*x)*(z*z) - 0.47308734787878001f*(x*x) - 3.3116114351514601f*(y*y)*(z*z) + 0.47308734787878001f*(y*y)) * sh[21]
				    + (-1.7701307697799305f*(x*x*x)*z + 5.3103923093397916f*x*(y*y)*z) * sh[22]
				    + (0.62583573544917613f*(x*x*x*x) - 3.7550144126950568f*(x*x)*(y*y) + 0.62583573544917613f*(y*y*y*y)) * sh[23];
				}
				if (deg > 4) {
				  result = result
				    + (-3.2819102842008505f*(x*x*x*x)*y + 6.563820568401701f*(x*x)*(y*y*y) - 0.6563820568401701f*(y*y*y*y*y)) * sh[24]
				    + (8.3026492595241651f*(x*x*x)*y*z - 8.3026492595241651f*x*(y*y*y)*z) * sh[25]
				    + (-13.20943408475176f*(x*x)*y*(z*z) + 1.4677148983057512f*(x*x)*y + 4.4031446949172535f*(y*y*y)*(z*z) - 0.48923829943525039f*(y*y*y)) * sh[26]
				    + (14.380610354919971f*x*y*(z*z*z) - 4.7935367849733238f*x*y*z) * sh[27]
				    + (-9.5118796751096353f*y*(z*z*z*z) + 6.3412531167397569f*y*(z*z) - 0.45294665119569692f*y) * sh[28]
				    + (7.3678703145656866f*(z*z*z*z*z) - 8.1865225717396518f*(z*z*z) + 1.7542548368013539f*z) * sh[29]
				    + (-9.5118796751096353f*x*(z*z*z*z) + 6.3412531167397569f*x*(z*z) - 0.45294665119569692f*x) * sh[30]
				    + (7.1903051774599856f*(x*x)*(z*z*z) - 2.3967683924866619f*(x*x)*z - 7.1903051774599856f*(y*y)*(z*z*z) + 2.3967683924866619f*(y*y)*z) * sh[31]
				    + (-4.4031446949172535f*(x*x*x)*(z*z) + 0.48923829943525039f*(x*x*x) + 13.20943408475176f*x*(y*y)*(z*z) - 1.4677148983057512f*x*(y*y)) * sh[32]
				    + (2.0756623148810413f*(x*x*x*x)*z - 12.453973889286248f*(x*x)*(y*y)*z + 2.0756623148810413f*(y*y*y*y)*z) * sh[33]
				    + (-0.6563820568401701f*(x*x*x*x*x) + 6.563820568401701f*(x*x*x)*(y*y) - 3.2819102842008505f*x*(y*y*y*y)) * sh[34];
				}

			}
		}
	}
	// 4D (RT-4DGS): temporal Fourier blocks of the 4DSH basis. Rest rows
	// 15.. hold them, so this only ever runs with the full deg-3 angular
	// prefix active (enforced Python-side by the linearized band chain).
	if (time_blocks > 0 && sh != nullptr)
		result += fourd_sh_time_forward(time_blocks, dir, dir_t, time_duration, sh);
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float4 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix, float kernel_size)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Apply low-pass filter: every Gaussian should be at least
	// one pixel wide/high. Discard 3rd row and column.
	float coef = 1.0f;
	if (kernel_size >= 0.f)
	{
		// Mip-Splatting 2D filter: dilate by kernel_size and compensate the
		// opacity by the determinant ratio (Yu et al., CVPR 2024).
		const float det_0 = fmaxf(1e-6f, cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1]);
		const float det_1 = fmaxf(1e-6f, (cov[0][0] + kernel_size) * (cov[1][1] + kernel_size) - cov[0][1] * cov[0][1]);
		coef = sqrtf(det_0 / (det_1 + 1e-6f) + 1e-6f);
		if (det_0 <= 1e-6f || det_1 <= 1e-6f)
			coef = 0.0f;
		cov[0][0] += kernel_size;
		cov[1][1] += kernel_size;
	}
	else
	{
		cov[0][0] += 0.3f;
		cov[1][1] += 0.3f;
	}
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]), coef };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	glm::mat3 Sigma = glm::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

// Perform initial steps for each Gaussian prior to rasterization.
// INFER selects the inference path at compile time (FourDParams::inference):
// radii and the shifted means, which only training reads, are not written,
// and a baked 4D slice replaces the per-frame covariance build. With
// INFER = false the kernel is the training kernel, unchanged.
template<int C, bool INFER>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float* orig_points,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* dc,
	const float* shs,
	const uint8_t* sh_degrees,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
    const float mult,
	const int W, int H,
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered,
	const FourDParams fourd)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	if (!INFER)
		radii[idx] = 0;
	tiles_touched[idx] = 0;

	const bool is4d = fourd.ts != nullptr;
	float3 p_view;
	float3 p_orig;
	float my_opacity = opacities[idx];
	if (is4d)
	{
		// Slice the 4D Gaussian at the camera timestamp BEFORE culling:
		// the conditional mean drift moves the primitive, and the temporal
		// marginal both scales the opacity and prunes far-in-time points.
		p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
		if (INFER && fourd.baked_cov_t != nullptr)
		{
			// Only the temporal mean and variance are read for a Gaussian
			// that is not alive at this timestamp.
			if (!fourd_conditional_forward_baked(fourd.baked_cov_t[idx], fourd.baked_drift + 3 * idx,
				fourd.ts[idx], fourd.timestamp, p_orig, my_opacity))
				return;
		}
		else if (!fourd_conditional_forward(scales[idx], fourd.scales_t[idx], scale_modifier,
			rotations[idx], ((const glm::vec4*)fourd.rotations_r)[idx],
			fourd.ts[idx], fourd.timestamp, cov3Ds + idx * 6, p_orig, my_opacity))
			return;
		if (!INFER)
		{
			fourd.out_means3D[3 * idx + 0] = p_orig.x;
			fourd.out_means3D[3 * idx + 1] = p_orig.y;
			fourd.out_means3D[3 * idx + 2] = p_orig.z;
		}
		p_view = transformPoint4x3(p_orig, viewmatrix);
		if (p_view.z <= 0.2f)
			return;
	}
	else
	{
		// Perform near culling, quit if outside.
		if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
			return;
		p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	}

	// Transform point by projecting
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. The 4D path already wrote the
	// conditioned covariance above.
	const float* cov3D;
	if (INFER && is4d && fourd.baked_cov3D != nullptr)
	{
		cov3D = fourd.baked_cov3D + idx * 6;
	}
	else if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else if (is4d)
	{
		cov3D = cov3Ds + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}
	if (fourd.filter_3D != nullptr)
	{
		// Mip-Splatting 3D smoothing filter on the (conditioned) covariance:
		// C' = C + f^2 I, opacity *= sqrt(det C / det C'). The filtered C' is
		// stored so the backward projection chain sees what was projected.
		float* cstore = cov3Ds + idx * 6;
		if (cov3D != cstore)
			for (int i = 0; i < 6; i++)
				cstore[i] = cov3D[i];
		const float f2 = fourd.filter_3D[idx] * fourd.filter_3D[idx];
		cstore[0] += f2; cstore[3] += f2; cstore[5] += f2;
		my_opacity *= mip3d_coef(cstore, f2, nullptr, nullptr);
		cov3D = cstore;
	}

	// Compute 2D screen-space covariance matrix (+ mip filter compensation)
	float4 cov4 = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix, fourd.kernel_size);
	float3 cov = { cov4.x, cov4.y, cov4.z };
	my_opacity *= cov4.w;

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };

	float4 con_o = { conic.x, conic.y, conic.z, my_opacity };
    // Only counts tiles touched when nullptr is passed as array argment.
	// This is built upon Speedy-Splat — many thanks for their excellent work.
    uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr);
    if (tiles_count == 0)
        return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		int ang_deg, time_blocks;
		float dir_t = 0.f;
		if (is4d)
		{
			// Per-Gaussian degrees hold the LINEARIZED band level 0..5
			// (A1,A2,A3,T1,T2); the global cap is D angular + sh_degree_t
			// temporal blocks. The SH view direction stays canonical.
			const int level_cap = D + ((D >= 3) ? fourd.sh_degree_t : 0);
			const int level = sh_degrees
				? min(level_cap, static_cast<int>(sh_degrees[idx]))
				: level_cap;
			fourd_split_level(level, ang_deg, time_blocks);
			dir_t = fourd.ts[idx] - fourd.timestamp;
		}
		else
		{
			ang_deg = sh_degrees
				? min(D, static_cast<int>(sh_degrees[idx]))
				: D;
			time_blocks = 0;
		}
		glm::vec3 result = computeColorFromSH(idx, ang_deg, M, (glm::vec3*)orig_points, *cam_pos, dc, shs, clamped,
			time_blocks, dir_t, fourd.time_duration, fourd.sh_row_ptr);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	if (!INFER)
		radii[idx] = my_radius;
	points_xy_image[idx] = point_image;

	// Inverse 2D covariance and opacity neatly pack into one float4
	conic_opacity[idx] = con_o;
	tiles_touched[idx] = tiles_count;
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching
// and rasterizing data.
// INFER selects the inference path at compile time: only out_color is
// written. The per-bucket transmittance and colour samples, the per-pixel
// final transmittance, contributor count and colour, and the per-tile
// contributor maximum exist for the backward pass and are skipped, so their
// pointers may be null. The blending arithmetic is the same statements, and
// with INFER = false the kernel is the training kernel, unchanged.
template <uint32_t CHANNELS, bool INFER>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	float* __restrict__ sampled_T, float* __restrict__ sampled_ar,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	uint32_t* __restrict__ max_contrib,
	float* __restrict__ pixel_colors,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	int* __restrict__ radii,
	const int* __restrict__ metric_map,
	bool get_flag,
	int* __restrict__ metricCount)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint32_t tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	uint2 range = ranges[tile_id];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	uint32_t bbm = 0;
	if (!INFER) {
		// what is the number of buckets before me? what is my offset?
		bbm = tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
		// let's first quickly also write the bucket-to-tile mapping
		int num_buckets = (toDo + 31) / 32;
		for (int i = 0; i < (num_buckets + BLOCK_SIZE - 1) / BLOCK_SIZE; ++i) {
			int bucket_idx = i * BLOCK_SIZE + block.thread_rank();
			if (bucket_idx < num_buckets) {
				bucket_to_tile[bbm + bucket_idx] = tile_id;
			}
		}
	}

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	// Inference only: the batch's colours, so that blending reads them from
	// shared memory instead of the global colour buffer once per blended pair.
	__shared__ float collected_rgb[(INFER ? BLOCK_SIZE : 1) * CHANNELS];
	// __shared__ float collected_radius2[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	int contribs = 0;
	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			if (INFER)
				for (int ch = 0; ch < CHANNELS; ch++)
					collected_rgb[block.thread_rank() * CHANNELS + ch] = features[coll_id * CHANNELS + ch];
			// collected_radius2[block.thread_rank()] = radii[coll_id] * radii[coll_id];
		}
		block.sync();
        
		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// add incoming T value for every 32nd gaussian
			if (!INFER && j % 32 == 0) {
				sampled_T[(bbm * BLOCK_SIZE) + block.thread_rank()] = T;
				for (int ch = 0; ch < CHANNELS; ++ch) {
					sampled_ar[(bbm * BLOCK_SIZE * CHANNELS) + ch * BLOCK_SIZE + block.thread_rank()] = C[ch];
				}
				++bbm;
			}

			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += (INFER ? collected_rgb[j * CHANNELS + ch] : features[collected_id[j] * CHANNELS + ch]) * alpha * T;

			if(get_flag)
			{
				if(metric_map[pix_id] == 1)
	            {
		            atomicAdd(&(metricCount[collected_id[j]]), 1);
	            }
			}
            
			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
			contribs++;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		if (!INFER)
		{
			final_T[pix_id] = T;
			n_contrib[pix_id] = last_contributor;
		}
		for (int ch = 0; ch < CHANNELS; ch++)
		{
			if (!INFER)
				pixel_colors[ch * H * W + pix_id] = C[ch];
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
		}
	}

	if (!INFER) {
		// max reduce the last contributor
		typedef cub::BlockReduce<uint32_t, BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_Y> BlockReduce;
		__shared__ typename BlockReduce::TempStorage temp_storage;
		last_contributor = BlockReduce(temp_storage).Reduce(last_contributor, cub::Max());
		if (block.thread_rank() == 0) {
			max_contrib[tile_id] = last_contributor;
		}
	}
}


void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
	float* sampled_T, float* sampled_ar,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	uint32_t* max_contrib,
	float* pixel_colors,
	const float* bg_color,
	float* out_color,
	char* img_contrib_scan,
	size_t scan_size,
	int* radii,
	const int* metric_map,
	bool get_flag,
	int* metricCount,
	bool inference)
{
	auto kernel = inference
		? renderCUDA<NUM_CHAFFELS, true>
		: renderCUDA<NUM_CHAFFELS, false>;
	kernel << <grid, block >> > (
		ranges,
		point_list,
		per_tile_bucket_offset, bucket_to_tile,
		sampled_T, sampled_ar,
		W, H,
		means2D,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		max_contrib,
		pixel_colors,
		bg_color,
		out_color,
		radii,
		metric_map,
		get_flag,
		metricCount
		);
}

void FORWARD::preprocess(
	int P, int D, int M,
	const float* means3D,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* dc,
	const float* shs,
	const uint8_t* sh_degrees,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
    const float mult,
	const int W, int H,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	int* radii,
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered,
	const FourDParams& fourd)
{
	auto kernel = fourd.inference
		? preprocessCUDA<NUM_CHAFFELS, true>
		: preprocessCUDA<NUM_CHAFFELS, false>;
	kernel << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		dc,
		shs,
		sh_degrees,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
        mult,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered,
		fourd);
}

// Frame-independent half of the 4D slice, once per model (inference path).
__global__ void bake4DCUDA(
	int P,
	const glm::vec3* scales,
	const float* scales_t,
	const float scale_modifier,
	const glm::vec4* rotations,
	const glm::vec4* rotations_r,
	float* cov_t,
	float* drift,
	float* cov3D)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	fourd_static_forward(scales[idx], scales_t[idx], scale_modifier,
		rotations[idx], rotations_r[idx],
		cov3D + 6 * idx, drift + 3 * idx, cov_t[idx]);
}

void FORWARD::bake4D(
	int P,
	const glm::vec3* scales,
	const float* scales_t,
	const float scale_modifier,
	const glm::vec4* rotations,
	const glm::vec4* rotations_r,
	float* cov_t,
	float* drift,
	float* cov3D)
{
	bake4DCUDA << <(P + 255) / 256, 256 >> > (
		P,
		scales,
		scales_t,
		scale_modifier,
		rotations,
		rotations_r,
		cov_t,
		drift,
		cov3D);
}
