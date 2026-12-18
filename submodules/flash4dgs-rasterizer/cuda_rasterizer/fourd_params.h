/*
 * POD parameter blocks for the 4D (RT-4DGS) path through the FastGS
 * rasterizer. Plain host/device-safe structs so every interface layer
 * (torch binding -> rasterizer -> kernels) grows exactly one argument.
 *
 * ts == nullptr means "static 3D path": every kernel must behave
 * bit-identically to the pre-4D rasterizer in that case.
 */

#pragma once

struct FourDParams
{
	const float* ts = nullptr;          // (P,)  temporal means
	const float* scales_t = nullptr;    // (P,)  temporal scales (activated)
	const float* rotations_r = nullptr; // (P,4) right isoclinic rotor
	float* out_means3D = nullptr;       // (P,3) forward writes shifted means
	float timestamp = 0.f;
	float time_duration = 1.f;
	int sh_degree_t = 0;                // active temporal blocks (0..2)
	// Mip-Splatting filters (independent of the 4D path; defaults = off).
	float kernel_size = -1.f;           // 2D mip filter; < 0 keeps the fixed 0.3 dilation
	const float* filter_3D = nullptr;   // (P,) 3D smoothing filter std; nullptr = off
	// Packed SH (independent of the 4D path). Non-null: shs is a (T,3) buffer
	// holding only each Gaussian's active rows, Gaussian i's prefix starting
	// at row sh_row_ptr[i]. nullptr keeps the dense (P,M,3) addressing.
	const int* sh_row_ptr = nullptr;    // (P+1,) CSR row offsets
	// Inference path (forward only): nothing a backward pass would read is
	// produced -- no per-bucket blending state, no out_means3D, no radii.
	bool inference = false;
	// Frame-independent half of the 4D slice, written once per model by
	// FORWARD::bake4D (inference only). Non-null: scales, rotations,
	// scales_t and rotations_r are not read.
	const float* baked_cov_t = nullptr; // (P,)   temporal variance
	const float* baked_drift = nullptr; // (P,3)  mean drift per unit time
	const float* baked_cov3D = nullptr; // (P,6)  conditioned 3D covariance
};

struct FourDGrads
{
	float* dL_dts = nullptr;          // (P,)
	float* dL_dscales_t = nullptr;    // (P,)
	float* dL_drotations_r = nullptr; // (P,4)
};
