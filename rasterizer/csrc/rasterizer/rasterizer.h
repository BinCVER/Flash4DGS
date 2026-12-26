// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "common/formats.h"

namespace launch_graph { class List; }

struct __align__(8) RGBOpacity
{
	__half2 rg;
	__half2 bo;
};
static_assert(sizeof(RGBOpacity) == 8, "RGBOpacity must stay an 8B record");

struct __align__(16) Mean2DConicOpacity
{
	float2 xy;
	__half2 conic_ab;
	__half2 conic_c_opacity;
};
static_assert(sizeof(Mean2DConicOpacity) == 16, "Mean2DConicOpacity must stay a 16B record");

// What the blending pass collects for one splat. shape: the xx, xy, yy of the sum over the pixels of dL/d(power) y y^T,
// y the offset from the mean in units of the standard deviations.
struct __align__(16) SplatGrad
{
	float2 dL_dmean2D;
	float3 shape;
	float3 dL_dcolors;
};
static_assert(sizeof(SplatGrad) == 32, "SplatGrad must stay a 32B record");

namespace projected_grads
{
constexpr int kRecordVectors = sizeof(SplatGrad) / sizeof(float4);
static_assert(kRecordVectors == 2);
constexpr int kRecordFloats = (int)(sizeof(SplatGrad) / sizeof(float));
// One record per splat, then one opacity gradient per splat: the opacity of a splat depends on the time of its view.
__host__ __device__ __forceinline__ size_t opacityOffset(const int B, const int P)
{
	return (size_t)B * P * kRecordFloats;
}
__host__ __device__ __forceinline__ size_t atomicFloats(const int B, const int P)
{
	return opacityOffset(B, P) + (size_t)B * P;
}
}

// One view of a batch: the camera, the projection and the time of its frame.
struct View4D
{
	float view[3][4];  // world to camera, rows x y z
	float proj[3][4];  // full projection, rows x y w
	float campos[3], timestamp;
	float tan_fovx, tan_fovy, focal_x, focal_y;
};

// A camera where its owner keeps it: 4 x 4 matrices for row vectors and the centre on the GPU, the rest on the CPU.
// Entry (r, c) of a matrix lies at matrix[r * stride[0] + c * stride[1]].
struct ViewSource
{
	const float *world_view, *full_proj, *centre;
	int world_view_stride[2], full_proj_stride[2], centre_stride;
	float timestamp, tan_fovx, tan_fovy, focal_x, focal_y;
};

// Gradients of the optimised tensors, summed over the views, and what densification reads.
struct Gradients4D
{
	float *means3D, *ts, *scales, *scales_t;
	float4 *rotations, *rotations_r;
	float *opacities, *dc, *rest;
	float* screen_norm;  // sum over the views of |dL / d(screen position)|
	int* views;          // views that draw the Gaussian
	int* radii;          // largest screen radius
};

namespace CudaRasterizer
{
	void invalidateBinningCounterReuse();
	void resetRasterizerState();
	void dropFault();
	void invalidateSortLookbackReuse();
	uint32_t* faultWord();  // on the device: a kernel stores a kFault value there when the gradients cannot be right

	void setRenderBackground(int device, bool background);  // false: black, which has a backward kernel of its own

	void clearProjectedGrads(int B, int P, const unsigned int* visibility_filter_bits, float* projected_grads,
		cudaStream_t stream);

	class Rasterizer
	{
	public:
		struct Cameras
		{
			int B;
			ViewSource views[kMaxBatchViews];
			float depth_scale = 0.0f;
		};

		struct GaussianInputs
		{
			int P;
			const float *means3D, *ts, *scales, *scales_t;
			const float4 *rotations, *rotations_r;
			const float *opacities, *dc, *rest;
			const uint8_t* levels;  // appearance level 0..5 of each Gaussian
			const int* row_ptr;     // P + 1 offsets: the rest rows of a Gaussian follow each other
			int level_cap;
			float time_duration, compact_box_mult;
			const float* smoothing;  // 3D smoothing standard deviation per Gaussian; nullptr: off
			float mip_variance;      // 2D Mip variance; negative: off
		};

		struct ImageSettings
		{
			int width, height;
			const float* background;  // on the device
			std::array<float, 3> background_rgb;
		};

		template <typename Buffer>
		struct StateBuffers
		{
			Buffer geometry, binning, image, sample;
		};

		using ResizeBuffer = std::function<char*(size_t)>;
		using ResizeBuffers = StateBuffers<ResizeBuffer>;

		struct ForwardResult {
			int sort_capacity;
			int bucket_word;
			int pair_slot;  // Readback sequence, or -1 when absent.
		};

		// out_color: views x channels x rows x columns. tile_orders: room for one number per blending tile of every view;
		// one view leaves it unused. forward() and overflowed() throw after a draw that reported a fault: see FaultWord.
		static ForwardResult forward(const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, float* out_color,
			uint32_t* tile_orders, int device, cudaStream_t stream);
		// Waits for the pair count of a draw; true: it did not fit and the image must be drawn again.
		static bool overflowed(int B, int pair_slot);

		static void backward(const Cameras& cams, const GaussianInputs& scene, const ImageSettings& image,
			int sort_capacity, int bucket_word, StateBuffers<char*> buffers, const uint32_t* dL_dpixels_px2,
			float pixel_gradient_scale, float* projected_grads,
			const Gradients4D& gradients, int device, cudaStream_t stream);

		static void countBlended(int B, int P, int width, int height, int sort_capacity, StateBuffers<char*> buffers,
			const uint8_t* mask, int* counts, cudaStream_t stream);

		static void drawn(int B, int P, StateBuffers<char*> buffers, bool* out_drawn, cudaStream_t stream);
	};
}
