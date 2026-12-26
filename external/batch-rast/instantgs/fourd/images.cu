#include "fourd/images.h"

#include "common/cuda.cuh"
#include "common/launch_graph.h"
#include "rasterizer/kernels.h"

// The backward blending pass reads two pixel rows as one FP16 pair; Torch has planes of floats.
constexpr int kImageThreads = 128;
__global__ void __launch_bounds__(kImageThreads) pairsFromImageCUDA(const int W, const int H, const float scale,
	const float* __restrict__ image, __half2* __restrict__ pairs)
{
	const int x = (int)(blockIdx.x * kImageThreads + threadIdx.x), y = 2 * (int)blockIdx.y;
	if (x >= W)
		return;
	const float* const plane = image + (size_t)blockIdx.z * H * W;
	const float upper = scale * plane[(size_t)y * W + x], lower = y + 1 < H ? scale * plane[(size_t)(y + 1) * W + x] : 0.0f;
	pairs[(size_t)(blockIdx.z * pixel2Rows(H) + blockIdx.y) * W + x] = __floats2half2_rn(upper, lower);
}

void pairsFromImage(int planes, int W, int H, float scale, const float* image, __half2* pairs, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, pairsFromImageCUDA, dim3(blocksFor(W, kImageThreads), pixel2Rows(H), planes),
		dim3(kImageThreads), 0u, W, H, scale, image, pairs);
}
