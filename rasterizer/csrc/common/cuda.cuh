// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include "common/cuda.h"
#include "common/launch_graph.h"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

constexpr int kReadbackThreads = 32;

__device__ __forceinline__ uint32_t divide(const uint32_t x, const Divisor by, uint32_t& remainder)
{
	const uint32_t q = __umulhi(x, by.reciprocal), r = x - q * by.d;
	remainder = r >= by.d ? r - by.d : r;
	return q + (r >= by.d);
}
__device__ __forceinline__ uint32_t divide(const uint32_t x, const Divisor by) { uint32_t r; return divide(x, by, r); }

constexpr unsigned int kFullMask = 0xffffffffu;

__device__ __forceinline__ unsigned int clampedCount(const unsigned int* count, const unsigned int capacity)
{
	const unsigned int observed = *count;
	return observed < capacity ? observed : capacity;
}

// The word is host memory, which the CPU reads without waiting for the kernel.
__device__ __noinline__ inline void reportFault(uint32_t* const word, const uint32_t fault)
{
	*reinterpret_cast<volatile uint32_t*>(word) = fault;
	__threadfence_system();
}

__device__ __forceinline__ void prefetchL2(const void* line)
{
	asm volatile("prefetch.global.L2 [%0];" :: "l"(line));
}

template <typename T, int WIDTH = 32>
__device__ __forceinline__ T warpInclusiveSum(const T value, const int lane)
{
	T inclusive = value;
	#pragma unroll
	for (int d = 1; d < WIDTH; d <<= 1)
	{
		const T up = __shfl_up_sync(kFullMask, inclusive, d);
		if (lane >= d)
			inclusive += up;
	}
	return inclusive;
}

namespace launch_graph {

template <typename... P, typename... A>
void launchKernel(cudaStream_t stream, void (*kernel)(P...), const dim3 grid, const dim3 block, const unsigned int smem,
	A&&... a)
{
	kernel<<<grid, block, smem, stream>>>(std::forward<A>(a)...);
	requireCuda(cudaGetLastError(), "kernel launch");
}

}
