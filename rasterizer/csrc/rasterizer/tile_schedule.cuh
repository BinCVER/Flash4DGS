// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once
#include <memory>
#include <cub/block/block_scan.cuh>

#include "common/cuda.cuh"

// The blending tiles of each view in the order of falling list length, by a counting sort with 32 bins per octave.
namespace tile_schedule
{
constexpr int kMantissaBits = 5;
constexpr unsigned int kMantissas = 1u << kMantissaBits;
constexpr unsigned int kBins = 32u * kMantissas;
constexpr unsigned int kThreads = 128u;
static_assert(kBins % kThreads == 0);

// Zero between two draws: the last block of a view clears what it used.
struct Scratch
{
	unsigned int* bins = nullptr;
	unsigned int* used = nullptr;
	unsigned int* done = nullptr;
};

inline Scratch& scratch()
{
	struct Owner {
		std::unique_ptr<unsigned int, decltype(&cudaFree)> storage{nullptr, &cudaFree};
		Scratch regions;

		Owner()
		{
			const size_t words = kMaxBatchViews * (2u * kBins + 1u);
			const size_t bytes = words * sizeof(unsigned int);
			unsigned int* p = nullptr;
			requireCuda(cudaMalloc(&p, bytes), "tile schedule scratch allocation");
			storage.reset(p);
			requireCuda(cudaMemset(p, 0, bytes), "tile schedule scratch initialization");
			regions = {p, p + kMaxBatchViews * kBins, p + 2u * kMaxBatchViews * kBins};
		}
	};
	static Owner owner;
	return owner.regions;
}

__device__ __forceinline__ unsigned int binOf(unsigned int w)
{
	if (w == 0u)
		return 0u;
	const int e = 31 - __clz((int)w);
	const int shift = e > kMantissaBits ? e - kMantissaBits : 0;
	const unsigned int m = (w >> shift) & (kMantissas - 1u);
	return (unsigned int)e * kMantissas + m;
}

__device__ __forceinline__ unsigned int binAt(int t, const uint2* __restrict__ ranges)
{
	const uint2 r = ranges[t];
	return binOf(r.y - r.x);
}

__global__ void __launch_bounds__(kThreads) histogramCUDA(int n, const uint2* __restrict__ all_ranges,
	unsigned int* __restrict__ all_bins)
{
	const uint2* __restrict__ ranges = all_ranges + blockIdx.y * n;
	unsigned int* __restrict__ bins = all_bins + blockIdx.y * kBins;
	__shared__ unsigned int s_hist[kBins];
	for (unsigned int i = threadIdx.x; i < kBins; i += kThreads)
		s_hist[i] = 0u;
	__syncthreads();
	const int t = (int)(blockIdx.x * kThreads + threadIdx.x);
	if (t < n)
		atomicAdd(&s_hist[binAt(t, ranges)], 1u);
	__syncthreads();
	for (unsigned int i = threadIdx.x; i < kBins; i += kThreads)
	{
		const unsigned int c = s_hist[i];
		if (c != 0u)
			atomicAdd(&bins[i], c);
	}
}

__global__ void __launch_bounds__(kThreads) scatterCUDA(int n, const uint2* __restrict__ all_ranges,
	unsigned int* __restrict__ orders, unsigned int* __restrict__ all_bins, unsigned int* __restrict__ all_used,
	unsigned int* __restrict__ all_done)
{
	const unsigned int view = blockIdx.y;
	const uint2* __restrict__ ranges = all_ranges + view * n;
	unsigned int* __restrict__ order_out = orders + view * n;
	unsigned int* __restrict__ bins = all_bins + view * kBins;
	unsigned int* __restrict__ used = all_used + view * kBins;
	unsigned int* const done = all_done + view;
	typedef cub::BlockScan<unsigned int, kThreads> BlockScan;
	constexpr int PER = (int)(kBins / kThreads);
	__shared__ typename BlockScan::TempStorage s_scan;
	__shared__ unsigned int s_off[kBins];
	__shared__ bool s_last;

	unsigned int v[PER];
	unsigned int excl[PER];
	#pragma unroll
	for (int j = 0; j < PER; ++j)
		v[j] = bins[kBins - 1u - (threadIdx.x * PER + j)];
	BlockScan(s_scan).ExclusiveSum(v, excl);
	#pragma unroll
	for (int j = 0; j < PER; ++j)
		s_off[kBins - 1u - (threadIdx.x * PER + j)] = excl[j];
	__syncthreads();

	const int t = (int)(blockIdx.x * kThreads + threadIdx.x);
	const bool valid = t < n;
	const unsigned int active = __ballot_sync(kFullMask, valid);
	if (valid)
	{
		const unsigned int b = binAt(t, ranges);
		const unsigned int lane = threadIdx.x & (kMantissas - 1u);
		const unsigned int peers = __match_any_sync(active, b);
		const unsigned int leader = (unsigned int)__ffs((int)peers) - 1u;
		const unsigned int rank = (unsigned int)__popc(peers & ((1u << lane) - 1u));
		unsigned int base = 0u;
		if (lane == leader)
			base = atomicAdd(&used[b], (unsigned int)__popc(peers));
		base = __shfl_sync(peers, base, (int)leader);
		const unsigned int pos = s_off[b] + base + rank;
		order_out[pos] = (unsigned int)t;
	}

	__threadfence();
	__syncthreads();
	if (threadIdx.x == 0)
		s_last = atomicAdd(done, 1u) == gridDim.x - 1u;
	__syncthreads();
	if (s_last)
	{
		__threadfence();
		for (unsigned int i = threadIdx.x; i < kBins; i += kThreads)
		{
			bins[i] = 0u;
			used[i] = 0u;
		}
		if (threadIdx.x == 0)
			*done = 0u;
	}
}
}
