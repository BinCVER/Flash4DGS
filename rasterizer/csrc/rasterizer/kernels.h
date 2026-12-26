// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include "common/cuda.h"
#include "common/radix_sort.h"
#include "rasterizer/rasterizer.h"

namespace pair_capacity { struct ReadbackSlot; }
namespace CudaRasterizer
{
	struct GeometryState;
	struct BinningState;
	struct ImageState;
	struct SampleState;
}

constexpr int kMinBucketShift = 4;
constexpr int kMidBucketShift = 5;
constexpr int kMaxBucketShift = 6;
constexpr int kBucketWarpsPerBlock = 1;

__host__ __device__ __forceinline__ int packedKeyEndBit(int packed_begin_bit)
{
	return kPairKeyDepthBudget + packed_begin_bit;
}

namespace FORWARD
{
	struct PreprocessOutput
	{
		Mean2DConicOpacity* means2D_conic_opacity;
		dim3 grid;
		uint32_t* tiles_touched;
		float* depth;
		RGBOpacity* rgb_opacity;
		uint32_t* visibility_filter_bits;
		uint64_t* point_list_keys_ids_unsorted;
		unsigned int* emit_counter;
		unsigned int emit_cap;
		float depth_scale;
		int packed_begin_bit;
		uint4* large_splat_list;
		unsigned int counted_large_cap;
	};

	struct PreprocessRecords
	{
		int preprocess = -1;
		int walk = -1;
	};

	void preprocess(launch_graph::List& list,
		const CudaRasterizer::Rasterizer::GaussianInputs& scene, const CudaRasterizer::Rasterizer::ImageSettings& image,
		const CudaRasterizer::Rasterizer::Cameras& cams, uint32_t* clamped_bits, const PreprocessOutput& out,
		PreprocessRecords& records);

	constexpr unsigned int kLargeSplatTiles = 64u;
	inline unsigned int largeSplatCapacity(unsigned int pair_cap)
	{
		return pair_cap / (kLargeSplatTiles + 1u) + 1u;
	}
	constexpr int kLargeSplatThreads = 128;
	constexpr int kMaxCountedSlices = 16;
	static_assert(kMaxCountedSlices >= 1, "kMaxCountedSlices");
	// emit_counter words: pairs, counted large splats, uncounted large splats, whether the pairs passed 2^32.
	enum EmitCounter : unsigned int { kEmitPairs, kEmitCountedLarge, kEmitUncountedLarge, kEmitWrapped, kEmitCounterWords };
	// large_splat_list size in uint4: the counted items, then one uint2 uncounted item per splat.
	inline size_t largeSplatListItems(unsigned int pair_cap, size_t splats)
	{
		return (size_t)largeSplatCapacity(pair_cap) + (splats + 1) / 2;
	}

	struct TileSplitPixels
	{
		__half* tile_split_local_T;
		uint2* tile_split_exit;
		uint32_t* tile_split_last;
	};

	struct TileSplit
	{
		const uint32_t* tile_split_first;
		const uint32_t* tile_split_list;
		const uint32_t* tile_split_count;
		uint32_t* render_work_counter;
		TileSplitPixels pixels;
		uint32_t* tile_split_local_T_ready;
		uint32_t* tile_split_color_ready;
		const uint2* image_plan;
		int num_workers;
		uint32_t tile_split_cap;
		uint32_t* fault;
	};
	// Several views: tiles_per_camera tile numbers per view, one view after the other.
	struct TileOrderTable
	{
		const uint32_t* orders;
		Divisor cameras;
		uint32_t tiles_per_camera;
	};
	// An unsplit tile stores kNoTileSplit with the bucket shift in the low bits.
	constexpr int kBucketShiftBits = 4;
	constexpr uint32_t kBucketShiftMask = (1u << kBucketShiftBits) - 1u;
	constexpr uint32_t kNoTileSplit = ~kBucketShiftMask;

	template <typename Integer>
	constexpr Integer tileSplitCount(Integer depth, Integer tile_split_len)
	{
		return (depth + tile_split_len - Integer{1}) / tile_split_len;
	}

	template <typename Integer>
	constexpr Integer bucketSpan(int shift) { return Integer{1} << shift; }

	template <typename Integer>
	constexpr Integer bucketWordShift(Integer word)
	{
		return word & static_cast<Integer>(kBucketShiftMask);
	}
	static_assert(kNoTileSplit == 0xFFFFFFF0u, "kNoTileSplit keeps the low kBucketShiftBits bits free");

	void render(launch_graph::List& list, dim3 grid, bool camera_batch, const TileSplit& tile_split,
		const uint2* ranges, const uint32_t* point_list, const uint32_t* per_tile_bucket_offset,
		uint32_t* bucket_to_tile, uint2* sampled_T_ar, int W, int H, const Mean2DConicOpacity* means2D_conic_opacity,
		const RGBOpacity* rgb_opacity, uint32_t* n_contrib, uint32_t* max_contrib, const float* bg_color,
		float* out_color, const TileOrderTable& tile_order);

	int trainingResidentBlocks(int B);
}

namespace BACKWARD
{
	struct BucketQueue
	{
		const uint32_t* total;
		const uint32_t* order;
		const uint32_t* order_base;
		const uint2* image_plan;
		uint32_t* work_counter;
		uint32_t cap;
	};
	void render(int B, const uint2* ranges, const uint32_t* point_list,
		int W, int H, const BucketQueue& buckets, int max_shift,
		const uint32_t* per_tile_bucket_offset, const uint32_t* bucket_to_tile, const uint2* sampled_T_ar,
		const Mean2DConicOpacity* means2D_conic_opacity, const RGBOpacity* rgb_opacity, const uint32_t* n_contrib,
		const uint32_t* max_contrib, const uint32_t* dL_dpixels_px2,
		SplatGrad* dL_dsplat, float* dL_dopacity, uint3 background_words, int resident_blocks, float pixel_gradient_scale,
		cudaStream_t stream);

	void backward4D(const CudaRasterizer::Rasterizer::Cameras& cams,
		const CudaRasterizer::Rasterizer::GaussianInputs& scene,
		const uint32_t* visibility_filter_bits, const uint32_t* clamped_bits, const float* projected_grads,
		const Gradients4D& gradients, cudaStream_t stream);

	int bucketActiveWarps(int device, int B);
	// background: the kernel for a background other than black.
	cudaError_t queryBucketOccupancy(int B, bool background, int shift, int& per_sm);
}

struct TileSplitPlan
{
	uint32_t* tile_split_first;
	uint32_t* tile_split_list;
	uint32_t* tile_split_count;
	uint32_t* tile_split_local_T_ready;
	uint32_t* tile_split_color_ready;
	uint32_t cap;
	uint2* image_plan;
};

constexpr double kLightBucketWaves = 1.0;
constexpr double kHeavyBucketWaves = 8.0;

struct ImageTileSplitRule
{
	const unsigned int* d_count;
	unsigned int cap;
	uint32_t tile_split_min;
	uint32_t pairs_per_tile_split;
	double depth_factor;
	uint32_t light_pairs;
	uint32_t heavy_pairs;
};

struct ImageTileSplitPlan
{
	uint32_t tile_split_len;
	uint32_t tile_split_depth;
	int bucket_shift;
};
__host__ __device__ __forceinline__ ImageTileSplitPlan imageTileSplitPlan(const uint32_t pairs,
	const ImageTileSplitRule& r)
{
	ImageTileSplitPlan p;
	const uint32_t m = (uint32_t)BLOCK_SIZE * r.pairs_per_tile_split;
	const uint32_t blocks = pairs / m + (pairs % m + (uint32_t)(BLOCK_SIZE - 1) * r.pairs_per_tile_split) / m;
	const uint32_t len = blocks * (uint32_t)BLOCK_SIZE;
	p.tile_split_len = len > r.tile_split_min ? len : r.tile_split_min;
	p.tile_split_depth = (uint32_t)(r.depth_factor * (double)p.tile_split_len);
	p.bucket_shift = pairs < r.light_pairs ? kMinBucketShift : pairs >= r.heavy_pairs ? kMaxBucketShift
		: kMidBucketShift;
	return p;
}

constexpr int kBucketOffsetThreads = 256;
constexpr int kBucketOffsetItems = 4;
constexpr int kBucketOffsetTiles = kBucketOffsetThreads * kBucketOffsetItems;
inline unsigned int bucketOffsetBlocks(int T)
{
	return ((unsigned int)T + kBucketOffsetTiles - 1u) / kBucketOffsetTiles;
}
struct BucketStatusTail
{
	unsigned long long block_counter;
	uint32_t tile_split_count, render_work_counter;
	uint2 image_plan;
	uint32_t backward_work_counter, order_base;
};
static_assert(sizeof(BucketStatusTail) == 4 * sizeof(unsigned long long) && alignof(BucketStatusTail) == 8
	&& offsetof(BucketStatusTail, tile_split_count) == 8 && offsetof(BucketStatusTail, render_work_counter) == 12
	&& offsetof(BucketStatusTail, image_plan) == 16 && offsetof(BucketStatusTail, backward_work_counter) == 24
	&& offsetof(BucketStatusTail, order_base) == 28, "the bucket status tail is four 64-bit words");
constexpr unsigned int kBucketStatusTail = sizeof(BucketStatusTail) / sizeof(unsigned long long);
inline unsigned int bucketScanStatusWords(int T)
{
	return 2u * (bucketOffsetBlocks(T) + kBucketStatusTail);
}
inline BucketStatusTail* bucketStatusTail(unsigned long long* status, int T)
{
	return reinterpret_cast<BucketStatusTail*>(status + bucketOffsetBlocks(T));
}

constexpr int kWorkOrderThreads = 1024;
constexpr uint32_t kWorkOrderIdsPerThread = 8u;
constexpr uint32_t kWorkOrderWindow = kWorkOrderThreads * kWorkOrderIdsPerThread;
namespace CudaRasterizer
{
	cudaError_t geometryScanTempBytes(size_t P, size_t& bytes);
	void scanPairOffsets(GeometryState& geometry, int points, cudaStream_t stream);
	void duplicatePairs(const Rasterizer::GaussianInputs& scene, const Rasterizer::Cameras& cams,
		const Rasterizer::ImageSettings& image, const GeometryState& geometry, const BinningState& binning, dim3 grid,
		int packed_begin_bit, int packed_end_bit, cudaStream_t stream);
	void recordForwardClear(launch_graph::List& list, const radix_sort::ClearPlan& sort_clear,
		const ImageState& image, int num_tiles);
	void recordTileRanges(launch_graph::List& list, const BinningState& binning, const ImageState& image,
		const float* depth, const unsigned int* emit_counter, int sort_capacity, int B, int width, int height,
		int packed_begin_bit, int sms);
	void recordBucketOffsets(launch_graph::List& list, int num_tiles, const ImageState& image,
		const ImageTileSplitRule& rule, const TileSplitPlan& tile_split);
	void recordPairReadback(launch_graph::List& list, const pair_capacity::ReadbackSlot& readback);
	void recordTileSchedule(launch_graph::List& list, int num_tiles, int views, const uint2* ranges, uint32_t* orders);
	void recordBucketWorkOrder(launch_graph::List& list, const ImageState& image, const SampleState& sample,
		int num_tiles, BucketStatusTail* status, unsigned int cap);
}
