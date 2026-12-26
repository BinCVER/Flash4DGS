// Per-Gaussian counts of marked pixels that blended each splat, and unpacked visibility bits of the last draw.
#include "rasterizer/buffers.h"

#include "common/cuda.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/tile_power.cuh"

#include <cstdint>

namespace
{
// Two pixel rows share one row of pairs in n_contrib, matching forward.cu and backward.cu.
__device__ __forceinline__ uint32_t planePixels(const int W, const int H)
{
	return (uint32_t)W * (uint32_t)(2 * pixel2Rows(H));
}

template <bool CAMERA_BATCH>
__global__ void __launch_bounds__(BLOCK_SIZE) countBlendedCUDA(
	const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	const uint32_t* __restrict__ n_contrib, const uint32_t* __restrict__ max_contrib,
	const uint8_t* __restrict__ mask, const int W, const int H, const TileGrid tiles,
	int* __restrict__ counts)
{
	static_assert(BLOCK_X == 16 && BLOCK_Y == 8 && BLOCK_SIZE == 128, "four warps cover one 16x8 blending tile");
	constexpr uint32_t kWarps = BLOCK_SIZE / 32;

	const uint32_t tile_id = blockIdx.x;
	const uint32_t tile_max = max_contrib[tile_id];
	if (tile_max == 0u)
		return;
	const uint2 range = ranges[tile_id];
	const uint32_t list_count = range.y - range.x;
	if (list_count == 0u)
		return;

	auto block = cg::this_thread_block();
	const uint32_t rank = threadIdx.x;
	const uint32_t lane = rank & 31u;
	const uint32_t warp = rank >> 5;
	const TileCamera tile = tileCamera<CAMERA_BATCH>(tile_id, tiles);
	const uint32_t view = CAMERA_BATCH ? tile.cam : 0u;
	const uint32_t pix_x = tile.tile_x * BLOCK_X + rank % BLOCK_X;
	const uint32_t pix_y = tile.tile_y * BLOCK_Y + rank / BLOCK_X;
	const bool inside = pix_x < (uint32_t)W && pix_y < (uint32_t)H;

	// Using n_contrib (packed with exit_T) gives the exact last blended splat for both unsplit and split tiles.
	uint32_t pix_last = 0u;
	if (inside && mask[((size_t)view * (uint32_t)H + pix_y) * (uint32_t)W + pix_x] != 0u)
	{
		const size_t state_pix_id = (size_t)view * planePixels(W, H)
			+ 2u * ((size_t)(uint32_t)W * (pix_y >> 1) + pix_x) + (pix_y & 1u);
		pix_last = n_contrib[state_pix_id] & kContributorMask;
	}

	const uint32_t warp_limit = __reduce_max_sync(kFullMask, pix_last);
	__shared__ uint32_t warp_max[kWarps];
	if (lane == 0u)
		warp_max[warp] = warp_limit;
	block.sync();
	const uint32_t tile_limit = min(max(max(warp_max[0], warp_max[1]), max(warp_max[2], warp_max[3])),
		min(list_count, tile_max));
	if (tile_limit == 0u)
		return;

	__shared__ __align__(16) Splat2RowCoefficients collected_rows[BLOCK_Y * (BLOCK_SIZE / 2)];
	__shared__ __align__(8) __half2 collected_slope[BLOCK_SIZE / 2];
	__shared__ uint32_t collected_id[BLOCK_SIZE];
	__shared__ uint8_t warp_hits[kWarps][BLOCK_SIZE];
	const CollectedSplats collected = {collected_rows, collected_slope, nullptr};
	const float2 pixf = {(float)pix_x, (float)pix_y};
	const float2 ref2 = doubledTileReference(pixf, rank);
	const PixelRow row = pixelRow(collected, rank);

	for (uint32_t round_begin = 0u; round_begin < tile_limit; round_begin += BLOCK_SIZE)
	{
		const uint32_t chunk = min((uint32_t)BLOCK_SIZE, tile_limit - round_begin);
		const uint32_t pair_limit = (chunk + 1u) & ~1u;
		#pragma unroll
		for (uint32_t w = 0u; w < kWarps; ++w)
			warp_hits[w][rank] = 0u;
		if (rank < chunk)
		{
			const uint32_t splat = point_list[range.x + round_begin + rank];
			collected_id[rank] = splat;
			const Mean2DConicOpacity mean2D_conic_opacity = means2D_conic_opacity[splat];
			const RGBOpacity appearance = rgb_opacity[splat];
			storeRows(collected, (int)rank, tileCholeskyTerms(mean2D_conic_opacity.xy,
				conicCholesky(mean2D_conic_opacity), ref2, __high2float(appearance.bo)));
		}
		if ((chunk & 1u) != 0u && rank == chunk)
			storeRows(collected, (int)chunk, emptyTileCholeskyTerms());
		block.sync();

		if (round_begin < warp_limit)
		{
			const uint32_t warp_chunk = min(pair_limit, warp_limit - round_begin);
			for (uint32_t j = 0u; j < warp_chunk; j += 2u)
			{
				const __half2 power = splat2Power(row.coefficients[j >> 1], collected.slope[j >> 1], row.lx);
				const bool hit0 = round_begin + j < pix_last && !belowMinAlpha(__low2half(power));
				const bool hit1 = round_begin + j + 1u < pix_last && !belowMinAlpha(__high2half(power));
				const uint32_t hits0 = __popc(__ballot_sync(kFullMask, hit0));
				const uint32_t hits1 = __popc(__ballot_sync(kFullMask, hit1));
				if (lane == 0u)
				{
					warp_hits[warp][j] = (uint8_t)hits0;
					warp_hits[warp][j + 1u] = (uint8_t)hits1;
				}
			}
		}
		block.sync();

		// One global atomic per (tile, splat) instead of up to 128 from individual pixels.
		if (rank < chunk)
		{
			const uint32_t hits = (uint32_t)warp_hits[0][rank] + (uint32_t)warp_hits[1][rank]
				+ (uint32_t)warp_hits[2][rank] + (uint32_t)warp_hits[3][rank];
			if (hits != 0u)
				atomicAdd(counts + collected_id[rank], (int)hits);
		}
	}
}

constexpr int kDrawnThreads = 256;

__global__ void __launch_bounds__(kDrawnThreads) unpackDrawnCUDA(
	const int P, const uint32_t* __restrict__ visibility_filter_bits, bool* __restrict__ out_drawn)
{
	const int idx = (int)(blockIdx.x * kDrawnThreads + threadIdx.x);
	if (idx >= P)
		return;
	const int view = (int)blockIdx.y;
	const int words = visibilityWords(P);
	out_drawn[(size_t)view * P + idx] = gaussianVisible(visibility_filter_bits + (size_t)view * words, idx);
}
}

void CudaRasterizer::Rasterizer::countBlended(const int B, const int P, const int width, const int height,
	const int sort_capacity, StateBuffers<char*> buffers, const uint8_t* mask, int* counts, cudaStream_t stream)
{
	if (B <= 0 || P <= 0)
		return;
	requireCuda(cudaMemsetAsync(counts, 0, (size_t)B * P * sizeof(int), stream), "count_blended clear");
	if (width <= 0 || height <= 0 || sort_capacity <= 0)
		return;
	auto geom_cursor = reinterpret_cast<std::uintptr_t>(buffers.geometry);
	auto binning_cursor = reinterpret_cast<std::uintptr_t>(buffers.binning);
	auto image_cursor = reinterpret_cast<std::uintptr_t>(buffers.image);
	const GeometryState geomState = GeometryState::fromChunk(geom_cursor, (size_t)B * P);
	const BinningState binningState = BinningState::fromChunk(binning_cursor, (size_t)sort_capacity);
	const int total_tiles = B * horizontalTiles(width) * verticalTiles(height);
	const ImageState imgState = ImageState::fromChunk(
		image_cursor, contributorWords(B, width, height), (size_t)total_tiles);
	const auto kernel = B > 1 ? countBlendedCUDA<true> : countBlendedCUDA<false>;
	launch_graph::launchKernel(stream, kernel, dim3((unsigned int)total_tiles), dim3(BLOCK_SIZE), 0u,
		imgState.ranges, binningState.point_list, geomState.means2D_conic_opacity, geomState.rgb_opacity,
		imgState.n_contrib, imgState.max_contrib, mask, width, height, tileGrid(width, height), counts);
}

void CudaRasterizer::Rasterizer::drawn(const int B, const int P, StateBuffers<char*> buffers, bool* out_drawn,
	cudaStream_t stream)
{
	if (B <= 0 || P <= 0)
		return;
	auto geom_cursor = reinterpret_cast<std::uintptr_t>(buffers.geometry);
	const GeometryState geomState = GeometryState::fromChunk(geom_cursor, (size_t)B * P);
	launch_graph::launchKernel(stream, unpackDrawnCUDA, dim3((unsigned int)blocksFor(P, kDrawnThreads), (unsigned int)B),
		dim3(kDrawnThreads), 0u, P, geomState.visibility_filter_bits, out_drawn);
}
