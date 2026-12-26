// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "fourd/gaussian4d.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/tile_power.cuh"
#include "rasterizer/tile_walk.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cub/block/block_reduce.cuh>
#include <cuda/atomic>

namespace FORWARD
{
constexpr uint32_t bucketMask(int shift) { return bucketSpan<uint32_t>(shift) - 1u; }
}

__device__ __forceinline__ __half opacityExponent(const __half opacity)
{
	return __float2half_rn(log2Approx(__half2float(opacity)));
}

struct ShCache
{
	bool loaded = false;
	int L = 0;
	vec3 dc = vec3(0.0f);
	const float* rest = nullptr;
};

__device__ __forceinline__ vec3 splatColor(const Scene4D& scene, const int idx, const vec3 mu, const vec3 campos,
	const float d, const float omega_T, ShCache& sh, uint32_t& clamp_bits)
{
	if (!sh.loaded)
	{
		sh.loaded = true;
		sh.dc = SH_C0 * fourd::loadVec3(scene.dc, (size_t)idx);
		sh.L = max(0, min((int)scene.levels[idx], scene.level_cap));
		if (sh.L > 0)
			sh.rest = scene.rest + (size_t)scene.row_ptr[idx] * 3;
	}
	vec3 result = sh.dc;
	if (sh.L > 0)
	{
		const float* const rest = sh.rest;
		float inv_len;
		const ShDirection sd(fourd::safeViewDirection(mu - campos, inv_len));
		if (sh.L <= 3)
		{
			forEachRestCoefficient(sh.L, [&](const int k) {
				result += shRestBasis(k, sd) * fourd::loadVec3(rest, (size_t)k);
			});
		}
		else
		{
			const float c1 = cosf(omega_T * d);
			result += (SH_C0 * c1) * fourd::loadVec3(rest, 15u);
			if (sh.L == 4)
			{
				forEachRestCoefficient(3, [&](const int k) {
					const vec3 coeff = fourd::loadVec3(rest, (size_t)k)
						+ c1 * fourd::loadVec3(rest, (size_t)(16 + k));
					result += shRestBasis(k, sd) * coeff;
				});
			}
			else
			{
				const float c2 = fmaf(2.0f * c1, c1, -1.0f);
				result += (SH_C0 * c2) * fourd::loadVec3(rest, 31u);
				forEachRestCoefficient(3, [&](const int k) {
					const vec3 coeff = fourd::loadVec3(rest, (size_t)k)
						+ c1 * fourd::loadVec3(rest, (size_t)(16 + k))
						+ c2 * fourd::loadVec3(rest, (size_t)(32 + k));
					result += shRestBasis(k, sd) * coeff;
				});
			}
		}
	}
	result += 0.5f;
	clamp_bits = (result.x < 0.0f ? 1u : 0u) | (result.y < 0.0f ? 2u : 0u) | (result.z < 0.0f ? 4u : 0u);
	return max(result, 0.0f);
}

struct PreprocessArgs
{
	Scene4D scene;
	int B;
	uint32_t* clamped_bits;
	float2 image_size, last_pixel;
	Mean2DConicOpacity* means2D_conic_opacity;
	RGBOpacity* rgb_opacity;
	dim3 grid;
	uint32_t* tiles_touched;
	float* depth;
	uint32_t* visibility_filter_bits;
	uint64_t* point_list_keys_ids_unsorted;
	unsigned int* emit_counter;
	unsigned int emit_cap;
	float depth_scale;
	float omega_T;
	int packed_begin_bit;
	uint4* large_splat_list;
	unsigned int counted_large_cap;
	ViewSource views[kMaxBatchViews];
};

constexpr int kPreprocessThreads = 64;

__device__ __forceinline__ uint2* uncountedLargeList(uint4* large_splat_list, const unsigned int counted_large_cap)
{
	const size_t counted_items = (size_t)counted_large_cap * (sizeof(uint4) / sizeof(uint2));
	return reinterpret_cast<uint2*>(large_splat_list) + counted_items;
}

struct PairRequest
{
	float depth;
	uint32_t tiles_count = 0u;
};

// The first of `count` places in the list of pairs. Notes when the counter starts again at zero.
__device__ __forceinline__ uint32_t reservePairs(unsigned int* emit_counter, const uint32_t count)
{
	const uint32_t first = atomicAdd(emit_counter + FORWARD::kEmitPairs, count);
	if (first + count < first)
		emit_counter[FORWARD::kEmitWrapped] = 1u;
	return first;
}

__device__ __forceinline__ uint32_t reserveBlockPairs(const uint32_t count, unsigned int* emit_counter)
{
	constexpr int kWarps = kPreprocessThreads / 32;
	static_assert(kWarps <= 32, "the first warp scans the warp totals");
	__shared__ uint32_t warp_base[kWarps];
	const int lane = (int)(threadIdx.x & 31);
	const uint32_t inclusive = __any_sync(kFullMask, count != 0u) ? warpInclusiveSum(count, lane) : count;
	if (lane == 31)
		warp_base[threadIdx.x >> 5] = inclusive;
	__syncthreads();

	if (threadIdx.x < 32)
	{
		const uint32_t warp_total = lane < kWarps ? warp_base[lane] : 0u;
		const uint32_t through = warpInclusiveSum<uint32_t, kWarps>(warp_total, lane);
		const uint32_t total = __shfl_sync(kFullMask, through, kWarps - 1);
		uint32_t block_base = 0u;
		if (lane == 0 && total != 0u)
			block_base = reservePairs(emit_counter, total);
		block_base = __shfl_sync(kFullMask, block_base, 0);
		if (lane < kWarps)
			warp_base[lane] = block_base + through - warp_total;
	}
	__syncthreads();
	return count != 0u ? warp_base[threadIdx.x >> 5] + inclusive - count : 0u;
}

__device__ __forceinline__ void emitPackedPairs(const PreprocessArgs& a, const PairRequest& r,
	const Mean2DConicOpacity mean2D_conic_opacity, const uint32_t splat, const uint32_t off, const uint32_t cam)
{
	const uint32_t tiles_count = r.tiles_count;
	if (off >= a.emit_cap)
		return;
	const int packed_end_bit = packedKeyEndBit(a.packed_begin_bit);
	if (tiles_count > a.emit_cap - off)
	{
		padSentinels(a.point_list_keys_ids_unsorted, 0u, off, a.emit_cap, a.packed_begin_bit, packed_end_bit);
		return;
	}
	if (tiles_count > FORWARD::kLargeSplatTiles)
	{
		const unsigned int item = atomicAdd(a.emit_counter + FORWARD::kEmitCountedLarge, 1u);
		if (item < a.counted_large_cap)
		{
			a.large_splat_list[item] = make_uint4(splat, off, tiles_count,
				encodePackedSortDepth(r.depth, a.packed_begin_bit, a.depth_scale));
			return;
		}
	}

	const uint32_t tile_base = cam * (uint32_t)(a.grid.x * a.grid.y);
	writePairKeys(mean2D_conic_opacity, a.grid, a.scene.compact_box_mult, a.last_pixel,
		PairKeyEmit{a.point_list_keys_ids_unsorted, off, splat, tile_base, tiles_count, r.depth, a.depth_scale,
			a.packed_begin_bit, packed_end_bit});
}

__device__ __forceinline__ void queueUncountedLargeSplat(const PreprocessArgs& a, const uint32_t splat,
	const float depth)
{
	uncountedLargeList(a.large_splat_list,
		a.counted_large_cap)[atomicAdd(a.emit_counter + FORWARD::kEmitUncountedLarge, 1u)] =
		make_uint2(splat, encodePackedSortDepth(depth, a.packed_begin_bit, a.depth_scale));
}

template <bool EMIT, bool FILTERS>
__device__ __forceinline__ bool preprocessGaussian(const PreprocessArgs& a, const int cam, const int idx,
	const uint32_t splat, const vec3 mu, const float alpha_raw, const fourd::Gaussian4D<FILTERS>& g,
	const float d, const float delta, const float m, ShCache& sh, uint32_t& clamp_bits,
	PairRequest& pairs, Mean2DConicOpacity& mean2D_out)
{
	const View4D view = fourd::loadView(a.views[cam]);
	const vec3 p = mu + delta * g.v0;
	fourd::ViewProjection<FILTERS, false> pr;
	if (!fourd::projectToView<FILTERS, false>(g, p, view, a.scene.mip_variance, pr))
		return false;

	float peak_opacity;
	if constexpr (FILTERS)
	{
		const float factor = g.g3 * pr.g2;
		if (!(factor > 0.0f))
			return false;
		peak_opacity = alpha_raw * m * factor;
	}
	else
		peak_opacity = alpha_raw * m;
	if (!(peak_opacity > 0.0f))
		return false;
	const __half opacity_h = __float2half_rn(peak_opacity);

	const float2 point_image = {
		0.5f * ((pr.ndc_x + 1.0f) * a.image_size.x - 1.0f),
		0.5f * ((pr.ndc_y + 1.0f) * a.image_size.y - 1.0f)
	};
	const Mean2DConicOpacity mean2D_conic_opacity = packConicOpacity(
		point_image, {pr.S_xx, pr.S_xy, pr.S_yy}, pr.det_S, opacity_h);
	const float4 con_o = conicOpacity(mean2D_conic_opacity);
	const TileWalkGeometry geometry = prepareTileWalk(
		mean2D_conic_opacity, a.grid, a.scene.compact_box_mult, a.last_pixel);
	if (!geometry.valid)
		return false;

	const bool uncounted = EMIT && geometry.rect_hi.x - geometry.rect_lo.x > FORWARD::kMaxCountedSlices;
	const uint32_t tiles_count = uncounted ? 0u
		: processTiles<Count>(geometry, con_o, mean2D_conic_opacity.xy, a.grid, PairKeyEmit{});
	if (tiles_count == 0u && !rectangleTouched(geometry, mean2D_conic_opacity.xy, con_o, a.grid))
		return false;

	a.means2D_conic_opacity[splat] = mean2D_conic_opacity;
	a.depth[splat] = pr.zc;
	if (uncounted)
		queueUncountedLargeSplat(a, splat, pr.zc);
	if constexpr (!EMIT)
		a.tiles_touched[splat] = tiles_count;
	if (tiles_count == 0u && !uncounted)
		return true;

	const vec3 campos(view.campos[0], view.campos[1], view.campos[2]);
	const vec3 color = splatColor(a.scene, idx, mu, campos, d, a.omega_T, sh, clamp_bits);
	a.rgb_opacity[splat] = {
		__floats2half2_rn(color.x, color.y),
		__halves2half2(__float2half_rn(color.z), opacityExponent(opacity_h))
	};
	if constexpr (EMIT)
	{
		if (!uncounted)
		{
			pairs = {pr.zc, tiles_count};
			mean2D_out = mean2D_conic_opacity;
		}
	}
	return true;
}

__device__ __forceinline__ uint32_t storeVisibilityWord(
	const int idx, const bool visible, const int P, uint32_t* __restrict__ camera_words)
{
	const uint32_t word = __ballot_sync(kFullMask, visible);
	if ((threadIdx.x & 31) == 0 && idx < P)
		camera_words[idx >> 5] = word;
	return word;
}

template <bool EMIT, bool FILTERS>
__global__ void __launch_bounds__(kPreprocessThreads) preprocessCUDA(const __grid_constant__ PreprocessArgs a)
{
	static_assert(kMaxBatchViews == 4, "m_view uses fourd::select4");
	const int idx = (int)cg::this_grid().thread_rank();
	const int P = a.scene.P;
	const bool in_range = idx < P;
	const uint32_t words = (uint32_t)visibilityWords(P);

	uint32_t alive_mask = 0u;
	float m_view[kMaxBatchViews] = {0.0f, 0.0f, 0.0f, 0.0f};
	float mu_t = 0.0f;
	float inv_tau = 0.0f;
	bool normal_tau = false;
	fourd::TimeSlicePrep ts;
	if (in_range)
	{
		ts = fourd::prepareTimeSlice(a.scene, idx);
		if (ts.tau > 0.0f)
		{
			mu_t = a.scene.ts[idx];
			normal_tau = ts.tau >= fourd::kNormalFloatMin;
			inv_tau = normal_tau ? 1.0f / ts.tau : 0.0f;
			#pragma unroll
			for (int v = 0; v < kMaxBatchViews; ++v)
			{
				if (v >= a.B)
					break;
				const float d = a.views[v].timestamp - mu_t;
				const float delta = normal_tau ? d * inv_tau : d / ts.tau;
				const float neg_half_d2 = -0.5f * delta * delta;
				if (neg_half_d2 > fourd::kTimeAliveNegHalfDeltaSq)
				{
					const float m = expf(neg_half_d2);
					if (m > fourd::kTimeAliveCutoff)
					{
						m_view[v] = m;
						alive_mask |= 1u << v;
					}
				}
			}
		}
	}

	vec3 mu(0.0f);
	float alpha_raw = 0.0f;
	fourd::Gaussian4D<FILTERS> g{};
	if (alive_mask != 0u)
	{
		if constexpr (FILTERS)
		{
			const float f_smooth = a.scene.smoothing != nullptr ? a.scene.smoothing[idx] : 0.0f;
			g = fourd::buildGaussian4D<true>(ts, f_smooth);
		}
		else
			g = fourd::buildGaussian4D<false>(ts);
		mu = fourd::loadVec3(a.scene.means3D, (size_t)idx);
		alpha_raw = fourd::sigmoidf(a.scene.opacities[idx]);
	}

	ShCache sh;
	size_t splat_idx = (size_t)idx;
	for (int v = 0; v < a.B; ++v, splat_idx += (size_t)P)
	{
		uint32_t clamp_bits = 0u;
		PairRequest pairs;
		Mean2DConicOpacity mean2D_conic_opacity{};
		const uint32_t splat = (uint32_t)splat_idx;
		bool visible = false;
		if (((alive_mask >> v) & 1u) != 0u)
		{
			const float d = a.views[v].timestamp - mu_t;
			const float delta = normal_tau ? d * inv_tau : d / ts.tau;
			visible = preprocessGaussian<EMIT, FILTERS>(a, v, idx, splat, mu, alpha_raw, g,
				d, delta, fourd::select4(m_view, v), sh, clamp_bits, pairs, mean2D_conic_opacity);
		}
		if constexpr (!EMIT)
			if (in_range && !visible)
				a.tiles_touched[splat] = 0u;
		if (a.visibility_filter_bits != nullptr)
		{
			const uint32_t visible_word = storeVisibilityWord(
				idx, visible, P, a.visibility_filter_bits + (uint32_t)v * words);
			if (visible_word != 0u)
			{
				#pragma unroll
				for (int c = 0; c < NUM_CHANNELS; ++c)
					storeVisibilityWord(idx, (clamp_bits >> c) & 1u, P,
						a.clamped_bits + ((uint32_t)c * (uint32_t)a.B + (uint32_t)v) * words);
			}
		}
		if constexpr (EMIT)
		{
			const uint32_t off = reserveBlockPairs(pairs.tiles_count, a.emit_counter);
			if (pairs.tiles_count != 0u)
				emitPackedPairs(a, pairs, mean2D_conic_opacity, splat, off, (uint32_t)v);
		}
	}
}

using FORWARD::kLargeSplatThreads;
constexpr int kLargeSplatWarps = kLargeSplatThreads / 32;
struct LargeSplatWalkShared
{
	float2 upper[kLargeSplatThreads];
	uint32_t first[kLargeSplatThreads];
	uint32_t count[kLargeSplatThreads];
	int min_tile_v[kLargeSplatThreads];
	uint32_t warp_total[kLargeSplatWarps];
	uint32_t round_base;
};

__device__ __forceinline__ uint32_t walkTilesBlock(LargeSplatWalkShared& sh,
	const TileWalkGeometry& g, const float2 p, const float4 con_o,
	const dim3 grid, const uint32_t idx, const uint32_t off,
	const uint32_t depth_key, uint64_t* keys, const uint32_t tile_base,
	const uint32_t max_emit, const int packed_begin_bit, const int packed_end_bit,
	unsigned int* const reserve, const unsigned int cap)
{
	const int tid = threadIdx.x;
	const int lane = tid & 31;
	const int warp = tid >> 5;
	const uint64_t key_without_tile = packBinningKeyPayload(depth_key, idx, packed_begin_bit, packed_end_bit);
	const float tile_u = g.along_y ? WALK_Y : BLOCK_X;
	const float inv_tile_v = g.along_y ? 1.0f / BLOCK_X : 1.0f / WALK_Y;
	const int2 rect_lo = g.cut_lo, rect_hi = g.cut_hi;
	const float2 empty_span = { g.hi.y, g.lo.y };
	const float first_u = rect_lo.x * tile_u;
	const float2 first_min = firstSpan(g, con_o, p, first_u);

	const int slices = rect_hi.x - rect_lo.x;
	float2 carry = empty_span;
	uint32_t walked = 0;
	for (int round_begin = 0; round_begin < slices; round_begin += kLargeSplatThreads)
	{
		const int u = rect_lo.x + round_begin + tid;
		const bool in = round_begin + tid < slices;
		const float min_line = u * tile_u;
		const float max_line = min_line + tile_u;
		const bool computed = in && max_line <= g.hi.x;
		float2 upper = {0.0f, 0.0f};
		if (computed)
			upper = computeEllipseIntersection(con_o, g.disc, g.t, p, g.along_y, max_line, g.inv_a_v);
		sh.upper[tid] = upper;
		const int computed_count = __syncthreads_count(computed);
		const float2 latest = computed_count > 0 ? sh.upper[computed_count - 1] : carry;
		if (!computed)
			upper = latest;
		const float2 lower = tid > 0
			? (tid - 1 < computed_count ? sh.upper[tid - 1] : latest)
			: (round_begin == 0 ? first_min : carry);
		carry = latest;

		const int2 tiles = sliceTiles(g, min_line, max_line, lower, upper, inv_tile_v, rect_lo, rect_hi);
		const int min_tile_v = tiles.x;
		const int max_tile_v = tiles.y;
		const uint32_t count = in ? (uint32_t)max(0, max_tile_v - min_tile_v) : 0u;

		const uint32_t inclusive = __any_sync(kFullMask, count != 0u) ? warpInclusiveSum(count, lane) : count;
		if (lane == 31)
			sh.warp_total[warp] = inclusive;
		__syncthreads();
		const uint32_t warp_total = lane < kLargeSplatWarps ? sh.warp_total[lane] : 0u;
		const uint32_t through = warpInclusiveSum<uint32_t, kLargeSplatWarps>(warp_total, lane);
		const uint32_t warp_base = __shfl_sync(kFullMask, through - warp_total, warp);
		const uint32_t round_tiles = __shfl_sync(kFullMask, through, kLargeSplatWarps - 1);
		sh.first[tid] = walked + warp_base + inclusive - count;
		sh.count[tid] = count;
		sh.min_tile_v[tid] = min_tile_v;
		if (reserve != nullptr && tid == 0)
			sh.round_base = round_tiles != 0u ? reservePairs(reserve, round_tiles) : 0u;
		__syncthreads();
		uint32_t round_off = off;
		bool round_writes = true;
		if (reserve != nullptr)
		{
			const uint32_t base = sh.round_base;
			round_off = base - walked;
			round_writes = round_tiles != 0u && base < cap && round_tiles <= cap - base;
			if (round_tiles != 0u && base < cap && !round_writes)
			{
				const uint64_t sentinel = packedBinningSentinelKey(packed_begin_bit, packed_end_bit);
				for (uint32_t f = base + (uint32_t)tid; f < cap; f += kLargeSplatThreads)
					keys[f] = sentinel;
			}
		}
		const int round_slices = round_writes ? min(kLargeSplatThreads, slices - round_begin) : 0;
		for (int k = warp; k < round_slices; k += kLargeSplatWarps)
		{
			const uint32_t first = sh.first[k];
			const uint32_t run = sh.count[k];
			const int min_v = sh.min_tile_v[k];
			const int uk = rect_lo.x + round_begin + k;
			for (uint32_t j = lane; j < run && first + j < max_emit; j += 32)
				keys[round_off + first + j] = key_without_tile
					| tileKey(tile_base, walkTileId(g.along_y, uk, min_v + (int)j, grid));
		}
		walked += round_tiles;
	}
	return walked;
}

__global__ void __launch_bounds__(kLargeSplatThreads) walkLargeSplatsCUDA(uint4* __restrict__ large_splat_list,
	unsigned int* __restrict__ emit_counter, const unsigned int emit_cap, const unsigned int counted_large_cap,
	const unsigned int uncounted_large_cap, const Mean2DConicOpacity* __restrict__ means2D_conic_opacity,
	const float compact_box_mult, const dim3 grid, const float2 last_pixel, const Divisor P, const int packed_begin_bit,
	uint64_t* __restrict__ point_list_keys_ids_unsorted)
{
	__shared__ LargeSplatWalkShared sh;
	const unsigned int counted = min(emit_counter[FORWARD::kEmitCountedLarge], counted_large_cap);
	const unsigned int count = counted + min(emit_counter[FORWARD::kEmitUncountedLarge], uncounted_large_cap);
	const uint2* const uncounted = uncountedLargeList(large_splat_list, counted_large_cap);
	const int packed_end_bit = packedKeyEndBit(packed_begin_bit);
	for (unsigned int i = blockIdx.x; i < count; i += gridDim.x)
	{
		const bool reserve = i >= counted;
		uint4 item;
		if (reserve)
		{
			const uint2 queued = uncounted[i - counted];
			item = make_uint4(queued.x, 0u, 0u, queued.y);
		}
		else
			item = large_splat_list[i];
		const uint32_t splat = item.x, off = item.y, tiles = item.z;
		const Mean2DConicOpacity mean2D_conic_opacity = means2D_conic_opacity[splat];
		const float2 p = mean2D_conic_opacity.xy;
		const float4 c = conicOpacity(mean2D_conic_opacity);
		const uint32_t written = walkTilesBlock(sh,
			prepareTileWalk(mean2D_conic_opacity, grid, compact_box_mult, last_pixel), p, c, grid, splat, off, item.w,
			point_list_keys_ids_unsorted, divide(splat, P) * (grid.x * grid.y), reserve ? UINT32_MAX : tiles,
			packed_begin_bit, packed_end_bit, reserve ? emit_counter : nullptr, emit_cap);
		if (threadIdx.x == 0 && !reserve && written != tiles)
			padSentinels(point_list_keys_ids_unsorted, off, written, tiles, packed_begin_bit, packed_end_bit);
	}
}

static int largeSplatGridBlocks()
{
	static const int blocks = residentGrid(walkLargeSplatsCUDA, kLargeSplatThreads, "large splat walk occupancy");
	return blocks;
}
static unsigned int largeSplatBlocks(const unsigned int items)
{
	return std::max(1u, std::min((unsigned int)largeSplatGridBlocks(), items));
}

void FORWARD::preprocess(launch_graph::List& list,
	const CudaRasterizer::Rasterizer::GaussianInputs& scene, const CudaRasterizer::Rasterizer::ImageSettings& image,
	const CudaRasterizer::Rasterizer::Cameras& cams, uint32_t* clamped_bits, const PreprocessOutput& out,
	PreprocessRecords& records)
{
	const int B = cams.B;
	const int W = image.width, H = image.height;
	const bool emit = out.emit_counter != nullptr;
	const bool filters = scene.smoothing != nullptr || scene.mip_variance >= 0.0f;
	const float omega_T = scene.level_cap >= 4 ? fourd::kTwoPi / scene.time_duration : 0.0f;
	PreprocessArgs args = {scene, B, clamped_bits, make_float2((float)W, (float)H), lastPixelCentre(W, H),
		out.means2D_conic_opacity, out.rgb_opacity, out.grid, out.tiles_touched, out.depth, out.visibility_filter_bits,
		out.point_list_keys_ids_unsorted, out.emit_counter, out.emit_cap, out.depth_scale, omega_T,
		out.packed_begin_bit, out.large_splat_list, out.counted_large_cap, {}};
	std::copy_n(cams.views, B, args.views);
	records.preprocess = list.count;
	const auto kernel = emit
		? (filters ? preprocessCUDA<true, true> : preprocessCUDA<true, false>)
		: (filters ? preprocessCUDA<false, true> : preprocessCUDA<false, false>);
	list.add(kernel, dim3(blocksFor(scene.P, kPreprocessThreads)), dim3(kPreprocessThreads), 0u, args);
	if (emit)
	{
		const unsigned int uncounted_large_cap = (unsigned int)B * (unsigned int)scene.P;
		records.walk = list.count;
		list.add(walkLargeSplatsCUDA, dim3(largeSplatBlocks(out.counted_large_cap + uncounted_large_cap)),
			dim3(kLargeSplatThreads), 0u, out.large_splat_list, out.emit_counter, out.emit_cap, out.counted_large_cap,
			uncounted_large_cap, out.means2D_conic_opacity, scene.compact_box_mult, out.grid, lastPixelCentre(W, H),
			divisor(scene.P), out.packed_begin_bit, out.point_list_keys_ids_unsorted);
	}
}

// Transmittance in FP16, colour in FP32: FP16 sums drop the small terms, which darkens the image by about 1e-4.
struct PixelBlend
{
	float3 color;
	__half T;
	uint32_t last_contributor;
	bool closed;  // the next splat would leave less light than stop_T: neither it nor what lies behind it is drawn
};

__device__ __forceinline__ PixelBlend startBlend()
{
	return { { 0.0f, 0.0f, 0.0f }, __float2half_rn(kHalfColorScale), 0u, false };
}

// T_start: what the earlier parts of a split tile let through.
template <bool SCALED>
__device__ __forceinline__ float3 blendedColor(const PixelBlend& px, const float T_start)
{
	if constexpr (SCALED)
		return { T_start * px.color.x, T_start * px.color.y, T_start * px.color.z };
	else
		return px.color;
}

// What was blended since the last call.
template <bool SCALED>
__device__ __forceinline__ float3 takeColor(PixelBlend& px, const float T_start)
{
	const float3 color = blendedColor<SCALED>(px, T_start);
	px.color = { 0.0f, 0.0f, 0.0f };
	return color;
}

__device__ __forceinline__ __half stepTransmittance(const __half T, const __half alpha)
{
	return __hsub(T, __hmul_rn(T, alpha));
}

__device__ __forceinline__ void blendAlpha(PixelBlend& px, const bool skip, const __half alpha, const __half2 rg,
	const __half blue, const uint32_t contributor, const __half stop_T)
{
	const __half weight = __hmul(px.T, alpha), T = __hsub(px.T, weight);
	if (skip || px.closed)
		return;
	if (__hlt(T, stop_T))
	{
		px.closed = true;
		return;
	}
	const float w = __half2float(weight);
	px.color.x = fmaf(__low2float(rg), w, px.color.x);
	px.color.y = fmaf(__high2float(rg), w, px.color.y);
	px.color.z = fmaf(__half2float(blue), w, px.color.z);
	px.T = T;
	px.last_contributor = contributor;
}

__device__ __forceinline__ void storeBucketState(uint2* __restrict__ sampled_T_ar,
	const uint32_t slot, const uint32_t pixel, const __half T, const float3 color)
{
	sampled_T_ar[bucketStateIndex(slot * BLOCK_SIZE + pixel)] = packBucketState(T, color);
}

__device__ __forceinline__ float3 float3Of(const __half (&color)[3])
{
	return { __half2float(color[0]), __half2float(color[1]), __half2float(color[2]) };
}

// The buckets of a tile in front of the one that holds the last splat of a pixel.
__device__ __forceinline__ uint32_t bucketsBeforeLast(const uint32_t last_contributor, const int bucket_shift)
{
	return last_contributor != 0u ? (last_contributor - 1u) >> bucket_shift : 0u;
}

// What the bucket of its last splat added to a pixel. The walk may have gone on and stored it behind that bucket.
template <bool SCALED>
__device__ __forceinline__ float3 lastBucketColor(const uint2* __restrict__ sampled_T_ar, const PixelBlend& px,
	const float T_start, const uint32_t first_bucket, const uint32_t next_slot, const int bucket_shift,
	const uint32_t pixel)
{
	const uint32_t slot = first_bucket + bucketsBeforeLast(px.last_contributor, bucket_shift);
	if (px.last_contributor == 0u || slot >= next_slot)
		return blendedColor<SCALED>(px, T_start);
	__half T, color[3];
	unpackBucketState(sampled_T_ar[bucketStateIndex(slot * BLOCK_SIZE + pixel)], T, color);
	return float3Of(color);
}

// The state behind a bucket holds the colour that the bucket added. The backward pass starts from the colour that lies
// behind the bucket, per unit of the light that is left there: summed from the back it keeps its digits however little
// light that is. color: what the last bucket of the pixel and the background add. Returns the colour of the pixel.
__device__ __forceinline__ float3 finishBucketStates(uint2* __restrict__ sampled_T_ar, const uint32_t first_bucket,
	const uint32_t last_contributor, const int bucket_shift, const uint32_t pixel, float3 color)
{
	for (uint32_t slot = first_bucket + bucketsBeforeLast(last_contributor, bucket_shift); slot-- > first_bucket;)
	{
		uint2* const state = sampled_T_ar + bucketStateIndex(slot * BLOCK_SIZE + pixel);
		__half T, added[3];
		unpackBucketState(__ldcg(state), T, added);
		const float inv_T = __fdividef(1.0f, __half2float(T));
		*state = packBucketState(T, make_float3(color.x * inv_T, color.y * inv_T, color.z * inv_T));
		const float3 front = float3Of(added);
		color = { color.x + front.x, color.y + front.y, color.z + front.z };
	}
	return color;
}

__device__ __forceinline__ float3 overBackground(const float3 color, const __half T, const float* __restrict__ bg_color)
{
	const float light = __half2float(T);
	return { fmaf(light, bg_color[0], color.x), fmaf(light, bg_color[1], color.y), fmaf(light, bg_color[2], color.z) };
}

__device__ __forceinline__ void storeAppearance(const CollectedSplats collected, const int j,
	const RGBOpacity appearance)
{
	Splat2RGB& splats = collected.rgb[j >> 1];
	splats.rg[j & 1] = appearance.rg;
	reinterpret_cast<__half*>(&splats.blue)[j & 1] = __low2half(appearance.bo);
}

template <bool COLOR>
__device__ __forceinline__ int fetchRound(
	const cg::thread_block& block, const int i, const uint32_t begin, const int count, const int toDo,
	const uint32_t* __restrict__ point_list, const Mean2DConicOpacity* __restrict__ means2D_conic_opacity,
	const RGBOpacity* __restrict__ rgb_opacity, const float2 ref2, const CollectedSplats collected)
{
	const int progress = i * BLOCK_SIZE + block.thread_rank();
	if (progress < count)
	{
		const int coll_id = point_list[begin + progress];
		const Mean2DConicOpacity mean2D_conic_opacity = means2D_conic_opacity[coll_id];
		const RGBOpacity appearance = rgb_opacity[coll_id];
		storeRows(collected, block.thread_rank(), tileCholeskyTerms(mean2D_conic_opacity.xy,
			conicCholesky(mean2D_conic_opacity), ref2, __high2float(appearance.bo)));
		if constexpr (COLOR)
			storeAppearance(collected, block.thread_rank(), appearance);
	}
	const int chunk = min(BLOCK_SIZE, toDo);
	if ((chunk & 1) && block.thread_rank() == chunk)
	{
		storeRows(collected, chunk, emptyTileCholeskyTerms());
		if constexpr (COLOR)
		{
			RGBOpacity pad;
			pad.rg = __float2half2_rn(0.0f);
			pad.bo = __float2half2_rn(0.0f);
			storeAppearance(collected, chunk, pad);
		}
	}
	block.sync();
	return (chunk + 1) & ~1;
}

struct Splat2Alpha
{
	__half2 power, alpha;
};

__device__ __forceinline__ Splat2Alpha splat2Alpha(
	const Splat2RowCoefficients coefficients, const __half2 slope, const __half2 lx)
{
	const __half2 power = splat2Power(coefficients, slope, lx);
	return { power, splatAlpha(power) };
}

__device__ __forceinline__ Splat2Alpha splat2Alpha(const CollectedSplats collected, const int j, const PixelRow row)
{
	return splat2Alpha(row.coefficients[j >> 1], collected.slope[j >> 1], row.lx);
}

__device__ __forceinline__ __half stopThreshold(const float T_start)
{
	return __float2half_rn(T_start > 0.0f ? fminf(__fdividef(kStopTransmittance, T_start), kHalfMaxFinite)
		: kHalfMaxFinite);
}

__device__ __forceinline__ bool stopped(const __half T, const __half stop_T)
{
	return !__hgt(T, stop_T);
}

struct Splat2
{
	Splat2RGB appearance;
	Splat2Alpha alpha;
};

__device__ __forceinline__ Splat2 splat2(const CollectedSplats collected, const int j, const PixelRow row)
{
	return { collected.rgb[j >> 1], splat2Alpha(collected, j, row) };
}

__device__ __forceinline__ void blendSplat2(PixelBlend& px, const Splat2 splats, const uint32_t member,
	const __half stop_T)
{
	const bool skip0 = belowMinAlpha(__low2half(splats.alpha.power)),
		skip1 = belowMinAlpha(__high2half(splats.alpha.power));
	blendAlpha(px, skip0, __low2half(splats.alpha.alpha), splats.appearance.rg[0],
		__low2half(splats.appearance.blue), member + 1u, stop_T);
	blendAlpha(px, skip1, __high2half(splats.alpha.alpha), splats.appearance.rg[1],
		__high2half(splats.appearance.blue), member + 2u, stop_T);
}

constexpr int kBlendChunkSize = 16;
static_assert(BLOCK_SIZE % 4 == 0 && kBlendChunkSize % 4 == 0, "four-member loads stay aligned");

struct Splat4Coefficients
{
	alignas(16) __half2_raw rows[4];
	alignas(8) __half2_raw slopes[2];
};

__device__ __forceinline__ Splat4Coefficients loadFourCoefficients(
	const CollectedSplats collected, const int j, const PixelRow row)
{
	static_assert(sizeof(Splat2RowCoefficients) == 8 && sizeof(__half2) == 4 && sizeof(__half2_raw) == 4,
		"packed coefficient widths");
	const int pair = j >> 1;
	Splat4Coefficients coefficients;
	memcpy(&coefficients.rows, __builtin_assume_aligned(row.coefficients + pair, 16), sizeof(coefficients.rows));
	memcpy(&coefficients.slopes, __builtin_assume_aligned(collected.slope + pair, 8), sizeof(coefficients.slopes));
	return coefficients;
}

__device__ __forceinline__ Splat2 splat2(const CollectedSplats collected, const int j, const PixelRow row,
	const Splat4Coefficients& coefficients)
{
	const int pair = (j >> 1) & 1;
	return {collected.rgb[j >> 1],
		splat2Alpha({coefficients.rows[2 * pair], coefficients.rows[2 * pair + 1]}, coefficients.slopes[pair], row.lx)};
}

template <bool NO_TILE_SPLIT>
__device__ __forceinline__ bool blendChunk(PixelBlend& px, const CollectedSplats collected, const int j_begin,
	const int j_end, const PixelRow row, const uint32_t member, const __half stop_T)
{
	if (j_end - j_begin == kBlendChunkSize)
	{
		constexpr int kStopStep = NO_TILE_SPLIT ? 4 : 2;
		Splat4Coefficients coefficients;
		Splat2 next;
		if constexpr (NO_TILE_SPLIT)
		{
			coefficients = loadFourCoefficients(collected, j_begin, row);
			next = splat2(collected, j_begin, row, coefficients);
		}
#pragma unroll
		for (int p = 0; p < kBlendChunkSize; p += kStopStep)
		{
			if (px.closed)
				break;
#pragma unroll
			for (int q = p; q < p + kStopStep; q += 2)
			{
				const Splat2 splats = NO_TILE_SPLIT ? next : splat2(collected, j_begin + q, row);
				if (NO_TILE_SPLIT && q + 2 < kBlendChunkSize)
				{
					const int next_j = j_begin + q + 2;
					if ((q + 2) % kStopStep == 0)
						coefficients = loadFourCoefficients(collected, next_j, row);
					next = splat2(collected, next_j, row, coefficients);
				}
				blendSplat2(px, splats, member + (uint32_t)q, stop_T);
			}
		}
	}
	else
	{
		for (int j = j_begin; j < j_end; j += 2)
		{
			if (px.closed)
				break;
			blendSplat2(px, splat2(collected, j, row), member + (uint32_t)(j - j_begin), stop_T);
		}
	}
	return px.closed;
}

constexpr int kTileSplitAlign = 1 << kMaxBucketShift;
static_assert(BLOCK_SIZE % kTileSplitAlign == 0, "part starts lie on checkpoint boundaries");

template <bool SCALED>
__device__ __forceinline__ void renderWalk(const cg::thread_block& block, const uint32_t begin, const int count,
	const uint32_t* __restrict__ point_list, const Mean2DConicOpacity* __restrict__ means2D_conic_opacity,
	const RGBOpacity* __restrict__ rgb_opacity, const CollectedSplats collected,
	const float2 pixf, const uint32_t local_pixel_id, const uint32_t bucket_mask, uint2* __restrict__ sampled_T_ar,
	bool& done, const uint32_t contributor, PixelBlend& px, uint32_t& bucket_slot, const float T_start = 1.0f)
{
	const int rounds = ((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = count;
	const float2 ref2 = doubledTileReference(pixf, block.thread_rank());
	const PixelRow row = pixelRow(collected, block.thread_rank());
	const __half stop_T = stopThreshold(T_start);
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		if (i != 0 && __syncthreads_count(done) == BLOCK_SIZE)
			break;

		const int pair_limit = fetchRound<true>(block, i, begin, count, toDo, point_list,
			means2D_conic_opacity, rgb_opacity, ref2, collected);
		const uint32_t round_base = contributor + (uint32_t)i * BLOCK_SIZE;
		for (int j_begin = 0; !done && j_begin < pair_limit; j_begin += kBlendChunkSize)
		{
			const uint32_t depth = (uint32_t)(i * BLOCK_SIZE + j_begin);
			if (depth != 0u && (depth & bucket_mask) == 0u)
				storeBucketState(sampled_T_ar, bucket_slot++, local_pixel_id,
					SCALED ? __float2half_rn(T_start * __half2float(px.T)) : px.T, takeColor<SCALED>(px, T_start));
			done = blendChunk<!SCALED>(px, collected, j_begin,
				min(j_begin + kBlendChunkSize, pair_limit), row, round_base + (uint32_t)j_begin, stop_T);
		}
	}
}

__device__ __forceinline__ __half localExitTransmittance(const cg::thread_block& block,
	const uint32_t begin, const int count, const uint32_t* __restrict__ point_list,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	const CollectedSplats collected, const float2 pixf, bool done)
{
	__half T = __float2half_rn(kHalfColorScale);
	const int rounds = ((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = count;
	const float2 ref2 = doubledTileReference(pixf, block.thread_rank());
	const PixelRow row = pixelRow(collected, block.thread_rank());
	const __half stop_T = stopThreshold(1.0f);
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		if (i != 0 && __syncthreads_count(done) == BLOCK_SIZE)
			break;
		const int pair_limit = fetchRound<false>(block, i, begin, count, toDo, point_list,
			means2D_conic_opacity, rgb_opacity, ref2, collected);
		for (int j = 0; !done && j < pair_limit; j += 2)
		{
			if (stopped(T, stop_T))
				break;
			const Splat2Alpha splats = splat2Alpha(collected, j, row);
			if (!belowMinAlpha(__low2half(splats.power)))
				T = stepTransmittance(T, __low2half(splats.alpha));
			if (!belowMinAlpha(__high2half(splats.power)))
				T = stepTransmittance(T, __high2half(splats.alpha));
		}
		done = done || stopped(T, stop_T);
	}
	return T;
}

__device__ __forceinline__ void publishTileSplit(const cg::thread_block& block, uint32_t* flag)
{
	__threadfence();
	block.sync();
	if (block.thread_rank() == 0)
		cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*flag).store(1u, cuda::memory_order_release);
}

__device__ __forceinline__ void waitTileSplits(const cg::thread_block& block, uint32_t* flags, const int n)
{
	if (block.thread_rank() == 0)
	{
		for (int r = 0; r < n; ++r)
		{
			const cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(flags[r]);
			while (ready.load(cuda::memory_order_acquire) == 0u)
				__nanosleep(64);
		}
	}
	block.sync();
}

constexpr uint32_t kTileSplitStopped = 0x80000000u;

// The states of two pixel rows are stored as one row of pairs.
__device__ __forceinline__ uint32_t planePixels(const int W, const int H)
{
	return (uint32_t)W * (uint32_t)(2 * pixel2Rows(H));
}

struct TilePixel
{
	float2 position;
	bool inside;
	uint32_t state, color;
};

template <bool CAMERA_BATCH>
__device__ __forceinline__ TilePixel tilePixel(
	const uint32_t tile_id, const TileGrid tiles, const int W, const int H, const uint32_t local_pixel_id)
{
	const TileCamera tile = tileCamera<CAMERA_BATCH>(tile_id, tiles);
	const uint2 pix = { tile.tile_x * BLOCK_X + local_pixel_id % BLOCK_X,
		tile.tile_y * BLOCK_Y + local_pixel_id / BLOCK_X };
	const uint32_t view = CAMERA_BATCH ? tile.cam : 0u;
	return {{ (float)pix.x, (float)pix.y }, pix.x < W && pix.y < H,
		view * planePixels(W, H) + 2 * (W * (pix.y >> 1) + pix.x) + (pix.y & 1),
		NUM_CHANNELS * view * W * H + W * pix.y + pix.x};
}

__device__ __forceinline__ void writeBucketTiles(
	const cg::thread_block& block, const uint32_t tile_id, const uint2 range,
	const uint32_t first_bucket, const int bucket_shift, const uint32_t last, uint32_t* __restrict__ bucket_to_tile)
{
	if (block.thread_rank() >= 32u)
		return;
	const uint32_t bucket_mask = FORWARD::bucketMask(bucket_shift);
	const uint32_t num_buckets = ((uint32_t)(range.y - range.x) + bucket_mask) >> bucket_shift;
	const uint32_t live_buckets = (__shfl_sync(kFullMask, last, 0) + bucket_mask) >> bucket_shift;
	for (uint32_t b = block.thread_rank(); b < num_buckets; b += 32u)
		bucket_to_tile[first_bucket + b] = b < live_buckets ? tile_id : kDeadBucket;
}

__device__ __forceinline__ void storePixel(float* __restrict__ out_color, const uint32_t color_plane,
	const uint32_t color_pix_id, const float3 color)
{
	out_color[color_pix_id] = color.x * kHalfColorInvScale;
	out_color[color_plane + color_pix_id] = color.y * kHalfColorInvScale;
	out_color[2u * color_plane + color_pix_id] = color.z * kHalfColorInvScale;
}

using BlockReduce = cub::BlockReduce<uint32_t, BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_Y>;

__device__ __forceinline__ uint32_t storeTile(const cg::thread_block& block, const bool inside, uint32_t last,
	const float3 color, uint32_t* __restrict__ n_contrib, const uint32_t state_pix_id,
	float* __restrict__ out_color, const uint32_t color_plane, const uint32_t color_pix_id,
	typename BlockReduce::TempStorage& temp_storage, uint32_t* __restrict__ max_contrib, const uint32_t tile_id,
	uint32_t* const fault)
{
	if (inside)
	{
		n_contrib[state_pix_id] = last;
		storePixel(out_color, color_plane, color_pix_id, color);
	}
	else
		last = 0u;
	last = BlockReduce(temp_storage).Reduce(last & kContributorMask, cub::Max());
	if (block.thread_rank() == 0)
	{
		max_contrib[tile_id] = last;
		if (last == kContributorMask)
			reportFault(fault, kFaultTileDepth);
	}
	return last;
}

__device__ __forceinline__ int2 tileSplitSpan(const int depth, const int tile_split_len, const int n, const int p)
{
	const int last_begin = (n - 1) * tile_split_len - ((n * tile_split_len - depth) & ~(kTileSplitAlign - 1));
	return p + 1 == n ? make_int2(last_begin, depth)
		: make_int2(p * tile_split_len, min((p + 1) * tile_split_len, last_begin));
}

__device__ __forceinline__ void loadTileSplit(const cg::thread_block& block, const FORWARD::TileSplit tile_split,
	const uint32_t i,
	const uint2* __restrict__ ranges, const uint32_t* __restrict__ per_tile_bucket_offset,
	const int bucket_shift, const int tile_split_len, uint32_t& s_tile,
	uint32_t& s_first_tile_split, uint32_t& s_tile_split, int2& s_span, uint32_t& s_slot_begin,
	uint32_t& s_last_tile_split)
{
	const uint32_t tile_id = tile_split.tile_split_list[i];
	const uint32_t first_tile_split = tile_split.tile_split_first[tile_id];

	const uint2 range = ranges[tile_id];
	const int depth = (int)(range.y - range.x);
	const int num_tile_splits = FORWARD::tileSplitCount(depth, tile_split_len);
	const int p = (int)(i - first_tile_split);
	if (block.thread_rank() == 0)
	{
		const int2 span = tileSplitSpan(depth, tile_split_len, num_tile_splits, p);
		s_tile = tile_id;
		s_first_tile_split = first_tile_split;
		s_tile_split = (uint32_t)p;
		s_span = span;
		s_slot_begin = firstBucket(per_tile_bucket_offset, tile_id) + ((uint32_t)span.x >> bucket_shift);
		s_last_tile_split = p + 1 == num_tile_splits ? 1u : 0u;
	}
}

// In the last part of a tile: where the pixel ends if an earlier part stopped it or if this part draws nothing there.
__device__ __forceinline__ void endInEarlierTileSplit(const cg::thread_block& block,
	const FORWARD::TileSplit& tile_split, const uint32_t first_tile_split, const int p, const uint32_t local_pixel_id,
	float3& color, __half& T, uint32_t& last)
{
	waitTileSplits(block, tile_split.tile_split_color_ready + first_tile_split, p);
	uint32_t end = first_tile_split, end_word = 0u;
	bool stopped = false;
	for (uint32_t r = first_tile_split; r < first_tile_split + p && !stopped; ++r)
	{
		const uint32_t word = __ldcg(tile_split.pixels.tile_split_last + r * BLOCK_SIZE + local_pixel_id);
		stopped = (word & kTileSplitStopped) != 0u;
		if ((word & ~kTileSplitStopped) != 0u)
		{
			end = r;
			end_word = word & ~kTileSplitStopped;
		}
	}
	if (end_word == 0u || (!stopped && last != 0u))
		return;
	last = end_word;
	__half exit_color[3];
	unpackBucketState(__ldcg(tile_split.pixels.tile_split_exit + end * BLOCK_SIZE + local_pixel_id), T, exit_color);
	color = float3Of(exit_color);
}

__device__ __forceinline__ float tileSplitStartTransmittance(
	const cg::thread_block& block, const FORWARD::TileSplit& tile_split, const uint32_t i,
	const uint32_t first_tile_split, const int p, const bool last_tile_split, const uint32_t begin, const int count,
	const uint32_t* __restrict__ point_list, const Mean2DConicOpacity* __restrict__ means2D_conic_opacity,
	const RGBOpacity* __restrict__ rgb_opacity, const CollectedSplats collected, const float2 pixf, const bool inside,
	const uint32_t local_pixel_id)
{
	if (!last_tile_split)
	{
		const __half local_T = localExitTransmittance(
			block, begin, count, point_list, means2D_conic_opacity, rgb_opacity, collected, pixf, !inside);
		tile_split.pixels.tile_split_local_T[i * BLOCK_SIZE + local_pixel_id] = local_T;
		publishTileSplit(block, tile_split.tile_split_local_T_ready + i);
	}
	waitTileSplits(block, tile_split.tile_split_local_T_ready + first_tile_split, p);
	float T_start = 1.0f;
	for (int r = 0; r < p; ++r)
		T_start *= fmaxf(__half2float(__ldcg(tile_split.pixels.tile_split_local_T + (first_tile_split + r) * BLOCK_SIZE
			+ local_pixel_id)), 0.0f) * kHalfColorInvScale;
	return T_start;
}

template <bool CAMERA_BATCH>
__device__ __noinline__ void renderTileSplits(const FORWARD::TileSplit tile_split, const uint32_t tile_splits,
	const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	uint2* __restrict__ sampled_T_ar, const int bucket_shift, const int tile_split_len,
	const int W, const int H, const TileGrid tiles, const Mean2DConicOpacity* __restrict__ means2D_conic_opacity,
	const RGBOpacity* __restrict__ rgb_opacity, uint32_t* __restrict__ n_contrib, uint32_t* __restrict__ max_contrib,
	const float* __restrict__ bg_color, float* __restrict__ out_color, const CollectedSplats collected,
	typename BlockReduce::TempStorage& temp_storage)
{
	auto block = cg::this_thread_block();
	const uint32_t local_pixel_id = block.thread_rank();
	const uint32_t color_plane = (uint32_t)W * (uint32_t)H;
	const uint32_t bucket_mask = FORWARD::bucketMask(bucket_shift);
	__shared__ uint32_t s_tile, s_first_tile_split, s_tile_split, s_slot_begin, s_last_tile_split, s_work;
	__shared__ int2 s_span;
	for (;;)
	{
		if (block.thread_rank() == 0)
			s_work = atomicAdd(tile_split.render_work_counter, 1u);
		block.sync();
		const uint32_t i = s_work;
		if (i >= tile_splits)
			break;
		loadTileSplit(block, tile_split, i, ranges, per_tile_bucket_offset,
			bucket_shift, tile_split_len, s_tile, s_first_tile_split, s_tile_split, s_span, s_slot_begin,
			s_last_tile_split);
		block.sync();
		const uint32_t tile_id = s_tile;
		const uint32_t first_tile_split = s_first_tile_split;
		const int p = (int)s_tile_split;

		const uint2 range = ranges[tile_id];
		const int tile_split_begin = s_span.x;
		const int tile_split_end = s_span.y;
		const auto [pixf, inside, state_pix_id, color_pix_id] =
			tilePixel<CAMERA_BATCH>(tile_id, tiles, W, H, local_pixel_id);

		const bool last_tile_split = s_last_tile_split != 0u;
		const float T_start = p > 0
			? tileSplitStartTransmittance(block, tile_split, i, first_tile_split, p, last_tile_split,
				range.x + (uint32_t)tile_split_begin, tile_split_end - tile_split_begin, point_list,
				means2D_conic_opacity, rgb_opacity,
				collected, pixf, inside, local_pixel_id)
			: 1.0f;

		bool done = !inside || T_start * kHalfColorScale < kStopTransmittance;  // less than 1e-4 of the light arrives
		PixelBlend px = startBlend();
		uint32_t bucket_slot = s_slot_begin;
		renderWalk<true>(block, range.x + (uint32_t)tile_split_begin, tile_split_end - tile_split_begin, point_list,
			means2D_conic_opacity, rgb_opacity, collected, pixf, local_pixel_id, bucket_mask, sampled_T_ar,
			done, (uint32_t)tile_split_begin, px, bucket_slot, T_start);
		const uint32_t first_bucket = firstBucket(per_tile_bucket_offset, tile_id);
		__half T = __float2half_rn(T_start * __half2float(px.T));

		if (!last_tile_split && !done)
			storeBucketState(sampled_T_ar, bucket_slot++, local_pixel_id, T, takeColor<true>(px, T_start));
		if (p == 0)
		{
			// No light where the pixel has ended: the later parts skip it.
			tile_split.pixels.tile_split_local_T[i * BLOCK_SIZE + local_pixel_id] = done ? __float2half_rn(0.0f) : px.T;
			publishTileSplit(block, tile_split.tile_split_local_T_ready + i);
		}
		float3 color = lastBucketColor<true>(sampled_T_ar, px, T_start, first_bucket, bucket_slot, bucket_shift,
			local_pixel_id);
		uint32_t last = px.last_contributor;
		if (last_tile_split)
		{
			endInEarlierTileSplit(block, tile_split, first_tile_split, p, local_pixel_id, color, T, last);
			color = finishBucketStates(sampled_T_ar, first_bucket, last, bucket_shift, local_pixel_id,
				overBackground(color, T, bg_color));
			last = storeTile(block, inside, packContributor(last, T), color, n_contrib, state_pix_id, out_color,
				color_plane, color_pix_id, temp_storage, max_contrib, tile_id, tile_split.fault);
			writeBucketTiles(block, tile_id, range, first_bucket, bucket_shift, last, bucket_to_tile);
		}
		else
		{
			tile_split.pixels.tile_split_exit[i * BLOCK_SIZE + local_pixel_id] = packBucketState(T, color);
			tile_split.pixels.tile_split_last[i * BLOCK_SIZE + local_pixel_id] =
				last | ((inside && done) ? kTileSplitStopped : 0u);
			publishTileSplit(block, tile_split.tile_split_color_ready + i);
		}

		block.sync();
	}
}

// Several views: the views take turns, each with its longest tiles first.
__device__ __forceinline__ uint32_t orderedTile(const uint32_t linear_tile, const FORWARD::TileOrderTable& tile_order)
{
	uint32_t cam;
	const uint32_t rank = divide(linear_tile, tile_order.cameras, cam);
	const uint32_t first = cam * tile_order.tiles_per_camera;
	return first + tile_order.orders[first + rank];
}

template <bool CAMERA_BATCH>
__device__ __forceinline__ void renderTile(const cg::thread_block& block, const uint32_t tile_id,
	const FORWARD::TileSplit& tile_split, const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	uint2* __restrict__ sampled_T_ar, const int W, const int H, const TileGrid& tiles,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	uint32_t* __restrict__ n_contrib, uint32_t* __restrict__ max_contrib, const float* __restrict__ bg_color,
	float* __restrict__ out_color, const CollectedSplats collected,
	typename BlockReduce::TempStorage& temp_storage)
{
	const uint32_t local_pixel_id = block.thread_rank();

	const uint2 range = ranges[tile_id];
	const uint32_t tile_split_first = __ldg(tile_split.tile_split_first + tile_id);
	if (tile_split_first < FORWARD::kNoTileSplit)
		return;
	const int bucket_shift = (int)FORWARD::bucketWordShift(tile_split_first);
	const uint32_t bucket_mask = FORWARD::bucketMask(bucket_shift);
	const auto [pixf, inside, state_pix_id, color_pix_id] =
		tilePixel<CAMERA_BATCH>(tile_id, tiles, W, H, local_pixel_id);
	bool done = !inside;
	const uint32_t first_bucket = firstBucket(per_tile_bucket_offset, tile_id);

	PixelBlend px = startBlend();
	uint32_t bucket_slot = first_bucket;
	renderWalk<false>(block, range.x, (int)(range.y - range.x), point_list,
		means2D_conic_opacity, rgb_opacity, collected, pixf, local_pixel_id, bucket_mask, sampled_T_ar,
		done, 0u, px, bucket_slot);

	const float3 end_color = lastBucketColor<false>(sampled_T_ar, px, 1.0f, first_bucket, bucket_slot, bucket_shift,
		local_pixel_id);
	const float3 color = finishBucketStates(sampled_T_ar, first_bucket, px.last_contributor, bucket_shift,
		local_pixel_id, overBackground(end_color, px.T, bg_color));
	const uint32_t last = storeTile(block, inside, packContributor(px.last_contributor, px.T), color, n_contrib,
		state_pix_id, out_color, (uint32_t)W * (uint32_t)H, color_pix_id, temp_storage, max_contrib, tile_id,
		tile_split.fault);
	writeBucketTiles(block, tile_id, range, first_bucket, bucket_shift, last, bucket_to_tile);
}

template <bool CAMERA_BATCH>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(const FORWARD::TileSplit tile_split, const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	uint2* __restrict__ sampled_T_ar, int W, int H, const __grid_constant__ TileGrid tiles,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	uint32_t* __restrict__ n_contrib, uint32_t* __restrict__ max_contrib, const float* __restrict__ bg_color,
	float* __restrict__ out_color, const __grid_constant__ FORWARD::TileOrderTable tile_order)
{
	auto block = cg::this_thread_block();
	const uint32_t linear_block = block.group_index().x;

	__shared__ __align__(16) Splat2RowCoefficients collected_rows[BLOCK_Y * (BLOCK_SIZE / 2)];
	__shared__ __align__(8) __half2 collected_slope[BLOCK_SIZE / 2];
	__shared__ Splat2RGB collected_rgb[BLOCK_SIZE / 2];
	const CollectedSplats collected = {collected_rows, collected_slope, collected_rgb};
	__shared__ typename BlockReduce::TempStorage temp_storage;
	if ((int)linear_block >= tile_split.num_workers)
	{
		const uint32_t linear_tile = linear_block - (uint32_t)tile_split.num_workers;
		renderTile<CAMERA_BATCH>(block, CAMERA_BATCH ? orderedTile(linear_tile, tile_order) : linear_tile, tile_split,
			ranges, point_list, per_tile_bucket_offset, bucket_to_tile, sampled_T_ar, W, H, tiles,
			means2D_conic_opacity, rgb_opacity, n_contrib, max_contrib, bg_color, out_color, collected, temp_storage);
	}
	else
	{
		const uint32_t tile_splits = min(*tile_split.tile_split_count, tile_split.tile_split_cap);
		if (linear_block >= tile_splits)
			return;
		const uint2 image_plan = __ldg(tile_split.image_plan);
		renderTileSplits<CAMERA_BATCH>(tile_split, tile_splits, ranges, point_list,
			per_tile_bucket_offset, bucket_to_tile, sampled_T_ar, (int)image_plan.y, (int)image_plan.x,
			W, H, tiles, means2D_conic_opacity, rgb_opacity, n_contrib, max_contrib,
			bg_color, out_color, collected, temp_storage);
	}
}

void FORWARD::render(launch_graph::List& list, const dim3 grid, const bool camera_batch, const TileSplit& tile_split,
	const uint2* ranges, const uint32_t* point_list, const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
	uint2* sampled_T_ar, int W, int H, const Mean2DConicOpacity* means2D_conic_opacity, const RGBOpacity* rgb_opacity,
	uint32_t* n_contrib, uint32_t* max_contrib, const float* bg_color, float* out_color,
	const TileOrderTable& tile_order)
{
	list.add(camera_batch ? renderCUDA<true> : renderCUDA<false>, grid, dim3(BLOCK_X, BLOCK_Y), 0u, tile_split, ranges,
		point_list, per_tile_bucket_offset, bucket_to_tile, sampled_T_ar, W, H, tileGrid(W, H), means2D_conic_opacity,
		rgb_opacity, n_contrib, max_contrib, bg_color, out_color, tile_order);
}

int FORWARD::trainingResidentBlocks(int B)
{
	const auto kernel = B == 1 ? renderCUDA<false> : renderCUDA<true>;
	int blocks = 0;
	requireCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, BLOCK_X * BLOCK_Y, 0),
		"tile split render occupancy query");
	return requireResidentBlocks(blocks, "tile split render");
}
