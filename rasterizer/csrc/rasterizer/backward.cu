// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "rasterizer/projection.cuh"

#include <algorithm>
#include <cuda_pipeline.h>

__device__ __forceinline__ __half2 half2Masked(const __half2 value, const uint32_t mask)
{
	__half2 output = value;
	*reinterpret_cast<unsigned int*>(&output) &= mask;
	return output;
}

struct __align__(16) BucketSlot
{
	Mean2DConicOpacity mean2D_conic_opacity;
	RGBOpacity appearance;
	int gid;
};
static_assert(sizeof(BucketSlot) == 32, "BucketSlot must stay a 32B record");

struct __align__(16) PreparedSlot
{
	float2 xy;
	ConicCholesky factor;
	int gid;
	RGBOpacity appearance;
};
static_assert(sizeof(PreparedSlot) == sizeof(BucketSlot), "a slot is prepared in place");
constexpr int bucketSlotBytes() { return (int)sizeof(BucketSlot); }

constexpr int kBucketLanePixel2 = BLOCK_Y / 2;
constexpr uint32_t kHalfWarp = 16u;
static_assert(BLOCK_X == (int)kHalfWarp && BLOCK_Y == 8, "a half-warp holds the columns of one tile");

struct BucketReduction
{
	char* base;
	uint32_t stride_bytes;
	float scale;
	float opacity;
	uint32_t on;
	uint32_t color_weight, moment_weight, quad_weight;
};

struct BucketSums
{
	__half2 grad_color[NUM_CHANNELS];
	__half2 w0, w1, w2;
};

struct BucketPixel2Gate
{
	uint32_t valid;
	__half2 alpha;
};

__device__ __forceinline__ unsigned long long mulWide(const uint32_t a, const uint32_t b)
{
	unsigned long long r;
	asm("mul.wide.u32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b));
	return r;
}
__device__ __forceinline__ uint32_t half2Bits(const __half2 h)
{
	return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ __half2 bitsHalf2(const uint32_t b)
{
	return *reinterpret_cast<const __half2*>(&b);
}

template <uint32_t BIT>
__device__ __forceinline__ uint32_t laneSelect(const uint32_t lane, const uint32_t a, const uint32_t b)
{
	uint32_t r;
	asm("{ .reg .pred p; .reg .b32 t; and.b32 t, %1, %2; setp.ne.b32 p, t, 0; selp.b32 %0, %3, %4, p; }"
		: "=r"(r) : "r"(lane), "n"(BIT), "r"(a), "r"(b));
	return r;
}
template <uint32_t BIT>
__device__ __forceinline__ float laneSelect(const uint32_t lane, const float a, const float b)
{
	return __uint_as_float(laneSelect<BIT>(lane, __float_as_uint(a), __float_as_uint(b)));
}

__device__ __forceinline__ BucketReduction bucketReductionLane(const uint32_t lane, const int W, const int H,
	const float pair_inv_scale, SplatGrad* dL_dsplat, float* dL_dopacity)
{
	constexpr float kMomentScale = 2.0f / kLog2e * kHalfColorInvScale;  // the factor is in log2 units
	float* const gradient = &dL_dsplat->dL_dmean2D.x;
	BucketReduction reduction;
	reduction.base = nullptr;
	reduction.stride_bytes = (uint32_t)sizeof(SplatGrad);
	reduction.scale = kMomentScale;
	reduction.opacity = 0.0f;
	reduction.on = 1u;
	const int n = (int)(lane / 4u), j = n / 2, jd = (int)(lane % 4u);
	const auto weight = [lane](const int w) {
		return __shfl_sync(kFullMask, half2Bits(__float2half2_rn((float)w)), lane);
	};
	reduction.color_weight = weight(n == 6);
	reduction.moment_weight = weight(n == 6 ? 0 : n % 2 == 0 || n == 7 ? 1 : j - jd);
	reduction.quad_weight = weight(n % 2 == 0 ? (jd - j) * (jd - j) : 1);
	const uint32_t c = lane % kHalfWarp;
	switch (c)
	{
	case 0:
		reduction.base = reinterpret_cast<char*>(gradient);
		reduction.scale = 0.5f * W * kMomentScale;
		break;
	case 8:
		reduction.base = reinterpret_cast<char*>(gradient + 1);
		reduction.scale = 0.5f * H * kMomentScale;
		break;
	case 4: reduction.base = reinterpret_cast<char*>(gradient + 2); break;
	case 12: reduction.base = reinterpret_cast<char*>(gradient + 3); break;
	case 1: reduction.base = reinterpret_cast<char*>(gradient + 4); break;
	case 7:
		reduction.base = reinterpret_cast<char*>(dL_dopacity);
		reduction.stride_bytes = 4u;
		reduction.scale = kHalfColorInvScale;
		reduction.opacity = 1.0f;
		break;
	case 3: case 11: case 15:
		reduction.base = reinterpret_cast<char*>(&dL_dsplat->dL_dcolors.x + c / 6u);
		reduction.scale = kHalfColorInvScale;
		break;
	default: reduction.on = 0u; break;
	}
	reduction.scale *= pair_inv_scale;
	return reduction;
}

__device__ __forceinline__ float4 mma16816(const __half2 a0, const __half2 a1, const __half2 a2, const __half2 a3,
	const uint32_t b0, const uint32_t b1)
{
	float4 d;
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},"
		" {%10, %10, %10, %10};"
		: "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
		: "r"(half2Bits(a0)), "r"(half2Bits(a1)), "r"(half2Bits(a2)), "r"(half2Bits(a3)), "r"(b0), "r"(b1), "f"(0.0f));
	return d;
}
__device__ __forceinline__ float4 mma1688(const __half2 a0, const __half2 a1, const uint32_t b)
{
	float4 d;
	asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
		: "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
		: "r"(half2Bits(a0)), "r"(half2Bits(a1)), "r"(b), "f"(0.0f));
	return d;
}

// The offset of a pixel from the mean in units of the standard deviations is y = (y0 - s i - w j, y1 - t j), i and j the
// column and the row from this lane's first pixel. The sums over the pixels of dL/d(power) times y and y y^T need no
// difference of large numbers, however long and thin the splat is.
__device__ __forceinline__ void bucketReduceGaussian(const BucketReduction& reduction, const uint32_t lane,
	const int gid, const ConicCholesky f, const float y0, const float y1, const BucketSums& sums,
	const float opacity_exponent)
{
	const float4 d1 = mma16816(sums.grad_color[0], sums.grad_color[1], sums.w0, sums.w1, reduction.color_weight,
		reduction.moment_weight);
	const float4 d2 = mma1688(sums.w0, sums.w1, reduction.quad_weight);
	const float4 d3 = mma1688(sums.w2, sums.grad_color[2], reduction.quad_weight);
	// Sums of w = dL/d(power): w, -w i, w j, -w i j, w i^2, w j^2.
	const float W0 = d1.x, Wi = d1.y, Wj = d1.z, Wij = d1.w, Wii = d2.x, Wjj = d3.y;
	const float shift0 = fmaf(f.s, Wi, -f.w * Wj), shift1 = -f.t * Wj;
	const float first0 = fmaf(y0, W0, shift0), first1 = fmaf(y1, W0, shift1);
	const float cross = fmaf(f.s, Wij, -f.w * Wjj);
	const float mean_x = -f.s * first0;
	const float mean_y = -fmaf(f.w, first0, f.t * first1);
	const float moment_xx = fmaf(y0, first0 + shift0, fmaf(f.s, fmaf(f.s, Wii, -f.w * Wij), -f.w * cross));
	const float moment_xy = fmaf(y1, first0, -f.t * fmaf(y0, Wj, cross));
	const float moment_yy = fmaf(y1, first1 + shift1, f.t * f.t * Wjj);
	const float s0 = laneSelect<1u>(lane, laneSelect<2u>(lane, d1.x, moment_yy), mean_x);
	const float s1 = laneSelect<1u>(lane, d1.z, mean_y);
	const float s2 = laneSelect<1u>(lane, d1.y, moment_xx);
	const float s3 = laneSelect<1u>(lane, d3.w, moment_xy);
	float k0 = laneSelect<4u>(lane, s2, s0);
	float k1 = laneSelect<4u>(lane, s3, s1);
	k0 += __shfl_xor_sync(kFullMask, laneSelect<4u>(lane, s0, s2), 4);
	k1 += __shfl_xor_sync(kFullMask, laneSelect<4u>(lane, s1, s3), 4);
	float lane_sum = laneSelect<8u>(lane, k1, k0);
	lane_sum += __shfl_xor_sync(kFullMask, laneSelect<8u>(lane, k0, k1), 8);
	const float scale = reduction.scale * exp2Approx(-opacity_exponent * reduction.opacity);
	const auto lane_addr = reinterpret_cast<uintptr_t>(reduction.base) + mulWide((uint32_t)gid, reduction.stride_bytes);
	asm volatile("{ .reg .pred p; setp.ne.b32 p, %0, 0; setp.neu.and.f32 p, %2, 0f00000000, p;"
		" @p red.relaxed.gpu.global.add.f32 [%1], %2; }"
		:: "r"(reduction.on), "l"(lane_addr), "f"(lane_sum * scale));
}

__device__ __forceinline__ uint32_t claimWork(const BACKWARD::BucketQueue& queue, const uint32_t lane,
	const uint32_t first_lane)
{
	__syncwarp();
	uint32_t work = 0u;
	if (lane == first_lane)
		work = atomicAdd(queue.work_counter, 1u);
	return __shfl_sync(kFullMask, work, first_lane);
}

constexpr int kCopyPasses = (1 << kMaxBucketShift) / 32;
static_assert(kCopyPasses * 32 == (1 << kMaxBucketShift), "the slot copy covers every slot of the largest bucket");

__device__ __forceinline__ void loadLanePixelStates(const int x, const int y_base, const int W, const int H,
	const uint32_t* __restrict__ n_contrib, const uint32_t state_base, int (&last)[4], __half (&exit_T)[4])
{
	const uint2* const pairs = reinterpret_cast<const uint2*>(n_contrib + state_base);
	#pragma unroll
	for (int p = 0; p < 2; ++p)
	{
		const int y = y_base + 2 * p;
		uint2 words = make_uint2(0u, 0u);
		if (x < W && y < H)
			words = pairs[(uint32_t)((y >> 1) * W + x)];
		last[2 * p] = (int)(words.x & kContributorMask);
		last[2 * p + 1] = y + 1 < H ? (int)(words.y & kContributorMask) : 0;
		exit_T[2 * p] = __ushort_as_half((unsigned short)(words.x >> kContributorBits));
		exit_T[2 * p + 1] = __ushort_as_half((unsigned short)(words.y >> kContributorBits));
	}
}

// opacity exponent - |y|^2 of the rows j of a column: first_power + j first_difference + j (j - 1) c.
struct PowerForwardDifference
{
	float first_power, first_difference, c;
};
__device__ __forceinline__ PowerForwardDifference powerForwardDifference(const ConicCholesky f, const float y0,
	const float y1, const float opacity_exponent)
{
	PowerForwardDifference w;
	w.c = -fmaf(f.w, f.w, f.t * f.t);
	w.first_power = fmaf(-y0, y0, fmaf(-y1, y1, opacity_exponent));
	w.first_difference = fmaf(2.0f, fmaf(f.w, y0, f.t * y1), w.c);
	return w;
}

template <int P>
__device__ __forceinline__ BucketPixel2Gate gatePixel2(const PowerForwardDifference& w, const uint32_t live,
	const __half2 h_power_min)
{
	float power0, power1;
	if constexpr (P == 0)
	{
		power0 = w.first_power;
		power1 = __fadd_rn(w.first_power, w.first_difference);
	}
	else
	{
		constexpr float n = 2.0f * P;
		power0 = __fmaf_rn(n * (n - 1.0f), w.c, __fmaf_rn(n, w.first_difference, w.first_power));
		power1 = __fadd_rn(power0, __fmaf_rn(2.0f * n, w.c, w.first_difference));
	}
	BucketPixel2Gate gate;
	const __half2 power_px2 = __floats2half2_rn(power0, power1);
	gate.alpha = splatAlpha(power_px2);
	gate.valid = live & __hge2_mask(power_px2, h_power_min);
	gate.alpha = half2Masked(gate.alpha, gate.valid);
	return gate;
}

__device__ __forceinline__ __half2 pixelGradientDot(const __half2 color[NUM_CHANNELS], const __half2 dlp[NUM_CHANNELS],
	const __half2 init)
{
	__half2 dot = __hfma2(color[0], dlp[0], init);
	#pragma unroll
	for (int ch = 1; ch < NUM_CHANNELS; ++ch)
		dot = __hfma2(color[ch], dlp[ch], dot);
	return dot;
}

template <int P>
__device__ __forceinline__ void bucketBlendPixel2(const BucketPixel2Gate& gate,
	const __half2 color_halves[NUM_CHANNELS],
	const __half2 dlp[NUM_CHANNELS], __half2& T, __half2& rec, BucketSums& sums)
{
	const __half2 h_one = __float2half2_rn(1.0f);
	const __half2 h_scale = __float2half2_rn(kHalfColorScale);
	const __half2 alpha = gate.alpha;
	const __half2 reci = h2rcp(__hsub2(h_one, alpha));
	T = __hmin2(h_scale, __hmul2(T, reci));
	const __half2 dchannel_dcolor = __hmul2(alpha, T);
	#pragma unroll
	for (int ch = 0; ch < NUM_CHANNELS; ++ch)
		sums.grad_color[ch] = __hadd2(sums.grad_color[ch], __hmul2(dchannel_dcolor, dlp[ch]));
	const __half2 delta = pixelGradientDot(color_halves, dlp, __hneg2(rec));
	rec = __hfma2(alpha, delta, rec);
	const __half2 d_power = __hmul2(dchannel_dcolor, delta);

	const __half2 rows = __floats2half2_rn((float)(2 * P), (float)(2 * P + 1));
	const __half2 rows_squared = __floats2half2_rn((float)(4 * P * P), (float)((2 * P + 1) * (2 * P + 1)));
	sums.w0 = __hadd2(sums.w0, d_power);
	sums.w1 = __hfma2(rows, d_power, sums.w1);
	sums.w2 = __hfma2(rows_squared, d_power, sums.w2);
}

template <bool BACKGROUND, bool CAMERA_BATCH>
__global__ void __launch_bounds__(32 * kBucketWarpsPerBlock)
renderCUDA(const BACKWARD::BucketQueue queue, const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
	int W, int H, const TileGrid tiles, const uint32_t* __restrict__ per_tile_bucket_offset,
	const uint32_t* __restrict__ bucket_to_tile, const uint2* __restrict__ sampled_T_ar,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	const uint32_t* __restrict__ n_contrib, const uint32_t* __restrict__ max_contrib,
	const uint32_t* __restrict__ dL_dpixels_px2,
	SplatGrad* __restrict__ dL_dsplat, float* __restrict__ dL_dopacity, const float pair_inv_scale,
	const uint3 background_words)
{
	constexpr uint32_t C = NUM_CHANNELS;
	const uint32_t background_word[C] = {background_words.x, background_words.y, background_words.z};
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t column = lane % kHalfWarp;
	extern __shared__ __align__(16) unsigned char bucket_smem[];
	const uint32_t num_work_items = min(*queue.total, queue.cap);
	const uint32_t order_base = *queue.order_base;
	const int bucket_shift = (int)queue.image_plan->y;
	const BucketReduction reduction = bucketReductionLane(lane, W, H, pair_inv_scale, dL_dsplat, dL_dopacity);
	BucketSlot* const own_slots = reinterpret_cast<BucketSlot*>(
		bucket_smem + (threadIdx.x / kHalfWarp) * (bucketSlotBytes() << bucket_shift));
	const __half2 h_zero = __float2half2_rn(0.0f);
	const __half2 h_minus_zero = __float2half2_rn(-0.0f);
	const __half2 h_one = __float2half2_rn(1.0f);
	const __half2 h_power_min = __float2half2_rn(kMinAlphaLog2);
	constexpr uint32_t kLowHalfMask = 0x0000ffffu;
	constexpr uint32_t kHighHalfMask = kLowHalfMask << 16;

	__half2 dlp[kBucketLanePixel2][C];
	__half2 T[kBucketLanePixel2], rec[kBucketLanePixel2];
	__half2 live_end[kBucketLanePixel2];
	#pragma unroll
	for (int p = 0; p < kBucketLanePixel2; ++p)
	{
		T[p] = rec[p] = live_end[p] = h_zero;
		#pragma unroll
		for (int ch = 0; ch < C; ++ch)
			dlp[p][ch] = h_zero;
	}
	float x_pix = 0.0f, y_pix_base = 0.0f;
	uint32_t slot_index = (uint32_t)(reinterpret_cast<const unsigned char*>(own_slots) - bucket_smem)
		/ sizeof(PreparedSlot);
	__half2 j_rel = h_zero;

	for (;;)
	{
		{
			const uint32_t need = __ballot_sync(kFullMask, half2Bits(j_rel) == 0u);

			bool exhausted = false;
			for (uint32_t h = 0u; h < 2u; ++h)
			{
				if (((need >> (h * kHalfWarp)) & 1u) == 0u)
					continue;
				const bool owner = lane / kHalfWarp == h;
				BucketSlot* const slots = reinterpret_cast<BucketSlot*>(
					bucket_smem + ((threadIdx.x >> 5) * 2u + h) * (bucketSlotBytes() << bucket_shift));
				for (;;)
				{
					const uint32_t work = claimWork(queue, lane, h * kHalfWarp);
					if (work >= num_work_items)
					{
						exhausted = exhausted || owner;
						break;
					}
					const uint32_t bucket = work < order_base ? work : queue.order[work - order_base];
					const uint32_t tile_id = bucket_to_tile[bucket];
					if (tile_id == kDeadBucket)
						continue;
					const TileCamera tile = tileCamera<CAMERA_BATCH>(tile_id, tiles);
					const uint32_t cam_id = tile.cam;
					const uint32_t tile_x = tile.tile_x;
					const uint32_t tile_y = tile.tile_y;
					const int x = (int)(tile_x * BLOCK_X + column);
					const int row_base = owner ? 0 : BLOCK_Y / 2;
					const int y_base = (int)(tile_y * BLOCK_Y) + row_base;
					const uint32_t px2_count = (uint32_t)W * (uint32_t)pixel2Rows(H);
					const uint32_t state_base = CAMERA_BATCH ? cam_id * 2u * px2_count : 0u;
					const uint32_t px2_base = CAMERA_BATCH ? cam_id * C * px2_count : 0u;

					int last[4];
					__half exit_T[4];
					loadLanePixelStates(x, y_base, W, H, n_contrib, state_base, last, exit_T);
					const uint32_t first_bucket = firstBucket(per_tile_bucket_offset, tile_id);
					const int bucket_begin = (int)((bucket - first_bucket) << bucket_shift);
					const uint2 range = ranges[tile_id];
					const int bucket_end = min(min(bucket_begin + (1 << bucket_shift), (int)(range.y - range.x)),
						(int)max_contrib[tile_id]);
					if (bucket_end <= bucket_begin)
						continue;
					const int bucket_count = bucket_end - bucket_begin;
					int copy_gid[kCopyPasses];
					#pragma unroll
					for (int i = 0; i < kCopyPasses; ++i)
					{
						const int s = (int)lane + 32 * i;
						copy_gid[i] = s < bucket_count ? (int)point_list[range.x + bucket_end - 1 - s] : 0;
					}

					#pragma unroll
					for (int p = 0; p < 2; ++p)
					{
						uint32_t inside_mask = 0u;
						#pragma unroll
						for (int m = 0; m < 2; ++m)
							if (last[2 * p + m] > bucket_begin)
								inside_mask |= m ? kHighHalfMask : kLowHalfMask;
						__half T_pix[2];
						__half behind_pix[2][C];
						uint32_t behind_mask = 0u;
						uint32_t dlp_word[C];
						const uint32_t px2_id = (uint32_t)(((y_base >> 1) + p) * W + x);
						const bool px2_behind = max(last[2 * p], last[2 * p + 1]) > bucket_begin + (1 << bucket_shift);
						const uint32_t px2_state_index = bucketStateIndex(
							bucket * BLOCK_SIZE + (uint32_t)(row_base + 2 * p) * BLOCK_X + column);
						const uint4 px2_bucket_states = px2_behind
							? *reinterpret_cast<const uint4*>(sampled_T_ar + px2_state_index)
							: make_uint4(0u, 0u, 0u, 0u);
						#pragma unroll
						for (int ch = 0; ch < C; ++ch)
							dlp_word[ch] = inside_mask != 0u ? dL_dpixels_px2[px2_base + ch * px2_count + px2_id] : 0u;
						#pragma unroll
						for (int m = 0; m < 2; ++m)
						{
							const int k = 2 * p + m;
							const bool live = inside_mask & (m ? kHighHalfMask : kLowHalfMask);
							const bool behind = live && last[k] > bucket_begin + (1 << bucket_shift);
							const uint2 packed = !behind ? make_uint2(0u, 0u)
								: m ? make_uint2(px2_bucket_states.z, px2_bucket_states.w)
								: make_uint2(px2_bucket_states.x, px2_bucket_states.y);
							unpackBucketState(packed, T_pix[m], behind_pix[m]);
							if (!behind)
								T_pix[m] = live ? exit_T[k] : __float2half_rn(0.0f);
							behind_mask |= behind ? (m ? kHighHalfMask : kLowHalfMask) : 0u;
						}
						if (p == 0)
						{
							#pragma unroll
							for (int i = 0; i < kCopyPasses; ++i)
							{
								const int s = (int)lane + 32 * i;
								if (s >= bucket_count)
									break;
								const int g = copy_gid[i];
								__pipeline_memcpy_async(&slots[s].mean2D_conic_opacity, &means2D_conic_opacity[g], 16);
								__pipeline_memcpy_async(&slots[s].appearance, &rgb_opacity[g], 8);
								slots[s].gid = g;
								prefetchL2(dL_dsplat + g);
								prefetchL2(dL_dopacity + g);
							}
							__pipeline_commit();
						}
						__half end_pix[2];
						#pragma unroll
						for (int m = 0; m < 2; ++m)
						{
							const int k = 2 * p + m;
							const bool live = inside_mask & (m ? kHighHalfMask : kLowHalfMask);
							end_pix[m] = __int2half_rn(live ? min(last[k] - bucket_begin, 1 << bucket_shift) : 0);
						}
						const __half2 T_px2 = __halves2half2(T_pix[0], T_pix[1]);
						const uint32_t end_word = __byte_perm(__half_as_ushort(end_pix[0]),
							__half_as_ushort(end_pix[1]), 0x5410);
						uint32_t px2_state[3 + C];
						px2_state[1] = end_word;
						px2_state[2] = half2Bits(T_px2);
						__half2 dlp_px2[C];
						#pragma unroll
						for (int ch = 0; ch < C; ++ch)
						{
							px2_state[3 + ch] = dlp_word[ch] & inside_mask;
							dlp_px2[ch] = bitsHalf2(px2_state[3 + ch]);
						}

						__half2 behind[C];
						#pragma unroll
						for (int ch = 0; ch < C; ++ch)
						{
							behind[ch] = __halves2half2(behind_pix[0][ch], behind_pix[1][ch]);
							if constexpr (BACKGROUND)
								behind[ch] = bitsHalf2(half2Bits(behind[ch])
									| (background_word[ch] & ~behind_mask));
						}
						const __half2 rec_px2 = pixelGradientDot(behind, dlp_px2, __float2half2_rn(-0.0f));
						px2_state[0] = half2Bits(rec_px2);
						uint32_t helped[3 + C];
						#pragma unroll
						for (int w = 0; w < 3 + (int)C; ++w)
							helped[w] = __shfl_xor_sync(kFullMask, px2_state[w], kHalfWarp);
						if (owner)
						{
							rec[p] = bitsHalf2(px2_state[0]);
							live_end[p] = bitsHalf2(px2_state[1]);
							T[p] = bitsHalf2(px2_state[2]);
							rec[p + 2] = bitsHalf2(helped[0]);
							live_end[p + 2] = bitsHalf2(helped[1]);
							T[p + 2] = bitsHalf2(helped[2]);
							#pragma unroll
							for (int ch = 0; ch < C; ++ch)
							{
								dlp[p][ch] = bitsHalf2(px2_state[3 + ch]);
								dlp[p + 2][ch] = bitsHalf2(helped[3 + ch]);
							}
						}
					}
					__pipeline_wait_prior(0);
					PreparedSlot* const prepared = reinterpret_cast<PreparedSlot*>(slots);
					#pragma unroll
					for (int i = 0; i < kCopyPasses; ++i)
					{
						const int s = (int)lane + 32 * i;
						if (s >= bucket_count)
							break;
						const BucketSlot landed = slots[s];
						prepared[s] = {landed.mean2D_conic_opacity.xy, conicCholesky(landed.mean2D_conic_opacity),
							landed.gid, landed.appearance};
					}
					__syncwarp();
					if (owner)
					{
						x_pix = (float)x;
						y_pix_base = (float)y_base;
						slot_index = (uint32_t)(reinterpret_cast<const unsigned char*>(prepared) - bucket_smem)
							/ sizeof(PreparedSlot);
						j_rel = __half2half2(__int2half_rn(bucket_count));
					}
					break;
				}
			}
			const uint32_t out = __ballot_sync(kFullMask, exhausted);
			if (out == kFullMask)
				return;
			if (out != 0u)
			{
				const auto partner = [](const __half2 v) {
					return bitsHalf2(__shfl_xor_sync(kFullMask, half2Bits(v), kHalfWarp));
				};
				#pragma unroll
				for (int p = 0; p < kBucketLanePixel2 / 2; ++p)
				{
					const __half2 T_px2 = partner(T[p + 2]), rec_px2 = partner(rec[p + 2]);
					const __half2 end_px2 = partner(live_end[p + 2]);
					__half2 dlp_px2[C];
					#pragma unroll
					for (int ch = 0; ch < C; ++ch)
						dlp_px2[ch] = partner(dlp[p + 2][ch]);
					if (exhausted)
					{
						T[p] = T_px2;
						rec[p] = rec_px2;
						live_end[p] = end_px2;
						#pragma unroll
						for (int ch = 0; ch < C; ++ch)
							dlp[p][ch] = dlp_px2[ch];
					}
					live_end[p + 2] = h_zero;
				}
				const float partner_x = __shfl_xor_sync(kFullMask, x_pix, kHalfWarp);
				const float partner_y = __shfl_xor_sync(kFullMask, y_pix_base, kHalfWarp);
				const uint32_t partner_slot = __shfl_xor_sync(kFullMask, slot_index, kHalfWarp);
				const __half2 partner_left = partner(j_rel);
				if (exhausted)
				{
					x_pix = partner_x;
					y_pix_base = partner_y + (float)(BLOCK_Y / 2);
					slot_index = partner_slot;
					j_rel = partner_left;
				}
			}
		}

		uint32_t run = __reduce_min_sync(kFullMask, (uint32_t)__half2int_rz(__low2half(j_rel)));
		const auto step = [&]() {
			j_rel = __hsub2(j_rel, h_one);
			const PreparedSlot slot = reinterpret_cast<const PreparedSlot*>(bucket_smem)[slot_index];
			const float dy0 = slot.xy.y - y_pix_base;
			const float y0 = fmaf(slot.factor.s, slot.xy.x - x_pix, slot.factor.w * dy0), y1 = slot.factor.t * dy0;
			const RGBOpacity packed = slot.appearance;
			const float opacity_exponent = __high2float(packed.bo);
			const PowerForwardDifference powers = powerForwardDifference(slot.factor, y0, y1, opacity_exponent);
			__half2 color_halves[C];
			{
				const __half r = __low2half(packed.rg);
				const __half g = __high2half(packed.rg);
				const __half b = __low2half(packed.bo);
				color_halves[0] = __halves2half2(r, r);
				color_halves[1] = __halves2half2(g, g);
				color_halves[2] = __halves2half2(b, b);
			}

			BucketSums sums;
			#pragma unroll
			for (int ch = 0; ch < C; ++ch)
				sums.grad_color[ch] = h_zero;
			sums.w0 = h_minus_zero; sums.w1 = h_minus_zero; sums.w2 = h_minus_zero;
			const auto blend = [&](auto px2) {
				constexpr int P = decltype(px2)::value;
				const BucketPixel2Gate gate = gatePixel2<P>(powers, __hlt2_mask(j_rel, live_end[P]), h_power_min);
				if (P == 0 || __any_sync(kFullMask, gate.valid != 0u))
					bucketBlendPixel2<P>(gate, color_halves, dlp[P], T[P], rec[P], sums);
			};
			blend(std::integral_constant<int, 0>());
			blend(std::integral_constant<int, 1>());
			blend(std::integral_constant<int, 2>());
			blend(std::integral_constant<int, 3>());
			bucketReduceGaussian(reduction, lane, slot.gid, slot.factor, y0, y1, sums, opacity_exponent);
			++slot_index;
		};
		for (; run >= 2u; run -= 2u)
		{
			step();
			step();
		}
		if (run != 0u)
			step();
	}
}

constexpr int kProjectedGradZeroThreads = 32;
template<int B>
__global__ void __launch_bounds__(kProjectedGradZeroThreads) zeroVisibleProjectedGradsCUDA(
	int P, const unsigned int* __restrict__ visibility_filter_bits, float* __restrict__ projected_grads)
{
	const int idx = (int)cg::this_grid().thread_rank();
	const int words = visibilityWords(P);
	const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
	#pragma unroll
	for (int cam = 0; cam < B; ++cam)
		if (gaussianVisible(visibility_filter_bits + cam * words, idx))
		{
			const size_t splat = (size_t)cam * P + idx;
			float4* const record = reinterpret_cast<float4*>(projected_grads) + projected_grads::kRecordVectors * splat;
			record[0] = zero4;
			record[1] = zero4;
			projected_grads[projected_grads::opacityOffset(B, P) + splat] = 0.f;
		}
}

void CudaRasterizer::clearProjectedGrads(int B, int P, const unsigned int* visibility_filter_bits, float* projected_grads,
	cudaStream_t stream)
{
	dispatchBatch<1>(B, [&](auto b) {
		constexpr int NB = decltype(b)::value;
		launch_graph::launchKernel(stream, zeroVisibleProjectedGradsCUDA<NB>, dim3(visibilityWords(P)),
			dim3(kProjectedGradZeroThreads), 0u, P, visibility_filter_bits, projected_grads);
	});
}

static size_t bucketSmemBytes(int shift)
{
	return (size_t)kBucketWarpsPerBlock * 2 * (bucketSlotBytes() << shift);
}
static decltype(&renderCUDA<false, false>) renderKernel(const int B, const bool background)
{
	if (B > 1)
		return background ? renderCUDA<true, true> : renderCUDA<false, true>;
	return background ? renderCUDA<true, false> : renderCUDA<false, false>;
}
cudaError_t BACKWARD::queryBucketOccupancy(int B, bool background, int shift, int& per_sm)
{
	return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, renderKernel(B, background), 32 * kBucketWarpsPerBlock,
		bucketSmemBytes(shift));
}

void BACKWARD::render(int B, const uint2* ranges, const uint32_t* point_list,
	int W, int H, const BucketQueue& buckets, int max_shift,
	const uint32_t* per_tile_bucket_offset, const uint32_t* bucket_to_tile, const uint2* sampled_T_ar,
	const Mean2DConicOpacity* means2D_conic_opacity, const RGBOpacity* rgb_opacity, const uint32_t* n_contrib,
	const uint32_t* max_contrib, const uint32_t* dL_dpixels_px2,
	SplatGrad* dL_dsplat, float* dL_dopacity, const uint3 background_words, int resident_blocks,
	const float pixel_gradient_scale, cudaStream_t stream)
{
	const bool background = (background_words.x | background_words.y | background_words.z) != 0u;
	const unsigned int cap_blocks = blocksFor(buckets.cap, kBucketWarpsPerBlock);
	const size_t slot_bytes = bucketSmemBytes(max_shift);

	launch_graph::launchKernel(stream, renderKernel(B, background),
		dim3(std::min(cap_blocks, (unsigned int)resident_blocks)),
		dim3(32 * kBucketWarpsPerBlock), (unsigned int)slot_bytes,
		buckets, ranges, point_list, W, H, tileGrid(W, H), per_tile_bucket_offset, bucket_to_tile, sampled_T_ar,
		means2D_conic_opacity, rgb_opacity, n_contrib, max_contrib, dL_dpixels_px2,
		dL_dsplat, dL_dopacity, 1.0f / pixel_gradient_scale, background_words);
}
