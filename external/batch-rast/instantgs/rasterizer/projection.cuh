// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include "common/cuda.cuh"
#include "common/gaussian.cuh"
#include "rasterizer/rasterizer.h"

// The blending constants of the FastGS kernel: alpha = min(0.99, opacity * G), skipped below 1/255, stop in front of the
// splat that would leave less than 1e-4 of the light.
constexpr float kInverseMinAlpha = 255.0f;
constexpr float kMinAlphaLog2 = -7.994353436858858f;
constexpr float kMaxAlpha = 0.99f;
constexpr float kStopTransmittance = kHalfColorScale * 1.0e-4f;

// alpha of two pixels from log2(opacity * G)
__device__ __forceinline__ __half2 splatAlpha(const __half2 power)
{
	return __hmin2(h2exp2Approx(power), __float2half2_rn(kMaxAlpha));
}

__device__ __forceinline__ uint32_t packHalves(const __half lo, const __half hi)
{
	return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

__device__ __forceinline__ uint2 packBucketState(const __half T, const float3 color)
{
	return make_uint2(packHalves(T, __float2half_rn(color.x)),
		packHalves(__float2half_rn(color.y), __float2half_rn(color.z)));
}

__device__ __forceinline__ uint32_t bucketStateIndex(const uint32_t i)
{
	static_assert((BLOCK_X & (BLOCK_X - 1)) == 0 && BLOCK_SIZE % (2 * BLOCK_X) == 0,
		"two-row groups of a power-of-two width");
	return (i & ~(2u * BLOCK_X - 1u)) | ((i << 1) & (2u * BLOCK_X - 2u)) | ((i / BLOCK_X) & 1u);
}

__device__ __forceinline__ void unpackBucketState(const uint2 sampled_T_ar, __half& T, __half* color)
{
	T = __ushort_as_half((unsigned short)(sampled_T_ar.x & 0xffffu));
	color[0] = __ushort_as_half((unsigned short)(sampled_T_ar.x >> 16));
	color[1] = __ushort_as_half((unsigned short)(sampled_T_ar.y & 0xffffu));
	color[2] = __ushort_as_half((unsigned short)(sampled_T_ar.y >> 16));
}

__device__ __forceinline__ uint32_t packContributor(const uint32_t last, const __half T)
{
	return min(last, kContributorMask) | ((uint32_t)__half_as_ushort(T) << kContributorBits);
}

// log2 of the falloff is -((s*dx + w*dy)^2 + (t*dy)^2). A record stores s, w, t as FP16 numbers. The conic entries
// themselves do not survive FP16: rounding them moves the long axis of a thin diagonal Gaussian (its determinant is a
// small difference of large products), while the rounded factor stays positive definite with every axis within 2^-10.
struct ConicCholesky
{
	float s, w, t;
};

constexpr float kConicLog2Scale = 0.5f * kLog2e;

// cov: the filtered 2D covariance (xx, xy, yy) with determinant det.
__device__ __forceinline__ Mean2DConicOpacity packConicOpacity(const float2 xy, const float3 cov, const float det,
	const __half opacity)
{
	const float s = sqrtf(kConicLog2Scale * cov.z / det);
	const float t = sqrtf(kConicLog2Scale / cov.z);
	const float w = -cov.y / cov.z * s;
	return { xy, __floats2half2_rn(s, w), __halves2half2(__float2half_rn(t), opacity) };
}

__device__ __forceinline__ ConicCholesky conicCholesky(const Mean2DConicOpacity mean2D_conic_opacity)
{
	return { __low2float(mean2D_conic_opacity.conic_ab), __high2float(mean2D_conic_opacity.conic_ab),
		__low2float(mean2D_conic_opacity.conic_c_opacity) };
}

// The conic in log2 units, positive, with the opacity last.
__device__ __forceinline__ float4 conicOpacity(const Mean2DConicOpacity mean2D_conic_opacity)
{
	const ConicCholesky f = conicCholesky(mean2D_conic_opacity);
	return { f.s * f.s, f.s * f.w, __fmaf_rn(f.w, f.w, f.t * f.t), __high2float(mean2D_conic_opacity.conic_c_opacity) };
}

struct TileGrid
{
	Divisor horizontal_blocks, tiles_per_image;
};

inline TileGrid tileGrid(const int W, const int H)
{
	const uint32_t horizontal_blocks = horizontalTiles(W);
	return {divisor(horizontal_blocks), divisor(horizontal_blocks * verticalTiles(H))};
}

inline float2 lastPixelCentre(const int W, const int H)
{
	return make_float2((float)(W - 1), (float)(H - 1));
}

struct TileCamera
{
	uint32_t cam, tile_x, tile_y;
};

template<bool CAMERA_BATCH>
__device__ __forceinline__ TileCamera tileCamera(const uint32_t tile_id, const TileGrid tiles)
{
	TileCamera tile = {0u, 0u, 0u};
	uint32_t local_tile = tile_id;
	if constexpr (CAMERA_BATCH)
		tile.cam = divide(tile_id, tiles.tiles_per_image, local_tile);
	tile.tile_y = divide(local_tile, tiles.horizontal_blocks, tile.tile_x);
	return tile;
}

__device__ __forceinline__ uint32_t firstBucket(const uint32_t* __restrict__ per_tile_bucket_offset,
	const uint32_t tile_id)
{
	return tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
}

constexpr uint32_t kDeadBucket = 0xffffffffu;
