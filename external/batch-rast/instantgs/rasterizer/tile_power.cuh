// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include "rasterizer/projection.cuh"

#include <cmath>

__device__ __forceinline__ float2 tilePixelOffset(const uint32_t rank)
{
	return { (float)((int)(rank % BLOCK_X) - BLOCK_X / 2), (float)((int)(rank / BLOCK_X) - BLOCK_Y / 2) };
}

__device__ __forceinline__ float2 doubledTileReference(const float2 pixf, const uint32_t rank)
{
	const float2 l = tilePixelOffset(rank);
	return { 2.0f * (pixf.x - l.x), 2.0f * (pixf.y - l.y) };
}

struct TileCholeskyTerms
{
	ConicCholesky factor;
	float u, v, opacity_exponent;
};

__device__ __forceinline__ TileCholeskyTerms tileCholeskyTerms(
	const float2 xy, const ConicCholesky f, const float2 ref2, const float opacity_exponent)
{
	const float2 e2 = { fmaf(2.0f, xy.x, -ref2.x), fmaf(2.0f, xy.y, -ref2.y) };
	return { f, -0.5f * fmaf(f.s, e2.x, f.w * e2.y), -0.5f * (f.t * e2.y), opacity_exponent };
}

// Empty second member that pads an odd round of splats so half2 loads stay paired.
__device__ __forceinline__ TileCholeskyTerms emptyTileCholeskyTerms()
{
	return { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f, -INFINITY };
}

__device__ __forceinline__ bool belowMinAlpha(const __half power)
{
	return __hlt(power, __float2half_rn(kMinAlphaLog2));
}

struct __align__(16) Splat2RGB
{
	__half2 rg[2];
	__half2 blue;
};

struct Splat2RowCoefficients
{
	__half2 peak, offset;
};

struct CollectedSplats
{
	Splat2RowCoefficients* rows;
	__half2* slope;
	Splat2RGB* rgb;
};

struct PixelRow
{
	const Splat2RowCoefficients* coefficients;
	__half2 lx;
};

__device__ __forceinline__ PixelRow pixelRow(const CollectedSplats collected, const uint32_t rank)
{
	return { collected.rows + (rank / BLOCK_X) * (BLOCK_SIZE / 2), __float2half2_rn(tilePixelOffset(rank).x) };
}

__device__ __forceinline__ void storeRows(const CollectedSplats collected, const int j, const TileCholeskyTerms q)
{
#pragma unroll
	for (int r = 0; r < BLOCK_Y; ++r)
	{
		const float ly = (float)(r - BLOCK_Y / 2);
		const float v = fmaf(q.factor.t, ly, q.v);
		__half* const splats = reinterpret_cast<__half*>(collected.rows + r * (BLOCK_SIZE / 2) + (j >> 1));
		splats[j & 1] = __float2half_rn(fmaf(-v, v, q.opacity_exponent));
		splats[2 + (j & 1)] = __float2half_rn(fmaf(q.factor.w, ly, q.u));
	}
	reinterpret_cast<__half*>(collected.slope + (j >> 1))[j & 1] = __float2half_rn(q.factor.s);
}

__device__ __forceinline__ __half2 splat2Power(
	const Splat2RowCoefficients coefficients, const __half2 slope, const __half2 lx)
{
	const __half2 u = __hfma2(slope, lx, coefficients.offset);
	return __hfma2(__hneg2(u), u, coefficients.peak);
}
