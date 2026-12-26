// 4D Gaussian time-slicing, Householder spatial factorisation, and per-view projection with optional 3D/2D filters.
#pragma once

#include <cmath>
#include "common/gaussian.cuh"
#include "common/math.cuh"
#include "rasterizer/rasterizer.h"

using Scene4D = CudaRasterizer::Rasterizer::GaussianInputs;

namespace fourd
{

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kTimeAliveCutoff = 0.05f;
constexpr float kTimeAliveNegHalfDeltaSq = -3.0f; // exp(-3) < 0.05: skip expf when guaranteed dead
constexpr float kNearPlane = 0.2f;
constexpr float kFrustumGuard = 1.3f;
constexpr float kDefaultFilterVariance = 0.3f;
constexpr float kNormSquaredFloor = 1.0e-24f;
constexpr float kNormalFloatMin = 1.17549435e-38f;

// Kahan's 2x2 determinant: 1.5 ULP even when a*d and b*c nearly cancel, and exact 0 for equal pairs.
__device__ __forceinline__ float det2(const float a, const float b, const float c, const float d)
{
	const float bc = __fmul_rn(b, c);
	return fmaf(a, d, -bc) + fmaf(-b, c, bc);
}

__device__ __forceinline__ vec3 cross(const vec3 a, const vec3 b)
{
	return vec3(
		det2(a.y, a.z, b.y, b.z),
		det2(a.z, a.x, b.z, b.x),
		det2(a.x, a.y, b.x, b.y));
}

__device__ __forceinline__ float sigmoidf(const float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ vec3 loadVec3(const float* const ptr, const size_t idx)
{
	const float* const p = ptr + idx * 3;
	return vec3(p[0], p[1], p[2]);
}

__device__ __forceinline__ void storeVec3(float* const ptr, const size_t idx, const vec3 v)
{
	float* const p = ptr + idx * 3;
	p[0] = v.x;
	p[1] = v.y;
	p[2] = v.z;
}

__device__ __forceinline__ vec3 safeViewDirection(const vec3 delta, float& inv_len)
{
	const float len_sq = fmaf(delta.z, delta.z, fmaf(delta.y, delta.y, delta.x * delta.x));
	inv_len = rsqrtf(fmaxf(len_sq, kNormSquaredFloor));
	return delta * inv_len;
}

__device__ __forceinline__ int usedRestRows(const int L)
{
	return L <= 3 ? L * (L + 2) : (L == 4 ? 31 : 47);
}

// Overflow/underflow-safe Euclidean norm (and optional unit vector) for N floats.
template <int N, bool NORMALIZE = true>
__device__ __forceinline__ float safeNorm(const float (&in)[N], float* const out = nullptr)
{
	float mx = fabsf(in[0]);
	#pragma unroll
	for (int i = 1; i < N; ++i)
		mx = fmaxf(mx, fabsf(in[i]));
	if (!(mx > 0.0f))
	{
		if constexpr (NORMALIZE)
		{
			#pragma unroll
			for (int i = 0; i < N; ++i)
				out[i] = 0.0f;
		}
		return 0.0f;
	}
	// Normal-range fast path: squares stay inside [1e-36, N*1e36], avoiding the 1/mx division.
	if (mx >= 1.0e-18f && mx <= 1.0e18f)
	{
		float sum = in[0] * in[0];
		#pragma unroll
		for (int i = 1; i < N; ++i)
			sum = fmaf(in[i], in[i], sum);
		if constexpr (NORMALIZE)
		{
			const float inv_n = rsqrtf(sum);
			#pragma unroll
			for (int i = 0; i < N; ++i)
				out[i] = in[i] * inv_n;
			return sum * inv_n;
		}
		return sqrtf(sum);
	}
	const float prescale = mx < kNormalFloatMin ? 1.8446744073709552e19f
		: (mx > 1.0e30f ? 5.421010862427522e-20f : 1.0f);
	const float inv_mx = 1.0f / (mx * prescale);
	float sum = 0.0f;
	#pragma unroll
	for (int i = 0; i < N; ++i)
	{
		const float s = (in[i] * prescale) * inv_mx;
		if constexpr (NORMALIZE)
			out[i] = s;
		sum = fmaf(s, s, sum);
	}
	if constexpr (NORMALIZE)
	{
		const float inv_ns = rsqrtf(sum);
		#pragma unroll
		for (int i = 0; i < N; ++i)
			out[i] *= inv_ns;
		return mx * (sum * inv_ns);
	}
	return mx * sqrtf(sum);
}

// Register-only selectors for 4-element arrays so runtime pivot/view indices never spill to local memory.
template <typename T>
__device__ __forceinline__ T select4(const T (&a)[4], const int i)
{
	return i == 0 ? a[0] : (i == 1 ? a[1] : (i == 2 ? a[2] : a[3]));
}

template <typename T>
__device__ __forceinline__ void selectNonPivot3(const T (&a)[4], const int m, T& out0, T& out1, T& out2)
{
	out0 = m == 0 ? a[1] : a[0];
	out1 = m <= 1 ? a[2] : a[1];
	out2 = m == 3 ? a[2] : a[3];
}

// Normalised quaternion in algebraic (w, x, y, z) order; raw tensors store (w, z, y, x).
struct Quat
{
	float w, x, y, z;
	float inv_norm;
};

__device__ __forceinline__ Quat loadNormalizedQuat(const float4 raw)
{
	const float w = raw.x, z = raw.y, y = raw.z, x = raw.w;
	const float norm_sq = fmaf(w, w, fmaf(x, x, fmaf(y, y, z * z)));
	const float inv_norm = rsqrtf(fmaxf(norm_sq, kNormSquaredFloor));
	return {w * inv_norm, x * inv_norm, y * inv_norm, z * inv_norm, inv_norm};
}

// Time row of G = R diag(s): built first so Gaussians dead in all views skip the spatial factor.
struct TimeSlicePrep
{
	Quat l, r;
	float sigma[4];
	float s[4];
	float u[4];
	float tau;
	int m;  // argmax_n |gt[n]|, chosen as Householder pivot so 1 + |u[m]| >= 1.5
};

__device__ __forceinline__ TimeSlicePrep prepareTimeSlice(const Scene4D& scene, const int idx)
{
	TimeSlicePrep ts;
	ts.l = loadNormalizedQuat(scene.rotations[idx]);
	ts.r = loadNormalizedQuat(scene.rotations_r[idx]);
	const float* const sc = scene.scales + (size_t)idx * 3;
	ts.sigma[0] = sc[0];
	ts.sigma[1] = sc[1];
	ts.sigma[2] = sc[2];
	ts.sigma[3] = scene.scales_t[idx];
	#pragma unroll
	for (int n = 0; n < 4; ++n)
		ts.s[n] = expf(ts.sigma[n]);

	// Row 3 of R = M_L(r*) M_R(l); det2 pairs vanish identically when l == r so tiny s_t is not swamped.
	const float r3[4] = {
		det2(ts.r.x, ts.r.w, ts.l.x, ts.l.w) + det2(ts.r.z, ts.r.y, ts.l.z, ts.l.y),
		det2(ts.r.y, ts.r.w, ts.l.y, ts.l.w) + det2(ts.r.x, ts.r.z, ts.l.x, ts.l.z),
		det2(ts.r.z, ts.r.w, ts.l.z, ts.l.w) + det2(ts.r.y, ts.r.x, ts.l.y, ts.l.x),
		fmaf(ts.r.x, ts.l.x, fmaf(ts.r.y, ts.l.y, fmaf(ts.r.z, ts.l.z, ts.r.w * ts.l.w)))
	};
	float gt[4];
	int best = 0;
	float best_abs = -1.0f;
	#pragma unroll
	for (int n = 0; n < 4; ++n)
	{
		gt[n] = r3[n] * ts.s[n];
		const float a = fabsf(gt[n]);
		if (a > best_abs)
		{
			best_abs = a;
			best = n;
		}
	}
	ts.m = best;
	ts.tau = safeNorm<4>(gt, ts.u);
	return ts;
}

// View-independent spatial factor: V = W W^T with W = G_s Q_3 (3x3 Householder Schur factor).
template <bool FILTERS>
struct Gaussian4D
{
	vec3 v0;      // G_s u: centre shift per unit delta = d / tau
	vec3 W[3];    // columns of W_tilde = G_s Q_3
	float sign_m; // sign(u[m]) in {-1, +1}
};

template <>
struct Gaussian4D<true>
{
	vec3 v0;
	vec3 W[3];
	float sign_m;
	float g3;     // 3D smoothing factor sqrt(det V / det(V + f^2 I))
	float f;      // 3D smoothing std dev (0 when off)
};

template <bool FILTERS>
__device__ __forceinline__ Gaussian4D<FILTERS> buildGaussian4D(const TimeSlicePrep& ts, const float f_smooth = 0.0f)
{
	Gaussian4D<FILTERS> g;
	const Quat l = ts.l, r = ts.r;
	// Rows 0..2 of M_L(r*) and columns 0..2 of M_R(l) in basis (x, y, z, t) = (i, j, k, 1).
	const float ml[3][4] = {
		{ r.w,  r.z, -r.y, -r.x},
		{-r.z,  r.w,  r.x, -r.y},
		{ r.y, -r.x,  r.w, -r.z}
	};
	const float mr[3][4] = {
		{ l.w, -l.z,  l.y, -l.x},
		{ l.z,  l.w, -l.x, -l.y},
		{-l.y,  l.x,  l.w, -l.z}
	};

	vec3 Gs[4];
	#pragma unroll
	for (int n = 0; n < 3; ++n)
	{
		const float sn = ts.s[n];
		Gs[n] = vec3(
			fmaf(ml[0][0], mr[n][0], fmaf(ml[0][1], mr[n][1], fmaf(ml[0][2], mr[n][2], ml[0][3] * mr[n][3]))) * sn,
			fmaf(ml[1][0], mr[n][0], fmaf(ml[1][1], mr[n][1], fmaf(ml[1][2], mr[n][2], ml[1][3] * mr[n][3]))) * sn,
			fmaf(ml[2][0], mr[n][0], fmaf(ml[2][1], mr[n][1], fmaf(ml[2][2], mr[n][2], ml[2][3] * mr[n][3]))) * sn);
	}
	// Column 3 of R (spatial drift): same det2 pairs as r3 so static equal-rotation Gaussians have zero drift.
	Gs[3] = vec3(
		(-det2(r.x, r.w, l.x, l.w) + det2(r.z, r.y, l.z, l.y)) * ts.s[3],
		(-det2(r.y, r.w, l.y, l.w) + det2(r.x, r.z, l.x, l.z)) * ts.s[3],
		(-det2(r.z, r.w, l.z, l.w) + det2(r.y, r.x, l.y, l.x)) * ts.s[3]);

	const float u_m = select4(ts.u, ts.m);
	float u_k0, u_k1, u_k2;
	selectNonPivot3(ts.u, ts.m, u_k0, u_k1, u_k2);
	const vec3 Gs_m = select4(Gs, ts.m);
	vec3 Gs_k0, Gs_k1, Gs_k2;
	selectNonPivot3(Gs, ts.m, Gs_k0, Gs_k1, Gs_k2);

	const float sign_m = u_m >= 0.0f ? 1.0f : -1.0f;
	const float inv_1p = 1.0f / (1.0f + fabsf(u_m));
	const vec3 hs = u_k0 * Gs_k0 + u_k1 * Gs_k1 + u_k2 * Gs_k2;
	g.v0 = u_m * Gs_m + hs;

	// Householder reflection H maps u to -sign_m * e_m; columns k != m form Q_3 without cancelling s_m.
	const vec3 a_H = sign_m * Gs_m + inv_1p * hs;
	g.W[0] = Gs_k0 - u_k0 * a_H;
	g.W[1] = Gs_k1 - u_k1 * a_H;
	g.W[2] = Gs_k2 - u_k2 * a_H;
	g.sign_m = sign_m;

	if constexpr (FILTERS)
	{
		g.f = f_smooth > 0.0f ? f_smooth : 0.0f;
		g.g3 = 1.0f;
		if (g.f > 0.0f)
		{
			const float inv_f = 1.0f / g.f;
			const vec3 wh0 = g.W[0] * inv_f, wh1 = g.W[1] * inv_f, wh2 = g.W[2] * inv_f;
			const vec3 c0 = cross(wh1, wh2), c1 = cross(wh2, wh0), c2 = cross(wh0, wh1);
			const float norm_W = safeNorm<9, false>({wh0.x, wh0.y, wh0.z, wh1.x, wh1.y, wh1.z, wh2.x, wh2.y, wh2.z});
			const float norm_C = safeNorm<9, false>({c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z});
			const float s_m = select4(ts.s, ts.m);
			float s_k0, s_k1, s_k2;
			selectNonPivot3(ts.s, ts.m, s_k0, s_k1, s_k2);
			// |det(W_tilde)| = s_0 s_1 s_2 s_3 / tau by Schur complement determinant identity.
			const float det_Wh = ts.tau > 0.0f
				? (s_m / ts.tau) * ((s_k0 * inv_f) * (s_k1 * inv_f) * (s_k2 * inv_f))
				: 0.0f;
			if (isfinite(det_Wh))
			{
				const float denom = safeNorm<4, false>({1.0f, norm_W, norm_C, det_Wh});
				g.g3 = denom > 0.0f ? det_Wh / denom : 0.0f;
			}
		}
	}
	else
		(void)f_smooth;
	return g;
}

// Reads the owner's strided GPU camera tensors into the row-oriented View4D layout used by projection.
__device__ __forceinline__ View4D loadView(const ViewSource& src)
{
	View4D out;
	const int ws0 = src.world_view_stride[0], ws1 = src.world_view_stride[1];
	const int ps0 = src.full_proj_stride[0], ps1 = src.full_proj_stride[1];
	#pragma unroll
	for (int j = 0; j < 4; ++j)
	{
		const float* const wrow = src.world_view + j * ws0;
		out.view[0][j] = __ldg(wrow);
		out.view[1][j] = __ldg(wrow + ws1);
		out.view[2][j] = __ldg(wrow + 2 * ws1);
		const float* const prow = src.full_proj + j * ps0;
		out.proj[0][j] = __ldg(prow);
		out.proj[1][j] = __ldg(prow + ps1);
		out.proj[2][j] = __ldg(prow + 3 * ps1);
	}
	out.campos[0] = __ldg(src.centre);
	out.campos[1] = __ldg(src.centre + src.centre_stride);
	out.campos[2] = __ldg(src.centre + 2 * src.centre_stride);
	out.timestamp = src.timestamp;
	out.tan_fovx = src.tan_fovx;
	out.tan_fovy = src.tan_fovy;
	out.focal_x = src.focal_x;
	out.focal_y = src.focal_y;
	return out;
}

__device__ __forceinline__ float dotRow(const float row[4], const vec3 p)
{
	return fmaf(row[0], p.x, fmaf(row[1], p.y, fmaf(row[2], p.z, row[3])));
}

__device__ __forceinline__ vec3 rowXyz(const float row[4])
{
	return vec3(row[0], row[1], row[2]);
}

// Per-view projection result sized to the fields each caller reads.
template <bool FILTERS, bool FOR_BACKWARD>
struct ViewProjection;

template <>
struct ViewProjection<false, false>
{
	float zc, ndc_x, ndc_y;
	float S_xx, S_xy, S_yy, det_S;
};

template <>
struct ViewProjection<true, false>
{
	float zc, ndc_x, ndc_y;
	float S_xx, S_xy, S_yy, det_S;
	float g2;
};

template <>
struct ViewProjection<false, true>
{
	float inv_z, rx, ry;
	bool cx, cy;
	float inv_hw, ndc_x, ndc_y;
	vec3 u0, u1, m0;
	float S_xx, S_xy, S_yy, det_S;
};

template <>
struct ViewProjection<true, true>
{
	float inv_z, rx, ry;
	bool cx, cy;
	float inv_hw, ndc_x, ndc_y;
	vec3 J0, J1;
	vec3 u0, u1, m0;
	vec3 mJ;
	float m_ab[3][3];
	float s_S0;
	vec3 r0, rJ;
	float R_ab[3][3];
	float S_xx, S_xy, S_yy, det_S, inv_sqrt_det_S;
	float g2;
	float k_eff;
};

template <bool FILTERS>
__device__ __forceinline__ float effectiveFilterVariance(const ViewProjection<FILTERS, true>& pr)
{
	if constexpr (FILTERS)
		return pr.k_eff;
	else
	{
		(void)pr;
		return kDefaultFilterVariance;
	}
}

template <bool FILTERS, bool FOR_BACKWARD>
__device__ __forceinline__ bool projectToView(const Gaussian4D<FILTERS>& g, const vec3 p, const View4D& view,
	const float mip_variance, ViewProjection<FILTERS, FOR_BACKWARD>& pr)
{
	const float zc = dotRow(view.view[2], p);
	if (!(zc > kNearPlane))
		return false;
	const float xc = dotRow(view.view[0], p);
	const float yc = dotRow(view.view[1], p);

	const float hw = dotRow(view.proj[2], p);
	if (!(fabsf(hw) > 0.0f && isfinite(hw)))
		return false;
	const float hx = dotRow(view.proj[0], p);
	const float hy = dotRow(view.proj[1], p);
	const float inv_hw = 1.0f / hw;
	pr.ndc_x = hx * inv_hw;
	pr.ndc_y = hy * inv_hw;
	if constexpr (!FOR_BACKWARD)
		pr.zc = zc;
	else
		pr.inv_hw = inv_hw;

	const float inv_z = 1.0f / zc;
	const float rx = xc * inv_z;
	const float ry = yc * inv_z;
	const float lim_x = kFrustumGuard * view.tan_fovx;
	const float lim_y = kFrustumGuard * view.tan_fovy;
	const float rho_x = fminf(lim_x, fmaxf(-lim_x, rx));
	const float rho_y = fminf(lim_y, fmaxf(-lim_y, ry));
	if constexpr (FOR_BACKWARD)
	{
		pr.inv_z = inv_z;
		pr.rx = rx;
		pr.ry = ry;
		pr.cx = rx >= -lim_x && rx <= lim_x;
		pr.cy = ry >= -lim_y && ry <= lim_y;
	}

	const vec3 X = rowXyz(view.view[0]), Y = rowXyz(view.view[1]), Z = rowXyz(view.view[2]);
	const vec3 J0 = (view.focal_x * inv_z) * (X - rho_x * Z);
	const vec3 J1 = (view.focal_y * inv_z) * (Y - rho_y * Z);

	const vec3 u0(dot(J0, g.W[0]), dot(J0, g.W[1]), dot(J0, g.W[2]));
	const vec3 u1(dot(J1, g.W[0]), dot(J1, g.W[1]), dot(J1, g.W[2]));
	const vec3 m0 = cross(u0, u1);
	if constexpr (FOR_BACKWARD)
	{
		pr.u0 = u0;
		pr.u1 = u1;
		pr.m0 = m0;
		if constexpr (FILTERS)
		{
			pr.J0 = J0;
			pr.J1 = J1;
		}
	}

	float S0_xx = dot(u0, u0);
	float S0_xy = dot(u0, u1);
	float S0_yy = dot(u1, u1);

	if constexpr (!FILTERS)
	{
		(void)mip_variance;
		const float det_S0 = dot(m0, m0);
		pr.S_xx = S0_xx + kDefaultFilterVariance;
		pr.S_xy = S0_xy;
		pr.S_yy = S0_yy + kDefaultFilterVariance;
		pr.det_S = det_S0 + kDefaultFilterVariance * (S0_xx + S0_yy) + kDefaultFilterVariance * kDefaultFilterVariance;
		return pr.det_S > 0.0f && isfinite(pr.det_S);
	}
	else
	{
		const bool has_mip = mip_variance >= 0.0f;
		const float k_eff = has_mip ? mip_variance : kDefaultFilterVariance;
		if constexpr (FOR_BACKWARD)
			pr.k_eff = k_eff;

		float det_S0;
		float s_S0 = 0.0f;
		if (g.f > 0.0f)
		{
			const float f2 = g.f * g.f;
			S0_xx = fmaf(f2, dot(J0, J0), S0_xx);
			S0_xy = fmaf(f2, dot(J0, J1), S0_xy);
			S0_yy = fmaf(f2, dot(J1, J1), S0_yy);
			const vec3 mJ = f2 * cross(J0, J1);
			float minors[15];
			minors[0] = m0.x; minors[1] = m0.y; minors[2] = m0.z;
			minors[3] = mJ.x; minors[4] = mJ.y; minors[5] = mJ.z;
			#pragma unroll
			for (int a = 0; a < 3; ++a)
				#pragma unroll
				for (int b = 0; b < 3; ++b)
					minors[6 + a * 3 + b] = g.f * det2(u0[a], u1[a], J0[b], J1[b]);
			if constexpr (FOR_BACKWARD)
			{
				pr.mJ = mJ;
				#pragma unroll
				for (int a = 0; a < 3; ++a)
					#pragma unroll
					for (int b = 0; b < 3; ++b)
						pr.m_ab[a][b] = minors[6 + a * 3 + b];
			}
			if (has_mip)
			{
				if constexpr (FOR_BACKWARD)
				{
					float unit[15];
					s_S0 = safeNorm<15>(minors, unit);
					pr.r0 = vec3(unit[0], unit[1], unit[2]);
					pr.rJ = vec3(unit[3], unit[4], unit[5]);
					#pragma unroll
					for (int a = 0; a < 3; ++a)
						#pragma unroll
						for (int b = 0; b < 3; ++b)
							pr.R_ab[a][b] = unit[6 + a * 3 + b];
				}
				else
					s_S0 = safeNorm<15, false>(minors);
				det_S0 = s_S0 * s_S0;
			}
			else
			{
				float cross_sq = 0.0f;
				#pragma unroll
				for (int i = 6; i < 15; ++i)
					cross_sq = fmaf(minors[i], minors[i], cross_sq);
				det_S0 = dot(m0, m0) + dot(mJ, mJ) + cross_sq;
			}
		}
		else if (has_mip)
		{
			const float m0_arr[3] = {m0.x, m0.y, m0.z};
			if constexpr (FOR_BACKWARD)
			{
				float r0_arr[3];
				s_S0 = safeNorm<3>(m0_arr, r0_arr);
				pr.r0 = vec3(r0_arr[0], r0_arr[1], r0_arr[2]);
			}
			else
				s_S0 = safeNorm<3, false>(m0_arr);
			det_S0 = s_S0 * s_S0;
		}
		else
			det_S0 = dot(m0, m0);

		pr.S_xx = S0_xx + k_eff;
		pr.S_xy = S0_xy;
		pr.S_yy = S0_yy + k_eff;
		pr.det_S = det_S0 + k_eff * (S0_xx + S0_yy) + k_eff * k_eff;
		if (!(pr.det_S > 0.0f && isfinite(pr.det_S)))
			return false;

		if (has_mip)
		{
			const float inv_sqrt_det = rsqrtf(pr.det_S);
			pr.g2 = s_S0 * inv_sqrt_det;
			if constexpr (FOR_BACKWARD)
			{
				pr.s_S0 = s_S0;
				pr.inv_sqrt_det_S = inv_sqrt_det;
			}
		}
		else
		{
			pr.g2 = 1.0f;
			if constexpr (FOR_BACKWARD)
			{
				pr.s_S0 = 0.0f;
				pr.inv_sqrt_det_S = 0.0f;
			}
		}
		return true;
	}
}

}
