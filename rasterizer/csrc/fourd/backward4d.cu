// Backward pass from projected 2D splat gradients to raw 4D Gaussian parameters and view statistics.
#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "fourd/gaussian4d.cuh"

#include <cmath>

namespace
{

constexpr int kBackward4DThreads = 128;

template <int B>
struct BatchViews
{
	ViewSource views[B];
};

template <int B>
struct ShDirectionBatch
{
	ShDirection v[B];
};

template <int B>
__device__ __forceinline__ ShDirectionBatch<B> makeShDirections(const vec3 (&dirs)[B])
{
	if constexpr (B == 1)
		return {{ShDirection(dirs[0])}};
	else if constexpr (B == 2)
		return {{ShDirection(dirs[0]), ShDirection(dirs[1])}};
	else if constexpr (B == 3)
		return {{ShDirection(dirs[0]), ShDirection(dirs[1]), ShDirection(dirs[2])}};
	else
	{
		static_assert(B == 4, "B must be in 1..4");
		return {{ShDirection(dirs[0]), ShDirection(dirs[1]), ShDirection(dirs[2]), ShDirection(dirs[3])}};
	}
}

template <int B, bool HAS_H2>
__device__ __forceinline__ void accumulateDynamicSh(const BatchViews<B>& batch, const float mu_t, const float omega_T,
	const uint32_t col_mask, const ShDirectionBatch<B>& sd, const vec3 (&saved_gcol)[B],
	const float* const rest_in, float* const rest_out, vec3 (&dL_ddir)[B], float& bar_mu_t)
{
	float c1[B], s1[B], b1_dot[B];
	float c2[B], s2[B], b2_dot[B];
	(void)c2;
	(void)s2;
	(void)b2_dot;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		b1_dot[v] = 0.0f;
		if constexpr (HAS_H2)
			b2_dot[v] = 0.0f;
		if (!viewVisible(col_mask, v))
			continue;
		sincosf(omega_T * (batch.views[v].timestamp - mu_t), &s1[v], &c1[v]);
		if constexpr (HAS_H2)
		{
			c2[v] = fmaf(2.0f * c1[v], c1[v], -1.0f);
			s2[v] = 2.0f * s1[v] * c1[v];
		}
	}

	const vec3 r15 = fourd::loadVec3(rest_in, 15u);
	vec3 g15(0.0f);
	vec3 r31(0.0f), g31(0.0f);
	(void)r31;
	(void)g31;
	if constexpr (HAS_H2)
		r31 = fourd::loadVec3(rest_in, 31u);
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(col_mask, v))
			continue;
		const vec3 gc = saved_gcol[v];
		g15 += (SH_C0 * c1[v]) * gc;
		b1_dot[v] = fmaf(SH_C0, dot(r15, gc), b1_dot[v]);
		if constexpr (HAS_H2)
		{
			g31 += (SH_C0 * c2[v]) * gc;
			b2_dot[v] = fmaf(SH_C0, dot(r31, gc), b2_dot[v]);
		}
	}
	fourd::storeVec3(rest_out, 15u, g15);
	if constexpr (HAS_H2)
		fourd::storeVec3(rest_out, 31u, g31);

	forEachRestCoefficient(3, [&](const int k) {
		const vec3 rk = fourd::loadVec3(rest_in, (size_t)k);
		const vec3 r1k = fourd::loadVec3(rest_in, (size_t)(16 + k));
		vec3 r2k(0.0f);
		(void)r2k;
		if constexpr (HAS_H2)
			r2k = fourd::loadVec3(rest_in, (size_t)(32 + k));
		vec3 gk(0.0f), g1k(0.0f), g2k(0.0f);
		(void)g2k;
		#pragma unroll
		for (int v = 0; v < B; ++v)
		{
			if (!viewVisible(col_mask, v))
				continue;
			const float yk = shRestBasis<false>(k, sd.v[v]);
			const vec3 dyk = shRestBasis<true>(k, sd.v[v]);
			const vec3 gc = saved_gcol[v];
			gk += yk * gc;
			g1k += (c1[v] * yk) * gc;
			const float d1 = dot(r1k, gc);
			float coeff_dot = fmaf(c1[v], d1, dot(rk, gc));
			b1_dot[v] = fmaf(yk, d1, b1_dot[v]);
			if constexpr (HAS_H2)
			{
				g2k += (c2[v] * yk) * gc;
				const float d2 = dot(r2k, gc);
				coeff_dot = fmaf(c2[v], d2, coeff_dot);
				b2_dot[v] = fmaf(yk, d2, b2_dot[v]);
			}
			dL_ddir[v] += dyk * coeff_dot;
		}
		fourd::storeVec3(rest_out, (size_t)k, gk);
		fourd::storeVec3(rest_out, (size_t)(16 + k), g1k);
		if constexpr (HAS_H2)
			fourd::storeVec3(rest_out, (size_t)(32 + k), g2k);
	});

	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(col_mask, v))
			continue;
		bar_mu_t = fmaf(omega_T * s1[v], b1_dot[v], bar_mu_t);
		if constexpr (HAS_H2)
			bar_mu_t = fmaf((2.0f * omega_T) * s2[v], b2_dot[v], bar_mu_t);
	}
}

// Symmetric 3x3 matrix stored as its six independent entries.
struct Sym3
{
	float xx, xy, xz, yy, yz, zz;
};

__device__ __forceinline__ Sym3 zeroSym3()
{
	return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

__device__ __forceinline__ void addRank1(Sym3& m, const float scale, const vec3 v)
{
	m.xx = fmaf(scale, v.x * v.x, m.xx);
	m.xy = fmaf(scale, v.x * v.y, m.xy);
	m.xz = fmaf(scale, v.x * v.z, m.xz);
	m.yy = fmaf(scale, v.y * v.y, m.yy);
	m.yz = fmaf(scale, v.y * v.z, m.yz);
	m.zz = fmaf(scale, v.z * v.z, m.zz);
}

// Accumulates Y^T Z where Z = M Y for symmetric 2x2 M, so Y^T Z is already symmetric.
__device__ __forceinline__ void addSymmetricQuadratic(Sym3& m, const vec3 y0, const vec3 y1,
	const vec3 z0, const vec3 z1)
{
	m.xx = fmaf(y0.x, z0.x, fmaf(y1.x, z1.x, m.xx));
	m.yy = fmaf(y0.y, z0.y, fmaf(y1.y, z1.y, m.yy));
	m.zz = fmaf(y0.z, z0.z, fmaf(y1.z, z1.z, m.zz));
	m.xy = fmaf(y0.x, z0.y, fmaf(y1.x, z1.y, m.xy));
	m.xz = fmaf(y0.x, z0.z, fmaf(y1.x, z1.z, m.xz));
	m.yz = fmaf(y0.y, z0.z, fmaf(y1.y, z1.z, m.yz));
}

__device__ __forceinline__ vec3 mulSym3(const Sym3& m, const vec3 v)
{
	return vec3(
		fmaf(m.xx, v.x, fmaf(m.xy, v.y, m.xz * v.z)),
		fmaf(m.xy, v.x, fmaf(m.yy, v.y, m.yz * v.z)),
		fmaf(m.xz, v.x, fmaf(m.yz, v.y, m.zz * v.z)));
}

// 2D Mip backward via eigendecomposition of k F F^T = I - F S_0 F^T: avoids both S_0^-1 blowup and needle cancellation.
template <bool HAS_F>
__device__ __forceinline__ void addMip2DBackward(const fourd::Gaussian4D<true>& g,
	const fourd::ViewProjection<true, true>& pr,
	const float k, const float s, const float w, const float t,
	const vec3 Y0_0, const vec3 Y0_1, const vec3 Yf_0, const vec3 Yf_1,
	const vec3 d_z, const vec3 Z_cam, const float vr_0, const float vr_1,
	const float dL_dop, const float alpha_raw, const float m, const float gamma2,
	Sym3& P_W, float& radial, float& bar_J0_Z, float& bar_J1_Z, float& cross_zc)
{
	constexpr int N = HAS_F ? 6 : 3;
	const float a_ff = fmaf(s, s, w * w);
	const float b_ff = w * t;
	const float c_ff = t * t;
	const float dac = a_ff - c_ff;
	const float disc = fourd::safeNorm<2, false>({dac, 2.0f * b_ff});
	const float eta1 = 0.5f * ((a_ff + c_ff) + disc);
	const float eta2 = 1.0f / (pr.det_S * eta1);
	const float nu1 = k * eta1;
	const float nu2 = k * eta2;

	float v1x, v1y;
	if (a_ff >= c_ff)
	{
		v1x = 0.5f * (dac + disc);
		v1y = b_ff;
	}
	else
	{
		v1x = b_ff;
		v1y = 0.5f * (-dac + disc);
	}
	const float n_v1 = fourd::safeNorm<2, false>({v1x, v1y});
	const float q1x = n_v1 > 0.0f ? v1x / n_v1 : 1.0f;
	const float q1y = n_v1 > 0.0f ? v1y / n_v1 : 0.0f;
	const float q2x = -q1y, q2y = q1x;

	// ||F^T q1|| = sqrt(eta1) >= ||F||_F / sqrt(2), so e2_hat never cancels.
	const float ft_x = s * q1x;
	const float ft_y = fmaf(w, q1x, t * q1y);
	const float n_ft = fourd::safeNorm<2, false>({ft_x, ft_y});
	const float e2x = n_ft > 0.0f ? ft_x / n_ft : 1.0f;
	const float e2y = n_ft > 0.0f ? ft_y / n_ft : 0.0f;

	vec3 P0_0 = fourd::cross(pr.u1, pr.r0);
	vec3 P0_1 = fourd::cross(pr.r0, pr.u0);

	float U_ext[2][N];
	float Y_ext[2][N];
	float P_ext[2][N];
	float d_ext[N];

	if constexpr (HAS_F)
	{
		const vec3 fJ0 = g.f * pr.J0;
		const vec3 fJ1 = g.f * pr.J1;
		#pragma unroll
		for (int a = 0; a < 3; ++a)
		{
			P0_0[a] += fmaf(pr.R_ab[a][0], fJ1.x, fmaf(pr.R_ab[a][1], fJ1.y, pr.R_ab[a][2] * fJ1.z));
			P0_1[a] -= fmaf(pr.R_ab[a][0], fJ0.x, fmaf(pr.R_ab[a][1], fJ0.y, pr.R_ab[a][2] * fJ0.z));
		}
		vec3 Pf_0 = fourd::cross(fJ1, pr.rJ);
		vec3 Pf_1 = fourd::cross(pr.rJ, fJ0);
		#pragma unroll
		for (int b = 0; b < 3; ++b)
		{
			Pf_0[b] -= fmaf(pr.R_ab[0][b], pr.u1.x, fmaf(pr.R_ab[1][b], pr.u1.y, pr.R_ab[2][b] * pr.u1.z));
			Pf_1[b] += fmaf(pr.R_ab[0][b], pr.u0.x, fmaf(pr.R_ab[1][b], pr.u0.y, pr.R_ab[2][b] * pr.u0.z));
		}
		const vec3 fZ = g.f * Z_cam;
		#pragma unroll
		for (int i = 0; i < 3; ++i)
		{
			U_ext[0][3 + i] = fJ0[i];
			U_ext[1][3 + i] = fJ1[i];
			Y_ext[0][3 + i] = Yf_0[i];
			Y_ext[1][3 + i] = Yf_1[i];
			P_ext[0][3 + i] = Pf_0[i];
			P_ext[1][3 + i] = Pf_1[i];
			d_ext[3 + i] = fZ[i];
		}
	}
	else
	{
		(void)Yf_0;
		(void)Yf_1;
		(void)Z_cam;
	}

	#pragma unroll
	for (int i = 0; i < 3; ++i)
	{
		U_ext[0][i] = pr.u0[i];
		U_ext[1][i] = pr.u1[i];
		Y_ext[0][i] = Y0_0[i];
		Y_ext[1][i] = Y0_1[i];
		P_ext[0][i] = P0_0[i];
		P_ext[1][i] = P0_1[i];
		d_ext[i] = d_z[i];
	}

	float p2_raw[N], p2_hat[N];
	#pragma unroll
	for (int i = 0; i < N; ++i)
		p2_raw[i] = fmaf(q2x, Y_ext[0][i], q2y * Y_ext[1][i]);
	fourd::safeNorm<N>(p2_raw, p2_hat);

	// ||P_ext^T e2_hat|| = sqrt(lambda_1), picking out the small singular direction without cancelling.
	float vp1[N], p1_tmp[N], p1_orth[N], p1_hat[N];
	#pragma unroll
	for (int i = 0; i < N; ++i)
		vp1[i] = fmaf(e2x, P_ext[0][i], e2y * P_ext[1][i]);
	const float sqrt_lam1 = fourd::safeNorm<N>(vp1, p1_tmp);
	float p12 = 0.0f;
	#pragma unroll
	for (int i = 0; i < N; ++i)
		p12 = fmaf(p1_tmp[i], p2_hat[i], p12);
	#pragma unroll
	for (int i = 0; i < N; ++i)
		p1_orth[i] = fmaf(-p12, p2_hat[i], p1_tmp[i]);
	fourd::safeNorm<N>(p1_orth, p1_hat);

	float e1x = -e2y, e1y = e2x;
	float u0_p2 = 0.0f, u1_p2 = 0.0f;
	#pragma unroll
	for (int i = 0; i < N; ++i)
	{
		u0_p2 = fmaf(U_ext[0][i], p2_hat[i], u0_p2);
		u1_p2 = fmaf(U_ext[1][i], p2_hat[i], u1_p2);
	}
	if (fmaf(e1x, u0_p2, e1y * u1_p2) < 0.0f)
	{
		e1x = -e1x;
		e1y = -e1y;
	}
	const float sqrt_lam2 = sqrt_lam1 > 0.0f ? pr.s_S0 / sqrt_lam1 : 0.0f;

	addRank1(P_W, gamma2 * nu1, vec3(p1_hat[0], p1_hat[1], p1_hat[2]));
	addRank1(P_W, gamma2 * nu2, vec3(p2_hat[0], p2_hat[1], p2_hat[2]));
	radial = fmaf(gamma2 * k, a_ff + c_ff, radial);

	float p1_d = 0.0f, p2_d = 0.0f;
	#pragma unroll
	for (int i = 0; i < N; ++i)
	{
		p1_d = fmaf(p1_hat[i], d_ext[i], p1_d);
		p2_d = fmaf(p2_hat[i], d_ext[i], p2_d);
	}
	const float scale_mip = (dL_dop * (alpha_raw * m * g.g3)) * pr.inv_sqrt_det_S;
	const float w1_mip = scale_mip * (nu1 * sqrt_lam1 * p1_d);
	const float w2_mip = scale_mip * (nu2 * sqrt_lam2 * p2_d);
	const float dJ0 = fmaf(w1_mip, e2x, w2_mip * e1x);
	const float dJ1 = fmaf(w1_mip, e2y, w2_mip * e1y);
	bar_J0_Z += dJ0;
	bar_J1_Z += dJ1;
	cross_zc = fmaf(vr_0, dJ0, fmaf(vr_1, dJ1, cross_zc));
}

// 3D smoothing backward (once per Gaussian): P_W += Gamma3 * (W_hat^T W_hat + I_3)^-1 via Cauchy-Binet adjugate.
__device__ __forceinline__ void addSmooth3DBackward(Sym3& P_W, const fourd::TimeSlicePrep& ts,
	const fourd::Gaussian4D<true>& g, const float gamma3_sum)
{
	if (gamma3_sum == 0.0f || !(ts.tau > 0.0f))
		return;
	const float inv_f = 1.0f / g.f;
	const vec3 wh0 = g.W[0] * inv_f, wh1 = g.W[1] * inv_f, wh2 = g.W[2] * inv_f;
	const vec3 c0 = fourd::cross(wh1, wh2), c1 = fourd::cross(wh2, wh0), c2 = fourd::cross(wh0, wh1);
	const float norm_W = fourd::safeNorm<9, false>({wh0.x, wh0.y, wh0.z, wh1.x, wh1.y, wh1.z, wh2.x, wh2.y, wh2.z});
	const float norm_C = fourd::safeNorm<9, false>({c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z});
	const float s_m = fourd::select4(ts.s, ts.m);
	float s_k0, s_k1, s_k2;
	fourd::selectNonPivot3(ts.s, ts.m, s_k0, s_k1, s_k2);
	const float det_Wh = (s_m / ts.tau) * ((s_k0 * inv_f) * (s_k1 * inv_f) * (s_k2 * inv_f));
	if (!isfinite(det_Wh))
		return;

	const float M_scale = fmaxf(1.0f, fmaxf(norm_W, fmaxf(norm_C, fabsf(det_Wh))));
	const float inv_M = 1.0f / M_scale;
	const float inv_M2 = inv_M * inv_M;

	const vec3 w0 = wh0 * inv_M, w1 = wh1 * inv_M, w2 = wh2 * inv_M;
	const vec3 k0 = c0 * inv_M, k1 = c1 * inv_M, k2 = c2 * inv_M;

	const float A_xx = dot(w0, w0), A_yy = dot(w1, w1), A_zz = dot(w2, w2);
	const float A_xy = dot(w0, w1), A_xz = dot(w0, w2), A_yz = dot(w1, w2);

	const float dw_s = det_Wh * inv_M, nc_s = norm_C * inv_M, nw_s = norm_W * inv_M;
	const float den_s = fmaf(dw_s, dw_s, fmaf(nc_s, nc_s, fmaf(nw_s, nw_s, inv_M2)));
	if (!(den_s > 0.0f))
		return;
	const float factor = gamma3_sum / den_s;

	P_W.xx = fmaf(factor, dot(k0, k0) + (A_yy + A_zz) + inv_M2, P_W.xx);
	P_W.yy = fmaf(factor, dot(k1, k1) + (A_xx + A_zz) + inv_M2, P_W.yy);
	P_W.zz = fmaf(factor, dot(k2, k2) + (A_xx + A_yy) + inv_M2, P_W.zz);
	P_W.xy = fmaf(factor, dot(k0, k1) - A_xy, P_W.xy);
	P_W.xz = fmaf(factor, dot(k0, k2) - A_xz, P_W.xz);
	P_W.yz = fmaf(factor, dot(k1, k2) - A_yz, P_W.yz);
}

template <int B, bool FILTERS>
__global__ void __launch_bounds__(kBackward4DThreads) backward4DCUDA(
	const __grid_constant__ BatchViews<B> batch, const __grid_constant__ Scene4D scene,
	const float omega_T, const uint32_t* __restrict__ visibility_filter_bits,
	const uint32_t* __restrict__ clamped_bits, const float* __restrict__ projected_grads,
	const Gradients4D gradients, uint32_t* __restrict__ fault_word)
{
	const int idx = (int)cg::this_grid().thread_rank();
	const int P = scene.P;
	if (idx >= P)
		return;

	const int words = visibilityWords(P);
	uint32_t visible_mask = 0u;
	#pragma unroll
	for (int v = 0; v < B; ++v)
		if (gaussianVisible(visibility_filter_bits + (size_t)v * (size_t)words, idx))
			visible_mask |= 1u << v;

	if (visible_mask == 0u)
	{
		const int row_begin = scene.row_ptr[idx];
		const int owned_rows = scene.row_ptr[idx + 1] - row_begin;
		float* const rest_out = gradients.rest + (size_t)row_begin * 3;
		fourd::storeVec3(gradients.means3D, (size_t)idx, vec3(0.0f));
		gradients.ts[idx] = 0.0f;
		fourd::storeVec3(gradients.scales, (size_t)idx, vec3(0.0f));
		gradients.scales_t[idx] = 0.0f;
		gradients.rotations[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		gradients.rotations_r[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		gradients.opacities[idx] = 0.0f;
		fourd::storeVec3(gradients.dc, (size_t)idx, vec3(0.0f));
		for (int r = 0; r < owned_rows; ++r)
			fourd::storeVec3(rest_out, (size_t)r, vec3(0.0f));
		gradients.screen_norm[idx] = 0.0f;
		gradients.views[idx] = 0;
		gradients.radii[idx] = 0;
		return;
	}

	const fourd::TimeSlicePrep ts = fourd::prepareTimeSlice(scene, idx);
	const fourd::Gaussian4D<FILTERS> g = fourd::buildGaussian4D<FILTERS>(
		ts, FILTERS && scene.smoothing != nullptr ? scene.smoothing[idx] : 0.0f);
	const bool normal_tau = ts.tau >= fourd::kNormalFloatMin;
	const float inv_tau = normal_tau ? 1.0f / ts.tau : 0.0f;

	const vec3 mu = fourd::loadVec3(scene.means3D, (size_t)idx);
	const float mu_t = scene.ts[idx];
	const float alpha_raw = fourd::sigmoidf(scene.opacities[idx]);

	const SplatGrad* const splat_grads = reinterpret_cast<const SplatGrad*>(projected_grads);
	const float* const opacity_grads = projected_grads + projected_grads::opacityOffset(B, P);
	const size_t clamp_plane = (size_t)B * (size_t)words;
	const uint32_t word_idx = (uint32_t)(idx >> 5);
	const uint32_t bit = 1u << (idx & 31);

	vec3 bar_mu(0.0f);
	vec3 bar_v0(0.0f);
	float bar_delta_sum = 0.0f;
	float M2_sum = 0.0f;
	Sym3 P_W = zeroSym3();
	float gamma3_sum = 0.0f;
	(void)gamma3_sum;
	float bar_op_sum = 0.0f;
	vec3 g_col_sum(0.0f);
	float screen_norm = 0.0f;
	float max_lam = 0.0f;
	bool any_geom = false;
	uint32_t col_mask = 0u;
	vec3 saved_gcol[B];

	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(visible_mask, v))
			continue;
		const size_t splat = (size_t)v * (size_t)P + (size_t)idx;
		const SplatGrad sg = splat_grads[splat];
		const float dL_dop = opacity_grads[splat];
		const bool grad_finite = isfinite(sg.dL_dmean2D.x) && isfinite(sg.dL_dmean2D.y)
			&& isfinite(sg.shape.x) && isfinite(sg.shape.y) && isfinite(sg.shape.z)
			&& isfinite(sg.dL_dcolors.x) && isfinite(sg.dL_dcolors.y) && isfinite(sg.dL_dcolors.z)
			&& isfinite(dL_dop);
		if (!grad_finite)
			reportFault(fault_word, kFaultGradientRange);

		// backward.cu already scales dL_dmean2D by W/2 and H/2 into NDC units.
		const bool has_mean2d = sg.dL_dmean2D.x != 0.0f || sg.dL_dmean2D.y != 0.0f;
		if (has_mean2d)
			screen_norm += fourd::safeNorm<2, false>({sg.dL_dmean2D.x, sg.dL_dmean2D.y});

		if (sg.dL_dcolors.x != 0.0f || sg.dL_dcolors.y != 0.0f || sg.dL_dcolors.z != 0.0f)
		{
			const uint32_t* const clamp_v = clamped_bits + (size_t)v * (size_t)words + word_idx;
			const vec3 g_col(
				(clamp_v[0] & bit) ? 0.0f : sg.dL_dcolors.x,
				(clamp_v[clamp_plane] & bit) ? 0.0f : sg.dL_dcolors.y,
				(clamp_v[2 * clamp_plane] & bit) ? 0.0f : sg.dL_dcolors.z);
			if (g_col.x != 0.0f || g_col.y != 0.0f || g_col.z != 0.0f)
			{
				g_col_sum += g_col;
				saved_gcol[v] = g_col;
				col_mask |= 1u << v;
			}
		}

		const View4D view = fourd::loadView(batch.views[v]);
		const float d = view.timestamp - mu_t;
		const float delta = normal_tau ? d * inv_tau : (ts.tau > 0.0f ? d / ts.tau : 0.0f);
		const vec3 p = mu + delta * g.v0;

		fourd::ViewProjection<FILTERS, true> pr;
		if (!fourd::projectToView<FILTERS, true>(g, p, view, scene.mip_variance, pr))
			continue;

		const float lam_max = 0.5f
			* ((pr.S_xx + pr.S_yy) + fourd::safeNorm<2, false>({pr.S_xx - pr.S_yy, 2.0f * pr.S_xy}));
		max_lam = fmaxf(max_lam, lam_max);

		const bool has_shape_op = sg.shape.x != 0.0f || sg.shape.y != 0.0f || sg.shape.z != 0.0f || dL_dop != 0.0f;
		if (!has_mean2d && !has_shape_op)
			continue;
		any_geom = true;

		const float m = expf(-0.5f * delta * delta);
		float dm;
		if constexpr (FILTERS)
		{
			const float factor = g.g3 * pr.g2;
			dm = dL_dop * (m * factor);
			if (g.f > 0.0f)
				gamma3_sum = fmaf(alpha_raw, dm, gamma3_sum);
		}
		else
			dm = dL_dop * m;
		bar_op_sum += dm;

		const float t = rsqrtf(pr.S_yy);
		float inv_sqrt_det;
		if constexpr (FILTERS)
			inv_sqrt_det = scene.mip_variance >= 0.0f ? pr.inv_sqrt_det_S : rsqrtf(pr.det_S);
		else
			inv_sqrt_det = rsqrtf(pr.det_S);
		const float inv_syy_det = t * inv_sqrt_det;
		const float s = pr.S_yy * inv_syy_det;
		const float w = -pr.S_xy * inv_syy_det;

		const float k_eff = fourd::effectiveFilterVariance<FILTERS>(pr);

		// Cancellation-free Y0 = F U0 (and Yf = F (f J) if 3D smoothing is active).
		vec3 y0_num = fourd::cross(pr.u1, pr.m0) + k_eff * pr.u0;
		if constexpr (FILTERS)
		{
			if (g.f > 0.0f)
			{
				#pragma unroll
				for (int a = 0; a < 3; ++a)
					y0_num[a] = fmaf(g.f,
						fmaf(pr.m_ab[a][0], pr.J1.x, fmaf(pr.m_ab[a][1], pr.J1.y, pr.m_ab[a][2] * pr.J1.z)),
						y0_num[a]);
			}
		}
		const vec3 Y0_0 = y0_num * inv_syy_det;
		const vec3 Y0_1 = pr.u1 * t;

		vec3 Yf_0(0.0f), Yf_1(0.0f);
		(void)Yf_0;
		(void)Yf_1;
		if constexpr (FILTERS)
		{
			if (g.f > 0.0f)
			{
				const vec3 fJ0 = g.f * pr.J0;
				const vec3 fJ1 = g.f * pr.J1;
				vec3 yf_num = fourd::cross(fJ1, pr.mJ) + k_eff * fJ0;
				#pragma unroll
				for (int b = 0; b < 3; ++b)
					yf_num[b] -= fmaf(pr.m_ab[0][b], pr.u1.x, fmaf(pr.m_ab[1][b], pr.u1.y, pr.m_ab[2][b] * pr.u1.z));
				Yf_0 = yf_num * inv_syy_det;
				Yf_1 = fJ1 * t;
			}
		}

		const float M_xx = sg.shape.x, M_xy = sg.shape.y, M_yy = sg.shape.z;
		const vec3 Z0_0 = M_xx * Y0_0 + M_xy * Y0_1;
		const vec3 Z0_1 = M_xy * Y0_0 + M_yy * Y0_1;
		addSymmetricQuadratic(P_W, Y0_0, Y0_1, Z0_0, Z0_1);

		float radial = dot(Y0_0, Z0_0) + dot(Y0_1, Z0_1);
		if constexpr (FILTERS)
		{
			if (g.f > 0.0f)
			{
				const vec3 Zf_0 = M_xx * Yf_0 + M_xy * Yf_1;
				const vec3 Zf_1 = M_xy * Yf_0 + M_yy * Yf_1;
				radial += dot(Yf_0, Zf_0) + dot(Yf_1, Zf_1);
			}
		}

		const vec3 X_cam = fourd::rowXyz(view.view[0]);
		const vec3 Y_cam = fourd::rowXyz(view.view[1]);
		const vec3 Z_cam = fourd::rowXyz(view.view[2]);
		const vec3 d_z(dot(Z_cam, g.W[0]), dot(Z_cam, g.W[1]), dot(Z_cam, g.W[2]));
		float hz_0 = dot(Y0_0, d_z);
		float hz_1 = dot(Y0_1, d_z);
		if constexpr (FILTERS)
		{
			if (g.f > 0.0f)
			{
				const vec3 fZ = g.f * Z_cam;
				hz_0 += dot(Yf_0, fZ);
				hz_1 += dot(Yf_1, fZ);
			}
		}
		const float Mhz_0 = fmaf(M_xx, hz_0, M_xy * hz_1);
		const float Mhz_1 = fmaf(M_xy, hz_0, M_yy * hz_1);
		float bar_J0_Z = s * Mhz_0;
		float bar_J1_Z = fmaf(w, Mhz_0, t * Mhz_1);

		const float vr_0 = pr.cx ? view.focal_x * pr.rx : 0.0f;
		const float vr_1 = pr.cy ? view.focal_y * pr.ry : 0.0f;
		float Fvr_num = k_eff * vr_0;
		#pragma unroll
		for (int a = 0; a < 3; ++a)
			Fvr_num = fmaf(pr.u1[a], fourd::det2(vr_0, vr_1, pr.u0[a], pr.u1[a]), Fvr_num);
		if constexpr (FILTERS)
		{
			if (g.f > 0.0f)
			{
				const float f2 = g.f * g.f;
				float f_sum = 0.0f;
				#pragma unroll
				for (int b = 0; b < 3; ++b)
					f_sum = fmaf(pr.J1[b], fourd::det2(vr_0, vr_1, pr.J0[b], pr.J1[b]), f_sum);
				Fvr_num = fmaf(f2, f_sum, Fvr_num);
			}
		}
		float cross_zc = fmaf(Fvr_num * inv_syy_det, Mhz_0, (t * vr_1) * Mhz_1);

		if constexpr (FILTERS)
		{
			if (scene.mip_variance > 0.0f)
			{
				const float gamma2 = alpha_raw * dm;
				if (g.f > 0.0f)
					addMip2DBackward<true>(g, pr, scene.mip_variance, s, w, t, Y0_0, Y0_1, Yf_0, Yf_1,
						d_z, Z_cam, vr_0, vr_1, dL_dop, alpha_raw, m, gamma2,
						P_W, radial, bar_J0_Z, bar_J1_Z, cross_zc);
				else
					addMip2DBackward<false>(g, pr, scene.mip_variance, s, w, t, Y0_0, Y0_1, Yf_0, Yf_1,
						d_z, Z_cam, vr_0, vr_1, dL_dop, alpha_raw, m, gamma2,
						P_W, radial, bar_J0_Z, bar_J1_Z, cross_zc);
			}
		}

		const float inv_z2 = pr.inv_z * pr.inv_z;
		const float bar_xc_J = pr.cx ? -view.focal_x * inv_z2 * bar_J0_Z : 0.0f;
		const float bar_yc_J = pr.cy ? -view.focal_y * inv_z2 * bar_J1_Z : 0.0f;
		const float bar_zc_J = fmaf(-pr.inv_z, radial, inv_z2 * cross_zc);
		const vec3 bar_p_J = bar_xc_J * X_cam + bar_yc_J * Y_cam + bar_zc_J * Z_cam;

		const float gx_ndc = sg.dL_dmean2D.x, gy_ndc = sg.dL_dmean2D.y;
		const float bar_hx = gx_ndc * pr.inv_hw;
		const float bar_hy = gy_ndc * pr.inv_hw;
		const float bar_hw = -fmaf(gx_ndc, pr.ndc_x, gy_ndc * pr.ndc_y) * pr.inv_hw;
		const vec3 bar_p_proj = bar_hx * fourd::rowXyz(view.proj[0])
			+ bar_hy * fourd::rowXyz(view.proj[1])
			+ bar_hw * fourd::rowXyz(view.proj[2]);

		const vec3 bar_p = bar_p_J + bar_p_proj;
		bar_mu += bar_p;
		bar_v0 += delta * bar_p;

		const float dmd = dm * delta;
		bar_delta_sum += fmaf(-alpha_raw, dmd, dot(bar_p, g.v0));
		M2_sum = fmaf(dmd, delta, M2_sum);
	}

	float bar_op = 0.0f;
	float bar_mu_t = 0.0f;
	if (any_geom)
	{
		bar_op = (alpha_raw * (1.0f - alpha_raw)) * bar_op_sum;
		M2_sum *= alpha_raw;
		if constexpr (FILTERS)
			if (g.f > 0.0f)
				addSmooth3DBackward(P_W, ts, g, gamma3_sum);

		// Reconstruct log-scale and SO(4) quaternion gradients from the symmetric 4x4 matrix G^T barG.
		const float u_m = fourd::select4(ts.u, ts.m);
		float u_k0, u_k1, u_k2;
		fourd::selectNonPivot3(ts.u, ts.m, u_k0, u_k1, u_k2);
		const vec3 u_k(u_k0, u_k1, u_k2);
		const float inv_1p = 1.0f / (1.0f + fabsf(u_m));

		const vec3 a_m = (-g.sign_m) * u_k;
		const vec3 a_0 = vec3(1.0f, 0.0f, 0.0f) - (u_k0 * inv_1p) * u_k;
		const vec3 a_1 = vec3(0.0f, 1.0f, 0.0f) - (u_k1 * inv_1p) * u_k;
		const vec3 a_2 = vec3(0.0f, 0.0f, 1.0f) - (u_k2 * inv_1p) * u_k;
		const vec3 alpha[4] = {
			ts.m == 0 ? a_m : a_0,
			ts.m == 1 ? a_m : (ts.m == 0 ? a_0 : a_1),
			ts.m == 2 ? a_m : (ts.m <= 1 ? a_1 : a_2),
			ts.m == 3 ? a_m : a_2
		};

		float beta[4];
		vec3 q_n[4];
		#pragma unroll
		for (int n = 0; n < 4; ++n)
		{
			const vec3 w_n = alpha[n].x * g.W[0] + alpha[n].y * g.W[1] + alpha[n].z * g.W[2];
			beta[n] = dot(w_n, bar_v0);
			q_n[n] = mulSym3(P_W, alpha[n]);
		}

		const auto gtg = [&](const int a, const int b) {
			return dot(alpha[a], q_n[b]) + ts.u[b] * beta[a] + ts.u[a] * beta[b] + M2_sum * (ts.u[a] * ts.u[b]);
		};
		fourd::storeVec3(gradients.scales, (size_t)idx, vec3(gtg(0, 0), gtg(1, 1), gtg(2, 2)));
		gradients.scales_t[idx] = gtg(3, 3);

		const auto omega = [&](const int a, const int b) {
			const float val = gtg(a, b);
			return val == 0.0f ? 0.0f : (2.0f * sinhf(ts.sigma[b] - ts.sigma[a])) * val;
		};
		const float om01 = omega(0, 1), om02 = omega(0, 2), om03 = omega(0, 3);
		const float om12 = omega(1, 2), om13 = omega(1, 3), om23 = omega(2, 3);

		const float wl_x = om03 + om12, wl_y = om13 - om02, wl_z = om23 + om01;
		const float wr_x = om03 - om12, wr_y = om13 + om02, wr_z = om23 - om01;

		const fourd::Quat l = ts.l, r = ts.r;
		// bar_l = (omega_l * l) / |l_raw| and bar_r = -(omega_r * r) / |r_raw|, stored as (w, z, y, x).
		gradients.rotations[idx] = make_float4(
			(-wl_x * l.x - wl_y * l.y - wl_z * l.z) * l.inv_norm,
			(wl_x * l.y - wl_y * l.x + wl_z * l.w) * l.inv_norm,
			(-wl_x * l.z + wl_y * l.w + wl_z * l.x) * l.inv_norm,
			(wl_x * l.w + wl_y * l.z - wl_z * l.y) * l.inv_norm);
		gradients.rotations_r[idx] = make_float4(
			(wr_x * r.x + wr_y * r.y + wr_z * r.z) * r.inv_norm,
			(-wr_x * r.y + wr_y * r.x - wr_z * r.w) * r.inv_norm,
			(wr_x * r.z - wr_y * r.w - wr_z * r.x) * r.inv_norm,
			(-wr_x * r.w - wr_y * r.z + wr_z * r.y) * r.inv_norm);

		bar_mu_t = normal_tau ? -bar_delta_sum * inv_tau : (ts.tau > 0.0f ? -bar_delta_sum / ts.tau : 0.0f);
	}
	else
	{
		fourd::storeVec3(gradients.scales, (size_t)idx, vec3(0.0f));
		gradients.scales_t[idx] = 0.0f;
		gradients.rotations[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		gradients.rotations_r[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
	}

	// SH backward runs after geometry registers are dead and skips scene.rest when all colour gradients are zero.
	fourd::storeVec3(gradients.dc, (size_t)idx, SH_C0 * g_col_sum);

	const int row_begin = scene.row_ptr[idx];
	const int owned_rows = scene.row_ptr[idx + 1] - row_begin;
	float* const rest_out = gradients.rest + (size_t)row_begin * 3;
	const int L = col_mask != 0u ? max(0, min((int)scene.levels[idx], scene.level_cap)) : 0;
	const int n_used = fourd::usedRestRows(L);
	if (L > 0)
	{
		const float* const rest_in = scene.rest + (size_t)row_begin * 3;
		vec3 dirs[B];
		float inv_dir[B];
		vec3 dL_ddir[B];
		#pragma unroll
		for (int v = 0; v < B; ++v)
		{
			dL_ddir[v] = vec3(0.0f);
			if (viewVisible(col_mask, v))
			{
				const ViewSource& src = batch.views[v];
				const vec3 campos(__ldg(src.centre), __ldg(src.centre + src.centre_stride),
					__ldg(src.centre + 2 * src.centre_stride));
				dirs[v] = fourd::safeViewDirection(mu - campos, inv_dir[v]);
			}
			else
			{
				dirs[v] = vec3(0.0f);
				inv_dir[v] = 0.0f;
			}
		}
		const ShDirectionBatch<B> sd = makeShDirections<B>(dirs);

		if (L <= 3)
		{
			forEachRestCoefficient(L, [&](const int k) {
				const vec3 rk = fourd::loadVec3(rest_in, (size_t)k);
				vec3 gk(0.0f);
				#pragma unroll
				for (int v = 0; v < B; ++v)
				{
					if (!viewVisible(col_mask, v))
						continue;
					const vec3 gc = saved_gcol[v];
					gk += shRestBasis<false>(k, sd.v[v]) * gc;
					dL_ddir[v] += shRestBasis<true>(k, sd.v[v]) * dot(rk, gc);
				}
				fourd::storeVec3(rest_out, (size_t)k, gk);
			});
		}
		else if (L == 4)
			accumulateDynamicSh<B, false>(batch, mu_t, omega_T, col_mask, sd, saved_gcol, rest_in, rest_out,
				dL_ddir, bar_mu_t);
		else
			accumulateDynamicSh<B, true>(batch, mu_t, omega_T, col_mask, sd, saved_gcol, rest_in, rest_out,
				dL_ddir, bar_mu_t);

		#pragma unroll
		for (int v = 0; v < B; ++v)
			if (viewVisible(col_mask, v))
				bar_mu += dnormvdv(vec3(sd.v[v].x, sd.v[v].y, sd.v[v].z), dL_ddir[v], inv_dir[v]);
	}
	for (int r = n_used; r < owned_rows; ++r)
		fourd::storeVec3(rest_out, (size_t)r, vec3(0.0f));

	fourd::storeVec3(gradients.means3D, (size_t)idx, bar_mu);
	gradients.ts[idx] = bar_mu_t;
	gradients.opacities[idx] = bar_op;
	gradients.screen_norm[idx] = screen_norm;
	gradients.views[idx] = __popc(visible_mask);
	gradients.radii[idx] = (int)fminf(ceilf(3.0f * sqrtf(max_lam)), 2147483520.0f);
}

}

void BACKWARD::backward4D(const CudaRasterizer::Rasterizer::Cameras& cams,
	const CudaRasterizer::Rasterizer::GaussianInputs& scene,
	const uint32_t* visibility_filter_bits, const uint32_t* clamped_bits, const float* projected_grads,
	const Gradients4D& gradients, cudaStream_t stream)
{
	uint32_t* const fault_word = CudaRasterizer::faultWord();
	const bool filters = scene.smoothing != nullptr || scene.mip_variance >= 0.0f;
	const float omega_T = scene.level_cap >= 4 ? fourd::kTwoPi / scene.time_duration : 0.0f;
	dispatchBatch<1>(cams.B, [&](auto b) {
		constexpr int NB = decltype(b)::value;
		BatchViews<NB> views{};
		for (int v = 0; v < NB; ++v)
			views.views[v] = cams.views[v];
		const auto kernel = filters ? backward4DCUDA<NB, true> : backward4DCUDA<NB, false>;
		launch_graph::launchKernel(stream, kernel, dim3(blocksFor(scene.P, kBackward4DThreads)),
			dim3(kBackward4DThreads), 0u, views, scene, omega_T, visibility_filter_bits, clamped_bits,
			projected_grads, gradients, fault_word);
	});
}
