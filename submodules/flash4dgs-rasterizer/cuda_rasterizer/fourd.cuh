/*
 * 4D (RT-4DGS) device functions for the FastGS rasterizer.
 *
 * Ported from fudan-zvg/4d-gaussian-splatting (commit 63725f2)
 * cuda_rasterizer/{forward,backward}.cu with three deliberate changes:
 *
 *  1) dRGBdt accumulation: upstream OVERWRITES the k=1 temporal-band
 *     contribution when the k=2 band is active ("dRGBdt = ..." instead of
 *     "+="); here every band accumulates.
 *  2) d(cos(2*pi*k*dir_t/T))/d(ts) carries the minus sign upstream drops
 *     (dir_t = ts - timestamp, so the derivative is -sin(u) * 2*pi*k/T).
 *  3) The SH view direction uses the CANONICAL mean in both passes.
 *     Upstream evaluates forward SH at the canonical position but
 *     backpropagates as if it had used the time-shifted one. Hence the
 *     direction gradient is added to dL_dmeans only AFTER the conditional
 *     backward has read the drift gradient (preprocessCUDA order).
 *
 * The temporal appearance basis matches utils/sh_utils.eval_shfs_4d:
 * rest rows are [k=0: 15 angular][k=1: 16][k=2: 16] with the DC channel
 * held separately (FastGS dc/shs split); block k is weighted by
 * cos(2*pi*k*(t_i - t)/T).
 *
 * No prefilter_var support: the D-NeRF protocol never enables it.
 */

#pragma once

#include "auxiliary.h"

#define FOURD_MARGINAL_CUTOFF 0.05f
#define FOURD_PI 3.14159265358979323846f

// ---------------------------------------------------------------------------
// Conditional 4D covariance: slice the 4D ellipsoid at time `timestamp`.
// Writes the conditioned 3D covariance, shifts p_orig by the conditional
// mean drift, and multiplies the temporal marginal into `opacity`.
// Returns false when the Gaussian is negligible at this timestamp.
// ---------------------------------------------------------------------------
__device__ inline bool fourd_conditional_forward(
	const glm::vec3 scale, const float scale_t, const float mod,
	const glm::vec4 rot, const glm::vec4 rot_r,
	const float t_mean, const float timestamp,
	float* cov3D, float3& p_orig, float& opacity)
{
	const float dt = timestamp - t_mean;
	glm::mat4 S = glm::mat4(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;
	S[3][3] = mod * scale_t;

	const float a = rot.x, b = rot.y, c = rot.z, d = rot.w;
	const float p = rot_r.x, q = rot_r.y, r = rot_r.z, s = rot_r.w;

	// glm is column-major; these reproduce upstream's isoclinic pair.
	glm::mat4 M_l = glm::mat4(
		 a,  b, -c,  d,
		-b,  a,  d,  c,
		 c, -d,  a,  b,
		-d, -c, -b,  a);
	glm::mat4 M_r = glm::mat4(
		 p,  q, -r, -s,
		-q,  p,  s, -r,
		 r, -s,  p, -q,
		 s,  r,  q,  p);

	glm::mat4 R = M_r * M_l;
	glm::mat4 M = S * R;
	glm::mat4 Sigma = glm::transpose(M) * M;

	const float cov_t = Sigma[3][3];
	const float marginal_t = __expf(-0.5f * dt * dt / cov_t);
	if (!(marginal_t > FOURD_MARGINAL_CUTOFF))
		return false;
	opacity *= marginal_t;

	glm::mat3 cov11 = glm::mat3(Sigma);
	glm::vec3 cov12 = glm::vec3(Sigma[0][3], Sigma[1][3], Sigma[2][3]);
	glm::mat3 cond = cov11 - glm::outerProduct(cov12, cov12) / cov_t;

	cov3D[0] = cond[0][0];
	cov3D[1] = cond[0][1];
	cov3D[2] = cond[0][2];
	cov3D[3] = cond[1][1];
	cov3D[4] = cond[1][2];
	cov3D[5] = cond[2][2];

	glm::vec3 delta_mean = cov12 / cov_t * dt;
	p_orig.x += delta_mean.x;
	p_orig.y += delta_mean.y;
	p_orig.z += delta_mean.z;
	return true;
}

// ---------------------------------------------------------------------------
// fourd_conditional_forward in two halves, for the inference path. The 4D
// covariance does not depend on the frame: its conditioned 3D block, the
// drift direction cov12 / cov_t and the temporal variance are computed once
// per model (fourd_static_forward), and a frame only applies its timestamp
// (fourd_conditional_forward_baked). Each value is produced by the
// expression fourd_conditional_forward uses for it, so the two routes agree
// to the bit; keep the three functions in step.
// ---------------------------------------------------------------------------
__device__ inline void fourd_static_forward(
	const glm::vec3 scale, const float scale_t, const float mod,
	const glm::vec4 rot, const glm::vec4 rot_r,
	float* cov3D, float* drift, float& cov_t_out)
{
	glm::mat4 S = glm::mat4(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;
	S[3][3] = mod * scale_t;

	const float a = rot.x, b = rot.y, c = rot.z, d = rot.w;
	const float p = rot_r.x, q = rot_r.y, r = rot_r.z, s = rot_r.w;

	glm::mat4 M_l = glm::mat4(
		 a,  b, -c,  d,
		-b,  a,  d,  c,
		 c, -d,  a,  b,
		-d, -c, -b,  a);
	glm::mat4 M_r = glm::mat4(
		 p,  q, -r, -s,
		-q,  p,  s, -r,
		 r, -s,  p, -q,
		 s,  r,  q,  p);

	glm::mat4 R = M_r * M_l;
	glm::mat4 M = S * R;
	glm::mat4 Sigma = glm::transpose(M) * M;

	const float cov_t = Sigma[3][3];
	glm::mat3 cov11 = glm::mat3(Sigma);
	glm::vec3 cov12 = glm::vec3(Sigma[0][3], Sigma[1][3], Sigma[2][3]);
	glm::mat3 cond = cov11 - glm::outerProduct(cov12, cov12) / cov_t;

	cov3D[0] = cond[0][0];
	cov3D[1] = cond[0][1];
	cov3D[2] = cond[0][2];
	cov3D[3] = cond[1][1];
	cov3D[4] = cond[1][2];
	cov3D[5] = cond[2][2];

	glm::vec3 unit_drift = cov12 / cov_t;
	drift[0] = unit_drift.x;
	drift[1] = unit_drift.y;
	drift[2] = unit_drift.z;
	cov_t_out = cov_t;
}

__device__ inline bool fourd_conditional_forward_baked(
	const float cov_t, const float* drift,
	const float t_mean, const float timestamp,
	float3& p_orig, float& opacity)
{
	const float dt = timestamp - t_mean;
	const float marginal_t = __expf(-0.5f * dt * dt / cov_t);
	if (!(marginal_t > FOURD_MARGINAL_CUTOFF))
		return false;
	opacity *= marginal_t;

	glm::vec3 delta_mean = glm::vec3(drift[0], drift[1], drift[2]) * dt;
	p_orig.x += delta_mean.x;
	p_orig.y += delta_mean.y;
	p_orig.z += delta_mean.z;
	return true;
}

// ---------------------------------------------------------------------------
// Backward of the conditional slice. Consumes dL/dcov3D (conditioned),
// dL/dmean (the drift shares the projected mean's gradient; the caller
// must not have added the canonical-mean SH direction term yet) and the
// render-pass dL/dopacity (w.r.t. opacity * marginal). Emits gradients for
// the raw opacity (in place), scales, scale_t, both rotors, and the
// temporal mean.
// ---------------------------------------------------------------------------
__device__ inline void fourd_conditional_backward(
	int idx,
	const glm::vec3 scale, const float scale_t, const float mod,
	const glm::vec4 rot, const glm::vec4 rot_r,
	const float t_mean, const float timestamp, const float raw_opacity,
	const float* dL_dcov3Ds, const glm::vec3* dL_dmeans,
	float* dL_dopacity, float* dL_dts,
	glm::vec3* dL_dscales, float* dL_dscales_t,
	glm::vec4* dL_drots, glm::vec4* dL_drots_r)
{
	const float dt = timestamp - t_mean;
	glm::mat4 S = glm::mat4(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;
	S[3][3] = mod * scale_t;

	const float a = rot.x, b = rot.y, c = rot.z, d = rot.w;
	const float p = rot_r.x, q = rot_r.y, r = rot_r.z, s = rot_r.w;

	glm::mat4 M_l = glm::mat4(
		 a,  b, -c,  d,
		-b,  a,  d,  c,
		 c, -d,  a,  b,
		-d, -c, -b,  a);
	glm::mat4 M_r = glm::mat4(
		 p,  q, -r, -s,
		-q,  p,  s, -r,
		 r, -s,  p, -q,
		 s,  r,  q,  p);

	glm::mat4 R = M_r * M_l;
	glm::mat4 M = S * R;
	glm::mat4 Sigma = glm::transpose(M) * M;

	const float cov_t = Sigma[3][3];
	const float marginal_t = __expf(-0.5f * dt * dt / cov_t);
	if (!(marginal_t > FOURD_MARGINAL_CUTOFF))
		return;

	glm::vec3 cov12 = glm::vec3(Sigma[3][0], Sigma[3][1], Sigma[3][2]);

	const float* dL_dcov3D = dL_dcov3Ds + 6 * idx;

	// cond = cov11 - cov12 cov12^T / cov_t
	glm::vec3 dL_dcov12 = -glm::vec3(
		dL_dcov3D[0] * cov12[0] + dL_dcov3D[1] * cov12[1] * 0.5f + dL_dcov3D[2] * cov12[2] * 0.5f,
		dL_dcov3D[1] * cov12[0] * 0.5f + dL_dcov3D[3] * cov12[1] + dL_dcov3D[4] * cov12[2] * 0.5f,
		dL_dcov3D[2] * cov12[0] * 0.5f + dL_dcov3D[4] * cov12[1] * 0.5f + dL_dcov3D[5] * cov12[2]
	) * 2.0f / cov_t;

	float dL_dcovt = (
		cov12[0] * cov12[0] * dL_dcov3D[0] + cov12[0] * cov12[1] * dL_dcov3D[1] +
		cov12[0] * cov12[2] * dL_dcov3D[2] + cov12[1] * cov12[1] * dL_dcov3D[3] +
		cov12[1] * cov12[2] * dL_dcov3D[4] + cov12[2] * cov12[2] * dL_dcov3D[5]
	) / (cov_t * cov_t);

	// Opacity chain: render pass produced dL/d(opacity * marginal).
	const float dL_dmarginal_t = dL_dopacity[idx] * raw_opacity;
	dL_dopacity[idx] *= marginal_t;
	const float dmarginalt_dcovt = marginal_t * dt * dt / 2.0f / (cov_t * cov_t);
	// d(marginal)/d(t_mean): dt = timestamp - t_mean, d(dt)/d(t_mean) = -1,
	// d(marginal)/d(dt) = -marginal * dt / cov_t  =>  + marginal * dt / cov_t.
	const float dmarginalt_dt = marginal_t * dt / cov_t;
	dL_dcovt += dmarginalt_dcovt * dL_dmarginal_t;
	float dL_dt = dL_dmarginal_t * dmarginalt_dt;

	// Mean-drift chain: delta_mean = cov12 / cov_t * dt.
	glm::vec3 dL_ddeltamean = dL_dmeans[idx];
	dL_dcov12 += dL_ddeltamean / cov_t * dt;
	const float dL_ddeltamean_dot_cov12 = glm::dot(dL_ddeltamean, cov12);
	dL_dcovt += -dL_ddeltamean_dot_cov12 / (cov_t * cov_t) * dt;
	dL_dt += -dL_ddeltamean_dot_cov12 / cov_t;
	dL_dts[idx] += dL_dt;

	glm::mat4 dL_dSigma = glm::mat4(
		dL_dcov3D[0],        0.5f * dL_dcov3D[1], 0.5f * dL_dcov3D[2], 0.5f * dL_dcov12[0],
		0.5f * dL_dcov3D[1], dL_dcov3D[3],        0.5f * dL_dcov3D[4], 0.5f * dL_dcov12[1],
		0.5f * dL_dcov3D[2], 0.5f * dL_dcov3D[4], dL_dcov3D[5],        0.5f * dL_dcov12[2],
		0.5f * dL_dcov12[0], 0.5f * dL_dcov12[1], 0.5f * dL_dcov12[2], dL_dcovt);

	glm::mat4 dL_dM = 2.0f * M * dL_dSigma;

	glm::mat4 Rt = glm::transpose(R);
	glm::mat4 dL_dMt = glm::transpose(dL_dM);

	// Upstream convention (as in stock 3DGS): the scale gradient omits the
	// `mod` factor; training always runs with scale_modifier = 1.
	dL_dscales[idx].x = glm::dot(Rt[0], dL_dMt[0]);
	dL_dscales[idx].y = glm::dot(Rt[1], dL_dMt[1]);
	dL_dscales[idx].z = glm::dot(Rt[2], dL_dMt[2]);
	dL_dscales_t[idx] = glm::dot(Rt[3], dL_dMt[3]);

	dL_dMt[0] *= mod * scale.x;
	dL_dMt[1] *= mod * scale.y;
	dL_dMt[2] *= mod * scale.z;
	dL_dMt[3] *= mod * scale_t;

	glm::mat4 dL_dml_t = dL_dMt * M_r;
	glm::vec4 dL_drot(0.0f);
	dL_drot.x =  dL_dml_t[0][0] + dL_dml_t[1][1] + dL_dml_t[2][2] + dL_dml_t[3][3];
	dL_drot.y = -dL_dml_t[0][1] + dL_dml_t[1][0] - dL_dml_t[2][3] + dL_dml_t[3][2];
	dL_drot.z =  dL_dml_t[0][2] - dL_dml_t[1][3] - dL_dml_t[2][0] + dL_dml_t[3][1];
	dL_drot.w = -dL_dml_t[0][3] - dL_dml_t[1][2] + dL_dml_t[2][1] + dL_dml_t[3][0];

	glm::mat4 dL_dmr_t = M_l * dL_dMt;
	glm::vec4 dL_drot_r(0.0f);
	dL_drot_r.x =  dL_dmr_t[0][0] + dL_dmr_t[1][1] + dL_dmr_t[2][2] + dL_dmr_t[3][3];
	dL_drot_r.y = -dL_dmr_t[0][1] + dL_dmr_t[1][0] + dL_dmr_t[2][3] - dL_dmr_t[3][2];
	dL_drot_r.z =  dL_dmr_t[0][2] + dL_dmr_t[1][3] - dL_dmr_t[2][0] - dL_dmr_t[3][1];
	dL_drot_r.w =  dL_dmr_t[0][3] - dL_dmr_t[1][2] + dL_dmr_t[2][1] - dL_dmr_t[3][0];

	dL_drots[idx] = dL_drot;
	dL_drots_r[idx] = dL_drot_r;
}

// ---------------------------------------------------------------------------
// Shared angular basis (deg <= 3) for the temporal 4DSH blocks. Both passes
// recompute these 16 scalars; the cost is trivial next to global loads.
// ---------------------------------------------------------------------------
__device__ inline void fourd_angular_basis(const glm::vec3 dir, float* B)
{
	const float x = dir.x, y = dir.y, z = dir.z;
	const float xx = x * x, yy = y * y, zz = z * z;
	const float xy = x * y, yz = y * z, xz = x * z;
	B[0] = SH_C0;
	B[1] = -SH_C1 * y;
	B[2] = SH_C1 * z;
	B[3] = -SH_C1 * x;
	B[4] = SH_C2[0] * xy;
	B[5] = SH_C2[1] * yz;
	B[6] = SH_C2[2] * (2.0f * zz - xx - yy);
	B[7] = SH_C2[3] * xz;
	B[8] = SH_C2[4] * (xx - yy);
	B[9] = SH_C3[0] * y * (3.0f * xx - yy);
	B[10] = SH_C3[1] * xy * z;
	B[11] = SH_C3[2] * y * (4.0f * zz - xx - yy);
	B[12] = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
	B[13] = SH_C3[4] * x * (4.0f * zz - xx - yy);
	B[14] = SH_C3[5] * z * (xx - yy);
	B[15] = SH_C3[6] * x * (xx - 3.0f * yy);
}

// d(B_i)/d(x,y,z) for the same 16 basis functions.
__device__ inline void fourd_angular_basis_grad(
	const glm::vec3 dir, glm::vec3* dB)
{
	const float x = dir.x, y = dir.y, z = dir.z;
	const float xx = x * x, yy = y * y, zz = z * z;
	const float xy = x * y, yz = y * z, xz = x * z;
	dB[0] = glm::vec3(0.f);
	dB[1] = glm::vec3(0.f, -SH_C1, 0.f);
	dB[2] = glm::vec3(0.f, 0.f, SH_C1);
	dB[3] = glm::vec3(-SH_C1, 0.f, 0.f);
	dB[4] = glm::vec3(SH_C2[0] * y, SH_C2[0] * x, 0.f);
	dB[5] = glm::vec3(0.f, SH_C2[1] * z, SH_C2[1] * y);
	dB[6] = glm::vec3(-2.f * SH_C2[2] * x, -2.f * SH_C2[2] * y, 4.f * SH_C2[2] * z);
	dB[7] = glm::vec3(SH_C2[3] * z, 0.f, SH_C2[3] * x);
	dB[8] = glm::vec3(2.f * SH_C2[4] * x, -2.f * SH_C2[4] * y, 0.f);
	dB[9] = glm::vec3(SH_C3[0] * y * 6.f * x, SH_C3[0] * (3.f * xx - 3.f * yy), 0.f);
	dB[10] = glm::vec3(SH_C3[1] * yz, SH_C3[1] * xz, SH_C3[1] * xy);
	dB[11] = glm::vec3(-SH_C3[2] * y * 2.f * x, SH_C3[2] * (4.f * zz - xx - 3.f * yy), SH_C3[2] * y * 8.f * z);
	dB[12] = glm::vec3(-SH_C3[3] * z * 6.f * x, -SH_C3[3] * z * 6.f * y, SH_C3[3] * (6.f * zz - 3.f * xx - 3.f * yy));
	dB[13] = glm::vec3(SH_C3[4] * (4.f * zz - 3.f * xx - yy), -SH_C3[4] * x * 2.f * y, SH_C3[4] * x * 8.f * z);
	dB[14] = glm::vec3(SH_C3[5] * z * 2.f * x, -SH_C3[5] * z * 2.f * y, SH_C3[5] * (xx - yy));
	dB[15] = glm::vec3(SH_C3[6] * (3.f * xx - 3.f * yy), -SH_C3[6] * x * 6.f * y, 0.f);
}

// ---------------------------------------------------------------------------
// Forward: add the active temporal 4DSH blocks. `sh` points at this
// Gaussian's rest rows; block k occupies rows [15 + (k-1)*16, 15 + k*16).
// ---------------------------------------------------------------------------
__device__ inline glm::vec3 fourd_sh_time_forward(
	int time_blocks, const glm::vec3 dir, const float dir_t,
	const float time_duration, const glm::vec3* sh)
{
	glm::vec3 result(0.f);
	if (time_blocks <= 0)
		return result;
	float B[16];
	fourd_angular_basis(dir, B);
	for (int k = 1; k <= time_blocks; k++)
	{
		const float tk = cosf(2.f * FOURD_PI * k * dir_t / time_duration);
		const glm::vec3* block = sh + 15 + (k - 1) * 16;
		glm::vec3 acc(0.f);
		for (int i = 0; i < 16; i++)
			acc += B[i] * block[i];
		result += tk * acc;
	}
	return result;
}

// ---------------------------------------------------------------------------
// Backward of the temporal blocks: writes dL/dsh for the block rows,
// accumulates the direction gradient into dL_ddir and the temporal-mean
// gradient into *dL_dt (sign fixed vs upstream, see file header).
// ---------------------------------------------------------------------------
__device__ inline void fourd_sh_time_backward(
	int time_blocks, const glm::vec3 dir, const float dir_t,
	const float time_duration, const glm::vec3* sh,
	const glm::vec3 dL_dRGB, glm::vec3* dL_dsh,
	glm::vec3& dL_ddir, float* dL_dt)
{
	if (time_blocks <= 0)
		return;
	float B[16];
	glm::vec3 dB[16];
	fourd_angular_basis(dir, B);
	fourd_angular_basis_grad(dir, dB);
	for (int k = 1; k <= time_blocks; k++)
	{
		const float u = 2.f * FOURD_PI * k * dir_t / time_duration;
		const float tk = cosf(u);
		// dir_t = t_mean - timestamp, so d(tk)/d(t_mean) = -sin(u) * 2 pi k / T.
		const float dtk_dt = -sinf(u) * 2.f * FOURD_PI * k / time_duration;
		const glm::vec3* block = sh + 15 + (k - 1) * 16;
		glm::vec3* dL_dblock = dL_dsh + 15 + (k - 1) * 16;
		glm::vec3 acc(0.f);
		glm::vec3 dRGBdx(0.f), dRGBdy(0.f), dRGBdz(0.f);
		for (int i = 0; i < 16; i++)
		{
			dL_dblock[i] = tk * B[i] * dL_dRGB;
			acc += B[i] * block[i];
			dRGBdx += dB[i].x * block[i];
			dRGBdy += dB[i].y * block[i];
			dRGBdz += dB[i].z * block[i];
		}
		dL_ddir.x += tk * glm::dot(dRGBdx, dL_dRGB);
		dL_ddir.y += tk * glm::dot(dRGBdy, dL_dRGB);
		dL_ddir.z += tk * glm::dot(dRGBdz, dL_dRGB);
		*dL_dt += dtk_dt * glm::dot(acc, dL_dRGB);
	}
}

// Map a linearized 4D band level (0..5: A1,A2,A3,T1,T2) to the angular
// degree and the number of active temporal blocks.
__device__ inline void fourd_split_level(int level, int& ang_deg, int& time_blocks)
{
	ang_deg = min(level, 3);
	time_blocks = max(0, level - 3);
}
