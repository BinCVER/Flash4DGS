// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct vec3
{
	float x, y, z;
	__host__ __device__ __forceinline__ vec3() {}
	__host__ __device__ __forceinline__ constexpr explicit vec3(const float s) : x(s), y(s), z(s) {}
	__host__ __device__ __forceinline__ constexpr vec3(const float x_, const float y_, const float z_)
		: x(x_), y(y_), z(z_) {}
	__host__ __device__ __forceinline__ constexpr float& operator[](const int i)
	{
		switch (i)
		{
		default:
		case 0: return x;
		case 1: return y;
		case 2: return z;
		}
	}
	__host__ __device__ __forceinline__ constexpr const float& operator[](const int i) const
	{
		switch (i)
		{
		default:
		case 0: return x;
		case 1: return y;
		case 2: return z;
		}
	}
	__host__ __device__ __forceinline__ constexpr vec3& operator+=(const vec3& v)
	{
		x += v.x;
		y += v.y;
		z += v.z;
		return *this;
	}
	__host__ __device__ __forceinline__ constexpr vec3& operator+=(const float s)
	{
		x += s;
		y += s;
		z += s;
		return *this;
	}
};

__host__ __device__ __forceinline__ constexpr vec3 operator+(const vec3& a, const vec3& b)
{
	return vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ __forceinline__ constexpr vec3 operator-(const vec3& a, const vec3& b)
{
	return vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ __forceinline__ constexpr vec3 operator*(const vec3& a, const vec3& b)
{
	return vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__host__ __device__ __forceinline__ constexpr vec3 operator*(const vec3& v, const float s)
{
	return vec3(v.x * s, v.y * s, v.z * s);
}
__host__ __device__ __forceinline__ constexpr vec3 operator*(const float s, const vec3& v)
{
	return vec3(s * v.x, s * v.y, s * v.z);
}

__host__ __device__ __forceinline__ constexpr float dot(const vec3& a, const vec3& b)
{
	const vec3 p(a * b);
	return p.x + p.y + p.z;
}

__host__ __device__ __forceinline__ constexpr vec3 max(const vec3& v, const float s)
{
	return vec3(v.x < s ? s : v.x, v.y < s ? s : v.y, v.z < s ? s : v.z);
}

__forceinline__ __device__ vec3 dnormvdv(const vec3 direction, const vec3 gradient, const float inv_len)
{
	const vec3 tangent = gradient - dot(direction, gradient) * direction;
	return inv_len * tangent;
}

__device__ __forceinline__ float rcpApprox(const float x)
{
	float y;
	asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ float sqrtApprox(const float x)
{
	float y;
	asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ float rsqrtApprox(const float x)
{
	float y;
	asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float exp2Approx(const float x)
{
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ float log2Approx(const float x)
{
	float y;
	asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ __half2 h2exp2Approx(const __half2 input)
{
	__half2 output;
	asm("ex2.approx.f16x2 %0, %1;"
		: "=r"(*reinterpret_cast<unsigned int*>(&output))
		: "r"(*reinterpret_cast<const unsigned int*>(&input)));
	return output;
}
