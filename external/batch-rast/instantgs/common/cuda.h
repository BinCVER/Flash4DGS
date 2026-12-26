// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once
#include "common/formats.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <stdexcept>
#include <string>
#include <thread>

inline void requireCuda(cudaError_t status, const char* operation)
{
	if (status != cudaSuccess)
		throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Returns once the stream published the word; throws if the stream idles without it.
template <typename Arrived>
void waitForMappedWord(cudaStream_t stream, const Arrived& arrived, const char* what)
{
	unsigned int spins = 0;
	while (!arrived())
	{
		if ((++spins & 0xFFFFu) == 0u)
		{
			const cudaError_t status = cudaStreamQuery(stream);
			if (status != cudaErrorNotReady)
			{
				requireCuda(status, what);
				std::atomic_thread_fence(std::memory_order_acquire);
				if (!arrived())
					throw std::runtime_error(std::string(what) + ": stream idle before the word was written");
				return;
			}
		}
		std::this_thread::yield();
	}
	std::atomic_thread_fence(std::memory_order_acquire);
}

inline int multiprocessorCount(int device)
{
	int count = 0;
	requireCuda(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device), "SM count query");
	return count;
}

inline int multiprocessorCount()
{
	int device = 0;
	requireCuda(cudaGetDevice(&device), "current device query");
	return multiprocessorCount(device);
}

inline int requireResidentBlocks(int blocks, const char* operation)
{
	if (blocks <= 0)
		throw std::runtime_error(std::string(operation) + ": resident blocks must be at least 1, got "
			+ std::to_string(blocks));
	return blocks;
}

template <typename Kernel>
int residentGrid(Kernel kernel, int block_threads, const char* operation)
{
	int per_sm = 0;
	requireCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block_threads, 0), operation);
	return multiprocessorCount() * requireResidentBlocks(per_sm, operation);
}

template <typename T>
__host__ __device__ __forceinline__ T visibilityWords(const T gaussian_count)
{
	return (gaussian_count + 31) >> 5;
}

template <typename T>
inline T blocksFor(const T n, const int threads)
{
	return (n + threads - 1) / threads;
}
