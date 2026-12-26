#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// [planes, H, W] floats to [planes, (H + 1) / 2, W] FP16 pairs: two pixel rows share one pair.
void pairsFromImage(int planes, int W, int H, float scale, const float* image, __half2* pairs, cudaStream_t stream);
