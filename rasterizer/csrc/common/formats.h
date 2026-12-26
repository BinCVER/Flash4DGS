// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include <cstdint>
#include "common/batch.h"

constexpr int kShMaxDegree = 3;
constexpr int shRestCoefficients(int degree) { return (degree + 1) * (degree + 1) - 1; }
constexpr int kShRestCoefficients = shRestCoefficients(kShMaxDegree);

constexpr float kHalfMaxFinite = 65504.0f;
constexpr float kHalfColorScale = 128.0f;
constexpr float kHalfColorInvScale = 1.0f / kHalfColorScale;

constexpr int kPairKeyDepthBudget = 32;
constexpr int kTieDepthBits = 8;

// State of a pixel: the number of the last splat blended into it, above that the FP16 transmittance without its sign.
constexpr int kContributorBits = 17;
constexpr uint32_t kContributorMask = (1u << kContributorBits) - 1u;

// Reasons why the gradients of a draw cannot be right, as a kernel reports them.
constexpr uint32_t kFaultTileDepth = 1u, kFaultGradientRange = 2u;

constexpr int NUM_CHANNELS = 3;
#define BLOCK_X 16
#define BLOCK_Y 8
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
// Pairs are listed per walk tile of 16 x WALK_Y pixels; the blending kernels work on 16 x 8 tiles, and the tiles of one
// walk tile share its list. 16 is the tile size of the FastGS kernel: with compact_box_mult < 1 the pixels a Gaussian
// reaches depend on the tile size, so 16 draws the same image as that kernel and 8 is InstantGS's own coverage.
#ifndef WALK_Y
#define WALK_Y 16
#endif
static_assert(WALK_Y == 8 || WALK_Y == 16, "a walk tile is one or two blending tiles");
constexpr int kWalkShiftY = WALK_Y == 16 ? 4 : 3;
constexpr int kTilesPerWalk = WALK_Y / BLOCK_Y;

template <typename Integer>
constexpr Integer horizontalTiles(Integer width) { return (width + BLOCK_X - 1) / BLOCK_X; }

template <typename Integer>
constexpr Integer verticalTiles(Integer height) { return (height + BLOCK_Y - 1) / BLOCK_Y; }

template <typename Integer>
constexpr Integer verticalWalkTiles(Integer height) { return (height + WALK_Y - 1) / WALK_Y; }

// Rows of vertical pixel pairs in an H-row pixel-pair image: two pixel rows per half2 word.
template <typename Integer>
constexpr Integer pixel2Rows(const Integer H) { return (H + 1) >> 1; }

struct Divisor { uint32_t d, reciprocal; };
inline Divisor divisor(const uint32_t d) { return {d, d != 0u ? 0xFFFFFFFFu / d : 0u}; }

constexpr float pixelGradientScale(const int pixels)
{
	int shift = -8;
	for (int p = pixels; p > 1; p >>= 1)
		++shift;
	return (float)(1 << (shift > 0 ? shift : 0));
}
