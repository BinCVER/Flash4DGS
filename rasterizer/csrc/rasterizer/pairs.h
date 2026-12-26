// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include "common/cuda.h"
#include "common/radix_sort.h"
#include "rasterizer/rasterizer.h"

namespace pair_capacity
{
struct ReadbackSlot
{
	unsigned int* mapped_count;
	unsigned int* d_counter;
	unsigned int* mapped_ready;
	unsigned int ready_seq;
};

struct PairCountTracker
{
	static constexpr double kFactor = 1.5;
	static constexpr double kForget = 0.99;  // per draw: the splats shrink while a model grows
	static constexpr unsigned int kSaturatedCapacity = 4000000000u;

	static constexpr int kSlots = 64;

	unsigned int* pinned = nullptr;
	unsigned int* dev_pinned = nullptr;
	unsigned int* pinned_ready = nullptr;
	unsigned int* dev_pinned_ready = nullptr;
	struct Slot
	{
		unsigned int ready_at = 0u;
		cudaStream_t stream = nullptr;
		unsigned int cap = 0u;
		int P = 0;
		bool pending = false, overflowed = false;
	};
	Slot slots[kSlots] = {};
	const unsigned int* zeroed_counter = nullptr;
	int64_t head = 0, tail = 0;

	int splats_before = 0;
	double ratio_max = 0.0;
	unsigned int cap_run = 0;
	int tiles_valid = 0;
	int tiles_seeding = 0;
	int64_t seeds_at_size = 0;
	double size_ratio_max = 0.0;

	void init()
	{
		if (pinned != nullptr) return;
		void* h = nullptr;
		requireCuda(cudaHostAlloc(&h, 2 * kSlots * sizeof(unsigned int), cudaHostAllocMapped),
			"pair count slot allocation");
		std::unique_ptr<void, decltype(&cudaFreeHost)> allocation(h, &cudaFreeHost);
		void* d = nullptr;
		requireCuda(cudaHostGetDevicePointer(&d, h, 0), "pair count slot mapping");

		auto* words = static_cast<unsigned int*>(h);
		auto* device_words = static_cast<unsigned int*>(d);
		std::fill_n(words + kSlots, kSlots, 0u);
		dev_pinned = device_words;
		dev_pinned_ready = device_words + kSlots;
		pinned_ready = words + kSlots;
		pinned = static_cast<unsigned int*>(allocation.release());
	}
	int64_t pending() const { return head - tail; }

	bool sentinelReady(int slot) const
	{
		return *reinterpret_cast<volatile unsigned int*>(pinned_ready + slot) == slots[slot].ready_at;
	}
	void waitSentinel(int slot)
	{
		waitForMappedWord(slots[slot].stream, [&] { return sentinelReady(slot); }, "pair count readback");
	}

	void grow(double want_pairs, int tiles)
	{
		const double want = std::max(want_pairs, (double)tiles);
		const unsigned int w = want >= kSaturatedCapacity ? kSaturatedCapacity : (unsigned int)std::ceil(want);
		if (w > cap_run || w < cap_run / 2) cap_run = w;  // steady, or the graph and the sort start anew
	}

	bool consume(int64_t idx)
	{
		const int slot = (int)(idx % kSlots);
		const unsigned int count = *reinterpret_cast<volatile unsigned int*>(pinned + slot);
		slots[slot].pending = false;
		const bool overflow = count > slots[slot].cap;
		slots[slot].overflowed = overflow;
		if (count > radix_sort::kMaxItems)
			forget();  // no room holds that many: the next draws count first
		else
			ratio_max = std::max(kForget * ratio_max, (double)count / (double)slots[slot].P);
		return overflow;
	}
	void poll(bool block)
	{
		for (; tail < head; ++tail)
		{
			const int slot = (int)(tail % kSlots);
			if (!slots[slot].pending)
				continue;
			if (!sentinelReady(slot))
			{
				if (!block) break;
				waitSentinel(slot);
			}
			consume(tail);
		}
	}
	unsigned int planCapacity(int P, int tiles, int splats)
	{
		init();
		// Few splats that cover thousands of tiles say nothing about many small ones: count again.
		const bool other_model = splats > 2.0 * splats_before || splats_before > 2.0 * splats;
		poll(other_model || pending() >= kSlots - 1);
		if (other_model)
			forget();
		splats_before = splats;
		if (P <= 0 || tiles <= 0 || tiles > tiles_valid) return 0u;
		grow(kFactor * ratio_max * (double)P, tiles);
		return cap_run <= radix_sort::kMaxItems ? cap_run : 0u;
	}
	int claimReadback(unsigned int* d_counter, unsigned int cap, int P, cudaStream_t stream,
		ReadbackSlot& rb)
	{
		const int slot = (int)(head % kSlots);
		if (slots[slot].pending)
		{
			waitSentinel(slot);
			consume(head - kSlots);
		}
		slots[slot].ready_at = (unsigned int)(head + 1);
		*reinterpret_cast<volatile unsigned int*>(pinned_ready + slot) = 0u;
		slots[slot].stream = stream;
		rb = {dev_pinned + slot, d_counter, dev_pinned_ready + slot, slots[slot].ready_at};
		zeroed_counter = d_counter;
		slots[slot].cap = cap;
		slots[slot].P = P;
		slots[slot].pending = true;
		slots[slot].overflowed = false;
		return (int)head++;
	}
	bool consumeRender(int64_t idx)
	{
		const int slot = (int)(idx % kSlots);
		if (!slots[slot].pending)
			return slots[slot].overflowed;
		waitSentinel(slot);
		return consume(idx);
	}
	void learnExactCount(unsigned int exact_count, int P, int tiles)
	{
		const bool new_size = tiles > tiles_valid;
		if (tiles > tiles_seeding) { tiles_seeding = tiles; seeds_at_size = 0; size_ratio_max = 0.0; }
		++seeds_at_size;
		const double ratio = (double)exact_count / (double)P;
		const bool converged = seeds_at_size > 1 && ratio <= size_ratio_max;
		size_ratio_max = std::max(size_ratio_max, ratio);
		if (new_size) ratio_max = size_ratio_max;
		ratio_max = std::max(kForget * ratio_max, ratio);
		grow(kFactor * (double)exact_count, tiles);
		if (new_size && converged) tiles_valid = tiles;
	}
	void resetScene()
	{
		for (auto& slot : slots)
			slot = {};
		tail = head;
		zeroed_counter = nullptr;
		splats_before = 0;
		forget();
	}
	void forget()
	{
		ratio_max = 0.0;
		cap_run = 0;
		tiles_valid = 0;
		tiles_seeding = 0;
		seeds_at_size = 0;
		size_ratio_max = 0.0;
	}
};

extern PairCountTracker g_pair_counts[2];  // of one view, of several

inline PairCountTracker& pairTracker(int views)
{
	return g_pair_counts[views > 1];
}

inline void forgetZeroedCounters()
{
	for (PairCountTracker& pairs : g_pair_counts)
		pairs.zeroed_counter = nullptr;
}
}

namespace CudaRasterizer
{
	struct TileSplitRoute
	{
		int max_workers;
		double pairs_per_tile_split;
		uint32_t tile_split_min;
		double depth_factor;
		double depth_cap_multiplier;
		double bucket_wave_warps;
		int sms;
	};

	const TileSplitRoute& selectTrainingRoute(int device, bool multi_view);
	void resetTileSplitPolicy();
}
