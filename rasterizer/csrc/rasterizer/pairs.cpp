// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#include "rasterizer/pairs.h"

#include "rasterizer/kernels.h"

#include <atomic>
#include <map>
#include <mutex>

pair_capacity::PairCountTracker pair_capacity::g_pair_counts[2];

void CudaRasterizer::invalidateBinningCounterReuse()
{
	pair_capacity::forgetZeroedCounters();
	invalidateSortLookbackReuse();
}

namespace CudaRasterizer
{
namespace
{
struct TileSplitPolicy
{
	TileSplitRoute route[2];  // of one view, of several
};

struct DeviceTileSplitPolicy : TileSplitPolicy
{
	int device = -1;
	unsigned int generation = 0;
};
inline thread_local DeviceTileSplitPolicy tile_split_policy;

constexpr double kTileSplitPairsCoefficient = 16.0;
constexpr uint32_t kTileSplitMin = 128;
constexpr double kTileSplitDepthFactor = 2.0;
static_assert(kTileSplitMin >= (BLOCK_X * BLOCK_Y) && kTileSplitMin % (BLOCK_X * BLOCK_Y) == 0,
	"a split part is whole blocks");

inline TileSplitPolicy derivePolicy(int device)
{
	const int sms = multiprocessorCount(device);
	TileSplitPolicy policy = {};
	for (int b = 0; b < 2; ++b)
	{
		const int workers = (int)std::max<long long>(1, (long long)FORWARD::trainingResidentBlocks(b + 1) * sms);
		const long long bucket_warps = BACKWARD::bucketActiveWarps(device, b + 1);
		policy.route[b] = {workers, kTileSplitPairsCoefficient * sms, kTileSplitMin, kTileSplitDepthFactor,
			1.0 + 1.0 / kTileSplitDepthFactor, (double)(bucket_warps * sms), sms};
	}
	return policy;
}

inline std::mutex g_policy_mutex;
inline std::atomic<unsigned int> g_policy_generation = 1;
inline std::map<int, TileSplitPolicy> g_policies;

}

void resetTileSplitPolicy()
{
	const std::lock_guard<std::mutex> lock(g_policy_mutex);
	g_policies.clear();
	g_policy_generation.fetch_add(1, std::memory_order_relaxed);
}

static TileSplitPolicy devicePolicy(int device, unsigned int& generation)
{
	const std::lock_guard<std::mutex> lock(g_policy_mutex);
	auto found = g_policies.find(device);
	if (found == g_policies.end())
		found = g_policies.emplace(device, derivePolicy(device)).first;
	generation = g_policy_generation.load(std::memory_order_relaxed);
	return found->second;
}

static const TileSplitPolicy& selectTileSplitPolicy(int device)
{
	if (tile_split_policy.device == device
		&& tile_split_policy.generation == g_policy_generation.load(std::memory_order_relaxed))
		return tile_split_policy;
	static_cast<TileSplitPolicy&>(tile_split_policy) = devicePolicy(device, tile_split_policy.generation);
	tile_split_policy.device = device;
	return tile_split_policy;
}

const TileSplitRoute& selectTrainingRoute(int device, bool multi_view)
{
	return selectTileSplitPolicy(device).route[multi_view];
}
}
