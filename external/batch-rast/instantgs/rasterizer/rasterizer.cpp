// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#include "rasterizer/buffers.h"
#include "common/launch_graph.h"
#include "rasterizer/pairs.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

using pair_capacity::PairCountTracker;
using pair_capacity::ReadbackSlot;
using pair_capacity::pairTracker;

static int getHigherMsb(unsigned int n)
{
	return n == 0u ? 0 : 32 - __builtin_clz(n);
}

static ImageTileSplitRule imageTileSplitRule(const unsigned int* d_count, unsigned int cap, int num_tiles,
	const CudaRasterizer::TileSplitRoute& policy)
{
	const double ppp = policy.pairs_per_tile_split;
	const auto bound = [](double pairs) {
		return pairs <= 0.0 ? 0u : (uint32_t)std::min(std::ceil(pairs), (double)std::numeric_limits<uint32_t>::max());
	};
	return {d_count, cap, policy.tile_split_min, (uint32_t)std::max(1.0, std::round(ppp)), policy.depth_factor,
		bound(32.0 * (kLightBucketWaves * policy.bucket_wave_warps - (double)num_tiles)),
		bound(32.0 * (kHeavyBucketWaves * policy.bucket_wave_warps - (double)num_tiles))};
}

struct TileSplitBound
{
	uint32_t cap;
	int workers;
};

static TileSplitBound tileSplitBound(size_t sort_capacity, const ImageTileSplitRule& rule,
	const CudaRasterizer::TileSplitRoute& policy)
{
	const double by_list = policy.depth_cap_multiplier * (double)sort_capacity * kTilesPerWalk
		/ (double)policy.tile_split_min;
	const double by_rule = policy.depth_cap_multiplier * (double)rule.pairs_per_tile_split
		* (1.0 + 1.0 / (double)policy.tile_split_min) + 1.0;
	const uint32_t cap = (uint32_t)std::min(by_list, by_rule) + 1u;
	return {cap, (int)std::min<uint32_t>(cap, (uint32_t)policy.max_workers)};
}

static launch_graph::Graph& renderForwardGraph()
{
	static launch_graph::Graph graph;
	return graph;
}

// A word of host memory that a kernel sets when it cannot give the right gradients: a pixel blends a Gaussian whose number
// in the list of the tile does not fit into the pixel state, or the FP16 sums of the backward pass overflowed. Nobody waits
// for the kernel, so a fault may be seen one draw late.
struct FaultWord
{
	uint32_t *host = nullptr, *device = nullptr;
	uint32_t* word()
	{
		if (host == nullptr)
		{
			void *h = nullptr, *d = nullptr;
			requireCuda(cudaHostAlloc(&h, sizeof(uint32_t), cudaHostAllocMapped), "fault word allocation");
			requireCuda(cudaHostGetDevicePointer(&d, h, 0), "fault word mapping");
			host = static_cast<uint32_t*>(h);
			device = static_cast<uint32_t*>(d);
			*host = 0u;
		}
		return device;
	}
	void check()
	{
		const uint32_t fault = host == nullptr ? 0u : *static_cast<volatile uint32_t*>(host);
		if (fault == 0u)
			return;
		requireCuda(cudaDeviceSynchronize(), "fault synchronization");  // the draw may still set the word again
		*host = 0u;
		if (fault == kFaultGradientRange)
			throw std::runtime_error("the gradient of the images is not finite or too large for FP16: the loss has to be a "
				"mean over the pixels, not a sum, and the colours not much brighter than 1. The gradients of that draw are "
				"wrong");
		throw std::runtime_error(std::to_string(kContributorMask - 1u) + " or more Gaussians of one tile lie in "
			"front of a pixel that is not opaque yet: the gradients of that draw are wrong");
	}
};
static FaultWord g_fault;

uint32_t* CudaRasterizer::faultWord() { return g_fault.word(); }

void CudaRasterizer::dropFault()
{
	if (g_fault.host != nullptr)
		*g_fault.host = 0u;
}

// A fault stays: it belongs to an earlier draw, whose gradients the caller may have used.
void CudaRasterizer::resetRasterizerState()
{
	cudaDeviceSynchronize();  // the kernels on their way still use the buffers
	cudaGetLastError();       // the error that led here must not show up in the next call of Torch
	for (PairCountTracker& pairs : pair_capacity::g_pair_counts)
		pairs.resetScene();
	invalidateSortLookbackReuse();
	resetTileSplitPolicy();
	renderForwardGraph().clear();
}

struct ForwardChain : launch_graph::List
{
	ForwardChain(bool graph, cudaStream_t stream) : graph(graph), stream(stream) {}
	const bool graph;
	const cudaStream_t stream;
	void flush()
	{
		if (!graph)
			requireCuda(launchDirect(stream), "forward launch");
	}
};

struct ForwardRecords
{
	FORWARD::PreprocessRecords projection;
	int prologue = -1, sort = -1, ranges = -1, buckets = -1;
	int schedule = 0, schedule_end = 0;
	int work_order = -1, render = -1;
};

// What a record of the graph waits for when that is not the record before it.
static void wireForward(launch_graph::List& list, const ForwardRecords& at)
{
	using launch_graph::recordBit;
	list.setDependencies(at.prologue, recordBit(at.projection.preprocess));
	list.setDependencies(at.sort, recordBit(at.projection.walk) | recordBit(at.prologue));
	unsigned int render_deps = recordBit(at.buckets);
	if (at.schedule_end > at.schedule)
	{
		list.setDependencies(at.schedule, recordBit(at.ranges));
		render_deps |= recordBit(at.schedule_end - 1);
	}
	list.setDependencies(at.work_order, recordBit(at.buckets));
	list.setDependencies(at.render, render_deps);
}

static CudaRasterizer::BinningState prepareBinningState(
	const CudaRasterizer::Rasterizer::ResizeBuffer& binningBuffer, const PairCountTracker& pairs, unsigned int cap,
	size_t splats, cudaStream_t stream)
{
	using namespace CudaRasterizer;
	std::uintptr_t size = 0;
	BinningState::fromChunk(size, (size_t)cap, splats);
	auto chunkptr = reinterpret_cast<std::uintptr_t>(binningBuffer(size + kChunkAlign));
	BinningState binningState = BinningState::fromChunk(chunkptr, (size_t)cap, splats);
	if (pairs.zeroed_counter != binningState.emit_counter)
		cudaMemsetAsync(binningState.emit_counter, 0, FORWARD::kEmitCounterWords * sizeof(unsigned int), stream);
	pair_capacity::forgetZeroedCounters();
	return binningState;
}

static int exactPairCount(const CudaRasterizer::Rasterizer::ResizeBuffer& binningBuffer,
	const CudaRasterizer::GeometryState& geomState, int Pflat, int total_tiles,
	PairCountTracker& pairs, CudaRasterizer::BinningState& binningState, cudaStream_t stream)
{
	using namespace CudaRasterizer;
	int num_rendered;
	requireCuda(cudaMemcpyAsync(&num_rendered, geomState.point_offsets + Pflat - 1, sizeof(num_rendered),
		cudaMemcpyDeviceToHost, stream), "exact pair count copy");
	requireCuda(cudaStreamSynchronize(stream), "exact pair count synchronization");
	if ((unsigned int)num_rendered > radix_sort::kMaxItems)
		throw std::runtime_error("exact pair count must be at most " + std::to_string(radix_sort::kMaxItems) + ", got "
			+ std::to_string((unsigned int)num_rendered));
	if (num_rendered > 0)
		pairs.learnExactCount((unsigned int)num_rendered, Pflat, total_tiles);
	size_t binning_chunk_size = required<BinningState>(num_rendered);
	auto binning_chunkptr = reinterpret_cast<std::uintptr_t>(binningBuffer(binning_chunk_size));
	binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);
	pair_capacity::forgetZeroedCounters();
	return num_rendered;
}

static int packBucketWord(unsigned int bucket_cap, int bucket_shift)
{
	return (int)((bucket_cap << FORWARD::kBucketShiftBits) | (unsigned int)bucket_shift);
}
static unsigned int bucketWordCap(int bucket_word) { return (unsigned int)bucket_word >> FORWARD::kBucketShiftBits; }
static unsigned int bucketCapacity(int sort_capacity, const ImageTileSplitRule& image_rule, int total_tiles)
{
	const long long blended = (long long)sort_capacity * kTilesPerWalk;
	const long long light_len = std::min<long long>(blended, (long long)image_rule.light_pairs);
	const long long heavy_len = std::min<long long>(blended, (long long)image_rule.heavy_pairs);
	const auto buckets = [](long long len, int shift) { return (len + (1ll << shift) - 1) >> shift; };
	return (unsigned int)(std::max({buckets(light_len, kMinBucketShift), buckets(heavy_len, kMidBucketShift),
			buckets(blended, kMaxBucketShift)})
		+ (long long)total_tiles + 256ll);
}

struct LastSortShape
{
	const void* temp = nullptr;
	unsigned int cap = 0;
	int sort_begin_bit = 0;
	int packed_end_bit = 0;
	bool same(const void* t, unsigned int c, int b, int e) const
	{
		return temp != nullptr && temp == t && cap == c && sort_begin_bit == b && packed_end_bit == e;
	}
};
static LastSortShape g_sort_lookback;

void CudaRasterizer::invalidateSortLookbackReuse()
{
	g_sort_lookback = {};
}

// Several views need an order: their tiles share the grid, and a long tile that starts last keeps the GPU waiting.
static FORWARD::TileOrderTable recordTileOrder(ForwardChain& chain, ForwardRecords& at, const int B,
	const uint2* ranges, uint32_t* orders, const int num_tiles)
{
	if (B == 1)
		return {};
	at.schedule = chain.count;
	CudaRasterizer::recordTileSchedule(chain, num_tiles, B, ranges, orders);
	at.schedule_end = chain.count;
	chain.flush();
	return {orders, divisor((uint32_t)B), (uint32_t)num_tiles};
}

static void recordPrologue(ForwardChain& chain, ForwardRecords& at,
	const CudaRasterizer::BinningState& binningState, const CudaRasterizer::ImageState& imgState,
	const radix_sort::SortScratch& scratch, const int sort_capacity, const int sort_begin_bit, const int packed_end_bit,
	const int total_tiles)
{
	const bool reuse_lookback = g_sort_lookback.same(binningState.list_sorting_space, (unsigned int)sort_capacity,
		sort_begin_bit, packed_end_bit);
	g_sort_lookback = {};
	radix_sort::ClearPlan sort_clear{};
	if (scratch.num_passes != 0)
	{
		sort_clear = radix_sort::clearPlan(scratch);
		if (reuse_lookback)
			sort_clear.num_passes = 0;
	}
	CudaRasterizer::recordForwardClear(chain, sort_clear, imgState, total_tiles);
	at.prologue = chain.count - 1;
	chain.flush();
}

static int recordBucketsAndReadback(ForwardChain& chain, ForwardRecords& at, PairCountTracker& pairs,
	const CudaRasterizer::BinningState& binningState, const CudaRasterizer::ImageState& imgState,
	const CudaRasterizer::TileSplitState& tileSplitState, const TileSplitBound& tile_split_bound,
	const ImageTileSplitRule& image_rule, const unsigned int cap, const int Pflat, const int total_tiles)
{
	BucketStatusTail* const status_tail = bucketStatusTail(imgState.bucket_scan_status, total_tiles);
	const TileSplitPlan tile_split = {
		imgState.tile_split_first, tileSplitState.tile_split_list, &status_tail->tile_split_count,
		tileSplitState.tile_split_local_T_ready, tileSplitState.tile_split_color_ready, tile_split_bound.cap,
		&status_tail->image_plan};
	CudaRasterizer::recordBucketOffsets(chain, total_tiles, imgState, image_rule, tile_split);
	at.buckets = chain.count - 1;
	int pair_slot = -1;
	if (cap > 0)
	{
		ReadbackSlot readback;
		pair_slot = pairs.claimReadback(binningState.emit_counter, cap, Pflat, chain.stream, readback);
		CudaRasterizer::recordPairReadback(chain, readback);
	}
	chain.flush();
	return pair_slot;
}

CudaRasterizer::Rasterizer::ForwardResult CudaRasterizer::Rasterizer::forward(
	const ResizeBuffers& buffers, const Cameras& cams, const GaussianInputs& scene, const ImageSettings& image,
	float* out_color, uint32_t* tile_orders, int device, cudaStream_t stream)
{
	g_fault.check();
	const int B = cams.B;
	const TileSplitRoute& capacity = selectTrainingRoute(device, B > 1);
	PairCountTracker& pairs = pairTracker(B);
	const int Pflat = B * scene.P;

	const auto tile_columns = horizontalTiles(int64_t{image.width});
	const auto tile_rows = verticalTiles(int64_t{image.height});
	const int64_t tiles_per_camera = tile_columns * tile_rows;
	constexpr int64_t kTileLimit = int64_t{1} << (kPairKeyDepthBudget - kTieDepthBits);
	if (tile_columns <= 0 || tile_rows <= 0 || B * tiles_per_camera >= kTileLimit)
		throw std::runtime_error("image tiles of a draw must be in [1, " + std::to_string(kTileLimit) + "), got "
			+ std::to_string(B * tiles_per_camera));
	const dim3 tile_grid((unsigned int)tile_columns, (unsigned int)tile_rows, 1);
	const int num_tiles = (int)tiles_per_camera;
	const int total_tiles = B * num_tiles;
	const dim3 walk_grid(tile_grid.x, verticalWalkTiles((unsigned int)image.height), 1);

	size_t chunk_size = required<GeometryState>(Pflat);
	auto chunkptr = reinterpret_cast<std::uintptr_t>(buffers.geometry(chunk_size));
	GeometryState geomState = GeometryState::fromChunk(chunkptr, Pflat);

	const size_t contributor_words = CudaRasterizer::contributorWords(B, image.width, image.height);
	size_t img_chunk_size = CudaRasterizer::imageStateBytes(contributor_words, total_tiles);
	auto img_chunkptr = reinterpret_cast<std::uintptr_t>(buffers.image(img_chunk_size));
	ImageState imgState = ImageState::fromChunk(img_chunkptr, contributor_words, total_tiles);

	const unsigned int cap = pairs.planCapacity(Pflat, total_tiles, scene.P);
	BinningState binningState{};
	ForwardChain chain(cap > 0, stream);
	ForwardRecords at;

	const int packed_begin_bit = getHigherMsb(B * walk_grid.x * walk_grid.y);
	// The packed key holds the tile ID, quantized depth code and full 32-bit Gaussian ID.
	const int packed_end_bit = packedKeyEndBit(packed_begin_bit);
	const int sort_begin_bit = packed_begin_bit + kTieDepthBits;
	const float depth_scale = cams.depth_scale;

	const auto project = [&](uint32_t* counts, uint64_t* keys, unsigned int* counter,
		unsigned int emit_capacity, uint4* large_splats, unsigned int large_splat_capacity) {
		const FORWARD::PreprocessOutput output{
			geomState.means2D_conic_opacity, walk_grid, counts, geomState.depth, geomState.rgb_opacity,
			geomState.visibility_filter_bits, keys, counter, emit_capacity, depth_scale,
			packed_begin_bit, large_splats, large_splat_capacity};
		FORWARD::preprocess(chain, scene, image, cams, geomState.clamped_bits, output, at.projection);
		chain.flush();
	};

	int sort_capacity;
	const unsigned int* sort_count = nullptr;
	unsigned int* emit_counter = nullptr;
	if (cap > 0)
	{
		binningState = prepareBinningState(buffers.binning, pairs, cap, (size_t)Pflat, stream);
		emit_counter = binningState.emit_counter;
		project(nullptr, binningState.point_list_keys_ids_unsorted, emit_counter, cap,
			binningState.large_splat_list, FORWARD::largeSplatCapacity(cap));
		sort_capacity = (int)cap;
		sort_count = emit_counter;
	}
	else
	{
		project(geomState.point_offsets, nullptr, nullptr, 0u, nullptr, 0u);
		scanPairOffsets(geomState, Pflat, stream);
		sort_capacity = exactPairCount(buffers.binning, geomState, Pflat, total_tiles, pairs, binningState, stream);
		if (sort_capacity > 0)
		{
			sort_count = geomState.point_offsets + Pflat - 1;
			duplicatePairs(scene, cams, image, geomState, binningState, walk_grid, packed_begin_bit, packed_end_bit,
				stream);
		}
	}

	const auto scratch = sort_count == nullptr ? radix_sort::SortScratch{} : radix_sort::bindScratch(
		binningState.list_sorting_space, (unsigned int)sort_capacity, sort_begin_bit, packed_end_bit);
	recordPrologue(chain, at, binningState, imgState, scratch, sort_capacity, sort_begin_bit, packed_end_bit,
		total_tiles);

	if (sort_count != nullptr)
	{
		at.sort = chain.count;
		radix_sort::record(chain, scratch, binningState.point_list_keys_ids_unsorted,
			binningState.point_list_keys_ids, binningState.point_list_keys_ids_unsorted, (unsigned int)sort_capacity,
			sort_count, sort_begin_bit, packed_end_bit);
		chain.flush();
		recordTileRanges(chain, binningState, imgState, geomState.depth, emit_counter, sort_capacity, B, image.width,
			image.height, packed_begin_bit, capacity.sms);
		at.ranges = chain.count - 1;
		chain.flush();
	}

	const ImageTileSplitRule image_rule = imageTileSplitRule(emit_counter, (unsigned int)sort_capacity, total_tiles,
		capacity);
	const unsigned int bucket_sum = bucketCapacity(sort_capacity, image_rule, total_tiles);
	const TileSplitBound tile_split_bound = tileSplitBound(sort_capacity, image_rule, capacity);
	auto sample_chunkptr = reinterpret_cast<std::uintptr_t>(
		buffers.sample(required<SampleState>(bucket_sum) + required<TileSplitState>(tile_split_bound.cap)));
	const SampleState sampleState = SampleState::fromChunk(sample_chunkptr, bucket_sum);
	const TileSplitState tileSplitState = TileSplitState::fromChunk(sample_chunkptr, tile_split_bound.cap);

	const int pair_slot = recordBucketsAndReadback(chain, at, pairs, binningState, imgState, tileSplitState,
		tile_split_bound, image_rule, cap, Pflat, total_tiles);

	const FORWARD::TileOrderTable tile_order = recordTileOrder(chain, at, B, imgState.ranges, tile_orders, num_tiles);
	BucketStatusTail* const status_tail = bucketStatusTail(imgState.bucket_scan_status, total_tiles);
	recordBucketWorkOrder(chain, imgState, sampleState, total_tiles, status_tail, bucket_sum);
	at.work_order = chain.count - 1;
	chain.flush();

	const FORWARD::TileSplit tile_split = {
		imgState.tile_split_first, tileSplitState.tile_split_list, &status_tail->tile_split_count,
		&status_tail->render_work_counter, tileSplitState.pixels, tileSplitState.tile_split_local_T_ready,
		tileSplitState.tile_split_color_ready, &status_tail->image_plan, tile_split_bound.workers, tile_split_bound.cap,
		g_fault.word()};
	at.render = chain.count;
	FORWARD::render(chain, dim3((unsigned int)(tile_split.num_workers + total_tiles)), B > 1, tile_split,
		imgState.ranges, binningState.point_list, imgState.bucket_offsets, sampleState.bucket_to_tile,
		sampleState.sampled_T_ar, image.width, image.height, geomState.means2D_conic_opacity, geomState.rgb_opacity,
		imgState.n_contrib, imgState.max_contrib, image.background, out_color, tile_order);
	if (chain.graph)
	{
		wireForward(chain, at);
		requireCuda(renderForwardGraph().launch(chain, stream), "forward graph launch");
	}
	chain.flush();
	if (sort_count != nullptr)
		g_sort_lookback = {binningState.list_sorting_space, (unsigned int)sort_capacity, sort_begin_bit,
			packed_end_bit};

	const int image_bucket_shift = imageTileSplitPlan((uint32_t)sort_capacity * kTilesPerWalk, image_rule).bucket_shift;
	return {sort_capacity, packBucketWord(bucket_sum, image_bucket_shift), pair_slot};
}

bool CudaRasterizer::Rasterizer::overflowed(int B, int pair_slot)
{
	const bool overflow = pair_slot >= 0 && pairTracker(B).consumeRender(pair_slot);
	g_fault.check();
	return overflow;
}

static BACKWARD::BucketQueue bucketQueue(const CudaRasterizer::ImageState& imgState,
	const CudaRasterizer::SampleState& sampleState, int total_tiles, unsigned int bucket_cap)
{
	BucketStatusTail* const status_tail = bucketStatusTail(imgState.bucket_scan_status, total_tiles);
	return {
		imgState.bucket_offsets + total_tiles - 1, sampleState.work_order, &status_tail->order_base,
		&status_tail->image_plan, &status_tail->backward_work_counter, bucket_cap};
}

namespace
{
constexpr int kBucketShifts = kMaxBucketShift - kMinBucketShift + 1;

struct BucketOccupancy
{
	int sms = 0;
	std::atomic<bool> background{false};
	std::mutex mutex;
	std::atomic<int> resident[2][2][kBucketShifts]{};
};

BucketOccupancy& bucketOccupancy(int device)
{
	static std::mutex mutex;
	static std::map<int, BucketOccupancy> devices;
	static thread_local int cached_device = -1;
	static thread_local BucketOccupancy* cached = nullptr;
	if (cached_device != device)
	{
		const std::lock_guard<std::mutex> lock(mutex);
		cached = &devices[device];
		cached_device = device;
	}
	return *cached;
}

int bucketResidentBlocks(BucketOccupancy& occupancy, int device, int B, bool background, int shift)
{
	auto& slot = occupancy.resident[B > 1][background][shift - kMinBucketShift];
	int blocks = slot.load(std::memory_order_acquire);
	if (blocks != 0)
		return blocks;
	const std::lock_guard<std::mutex> lock(occupancy.mutex);
	blocks = slot.load(std::memory_order_acquire);
	if (blocks != 0)
		return blocks;
	if (occupancy.sms == 0)
		occupancy.sms = multiprocessorCount(device);
	int per_sm = 0;
	requireCuda(BACKWARD::queryBucketOccupancy(B, background, shift, per_sm), "render backward occupancy query");
	blocks = occupancy.sms * requireResidentBlocks(per_sm, "render backward");
	slot.store(blocks, std::memory_order_release);
	return blocks;
}
}

void CudaRasterizer::setRenderBackground(const int device, const bool background)
{
	bucketOccupancy(device).background.store(background, std::memory_order_relaxed);
}

// Each colour twice in FP16: the backward kernel takes two pixels at a time.
static uint3 backgroundWords(const std::array<float, NUM_CHANNELS>& rgb)
{
	const auto word = [](const float value) {
		const uint32_t bits = static_cast<__half_raw>(__float2half_rn(value)).x;
		return bits | (bits << 16);
	};
	return {word(rgb[0]), word(rgb[1]), word(rgb[2])};
}

int BACKWARD::bucketActiveWarps(int device, int B)
{
	auto& occupancy = bucketOccupancy(device);
	const bool background = occupancy.background.load(std::memory_order_relaxed);
	int resident = std::numeric_limits<int>::max();
	for (int shift = kMinBucketShift; shift <= kMaxBucketShift; ++shift)
		resident = std::min(resident, bucketResidentBlocks(occupancy, device, B, background, shift));
	return (resident / occupancy.sms) * kBucketWarpsPerBlock;
}

void CudaRasterizer::Rasterizer::backward(const Cameras& cams, const GaussianInputs& scene, const ImageSettings& image,
	int sort_capacity, int bucket_word, StateBuffers<char*> buffers, const uint32_t* dL_dpixels_px2,
	const float pixel_gradient_scale, float* projected_grads, const Gradients4D& gradients, int device,
	cudaStream_t stream)
{
	using namespace CudaRasterizer;
	const int B = cams.B;
	const int Pflat = B * scene.P;
	auto geom_cursor = reinterpret_cast<std::uintptr_t>(buffers.geometry);
	auto binning_cursor = reinterpret_cast<std::uintptr_t>(buffers.binning);
	auto image_cursor = reinterpret_cast<std::uintptr_t>(buffers.image);
	auto sample_cursor = reinterpret_cast<std::uintptr_t>(buffers.sample);
	GeometryState geomState = GeometryState::fromChunk(geom_cursor, Pflat);
	BinningState binningState = BinningState::fromChunk(binning_cursor, sort_capacity);
	const int total_tiles = B * horizontalTiles(image.width) * verticalTiles(image.height);
	ImageState imgState = ImageState::fromChunk(
		image_cursor, CudaRasterizer::contributorWords(B, image.width, image.height), total_tiles);
	const unsigned int bucket_cap = bucketWordCap(bucket_word);
	const int max_shift = FORWARD::bucketWordShift(bucket_word);
	SampleState sampleState = SampleState::fromChunk(sample_cursor, (size_t)bucket_cap);
	const BACKWARD::BucketQueue buckets = bucketQueue(imgState, sampleState, total_tiles, bucket_cap);
	clearProjectedGrads(B, scene.P, geomState.visibility_filter_bits, projected_grads, stream);
	if (buckets.cap != 0)
	{
		auto& occupancy = bucketOccupancy(device);
		const uint3 background = backgroundWords(image.background_rgb);
		const int resident = bucketResidentBlocks(occupancy, device, B,
			(background.x | background.y | background.z) != 0u, max_shift);
		BACKWARD::render(B, imgState.ranges, binningState.point_list,
			image.width, image.height, buckets, max_shift, imgState.bucket_offsets,
			sampleState.bucket_to_tile, sampleState.sampled_T_ar, geomState.means2D_conic_opacity, geomState.rgb_opacity,
			imgState.n_contrib, imgState.max_contrib, dL_dpixels_px2,
			reinterpret_cast<SplatGrad*>(projected_grads), projected_grads + projected_grads::opacityOffset(B, scene.P),
			background, resident, pixel_gradient_scale, stream);
	}
	BACKWARD::backward4D(cams, scene, geomState.visibility_filter_bits,
		geomState.clamped_bits, projected_grads, gradients, stream);
}
