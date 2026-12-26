// The Torch side: draw a batch of views, then turn the gradient of the images into gradients of the raw parameters.
// One draw at a time; its buffers stay allocated and the next draw overwrites them.
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <array>
#include <cstring>
#include <optional>
#include <tuple>

#include "common/cuda.h"
#include "fourd/images.h"
#include "rasterizer/rasterizer.h"

namespace
{
using CudaRasterizer::Rasterizer;

at::TensorOptions onDevice(const at::Device device, const at::ScalarType type)
{
	return at::TensorOptions().device(device).dtype(type);
}

// Grows by an eighth more than asked, and is replaced when a heavy draw has left it far too large. A new address invalidates
// what the binning code remembers about the old one.
struct GrowingBuffer
{
	at::Tensor bytes;
	char* reserve(const size_t n, const at::Device device)
	{
		if (!bytes.defined() || bytes.device() != device || (size_t)bytes.numel() < n
			|| (size_t)bytes.numel() > 4 * n + (64u << 20))
		{
			bytes = at::Tensor();
			bytes = at::empty({(int64_t)(n + n / 8)}, onDevice(device, at::kByte));
			CudaRasterizer::invalidateBinningCounterReuse();
		}
		return static_cast<char*>(bytes.data_ptr());
	}
	char* data() const { return static_cast<char*>(bytes.data_ptr()); }
};

struct Draw
{
	Rasterizer::Cameras cams = {};
	Rasterizer::GaussianInputs scene = {};
	Rasterizer::ImageSettings image = {};
	Rasterizer::ForwardResult result = {};
	std::vector<at::Tensor> parameters;  // in the order of kValues
	std::vector<at::Tensor> view_tensors;  // camera matrices and centres kept alive until the next draw
	at::Tensor rest, levels, row_ptr, smoothing, background;
	int64_t version = 0;
	bool drawn = false, differentiated = false;

	// Grows with every change in place of what the backward pass reads again.
	int64_t currentVersion() const
	{
		const auto of = [](const at::Tensor& t) { return !t.defined() || t.is_inference() ? 0 : t._version(); };
		int64_t sum = of(rest) + of(levels) + of(row_ptr) + of(smoothing);
		for (const at::Tensor& parameter : parameters)
			sum += of(parameter);
		for (const at::Tensor& view : view_tensors)
			sum += of(view);
		return sum;
	}
};

Draw g_draw;
cudaStream_t g_stream = nullptr;  // of the last draw, for which the buffers were allocated
Rasterizer::StateBuffers<GrowingBuffer> g_state;
GrowingBuffer g_pair_gradients, g_projected, g_tile_order;
constexpr std::array<int64_t, 8> kValues = {3, 1, 3, 1, 4, 4, 1, 3};
constexpr const char* kNames[] = {"xyz", "t", "scaling", "scaling_t", "rotation", "rotation_r", "opacity", "features_dc"};

void requireInput(const at::Tensor& t, const at::Device device, const at::ScalarType type, const int64_t values,
	const char* name)
{
	TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.numel() == values, name,
		" must be a contiguous ", type, " tensor of ", values, " values on ", device, ", got ", t.scalar_type(), " ",
		t.sizes(), " on ", t.device());
}

void requireViewTensor(const at::Tensor& t, const at::Device device, const at::IntArrayRef sizes, const char* name)
{
	TORCH_CHECK(t.defined(), name, " must be a ", at::kFloat, " tensor of shape ", sizes, " on ", device);
	TORCH_CHECK(t.device() == device && t.scalar_type() == at::kFloat && t.sizes() == sizes, name,
		" must be a ", at::kFloat, " tensor of shape ", sizes, " on ", device, ", got ", t.scalar_type(), " ",
		t.sizes(), " on ", t.device());
}

void reset();

at::Tensor forward(const std::vector<std::tuple<at::Tensor, at::Tensor, at::Tensor, double, double, double>>& views,
	const int height, const int width, const double depth_scale,
	const std::vector<at::Tensor>& parameters, const at::Tensor& rest, const at::Tensor& levels,
	const at::Tensor& row_ptr, const int level_cap, const double time_duration, const double compact_box_mult,
	const std::array<float, 3> background, const std::optional<at::Tensor>& smoothing, const double mip_variance)
{
	at::NoGradGuard no_grad;
	TORCH_CHECK(parameters.size() == kValues.size(), "expected ", kValues.size(), " parameter tensors");
	const at::Device device = parameters[0].device();
	TORCH_CHECK(device.is_cuda(), "the Gaussians must be on a CUDA device");
	const int64_t P = parameters[0].size(0);
	TORCH_CHECK(P > 0, "no Gaussians to draw");
	for (size_t i = 0; i < kValues.size(); ++i)
		requireInput(parameters[i], device, at::kFloat, P * kValues[i], kNames[i]);
	const int64_t B = (int64_t)views.size();
	TORCH_CHECK(B >= 1 && B <= kMaxBatchViews, "a draw takes 1 to ", kMaxBatchViews, " views, got ", B);
	for (const auto& view : views)
	{
		requireViewTensor(std::get<0>(view), device, {4, 4}, "world_view_transform");
		requireViewTensor(std::get<1>(view), device, {4, 4}, "full_proj_transform");
		requireViewTensor(std::get<2>(view), device, {3}, "camera_center");
	}
	requireInput(levels, device, at::kByte, P, "levels");
	requireInput(row_ptr, device, at::kInt, P + 1, "row_ptr");
	requireInput(rest, device, at::kFloat, rest.size(0) * 3, "rest");
	const bool has_smoothing = smoothing.has_value() && smoothing->defined();
	if (has_smoothing)
		requireInput(*smoothing, device, at::kFloat, P, "smoothing");
	static const int only_gpu = device.index();  // some buffers of the kernels live as long as the process
	TORCH_CHECK(device.index() == only_gpu, "a process draws on one GPU, here on cuda:", only_gpu);

	const c10::cuda::CUDAGuard guard(device);
	cudaGetLastError();  // forgets what a failed call of somebody else has left: ours are checked at once
	const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index());
	if (stream != g_stream)
		reset();  // waits for the kernels of the other stream
	g_stream = stream;
	Draw& d = g_draw;
	const bool new_background = !d.background.defined() || d.background.device() != device
		|| std::memcmp(d.image.background_rgb.data(), background.data(), sizeof(background)) != 0;
	d.drawn = d.differentiated = false;
	d.cams.B = (int)B;
	d.cams.depth_scale = (float)depth_scale;
	d.view_tensors.clear();
	d.view_tensors.reserve((size_t)B * 3);
	for (int64_t v = 0; v < B; ++v)
	{
		const auto& [world_view, full_proj, centre, time, tan_x, tan_y] = views[v];
		d.cams.views[v] = {
			static_cast<const float*>(world_view.data_ptr()),
			static_cast<const float*>(full_proj.data_ptr()),
			static_cast<const float*>(centre.data_ptr()),
			{(int)world_view.stride(0), (int)world_view.stride(1)},
			{(int)full_proj.stride(0), (int)full_proj.stride(1)},
			(int)centre.stride(0),
			(float)time, (float)tan_x, (float)tan_y,
			(float)(width / (2.0 * tan_x)), (float)(height / (2.0 * tan_y))
		};
		d.view_tensors.push_back(world_view);
		d.view_tensors.push_back(full_proj);
		d.view_tensors.push_back(centre);
	}
	d.parameters = parameters;
	d.rest = rest;
	d.levels = levels;
	d.row_ptr = row_ptr;
	d.smoothing = has_smoothing ? *smoothing : at::Tensor();
	d.version = d.currentVersion();
	const auto values = [&](const int i) { return static_cast<const float*>(parameters[i].data_ptr()); };
	const auto rotors = [&](const int i) { return static_cast<const float4*>(parameters[i].data_ptr()); };
	d.scene = {(int)P, values(0), values(1), values(2), values(3), rotors(4), rotors(5), values(6), values(7),
		static_cast<const float*>(rest.data_ptr()), static_cast<const uint8_t*>(levels.data_ptr()),
		static_cast<const int*>(row_ptr.data_ptr()), level_cap, (float)time_duration, (float)compact_box_mult,
		has_smoothing ? static_cast<const float*>(d.smoothing.data_ptr()) : nullptr, (float)mip_variance};
	if (new_background)
	{
		d.background = at::tensor(at::ArrayRef<float>(background.data(), 3)).to(device);
		CudaRasterizer::setRenderBackground(device.index(), background != std::array<float, 3>{});
	}
	d.image = {width, height, static_cast<const float*>(d.background.data_ptr()), background};

	const auto grow = [device](GrowingBuffer& buffer) -> Rasterizer::ResizeBuffer {
		return [&buffer, device](size_t n) { return buffer.reserve(n, device); };
	};
	const bool had_room = g_state.binning.bytes.defined();
	at::Tensor image;
	try
	{
		image = at::empty({B, 3, height, width}, onDevice(device, at::kFloat));
		const size_t tiles = (size_t)horizontalTiles(width) * verticalTiles(height);
		auto* const tile_orders = reinterpret_cast<uint32_t*>(g_tile_order.reserve(B * tiles * sizeof(uint32_t), device));
		d.result = Rasterizer::forward({grow(g_state.geometry), grow(g_state.binning), grow(g_state.image),
			grow(g_state.sample)}, d.cams, d.scene, d.image, static_cast<float*>(image.data_ptr()), tile_orders,
			device.index(), stream);
	}
	catch (const c10::OutOfMemoryError&)
	{
		image = at::Tensor();
		reset();
		if (!had_room)
			throw;
		// The guessed room is half as large again as the pairs. Without it, and without the old buffers, they may fit.
		return forward(views, height, width, depth_scale, parameters, rest, levels, row_ptr, level_cap, time_duration,
			compact_box_mult, background, smoothing, mip_variance);
	}
	catch (...)
	{
		reset();  // a pair count that never comes would block later draws
		throw;
	}
	d.drawn = true;
	return image;
}

// Waits for the pair count of the last draw. False: the image lacks pairs and has to be drawn again.
bool complete()
{
	TORCH_CHECK(g_draw.drawn, "nothing has been drawn");
	g_draw.drawn = false;  // stays so after an error: asked again, a faulty draw must not look complete
	const bool overflowed = Rasterizer::overflowed(g_draw.cams.B, g_draw.result.pair_slot);
	g_draw.drawn = true;
	return !overflowed;
}

std::vector<at::Tensor> differentiate(Draw& d, const at::Tensor& dL_dimage, const at::Device device,
	const cudaStream_t stream)
{
	const int B = d.cams.B, P = d.scene.P, W = d.image.width, H = d.image.height;
	// The loss is a mean over the views, so the FP16 range of one view needs another factor of about B.
	const float scale = pixelGradientScale(H * W) * (B > 2 ? 4.0f : (float)B);
	const size_t pairs = (size_t)B * 3 * pixel2Rows(H) * W;
	auto* const pair_gradients = reinterpret_cast<__half2*>(g_pair_gradients.reserve(pairs * sizeof(__half2), device));
	pairsFromImage(B * 3, W, H, scale, static_cast<const float*>(dL_dimage.data_ptr()), pair_gradients, stream);

	std::vector<at::Tensor> out;
	for (const at::Tensor& parameter : d.parameters)
		out.push_back(at::empty_like(parameter));
	out.push_back(at::empty_like(d.rest));
	out.push_back(at::empty({P}, onDevice(device, at::kFloat)));
	out.push_back(at::empty({P}, onDevice(device, at::kInt)));
	out.push_back(at::empty({P}, onDevice(device, at::kInt)));
	const auto values = [&](const int i) { return static_cast<float*>(out[i].data_ptr()); };
	const auto rotors = [&](const int i) { return static_cast<float4*>(out[i].data_ptr()); };
	const auto counts = [&](const int i) { return static_cast<int*>(out[i].data_ptr()); };
	const Gradients4D gradients = {values(0), values(1), values(2), values(3), rotors(4), rotors(5), values(6), values(7),
		values(8), values(9), counts(10), counts(11)};

	auto* const projected = reinterpret_cast<float*>(
		g_projected.reserve(projected_grads::atomicFloats(B, P) * sizeof(float), device));
	Rasterizer::backward(d.cams, d.scene, d.image, d.result.sort_capacity, d.result.bucket_word,
		{g_state.geometry.data(), g_state.binning.data(), g_state.image.data(), g_state.sample.data()},
		reinterpret_cast<const uint32_t*>(pair_gradients), scale, projected, gradients, device.index(), stream);
	d.parameters.clear();  // densification replaces them: they must not stay allocated until the next draw
	d.view_tensors.clear();
	d.rest = d.levels = d.row_ptr = d.smoothing = at::Tensor();
	return out;
}

// Gradients of the parameters in the order of kValues, of the rest rows, then |dL / d(screen position)| summed over the
// views, the number of views that draw the Gaussian, and its largest screen radius.
std::vector<at::Tensor> backward(const at::Tensor& dL_dimage)
{
	at::NoGradGuard no_grad;
	Draw& d = g_draw;
	TORCH_CHECK(d.drawn, "nothing has been drawn");
	TORCH_CHECK(!d.differentiated, "the backward pass uses up what the draw left: draw again");
	const at::Device device = d.parameters[0].device();
	requireInput(dL_dimage, device, at::kFloat, (int64_t)d.cams.B * 3 * d.image.height * d.image.width,
		"the image gradient");
	TORCH_CHECK(d.version == d.currentVersion(), "a parameter or camera has changed since the draw: draw again");
	const c10::cuda::CUDAGuard guard(device);
	cudaGetLastError();
	const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index());
	TORCH_CHECK(stream == g_stream, "the backward pass has to run on the CUDA stream of its draw");
	d.differentiated = true;
	try
	{
		return differentiate(d, dL_dimage, device, stream);
	}
	catch (...)
	{
		reset();  // the next draw would fit into the room it has, but its gradients would not find memory either
		throw;
	}
}

at::Tensor count_blended(const at::Tensor& mask)
{
	at::NoGradGuard no_grad;
	const Draw& d = g_draw;
	TORCH_CHECK(d.drawn, "nothing has been drawn");
	TORCH_CHECK(!d.differentiated, "the backward pass uses up what the draw left: draw again");
	const at::Device device = d.parameters[0].device();
	const int64_t B = d.cams.B, H = d.image.height, W = d.image.width, P = d.scene.P;
	TORCH_CHECK(mask.defined() && mask.device() == device
		&& (mask.scalar_type() == at::kBool || mask.scalar_type() == at::kByte)
		&& mask.is_contiguous() && mask.dim() == 3
		&& mask.size(0) == B && mask.size(1) == H && mask.size(2) == W,
		"mask must be a contiguous bool or uint8 tensor of shape (", B, ", ", H, ", ", W, ") on ", device,
		", got ", mask.scalar_type(), " ", mask.sizes(), " on ", mask.device());
	const c10::cuda::CUDAGuard guard(device);
	cudaGetLastError();
	const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index());
	TORCH_CHECK(stream == g_stream, "count_blended has to run on the CUDA stream of its draw");
	at::Tensor counts = at::empty({B, P}, onDevice(device, at::kInt));
	Rasterizer::countBlended(d.cams.B, d.scene.P, d.image.width, d.image.height, d.result.sort_capacity,
		{g_state.geometry.data(), g_state.binning.data(), g_state.image.data(), g_state.sample.data()},
		static_cast<const uint8_t*>(mask.data_ptr()), static_cast<int*>(counts.data_ptr()), stream);
	return counts;
}

at::Tensor drawn()
{
	at::NoGradGuard no_grad;
	const Draw& d = g_draw;
	TORCH_CHECK(d.drawn, "nothing has been drawn");
	TORCH_CHECK(!d.differentiated, "the backward pass uses up what the draw left: draw again");
	const at::Device device = d.parameters[0].device();
	const c10::cuda::CUDAGuard guard(device);
	cudaGetLastError();
	const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index());
	TORCH_CHECK(stream == g_stream, "drawn has to run on the CUDA stream of its draw");
	at::Tensor out = at::empty({(int64_t)d.cams.B, (int64_t)d.scene.P}, onDevice(device, at::kBool));
	Rasterizer::drawn(d.cams.B, d.scene.P,
		{g_state.geometry.data(), g_state.binning.data(), g_state.image.data(), g_state.sample.data()},
		static_cast<bool*>(out.data_ptr()), stream);
	return out;
}

// Frees the buffers and forgets the learned pair capacity.
void reset()
{
	CudaRasterizer::resetRasterizerState();  // waits for the kernels that use the buffers
	g_draw = {};
	g_state = {};
	g_pair_gradients = g_projected = g_tile_order = {};
}

// The same for the caller, who also gives up a report of the kernels that has not been read.
void release()
{
	reset();
	CudaRasterizer::dropFault();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
	m.attr("MAX_VIEWS") = kMaxBatchViews;
	m.def("forward", &forward);
	m.def("complete", &complete);
	m.def("backward", &backward);
	m.def("count_blended", &count_blended);
	m.def("drawn", &drawn);
	m.def("release", &release);
}
