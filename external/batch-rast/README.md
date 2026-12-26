# Batch rasterizer for 4D Gaussians

Multi-view 4D Gaussian CUDA rasterizer (`diff_gaussian_rasterization_batch`) used by Flash4DGS for training, evaluation, and inference. It draws up to 4 views of a training step in a single pass and returns gradients of the raw 4D parameters. It also draws single views with gradients (`batch_render.render`), counts the pixels that blend each Gaussian (`count_blended`), supports the 2D and 3D Mip filters, and provides a frozen draw for inference (`batch_render.freeze`). `train.py` and `gaussian_renderer/` use this module directly.

The blending core (tile binning, sorting, FP16 blending, and its backward pass) comes from [InstantGS](https://github.com/jonggul2/InstantGS), commit `e2a14b9` (Apache-2.0). The 4D projection with its derivatives, the 4DSH colours, the pixel counting, and the Python wrappers were written for this project. The thresholds (temporal cutoff `0.05`, near plane `0.2`, default `0.3` px filter, tile test with `compact_box_mult`, alpha limits `1/255` and `0.99`, stop transmittance `1e-4`) match the kernel of release v1.0 so that a model trained with either edition can be drawn with the other.

## Use

```python
import diff_gaussian_rasterization_batch as batch

views = batch.camera_views(cameras, "cuda")           # no copy: the kernels read the camera matrices on GPU
images = batch.draw(views, H, W, [xyz, t, scaling, scaling_t, rotation, rotation_r, opacity, features_dc],
                    rest, levels, row_ptr, level_cap, time_duration, mult, depth_scale, background)
loss(images).backward()
gradients, rest_gradient, statistics = batch.backward(images)
if not batch.complete():
    ...                                               # pair room was too small: draw again, the room has grown
```

The parameters are the raw optimizer tensors. `rest`, `levels`, and `row_ptr` are the packed SH rows of `GaussianModel.csa_compact_sh()` (or dense/packed rows prepared by `batch_render.sh_rows()`). `statistics` (`ViewStatistics(screen_norm, views, radii)`) holds what densification reads.

Additional entry points:

- `batch.draw(..., smoothing=, mip_variance=)`: optional per-Gaussian 3D smoothing standard deviation and 2D Mip variance in pixels².
- `batch.count_blended(images, mask)`: per-view count of marked pixels in which each Gaussian was blended (`int32 (views, P)`), before `backward()`.
- `batch.drawn(images)`: per-view visibility mask of each Gaussian (`bool (views, P)`), before `backward()`.
- `batch.release()`: synchronizes, frees cached device buffers, forgets the learned pair capacity, and clears unread faults.
- `batch_render.render(camera, model, pipe, background, ...)`: single-view draw with the signature and return dictionary of `gaussian_renderer.render`, including `override_color`, pruning counts (`metric_map`, `get_flag`), and allocator probes (`csa_probe_next_band`). Works with `loss.backward()` and `torch.autograd.grad` for dense, compact, and packed SH storage.
- `batch_render.freeze(model, pipe, background, ...)`: prepares static model tensors once (packing active SH rows when given a dense model with levels) and returns an autograd-free `render_one(camera)` callable.
- `batch_step.BatchStep`: runs one multi-view training step (`L1 + fused-ssim`), splitting batches larger than `MAX_VIEWS` (4) into parts of at most 4 whose gradients and statistics are accumulated. Supports `uint8` or `float32` ground-truth photos, optional `alpha_mask`, per-camera `camera_tone`, and dense, compact, or packed SH storage. Requires `fused-ssim`.

## Build and test

Requires Linux, `nvcc` from CUDA 12.3 to 12.9 (tested with CUDA 12.8), `setuptools`, and a GPU of compute capability 8.0 (Ampere) or newer.

```bash
export TORCH_CUDA_ARCH_LIST="8.9"                     # optional if a CC >= 8.0 GPU is visible; required otherwise
cd external/batch-rast && python setup.py build_ext --inplace && cd ../..

python external/batch-rast/test_render_contract.py    # CPU only, no built kernel needed
python external/batch-rast/test_kernel.py             # GPU (CC >= 8.0), built kernel, and fused-ssim
```

`setup.py` builds the `diff_gaussian_rasterization_batch` package (`diff_gaussian_rasterization_batch._C`) in place; `gaussian_renderer/__init__.py` adds `external/batch-rast/` to `sys.path` automatically.

`test_render_contract.py` checks `batch_render`, `camera_views`, and `BatchStep` on CPU against a small differentiable stand-in. `test_kernel.py` runs 18 CUDA checks (pass check names on the command line to run a subset) against a double-precision reference renderer: multi-view, lens/size, thin-splat, crowd/opaque/deep-tile, lifetime, and large-splat precision; depth ordering and `depth_scale` invariance; densification statistics; blended pixel counts and camera layouts; 2D and 3D Mip filters; render/freeze settings; packed CSR storage; frozen lifecycle; pair-room overflow recovery; memory growth and OOM cleanup; empty scenes; error handling and crowd limits; and `BatchStep`. Neither test requires the kernel of release v1.0.

## Precision and differences from the kernel of release v1.0

On two trained 7k N3DV models (4 views at 1352×1014, same image gradient, RTX 4090), compared against the kernel of release v1.0:

| Metric | `sear_steak` | `coffee_martini` |
|---|---:|---:|
| Gaussians | 449,079 | 664,650 |
| Colour values, mean / max difference | 1.7e-4 / 0.010 | 1.9e-4 / 0.024 |
| PSNR against photos, change per view | -0.0037 to +0.0010 dB | -0.0009 to +0.0017 dB |
| Gradients, sum of differences / sum of values | 0.07% (rest) to 0.57% (scaling) | 0.07% (rest) to 0.33% (scaling) |
| Forward + backward, kernel of release v1.0 (4 renders) | 9.3 ms | 11.6 ms |
| Forward + backward, this kernel | 1.5 ms | 1.9 ms |

Where the two kernels differ:

- **FP16 blending**: Colours, opacities, and transmittances are stored in FP16, which causes the small mean difference above. Against double precision on windows of those two models, a single Gaussian's gradient has 0.2% median error (vs 0.002% in release v1.0), and 1–2% of Gaussians differ by more than 10% (vs at most 0.3%). Behind splats leaving less than 0.3% transmittance the error is 6–9%. Faint Gaussians also lose precision (0.1–0.2% summed position-gradient difference at opacity 0.5, 1–2% at opacity 0.01 after reset), without bias. The maximum alpha 0.99 rounds to 0.99023 in FP16, leaving 2.3% less transmittance behind a saturated splat.
- **Tile-edge rounding**: Both kernels bin a Gaussian only into tiles touched by its ellipse shrunk by `compact_box_mult`, where edge opacity can still be ~6%. Because this kernel tests the tile boundary in FP16, a few tiles are included by only one kernel (26 and 48 of 21,760 tiles above differed by more than 0.005).
- **Long thin splats**: Storing the conic as its Cholesky factor keeps gradients accurate on needles. Across 40 random scenes, splats with axis ratio above 100 have 0.3% median scale-gradient error (at most 0.8%) against double precision here, versus 30% median (up to 200%) in the kernel of release v1.0.
- **Long-lived Gaussians**: Evaluating conditional 3D covariance without subtracting large terms avoids catastrophic cancellation when a Gaussian's temporal scale greatly exceeds the sequence duration. At 300× sequence length the image / gradient errors against double precision are 0.0001 / 0.1% here versus 0.011 / 20% in release v1.0 (where models such as Technicolor `Birthday` could drop visible long-lived Gaussians, shifting single pixels by up to 0.49).
- **Clamped rays**: For Gaussians centred beyond 1.3× the frustum half-extent, this kernel takes the exact derivative of the clamped projection (0.3–0.6% gradient error vs 6–20% in release v1.0, which doubled the depth term).
- **Mip filters on needles**: Avoiding small additive constants on determinants keeps mean image error with both filters at 0.00015 on needles versus 0.0022 in release v1.0.

Full-edition training quality and timing comparisons with release v1.0 are reported in the repository root README.

## Frames per second

On the six 7k N3DV models of this edition, `scripts/benchmark_fps.py MODEL --iteration 7000 --cps 1 --frozen 1` (1352×1014, RTX 4090) averages 3,266 FPS, while the kernel of release v1.0 draws the same models at 1,902 FPS (both without the wake-up described below).

Per-mode comparison on six 7k N3DV models at full GPU clock, timed one frame at a time between `torch.cuda.synchronize()` calls (RTX 4090, 1352×1014):

| Mean of the six N3DV scenes | Kernel of release v1.0 | This kernel | Faster by | Least of the scenes |
|---|---:|---:|---:|---:|
| `freeze()`, cameras drawn before | 1,867 | 3,333 | 1.79× | 1.68× |
| `freeze()`, new camera each frame | 1,905 | 3,353 | 1.76× | 1.63× |
| `render()`, cameras drawn before, packed storage | 945 | 2,519 | 2.67× | 2.55× |
| `render()`, cameras drawn before, dense storage | 717 | 2,453 | 3.42× | 2.73× |
| `render()`, new camera each frame, packed storage | 951 | 2,600 | 2.74× | 2.60× |
| `render()`, new camera each frame, dense storage | 718 | 2,505 | 3.49× | 2.76× |

Other datasets (10k–15k models, packed storage with `freeze()`, full clock, mean of two or more runs on RTX 4090):

| Dataset | Scenes | Resolution | Gaussians | Kernel of release v1.0 | This kernel | Faster by | Least of the scenes |
|---|---:|---:|---|---:|---:|---:|---:|
| MeetRoom | 3 | 1280×720 | 401k–869k | 2,418 | 4,780 | 1.98× | 1.72× |
| Technicolor | 5 | 2048×1088 | 178k–736k | 1,745 | 3,240 | 1.86× | 1.68× |
| VRU | 2 | 1920×1080 | 590k–607k | 1,307 | 2,381 | 1.82× | 1.79× |
| D-NeRF | 8 | 400×400 | 35k–163k | 2,281 | 7,766 | 3.40× | 2.89× |

An idle GPU runs at a fraction of its clock, and the driver raises the clock only when the card looks busy. The four N3DV, MeetRoom, and VRU models we tried wake it within 0.4 s. Small models may not: drawn from a sleeping card for 2.5 s, one frame at a time, the eight D-NeRF models left it at the low clock in 18 of 24 runs with this kernel (940–1,700 FPS) and in 5 of 24 with the kernel of release v1.0 (380–490 FPS). `scripts/benchmark_fps.py` therefore keeps the GPU busy for one second before each timed pass. Other timing code has to do the same, or compare kernels in the same p-state (`nvidia-smi --query-gpu=pstate`).

At a 60 FPS viewer cadence (where the card stays in a low-power state), a frame took 4.8–4.9 ms on `sear_steak` (8.4–8.9 ms in release v1.0) and 7.1–7.2 ms on `coffee_martini` (6.5–8.7 ms in release v1.0).

## Limits

- **One draw at a time**: The module holds state for the last `draw()` until one `backward()` consumes it; differentiating an older draw or differentiating twice raises. The same applies to `batch_render.render()`: call backward before drawing another view. Modifying a parameter or camera tensor in place between `draw()` and `backward()` also raises (changes through `.data` are not tracked). `backward()` must run on the CUDA stream of its draw; drawing on a different stream waits for the GPU first.
- **`batch_render.render()` scope**: Tracks background tensor identity and version counter (changes via `.data` are not noticed). Does not draw depth maps or static 3D models (`gaussian_dim == 4` required).
- **Buffer lifetime**: Device buffers stay allocated until `release()`. An out-of-memory failure releases them and retries once without the 50% pair-capacity reserve.
- **Batch, basis, and device**: At most 4 views (`MAX_VIEWS`) of one image size per `draw()` (`BatchStep` splits larger batches); spatial SH degree up to 3 plus 2 temporal blocks (levels `0..5`); one GPU per process.
- **Loss scaling in FP16 backward**: For raw `batch.draw()` / `batch.backward()`, the loss must be a mean over pixels. Precision is stable from 1/16× to 4096× the gradient of a mean absolute error; above ~10,000× the FP16 sums overflow and raise an exception. Below 1/16× gradients lose precision silently (3% error at 1/256×, 11% at 1/1,000×, zero at 1/10,000×). Scale such a loss by a constant and divide the resulting gradients and `statistics.screen_norm` by it. (`batch_render.render()` rescales pixel gradients automatically in its autograd wrapper.)
- **Colour range**: The scaling bounds above assume colours up to 1.0 and tighten in proportion for brighter colours (MSE overflows around colours of 70–100). A bucket's added contribution to a pixel must stay below 511 (colours below 500 always do); above that a pixel can become infinite without raising.
- **Tile and pair caps**: A pixel blends at most the first 131,070 Gaussians of its 16×16 tile in depth order, and one draw accepts at most 268 million tile–Gaussian pairs. Exceeding either raises an exception.

Kernel faults (gradient overflow or tile-depth limit) are written asynchronously to mapped host memory and raised at the latest on `complete()` of the next draw (call `torch.cuda.synchronize()` before `complete()` to check immediately). A fault raises once and ends the draw; a subsequent `complete()` reports that nothing has been drawn. `release()` waits for the GPU and discards any unread fault.

## Changes to the InstantGS files

`instantgs/common/` and `instantgs/rasterizer/` retain only the rasterizer training path; InstantGS's optimizer, losses, densification, viewer, and binding are omitted. The remaining files were modified as follows:

- Projection takes 4D Gaussians sliced at each view's timestamp (`fourd/gaussian4d.cuh`). Camera matrices stay on the GPU so a new camera never stalls the stream. Opacities and their gradients are stored per view. Batch size is capped at 4 views instead of 8.
- Pairs are emitted per 16×16 walk tile (`WALK_Y = 16`) to match the coverage of the kernel of release v1.0 under `compact_box_mult < 1`, while blending runs on 16×8 tiles. Depth encoding is monotonic (never places a larger depth ahead of a smaller one), and ties within a depth bucket are ranked by exact FP32 depth rather than Gaussian index.
- Each 2D conic is packed as its Cholesky factor (`s, w, t`) in FP16, and the backward pass accumulates moments in that basis to preserve thin-splat gradients.
- Forward colours are summed in FP32 (bucket checkpoints in FP16) into an FP32 output image. Per-pixel alpha is capped at `0.99` and skipped below `1/255`.
- Bucket checkpoints store the colour behind the bucket divided by remaining transmittance, summed from the back, avoiding cancellation behind opaque splats.
- Blending stops before any splat that would drop transmittance below `1e-4`, preventing FP16 transmittance underflow to zero.
- Split-tile segments scale their colour by the transmittance ahead of them.
- Pair-room capacity decays over recent draws and shrinks buffers that exceed 4× the needed size. OOM retries once without the 50% reserve. Pair-count wrap beyond 2³² is detected.
- Background colour is passed as an argument to the backward kernel rather than held in a device global.
- Tile quadratic evaluation is factored into `rasterizer/tile_power.cuh` so pixel counting (`rasterizer/count.cu`, new) uses the exact same inclusion test as forward blending.
- Asynchronous fault checks for gradient range and tile depth are added.

## Origin and licences

`LICENSE.InstantGS` (Apache-2.0) covers the adapted files from InstantGS (`https://github.com/jonggul2/InstantGS`, commit `e2a14b9`): all files in `instantgs/common/` and all files in `instantgs/rasterizer/` except `count.cu`.

All other files in this folder were written for this project.
