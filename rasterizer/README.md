# Batch rasterizer for 4D Gaussians

Multi-view 4D Gaussian CUDA rasterizer (`diff_gaussian_rasterization_batch`) used by Flash4DGS for training, evaluation, and inference. It draws up to 4 views of a training step in a single pass and returns gradients of the raw 4D parameters. It also draws single views with gradients (`batch_render.render`), counts the pixels that blend each Gaussian (`count_blended`), supports the 2D and 3D Mip filters, and provides a frozen draw for inference (`batch_render.freeze`). `train.py` and `flash4dgs/rendering/` use this module directly.

The blending core (tile binning, sorting, FP16 blending, and its backward pass) comes from [InstantGS](https://github.com/jonggul2/InstantGS), commit `e2a14b9` (Apache-2.0). The 4D projection with its derivatives, the 4DSH colours, the pixel counting, and the Python wrappers were written for this project. The thresholds (temporal cutoff `0.05`, near plane `0.2`, default `0.3` px filter, tile test with `compact_box_mult`, alpha limits `1/255` and `0.99`, stop transmittance `1e-4`) are those of the paper's kernel, so models trained with either one can be drawn with the other.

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
- `batch_render.render(camera, model, pipe, background, ...)`: single-view draw with the signature and return dictionary of `flash4dgs.rendering.renderer.render`, including `override_color`, pruning counts (`metric_map`, `get_flag`), and allocator probes (`csa_probe_next_band`). Works with `loss.backward()` and `torch.autograd.grad` for dense, compact, and packed SH storage.
- `batch_render.freeze(model, pipe, background, ...)`: prepares static model tensors once (packing active SH rows when given a dense model with levels) and returns an autograd-free `render_one(camera)` callable.
- `batch_step.BatchStep`: runs one multi-view training step (`L1 + fused-ssim`), splitting batches larger than `MAX_VIEWS` (4) into parts of at most 4 whose gradients and statistics are accumulated. Supports `uint8` or `float32` ground-truth photos, optional `alpha_mask`, per-camera `camera_tone`, and dense, compact, or packed SH storage. Requires `fused-ssim`.

## Build and test

Requires Linux, `nvcc` from CUDA 12.3 to 12.9 (tested with CUDA 12.8), `setuptools`, and a GPU of compute capability 8.0 (Ampere) or newer.

```bash
export TORCH_CUDA_ARCH_LIST="8.9"                     # optional if a CC >= 8.0 GPU is visible; required otherwise
cd rasterizer && python setup.py build_ext --inplace && cd ..

python rasterizer/test_render_contract.py    # CPU only, no built kernel needed
python rasterizer/test_kernel.py             # GPU (CC >= 8.0), built kernel, and fused-ssim
```

`setup.py` builds the `diff_gaussian_rasterization_batch` package (`diff_gaussian_rasterization_batch._C`) in place; `flash4dgs/rendering/renderer.py` adds `rasterizer/` to `sys.path` automatically.

`test_render_contract.py` checks `batch_render`, `camera_views`, and `BatchStep` on CPU against a small differentiable stand-in. `test_kernel.py` runs 18 CUDA checks (pass check names on the command line to run a subset) against a double-precision reference renderer: multi-view, lens/size, thin-splat, crowd/opaque/deep-tile, lifetime, and large-splat precision; depth ordering and `depth_scale` invariance; densification statistics; blended pixel counts and camera layouts; 2D and 3D Mip filters; render/freeze settings; packed CSR storage; frozen lifecycle; pair-room overflow recovery; memory growth and OOM cleanup; empty scenes; error handling and crowd limits; and `BatchStep`.

## Precision

Errors against a double-precision reference:

- **FP16 blending**: Colours, opacities, and transmittances are stored in FP16. On windows of two trained N3DV models a single Gaussian's gradient has 0.2% median error, and 1–2% of Gaussians differ by more than 10%. Behind splats leaving less than 0.3% transmittance the error is 6–9%. Faint Gaussians also lose precision (0.1–0.2% summed position-gradient difference at opacity 0.5, 1–2% at opacity 0.01 after reset), without bias. The maximum alpha 0.99 rounds to 0.99023, leaving 2.3% less transmittance behind a saturated splat.
- **Tile edges**: A Gaussian is binned only into tiles touched by its ellipse shrunk by `compact_box_mult`, where edge opacity can still be about 6%. The tile test runs in FP16.
- **Long thin splats**: The conic is stored as its Cholesky factor, which keeps gradients accurate on needles. Across 40 random scenes, splats with axis ratio above 100 have 0.3% median scale-gradient error (at most 0.8%).
- **Long-lived Gaussians**: The conditional 3D covariance is computed without subtracting large terms. At 300× the sequence length the image / gradient errors are 0.0001 / 0.1%.
- **Clamped rays**: For Gaussians centred beyond 1.3× the frustum half-extent, the kernel takes the exact derivative of the clamped projection (0.3–0.6% gradient error).
- **Mip filters on needles**: The mean image error with both filters is 0.00015.

## Speed

Frames per second on one RTX 4090 at full clock, one frame at a time between `torch.cuda.synchronize()` calls:

| Models | Resolution | Gaussians | Mode | FPS |
|---|---:|---:|---|---:|
| Neural 3D Video, 6 scenes | 1352×1014 | 451k–734k | `freeze()` | 3,333 |
| | | | `render()`, packed storage | 2,519 |
| | | | `render()`, dense storage | 2,453 |
| MeetRoom, 3 scenes | 1280×720 | 401k–869k | `freeze()` | 4,780 |
| Technicolor, 5 scenes | 2048×1088 | 178k–736k | `freeze()` | 3,240 |
| VRU, 2 scenes | 1920×1080 | 590k–607k | `freeze()` | 2,381 |
| D-NeRF, 8 scenes | 400×400 | 35k–163k | `freeze()` | 7,766 |

Forward and backward of 4 views at 1352×1014 take 1.5 ms on `sear_steak` (449k Gaussians) and 1.9 ms on `coffee_martini` (665k).

An idle GPU runs at a fraction of its clock, and small models may not wake it: drawn from a sleeping card, the eight D-NeRF models stayed at 940–1,700 FPS in 18 of 24 runs. `scripts/benchmark_fps.py` therefore keeps the GPU busy for one second before each timed pass; other timing code has to do the same. At 60 FPS in a viewer, where the card stays in a low-power state, a frame takes 4.8–4.9 ms on `sear_steak` and 7.1–7.2 ms on `coffee_martini`.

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

`csrc/common/` and `csrc/rasterizer/` retain only the rasterizer training path; InstantGS's optimizer, losses, densification, viewer, and binding are omitted. The remaining files were modified as follows:

- Projection takes 4D Gaussians sliced at each view's timestamp (`fourd/gaussian4d.cuh`). Camera matrices stay on the GPU so a new camera never stalls the stream. Opacities and their gradients are stored per view. Batch size is capped at 4 views instead of 8.
- Pairs are emitted per 16×16 walk tile (`WALK_Y = 16`) to match the coverage of the paper's kernel under `compact_box_mult < 1`, while blending runs on 16×8 tiles. Depth encoding is monotonic (never places a larger depth ahead of a smaller one), and ties within a depth bucket are ranked by exact FP32 depth rather than Gaussian index.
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

`LICENSE.InstantGS` (Apache-2.0) covers the adapted files from InstantGS (`https://github.com/jonggul2/InstantGS`, commit `e2a14b9`): all files in `csrc/common/` and all files in `csrc/rasterizer/` except `count.cu`.

All other files in this folder were written for this project and are under the repository's licence, also Apache-2.0.
