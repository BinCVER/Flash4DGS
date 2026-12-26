<h1 align="center">
  Flash4DGS: Fast and Compact 4D Gaussian<br>Splatting for Dynamic Scene Rendering
</h1>

<p align="center">
  <b>Accepted to ICLR 2027</b>
</p>

<p align="center">
  <a href="https://edhuang1.github.io/">Guoxi Huang</a><sup>1,2</sup> &nbsp;·&nbsp;
  Ge Gao<sup>1</sup> &nbsp;·&nbsp;
  Zipeng Qi<sup>3</sup> &nbsp;·&nbsp;
  Haoran Wang<sup>1</sup> &nbsp;·&nbsp;
  Zeke Xie<sup>4</sup> &nbsp;·&nbsp;
  Nantheera Anantrasirichai<sup>1</sup>
  <br>
  <sup>1</sup>University of Bristol &nbsp;&nbsp;
  <sup>2</sup>Aston University &nbsp;&nbsp;
  <sup>3</sup>XYZ Embodied AI &nbsp;&nbsp;
  <sup>4</sup>HKUST (Guangzhou)
</p>

<h3 align="center">
  <a href="https://bincver.github.io/Flash4DGS/">Project Page</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://bincver.github.io/Flash4DGS/viewer/">4D WebGL2 Studio</a>
</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.30011"><img src="https://img.shields.io/badge/arXiv-2612.30011-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/laputazz/Flash4DGS"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?labelColor=333333" alt="Hugging Face Models"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge-link?eval=54766"><img src="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge.svg?eval=54766&live=1" alt="Papers with Code: #1 on VRU"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge-link?eval=54763"><img src="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge.svg?eval=54763&live=1" alt="Papers with Code: #2 on Neural 3D Video"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="Flash4DGS Teaser" width="100%">
</p>

**Flash4DGS** learns per-Gaussian angular–temporal appearance capacity for explicit 4D Gaussian Splatting by requiring every proposed 4D spherical-harmonic (4DSH) band addition to pass joint rendering verification before activation. Starting from DC base color only, **zero-point band probing** measures each candidate band's transmittance-weighted loss gradient without altering the current render; **multi-view gradient agreement** filters candidates and scales bounded steps; and **rendering-verified band activation** tests fixed joint updates across two disjoint observation sets excluded from proposal construction. Paired with **Compact Prefix Storage (CPS)** and our fused CUDA 4D inference rasterizer, Flash4DGS skips **93.6%** of non-DC 4DSH rows on Neural 3D Video—improving PSNR while rendering at **1,841 FPS** in **71 MB** after **6.4 minutes** of training on one RTX 4090.

**The code on this branch is faster than the code of the paper.** On the six Neural 3D Video scenes it trains in **83 s** instead of 365 s and renders at **3,266 FPS** instead of 1,902 FPS, with the same quality on the same machine ([results](#this-edition-n3dv), [differences](#differences-from-release-v10)). The code of the paper stays available as release [`v1.0`](https://github.com/BinCVER/Flash4DGS/tree/v1.0).

---

## Highlights Across Benchmarks

### Release v1.0 (paper)

All standardized numbers below were produced with release v1.0 on a single NVIDIA RTX 4090 (24 GB):

| Benchmark | Resolution | Iters | PSNR (dB) ↑ | LPIPS ↓ | Speed (FPS) ↑ | CPS Size (MB) ↓ | Active Non-DC Rows ↓ | Train Time ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Neural 3D Video** (6 scenes) | 1352×1014 | 7k | **32.34** | 0.046 | **1,841** | **71** | **6.4%** | **6.4 min** |
| *└ Uniform 4DSH (7k / 30k)* | 1352×1014 | 7k / 30k | 31.48 / 31.68 | 0.049 / 0.047 | 395 / 312 | 342 / 714 | 100% | 5.9 / 49 min |
| **MeetRoom** (3 scenes) | 1280×720 | 7k | **32.32** | **0.042** | **2,377** | **46** | **3.8%** | **4.5 min** |
| **Technicolor** (5 scenes) | 2048×1088 | 20k | **33.79** | 0.072 | **1,135** | **211** | **24.2%** | **28.4 min** |
| **VRU Basketball** (2 scenes) | 1920×1080 | 7k | **29.18** | 0.080 | **875** | **88** | **7.6%** | **8.3 min** |

### This edition (N3DV)

Measured on one NVIDIA RTX 4090 (24 GB) under Linux (WSL2) with Python 3.12, PyTorch 2.11, and CUDA 12.8, one run at a time: six N3DV scenes trained with `scripts/train_n3dv.sh` (7,000 iterations, 4 views per step, mean of 3 seeds; seed 0 training-loop time without data loading or final evaluation; quality scored with the kernel of release v1.0 for paper comparability; FPS via `scripts/benchmark_fps.py MODEL --iteration 7000 --cps 1 --frozen 1` at 1352×1014, measured before the script woke the GPU first; it now reads 3–13% higher).

| Scene | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | Train time ↓ | FPS ↑ |
|---|---|---|---|---|---|---|
| coffee_martini | 28.88 | 0.9185 | 0.0715 | 671,478 | 93 s | 2,627 |
| cook_spinach | 33.61 | 0.9567 | 0.0389 | 612,553 | 80 s | 3,404 |
| cut_roasted_beef | 34.16 | 0.9589 | 0.0381 | 596,508 | 80 s | 3,408 |
| flame_salmon | 29.21 | 0.9255 | 0.0664 | 733,909 | 91 s | 2,910 |
| flame_steak | 34.17 | 0.9627 | 0.0312 | 554,185 | 79 s | 3,566 |
| sear_steak | 34.17 | 0.9640 | 0.0298 | 451,130 | 76 s | 3,679 |
| **Mean** | **32.37** | **0.9477** | **0.0460** | **603,294** | **83 s** | **3,266** |

Quality matches the paper's models (32.34 dB) within the spread of repeated runs (two runs of the same code with the same seed differ by up to 0.37 dB on one scene because GPU sums are not ordered). Mean training time across the six N3DV scenes is 83 s (the training code of the paper takes 365 s on the same machine, measured the same way), and mean speed with the paper benchmark script is 3,266 FPS (the kernel of release v1.0 draws the same models at 1,902 FPS).

### This edition (other data sets)

One scene of each other dataset trained with its launcher (seed 0) on the same machine, next to the same recipe with the kernel of release v1.0. The comparison runs already use the faster training loop of this edition (fused optimizer with a compact SH step, cheaper frame upload and logging); release v1.0 itself takes longer:

| Scene, iterations | Trained with | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | Train time ↓ |
|---|---|---|---|---|---|---|
| MeetRoom discussion, 7k | this edition | 32.02 | 0.9542 | 0.0406 | 679,782 | 60 s |
| MeetRoom discussion, 7k | kernel of v1.0 | 32.02 | 0.9539 | 0.0403 | 679,442 | 126 s |
| VRU dg, 7k | this edition | 28.29 | 0.9001 | 0.1061 | 704,317 | 116 s |
| VRU dg, 7k | kernel of v1.0 | 28.11 | 0.9002 | 0.1057 | 705,850 | 204 s |
| Technicolor Painter, 20k | this edition | 36.92 | 0.9384 | 0.0756 | 514,109 | 384 s |
| Technicolor Painter, 20k | kernel of v1.0 | 36.91 | 0.9383 | 0.0755 | 524,883 | 634 s |
| D-NeRF hook, 15k | this edition | 31.93 | 0.9745 | 0.0159 | 124,224 | 70 s |
| D-NeRF hook, 15k | kernel of v1.0 | 31.87 | 0.9743 | 0.0162 | 128,592 | 320 s |

On VRU `dg` three seeds were run on each side: 28.19 dB on average for this edition (28.11 to 28.29) and 28.24 dB for the kernel of release v1.0 (28.11 to 28.45).

---

## Pretrained Checkpoints (Open Weights)

All 16 release v1.0 checkpoints across Neural 3D Video, MeetRoom, Technicolor, and VRU Basketball are available on [**🤗 Hugging Face Hub (`laputazz/Flash4DGS`)**](https://huggingface.co/laputazz/Flash4DGS) (per-scene unpacked folders with lossless `cps_export.npz`) and [**GitHub Releases (`v1.0`)**](https://github.com/BinCVER/Flash4DGS/releases/tag/v1.0). This edition reads the same model folders. Two models trained with the code of release v1.0 (D-NeRF `hook`, MeetRoom `discussion`) gave the same scores in both editions (difference below 0.01 dB); the released archives themselves were not tried:

| Archive | Scenes | Iters | Mean PSNR | Mean FPS | Mean CPS Size |
|---|---|---:|---:|---:|---:|
| [`flash4dgs-n3dv-7k.zip`](https://github.com/BinCVER/Flash4DGS/releases/download/v1.0/flash4dgs-n3dv-7k.zip) | `coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon`, `flame_steak`, `sear_steak` | 7,000 | 32.34 dB | 1,841 FPS | 71 MB |
| [`flash4dgs-meetroom-7k.zip`](https://github.com/BinCVER/Flash4DGS/releases/download/v1.0/flash4dgs-meetroom-7k.zip) | `discussion`, `trimming`, `vrheadset` | 7,000 | 32.32 dB | 2,377 FPS | 46 MB |
| [`flash4dgs-technicolor-20k.zip`](https://github.com/BinCVER/Flash4DGS/releases/download/v1.0/flash4dgs-technicolor-20k.zip) | `Birthday`, `Fabien`, `Painter`, `Theater`, `Train` | 20,000 | 33.79 dB | 1,135 FPS | 211 MB |
| [`flash4dgs-vru-7k.zip`](https://github.com/BinCVER/Flash4DGS/releases/download/v1.0/flash4dgs-vru-7k.zip) | `dg`, `gz` | 7,000 | 29.18 dB | 875 FPS | 88 MB |

---

## Repository Structure

| Path | Description |
|---|---|
| `train.py`, `render.py`, `metrics.py` | 4D training entry point, held-out view renderer, and offline SSIM / PSNR / VGG16-LPIPS evaluator |
| `render_backend.py` | Loads `backend_config.json`, resolves the rendering backend and tile multiplier, and restores saved prefix band levels |
| `training/` | Training-loop controllers: option resolution (`options.py`), densification and pruning (`densify.py`), appearance growth (`growth.py`), opacity schedule (`opacity.py`), rig guard (`rig.py`), camera tone (`tone.py`), run records (`records.py`), checkpoint resume (`resume.py`), and VRAM watchdog (`vram.py`) |
| `external/batch-rast/` | Multi-view 4D CUDA batch rasterizer (`diff_gaussian_rasterization_batch`), single-view/frozen wrapper (`batch_render.py`), multi-view training step (`batch_step.py`), and kernel tests |
| `gaussian_renderer/` | Python rendering and frozen-inference facade over `external/batch-rast/` |
| `scene/` | Dynamic scene and camera loaders (`__init__.py`, `cameras.py`, `dataset_readers.py`, `gt_upload.py`), 4D Gaussian model (`gaussian_model.py`, `sh_storage.py`, `sh_packed.py`, `packed_state.py`, `rig_guard.py`), verification-gated growth (`appearance_allocator.py`, `band_probe.py`, `band_agreement.py`), and per-camera tone calibration (`camera_tone.py`) |
| `arguments/` | CLI option groups (`__init__.py`) and Flash4DGS options and paper aliases (`own_options.py`: `--verified_growth`, `--max_band`, `--probe_views`, `--check_views`, `--audit_views`, `--proposal_radius`, `--tau_rel`) |
| `utils/` | 4DSH prefix bands (`fourdsh.py`), exact 3-NN initialization (`knn.py`), binary/ASCII PLY I/O (`ply_io.py`), memory-mapped frame cache (`frame_cache.py`), live HTTP viewer bridge (`live_viewer.py`), resume/schedule helpers (`training_resume.py`), and math/loss/SH/camera utilities |
| `scripts/` | Dataset preparation, 7k/15k/20k training launchers, CPS export (`export_cps_model.py`), active capacity reporting (`report_active_capacity.py`), quality scoring (`score_renders.py`, `score_dssim_sets.py`), and FPS benchmarking (`benchmark_fps.py`) |
| `viewer/` | Zero-dependency WebGL2 4D studio (`index.html`, `train.html`) for local checkpoints, Hugging Face models, or live `train.py` runs |
| `tests/` | Unit and CUDA regression tests for 4DSH bands, allocator state isolation, probe isolation, camera tone, rig guard, frame cache, and temporal step sizing |

---

## Setup

Tested on Linux (WSL2) with Python 3.12, PyTorch 2.11 (CUDA 12.8), and an NVIDIA RTX 4090 (24 GB). No `diff-gaussian-rasterization`, `simple-knn`, or git submodule is required. The CUDA batch rasterizer (`diff_gaussian_rasterization_batch`, under `external/batch-rast/`) requires `nvcc` from CUDA 12.3 to 12.9 and a GPU of compute capability 8.0 (Ampere) or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

export TORCH_CUDA_ARCH_LIST="8.9"                       # optional if a CC >= 8.0 GPU is visible; required otherwise
pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim.git@1272e21a282342e89537159e4bad508b19b34157

# Build the 4D batch rasterizer in place (see external/batch-rast/README.md for details)
cd external/batch-rast && python setup.py build_ext --inplace && cd ../..
```

`fused-ssim` is imported by `external/batch-rast/batch_step.py` and is required for `train.py` and `external/batch-rast/test_kernel.py`. If `TORCH_CUDA_ARCH_LIST` is unset, `external/batch-rast/setup.py` detects visible GPUs and exits when none are visible or when compute capability is below 8.0.

### Quick Smoke Check (No External Dataset Needed)

Generates a synthetic 64×64 dynamic scene and verifies training, appearance growth (`--csa_start_iter 100` starts it early enough for this short run) and rendering in under a minute:

```bash
python scripts/make_smoke_data.py data/smoke
python train.py -s data/smoke -m outputs/smoke --dynamic --backbone flash4dgs \
    --unstride_sh --unstride_geometry --stock_densify --white_background --eval --iterations 400 \
    --verified_growth --max_band 5 --csa_start_iter 100 --growth_end_iter 300 \
    --test_iterations 200 400 --save_iterations 400
python render.py -m outputs/smoke --skip_train --iteration 400
```

---

## Dataset Preparation

* **Neural 3D Video** (`coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon`, `flame_steak`, `sear_steak`):
  `bash scripts/prep_n3v_scene.sh <scene>` extracts 300 frames per camera via `ffmpeg` and writes `transforms_{train,test}.json` (`cam00` held out) under `data/N3V/<scene>/`. Then build the COLMAP initial cloud with `python scripts/n3v_colmap_init.py data/N3V/<scene>` (add `--dense` for dense fusion).
* **MeetRoom** (`discussion`, `trimming`, `vrheadset`):
  `python scripts/prep_meetroom_undistort.py <raw_scene_dir> --out data/meetroom/<scene>` undistorts cameras to a shared pinhole model (`cam00` held out; input and `--out` must be different folders because both use `images/`), followed by `python scripts/n3v_colmap_init.py data/meetroom/<scene> --dense`.
* **Technicolor Light-Field** (`Birthday`, `Fabien`, `Painter`, `Theater`, `Train`):
  `python scripts/prep_technicolor_scene.py <raw_scene_dir> --out data/technicolor/<Scene>` resamples all cameras to a common centred pinhole model across 50 frames (`cam10` held out as `cam00`), followed by `python scripts/n3v_colmap_init.py data/technicolor/<Scene>`.
* **VRU Basketball** (`gz`, `dg`):
  Undistort the 34-camera arc into the MeetRoom pinhole layout (`cam00`, `cam10`, `cam20`, `cam30` held out; first 20 frames via `--num_frames 20`) under `data/vru/<scene>/`.
* **D-NeRF** (monocular failure-case analysis):
  `bash scripts/download_dnerf.sh`.

Decoded frames are memory-mapped from `~/.cache/flash4dgs-frames` (override with `FLASH4DGS_FRAME_CACHE`), built automatically on first use or ahead of time via `python scripts/prebuild_frame_cache.py <scene_dir>`.

---

## Training

One launcher per benchmark runs the paper's configuration. Pass `ARM=uniform` to train the matched Uniform 4DSH baseline; trailing flags are forwarded directly to `train.py`:

```bash
bash scripts/train_n3dv.sh <scene> [out_root]           # N3DV, 1352x1014 (-r 2), 7k iterations
bash scripts/train_meetroom.sh <scene> [out_root]       # MeetRoom, 1280x720 (-r 1), 7k iterations
bash scripts/train_technicolor.sh <Scene> [out_root]    # Technicolor, 2048x1088 (-r 1), 20k iterations
bash scripts/train_vru.sh <scene> [out_root]            # VRU Basketball, 1920x1080, 20 frames, 7k iterations
bash scripts/train_dnerf.sh <scene> [out_root]          # D-NeRF, white background, 15k iterations
```

> Note: Runs are not bit-reproducible because GPU sums are not ordered (two runs of the same code with the same seed differ by up to 0.37 dB on one scene).

### Interactive 4D Studio & Live Training Visualization (`viewer/`)

Pass `--live_port 6010` to `train.py` to start a zero-dependency HTTP bridge on `http://127.0.0.1:6010` (`--live_interval 2.0`, `--live_keep_alive` to keep serving after training completes):

* **Watch training live in 4D**: Open `http://127.0.0.1:6010` locally (or connect from [**bincver.github.io/Flash4DGS/viewer/train.html**](https://bincver.github.io/Flash4DGS/viewer/train.html) over an SSH tunnel `ssh -L 6010:127.0.0.1:6010 <gpu-host>`) to orbit the 4D scene, scrub time `t`, and watch loss, Test PSNR, and verification-gated `[A1, A2, A3, T1, T2]` prefix bands update with zero serialization overhead when no browser is connected.
* **Upload & inspect local weights**: Drop or select any `cps_export.npz`, `point_cloud.ply` (+ `prefix_levels.npy`), `cameras.json`, or whole checkpoint folder on [**bincver.github.io/Flash4DGS/**](https://bincver.github.io/Flash4DGS/) or `python -m http.server 8780 -d viewer` (client-side WebGL2; no files leave your machine).

---

## Evaluation, CPS Export & FPS Benchmarking

```bash
# 1. Render held-out test views (use --iteration 20000 for Technicolor)
python render.py -s <scene_data_dir> -m <model_dir> --skip_train --iteration 7000

# 2. Quality metrics: PSNR, SSIM, AlexNet LPIPS, and DSSIM_1 / DSSIM_2 (or metrics.py -m <model_dir> for VGG16 LPIPS)
python scripts/score_renders.py <model_dir> --iteration 7000
python scripts/score_dssim_sets.py <model_dir> --iteration 7000

# 3. Export lossless Compact Prefix Storage (CPS) checkpoint & report active non-DC row share
python scripts/export_cps_model.py -m <model_dir> --iteration 7000
python scripts/report_active_capacity.py <model_dir> --iteration 7000

# 4. Benchmark rendering FPS on CPS layout + frozen inference path (requires idle GPU)
python scripts/benchmark_fps.py <model_dir> --iteration 7000 --cps 1 --frozen 1
```

`--cps 1` keeps only each Gaussian's active 4DSH prefix rows resident on the GPU in Compact Prefix Storage order, and `--frozen 1` prepares the static model tensors and packed active SH rows once before timing and runs without autograd; both produce bit-identical images to the dense `render()` path. The benchmark keeps the GPU busy for one second before each timed pass: a card that has been idle, for example while the photos are decoded, starts at a fraction of its clock, and small models can leave it there.

---

## Backbone & Porting Guide

This edition supports only the explicit 4D Gaussian backbone (`--dynamic --backbone flash4dgs`, with `fastgs` accepted as an alias): 4D rotor covariance with temporal support, 5-band 4DSH prefix `[A1, A2, A3, T1, T2] = (3, 5, 7, 16, 16)`, Compact Prefix Storage (CPS), and `external/batch-rast/`. The static `--backbone 3dgs` mode and the ports to SC-GS and Ex4DGS ([`ports/`](https://github.com/BinCVER/Flash4DGS/tree/v1.0/ports)) are part of release v1.0 only.

### Integrating into Your Own Gaussian Backbone

Because verification-gated appearance growth conditions on current geometry and motion without requiring surface or motion labels, attaching `VerifiedAppearanceAllocator` (`scene/appearance_allocator.py`) to another Gaussian Splatting codebase requires three hooks:

1. **DC initialization & prefix masking**: Initialize primitives at `level = 0` (DC only) and zero gradients and Adam moments of rows beyond each primitive's active prefix `l_i`.
2. **Zero-point next-band probe on `W`**: Evaluate the training loss gradient with respect to the zero-initialized candidate band `l_i + 1` across `|W|` observations (`scene/band_probe.py`), leaving the forward render unchanged.
3. **Disjoint joint-rendering verification on `R` and `V`**: Render the fixed agreement-scaled proposal (`scene/band_agreement.py`) under `torch.no_grad()` on pairwise disjoint `R` and `V` training views, committing `l_i <- l_i + 1` only when both checks decrease loss by at least `tau_rel`.

---

## Regression Tests

All 14 files in `tests/` and all 18 checks in `external/batch-rast/test_kernel.py` (which also needs `fused-ssim`) pass on Linux with the built kernel:

| Test | What it proves | GPU | Kernel | Command |
|---|---|---:|---:|---|
| `tests/test_allocator_checkpoint.py` | `capture()`/`restore()` keeps `csa_levels`, re-zeroes corrupted inactive SH rows, and rejects legacy 3D checkpoints | Yes | No | `python tests/test_allocator_checkpoint.py` |
| `tests/test_allocator_commit_rollback.py` | Dense promotion and rollback zero values, pending gradients, and Adam moments on changed rows without altering others | No | No | `python tests/test_allocator_commit_rollback.py` |
| `tests/test_band_probe_isolation.py` | Probe passes keep optimizer `.grad` tensors intact (dense/packed), remap across prune/densify, and round-trip `state_dict` | No | No | `python tests/test_band_probe_isolation.py` |
| `tests/test_camera_tone.py` | Per-camera RGB log-gains stay zero-mean, recover relative camera gains, isolate detached draws, and match labels on load | Yes | No | `python tests/test_camera_tone.py` |
| `tests/test_cps_drawing.py` | Packed CSR matches dense images bit-for-bit and on gradients; `freeze()` matches `render()` across lifetime and keeps later grads | Yes | Yes | `python tests/test_cps_drawing.py` |
| `tests/test_data_helpers.py` | Exact 3-NN (`dist_knn3`), binary/ASCII PLY I/O, degree 0–4 SH, RGBA compositing, off-centre camera projection, and CLI help | No | No | `python tests/test_data_helpers.py` |
| `tests/test_fourdsh_bands.py` | 4DSH band-chain arithmetic, active angular/temporal degree split, and dense next-band probe gradient on `T1` (zero on `T2`) | Yes | Yes (probe) | `python tests/test_fourdsh_bands.py` |
| `tests/test_frame_cache.py` | Memory-mapped uint8 frame cache matches live decoding pixel-for-pixel, stays read-only/unaliased, and serves shuffled orders | No | No | `python tests/test_frame_cache.py` |
| `tests/test_num_frames.py` | `--num_frames` filters train/test views before normalization so kept timestamps span `[0, 1]` uniformly without altering full runs | No | No | `python tests/test_num_frames.py` |
| `tests/test_optimizer_surgery.py` | `_append_gaussians` and `_prune_optimizer_params` keep values, pending gradients, and Adam moments aligned across topology edits | Yes | No | `python tests/test_optimizer_surgery.py` |
| `tests/test_principal_point.py` | Off-centre `getProjectionMatrix` matches pinhole `K [R \| t]` projection in pixel coordinates | No | No | `python tests/test_principal_point.py` |
| `tests/test_rig_guard.py` | Closed-form visible paths match brute-force slicing; near/sweep/undrawn pruning keeps optimizers aligned; rig discovery is order-free | Yes | No | `python tests/test_rig_guard.py` |
| `tests/test_t_step.py` | `--t_step_frames` sets temporal-centre Adam steps on fixed rigs, leaves non-rigs/short clips unchanged, and rejects unsynced times | No | No | `python tests/test_t_step.py` |
| `tests/test_training_resume_state.py` | Global RNG and remaining camera-stack serialization resume identically, and densification and final-prune schedules match | No | No | `python tests/test_training_resume_state.py` |
| `external/batch-rast/test_render_contract.py` | CPU contract for `batch_render`, `camera_views`, and `BatchStep` (redraws, scaling, packed/dense, tone, masks, gates) | No | No | `python external/batch-rast/test_render_contract.py` |
| `external/batch-rast/test_kernel.py` | 18 CUDA checks vs double precision (precision, depth, stats, counts, filters, packed, freeze, memory, faults, `BatchStep`) | Yes (≥8.0) | Yes | `python external/batch-rast/test_kernel.py` |

---

## Differences from release v1.0

**What is new.** The files that release v1.0 had taken from the Gaussian-Splatting family under the Inria licence (3DGS, RT-4DGS, FastGS, and the rasterizer derived from them) were rewritten. Training, rendering, and inference use the 4D batch rasterizer in `external/batch-rast/` (blending core adapted from Apache-2.0 InstantGS; 4D projection, colours, counting, and Python wrappers written anew). Nearest-neighbour scale initialization is built in (`utils/knn.py`, exact 3-NN matching `simple-knn`), PLY I/O is built in (`utils/ply_io.py`, binary little-endian and ASCII; big-endian PLY files are refused), LPIPS uses the `lpips` package (v0.1 weights), and training-loop controllers live in `training/`.

**What is left out.** None of the removed features is used by the paper's 4D results, and all launchers in `scripts/` run as before:
- Static 3D scenes, COLMAP scene loading, `--images`, and `--backbone 3dgs` (`--dynamic` is required).
- The ports to SC-GS and Ex4DGS (`ports/`); they patch external repositories and stay with release v1.0.
- Per-view exposure (`--train_test_exp`, `--exposure_lr_*`; zero-mean `--camera_tone` stays).
- Depth maps and the depth loss (`--depths`, `--depth_l1_weight_init`, `--depth_l1_weight_final`).
- `--random_background`, `--convert_SHs_python`, `--python_sh_highdeg`, `--compute_cov3D_python`, `--debug`, `--debug_from`, `--antialiasing`, and `--gt_inject`.
- The sparse Adam optimizer (`--optimizer_type` accepts only `default`).
- The allocator mode `--csa_allocator probation`.
- The socket viewer (`--ip`, `--port`; the browser live viewer `--live_port` stays).
- `--sh_degree` other than 3 (the 4DSH rows are defined for angular degree 3), and `--feature_lr` (never read by 4D runs; use `--lowfeature_lr` and `--highfeature_lr`).
- `lpipsPyTorch/`, `diff-gaussian-rasterization`, `simple-knn`, `plyfile`, and the `flash4dgs-rasterizer` submodule.

**What is corrected.** `render.py`, `scripts/benchmark_fps.py`, and `scripts/report_active_capacity.py` now draw a model with the Mip filters it was trained with (`--mip_kernel_size`, `--mip_filter_3d`); release v1.0 ignored them outside training. `scripts/benchmark_fps.py` brings an idle GPU up to its full clock before each timed pass; release v1.0 also timed the slow frames before that, which lowered the result of a single N3DV model by up to 30% in our tests. A run that the memory watchdog stops also saves its per-Gaussian levels and camera tone. A command that is refused no longer overwrites `cfg_args` of an existing model folder.

**Compatibility and agreement.** Existing release v1.0 model folders (`point_cloud.ply`, `prefix_levels.npy` / `csa_levels.npy`, `cps_model.npz` / `packed_model.npz`, `backend_config.json`), `cfg_args`, and 4D training checkpoints (`chkpnt*.pth`) can still be read. Runs of both editions agree in quality within run-to-run variance, but are not bit-for-bit identical.

---

## License

This repository stays under the Gaussian-Splatting Research License of release v1.0 (`LICENSE.md`). The rasterizer in `external/batch-rast` contains modified files of [InstantGS](https://github.com/jonggul2/InstantGS), which keep their Apache License 2.0 (`external/batch-rast/LICENSE.InstantGS`; the files are listed in [`external/batch-rast/README.md`](external/batch-rast/README.md#origin-and-licences)).

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria / MPII), [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting), and [FastGS](https://github.com/fastgs/FastGS), whose methods this work builds on, and of InstantGS.

## Citation

```bibtex
@article{huang2026flash4dgs,
  title   = {Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering},
  author  = {Huang, Guoxi and Gao, Ge and Qi, Zipeng and Wang, Haoran and Xie, Zeke and Anantrasirichai, Nantheera},
  journal = {arXiv preprint arXiv:2612.30011},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.30011}
}
```

