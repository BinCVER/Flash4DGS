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

**Flash4DGS** learns per-Gaussian angular–temporal appearance capacity for explicit 4D Gaussian Splatting by requiring every proposed 4D spherical-harmonic (4DSH) band addition to pass joint rendering verification before activation. Starting from DC base color only, **zero-point band probing** measures each candidate band's transmittance-weighted loss gradient without altering the current render; **multi-view gradient agreement** filters candidates and scales bounded steps; and **rendering-verified band activation** tests fixed joint updates across two disjoint observation sets excluded from proposal construction. With **Compact Prefix Storage (CPS)** and our CUDA 4D rasterizer, Flash4DGS reaches **32.37 dB** on Neural 3D Video with **6.3%** of the non-DC 4DSH rows in **67 MB**, renders at **3,422 FPS**, and trains in **83 s** on one RTX 4090.

The code used for the paper is on the branch [`v1`](https://github.com/BinCVER/Flash4DGS/tree/v1).

---

## Results

Trained with the launchers in `scripts/` on one RTX 4090. N3DV quality and VRU PSNR are means of 3 seeds, the rest is one run. Training time excludes data loading.

| Scene | Iters | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ | CPS size ↓ | Gaussians | Training ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Neural 3D Video** (mean) | 7k | **32.37** | **0.9477** | **0.0460** | **3,422** | **67 MB** | 603k | **83 s** |
| └ `coffee_martini` | 7k | 28.88 | 0.9185 | 0.0715 | 2,976 | 86 MB | 671k | 93 s |
| └ `cook_spinach` | 7k | 33.61 | 0.9567 | 0.0389 | 3,509 | 68 MB | 613k | 80 s |
| └ `cut_roasted_beef` | 7k | 34.16 | 0.9589 | 0.0381 | 3,549 | 63 MB | 597k | 80 s |
| └ `flame_salmon` | 7k | 29.21 | 0.9255 | 0.0664 | 2,997 | 84 MB | 734k | 91 s |
| └ `flame_steak` | 7k | 34.17 | 0.9627 | 0.0312 | 3,695 | 57 MB | 554k | 79 s |
| └ `sear_steak` | 7k | 34.17 | 0.9640 | 0.0298 | 3,809 | 46 MB | 451k | 76 s |
| **MeetRoom** `discussion` | 7k | 32.02 | 0.9542 | 0.0406 | 4,165 | 65 MB | 680k | 60 s |
| **VRU Basketball** `dg` | 7k | 28.19 | 0.9001 | 0.1061 | 2,195 | 87 MB | 704k | 116 s |
| **Technicolor** `Painter` | 20k | 36.92 | 0.9384 | 0.0756 | 2,545 | 109 MB | 514k | 384 s |
| **D-NeRF** `hook` | 15k | 31.93 | 0.9745 | 0.0159 | 6,946 | 16 MB | 124k | 70 s |

---

## Pretrained Models

Trained models for all 16 benchmark scenes of the paper are on [🤗 Hugging Face](https://huggingface.co/laputazz/Flash4DGS) (one folder per scene) and under [Releases](https://github.com/BinCVER/Flash4DGS/releases/tag/v1.0) (one archive per dataset). `render.py` and the web viewer load them directly.

---

## Repository Structure

| Path | Description |
|---|---|
| `train.py`, `render.py`, `metrics.py` | 4D training entry point, held-out view renderer, and offline SSIM / PSNR / VGG16-LPIPS evaluator |
| `render_backend.py` | Loads `backend_config.json`, resolves the rendering backend and tile multiplier, and restores saved prefix band levels |
| `training/` | Training-loop controllers: option resolution (`options.py`), densification and pruning (`densify.py`), appearance growth (`growth.py`), opacity schedule (`opacity.py`), rig guard (`rig.py`), camera tone (`tone.py`), run records (`records.py`), checkpoint resume (`resume.py`), and VRAM watchdog (`vram.py`) |
| `rasterizer/` | Our multi-view 4D CUDA rasterizer (`diff_gaussian_rasterization_batch`, sources in `csrc/`), single-view/frozen wrapper (`batch_render.py`), multi-view training step (`batch_step.py`), and kernel tests |
| `gaussian_renderer/` | Python rendering and frozen-inference facade over `rasterizer/` |
| `scene/` | Dynamic scene and camera loaders (`__init__.py`, `cameras.py`, `dataset_readers.py`, `gt_upload.py`), 4D Gaussian model (`gaussian_model.py`, `sh_storage.py`, `sh_packed.py`, `packed_state.py`, `rig_guard.py`), verification-gated growth (`appearance_allocator.py`, `band_probe.py`, `band_agreement.py`), and per-camera tone calibration (`camera_tone.py`) |
| `arguments/` | CLI option groups (`__init__.py`) and Flash4DGS options and paper aliases (`own_options.py`: `--verified_growth`, `--max_band`, `--probe_views`, `--check_views`, `--audit_views`, `--proposal_radius`, `--tau_rel`) |
| `utils/` | 4DSH prefix bands (`fourdsh.py`), exact 3-NN initialization (`knn.py`), binary/ASCII PLY I/O (`ply_io.py`), memory-mapped frame cache (`frame_cache.py`), live HTTP viewer bridge (`live_viewer.py`), resume/schedule helpers (`training_resume.py`), and math/loss/SH/camera utilities |
| `scripts/` | Dataset preparation, 7k/15k/20k training launchers, CPS export (`export_cps_model.py`), active capacity reporting (`report_active_capacity.py`), quality scoring (`score_renders.py`, `score_dssim_sets.py`), and FPS benchmarking (`benchmark_fps.py`) |
| `viewer/` | Zero-dependency WebGL2 4D studio (`index.html`, `train.html`) for local checkpoints, Hugging Face models, or live `train.py` runs |
| `tests/` | Unit and CUDA regression tests for 4DSH bands, allocator state isolation, probe isolation, camera tone, rig guard, frame cache, and temporal step sizing |

---

## Setup

Tested on Linux (WSL2) with Python 3.12, PyTorch 2.11 (CUDA 12.8), and an NVIDIA RTX 4090 (24 GB). Building the rasterizer needs `nvcc` from CUDA 12.3 to 12.9 and a GPU of compute capability 8.0 (Ampere) or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

export TORCH_CUDA_ARCH_LIST="8.9"                       # optional if a CC >= 8.0 GPU is visible; required otherwise
pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim.git@1272e21a282342e89537159e4bad508b19b34157

# Build the 4D batch rasterizer in place (see rasterizer/README.md for details)
cd rasterizer && python setup.py build_ext --inplace && cd ..
```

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

> Runs are not bit-reproducible: two runs with the same seed can differ by up to 0.37 dB on one scene.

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

`--cps 1` keeps only the active 4DSH rows on the GPU, and `--frozen 1` prepares the static tensors once and draws without autograd; both give the same images as `render()`, bit for bit. The script warms the GPU up for one second before each timed pass.

---

## Using Verified Growth in Your Own Code

Because verification-gated appearance growth conditions on current geometry and motion without requiring surface or motion labels, attaching `VerifiedAppearanceAllocator` (`scene/appearance_allocator.py`) to another Gaussian Splatting codebase requires three hooks:

1. **DC initialization & prefix masking**: Initialize primitives at `level = 0` (DC only) and zero gradients and Adam moments of rows beyond each primitive's active prefix `l_i`.
2. **Zero-point next-band probe on `W`**: Evaluate the training loss gradient with respect to the zero-initialized candidate band `l_i + 1` across `|W|` observations (`scene/band_probe.py`), leaving the forward render unchanged.
3. **Disjoint joint-rendering verification on `R` and `V`**: Render the fixed agreement-scaled proposal (`scene/band_agreement.py`) under `torch.no_grad()` on pairwise disjoint `R` and `V` training views, committing `l_i <- l_i + 1` only when both checks decrease loss by at least `tau_rel`.

---

## License

Released under the [Apache License 2.0](LICENSE). The rasterizer's blending core is adapted from [InstantGS](https://github.com/jonggul2/InstantGS) (Apache-2.0).

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting), [FastGS](https://github.com/fastgs/FastGS), and InstantGS.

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

