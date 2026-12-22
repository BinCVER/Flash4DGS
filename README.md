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

<p align="center">
  <a href="https://arxiv.org/abs/2612.30011"><img src="https://img.shields.io/badge/arXiv-2612.30011-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://bincver.github.io/Flash4DGS/"><img src="https://img.shields.io/badge/Project-Website-2c6b5e" alt="Project Page"></a>
  <a href="https://bincver.github.io/Flash4DGS/viewer/"><img src="https://img.shields.io/badge/FlashSplat-4D%20WebGL2%20Studio-14b8a6" alt="FlashSplat Interactive 4D Studio"></a>
  <a href="https://huggingface.co/laputazz/Flash4DGS"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?labelColor=333333" alt="Hugging Face Models"></a>
  <a href="https://github.com/BinCVER/Flash4DGS/releases/tag/v1.0"><img src="https://img.shields.io/badge/Weights-GitHub%20Release%20v1.0-d99b26" alt="Pretrained Weights"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-3DGS%20Research-4b5563" alt="License"></a>
  <br>
  <a href="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge-link?eval=54766"><img src="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge.svg?eval=54766&live=1" alt="Papers with Code: #1 on VRU"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge-link?eval=54763"><img src="https://paperswithcode.co/api/v1/papers/2612.30011/leaderboard-badge.svg?eval=54763&live=1" alt="Papers with Code: #2 on Neural 3D Video"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="Flash4DGS Teaser" width="100%">
</p>

**Flash4DGS** learns per-Gaussian angular–temporal appearance capacity for explicit 4D Gaussian Splatting by requiring every proposed 4D spherical-harmonic (4DSH) band addition to pass joint rendering verification before activation. Starting from DC base color only, **zero-point band probing** measures each candidate band's transmittance-weighted loss gradient without altering the current render; **multi-view gradient agreement** filters candidates and scales bounded steps; and **rendering-verified band activation** tests fixed joint updates across two disjoint observation sets excluded from proposal construction. Paired with **Compact Prefix Storage (CPS)** and our fused CUDA 4D inference rasterizer (`flash4dgs_rasterizer`), Flash4DGS skips **93.6%** of non-DC 4DSH rows on Neural 3D Video—improving PSNR while rendering at **1,841 FPS** in **71 MB** after **6.4 minutes** of training on one RTX 4090.

---

## Highlights Across Benchmarks

All standardized numbers below are measured on a single NVIDIA RTX 4090 (24 GB):

| Benchmark | Resolution | Iters | PSNR (dB) ↑ | LPIPS ↓ | Speed (FPS) ↑ | CPS Size (MB) ↓ | Active Non-DC Rows ↓ | Train Time ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Neural 3D Video** (6 scenes) | 1352×1014 | 7k | **32.34** | 0.046 | **1,841** | **71** | **6.4%** | **6.4 min** |
| *└ Uniform 4DSH (7k / 30k)* | 1352×1014 | 7k / 30k | 31.48 / 31.68 | 0.049 / 0.047 | 395 / 312 | 342 / 714 | 100% | 5.9 / 49 min |
| **MeetRoom** (3 scenes) | 1280×720 | 7k | **32.32** | **0.042** | **2,377** | **46** | **3.8%** | **4.5 min** |
| **Technicolor** (5 scenes) | 2048×1088 | 20k | **33.79** | 0.072 | **1,135** | **211** | **24.2%** | **28.4 min** |
| **VRU Basketball** (2 scenes) | 1920×1080 | 7k | **29.18** | 0.080 | **875** | **88** | **7.6%** | **8.3 min** |

<p align="center">
  <img src="assets/fps-breakdown.png" alt="Rendering throughput and storage breakdown on N3DV" width="100%">
</p>

---

## Pretrained Checkpoints (Open Weights)

All 16 camera-ready checkpoints across Neural 3D Video, MeetRoom, Technicolor, and VRU Basketball are available on [**🤗 Hugging Face Hub (`laputazz/Flash4DGS`)**](https://huggingface.co/laputazz/Flash4DGS) (per-scene unpacked folders with lossless `cps_export.npz`) and [**GitHub Releases (`v1.0`)**](https://github.com/BinCVER/Flash4DGS/releases/tag/v1.0):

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
| `train.py`, `render.py`, `metrics.py` | Training with verification-gated 4DSH growth, held-out rendering, and quality evaluation |
| `submodules/flash4dgs-rasterizer/` | **Flash4DGS CUDA rasterizer** (`flash4dgs_rasterizer`): in-kernel 4D Gaussian slicing, zero-point band probes, Compact Prefix Storage (CPS), and pre-baked forward-only 4D inference |
| `scene/appearance_allocator.py` | Verification-gated appearance growth (`VerifiedAppearanceAllocator`, `AppearanceGrowthDriver`, Sec. 3.4) |
| `scene/band_probe.py` | Zero-point next-band gradient probing (`ZeroPointBandProbe`, Sec. 3.2) |
| `scene/band_agreement.py` | Multi-view pairwise gradient agreement and bounded proposal steps (Sec. 3.3) |
| `scene/gaussian_model.py` | 4D Gaussian primitives, prefix 4DSH storage, and CPS pack/unpack management |
| `scene/camera_tone.py` | Zero-mean per-camera RGB log-gain calibration on multi-camera rigs |
| `utils/fourdsh.py` | Ordered 4DSH prefix band sequence `[A1, A2, A3, T1, T2] = (3, 5, 7, 16, 16)` (Sec. 3.1) |
| `gaussian_renderer/` | Python rendering & pre-baked inference interface over `flash4dgs_rasterizer` |
| `arguments/` | Command-line options (`--verified_growth`, `--max_band`, `--probe_views`, `--check_views`, `--audit_views`, `--proposal_radius`, `--tau_rel`) |
| `scripts/` | Dataset preparation, 7k/20k training launchers, CPS export (`export_cps_model.py`), and FPS benchmarking (`benchmark_fps.py`) |
| `viewer/` | **FlashSplat** zero-dependency WebGL2 4D Gaussian studio: upload local checkpoints, stream all 32 Hugging Face models, or watch `train.py` optimize live |
| `utils/live_viewer.py` | Built-in live HTTP bridge streaming in-memory CPS snapshots & telemetry from `train.py` to FlashSplat |
| `ports/` | Adaptation patches porting verification-gated appearance growth onto **SC-GS** (`scgs-flash4dgs.patch`) and **Ex4DGS** (`ex4dgs-flash4dgs.patch`) |
| `tests/` | Unit and CUDA regression tests for 4DSH prefix bands, zero-point probing, CPS parity, and forward-only 4D inference |

---

## Setup

Tested on Ubuntu / WSL2 with Python 3.12, PyTorch 2.11 (CUDA 12.8), and an NVIDIA RTX 4090 (24 GB):

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

export TORCH_CUDA_ARCH_LIST="8.9"                       # set to your GPU compute capability
pip install --no-build-isolation git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git@9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0
pip install --no-build-isolation git+https://gitlab.inria.fr/bkerbl/simple-knn.git@86710c2d4b46680c02301765dd79e465819c8f19
pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim.git@1272e21a282342e89537159e4bad508b19b34157

# Build and install the Flash4DGS CUDA rasterizer (vendored with GLM headers)
pip install --no-build-isolation ./submodules/flash4dgs-rasterizer
```

### Quick Smoke Check (No External Dataset Needed)

Generates a synthetic 64×64 dynamic scene and verifies training + rendering in under a minute:

```bash
python scripts/make_smoke_data.py data/smoke
python train.py -s data/smoke -m outputs/smoke --dynamic --backbone flash4dgs \
    --unstride_sh --unstride_geometry --stock_densify --white_background --eval --iterations 400 \
    --verified_growth --max_band 5 --growth_end_iter 300 \
    --test_iterations 200 400 --save_iterations 400
python render.py -m outputs/smoke --skip_train --iteration 400
```

---

## Dataset Preparation

* **Neural 3D Video** (`coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon`, `flame_steak`, `sear_steak`):
  `bash scripts/prep_n3v_scene.sh <scene>` extracts 300 frames per camera via `ffmpeg`, writes `transforms_{train,test}.json` (`cam00` held out), and builds the COLMAP initial cloud (`scripts/n3v_colmap_init.py`) under `data/N3V/<scene>/`.
* **MeetRoom** (`discussion`, `trimming`, `vrheadset`):
  `python scripts/prep_meetroom_undistort.py data/meetroom/<scene>` undistorts cameras to a shared pinhole model (`cam00` held out), followed by `python scripts/n3v_colmap_init.py data/meetroom/<scene> --dense`.
* **Technicolor Light-Field** (`Birthday`, `Fabien`, `Painter`, `Theater`, `Train`):
  `python scripts/prep_technicolor_scene.py <raw_scene_dir> --out data/technicolor/<Scene>` preserves each camera's off-center principal point across 50 frames (`cam10` held out), followed by `python scripts/n3v_colmap_init.py data/technicolor/<Scene>`.
* **VRU Basketball** (`gz`, `dg`):
  Undistort the 34-camera arc following the MeetRoom pinhole layout (`cam00`, `cam10`, `cam20`, `cam30` held out; first 20 frames via `--num_frames 20`) into `data/vru/<scene>/`.
* **D-NeRF** (monocular failure-case analysis):
  `bash scripts/download_dnerf.sh`.

Decoded frames are memory-mapped from `~/.cache/flash4dgs-frames` (override with `FLASH4DGS_FRAME_CACHE`), built automatically on first use or ahead of time via `python scripts/prebuild_frame_cache.py`.

---

## Training

One launcher per benchmark runs the paper's exact configuration. Pass `ARM=uniform` to train the matched Uniform 4DSH baseline; trailing flags are forwarded directly to `train.py`:

```bash
bash scripts/train_n3dv.sh <scene> [out_root]           # N3DV, 1352x1014 (-r 2), 7k iterations
bash scripts/train_meetroom.sh <scene> [out_root]       # MeetRoom, 1280x720 (-r 1), 7k iterations
bash scripts/train_technicolor.sh <Scene> [out_root]    # Technicolor, 2048x1088 (-r 1), 20k iterations
bash scripts/train_vru.sh <scene> [out_root]            # VRU Basketball, 1920x1080, 20 frames, 7k iterations
bash scripts/train_dnerf.sh <scene> [out_root]          # D-NeRF, white background, 15k iterations
```

> Note: Runs are not bit-reproducible across machines due to CUDA atomics during densification (7k N3DV PSNR std across seeds is `0.08 dB`).

### Interactive 4D Studio & Live Training Visualization (`FlashSplat`)

`train.py` automatically starts a lightweight zero-dependency HTTP bridge on `http://127.0.0.1:6010` (`--live_port 6010`, `--live_interval 2.0`; pass `--live_port 0` or `--disable_viewer` to disable, or `--live_keep_alive` to keep serving after training completes):

* **Watch training live in 4D**: Open `http://127.0.0.1:6010` locally (or connect from [**bincver.github.io/Flash4DGS/viewer/?live=http://127.0.0.1:6010**](https://bincver.github.io/Flash4DGS/viewer/?live=http://127.0.0.1:6010) over an SSH tunnel `ssh -L 6010:127.0.0.1:6010 <gpu-host>`) to orbit the 4D scene at 60 FPS, scrub time `t`, and watch verification-gated `[A1, A2, A3, T1, T2]` prefix bands light up in real time (`Band level` mode `2`) with zero serialization overhead when no browser is connected.
* **Upload & inspect local weights**: Drop or select any `cps_export.npz`, `point_cloud.ply` (+ `prefix_levels.npy`), `cameras.json`, or whole checkpoint folder directly on [**bincver.github.io/Flash4DGS/**](https://bincver.github.io/Flash4DGS/) or `python -m http.server 8780 -d viewer` (100% client-side WebGL2; no files leave your machine).

---

## Evaluation, CPS Export & FPS Benchmarking

```bash
# 1. Render held-out test views (use --iteration 20000 for Technicolor)
python render.py -s <scene_data_dir> -m <model_dir> --skip_train --iteration 7000

# 2. Quality metrics: PSNR, SSIM, AlexNet LPIPS, and DSSIM_1 / DSSIM_2
python scripts/score_renders.py <model_dir> --iteration 7000
python scripts/score_dssim_sets.py <model_dir> --iteration 7000

# 3. Export lossless Compact Prefix Storage (CPS) checkpoint & report active non-DC row share
python scripts/export_cps_model.py -m <model_dir> --iteration 7000
python scripts/report_active_capacity.py <model_dir>

# 4. Benchmark rendering FPS on CPS layout + pre-baked forward-only 4D inference kernel (requires idle GPU)
python scripts/benchmark_fps.py <model_dir> --iteration 7000 --cps 1 --frozen 1
```

`--cps 1` keeps only each Gaussian's active 4DSH prefix rows resident on the GPU in Compact Prefix Storage order, and `--frozen 1` pre-bakes frame-independent conditional 3D covariance and drift terms on the forward-only 4D inference path; both produce bit-identical images to the dense training renderer.

---

## Supported Backbones & Porting Guide

Because verification-gated appearance growth conditions on current geometry and motion without requiring surface or motion labels, it decouples cleanly from the underlying scene backbone:

### 1. Built-in Backbones (`--backbone`)

| Flag | Scene Type | Geometry & Motion | Appearance Basis & Rasterizer |
|---|---|---|---|
| `--backbone flash4dgs` *(default)* | Dynamic 4D (`--dynamic`) or Static 3D | Explicit 4D Gaussians (4D rotor covariance + temporal support) or 3D Gaussians | 5-band 4DSH prefix `[A1, A2, A3, T1, T2] = (3, 5, 7, 16, 16)` + Compact Prefix Storage (CPS) + fused `flash4dgs_rasterizer` |
| `--backbone 3dgs` | Static 3D (omit `--dynamic`) | Standard 3D Gaussians | Angular SH prefix (`l = 0 → 1 → 2 → 3`, `--max_band 3`) + upstream `diff-gaussian-rasterization` |

Static 3D example on the `3dgs` backbone:
```bash
python train.py -s <colmap_scene_dir> -m <out_dir> --backbone 3dgs --eval \
    --verified_growth --max_band 3 --iterations 30000
```

### 2. External Dynamic Backbone Ports (`ports/`)

We also provide ready-to-apply patches for transferring our verification-gated appearance allocator onto deformation-field and keyframe-interpolated 4D Gaussian backbones:

#### A. SC-GS (Sparse-Control-Point Deformation Backbone — Sec. 4.5 / Fig. 9)
Pairs verification-gated `[A1, A2, A3, T1, T2]` growth with [SC-GS](https://github.com/yihua7/SC-GS) (`commit 3a9d2ad4`) to regularize monocular motion (e.g., removing D-NeRF floaters):

```bash
FLASH4DGS_ROOT=/path/to/Flash4DGS
git clone https://github.com/yihua7/SC-GS.git && cd SC-GS
git checkout 3a9d2ad4e4fc058b0763d446ae9e6b1be120b872

# Apply SC-GS integration hooks and copy the shared Flash4DGS allocator modules
git apply "$FLASH4DGS_ROOT/ports/scgs-flash4dgs.patch"
cp "$FLASH4DGS_ROOT"/scene/{appearance_allocator,band_probe,band_agreement}.py scene/
cp "$FLASH4DGS_ROOT"/utils/{fourdsh,training_resume}.py utils/

# Train and render with verification-gated 4DSH growth
python train_gui.py --source_path <dnerf_scene_dir> --model_path <out_dir> --is_blender --eval \
    --verified_growth --max_band 5
python render.py --model_path <out_dir> --mode render
```

#### B. Ex4DGS (Keyframe-Interpolated 4D Backbone)
Ports verification-gated 4DSH growth onto [Ex4DGS](https://github.com/junoh0820/Ex4DGS) (`commit 7fac6499`) across its static and keyframe-interpolated dynamic Gaussian populations:

```bash
FLASH4DGS_ROOT=/path/to/Flash4DGS
git clone https://github.com/junoh0820/Ex4DGS.git && cd Ex4DGS
git checkout 7fac64997164fde64732c80261e56adf66ca14df
git apply "$FLASH4DGS_ROOT/ports/ex4dgs-flash4dgs.patch"

# Train on an Ex4DGS config with 2 temporal Fourier bands (--tsh 2) and verified growth
python train_flash4dgs.py --configpath configs/techni/Fabien.json \
    -s <scene_dir> -m <out_dir> --tsh 2 --verified_growth
```

### 3. Integrating into Your Own Gaussian Backbone
To attach `VerifiedAppearanceAllocator` (`scene/appearance_allocator.py`) to another Gaussian Splatting codebase, only three hooks are required:
1. **DC initialization & prefix masking**: Initialize primitives at `level = 0` (DC only) and zero gradients/Adam moments of rows beyond each primitive's active prefix `l_i`.
2. **Zero-point next-band probe on `W`**: Evaluate the training loss gradient with respect to the zero-initialized candidate band `l_i + 1` across `|W|` observations (`scene/band_probe.py`), leaving the forward render unchanged.
3. **Disjoint joint-rendering verification on `R` and `V`**: Render the fixed agreement-scaled proposal (`scene/band_agreement.py`) under `torch.no_grad()` on pairwise disjoint `R` and `V` training views, committing `l_i <- l_i + 1` only when both checks decrease loss by at least `tau_rel`.

---

## Regression Tests

```bash
python tests/test_fourdsh_bands.py
python tests/test_allocator_commit_rollback.py
python tests/test_band_probe_isolation.py
python tests/test_flash4dgs_cps.py               # verifies bit-exact CPS rendering (requires CUDA build)
python tests/test_flash4dgs_inference.py         # verifies bit-exact pre-baked 4D inference (requires CUDA build)
```

---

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

## License

This codebase builds upon [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria / MPII), [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting), and [FastGS](https://github.com/fastgs/FastGS), and inherits the Gaussian-Splatting Research License (`LICENSE.md`). Vendored rasterizer components retain their respective upstream licenses.
