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

Flash4DGS turns multi-view video into a 4D Gaussian scene that you can replay from any viewpoint. Each Gaussian starts with one colour and gets view- and time-dependent coefficients only where additional training views confirm that they lower the error, which keeps models small and fast. On Neural 3D Video it reaches 32.37 dB with 67 MB per scene, trains in 83 s and renders at 3,422 FPS on one RTX 4090.

**Contents:** [Updates](#updates) · [Setup](#setup) · [Data](#data) · [Training](#training) · [Viewer](#viewer) · [Evaluation](#evaluation) · [Pretrained models](#pretrained-models) · [Results](#results) · [FAQ](#faq) · [Citation](#citation)

## Updates

- **2026-12-28** – Updated [arXiv paper](https://arxiv.org/abs/2612.30011) and [project page](https://bincver.github.io/Flash4DGS/) with the factorized 4D slicing formulation and updated training and rendering benchmarks.
- **2026-12-27** – New README with a viewer guide. The data section now asks for the dense COLMAP point cloud (`--dense`), which all published Neural 3D Video, Technicolor and VRU results use.
- **2026-12-26** – New CUDA rasterizer and faster training code. A Neural 3D Video scene trains in 83 s instead of 365 s and renders 1.7× faster on one RTX 4090, at the same quality. The code is now under the Apache-2.0 license. The initial release stays on the branch [`v1`](https://github.com/BinCVER/Flash4DGS/tree/v1).
- **2026-12-22** – Browser viewer: play trained models, or watch a scene while it trains. The Uniform 4DSH baseline models are on Hugging Face.
- **2026-12-21** – Pretrained models of all 16 scenes released.
- **2026-12-18** – Paper, code and [project page](https://bincver.github.io/Flash4DGS/) released.

## Setup

You need Linux or WSL2, an NVIDIA GPU of the RTX 30 series or newer (compute capability 8.0 or higher), and `nvcc` from CUDA 12.3 to 12.9 (RTX 50 cards need 12.8 or 12.9). Tested with Python 3.12, PyTorch 2.11 (CUDA 12.8), RTX 4090 and RTX 5080. Training needs up to 6 GB of GPU memory, on Technicolor up to 10 GB.

```bash
git clone https://github.com/BinCVER/Flash4DGS.git
cd Flash4DGS
conda create -n flash4dgs python=3.12 -y
conda activate flash4dgs

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim.git@1272e21a282342e89537159e4bad508b19b34157

cd rasterizer && python setup.py build_ext --inplace && cd ..
```

Check the installation with a small synthetic scene. This takes less than a minute and ends with `Training finished.`:

```bash
python scripts/data/make_smoke_data.py data/smoke
python train.py -s data/smoke -m outputs/smoke --dynamic --backbone flash4dgs \
    --unstride_sh --unstride_geometry --stock_densify --white_background --eval --iterations 400 \
    --verified_growth --max_band 5 --csa_start_iter 100 --growth_end_iter 300 \
    --test_iterations 200 400 --save_iterations 400
```

## Data

A prepared scene looks like this:

```
data/N3V/sear_steak/
├── images/cam00_0000.png ...                     every frame of every camera
├── transforms_train.json, transforms_test.json   cameras and times
└── points3d.ply                                  starting point cloud
```

**[Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video)**

```bash
bash scripts/data/prep_n3v_scene.sh sear_steak                       # download, extract frames, write cameras
python scripts/data/n3v_colmap_init.py data/N3V/sear_steak --dense   # starting point cloud
```

`flame_salmon` is a split archive. Download its four `flame_salmon_1_split.*` files, join them with `zip -s 0 flame_salmon_1_split.zip --out flame_salmon.zip`, unpack, and move the folder to `data/N3V/flame_salmon` before you run the two commands.

**Other datasets**

```bash
# MeetRoom (https://github.com/AlgoHunt/StreamRF): folder with images/camNN_%04d.png
python scripts/data/prep_meetroom_undistort.py <raw_scene_dir> --out data/meetroom/<scene>
python scripts/data/n3v_colmap_init.py data/meetroom/<scene> --dense

# Technicolor (https://www.interdigital.com/data_sets/light-field-dataset): folder with cameras_parameters.txt
python scripts/data/prep_technicolor_scene.py <raw_scene_dir> --out data/technicolor/<Scene>
python scripts/data/n3v_colmap_init.py data/technicolor/<Scene> --dense

# D-NeRF: downloads all scenes; they start from random points
bash scripts/data/download_dnerf.sh
```

[VRU Basketball](https://huggingface.co/datasets/BestWJH/VRU_Basketball) has no script: undistort its 34 cameras to one pinhole camera, hold out `cam00`, `cam10`, `cam20` and `cam30`, write the layout above to `data/vru/<scene>`, and run `n3v_colmap_init.py` with `--dense`.

> **Check the starting point cloud.** `--dense` needs the `colmap` program with CUDA (we use the [conda-forge](https://anaconda.org/conda-forge/colmap) build). Without `--dense` a scene starts from about 6,000 points instead of 300,000. Without `points3d.ply` training starts from random points and gives no error. On `cut_roasted_beef` this lowers the PSNR from 34.28 dB to 33.92 dB and 31.30 dB. The training log must say `Initial point count: 300000` (about 100,000 on MeetRoom and D-NeRF).

**Your own videos** need synchronized cameras with known poses. Save the frames as `images/camNN_%04d.png` and write the two `transforms_*.json` files: `w`, `h`, `fl_x`, `cx`, `cy`, and for every picture `file_path` (without `.png`), `transform_matrix` (camera to world, OpenGL axes) and `time` in seconds. Then run `n3v_colmap_init.py <scene> --dense`.

## Training

```bash
bash scripts/train/n3dv.sh sear_steak        # result: outputs/n3dv/sear_steak
```

| Dataset | Launcher | Resolution | Iterations |
|---|---|---|---:|
| Neural 3D Video | `scripts/train/n3dv.sh <scene>` | 1352×1014 | 7,000 |
| MeetRoom | `scripts/train/meetroom.sh <scene>` | 1280×720 | 7,000 |
| Technicolor | `scripts/train/technicolor.sh <Scene>` | 2048×1088 | 20,000 |
| VRU Basketball | `scripts/train/vru.sh <scene>` | 1920×1080, 20 frames | 7,000 |
| D-NeRF | `scripts/train/dnerf.sh <scene>` | 400×400 | 15,000 |

The second argument is the output folder, and everything after it goes to `train.py`:

```bash
bash scripts/train/n3dv.sh sear_steak outputs/seed1 --seed 1
ARM=uniform bash scripts/train/n3dv.sh sear_steak outputs/uniform    # Uniform 4DSH baseline
```

The first run decodes all frames to `~/.cache/flash4dgs-frames` (about 25 GB for a Neural 3D Video scene) and reads them from there during training. Set `FLASH4DGS_FRAME_CACHE` to a folder on a fast SSD.

<details>
<summary><b>Main arguments of train.py</b></summary>

| Argument | Meaning |
|---|---|
| `-s`, `-m` | scene folder, output folder |
| `-r` | divides the picture size, e.g. `-r 2` |
| `--iterations` | length of the training; the schedules follow it |
| `--batch_size` | pictures per iteration |
| `--num_frames` | use only the first N frames |
| `--seed` | random seed |
| `--verified_growth`, `--max_band` | grow the coefficients per Gaussian, up to this band (5 = all) |
| `--growth_end_iter` | last iteration at which coefficients may grow |
| `--test_iterations`, `--save_iterations` | when to test and to save |
| `--checkpoint_iterations`, `--start_checkpoint` | save the full training state, resume from it |
| `--live_port`, `--live_ip`, `--live_interval`, `--live_keep_alive` | [live viewer](#watch-a-training-run) |

`python train.py --help` lists all of them.
</details>

## Viewer

<p align="center">
  <a href="https://bincver.github.io/Flash4DGS/viewer/"><img src="assets/viewer.jpg" alt="The browser viewer with the sear_steak scene" width="100%"></a>
</p>

The viewer runs in any browser with WebGL2. There is nothing to install, and your files are not uploaded.

### View a trained model

1. Open **[bincver.github.io/Flash4DGS/viewer](https://bincver.github.io/Flash4DGS/viewer/)**. It starts with `sear_steak`; **Checkpoints** on the left lists all released scenes.
2. To see your own model, press **Folder** and choose its output folder, e.g. `outputs/n3dv/sear_steak`, or drop the folder on the page.
3. Press `Space` to pause or play. Click a camera on the left to look through it (`TEST` marks the held-out view), then drag to move away from it.

To run the viewer from your own copy: `python -m http.server 8780 -d viewer`, then open `http://localhost:8780`.

### Watch a training run

1. Start the training with a port:
   ```bash
   bash scripts/train/n3dv.sh sear_steak outputs/n3dv --live_port 6010 --live_keep_alive
   ```
2. Open `http://127.0.0.1:6010` (the training log prints the address). The page shows the scene while it trains, with the loss, the test PSNR, the number of Gaussians and the active coefficients. You can pause the training or download the current model there.
3. If the GPU is in another machine, open a tunnel first and use the same address: `ssh -L 6010:127.0.0.1:6010 <user>@<gpu-host>`.

| Option | Meaning |
|---|---|
| `--live_port` | port of the page; 0 (default) turns it off |
| `--live_ip` | `127.0.0.1` by default; `0.0.0.0` lets other machines connect, without a password |
| `--live_interval` | seconds between two updates of the scene, 2 by default |
| `--live_keep_alive` | keep the page open after the training, until Ctrl+C |

### Controls

| Input | Action |
|---|---|
| Left drag / right drag / wheel | orbit / pan / zoom |
| Double-click | orbit around that point |
| `W` `A` `S` `D`, `Q` `E`, with `Shift` | fly, down and up, faster |
| `Space`, `[` `]` | play or pause, one frame back or forward |
| `1` – `7` | colour, band level, non-DC part, drift, lifespan, ellipsoids, depth |
| `V` | compare two settings side by side |
| `Alt`+click | show the values of one Gaussian |
| `K`, **WebM** | add a camera keyframe, record the flight as a video |
| `R`, `C`, `H`, `?` | reset the view, show the cameras, hide the panels, list all shortcuts |

[viewer/README.md](viewer/README.md) describes the panels, the file formats and links that open a scene directly.

## Evaluation

```bash
M=outputs/n3dv/sear_steak
python render.py -s data/N3V/sear_steak -m $M --skip_train --iteration 7000     # pictures of the held-out camera
python scripts/score_renders.py $M --iteration 7000                              # PSNR, SSIM, LPIPS
python scripts/export_cps_model.py -m $M --iteration 7000                        # small model file, cps_export.npz
python scripts/benchmark_fps.py $M --iteration 7000 --cps 1 --frozen 1           # FPS, on an idle GPU
```

Use `--iteration 20000` for Technicolor and `--iteration 15000` for D-NeRF.

## Pretrained models

All 16 scenes are on [Hugging Face](https://huggingface.co/laputazz/Flash4DGS) (one folder per scene) and under [Releases](https://github.com/BinCVER/Flash4DGS/releases/tag/v1.0) (one archive per dataset).

```bash
pip install -U huggingface_hub
hf download laputazz/Flash4DGS --include "n3dv/sear_steak/*" --local-dir models
python render.py -s data/N3V/sear_steak -m models/n3dv/sear_steak --skip_train --iteration 7000
```

## Results

Trained with the launchers in `scripts/train/` on one RTX 4090. N3DV quality and VRU PSNR are means of 3 seeds, the rest is one run. Training time excludes data loading.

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

## FAQ

- **My PSNR is lower than in the table.** Look for `Initial point count` in the training log, see [Data](#data). Two runs of one scene can differ by a few tenths of a dB, so compare the mean of three seeds.
- **Training is much slower than in the table.** The frame cache is probably on a slow disk. Set `FLASH4DGS_FRAME_CACHE` to an SSD.
- **How do I build on a machine without a GPU?** Set `TORCH_CUDA_ARCH_LIST` to the target card first: `8.6` for RTX 30, `8.9` for RTX 40, `12.0` for RTX 50.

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
