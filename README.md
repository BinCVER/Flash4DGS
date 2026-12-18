<div align="center">

# Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering

**Accepted to ICLR 2027**

[Guoxi Huang](https://edhuang1.github.io/)<sup>1,2</sup>, Ge Gao<sup>1</sup>, Zipeng Qi<sup>3</sup>, Haoran Wang<sup>1</sup>, Zeke Xie<sup>4</sup>, Nantheera Anantrasirichai<sup>1</sup>

<sup>1</sup>University of Bristol &emsp; <sup>2</sup>Aston University &emsp; <sup>3</sup>XYZ Embodied AI &emsp; <sup>4</sup>The Hong Kong University of Science and Technology (Guangzhou)

[![Project Page](https://img.shields.io/badge/Project_Page-Flash4DGS-2B6F62?style=for-the-badge)](https://bincver.github.io/Flash4DGS/)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR_2027-8C1B13?style=for-the-badge)](https://openreview.net/forum?id=peGRILBOdk)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-333333?style=for-the-badge)](https://openreview.net/pdf?id=peGRILBOdk)

</div>

<p align="center">
  <img src="https://bincver.github.io/Flash4DGS/assets/img/teaser.png" alt="Flash4DGS Teaser" width="100%">
</p>

## Overview

Capturing view- and time-dependent appearance with explicit Gaussian models can be costly when every primitive receives a full angular–temporal basis. Gaussians contribute unequally to rendered images, and their needs for directional and temporal variation differ. **Flash4DGS** activates 4D spherical-harmonic (4DSH) bands only after verifying that a concrete joint update improves rendering:

- **Zero-Point Band Probing**: Probes each Gaussian's next candidate band in `[A₁, A₂, A₃, T₁, T₂] = (3, 5, 7, 16, 16)` at zero coefficients, preserving the current rendering while measuring exact transmittance-weighted basis sensitivity.
- **Multi-View Gradient Agreement**: Measures directional consistency across views and time via normalized pairwise inner products to form bounded candidate updates.
- **Rendering-Verified Band Activation**: Commits candidate bands into **Compact Prefix Storage (CPS)** only when full joint rendering lowers reconstruction loss on two disjoint observation sets excluded from proposal construction.
- **Kilohertz 4D Rasterization**: Pairs CPS with a fused forward-only 4D CUDA inference kernel—reaching **1,841 FPS** on Neural 3D Video (**+0.86 dB** over 7k Uniform 4DSH, **6.4%** active non-DC rows, **71 MB** storage, **6.4 min** training) and **2,377 FPS** on MeetRoom.

| Benchmark | Resolution | Iterations | PSNR ↑ | LPIPS ↓ | Speed (FPS) ↑ | CPS Size ↓ | Active Non-DC Rows |
|---|---|---:|---:|---:|---:|---:|---:|
| **Neural 3D Video** (6 scenes) | `1352×1014` | 7k | **32.34 dB** | **0.046** | **1,841** | **71 MB** | **6.4%** |
| **MeetRoom** (3 scenes) | `1280×720` | 7k | **32.32 dB** | **0.042** | **2,377** | **46 MB** | **3.8%** |
| **Technicolor Light-Field** (5 scenes) | `2048×1088` | 20k | **33.79 dB** | **0.072** | **1,135** | **211 MB** | **24.2%** |
| **VRU Basketball** (2 scenes) | `1920×1080` | 7k | **29.18 dB** | **0.080** | **875** | **88 MB** | **7.6%** |

---

## Release Status

> **Code and pretrained weights are coming soon.** We are cleaning up the training scripts, CUDA rasterizer packaging, and checkpoint release archives. Please star/watch this repository for updates, and visit our [Interactive Project Page](https://bincver.github.io/Flash4DGS/) for novel-view trajectory comparisons.

- [x] Camera-ready paper ([OpenReview](https://openreview.net/forum?id=peGRILBOdk)) & [Interactive Project Page](https://bincver.github.io/Flash4DGS/)
- [ ] Training code, verification-gated 4DSH allocator & fused CUDA 4D CPS rasterizer (**Coming Soon**)
- [ ] Pretrained checkpoints across all 16 benchmark scenes (**Coming Soon**)

---

## Citation

If you find Flash4DGS useful in your research, please consider citing our ICLR 2027 paper:

```bibtex
@inproceedings{huang2027flash4dgs,
  title     = {Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering},
  author    = {Huang, Guoxi and Gao, Ge and Qi, Zipeng and Wang, Haoran and Xie, Zeke and Anantrasirichai, Nantheera},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=peGRILBOdk}
}
```

## Acknowledgements

This work was supported by the UKRI MyWorld Strength in Places Program (SIPF00006/1) and the EPSRC ECR International Collaboration Grants (EP/Y002490/1).

## License

Upon code release, this repository will follow the **Gaussian-Splatting License** (non-commercial research and evaluation use, inherited from upstream 3DGS / 4DGS / FastGS).
