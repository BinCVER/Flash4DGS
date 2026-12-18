# Flash4DGS CUDA Rasterizer (`flash4dgs_rasterizer`)

Fused 4D Gaussian Splatting and Compact Prefix Storage (CPS) CUDA rasterizer for **Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering** (ICLR 2027).

## Key Features
- **In-kernel 4D Gaussian slicing & 4DSH evaluation** (`cuda_rasterizer/fourd.cuh`): fuses conditional 3D covariance, temporal marginal culling, and angular–temporal spherical-harmonic evaluation inside CUDA.
- **Per-Gaussian prefix band evaluation & Compact Prefix Storage (CPS)**: skips inactive trailing 4DSH rows per primitive and reads packed active prefixes directly via per-Gaussian row offsets with bit-identical output.
- **Pre-baked forward-only 4D inference kernel** (`bake_4d` + `render_gaussians`): precomputes frame-independent conditional 3D covariance and drift terms once at model load for kilohertz rendering.

## Build
```bash
pip install --no-build-isolation ./submodules/flash4dgs-rasterizer
```

## License
Derived from [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria / MPII), [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting), and [FastGS](https://github.com/fastgs/FastGS); distributed under the Gaussian-Splatting Research License (`LICENSE.md`).
