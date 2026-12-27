# Flash4DGS · Interactive 4D Studio

An interactive studio for [Flash4DGS](https://arxiv.org/abs/2612.30011) checkpoints: it plays dynamic
scenes in the browser straight from Compact Prefix Storage (CPS) files, and shows where each Gaussian
spends its 4DSH coefficients.

WebGL2 and plain ES modules. No build step, no dependencies, no CDN.

## Run

```bash
cd viewer
python -m http.server 8000      # then open http://localhost:8000
```

Any static host works, including GitHub Pages. Opening `index.html` from disk does not, because browsers
block modules and workers on `file://`.

The studio opens with the released `sear_steak` checkpoint (47 MB). From there:

- **Checkpoints** (left dock) streams any of the 16 released scenes—in both **Flash4DGS** (CPS) and matched
  **Uniform 4DSH** baseline variants (32 checkpoints total)—from
  [Hugging Face](https://huggingface.co/laputazz/Flash4DGS). Switching variants on the same scene preserves
  the camera pose and playback timestamp.
- **Open / Folder**, or drag and drop, reads local `.npz` / `.ply` / `.splat` / `cameras.json` files or a whole
  Flash4DGS checkpoint folder directly in the browser without uploading data to any server.
- **Live training** streams 4D Gaussians and prefix-band growth directly from a running
  `train.py --live_port 6010` (or `?live=http://127.0.0.1:6010`), hot-swapping updated splats while keeping the
  camera pose and playback timestamp.
- **Live Training Studio** (`train.html`) puts the same stream beside the loss and Test PSNR, the active rows per
  band, the schedule of R/V audits and every accepted promotion. `train.py` serves it at `http://127.0.0.1:6010/`;
  opened elsewhere, it connects by itself to a run at that address, or to the one in `train.html?live=<url>`.
  Without a run it opens local `.npz` / `.ply` files.
- **Links** open a scene directly: `?scene=n3dv/sear_steak`, `?scene=uniform/n3dv/sear_steak`,
  `?live=http://127.0.0.1:6010`, or `?url=<file>&cameras=<cameras.json>` for files on any CORS-enabled host.

| File | Contents |
|---|---|
| `cps_export.npz` | Flash4DGS CPS checkpoint, stored or deflated |
| `point_cloud.ply` | Dense Flash4DGS or static 3DGS point cloud, binary little-endian |
| `prefix_levels.npy` | Level map of a dense PLY, dropped with it or after it. Without one, a Gaussian's level is the lowest that covers its last non-zero row |
| `.splat` | Static splats with DC colour |
| `cameras.json` | Capture rig, dropped with a scene or after it |
| `cfg_args`, `backend_config.json` | Settings that `train.py` writes beside `cameras.json`: the size of the training pictures and the tile factor. A folder brings them along |

## Features

- **Prefix capacity.** Cap the active band from DC to T2 in the shader, show or solo single levels, and
  read the level histogram, active rows and file sizes. "Dense" is the PLY plus its level map; sizes for a
  cap or a subset are estimates of what such a file would take.
- **Compare.** A draggable divider with the full 4DSH render on the right and a lower cap or a diagnostic
  mode on the left.
- **Render modes.** RGB, band level, non-DC contribution, drift speed, lifespan, ellipsoids and depth.
- **Inspector.** Alt+click a Gaussian for its position, opacity, drift, temporal support and coefficient
  norm per band. The viewport shows its 2σ outline and its drift over μ ± 2σ.
- **Cameras.** Click a rig camera to fly there. `TEST` marks held-out views. Until you move, the view never shows
  more than that camera's sensor saw.
- **Timeline.** Scrub over the number of alive Gaussians, loop or ping-pong, and set camera keyframes for a
  spline flythrough.
- **Export.** PNG of the current view, or one pass over the clip as WebM. Both leave out the grid and other
  helpers. WebM records in real time, so a slow GPU drops frames.

## Controls

| | |
|---|---|
| Left drag / right, middle or Shift drag / wheel | Orbit / pan / zoom |
| Double-click | Orbit around that point |
| `W` `A` `S` `D`, `Q` `E`, `Shift` | Fly, down and up, faster |
| `Space`, `[` `]` | Play or pause, step one frame |
| `1`–`7` | Render modes |
| `V` | Compare |
| `K` | Add a camera keyframe (right-click its diamond to delete it) |
| `I`, `F`, `Esc` | Inspect tool, focus the selection, clear it |
| `R`, `G`, `C` | Reset the view, grid, camera frustums |
| `H`, `?` | Hide the interface, list the shortcuts |

## Code

| File | Role |
|---|---|
| `js/fourd-math.js` | 4D covariance slicing, 4DSH basis, projection, picking, capacity accounting |
| `js/loaders.js` | NPZ, NPY, PLY, `.splat` and `cameras.json` parsers, streaming download, demo scene |
| `js/renderer.js` | WebGL2 renderer; its GLSL mirrors `fourd-math.js` |
| `js/sort-worker.js` | Temporal culling and depth sort |
| `js/camera.js` | Camera controller, keyframe path, framing, PNG and WebM capture |
| `js/app.js` | Studio state, scene input, frame loop, interface wiring |
| `js/timeline.js`, `js/inspector.js`, `js/gizmo.js` | Timeline, right dock, axis gizmo |
| `js/train-studio.js` | Live Training Studio: training telemetry, charts and snapshot stream |

## Verification

```bash
node verify_math.mjs <checkpoint_dir>      # holds sear_steak's cps_export.npz and cameras_rig.json
```

This needs Node (tested with version 24) and a Python with NumPy (set `PYTHON` to choose one). It loads the checkpoint
through `loaders.js` and compares `fourd-math.js` with `verify_reference.py`, an independent NumPy version of
the rasterizer's equations. It checks the baked covariance, drift and temporal variance, and the colour,
slice and projection of 100 Gaussians across all levels at three times, with a tolerance of 1e-5. It also
checks the camera rig, the framing of its sensors, the choice among local files and the syntax of every module.

The rendered image was compared with the CUDA rasterizer and with the photos of a held-out camera, at the size of the
training pictures (models trained with this code, PSNR in dB, mean of three frames):

| Scene | WebGL vs CUDA | WebGL vs photo | CUDA vs photo |
|---|---|---|---|
| `sear_steak` | 54.04 | 34.38 | 34.37 |
| `cut_roasted_beef` | 53.58 | 33.97 | 33.96 |
| `coffee_martini` | 52.10 | 28.58 | 28.56 |
| `discussion` | 52.65 | 31.87 | 31.86 |

The two differ on purpose. The rasterizer cuts splats off at the borders of 16 × 16 tiles (`--tile_mult`), which would
show as blocks in a free view, so the viewer lets them fade out over the same distance. On a canvas finer than the
training pictures it also widens the low-pass, or thin splats would break up.

## Limits

- `cameras.json` stores no principal point, so the off-centre Technicolor cameras open slightly shifted from
  their images.
- `.npz` files of 4 GB or more (ZIP64) are not supported.
- A scene must fit the GPU's texture size limit. The largest release, Birthday (1.63 M Gaussians, 442 MB),
  does on a desktop GPU.
