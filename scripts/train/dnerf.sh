#!/usr/bin/env bash
# Flash4DGS on one D-NeRF monocular scene (white background, half resolution, 15k iterations).
# Usage: bash scripts/train/dnerf.sh <scene> [out_root=outputs/dnerf] [extra train.py flags]
set -euo pipefail
cd "$(dirname "$0")/../.."
scene="$1"; shift
out_root="${1:-outputs/dnerf}"; shift 2>/dev/null || true
GROWTH="--verified_growth --max_band 5"
[ "${ARM:-flash4dgs}" = "uniform" ] && GROWTH=""
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train.py -s "data/dnerf/$scene" -m "$out_root/$scene" \
    --dynamic --backbone flash4dgs --unstride_sh --unstride_geometry --stock_densify \
    --white_background --batch_size 8 --eval -r 2 --sh_degree 3 \
    --iterations 15000 --test_iterations 15000 --save_iterations 15000 \
    --t_init_fraction 0.1414 --position_lr_max_steps 12000 --scaling_lr 0.0025 --rotation_lr 0.0005 \
    --highfeature_lr 0.0025 --lowfeature_lr 0.00125 --opacity_lr 0.0125 \
    --rig_guard off --camera_tone off --t_step_frames off --densify_until_iter 15000 \
    --final_prune_schedule legacy $GROWTH "$@"
