#!/usr/bin/env bash
# Flash4DGS on one undistorted VRU Basketball scene (1920x1080, first 20 frames, 7k iterations).
# Usage: bash scripts/train/vru.sh <scene> [out_root=outputs/vru] [extra train.py flags]
set -euo pipefail
cd "$(dirname "$0")/../.."
scene="$1"; shift
out_root="${1:-outputs/vru}"; shift 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "${ARM:-flash4dgs}" = "uniform" ]; then
    python train.py -s "data/vru/$scene" -m "$out_root/$scene" \
        --dynamic --backbone flash4dgs --unstride_sh --unstride_geometry --stock_densify \
        --batch_size 4 --eval -r 1 --scene_extent 2.5 --num_frames 20 --sh_degree 3 \
        --cache_images_uint8 --data_device cpu \
        --iterations 10000 --test_iterations 10000 --save_iterations 10000 \
        --t_init_fraction 0.1414 --densify_until_num_points 1600000 \
        --opacity_reset_interval 3000 --final_prune_schedule scaled \
        --densify_until_iter 5000 --position_lr_max_steps 10000 \
        --rig_guard off --rig_guard_undrawn off --camera_tone off \
        --t_step_frames off --opacity_decay_visible 0 --tile_mult 0.5 "$@"
else
    python train.py -s "data/vru/$scene" -m "$out_root/$scene" \
        --dynamic --backbone flash4dgs --unstride_sh --unstride_geometry --stock_densify \
        --batch_size 4 --eval -r 1 --scene_extent 2.5 --num_frames 20 --sh_degree 3 \
        --cache_images_uint8 --data_device cpu \
        --iterations 7000 --test_iterations 7000 --save_iterations 7000 \
        --verified_growth --max_band 5 --growth_end_iter 3267 \
        --t_init_fraction 0.035 --densify_until_num_points -1 --opacity_reset_interval -1 \
        --opacity_decay_visible -1 --final_prune_opacity 0.1 --tile_mult 1.0 "$@"
fi
