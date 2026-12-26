#!/usr/bin/env bash
# Flash4DGS on one prepared Technicolor light-field scene (2048x1088, 20k iterations).
# Usage: bash scripts/train/technicolor.sh <Scene> [out_root=outputs/technicolor] [extra train.py flags]
set -euo pipefail
cd "$(dirname "$0")/../.."
scene="$1"; shift
out_root="${1:-outputs/technicolor}"; shift 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "${ARM:-flash4dgs}" = "uniform" ]; then
    python train.py -s "data/technicolor/$scene" -m "$out_root/$scene" \
        --dynamic --backbone flash4dgs --unstride_sh --unstride_geometry --stock_densify \
        --batch_size 4 --eval -r 1 --scene_extent 2.5 --sh_degree 3 --cache_images_uint8 --data_device cpu \
        --iterations 15000 --test_iterations 15000 --save_iterations 15000 \
        --t_init_fraction 0.1414 --densify_until_num_points 1600000 \
        --opacity_reset_interval 3000 --final_prune_schedule scaled \
        --densify_until_iter 7500 --position_lr_max_steps 15000 \
        --rig_guard off --rig_guard_undrawn off --camera_tone off \
        --t_step_frames off --opacity_decay_visible 0 "$@"
else
    python train.py -s "data/technicolor/$scene" -m "$out_root/$scene" \
        --dynamic --backbone flash4dgs --unstride_sh --unstride_geometry --stock_densify \
        --batch_size 4 --eval -r 1 --scene_extent 2.5 --sh_degree 3 --cache_images_uint8 --data_device cpu \
        --iterations 20000 --test_iterations 20000 --save_iterations 20000 \
        --verified_growth --max_band 5 --growth_end_iter 9333 \
        --t_init_fraction 0.035 --densify_until_num_points -1 \
        --opacity_decay_visible 0.998 --opacity_reset_interval 20001 \
        --final_prune_opacity 0.02 --tile_mult 0.5 "$@"
fi
