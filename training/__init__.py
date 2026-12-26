"""Own training-loop components extracted from train.py."""

from .densify import DensificationController, ceiling_skips
from .growth import (
    GrowthController,
    create_growth_driver,
    freeze_appearance_only,
    init_csa_levels,
    log_init_state_hash,
)
from .opacity import OPACITY_DECAY_VISIBLE_AUTO, OpacityController, opacity_lr_state
from .options import (
    TrainingSchedule,
    bind_mip_filters,
    resolve_schedule_options,
    resolve_sh_and_schedule,
    validate_training_options,
)
from .records import LossRecorder, append_run_resolved, keep_tb_file_open, write_run_records
from .resume import (
    STANDARD_3DGS_LOSS_CONTRACT,
    _loss_contract,
    _validate_csa_checkpoint_loss_contract,
    build_training_state,
    check_restored_t_lr,
    load_checkpoint_payload,
    reconcile_restored_csa,
    restore_camera_pool_and_rng,
)
from .rig import (
    RIG_CENSUS,
    RigGuard,
    configure_rig_guard,
    new_rig_pruned,
    rig_cameras,
    rig_cloud_start,
    rig_not_fixed,
)
from .tone import CameraToneController
from .vram import VramWatchdog

__all__ = [
    "CameraToneController",
    "DensificationController",
    "GrowthController",
    "LossRecorder",
    "OPACITY_DECAY_VISIBLE_AUTO",
    "OpacityController",
    "RIG_CENSUS",
    "RigGuard",
    "STANDARD_3DGS_LOSS_CONTRACT",
    "TrainingSchedule",
    "VramWatchdog",
    "_loss_contract",
    "_validate_csa_checkpoint_loss_contract",
    "append_run_resolved",
    "bind_mip_filters",
    "build_training_state",
    "ceiling_skips",
    "check_restored_t_lr",
    "configure_rig_guard",
    "create_growth_driver",
    "freeze_appearance_only",
    "init_csa_levels",
    "keep_tb_file_open",
    "load_checkpoint_payload",
    "log_init_state_hash",
    "new_rig_pruned",
    "opacity_lr_state",
    "reconcile_restored_csa",
    "resolve_schedule_options",
    "resolve_sh_and_schedule",
    "restore_camera_pool_and_rng",
    "rig_cameras",
    "rig_cloud_start",
    "rig_not_fixed",
    "validate_training_options",
    "write_run_records",
]
