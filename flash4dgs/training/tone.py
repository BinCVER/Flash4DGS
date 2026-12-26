"""Per-rig-camera colour gain controller (--camera_tone) for the training loop."""

import os
import sys

import torch

from .rig import rig_cameras, rig_not_fixed


class CameraToneController:
    """Resolve, step, log, checkpoint and save per-camera training colour gains."""

    def __init__(self, opt, scene, gaussians, appearance_only, checkpoint,
                 checkpoint_training_state):
        """Resolve --camera_tone (auto/on/off), bind gains to cameras and restore state."""
        # --camera_tone: one colour gain per rig camera on the training renders (flash4dgs/training/camera_tone.py).
        # auto (the default) / on / off; a bool stands for opts that predate the switch.
        tone_mode = getattr(opt, "camera_tone", "off")
        if isinstance(tone_mode, bool):
            tone_mode = "on" if tone_mode else "off"
        tone_mode = str(tone_mode)
        tone_on = tone_mode == "on"
        if tone_mode == "auto":
            why_not = (
                "not defined for --appearance_only_iter" if appearance_only else
                None)
            if why_not is None:
                rig = rig_not_fixed(scene, True)
                why_not = f"not a fixed rig ({rig})" if rig else None
            if why_not:
                print(f"[camera tone] off (--camera_tone auto): {why_not}")
            else:
                tone_on = True
        self.camera_tone = None
        self.tone_names = None
        if tone_on:
            if appearance_only:
                sys.exit("--camera_tone is not defined for --appearance_only_iter")
            from flash4dgs.training.camera_tone import CameraTone
            _, tone_names, _, tone_assignment, _ = rig_cameras(scene)
            if len(tone_names) > 64:
                sys.exit(f"--camera_tone is meant for a fixed rig; this scene has "
                         f"{len(tone_names)} distinct training poses")
            for cam, tone_index in zip(scene.getTrainCameras(), tone_assignment):
                cam.tone_index = tone_index
            camera_tone = CameraTone(
                tone_names, lr=float(opt.camera_tone_lr),
                lr_final=0.1 * float(opt.camera_tone_lr), max_steps=int(opt.iterations))
            if "camera_tone" in checkpoint_training_state:
                try:
                    camera_tone.load_state_dict(checkpoint_training_state["camera_tone"])
                except ValueError as error:
                    sys.exit(str(error))
            elif checkpoint is not None:
                print("[camera tone] WARNING: the checkpoint carries no camera gains; they start at zero")
            gaussians.camera_tone = camera_tone
            self.camera_tone = camera_tone
            self.tone_names = tone_names
            print(f"[camera tone] {len(tone_names)} rig cameras, one colour gain per camera on the "
                  f"training renders (zero mean over the cameras; the held-out camera "
                  f"is rendered as it is), lr {float(opt.camera_tone_lr):g}")
        elif "camera_tone" in checkpoint_training_state:
            print("[camera tone] WARNING: the checkpoint was trained with --camera_tone and this run "
                  "continues without it: the model was fitted to gain-corrected renders")

    @property
    def enabled(self):
        """Whether per-camera colour gains are active for this run."""
        return self.camera_tone is not None

    def step(self, iteration):
        """Advance the camera-tone optimizer and re-apply the zero-mean gauge."""
        if self.camera_tone is not None:
            self.camera_tone.step(iteration)

    def log_summary(self, iteration):
        """Print the 1000-iteration summary of the largest camera log-gains."""
        if self.camera_tone is None:
            return
        peak, per_camera = self.camera_tone.summary()
        ranked = sorted(zip(per_camera, self.tone_names),
                        key=lambda item: -max(abs(v) for v in item[0]))[:6]
        print(f"[camera tone] at {iteration}: largest |log gain| {peak:.3f}; R/G/B "
              + " ".join(f"{name}:{r:+.3f}/{g:+.3f}/{b:+.3f}"
                         for (r, g, b), name in ranked))

    def save(self, model_path):
        """Persist camera_tone.pt alongside saved models when gains are active."""
        if self.camera_tone is not None:
            torch.save({"cameras": self.tone_names,
                        "log_gain": self.camera_tone.gain.detach().cpu()},
                       os.path.join(model_path, "camera_tone.pt"))

    def state_dict(self):
        """Return checkpointable state dict, or None when inactive."""
        return self.camera_tone.state_dict() if self.camera_tone is not None else None
