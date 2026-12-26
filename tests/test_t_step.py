"""CPU checks of --t_step_frames (flash4dgs/utils/training_resume.py resolve_t_step and apply_t_step, the call train.py makes):
the Adam step of the temporal centres in frames, and that the earlier rule is left untouched wherever the option
does not apply.

Run: python tests/test_t_step.py
"""
import json
import math
import os
import sys
from argparse import ArgumentParser
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.config.arguments import OptimizationParams
from flash4dgs.utils.training_resume import T_STEP_FRAMES_AUTO, apply_t_step, resolve_t_step

POSITION_LR = 0.00016
# spatial_lr_scale of the six N3DV scenes (coffee_martini, cook_spinach, cut_roasted_beef, flame_salmon,
# flame_steak, sear_steak), from the training logs
N3DV_EXTENTS = (2.4752, 2.5097, 2.5383, 2.4593, 2.5095, 2.5079)


def clip(frames, cameras=3, span=1.0):
    """Timestamps of a rig: every camera at every frame, in a mixed order."""
    times = [span * index / (frames - 1) for index in range(frames)]
    return [t for _ in range(cameras) for t in reversed(times)]


def views_of(frames, cameras):
    """The camera index of every view of clip(frames, cameras)."""
    return [camera for camera in range(cameras) for _ in range(frames)]


def must_not_be_called():
    raise AssertionError("evaluated where it must not be")


def close(a, b, tolerance=1e-12):
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def resolve(mode, frames, extent, explicit=-1.0, cameras=3, span=1.0, rig=None, views=None):
    return resolve_t_step(mode, explicit, POSITION_LR, extent, clip(frames, cameras, span), not_a_rig=rig,
                          camera_of_view=views)


def main():
    assert T_STEP_FRAMES_AUTO == 0.012

    # 1. A fixed rig, 300 frames (N3DV, MeetRoom): 0.012 frame whatever the extent.
    for extent in N3DV_EXTENTS + (2.5, 7.3):
        lr, record = resolve("auto", 300, extent, views=views_of(300, 3))
        assert close(lr * extent, 0.012 / 299), (extent, lr)
        assert record["rule"] == "frames" and record["frames"] == 300 and record["step_frames"] == 0.012
        assert close(record["earlier_step_frames"], POSITION_LR * extent * 299)
    # The confirmation runs were given --position_t_lr_init 0.000016, i.e. 0.0118-0.0122 frame on these extents:
    # the default is within -1.2% to +2.0% of them in learning rate, not bit for bit.
    ratios = [(0.012 / 299) / (0.000016 * extent) for extent in N3DV_EXTENTS]
    assert all(0.98 < r < 1.025 for r in ratios), ratios
    _, record = resolve("auto", 300, 2.51)
    assert 0.119 < record["earlier_step_frames"] < 0.121             # the ten-fold step this option removes

    # 2. The step is in frames, and auto only lowers it: a 50-frame rig (Technicolor, extent 2.5: earlier step
    #    0.0196 frame) is lowered; 31 frames or fewer (0.012 or less) keep the earlier rule (VRU's 20 frames: 0.0076).
    lr, record = resolve("auto", 50, 2.5, views=views_of(50, 3))
    assert close(lr * 2.5, 0.012 / 49) and record["rule"] == "frames" and close(record["earlier_step_frames"], 0.0196)
    for frames in (20, 30, 2):
        lr, record = resolve("auto", frames, 2.5, views=must_not_be_called)
        assert lr == -1.0 and record["rule"] == "position_lr_init" and "not larger" in record["why"], frames
        assert close(record["step_frames"], POSITION_LR * 2.5 * (frames - 1))
    lr, record = resolve("auto", 32, 2.5)
    assert record["rule"] == "frames" and close(lr * 2.5, 0.012 / 31)
    lr, record = resolve("auto", 300, 3.0, span=299 / 30)          # an axis in seconds (30 fps)
    assert close(lr * 3.0, 0.012 / 30, 1e-9) and close(record["frame_spacing"], 1 / 30, 1e-9)

    # 3. Not a rig (a monocular sequence), or switched off: the earlier rule, and the value handed back is the
    #    untouched negative default, so GaussianModel.training_setup computes exactly what it did.
    reason = "a training pose seen at 1 timestamp(s): a moving camera, not a rig"
    lr, record = resolve("auto", 100, 4.0, cameras=1, rig=lambda: reason, views=must_not_be_called)
    assert lr == -1.0 and record["rule"] == "position_lr_init" and reason in record["why"]
    assert close(record["step_frames"], POSITION_LR * 4.0 * 99)
    lr, record = resolve("off", 300, 2.5, rig=must_not_be_called, views=must_not_be_called)
    assert lr == -1.0 and record["rule"] == "position_lr_init" and record["why"] == "--t_step_frames off"
    lr, record = resolve_t_step("auto", -1.0, POSITION_LR, 2.5, [0.5, 0.5, 0.5], not_a_rig=must_not_be_called)
    assert lr == -1.0 and record["step_frames"] is None and "fewer than two" in record["why"]

    # 4. --position_t_lr_init >= 0 wins over every mode and is passed through bit for bit.
    for mode in ("auto", "off", "0.05"):
        lr, record = resolve(mode, 300, 2.5, explicit=0.000016, rig=must_not_be_called, views=must_not_be_called)
        assert lr == 0.000016 and record["rule"] == "position_t_lr_init"
        assert close(record["step_frames"], 0.000016 * 2.5 * 299)
    lr, _ = resolve("auto", 300, 2.5, explicit=0.0, rig=must_not_be_called)
    assert lr == 0.0                                                  # an explicit zero freezes t_mean, as before

    # 5. A number of frames applies on any clip, rig or not, short or long, and is spelled as argparse hands it over.
    lr, record = resolve(" 0.02 ", 100, 4.0, cameras=1, rig=must_not_be_called, views=must_not_be_called)
    assert close(lr * 4.0, 0.02 / 99) and record["rule"] == "frames" and record["step_frames"] == 0.02
    lr, _ = resolve("0.012", 20, 2.5, rig=must_not_be_called)          # no cap for an explicit number
    assert close(lr * 2.5, 0.012 / 19)
    lr, _ = resolve("AUTO", 300, 2.5)
    assert close(lr * 2.5, 0.012 / 299)

    # 6. Refused values.
    for bad in ("fast", "0", "-0.012", "nan", "inf", ""):
        try:
            resolve(bad, 300, 2.5)
        except ValueError:
            continue
        raise AssertionError(f"--t_step_frames {bad!r} was accepted")
    for bad_scale in (0.0, -1.0, float("nan")):
        try:
            resolve("auto", 300, bad_scale)
        except ValueError:
            continue
        raise AssertionError(f"spatial_lr_scale {bad_scale!r} was accepted")
    try:
        resolve_t_step("0.012", -1.0, POSITION_LR, 2.5, [0.0], not_a_rig=None)
    except ValueError:
        pass
    else:
        raise AssertionError("a number of frames was accepted on a single timestamp")

    # 7. Timestamps: duplicates, order and float noise below 1e-9 do not change the frame count or the spacing
    #    (the two copies of a timestamp differ, so the rounding is what merges them).
    noisy = [index / 299 + (1e-12 if copy else -1e-12) for copy in (0, 1) for index in range(300)]
    lr_noisy, record = resolve_t_step("auto", -1.0, POSITION_LR, 2.5, noisy, not_a_rig=None)
    assert record["frames"] == 300 and close(lr_noisy * 2.5, 0.012 / 299, 1e-9)

    # 8. On a rig the cameras must share the timestamps: unsynchronised cameras (sub-frame offsets) or a mix of
    #    float32 and float64 timestamps are refused instead of being read as thousands of frames; a few missing
    #    frames are not.
    unsync = [index / 299 + camera * 0.0017 / 299 for camera in range(20) for index in range(300)]
    mixed = [float(f"{index / 299:.7g}") if camera % 2 else index / 299 for camera in range(20) for index in range(300)]
    for times in (unsync, mixed):
        try:
            resolve_t_step("auto", -1.0, POSITION_LR, 2.5, times, not_a_rig=None, camera_of_view=views_of(300, 20))
        except ValueError as error:
            assert "do not share" in str(error)
            continue
        raise AssertionError("timestamps that the cameras do not share were accepted")
    gaps = [t for camera in range(16) for t in (index / 49 for index in range(50)) if not (camera == 3 and t == 22 / 49)]
    gap_views = [camera for camera in range(16) for index in range(50) if not (camera == 3 and index == 22)]
    lr, record = resolve_t_step("auto", -1.0, POSITION_LR, 2.5, gaps, not_a_rig=None, camera_of_view=gap_views)
    assert record["rule"] == "frames" and record["frames"] == 50 and close(lr * 2.5, 0.012 / 49)
    shifted = [t for camera in range(16) for t in (index / 49 for index in range(50)) if t != camera / 49]
    shifted_views = [camera for camera in range(16) for index in range(50) if index != camera]
    lr, record = resolve_t_step("auto", -1.0, POSITION_LR, 2.5, shifted, not_a_rig=None, camera_of_view=shifted_views)
    assert record["rule"] == "frames" and record["frames"] == 50          # every camera lacks a different frame

    # 9. The call train.py makes (apply_t_step): what reaches GaussianModel.training_setup, the record and the line.
    def cameras(frames, count):
        return [SimpleNamespace(time=t) for t in clip(frames, count)]

    def opt(mode="auto", explicit=-1.0):
        return SimpleNamespace(t_step_frames=mode, position_t_lr_init=explicit, position_lr_init=POSITION_LR)

    calls = []
    o = opt()
    record, line = apply_t_step(o, SimpleNamespace(gaussian_dim=4, spatial_lr_scale=2.5095), cameras(300, 3), True,
                                not_a_rig=lambda: calls.append("rig"), camera_of_view=lambda: views_of(300, 3))
    assert calls == ["rig"]                                             # the rig test runs, once
    assert close(o.position_t_lr_init * 2.5095, 0.012 / 299) and close(record["lr"], 0.012 / 299)
    assert line.startswith("[t step] t_mean moves 0.012 frame per Adam step (--t_step_frames auto")
    json.dumps(record, allow_nan=False)
    o = opt()
    record, line = apply_t_step(o, SimpleNamespace(gaussian_dim=4, spatial_lr_scale=4.0), cameras(100, 1), True,
                                not_a_rig=lambda: reason, camera_of_view=must_not_be_called)
    assert o.position_t_lr_init == -1.0 and record["rule"] == "position_lr_init" and close(record["lr"], POSITION_LR * 4.0)
    assert reason in line and line.startswith("[t step] t_mean is trained with position_lr_init")
    json.dumps(record, allow_nan=False)
    o = opt("off")
    record, line = apply_t_step(o, SimpleNamespace(gaussian_dim=4, spatial_lr_scale=2.5), cameras(300, 3), True,
                                not_a_rig=must_not_be_called, camera_of_view=must_not_be_called)
    assert o.position_t_lr_init == -1.0 and "--t_step_frames off" in line
    o = opt("auto", 0.000016)
    record, line = apply_t_step(o, SimpleNamespace(gaussian_dim=4, spatial_lr_scale=2.5), cameras(300, 3), True,
                                not_a_rig=must_not_be_called)
    assert o.position_t_lr_init == 0.000016 and line.startswith("[t step] --position_t_lr_init 1.6e-05 is given: ")
    for gaussians, dynamic in ((SimpleNamespace(gaussian_dim=4, spatial_lr_scale=2.5), False),
                               (SimpleNamespace(gaussian_dim=3, spatial_lr_scale=2.5), True),
                               (SimpleNamespace(gaussian_dim=4, spatial_lr_scale=0), True),
                               (SimpleNamespace(gaussian_dim=4, spatial_lr_scale=None), True),
                               (SimpleNamespace(gaussian_dim=4, spatial_lr_scale=float("nan")), True)):
        o = opt()
        assert apply_t_step(o, gaussians, cameras(300, 3), dynamic, not_a_rig=must_not_be_called,
                            camera_of_view=must_not_be_called) == (None, None)
        assert o.position_t_lr_init == -1.0                             # not applicable: nothing changes

    # 10. The command line: default auto; off and a number arrive as strings.
    parser = ArgumentParser()
    group = OptimizationParams(parser)
    assert group.extract(parser.parse_args([])).t_step_frames == "auto"
    assert group.extract(parser.parse_args([])).position_t_lr_init == -1.0
    assert group.extract(parser.parse_args(["--t_step_frames", "off"])).t_step_frames == "off"
    assert group.extract(parser.parse_args(["--t_step_frames", "0.02"])).t_step_frames == "0.02"
    assert math.isclose(group.extract(parser.parse_args(["--position_t_lr_init", "0.000016"])).position_t_lr_init,
                        0.000016)
    print("test_t_step PASS")


if __name__ == "__main__":
    main()
