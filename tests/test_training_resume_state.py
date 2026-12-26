"""CPU regression checks for exact training-stream checkpoint state."""

import io
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.utils.training_resume import (
    capture_camera_stack,
    capture_rng_state,
    restore_camera_stack,
    restore_rng_state,
    scheduled_densification_iterations,
    scheduled_fastgs_final_prunes,
)


def _run_stream(pool, stack, steps):
    events = []
    for _ in range(steps):
        if not stack:
            stack = pool.copy()
        index = random.randint(0, len(stack) - 1)
        camera = stack.pop(index)
        events.append((
            camera.image_name,
            random.random(),
            float(np.random.random()),
            torch.rand(3),
        ))
    return events, stack


def _assert_events_equal(first, second):
    assert len(first) == len(second)
    for lhs, rhs in zip(first, second):
        assert lhs[:3] == rhs[:3]
        assert torch.equal(lhs[3], rhs[3])


def _round_trip(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


def _test_rng_and_remaining_stack_exactness():
    for split in (5, 7):
        random.seed(31)
        np.random.seed(37)
        torch.manual_seed(41)
        pool = [
            SimpleNamespace(image_name=f"camera-{index}")
            for index in range(7)
        ]
        _, stack = _run_stream(pool, pool.copy(), split)
        payload = _round_trip({
            "rng": capture_rng_state(),
            "stack": capture_camera_stack(stack),
        })
        golden, golden_stack = _run_stream(pool, stack, 12)

        # Prove restoration does not accidentally depend on object identity or
        # on the order of the lookup collection.
        fresh_pool = [
            SimpleNamespace(image_name=f"camera-{index}")
            for index in range(7)
        ]
        restored_stack = restore_camera_stack(
            list(reversed(fresh_pool)), payload["stack"])
        random.seed(101)
        np.random.seed(103)
        torch.manual_seed(107)
        restore_rng_state(payload["rng"])
        resumed, resumed_stack = _run_stream(
            fresh_pool, restored_stack, 12)

        _assert_events_equal(golden, resumed)
        assert capture_camera_stack(golden_stack) \
            == capture_camera_stack(resumed_stack)

    cameras = [
        SimpleNamespace(image_name="a"),
        SimpleNamespace(image_name="b"),
    ]
    for bad_names in (["a", "a"], ["missing"]):
        try:
            restore_camera_stack(cameras, bad_names)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid saved camera identities were accepted")
    print("global RNG + remaining camera-stack exact resume: PASS")


def _test_growth_window_and_fastgs_prunes():
    densification = scheduled_densification_iterations(
        500, 15_000, 100, 30_000)
    assert densification[0] == 600
    assert densification[-1] == 14_900
    assert 500 not in densification and 15_000 not in densification
    assert scheduled_densification_iterations(
        100, 301, 50, 400) == (150, 200, 250, 300)
    prunes = scheduled_fastgs_final_prunes(15_000, 30_000)
    assert prunes == (18_000, 21_000, 24_000, 27_000)
    assert scheduled_fastgs_final_prunes(
        22_000, 30_000) == (24_000, 27_000)
    # Runs of 30k or more keep the official schedule; shorter runs get it scaled to their length.
    assert scheduled_fastgs_final_prunes(15_000, 40_000) == prunes
    assert scheduled_fastgs_final_prunes(7_500, 15_000) == (9_000, 10_500, 12_000, 13_500)
    assert scheduled_fastgs_final_prunes(15_000, 15_000) == ()
    assert scheduled_fastgs_final_prunes(6_000, 12_000) == (7_200, 8_400, 9_600, 10_800)
    assert scheduled_fastgs_final_prunes(10_000, 20_000) == (12_000, 14_000, 16_000, 18_000)
    # "legacy" is the unscaled schedule for every run length.
    assert scheduled_fastgs_final_prunes(10_000, 15_000, "legacy") == ()
    assert scheduled_fastgs_final_prunes(15_000, 20_000, "legacy") == (18_000,)
    assert scheduled_fastgs_final_prunes(15_000, 25_000, "legacy") == (18_000, 21_000, 24_000)
    assert scheduled_fastgs_final_prunes(15_000, 30_000, "legacy") == prunes
    for du, it in ((7_500, 15_000), (10_000, 15_000), (15_000, 18_000), (5, 22_000)):
        old = tuple(range(((max(15_000, du) // 3_000) + 1) * 3_000, min(30_000, it), 3_000))
        assert scheduled_fastgs_final_prunes(du, it, "legacy") == old, (du, it)
    print("scheduled final prunes: PASS")


def main():
    _test_rng_and_remaining_stack_exactness()
    _test_growth_window_and_fastgs_prunes()
    print("test_training_resume_state PASS")


if __name__ == "__main__":
    main()
