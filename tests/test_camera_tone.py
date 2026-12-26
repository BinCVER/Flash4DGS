"""Contract test for --camera_tone (needs CUDA): flash4dgs/training/camera_tone.py.

1. At start the gains are zero and a corrected image equals the image.
2. A step moves the gains down the loss gradient and leaves them at zero mean over the cameras in every channel
   (the gauge: no global brightness can leak into them); a step without a gradient only applies the gauge.
3. Fitting works: cameras that recorded one scene with different colour gains recover those gains up to the common
   (camera-mean) part, which is exactly what the gauge leaves to the scene.
4. ``detach`` applies the gains without sending gradient to them; state_dict round-trips, with the rows (gains
   and Adam moments) matched by camera label, and a state that cannot be matched is refused.
Run: python tests/test_camera_tone.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from flash4dgs.training.camera_tone import CameraTone


def main():
    torch.manual_seed(0)
    cams, height, width = 5, 48, 64
    tone = CameraTone(cams, lr=5e-2, lr_final=5e-2, max_steps=1000)
    image = torch.rand(3, height, width, device="cuda") * 0.8 + 0.1
    assert torch.equal(tone(image, 2), image), "zero gains must be the identity"

    loss = (tone(image, 0) - 0.5 * image).abs().mean()
    loss.backward()
    before = tone.gain.detach().clone()
    tone.step(1)
    assert tone.gain.grad is None
    assert (tone.gain[0] < before[0]).all(), "camera 0 had to get darker"
    assert tone.gain.mean(dim=0).abs().max() < 1e-7, "not zero-mean over the cameras"
    moved = tone.gain.detach().clone()
    tone.step(2)                                    # no gradient: nothing but the gauge
    assert torch.allclose(tone.gain, moved, atol=1e-7)
    print("identity at start, step and gauge OK")

    tone = CameraTone(cams, lr=2e-2, lr_final=2e-3, max_steps=600)
    truth = torch.randn(cams, 3, device="cuda") * 0.15
    targets = image[None] * torch.exp(truth)[:, :, None, None]     # what each camera recorded of the same scene
    scene = torch.nn.Parameter(image.clone())        # the "scene": one shared image, free to take the common part
    scene_opt = torch.optim.Adam([scene], lr=5e-3)
    for it in range(1, 601):
        loss = sum((tone(scene, c) - targets[c]).abs().mean() for c in range(cams))
        loss.backward()
        tone.step(it)
        scene_opt.step()
        scene_opt.zero_grad(set_to_none=True)
    expected = truth - truth.mean(dim=0, keepdim=True)
    error = (tone.gain.detach() - expected).abs().max().item()
    assert error < 0.01, error
    common = torch.exp(truth.mean(dim=0))[:, None, None]            # the camera-mean gain went into the scene
    assert (scene.detach() - image * common).abs().mean() < 0.01
    peak, per_camera = tone.summary()
    assert peak > 0.05 and len(per_camera) == cams and len(per_camera[0]) == 3
    assert abs(peak - tone.gain.abs().max().item()) < 1e-7
    assert min(min(row) for row in per_camera) < 0 < max(max(row) for row in per_camera), "the summary is signed"
    print(f"recovers per-camera colour gains up to the common part OK (max error {error:.4f})")

    out = tone(image.clone().requires_grad_(True), 1, detach=True)
    out.sum().backward()
    assert tone.gain.grad is None
    other = CameraTone(cams)
    other.load_state_dict(tone.state_dict())
    assert torch.equal(other.gain, tone.gain)
    try:
        CameraTone(cams + 1).load_state_dict(tone.state_dict())
        raise AssertionError("a state for another rig was accepted")
    except ValueError:
        pass

    # rows are matched by camera label: a rig listed in another order gets every camera's own gain and Adam state
    names = ["cam03", "cam01", "cam05", "cam02", "cam04"]
    named = CameraTone(names, lr=1e-2, lr_final=1e-2)
    (named(image, 0) - 0.5 * image).abs().mean().backward()
    named.step(1)
    (named(image, 3) - 2.0 * image).abs().mean().backward()
    named.step(2)
    state = named.state_dict()
    assert state["cameras"] == names
    before = copy.deepcopy(state)
    ordered = CameraTone(sorted(names))
    ordered.load_state_dict(state)
    moments = named.optimizer.state[named.gain]
    moved = ordered.optimizer.state[ordered.gain]
    for row, name in enumerate(sorted(names)):
        source = names.index(name)
        assert torch.equal(ordered.gain[row], named.gain[source]), name
        assert torch.equal(moved["exp_avg"][row], moments["exp_avg"][source]), name
        assert torch.equal(moved["exp_avg_sq"][row], moments["exp_avg_sq"][source]), name
    assert float(moved["step"]) == float(moments["step"]) == 2.0         # bias correction continues, not restarts
    # loading neither changes the state it reads nor shares tensors with it (or with the source optimizer)
    assert state["cameras"] == before["cameras"] and torch.equal(state["gain"], before["gain"])
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(torch.as_tensor(state["optimizer"]["state"][0][key]),
                           torch.as_tensor(before["optimizer"]["state"][0][key])), key
    for key in ("exp_avg", "exp_avg_sq"):
        assert moved[key].data_ptr() != moments[key].data_ptr(), key
        assert moved[key].data_ptr() != state["optimizer"]["state"][0][key].data_ptr(), key
    for bad in ({k: v for k, v in state.items() if k != "cameras"},          # no labels: rows cannot be matched
                dict(state, cameras=["cam01", "cam02", "cam03", "cam04", "cam09"])):
        try:
            CameraTone(sorted(names)).load_state_dict(bad)
            raise AssertionError("a state that cannot be matched to the cameras was accepted")
        except ValueError:
            pass
    try:
        CameraTone(["cam01", "cam01"])
        raise AssertionError("duplicate camera labels were accepted")
    except ValueError:
        pass
    print("detach and state round trip OK (rows matched by camera label)")
    print("ALL CAMERA TONE TESTS PASSED")


if __name__ == "__main__":
    main()
