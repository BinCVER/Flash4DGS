"""Per-camera colour gain on the training renders of a fixed rig (experimental, opt-in: --camera_tone).

The cameras of a multi-camera video rig do not agree photometrically (exposure, white balance), and one scene model
has to explain every one of them. This module gives the static, global part of that disagreement an explicit place:
one gain per training camera and colour channel,

    I'_c = I_c * exp(g_c),      g_c in R^3, zero at start,

kept at zero mean over the cameras after every step, so the scene is fitted in the mean training camera's
photometry and no global brightness can move into the gains. A camera outside the rig (the held-out camera, any
novel view) is rendered as it is: nothing here is used for the held-out evaluation or stored in a saved model. The
"Evaluating train" line of train.py renders its training views WITH the gains (not comparable across arms), and
render.py on a training camera of such a model renders WITHOUT them (camera_tone.pt beside the model holds them).

Measured on N3DV with the rig guard, one tone run per scene and seed (seed 0 on all six scenes, seed 2 also on
flame_steak):
  * flame_steak: the learned gains are the per-channel least-squares gains of each camera (within 0.01 dB of
    training PSNR) and agree with an estimate from the data alone (the images sampled where the initial cloud
    projects, no trained model; r = 0.97); they are in place after 1000 iterations and the same for both seeds
    (r = 0.998). Largest: cam03 -0.075 / -0.090 / -0.167 (R / G / B), cam13 +0.091 / +0.110 / +0.088.
    sear_steak, cut_roasted_beef and cook_spinach learn the same pattern (r >= 0.977 against flame_steak),
    flame_salmon and coffee_martini do not (r = 0.23 and 0.26; largest cam13 +0.111 / +0.122 / +0.137 and
    +0.125 / +0.134 / +0.147);
  * held-out PSNR as train.py logs it (mean of the three per-channel PSNRs), against the guard alone at 15k
    (seed 0): flame_steak +0.48 dB, sear_steak +0.35, cut_roasted_beef +0.94, cook_spinach +0.30, coffee_martini
    +0.59, flame_salmon -0.30 (+0.58 at 4k); flame_steak at 13k (seed 2, against the mean of four guard-only runs)
    +0.31. Three pairs met the point ceiling in different 1000-iteration intervals (the logs read the count every
    1000), the tone run first: cut_roasted_beef (before 12k against 13k; only the guard run made the opacity reset
    at 12000), cook_spinach (before 10k against 12k; both skipped the reset at 12000) and flame_steak (only the
    tone run, after 14k, with no reset left to skip); the flame_salmon (after 4k) and coffee_martini (after 5k)
    pairs met it in the same interval, which skips the same resets, and the sear_steak pair not at all. At 7k,
    before any ceiling, flame_steak, sear_steak, cut_roasted_beef and cook_spinach differ by +0.49 / +0.57 / +0.74
    / +0.39. As PSNR of the whole-image MSE the flame_steak 15k difference is +0.22 dB: the gains move the scene's
    red channel away from the held-out camera's photometry and the other two towards it;
  * the number of coefficient rows the allocator stores changes under the gains, in both directions. The same
    recipe with and without the guard (one run each) already differs by -0.29 to +1.55 M non-DC rows at 15k, so
    a tone run clearly differs only when it lies more than 1.55 M from both (tone against guard / no guard):
    fewer on sear_steak, 7.52 M against 10.42 / 10.20, and flame_salmon, 8.66 against 11.30 / 10.55; more on
    cook_spinach, 8.51 against 6.80 / 6.46 (1.71 M over the guard run, just past 1.55); flame_steak not clearly
    at either iteration: at 15k its 7.97 against 9.26 / 9.55 is 1.29 M under the guard run, and at 13k (seed 2)
    its 5.30 against three identical guard-only runs at 7.15-8.35 is 0.76 M under the unguarded run saved at the
    same iteration (6.06; that run collapsed); within 0.08 M of one of the two on cut_roasted_beef, 8.98 against
    9.26 / 9.03, and coffee_martini, 12.54 against 14.17 / 12.61. Size and speed have to be measured with the
    flag, and a comparison arm needs the same flag.
Not established: any effect on the near-camera layers that the rig guard removes. In the five unguarded flame_steak
runs those layers sit before cam01-06, which include the camera with the largest gain (cam03) and two of the
smallest (cam04, cam06), so the size of a gain says nothing about a layer; no run has used the gains without the
guard. Keep the guard on.

Not spatially varying. A first version with a 6x8 gain map per camera measured +0.50 / +0.05 / -0.10 / -0.30 dB at
4k / 7k / 10k / 13k against the mean of the four guard-only runs (flame_steak, seed 2, one run), its maps drifted
to a factor of 2.6, and it took about twice as long (29.5 min to 13k against 14.6-16.7). Why it lost is not known.

The learning rate decays over --iterations (not over position_lr_max_steps), so for the gains a 15k run is not a
prefix of a 30k run; they settle long before that matters.
"""
import copy

import torch


class CameraTone:
    def __init__(self, cameras, lr=1e-3, lr_final=1e-4, max_steps=30_000, device="cuda"):
        """``cameras``: the labels of the rig cameras, one row of gains each (or their number)."""
        self.cameras = ([f"c{i:02d}" for i in range(cameras)] if isinstance(cameras, int)
                        else [str(name) for name in cameras])
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError("camera tone: the camera labels must be distinct")
        self.gain = torch.nn.Parameter(torch.zeros(len(self.cameras), 3, device=device))
        self.optimizer = torch.optim.Adam([self.gain], lr=lr)
        self.lr, self.lr_final, self.max_steps = float(lr), float(lr_final), int(max_steps)

    def __call__(self, image, index, detach=False):
        """image (3, H, W) of rig camera ``index``; returns the corrected image.

        ``detach`` applies the current gains without letting the loss reach them
        (renders whose backward pass must touch nothing but the caller's own leaves).
        """
        gain = self.gain[index].detach() if detach else self.gain[index]
        return image * torch.exp(gain)[:, None, None]

    @torch.no_grad()
    def step(self, iteration):
        """One optimizer step, then the gauge: zero mean over the cameras in every channel."""
        progress = min(1.0, max(0.0, iteration / max(1, self.max_steps)))
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr * (self.lr_final / self.lr) ** progress
        if self.gain.grad is not None:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.gain -= self.gain.mean(dim=0, keepdim=True)

    @torch.no_grad()
    def summary(self):
        """(largest |log gain|, the signed (R, G, B) log gains of every camera) for the log."""
        return float(self.gain.abs().max()), self.gain.tolist()

    def state_dict(self):
        return {"cameras": list(self.cameras), "gain": self.gain.detach().cpu(),
                "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        """Rows are matched by camera label, whatever order the state was written in."""
        if "cameras" not in state:
            raise ValueError("camera tone: this state has no camera labels, so its rows cannot be matched to "
                             "the cameras")
        if sorted(state["cameras"]) != sorted(self.cameras):
            raise ValueError(f"camera tone: the state belongs to cameras {sorted(state['cameras'])}, "
                             f"this rig has {sorted(self.cameras)}")
        order = [state["cameras"].index(name) for name in self.cameras]
        with torch.no_grad():
            self.gain.copy_(state["gain"][order].to(self.gain.device))
        optimizer_state = copy.deepcopy(state["optimizer"])
        for entry in optimizer_state["state"].values():
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if torch.is_tensor(entry.get(key)):
                    entry[key] = entry[key][order]
        self.optimizer.load_state_dict(optimizer_state)
