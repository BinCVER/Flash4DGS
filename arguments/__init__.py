#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    # Names listed here take auto / on / off; the bare flag means "on", so an
    # older command line that wrote the flag alone keeps its meaning.
    TRISTATE = ()

    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if key in type(self).TRISTATE:
                group.add_argument("--" + key, default=value, nargs="?", const="on",
                                   choices=("auto", "on", "off"))
            elif shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        self._resolution = -1
        # > 0 overrides the camera-spread scene extent (spatial lr scale and the
        # densification / pruning size thresholds derive from it).  Outward-facing
        # rigs such as Google Immersive put the content 4-7 camera radii away, so
        # the camera-based estimate starves the far scene.
        self.scene_extent = -1.0
        self._white_background = False
        self.train_test_exp = False
        self.data_device = "cuda"
        self.eval = False
        # 4D reconstruction (v5): RT-4DGS backbone (fudan-zvg
        # 4d-gaussian-splatting). Model-shape properties live here so
        # render.py rebuilds an identical model from cfg_args. --dynamic
        # selects the whole D-NeRF protocol: gaussian_dim=4, rot_4d,
        # time_duration [0,1]; sh_degree_t sets the temporal Fourier bands
        # of the 4DSH appearance basis (channels = (L+1)^2 * (L_t+1)).
        self.dynamic = False
        self.sh_degree_t = 2
        # Initial temporal extent of a 4D Gaussian, as a fraction of the
        # sequence. Upstream's sqrt(duration/5) yields 0.141 on their
        # 10-second N3DV configs but 0.447 on our [0,1]-normalized time;
        # -1 keeps that expression, 0.1414 reproduces their N3DV setting.
        self.t_init_fraction = -1.0
        # Mip-Splatting filters in the FastGS kernel (both off by default):
        # 2D mip filter size in pixels^2 (Mip-Splatting uses 0.1; < 0 = fixed
        # 0.3 dilation) and the per-Gaussian 3D smoothing filter.
        self.mip_kernel_size = -1.0
        self.mip_filter_3d = False
        # Multi-view video datasets (N3DV): store frames as uint8 on CPU
        # (~25 GB for 6000 frames) instead of float32 on data_device.
        self.cache_images_uint8 = False
        # Decoded frames are memory-mapped from ~/.cache/flash4dgs-frames
        # (override with FLASH4DGS_FRAME_CACHE) when an entry matches; set this to
        # rebuild after re-extracting frames without renaming them.
        self.rebuild_frame_cache = False
        # Temporal-appearance positive control: 'cx,cy,cz,radius,amp' scales the
        # ground-truth colour inside a world-space sphere by 1 + amp sin(2 pi t)
        # in every frame (training, probe, verification and test alike).
        self.gt_inject = ""
        self.num_random_pts = 100_000     # random-init point count when the
                                          # scene has no SfM points (N3DV
                                          # protocol uses 300k)
        # Keep only frames 0..N-1 of a multi-view video scene; -1 keeps all.
        # Timestamps renormalise over whatever survives, so a subset still
        # spans the full [0,1] time axis -- which is what makes a 50-frame
        # run comparable to a baseline that chunks the sequence that way.
        self.num_frames = -1
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.python_sh_highdeg = False   # force torch real_sh_basis at any degree;
                                         # degree > 5 switches automatically
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    TRISTATE = ("rig_guard", "camera_tone", "rig_guard_undrawn")

    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        # -1 = follow --iterations (at most 30000) when FastGS final prunes on
        # the scaled schedule fall in the run (see densify_until_iter), else
        # 30000: a 15k run anneals the position lr over its own 15k iterations,
        # as a 30k run does over 30k. Pass 30000 for the earlier 15k recipe.
        self.position_lr_max_steps = -1
        self.feature_lr = 0.0025
        self.opacity_lr = 0.025
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.exposure_lr_init = 0.01
        self.exposure_lr_final = 0.001
        self.exposure_lr_delay_steps = 0
        self.exposure_lr_delay_mult = 0.0
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        # -1 = auto (default): every 3000 iterations, except where
        # --opacity_decay_visible auto replaces the reset (both left at auto,
        # train.py lists the conditions): then no periodic reset, and with it
        # no world-size prune (it starts after the first interval). On N3DV at
        # 15k the reset at 3000 cost coffee_martini/flame_salmon 1.0-1.4 dB.
        # Explicit values are used as given; 0 is not "off" (the loop divides).
        self.opacity_reset_interval = -1
        # StopThePop (Radl et al. 2024) opacity decay factor applied every 50 iterations
        # during densification instead of the periodic opacity reset; 0 disables it
        # (paper value 0.9995).
        self.opacity_decay = 0.0
        # > 0: after every optimizer step each opacity is clamped to at most
        # this value, in place (the Adam moments are kept). Without opacity
        # resets ~23% of a 15k N3DV model reaches a logit where the fp32
        # sigmoid is exactly 1 and its opacity gradient exactly 0; a Gaussian
        # can then only switch itself off by shrinking its time window. 0.99
        # changes little in the renders (the kernel caps alpha at 0.99). 0 = off.
        self.opacity_max = 0.0
        # > 0 (e.g. 0.999): during the densification window, every iteration
        # multiplies the opacity of the Gaussians the batch draws by this
        # factor, in place. A Gaussian the loss needs pushes back; one it does
        # not need fades to the 0.005 prune and the 0.1 of the FastGS final
        # prunes. The pruning pressure of the opacity reset without its global
        # transparency step. -1 = auto (default): 0.998 with no periodic reset
        # where both are left at auto on a fixed rig with the guard on,
        # --backbone fastgs --fastgs_stock_densify, FastGS final prunes in the
        # run and at most 15000 iterations; elsewhere 0 and the reset (the run
        # prints why). N3DV 15k (one run per scene): coffee_martini 28.95 dB /
        # 0.62M Gaussians, flame_salmon 28.99 / 0.82M (0.998 without the 15k
        # lr), against 27.52 / 1.60M and 27.30 / 1.63M for the reset recipe
        # with the 1.6M ceiling. 0 = off.
        self.opacity_decay_visible = -1.0
        # m > 0: at each densification a Gaussian whose centre lies in fewer
        # than m training cameras' frusta is not cloned or split (the prune
        # still runs on it). Growth in regions one or two cameras see is
        # unconstrained in depth (on coffee_martini without resets ~37% of the
        # drawn Gaussians sit in 1-3 cameras, mostly the side windows). 0 = off.
        self.densify_min_cameras = 0
        self.densify_from_iter = 500
        # -1 = follow --iterations: half of the run, at most 15000, when the
        # FastGS final prunes are scheduled (--backbone fastgs, not
        # --fastgs_skip_final_prunes, not --appearance_only_iter), so that
        # their schedule, scaled to the run (utils/training_resume.py), fits
        # in it: a 15k run densifies to 7500 and prunes at 9000, 10500, 12000
        # and 13500; a 30k run densifies to 15000 as before. Otherwise 15000.
        # Pass 15000 to give a 15k run the earlier recipe (densification to its
        # end, no final prune).
        self.densify_until_iter = -1
        self.densify_until_num_points = -1   # upstream 4DGS point ceiling;
                                             # -1 disables, matching their
                                             # published N3DV configs
        self.densify_grad_threshold = 0.0002
        # The ceiling above gates the WHOLE densification block, so once it
        # binds the opacity<0.005 prune, the world-size prune and the periodic
        # opacity reset stop with it (a scene that reaches the cap early is
        # then frozen until the final prunes). Opt in to keep pruning and the
        # reset alive past the cap and bound growth alone; default False, so
        # every run predating this flag reproduces bit for bit.
        self.densify_cap_growth_only = False
        # Rig guard (fixed multi-camera rigs). --rig_guard auto (default) turns
        # it on wherever it applies: a fixed rig (a dynamic scene with at most
        # 64 distinct training poses, each seen at two or more timestamps; not
        # a monocular sequence), the initial cloud input.ply beside the model, a topology
        # that may change (not --appearance_only_iter) and, with CSA, the v4
        # allocator or a uniform level; elsewhere the run prints why it is off.
        # --rig_guard on (or the bare flag) requires it and stops where it does
        # not apply; --rig_guard off (or radius and drift 0) is the code before
        # the guard, so a run predating these flags reproduces with it. On N3DV the late
        # test-PSNR decay and the collapses are carried by two small
        # populations that no existing rule removes (established on saved
        # models by deleting them and re-rendering the held-out camera):
        #   near    Gaussians in the empty space between the cameras and the
        #           scene, each seen by one to three neighbouring training
        #           cameras: a private correction layer for those views that
        #           streaks across any other viewpoint. Deleting everything
        #           within 1.0-2.0 scene units of a training camera centre
        #           restored six damaged models to 32.8-33.8 dB (from
        #           22.3-29.9) and changed healthy ones by 0.00 to +0.36 dB.
        #   sweep   a Gaussian whose rotor tilts the time axis far into space
        #           travels several scene units while it is visible; one that
        #           also passes the rig paints a veil over part of the
        #           sequence (one Gaussian on flame_salmon; the one on
        #           coffee_martini already falls under the near rule).
        # The three lengths are multiples of the distance S at which the
        # initial point cloud starts (0.1% quantile of its distance to the
        # nearest training camera; train.py prints it), so they need nothing
        # but the training cameras and the initial reconstruction:
        #   rig_guard_radius  near  = visible path within radius x S of a
        #                     training camera centre (0 = rule off)
        #   rig_guard_drift   sweep = visible path longer than drift x S ...
        #   rig_guard_reach           ... and within reach x S of a camera
        #                     (drift 0 = rule off)
        # Every rig_guard_interval iterations, from the start of densification
        # to the last iteration and independent of the point ceiling, both
        # kinds are pruned. N3DV setting: radius 0.5 (1.44-1.73 units on the
        # six scenes), drift 1.5, reach 1.25. S is where the reconstruction
        # starts, not where the scene does: on flame_steak some runs render
        # the ceiling lamp, which the cloud lacks, with Gaussians from
        # 0.52-0.57 S of one camera, and radius 0.5 then trims their fringe (a
        # few Gaussians per 1000 iterations). The log names the cameras the
        # removed Gaussians were nearest to and how many lay inside that
        # camera's image (a high share marks a private layer, a low one
        # decides nothing). The sweep thresholds rest on a single observed
        # case. Calibrated on N3DV only: on another rig check the printed
        # lengths, and what the log says is removed, first.
        self.rig_guard = "auto"
        self.rig_guard_radius = 0.5
        self.rig_guard_drift = 1.5
        self.rig_guard_reach = 1.25
        self.rig_guard_interval = 100
        # With the guard on: its pass also removes every Gaussian that no view
        # of the sequence draws, because its drawn time window (the kernel's
        # temporal marginal above 0.05) lies outside the training sequence or
        # holds none of the frame times (training and test views share them).
        # No gradient reaches such a Gaussian and no render at a frame time
        # changes. 4.7-5.5% of a 15k N3DV model with resets, 13.1% of
        # coffee_martini without them (7.8% outside, 5.3% between frames);
        # flame_salmon without resets, 15k: 2.07M Gaussians / 28.68 dB against
        # 2.46M / 28.55 (one run each). auto (default): on wherever the guard is
        # on and every test view's timestamp is a training frame time; on (or the
        # bare flag): required; off: the code before. Renders between frame
        # times (an interpolated video) lose what only they would draw. A guarded
        # run from before this default reproduces only with --rig_guard_undrawn off.
        self.rig_guard_undrawn = "auto"
        # Count what the rules would see, every 1000 iterations, in a dynamic
        # run without the guard (diagnostic only: nothing is removed; a guarded
        # run always counts). Off by default, so that a run with --rig_guard off
        # does no census work: no census lines, no census time. Such a run
        # (with --camera_tone off, --t_step_frames off, the earlier
        # --densify_until_iter, e.g. 15000, --fastgs_final_prune_schedule legacy
        # and, where the recipe relied on the old defaults, --opacity_reset_interval
        # 3000 --opacity_decay_visible 0 --position_lr_max_steps 30000) trains like
        # the code before the guard; besides the "[opacity] auto", "[lr]" and
        # "[densify] densification until" lines of options left at -1, the
        # "[t step]" line of a dynamic run and run_resolved.jsonl (with its
        # "t_step" record), its log can still gain
        # the point-ceiling line, the --iterations NOTE and, when it resumes a
        # checkpoint, the [densify] NOTE (the checkpoint's run had reached its
        # ceiling), the [rig guard] WARNING (it was guarded) or the
        # [camera tone] WARNING (it had gains); run_config.json and
        # run_invocations.jsonl list the new keys, and a checkpoint stores
        # cap_latched, cap_ceiling and rig_guard.
        self.rig_census = False
        # Per-camera colour gain on the training renders (scene/camera_tone.py).
        # --camera_tone auto (default) turns it on wherever it applies: the
        # FastGS render path (--backbone fastgs, no --stp_config, not
        # --appearance_only_iter) and a fixed rig (as for the rig guard);
        # elsewhere the run prints why it is off. --camera_tone on (or
        # the bare flag) requires it; --camera_tone off is the code before it.
        # The cameras of a rig disagree
        # photometrically (on flame_steak up to 0.17 in log gain from the mean
        # camera, 0.26 between two cameras). With this flag every training
        # camera gets one gain per colour channel, static over time and
        # zero-mean over the cameras, so the scene is fitted in the mean
        # camera's photometry; the held-out camera and saved models are
        # rendered without it. It does not replace the rig guard (no effect on
        # the near-camera layers has been shown) and it changes what the
        # allocator stores, in both directions (one run per scene and seed),
        # so compared arms need the same flag. Held-out PSNR at 15k against
        # the guard alone: higher on five of the six N3DV scenes (+0.30 to
        # +0.94 dB), 0.30 dB lower on flame_salmon (one run per scene). Not
        # spatially varying (see the module). FastGS backbone
        # only, not with StopThePop renders. (Its name makes the abbreviation
        # --ca ambiguous: write --cache_images_uint8 out.)
        self.camera_tone = "auto"
        self.camera_tone_lr = 0.001
        self.depth_l1_weight_init = 0.0
        self.depth_l1_weight_final = 0.0
        self.random_background = False
        self.optimizer_type = "default"

        # 4D (v5, RT-4DGS D-NeRF protocol). batch_size > 1 renders that many
        # random cameras per iteration with accumulated gradients, following
        # upstream (dnerf configs use 2). position_t_lr_init < 0 is resolved
        # by --t_step_frames (below), and is position_lr_init where that does
        # not apply. lambda_rigid is the upstream KNN velocity
        # regularizer -- not ported yet, so any nonzero value is rejected at
        # startup rather than silently ignored.
        self.batch_size = 1
        # Abort (exit 78, after saving) once total device memory crosses this
        # line: past it the driver's sysmem fallback silently degrades
        # throughput 4-8x instead of raising OOM. The driver starts spilling
        # BELOW nominal capacity (it holds back ~1.3GB headroom, so device
        # usage plateaus around 23.2GB on a 24GB card and a 23.5 threshold
        # never fires); 22.5 sits safely under the spill point.
        self.vram_abort_gb = 22.5
        self.position_t_lr_init = -1.0
        # The Adam step of the temporal centres, in frames: auto / off / a
        # positive number (utils/training_resume.py resolve_t_step). The
        # official 4DGS code trains t_mean with position_lr_init *
        # spatial_lr_scale on a time axis in seconds: 0.0118-0.0122 frame per
        # step on the six N3V scenes (30 fps). On this code's [0, 1] axis the
        # same expression is 0.12 frame on a 300-frame clip, which blurred fast
        # content over time on N3DV. "auto" (the default) lowers the step to
        # 0.012 frame on a fixed multi-camera rig whose earlier step is larger,
        # and keeps position_lr_init where that step is already smaller (clips
        # of about 31 frames or fewer at an extent of 2.5) and where the
        # cameras are not a fixed rig as train.py's rig_not_fixed decides (at
        # most 64 poses, every pose seen at two or more timestamps): monocular
        # sequences (a unit axis in the official code too), but also rigs of
        # more than 64 cameras; the "[t step]" line says which applies. Where
        # auto lowers the step, a rig whose cameras do not share their
        # timestamps stops the run (its frame spacing is ambiguous); an
        # explicit number of frames is not checked. "off" is position_lr_init
        # everywhere, for recipes that reproduce earlier runs (every run
        # before 11-23). --position_t_lr_init >= 0 is used as given and
        # overrides this.
        # (The abbreviation --t_ is now ambiguous: write --t_init_fraction out.)
        self.t_step_frames = "auto"
        self.lambda_rigid = 0.0


        # FastGS backbone (arXiv 2511.04283). Selected with --backbone fastgs;
        # the 3dgs backbone ignores all of these, so both stay runnable from one
        # tree and can be compared arm for arm.
        self.backbone = "flash4dgs"         # "flash4dgs" | "3dgs"
        self.loss_thresh = 0.1             # VCD: normalized-L1 threshold for the
                                           # "badly reconstructed pixel" mask
        self.grad_thresh = 0.0002          # VCD: gradient threshold for clones
        self.grad_abs_thresh = 0.0012      # VCD: ABSOLUTE-gradient threshold for
                                           # splits (AbsGS-style second stage)
        self.dense = 0.001                 # replaces percent_dense for the FastGS
                                           # clone/split size decision
        self.mult = 0.5                    # Compact-Box tile multiplier
        self.lowfeature_lr = 0.0025        # lr for _features_dc (main optimizer)
        self.highfeature_lr = 0.005        # lr for _features_rest (shoptimizer);
                                           # the group is created at this / 20
        # ParamGroup turns bools into store_true flags, so a bool defaulting to
        # True can never be cleared from the command line. Phrased as the opt-in.
        self.fastgs_unstride_sh = False    # exempt the SH optimizer from FastGS's
                                           # strided optimizer_step. Bands promoted
                                           # after 15k fall where FastGS steps
                                           # only every 32 then every 64 iterations, so
                                           # a promoted coefficient receives roughly 300
                                           # Adam updates instead of ~15k. Set this flag
                                           # whenever CSA growth runs on the FastGS
                                           # backbone, or the comparison measures the
                                           # optimizer schedule rather than the method.
        self.fastgs_active_sh_adam = False # dense-storage CSA optimization: keep the
                                           # full SH tensor/state/checkpoint layout,
                                           # but update only coefficient rows active
                                           # under csa_levels. Never uses packed.
        self.fastgs_stock_densify = False  # FastGS kernel + stock 3DGS
                                           # gradient densification (4D: VCD
                                           # starves growth, but the kernel's
                                           # CSA hooks are still wanted)
        self.fastgs_unstride_geometry = False
                                           # step the MAIN optimizer every
                                           # iteration after 15k too. FastGS's
                                           # stride assumes converged geometry,
                                           # false on dynamic scenes where t /
                                           # rotor / late-densified params still
                                           # need training.
        self.fastgs_metric_thresh = 5.0    # VCD consistency gate: min average
                                           # bad-pixel coverage per sampled view.
                                           # Static protocol value 5; monocular
                                           # dynamic data dilutes coverage across
                                           # timestamps, so 4D runs lower it.
        self.fastgs_final_prune_opacity = 0.1
        # "scaled" (default): a run under 30k iterations gets the 30k final-prune
        # schedule scaled to its length (utils/training_resume.py); "legacy":
        # the unscaled schedule (no final prune in a 15k run), for recipes that
        # reproduce runs from before the scaling.
        self.fastgs_final_prune_schedule = "scaled"
        self.fastgs_skip_final_prunes = False
                                           # FastGS prunes every 3k after
                                           # densification ends. The RT-4DGS
                                           # protocol we compare against has
                                           # no such stage, so runs using the
                                           # stock densifier can skip it.
                                           # (Phrased as skip- because bool
                                           # params here are store_true, so a
                                           # True default cannot be unset.)
                                           # official FastGS final-prune opacity
                                           # floor (much harsher than the 0.005
                                           # densification prune)
        self.fastgs_aggressive_pruning = False
                                           # Opt-in ablation: actually apply the
                                           # accumulated screen-radius test and sample
                                           # the VCP removal budget only among prune
                                           # candidates. Upstream FastGS samples over
                                           # all Gaussians before intersecting with the
                                           # candidate mask and its screen test observes
                                           # a postfix-cleared tensor. Keep those weaker
                                           # upstream semantics as the default protocol.

        # Counterfactual SH Allocation (method_v4).
        self.csa = False                    # enable per-point SH bands + allocator
        self.appearance_only_iter = 0       # frozen protocol: load point_cloud/iteration_N,
                                            # freeze geometry/opacity/topology, tune appearance
        self.csa_uniform_level = -1         # >=0: uniform packed reference at this band (no allocator)
        self.csa_init_level = 0              # initial level for the dynamic allocator. This is
                                            # deliberately separate from csa_uniform_level:
                                            # e.g. 1 means start every Gaussian at SH1 and
                                            # still allow online promotion.
        self.csa_init_mode = "zero"         # "zero" | "checkpoint_energy" (rank-cut init)
        self.csa_warm_criterion = "energy"  # what the warm-start rank-cut ranks bands by:
                                            # "energy" = ||c||^2 (Reduced-3DGS style) |
                                            # "saliency" = sum_v <dL/dc, c>^2, the rendered
                                            # loss increase from dropping the band
        self.csa_warm_views = 32            # views the saliency criterion accumulates over
        self.csa_warm_start = False         # run as vanilla 3DGS (progressive SH warm-up, full
                                            # dense coefficients) until csa_start_iter, then
                                            # rank-cut to the budget and hand over to the
                                            # allocator. Without this, csa_levels are 0 for the
                                            # whole pre-growth phase, so the model is DIFFUSE-ONLY
                                            # while densification decides the topology (-8.8 dB at
                                            # iter 7000 on helmet). Needs csa_storage=dense.
        self.csa_allocator = "v4"           # "probation" = validated stagewise SH growth
                                            # (VSSG, method_v4.tex); "v4" = historical
                                            # virtual-update monotone growth; "exchange" =
                                            # legacy v3 budgeted exchange (ablations)
        self.csa_lambda_sh = 0.0            # lambda_sh: soft cost per active RGB scalar (Eq. net-utility-v4)
        self.csa_reference_updates = False  # frozen DIAGNOSTIC: checkpoint bands as virtual updates
        self.csa_patience = 0               # stop growth after N consecutive non-commit events (0 = off)
        self.csa_max_band = 5               # L: degrees d_i in {0..L}; must be <= sh_degree
        self.csa_budget_frac = 0.533        # B_app as fraction of 3*N0*((L+1)^2-1)
        self.csa_budget_scalars = 0         # absolute scalar budget; overrides frac when > 0
        self.csa_probe_every = 10           # iterations between probe views
        self.csa_window_views = 8           # T: probe views per window
        self.csa_min_views = 2              # minimum-view eligibility gate
        self.csa_probe_coherence_min = 0.0  # minimum visible-view-normalized
                                            # next-band gradient agreement for
                                            # probation scheduling; 0 restores
                                            # the positive U-statistic rule
        self.csa_start_iter = 500           # warm-up before allocation starts
        self.csa_shortlist = 0              # quality-first growth evaluates the complete
                                            # selected target band; no capacity quota/prefix
        self.csa_demo_pool = 64             # render-scored demotion candidates (exchange only)
        self.csa_screen_views = 0           # |S| for per-owner attribution; 0 aliases
                                            # S to the exact aggregate gate G (legacy)
        self.csa_refine_views = 2           # |G| exact aggregate gate (historical R name)
        self.csa_verify_views = 2           # |V| (disjoint from independent S/G)
        self.csa_eta_p = 1.0e6              # clip-saturating probe step scale
        self.csa_clip_radius = 0.05         # r in clip_r
        self.csa_tau = 1e-7                 # absolute joint-check margin (used when csa_tau_rel = 0)
        self.csa_tau_rel = 1e-4             # tau as a fraction of the held-out loss. An absolute
                                            # tau is negligible on one scene and larger than the
                                            # typical gain on another; 0 restores it. Calibrated so
                                            # tau matches the previous absolute 1e-7 at a held-out
                                            # loss of ~1e-3, i.e. it fixes the scale dependence
                                            # WITHOUT loosening the gate: with lambda_sh = 0 this
                                            # margin is the only thing holding back noise-level
                                            # promotions, and loosening it to 1e-5 bought 82% more
                                            # coefficients for -0.05 dB.
        self.csa_probe_ema = 0.0            # reserved ablation; values >0 are rejected
                                            # until carried W statistics use a camera
                                            # pool permanently disjoint from held-out V
        self.csa_margin = 0.0               # funded-promotion gain margin (exchange only)
        self.csa_cooldown = 1000            # demotion maturity gate in iterations (exchange only)
        self.csa_round_limit = 256          # per-event action cap
        self.csa_sketches = 0               # 0 = exact screening (v4 default); >0 sketch ablation
        self.csa_storage = "dense"          # "dense" (all bands, inactive zeroed) |
                                            # "packed" (CSR mixed-order, ~30x less SH memory, method_v4.tex 7.6)
        # Controls for Table `controlled` (b) and the safeguard ablation:
        self.csa_random_identities = False  # random matched trajectory: every commit keeps
                                            # its time, band and count but promotes
                                            # uniformly drawn band-eligible identities
                                            # (fresh zero rows, no virtual update)
        self.csa_skip_verification = False  # accept every proposal that passed the
                                            # refinement gate; the held-out audit is
                                            # still rendered and logged but ignored
        # Component ablations (Table component-ablations); defaults reproduce the method.
        self.csa_agreement_filter = "positive"  # "none": drop the rho>0 / coherence filter
        self.csa_step_scaling = "agreement"     # "fixed": unit direction with radius r, no sqrt(rho)
        self.csa_selection = "agreement"        # "residual": rank the target band by the
                                                # visibility-weighted residual, top-K with K = |P+|
        self.csa_direct_commit = False          # commit every finite proposal (no R gate, no V audit)
        # Rebuttal controls; defaults reproduce the method.
        self.csa_view_sampling = "random"       # "near": W, R, V from one space-time neighbourhood;
                                                # "diverse": farthest-point draws over camera and time
        self.csa_view_queue = False             # draw the W, R, V observations of every allocation event
                                                # before training, and redraw an observation that lies next
                                                # to another one of its event in both camera and time
        self.csa_view_queue_camera_gap = 0.0    # next to in space: cameras at most this many rig
                                                # diameters apart (0 = the same camera)
        self.csa_view_queue_frame_gap = 5       # next to in time: at most this many frames apart
        self.csa_random_accept = -1.0           # >= 0: replace both checks by a coin with this bias
        self.csa_row_budget = 0                 # > 0: commit no further than this many non-DC rows
        self.csa_member_filter = "none"         # "first_order": after both checks, keep the Gaussians
                                                # whose update lowers the loss on R and V to first order
        self.csa_diag_views = 0                 # > 0: record the proposal's change on this many extra
                                                # training views and on test frames (never decides)
        self.csa_growth_rule = "verified"       # "gaurep" / "efficientgs" / "random": raise levels by
                                                # this score along --csa_row_curve, no verification;
                                                # "learned_mask": sparsity-penalized binary band masks
        self.csa_row_curve = ""                 # JSON {iteration: active rows} of a reference run
        self.csa_fixed_levels = ""              # (N,) uint8 level map adopted at load for the
                                                # fixed-geometry refit (needs --appearance_only_iter
                                                # and --csa_uniform_level 0): optional rows zeroed,
                                                # DC kept, no allocator
        self.csa_score = "linear"           # proposal direction/ranking comes only from the
                                            # unchanged 3DGS training loss; no metric gradient
        self.csa_probe_stat = "cross"        # unbiased cross-view statistic of ordinary
                                            # 3DGS-loss gradients
        self.csa_probe_batch = "frozen"      # all W views share one immutable model snapshot
        self.csa_objective = "train"         # hard invariant: 0.8 L1 + 0.2 DSSIM, exactly
                                            # the ordinary 3DGS reconstruction objective
        self.csa_pareto_gate = "loss"     # v4 compatibility default. Probation must
                                            # explicitly select "strict": both no-grad
                                            # PSNR and SSIM must improve after proposal
                                            # optimization; neither is a differentiable
                                            # objective
        self.csa_pareto_gain = 5.0e-4        # material relative MSE or DSSIM reduction
        self.csa_pareto_epsilon = 1.0e-4     # allowed relative loss in the other metric
                                            # csa_pareto_gate "loss": v4 accepts when the joint
                                            # change lowers the 3DGS training loss by more than
                                            # csa_tau_rel of its base value on R, then on V
        self.csa_band_units = "prefix"       # band-order ablation. "prefix": the band chain
                                            # [A1,A2,A3,T1,T2]. "split_gated"/"split_free":
                                            # T1 and T2 split into four angular-order blocks
                                            # (11 units, any static order); gated admits a
                                            # temporal unit only once A1-A3 are all active,
                                            # free admits any inactive unit
        self.csa_unit_cycle = ""             # split modes: comma-separated permutation of
                                            # 0..10, the unit tested at allocation slot s is
                                            # cycle[s % 11] (shared by both split arms)

        self.csa_growth_end_iter = 0        # stop new trials here and release gate cameras for
                                            # fixed-level calibration; 0 uses --iterations

        super().__init__(parser, "Optimization Parameters")
        g = parser.add_argument_group("Flash4DGS Paper Options")
        g.add_argument("--verified_growth", dest="csa", action="store_true",
                       help="Enable Flash4DGS verification-gated 4DSH appearance growth")
        g.add_argument("--cps_storage", "--storage", dest="csa_storage",
                       nargs="?", const="cps", type=str,
                       help="Appearance storage layout during training ('dense' or 'cps')")
        g.add_argument("--max_band", dest="csa_max_band", type=int,
                       help="Maximum prefix band index in [A1, A2, A3, T1, T2] (default: 5)")
        g.add_argument("--growth_end_iter", dest="csa_growth_end_iter", type=int,
                       help="Stop scheduling new band-allocation events at this iteration")
        g.add_argument("--probe_views", dest="csa_window_views", type=int,
                       help="Number of probe observations |W| per allocation event (default: 8)")
        g.add_argument("--check_views", dest="csa_refine_views", type=int,
                       help="Number of proposal-check observations |R| (default: 2)")
        g.add_argument("--audit_views", dest="csa_verify_views", type=int,
                       help="Number of disjoint audit observations |V| (default: 2)")
        g.add_argument("--proposal_radius", dest="csa_clip_radius", type=float,
                       help="Maximum L2 step radius r for agreement-scaled proposals (default: 0.05)")
        g.add_argument("--tau_rel", dest="csa_tau_rel", type=float,
                       help="Relative loss-reduction margin tau_rel on R and V (default: 1e-4)")
        g.add_argument("--tile_mult", "--fastgs_mult", dest="mult", type=float,
                       help="Tile bounding-box opacity multiplier (default: 0.5)")
        g.add_argument("--unstride_sh", dest="fastgs_unstride_sh", action="store_true",
                       help="Step active SH coefficients every iteration")
        g.add_argument("--unstride_geometry", dest="fastgs_unstride_geometry", action="store_true",
                       help="Step 4D geometry optimizer every iteration")
        g.add_argument("--stock_densify", dest="fastgs_stock_densify", action="store_true",
                       help="Use gradient-threshold densification with the Flash4DGS kernel")
        g.add_argument("--final_prune_opacity", dest="fastgs_final_prune_opacity", type=float,
                       help="Opacity threshold for scheduled final prunes (default: 0.1)")
        g.add_argument("--final_prune_schedule", dest="fastgs_final_prune_schedule", type=str,
                       help="Final prune schedule ('scaled' or 'legacy')")

    def extract(self, args):
        g = super().extract(args)
        if getattr(g, "backbone", "") == "fastgs":
            g.backbone = "flash4dgs"
        if getattr(g, "csa_storage", "") == "cps":
            g.csa_storage = "packed"
        return g

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
