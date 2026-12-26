"""Own command-line options and paper aliases for flash4dgs/config/arguments.py and train.py."""

from typing import Any, NamedTuple, Optional, Tuple


class OptionSpec(NamedTuple):
    """Data description of one own command-line option."""

    name: str
    default: Any
    choices: Optional[Tuple[str, ...]]
    explanation: str
    aliases: Tuple[str, ...]
    group: str


class AliasSpec(NamedTuple):
    """CLI alias registered in the 'Flash4DGS Paper Options' argument group."""

    flags: Tuple[str, ...]
    dest: str
    help: str
    type: Optional[type] = None
    action: Optional[str] = None
    nargs: Optional[str] = None
    const: Any = None


TRISTATE_OPTIONS = ("rig_guard", "camera_tone", "rig_guard_undrawn", "fastgs_active_sh_adam")
TRISTATE_CHOICES = ("auto", "on", "off")

_MODEL = "Loading Parameters"
_OPT = "Optimization Parameters"
_CLI = "Training"

OWN_OPTIONS: Tuple[OptionSpec, ...] = (
    # ---- ModelParams ("Loading Parameters") --------------------------------
    OptionSpec("scene_extent", -1.0, None,
        "> 0 overrides the camera-spread scene extent (spatial lr scale and the densification / "
        "pruning size thresholds derive from it). Outward-facing rigs such as Google Immersive "
        "put the content 4-7 camera radii away, so the camera-based estimate starves the far scene.",
        (), _MODEL),
    OptionSpec("dynamic", False, None,
        "4D reconstruction (v5): RT-4DGS backbone (fudan-zvg 4d-gaussian-splatting). Model-shape "
        "properties live here so render.py rebuilds an identical model from cfg_args. --dynamic "
        "selects the whole D-NeRF protocol: gaussian_dim=4, rot_4d, time_duration [0,1]; required "
        "in the dynamic-only build.",
        (), _MODEL),
    OptionSpec("sh_degree_t", 2, None,
        "Temporal Fourier bands of the 4DSH appearance basis (channels = (L+1)^2 * (L_t+1)).",
        (), _MODEL),
    OptionSpec("t_init_fraction", -1.0, None,
        "Initial temporal extent of a 4D Gaussian, as a fraction of the sequence. Upstream's "
        "sqrt(duration/5) yields 0.141 on their 10-second N3DV configs but 0.447 on our [0,1]-"
        "normalized time; -1 keeps that expression, 0.1414 reproduces their N3DV setting.",
        (), _MODEL),
    OptionSpec("mip_kernel_size", -1.0, None,
        "Mip-Splatting 2D filter size in pixels^2 (Mip-Splatting uses 0.1; < 0 = fixed 0.3 dilation).",
        (), _MODEL),
    OptionSpec("mip_filter_3d", False, None,
        "Mip-Splatting per-Gaussian 3D smoothing filter.",
        (), _MODEL),
    OptionSpec("cache_images_uint8", False, None,
        "Multi-view video datasets (N3DV): store frames as uint8 on CPU (~25 GB for 6000 frames) "
        "instead of float32 on data_device.",
        (), _MODEL),
    OptionSpec("rebuild_frame_cache", False, None,
        "Decoded frames are memory-mapped from ~/.cache/flash4dgs-frames (override with "
        "FLASH4DGS_FRAME_CACHE) when an entry matches; set this to rebuild after re-extracting "
        "frames without renaming them.",
        (), _MODEL),
    OptionSpec("num_random_pts", 100_000, None,
        "Random-init point count when the scene has no SfM points (N3DV protocol uses 300k).",
        (), _MODEL),
    OptionSpec("num_frames", -1, None,
        "Keep only frames 0..N-1 of a multi-view video scene; -1 keeps all. Timestamps renormalise "
        "over whatever survives, so a subset still spans the full [0,1] time axis.",
        (), _MODEL),

    # ---- OptimizationParams ("Optimization Parameters") --------------------
    OptionSpec("opacity_decay", 0.0, None,
        "StopThePop (Radl et al. 2024) opacity decay factor applied every 50 iterations during "
        "densification instead of the periodic opacity reset; 0 disables it (paper value 0.9995).",
        (), _OPT),
    OptionSpec("opacity_max", 0.0, None,
        "> 0: after every optimizer step each opacity is clamped to at most this value, in place "
        "(the Adam moments are kept). Without opacity resets ~23%% of a 15k N3DV model reaches a "
        "logit where fp32 sigmoid is 1 and its gradient is 0. 0 = off.",
        (), _OPT),
    OptionSpec("opacity_decay_visible", -1.0, None,
        "> 0 (e.g. 0.999): during the densification window, every iteration multiplies the opacity "
        "of the Gaussians the batch draws by this factor, in place. -1 = auto (default): 0.998 "
        "with no periodic reset where both are left at auto on a fixed rig with the guard on, "
        "--backbone fastgs --fastgs_stock_densify, FastGS final prunes in the run and at most "
        "15000 iterations; elsewhere 0 and the reset (the run prints why). 0 = off.",
        (), _OPT),
    OptionSpec("densify_min_cameras", 0, None,
        "m > 0: at each densification a Gaussian whose centre lies in fewer than m training "
        "cameras' frusta is not cloned or split (the prune still runs on it). 0 = off.",
        (), _OPT),
    OptionSpec("densify_cap_growth_only", False, None,
        "Keep pruning and the reset alive past --densify_until_num_points and bound growth alone; "
        "default False gates the whole densification block once the point ceiling binds.",
        (), _OPT),
    OptionSpec("rig_guard", "auto", TRISTATE_CHOICES,
        "Rig guard (fixed multi-camera rigs). --rig_guard auto (default) turns it on wherever it "
        "applies: a fixed rig (at most 64 distinct training poses, each seen at two or more "
        "timestamps), input.ply beside the model, changeable topology (not --appearance_only_iter) "
        "and, with CSA, v4 or a uniform level; elsewhere prints why it is off. on (or bare flag) "
        "requires it; off disables it.",
        (), _OPT),
    OptionSpec("rig_guard_radius", 0.5, None,
        "Near rule multiple of initial-cloud start S: visible path within radius x S of a training "
        "camera centre (0 = rule off). N3DV setting: 0.5.",
        (), _OPT),
    OptionSpec("rig_guard_drift", 1.5, None,
        "Sweep rule path-length multiple of S: visible path longer than drift x S and within "
        "reach x S of a camera (0 = rule off). N3DV setting: 1.5.",
        (), _OPT),
    OptionSpec("rig_guard_reach", 1.25, None,
        "Sweep rule camera-distance multiple of S: visible path within reach x S of a camera. "
        "N3DV setting: 1.25.",
        (), _OPT),
    OptionSpec("rig_guard_interval", 100, None,
        "Iterations between rig guard prune passes, from the start of densification to the last "
        "iteration and independent of the point ceiling.",
        (), _OPT),
    OptionSpec("rig_guard_undrawn", "auto", TRISTATE_CHOICES,
        "With the guard on: its pass also removes every Gaussian that no view of the sequence "
        "draws (temporal marginal > 0.05 lies outside the training sequence or holds no frame "
        "time). auto (default): on when the guard is on and every test timestamp is a training "
        "frame time; on (or bare flag): required; off: disabled.",
        (), _OPT),
    OptionSpec("rig_census", False, None,
        "Count what the rig-guard rules would see, every 1000 iterations, in a dynamic run without "
        "the guard (diagnostic only: nothing is removed; a guarded run always counts).",
        (), _OPT),
    OptionSpec("camera_tone", "auto", TRISTATE_CHOICES,
        "Per-camera colour gain on the training renders (flash4dgs/training/camera_tone.py). --camera_tone auto "
        "(default) turns it on on the Flash4DGS render path (not --appearance_only_iter) for a "
        "fixed rig; elsewhere prints why it is off. on (or bare flag) requires it; off disables it.",
        (), _OPT),
    OptionSpec("camera_tone_lr", 0.001, None,
        "Initial learning rate for the per-camera colour log-gains (decays to 0.1x over --iterations).",
        (), _OPT),
    OptionSpec("vram_abort_gb", 22.5, None,
        "Abort (exit 78, after saving) once total device memory crosses this line before driver "
        "sysmem spill degrades throughput. 22.5 sits under the spill point on a 24GB card.",
        (), _OPT),
    OptionSpec("t_step_frames", "auto", None,
        "Adam step of temporal centres in frames: auto / off / positive number (resolve_t_step). "
        "auto lowers the step to 0.012 frame on a fixed multi-camera rig whose earlier step is "
        "larger; off uses position_lr_init everywhere. --position_t_lr_init >= 0 overrides this.",
        (), _OPT),
    OptionSpec("backbone", "flash4dgs", None,
        "Rendering backbone; only 'flash4dgs' is supported ('fastgs' is accepted as an alias).",
        (), _OPT),
    OptionSpec("fastgs_unstride_sh", False, None,
        "Exempt the SH optimizer from FastGS's strided optimizer_step so active SH coefficients "
        "step every iteration.",
        ("--unstride_sh",), _OPT),
    OptionSpec("fastgs_active_sh_adam", "auto", TRISTATE_CHOICES,
        "Dense-storage CSA optimization: keep the full SH tensor/state/checkpoint layout, but "
        "train only the coefficient rows active under csa_levels. auto: wherever it applies; on: "
        "refuse to start where it cannot; off: dense gradient and dense Adam.",
        (), _OPT),
    OptionSpec("fastgs_stock_densify", False, None,
        "Flash4DGS kernel + stock 3DGS gradient densification (4D: VCD starves growth, but the "
        "kernel's CSA hooks are still wanted).",
        ("--stock_densify",), _OPT),
    OptionSpec("fastgs_unstride_geometry", False, None,
        "Step the MAIN optimizer every iteration after 15k too (dynamic t / rotor / late-densified "
        "params still need training).",
        ("--unstride_geometry",), _OPT),
    OptionSpec("fastgs_metric_thresh", 5.0, None,
        "VCD consistency gate: min average bad-pixel coverage per sampled view (static value 5; "
        "4D runs lower it).",
        (), _OPT),
    OptionSpec("fastgs_final_prune_opacity", 0.1, None,
        "Official FastGS final-prune opacity floor (harsher than the 0.005 densification prune).",
        ("--final_prune_opacity",), _OPT),
    OptionSpec("fastgs_final_prune_schedule", "scaled", None,
        "'scaled' (default): scale the 30k final-prune schedule to shorter runs; 'legacy': "
        "unscaled schedule (no final prune in a 15k run).",
        ("--final_prune_schedule",), _OPT),
    OptionSpec("fastgs_skip_final_prunes", False, None,
        "Skip FastGS post-densification multi-view-consistency final prunes.",
        (), _OPT),
    OptionSpec("fastgs_aggressive_pruning", False, None,
        "Opt-in ablation: apply the accumulated screen-radius test and sample the VCP removal "
        "budget only among prune candidates. Default keeps upstream FastGS semantics.",
        (), _OPT),
    OptionSpec("csa", False, None,
        "Enable per-point SH bands + verification-gated appearance growth allocator.",
        ("--verified_growth",), _OPT),
    OptionSpec("appearance_only_iter", 0, None,
        "Frozen protocol: load point_cloud/iteration_N, freeze geometry/opacity/topology, tune appearance.",
        (), _OPT),
    OptionSpec("csa_uniform_level", -1, None,
        ">= 0: uniform packed reference at this band (no allocator); -1: dynamic allocator.",
        (), _OPT),
    OptionSpec("csa_init_level", 0, None,
        "Initial level for the dynamic allocator (e.g. 1 starts every Gaussian at SH1 and still "
        "allows online promotion).",
        (), _OPT),
    OptionSpec("csa_init_mode", "zero", None,
        "'zero' | 'checkpoint_energy' (rank-cut init).",
        (), _OPT),
    OptionSpec("csa_warm_criterion", "energy", None,
        "Warm-start rank-cut criterion: 'energy' = ||c||^2 | 'saliency' = sum_v <dL/dc, c>^2.",
        (), _OPT),
    OptionSpec("csa_warm_views", 32, None,
        "Views the saliency criterion accumulates over.",
        (), _OPT),
    OptionSpec("csa_warm_start", False, None,
        "Run progressive SH warm-up (full dense coefficients) until csa_start_iter, then rank-cut "
        "to the budget and hand over to the allocator. Needs csa_storage=dense.",
        (), _OPT),
    OptionSpec("csa_allocator", "v4", None,
        "'v4' = virtual-update monotone growth; 'exchange' = legacy v3 budgeted exchange (ablations).",
        (), _OPT),
    OptionSpec("csa_lambda_sh", 0.0, None,
        "lambda_sh: soft cost per active RGB scalar (Eq. net-utility-v4).",
        (), _OPT),
    OptionSpec("csa_reference_updates", False, None,
        "Frozen DIAGNOSTIC: checkpoint bands as virtual updates.",
        (), _OPT),
    OptionSpec("csa_patience", 0, None,
        "Stop growth after N consecutive non-commit events (0 = off).",
        (), _OPT),
    OptionSpec("csa_max_band", 5, None,
        "L: degrees d_i in {0..L}; must be <= chain cap (5 on 4DSH [A1, A2, A3, T1, T2]).",
        ("--max_band",), _OPT),
    OptionSpec("csa_budget_frac", 0.533, None,
        "B_app as fraction of 3 * N0 * rest_coeff_count(L).",
        (), _OPT),
    OptionSpec("csa_budget_scalars", 0, None,
        "Absolute scalar budget; overrides csa_budget_frac when > 0.",
        (), _OPT),
    OptionSpec("csa_probe_every", 10, None,
        "Iterations between probe views.",
        (), _OPT),
    OptionSpec("csa_window_views", 8, None,
        "T: probe views |W| per window / allocation event.",
        ("--probe_views",), _OPT),
    OptionSpec("csa_min_views", 2, None,
        "Minimum-view eligibility gate.",
        (), _OPT),
    OptionSpec("csa_probe_coherence_min", 0.0, None,
        "Minimum visible-view-normalized next-band gradient agreement; 0 restores the positive "
        "U-statistic rule.",
        (), _OPT),
    OptionSpec("csa_start_iter", 500, None,
        "Warm-up iterations before allocation starts.",
        (), _OPT),
    OptionSpec("csa_shortlist", 0, None,
        "Quality-first growth evaluates the complete selected target band; <= 0 disables cap.",
        (), _OPT),
    OptionSpec("csa_demo_pool", 64, None,
        "Render-scored demotion candidates (exchange only).",
        (), _OPT),
    OptionSpec("csa_screen_views", 0, None,
        "|S| for per-owner attribution; 0 aliases S to the exact aggregate gate G.",
        (), _OPT),
    OptionSpec("csa_refine_views", 2, None,
        "|R| exact aggregate proposal-check gate views.",
        ("--check_views",), _OPT),
    OptionSpec("csa_verify_views", 2, None,
        "|V| disjoint held-out audit views.",
        ("--audit_views",), _OPT),
    OptionSpec("csa_eta_p", 1.0e6, None,
        "Clip-saturating probe step scale.",
        (), _OPT),
    OptionSpec("csa_clip_radius", 0.05, None,
        "Maximum L2 step radius r in clip_r for agreement-scaled proposals.",
        ("--proposal_radius",), _OPT),
    OptionSpec("csa_tau", 1e-7, None,
        "Absolute joint-check margin (used when csa_tau_rel = 0).",
        (), _OPT),
    OptionSpec("csa_tau_rel", 1e-4, None,
        "Relative loss-reduction margin tau_rel on R and V as a fraction of base loss; 0 falls "
        "back to absolute csa_tau.",
        ("--tau_rel",), _OPT),
    OptionSpec("csa_probe_ema", 0.0, None,
        "Reserved ablation; values > 0 are rejected under fixed-batch cross gating.",
        (), _OPT),
    OptionSpec("csa_margin", 0.0, None,
        "Funded-promotion gain margin (exchange only).",
        (), _OPT),
    OptionSpec("csa_cooldown", 1000, None,
        "Demotion maturity gate in iterations (exchange only).",
        (), _OPT),
    OptionSpec("csa_round_limit", 256, None,
        "Per-event action cap (exchange only).",
        (), _OPT),
    OptionSpec("csa_sketches", 0, None,
        "0 = exact screening (v4 default); > 0 Rademacher sketch ablation.",
        (), _OPT),
    OptionSpec("csa_storage", "dense", None,
        "'dense' (all bands, inactive zeroed) | 'packed' / 'cps' (CSR mixed-order).",
        ("--cps_storage", "--storage"), _OPT),
    OptionSpec("csa_random_identities", False, None,
        "Random matched trajectory control: promote uniformly drawn band-eligible identities "
        "(fresh zero rows, no virtual update).",
        (), _OPT),
    OptionSpec("csa_skip_verification", False, None,
        "Accept every proposal that passed the refinement gate; held-out audit is still rendered "
        "and logged but ignored.",
        (), _OPT),
    OptionSpec("csa_agreement_filter", "positive", None,
        "Component ablation: 'positive' (default) or 'none' (drop the rho > 0 / coherence filter).",
        (), _OPT),
    OptionSpec("csa_step_scaling", "agreement", None,
        "Component ablation: 'agreement' (default) or 'fixed' (unit direction with radius r, no sqrt(rho)).",
        (), _OPT),
    OptionSpec("csa_selection", "agreement", None,
        "Component ablation: 'agreement' (default) or 'residual' (rank target band by visibility-"
        "weighted residual, top-K with K = |P+|).",
        (), _OPT),
    OptionSpec("csa_direct_commit", False, None,
        "Component ablation: commit every finite proposal (no R gate, no V audit enforcement).",
        (), _OPT),
    OptionSpec("csa_view_sampling", "random", None,
        "Observation-sampling control: 'random' (default), 'near' (one space-time neighbourhood), "
        "or 'diverse' (farthest-point draws over camera and time).",
        (), _OPT),
    OptionSpec("csa_view_queue", False, None,
        "Draw the W, R, V observations of every allocation event before training, redrawing "
        "observations close in both camera and time within the same event.",
        (), _OPT),
    OptionSpec("csa_view_queue_camera_gap", 0.0, None,
        "Next-to in space: cameras at most this many rig diameters apart (0 = the same camera).",
        (), _OPT),
    OptionSpec("csa_view_queue_frame_gap", 5, None,
        "Next-to in time: at most this many frames apart.",
        (), _OPT),
    OptionSpec("csa_random_accept", -1.0, None,
        ">= 0: replace both checks by a coin with this bias.",
        (), _OPT),
    OptionSpec("csa_row_budget", 0, None,
        "> 0: commit no further than this many non-DC rows.",
        (), _OPT),
    OptionSpec("csa_member_filter", "none", None,
        "'none' (default) or 'first_order' (after both checks, keep Gaussians whose update lowers "
        "the loss on R and V to first order).",
        (), _OPT),
    OptionSpec("csa_diag_views", 0, None,
        "> 0: record the proposal's change on this many extra training views and on test frames "
        "(never decides).",
        (), _OPT),
    OptionSpec("csa_growth_rule", "verified", None,
        "'verified' (default), 'gaurep' / 'efficientgs' / 'random' (raise levels along "
        "--csa_row_curve without verification), or 'learned_mask' (sparsity-penalized band masks).",
        (), _OPT),
    OptionSpec("csa_row_curve", "", None,
        "JSON {iteration: active rows} of a reference run (used when csa_growth_rule != 'verified').",
        (), _OPT),
    OptionSpec("csa_fixed_levels", "", None,
        "(N,) uint8 level map adopted at load for the fixed-geometry refit (needs "
        "--appearance_only_iter and --csa_uniform_level 0): optional rows zeroed, DC kept.",
        (), _OPT),
    OptionSpec("csa_score", "linear", None,
        "Proposal direction/ranking comes only from the unchanged 3DGS training loss; no metric gradient.",
        (), _OPT),
    OptionSpec("csa_probe_stat", "cross", None,
        "'cross' (unbiased cross-view statistic of ordinary 3DGS-loss gradients) or 'mean'.",
        (), _OPT),
    OptionSpec("csa_probe_batch", "frozen", None,
        "'frozen' (all W views share one immutable model snapshot) or 'streaming'.",
        (), _OPT),
    OptionSpec("csa_objective", "train", None,
        "Hard invariant: 0.8 L1 + 0.2 DSSIM, exactly the ordinary 3DGS reconstruction objective.",
        (), _OPT),
    OptionSpec("csa_pareto_gate", "loss", None,
        "'loss' (default: v4 accepts when joint change lowers 3DGS training loss by more than "
        "csa_tau_rel of base on R then V), 'epsilon', 'relative', or 'strict'.",
        (), _OPT),
    OptionSpec("csa_pareto_gain", 5.0e-4, None,
        "Material relative MSE or DSSIM reduction for epsilon-Pareto gating.",
        (), _OPT),
    OptionSpec("csa_pareto_epsilon", 1.0e-4, None,
        "Allowed relative loss in the other metric for epsilon-Pareto gating.",
        (), _OPT),
    OptionSpec("csa_band_units", "prefix", None,
        "Band-order ablation: 'prefix' ([A1,A2,A3,T1,T2]), or 'split_gated' / 'split_free' "
        "(T1 and T2 split into four angular-order blocks, 11 units).",
        (), _OPT),
    OptionSpec("csa_unit_cycle", "", None,
        "Split modes: comma-separated permutation of 0..10; unit tested at slot s is cycle[s %% 11].",
        (), _OPT),
    OptionSpec("csa_growth_end_iter", 0, None,
        "Stop scheduling new band-allocation events at this iteration; 0 uses --iterations.",
        ("--growth_end_iter",), _OPT),

    # ---- train.py CLI ("Training") -----------------------------------------
    OptionSpec("live_ip", "127.0.0.1", None,
        "bind address for the browser Flash4DGS live viewer HTTP server",
        (), _CLI),
    OptionSpec("live_port", 0, None,
        "port for the browser Flash4DGS live viewer (0 disables)",
        (), _CLI),
    OptionSpec("live_interval", 2.0, None,
        "minimum seconds between live CPS snapshots while a browser is connected",
        (), _CLI),
    OptionSpec("live_keep_alive", False, None,
        "keep the live viewer server running after training finishes until Ctrl+C",
        (), _CLI),
    OptionSpec("seed", 0, None,
        "training RNG seed (default 0 preserves the historical protocol)",
        (), _CLI),
)


PAPER_ALIASES: Tuple[AliasSpec, ...] = (
    AliasSpec(("--verified_growth",), "csa",
        "Enable Flash4DGS verification-gated 4DSH appearance growth", action="store_true"),
    AliasSpec(("--cps_storage", "--storage"), "csa_storage",
        "Appearance storage layout during training ('dense' or 'cps')",
        type=str, nargs="?", const="cps"),
    AliasSpec(("--max_band",), "csa_max_band",
        "Maximum prefix band index in [A1, A2, A3, T1, T2] (default: 5)", type=int),
    AliasSpec(("--growth_end_iter",), "csa_growth_end_iter",
        "Stop scheduling new band-allocation events at this iteration", type=int),
    AliasSpec(("--probe_views",), "csa_window_views",
        "Number of probe observations |W| per allocation event (default: 8)", type=int),
    AliasSpec(("--check_views",), "csa_refine_views",
        "Number of proposal-check observations |R| (default: 2)", type=int),
    AliasSpec(("--audit_views",), "csa_verify_views",
        "Number of disjoint audit observations |V| (default: 2)", type=int),
    AliasSpec(("--proposal_radius",), "csa_clip_radius",
        "Maximum L2 step radius r for agreement-scaled proposals (default: 0.05)", type=float),
    AliasSpec(("--tau_rel",), "csa_tau_rel",
        "Relative loss-reduction margin tau_rel on R and V (default: 1e-4)", type=float),
    AliasSpec(("--tile_mult", "--fastgs_mult"), "mult",
        "Tile bounding-box opacity multiplier (default: 0.5)", type=float),
    AliasSpec(("--unstride_sh",), "fastgs_unstride_sh",
        "Step active SH coefficients every iteration", action="store_true"),
    AliasSpec(("--unstride_geometry",), "fastgs_unstride_geometry",
        "Step 4D geometry optimizer every iteration", action="store_true"),
    AliasSpec(("--stock_densify",), "fastgs_stock_densify",
        "Use gradient-threshold densification with the Flash4DGS kernel", action="store_true"),
    AliasSpec(("--final_prune_opacity",), "fastgs_final_prune_opacity",
        "Opacity threshold for scheduled final prunes (default: 0.1)", type=float),
    AliasSpec(("--final_prune_schedule",), "fastgs_final_prune_schedule",
        "Final prune schedule ('scaled' or 'legacy')", type=str),
)


def options_for_group(group: str) -> Tuple[OptionSpec, ...]:
    """Return the own option specs belonging to a given argument group."""
    return tuple(spec for spec in OWN_OPTIONS if spec.group == group)


MODEL_OWN_OPTIONS = options_for_group(_MODEL)
OPTIMIZATION_OWN_OPTIONS = options_for_group(_OPT)
CLI_OWN_OPTIONS = options_for_group(_CLI)
