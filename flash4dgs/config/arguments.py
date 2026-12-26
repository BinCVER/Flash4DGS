"""CLI option groups, paper aliases, and saved cfg_args loading for Flash4DGS."""

import argparse
import ast
import os
import sys
from typing import Any, NamedTuple, Optional, Tuple

from .own_options import (
    PAPER_ALIASES,
    TRISTATE_CHOICES,
    TRISTATE_OPTIONS,
    options_for_group,
)


class _OptionDef(NamedTuple):
    """Definition of one core CLI option registered by an argument group."""

    name: str
    default: Any
    short: Optional[str] = None
    choices: Optional[Tuple[str, ...]] = None
    help_text: Optional[str] = None


_MODEL_OPTIONS: Tuple[_OptionDef, ...] = (
    _OptionDef("sh_degree", 3, help_text="Angular SH degree (4D models: 3)"),
    _OptionDef("source_path", "", short="-s"),
    _OptionDef("model_path", "", short="-m"),
    _OptionDef("resolution", -1, short="-r"),
    _OptionDef("white_background", False, short="-w"),
    _OptionDef("data_device", "cuda"),
    _OptionDef("eval", False),
)

_OPTIMIZATION_OPTIONS: Tuple[_OptionDef, ...] = (
    _OptionDef("iterations", 30_000),
    _OptionDef("position_lr_init", 0.00016),
    _OptionDef("position_lr_final", 0.0000016),
    _OptionDef("position_lr_delay_mult", 0.01),
    _OptionDef("position_lr_max_steps", -1),
    _OptionDef("opacity_lr", 0.025),
    _OptionDef("scaling_lr", 0.005),
    _OptionDef("rotation_lr", 0.001),
    _OptionDef("percent_dense", 0.01),
    _OptionDef("lambda_dssim", 0.2),
    _OptionDef("densification_interval", 100),
    _OptionDef("opacity_reset_interval", -1),
    _OptionDef("densify_from_iter", 500),
    _OptionDef("densify_until_iter", -1),
    _OptionDef("densify_until_num_points", -1),
    _OptionDef("densify_grad_threshold", 0.0002),
    _OptionDef("optimizer_type", "default"),
    _OptionDef("batch_size", 1),
    _OptionDef("position_t_lr_init", -1.0),
    _OptionDef("lambda_rigid", 0.0),
    _OptionDef("loss_thresh", 0.1),
    _OptionDef("grad_thresh", 0.0002),
    _OptionDef("grad_abs_thresh", 0.0012),
    _OptionDef("dense", 0.001),
    _OptionDef("mult", 0.5),
    _OptionDef("lowfeature_lr", 0.0025),
    _OptionDef("highfeature_lr", 0.005),
)


def _own_option_defs(group_name: str) -> Tuple[_OptionDef, ...]:
    """Convert own OptionSpec entries for ``group_name`` into _OptionDef records."""
    return tuple(
        _OptionDef(
            name=spec.name,
            default=spec.default,
            choices=spec.choices,
            help_text=spec.explanation,
        )
        for spec in options_for_group(group_name)
    )


def _add_option(group: argparse._ArgumentGroup, spec: _OptionDef, sentinel: bool) -> None:
    """Register one option on an argparse group, honoring tri-state and sentinel modes."""
    flags = [f"--{spec.name}"]
    if spec.short is not None:
        flags.append(spec.short)

    default = None if sentinel else spec.default
    if spec.name in TRISTATE_OPTIONS:
        group.add_argument(
            *flags,
            nargs="?",
            const="on",
            default=default,
            choices=spec.choices or TRISTATE_CHOICES,
            help=spec.help_text,
        )
    elif isinstance(spec.default, bool):
        group.add_argument(
            *flags,
            action="store_true",
            default=default,
            help=spec.help_text,
        )
    else:
        kwargs = {
            "type": type(spec.default),
            "default": default,
            "help": spec.help_text,
        }
        if spec.choices is not None:
            kwargs["choices"] = spec.choices
        group.add_argument(*flags, **kwargs)


def _register_group(
    owner: object,
    parser: argparse.ArgumentParser,
    title: str,
    specs: Tuple[_OptionDef, ...],
    sentinel: bool = False,
) -> Tuple[str, ...]:
    """Populate an argument group from ``specs``, bind default attrs, and return field names."""
    group = parser.add_argument_group(title)
    names = []
    for spec in specs:
        setattr(owner, spec.name, spec.default)
        _add_option(group, spec, sentinel)
        names.append(spec.name)
    return tuple(names)


def _extract_fields(args: argparse.Namespace, field_names: Tuple[str, ...]) -> argparse.Namespace:
    """Return a Namespace containing only keys from ``field_names`` that exist in ``args``."""
    raw = vars(args)
    return argparse.Namespace(**{name: raw[name] for name in field_names if name in raw})


class ModelParams:
    """Dataset, model-shape, and I/O options registered under 'Loading Parameters'."""

    def __init__(self, parser: argparse.ArgumentParser, sentinel: bool = False):
        specs = _MODEL_OPTIONS + _own_option_defs("Loading Parameters")
        self._field_names = _register_group(
            self, parser, "Loading Parameters", specs, sentinel=sentinel
        )

    def extract(self, args: argparse.Namespace) -> argparse.Namespace:
        extracted = _extract_fields(args, self._field_names)
        if getattr(extracted, "source_path", None) is not None:
            extracted.source_path = os.path.abspath(extracted.source_path)
        return extracted


class PipelineParams:
    """Empty pipeline option group retained for downstream caller compatibility."""

    def __init__(self, parser: argparse.ArgumentParser):
        parser.add_argument_group("Pipeline Parameters")

    def extract(self, args: argparse.Namespace) -> argparse.Namespace:
        return argparse.Namespace()


class OptimizationParams:
    """Training, densification, and Flash4DGS growth options plus paper CLI aliases."""

    def __init__(self, parser: argparse.ArgumentParser):
        specs = _OPTIMIZATION_OPTIONS + _own_option_defs("Optimization Parameters")
        self._field_names = _register_group(
            self, parser, "Optimization Parameters", specs, sentinel=False
        )
        alias_group = parser.add_argument_group("Flash4DGS Paper Options")
        for alias in PAPER_ALIASES:
            kwargs = {
                "dest": alias.dest,
                "default": argparse.SUPPRESS,
                "help": alias.help,
            }
            if alias.action is not None:
                kwargs["action"] = alias.action
            else:
                if alias.type is not None:
                    kwargs["type"] = alias.type
                if alias.nargs is not None:
                    kwargs["nargs"] = alias.nargs
                if alias.const is not None:
                    kwargs["const"] = alias.const
            alias_group.add_argument(*alias.flags, **kwargs)

    def extract(self, args: argparse.Namespace) -> argparse.Namespace:
        extracted = _extract_fields(args, self._field_names)
        if (
            getattr(extracted, "backbone", None) is not None
            and str(extracted.backbone).lower() == "fastgs"
        ):
            extracted.backbone = "flash4dgs"
        if (
            getattr(extracted, "csa_storage", None) is not None
            and str(extracted.csa_storage).lower() == "cps"
        ):
            extracted.csa_storage = "packed"
        return extracted


def _parse_cfg_args(text: str, path: str) -> dict:
    """Safely parse a Namespace(...) cfg_args text file into a plain key-value dict."""
    try:
        node = ast.parse(text.strip(), filename=path, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Malformed cfg_args syntax in {path}: {exc}") from exc

    is_namespace = (
        isinstance(node, ast.Call)
        and not node.args
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "Namespace")
            or (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "argparse"
                and node.func.attr == "Namespace"
            )
        )
    )
    if not is_namespace:
        raise ValueError(f"Expected a Namespace(...) call in {path}")

    parsed = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError(f"Unsupported starred entry in {path}")
        try:
            parsed[kw.arg] = ast.literal_eval(kw.value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unsupported literal for {kw.arg!r} in {path}: {exc}") from exc
    return parsed


def get_combined_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Merge CLI flags over saved <model_path>/cfg_args values, letting explicit CLI flags win."""
    cli_args = parser.parse_args(sys.argv[1:])
    model_path = getattr(cli_args, "model_path", None)

    saved: dict = {}
    if model_path is None:
        print("No model path supplied; skipping cfg_args lookup.")
    else:
        cfg_path = os.path.join(model_path, "cfg_args")
        print(f"Reading saved model options from {cfg_path}")
        with open(cfg_path, encoding="utf-8") as handle:
            cfg_text = handle.read()
        print(f"Loaded cfg_args from {cfg_path}")
        saved = _parse_cfg_args(cfg_text, cfg_path)

    merged = dict(saved)
    for key, value in vars(cli_args).items():
        if value is not None:
            merged[key] = value
    return argparse.Namespace(**merged)


def load_model_args(model_dir, prog="render.py"):
    """Load saved cfg_args from model_dir and return extracted (model_params, pipeline_params)."""
    saved_argv = sys.argv
    sys.argv = [prog, "-m", model_dir]
    try:
        parser = argparse.ArgumentParser(description="Model parameter loader")
        model = ModelParams(parser, sentinel=True)
        pipeline = PipelineParams(parser)
        combined = get_combined_args(parser)
    finally:
        sys.argv = saved_argv
    return model.extract(combined), pipeline.extract(combined)
