"""DeepSeek-V4.1 launch arguments shared by run, serve and plan."""
from __future__ import annotations

import argparse
import math
import re


def validate_moe_host_gb(value: str) -> str:
    if value == "auto":
        return value
    if isinstance(value, str) and re.fullmatch(r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        gib = float(value)
        if math.isfinite(gib) and 0 <= gib <= 4096:
            return value
    raise ValueError(f"--moe-host-gb expects 'auto' or a non-negative number of GiB (0..4096), got {value!r}")


def _moe_host_gb(value: str) -> str:
    try:
        return validate_moe_host_gb(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def add_deepseek41_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embed-host", action="store_true",
                        help="Keep embeddings in host RAM (deepseek41 only).")
    parser.add_argument("--moe-host-gb", type=_moe_host_gb, default=None, metavar="auto|GiB",
                        help="Host RAM for expert offload, auto or 0..4096 GiB (deepseek41 only).")


def deepseek41_options(args: argparse.Namespace) -> dict[str, bool | str]:
    """Include only explicit options in LaunchOptions or the initial daemon load."""
    options: dict[str, bool | str] = {}
    if getattr(args, "embed_host", False):
        options["embed_host"] = True
    if getattr(args, "moe_host_gb", None) is not None:
        options["moe_host_gb"] = args.moe_host_gb
    return options
