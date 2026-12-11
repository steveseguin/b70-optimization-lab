"""Arcane header include path (Wave-16A layout) for tests that compile engine headers outside scripts/build.sh."""
from pathlib import Path

ARCANE = Path(__file__).resolve().parents[1]
INCLUDE_SUBDIRS = ("include", "include/runtime", "include/loaders",
                   *(f"include/kernels/{k}" for k in ("dpas", "moe", "attention", "ssm", "norm_hc", "quant",
                                                      "sampling")))


def include_flags(root: Path = ARCANE) -> list[str]:
    """The same -I list scripts/build.sh passes, so bare #include "xe2_ops.hpp" resolves."""
    return [f"-I{root / d}" for d in INCLUDE_SUBDIRS]
