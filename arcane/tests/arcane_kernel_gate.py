#!/usr/bin/env python3
"""Compatibility entry point for the offline kernel gates."""
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from ikc import cli
from ikc.headers import (cmd_env_check, strip_cpp_comments, strip_cpp_comments_and_strings,
                         _build_env_graph, _find_env_chain, _include_search_dirs)
from ikc.timing import cmd_abba_ci, student_t_cdf, student_t_quantile

_profile = cli.profile("intel-xe")
cmd_spill_check = _profile.cmd_spill_check
cmd_isa_diff = _profile.cmd_isa_diff
cmd_g0_validate = _profile.cmd_g0_validate
normalize_isa = _profile.gates.normalize_isa
parse_ocloc_log = _profile.gates.parse_ocloc_log
DEFAULT_ALLOWLIST = SCRIPT_DIR / "kernel_gate_env_allowlist.json"


def build_parser():
    return cli.build_parser(REPO_ROOT)


def main(argv=None):
    return cli.main(argv, REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
