# SPDX-License-Identifier: Apache-2.0
"""Arcane-specific env-check defaults (excluded from the standalone ikc.pyz bundle)."""
from ikc.headers import cmd_env_check

ENV_SOURCE_DIR = "arcane"
ENV_INCLUDE_DIRS = (
    "runtime", "loaders", "kernels/dpas", "kernels/moe", "kernels/attention",
    "kernels/ssm", "kernels/norm_hc", "kernels/quant", "kernels/sampling",
)


def env_defaults(repo_root):
    inc = repo_root / "arcane/include"
    tests = repo_root / "arcane/tests"
    return dict(
        func=cmd_env_check,
        root=inc / "kernels",
        include_root=inc,
        repo_root=repo_root,
        source_dir=ENV_SOURCE_DIR,
        default_include=inc,
        env_exceptions=tests / "kernel_gate_env_allowlist.json",
        state_exceptions=tests / "kernel_gate_mutable_state_allowlist.json",
        include_dirs=ENV_INCLUDE_DIRS,
    )


def configure_parser(parser, repo_root):
    """Rebind the generic env-check subparser to Arcane repository defaults."""
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if choices and "env-check" in choices:
            choices["env-check"].set_defaults(**env_defaults(repo_root))
            return parser
    raise ValueError("env-check subcommand is not registered")


def default_allowlist(script_dir):
    return script_dir / "kernel_gate_env_allowlist.json"
