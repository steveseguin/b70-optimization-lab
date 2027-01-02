#!/usr/bin/env python3
"""Estimate Arcane rebuild sets from literal local includes, without a compiler.

Count physical lines once per file per TU, including the TU itself. Follow both
arms of unknown conditions, ignore external angle includes and diagnose macro
includes and missing project files. The build's -MMD files remain authoritative.
"""

from __future__ import annotations

import argparse
from collections import deque
from functools import cache
import hashlib
import json
from pathlib import Path
import posixpath
import re
from typing import Callable, Iterator


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "arcane"
MODELS = "src/models/"
MAIN = "tools/b70_engine.cpp"
# In build.sh order. The real-tree tests compare both build manifests and -I lists.
OWNERS = {
    "inkling2": ("inkling2",),
    "qwen4": ("qwen4",),
    "qwen35": ("qwen35", "ptq10", "minicpmo"),
    "other_models": ("dense", "gemma4", "other_models"),
    "mla_moe": ("mla_moe", "deepseek41", "dsv41"),
    "lfm3": ("lfm3",),
    "muse": ("muse",),
    "nemochonk": ("nemochonk",),
}
TUS = (*(f"{MODELS}{name}_tu.cpp" for name in OWNERS), MAIN)
KERNEL_DIRS = ("dpas", "moe", "attention", "ssm", "norm_hc", "quant", "sampling")
INCLUDE_DIRS = ("include", "include/runtime", "include/loaders",
                *(f"include/kernels/{name}" for name in KERNEL_DIRS))
# Only build.sh's dynamic configuration appends -Isrc. Follow its guarded
# headers without making missing includes in common/dev code silently resolve.
PACK_INCLUDE_DIRS = (*INCLUDE_DIRS, "src")
PACK_ABI = "include/runtime/pack_abi.hpp"
PACK_INTERFACES = {PACK_ABI, MODELS + "pack_adapter.hpp"}
PACK_ONLY = PACK_INTERFACES | {"src/pack_registry.hpp"}
PACK_CACHE_APIS = {MODELS + name + "_wide_cache_api.hpp" for name in ("qwen4", "dsv41", "inkling2", "muse", "other_models")}
HOT = 3
SHARED_MODELS = PACK_INTERFACES | {
    MODELS + name for name in ("model_graph.hpp", "model_sampling.hpp", "model_factories.hpp")
}

# Model-private kernels demoted from include/kernels/ live in src/models/ without family filename prefixes.
MODEL_KERNEL_OWNERS = {
    MODELS + name: MODELS + owner
    for owner, names in (
        ("inkling2_tu.cpp", (
            "xe2_swa_relpe.hpp", "xe2_swa_relpe_q8.hpp", "xe2_swa_relpe_q8_xmx.hpp", "xe2_swa_relpe_q4.hpp",
            "xe2_inkling_ops.hpp", "xe2_inkling_wide_fast.hpp",
        )),
        ("qwen4_tu.cpp", (
            "long_qsa.hpp", "xe2_qsa_decode.hpp", "router_quarters.hpp", "xe2_iquant_moe_small_m.hpp",
            "xe2_gdn_fused.hpp", "gdn_spans.hpp", "xe2_gdn_ba_fused.hpp", "xe2_hc_dpas_m8.hpp",
            "xe_lpg_qwen4_expert.hpp",
        )),
        ("muse_tu.cpp", ("xe2_q4k_muse_bf16x2_dpas.hpp", "xe2_q4k_muse_vnni_dpas.hpp")),
        ("other_models_tu.cpp", ("xe2_f32_smalln.hpp", "xe2_gemma4_moe_esimd.hpp")),
        ("qwen35_tu.cpp", ("xe2_ptq1.hpp", "q4_0_p_repack.hpp")),
        ("lfm3_tu.cpp", ("xe2_q8p_gate_up_r2.hpp",)),
        ("mla_moe_tu.cpp", ("xe2_mla_attn.hpp",)),
    )
    for name in names
}

# Exceptions apply to a single (consumer TU, direct includer, dependency)
# triple. The same header reached through a second edge must still be reviewed.
KNOWN = {
    (MODELS + "mla_moe_tu.cpp", MODELS + "deepseek41_prefill_fast.hpp", MODELS + "qwen4_q8p_prefill_fast.hpp"):
        "DeepSeek uses the Q8P prefill kernel. Keep this edge independent of the Qwen4 graph.",
    (MODELS + "mla_moe_tu.cpp", MODELS + "qwen4_q8p_prefill_fast.hpp", MODELS + "qwen4_hc_prefill_fast.hpp"):
        "Q8P includes the HC prefill helpers. Keep both headers free of model state.",
    (MODELS + "muse_tu.cpp", MODELS + "muse_glimmer_sample.hpp", MODELS + "gemma4_softcap_argmax.hpp"):
        "Muse sampling uses gemma4_softcap_value. Keep the standalone softcap helper independent of the Gemma graph.",
    (MODELS + "nemochonk_tu.cpp", MODELS + "nemochonk_hc_policy.hpp", MODELS + "lfm3_host_cache_policy.hpp"):
        "NemoChonk uses the same GGUF header reader and chunk rule. Keep the policy header host-only (no graph/SYCL headers).",
    (MODELS + "qwen4_tu.cpp", MODELS + "qwen4_graph.hpp", MODELS + "qwen35_vision.hpp"):
        "Move the shared Qwen VL encoder and M-RoPE types behind a common vision interface.",
    (MAIN, MAIN, MODELS + "qwen4_dflash2_host.hpp"):
        "Keep the DFlash host helpers free of graph and device includes.",
    (MAIN, MAIN, MODELS + "qwen4_wide_cache_api.hpp"):
        "Keep the Qwen4 wide prefix-cache bridge header host-only (<cstdint> only).",
    (MAIN, MAIN, MODELS + "dsv41_wide_cache_api.hpp"):
        "Keep the DeepSeek-V4.1 wide prefix-cache bridge header host-only (<cstdint> only).",
    (MAIN, MAIN, MODELS + "inkling2_wide_cache_api.hpp"):
        "Keep the Inkling-2 wide prefix-cache bridge header host-only (<cstdint> only).",
    (MAIN, MAIN, MODELS + "muse_wide_cache_api.hpp"):
        "Keep the Muse wide prefix-cache bridge header host-only (<cstdint> only).",
    (MAIN, MAIN, MODELS + "other_models_wide_cache_api.hpp"):
        "Keep the other-models wide prefix-cache bridge header host-only (<cstdint> only).",
    (MAIN, MAIN, MODELS + "qwen35_tap.hpp"):
        "Keep the Qwen3.5 tap readout interface host-only (<cstddef>/<vector> only, no graph/SYCL headers).",
}

# Preserve quoted include operands and protect comment markers in literals.
# Raw strings can span lines containing what looks like a real directive.
LEXEME = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"([^\s()\\]{0,16})\(.*?\)\1"'
    r'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*' ''', re.DOTALL | re.VERBOSE
)
DIRECTIVE = re.compile(r"^\s*#\s*(include|if|ifdef|ifndef|elif|else|endif)\b(.*)")
LITERAL = re.compile(r'(?:"([^"\n]+)"|<([^>\n]+)>)')


def directives(source: str) -> Iterator[tuple[str, str]]:
    """Yield (operand kind, name) after line splicing and comment removal."""
    def mask(match: re.Match) -> str:
        token = match.group()
        if token.startswith("/"):
            return " " + "\n" * token.count("\n")
        if token.startswith('R"'):
            return '""'
        return token

    clean = LEXEME.sub(mask, re.sub(r"\\\r?\n", "", source.removeprefix("\ufeff")))
    active = True
    stack = []
    for line in clean.splitlines():
        directive = DIRECTIVE.match(line)
        if not directive:
            continue
        op, arg = directive[1], directive[2].strip()
        if op in ("elif", "else", "endif") and not stack:
            raise ValueError(f"unexpected #{op}")
        if op == "include" and active:
            literal = LITERAL.fullmatch(arg)
            if literal:
                yield ("quoted", literal[1]) if literal[1] else ("angle", literal[2])
            else:
                yield "unsupported", arg
        elif op in ("if", "ifdef", "ifndef", "elif"):
            # Remember both the outer condition and whether a later arm can run.
            outer, eligible = stack.pop() if op == "elif" else (active, active)
            stack.append((outer, eligible and arg != "1"))
            active = eligible and arg != "0"
        elif op == "else":
            active = stack[-1][1]
        elif op == "endif":
            active = stack.pop()[0]
    if stack:
        raise ValueError("unterminated conditional")


def boundary(tu: str, parent: str, child: str) -> str | None:
    """Check ownership of a reachable edge, including indirect dependencies."""
    name = posixpath.basename(child)
    # PackV1 names these three host callback signatures. Continue traversing
    # each API and check every other incoming edge against normal ownership.
    if parent == PACK_ABI and child in PACK_CACHE_APIS:
        return None
    # The Muse graph shares only these standalone layout and kernel headers with Dense/Gemma.
    if (tu == MODELS + "muse_tu.cpp" and parent == MODELS + "muse_glimmer_graph.hpp"
            and child in {MODELS + h for h in ("dense_tp_layout.hpp", "gemma4_swa_kv_ring.hpp",
                                               "gemma4_ple_ops.hpp", "gemma4_softcap_argmax.hpp")}):
        return None
    if child.endswith(".cpp"):
        return "included implementation file"
    if (child.startswith(MODELS) or name.endswith("_graph.hpp")) and child not in SHARED_MODELS:
        if child in MODEL_KERNEL_OWNERS:
            owner = MODEL_KERNEL_OWNERS[child]
            if tu != owner:
                return f"cross-model include owned by {owner}"
            bridge = (parent == "include/runtime/tp_p2p_ink.hpp"
                      and child == MODELS + "xe2_inkling_ops.hpp")
            if (parent.startswith("include/") and not bridge) or parent in SHARED_MODELS:
                return "shared header imports private model code"
            return None
        for family, prefixes in OWNERS.items():
            if any(name.startswith(prefix + "_") or name == prefix + ".hpp" for prefix in prefixes):
                owner = MODELS + family + "_tu.cpp"
                if tu != owner:
                    return f"cross-model include owned by {owner}"
                if parent.startswith("include/") or parent in SHARED_MODELS:
                    return "shared header imports private model code"
                break
        else:
            return "unassigned model header"
    if tu == MAIN:
        if child == MODELS + "pack_adapter.hpp":
            return "model TU adapter reachable from host CLI"
        if child in ("include/runtime/xe2_host_cache.hpp", "include/runtime/tp_p2p_ink_host.hpp",
                     "include/kernels/sampling/json_schema_mask.hpp", "include/kernels/sampling/sampler_params.hpp"):
            return None
        if (child.startswith("include/kernels/") or name.startswith(("xe2_", "tp_"))
                or name in ("device.hpp", "hc_glue.hpp")):
            return "device header reachable from host CLI"
    return None


def recommendations(headers: dict, violations: list, known: list) -> list[str]:
    advice = [f"{item['path'][-1]} — {item['action']}" for item in known]
    for item in violations:
        parent, child = item["path"][-2:]
        advice.append(f"{parent} — Remove {child} from this interface. Use a factory or extract the shared declarations.")
    splits = {
        "include/kernels/norm_hc/xe2_ops.hpp":
            "Move QSA, GDN and GQA includes to the graph consumers. Keep common op types separate.",
        "include/kernels/dpas/xe2_gemv.hpp":
            "Separate dense dispatch from GGUF MoE and I-quant specializations.",
        "include/runtime/device.hpp":
            "Split queue and buffer declarations from the GGUF and safetensors upload code.",
        "include/runtime/tp_allreduce.hpp":
            "Extract wire types and reduction primitives from the host collective scheduler.",
        MODELS + "model_factories.hpp":
            "Move NativeInklingEngine method bodies to inkling2_tu.cpp and keep factory declarations light.",
        "include/kernels/sampling/json_schema_mask.hpp":
            "Keep the mask view in the graph contract and move schema compilation to the host.",
    }
    for path, message in splits.items():
        if path in headers and headers[path]["fanout"] >= HOT:
            advice.append(f"{path} — {message}")
    if not advice:
        heavy = [p for p, row in headers.items() if row["fanout"] >= HOT]
        for path in sorted(heavy, key=lambda p: -headers[p]["loc"] * headers[p]["fanout"])[:3]:
            advice.append(f"{path} — Split shared declarations from implementation and include the latter only at use sites.")
    return list(dict.fromkeys(advice))


def analyze_tree(read: Callable[[str], str | None]) -> dict:
    """Analyze a tree addressed by normalized, Arcane-relative POSIX paths."""
    read = cache(read)
    graph = {}
    loc = {}
    unresolved = []
    digest = hashlib.sha256()
    pending = deque(TUS)
    while pending:
        path = pending.popleft()
        if path in graph:
            continue
        source = read(path)
        if source is None:
            raise ValueError(f"missing translation unit {path}")
        digest.update(path.encode() + b"\0" + hashlib.sha256(source.encode()).digest())
        loc[path] = len(source.splitlines())
        children = set()
        for kind, name in directives(source):
            dirs = PACK_INCLUDE_DIRS if path in PACK_ONLY else INCLUDE_DIRS
            if kind == "quoted":
                dirs = (posixpath.dirname(path), *dirs)
            if kind == "unsupported":
                unresolved.append({"source": path, "include": name, "reason": "nonliteral include"})
                continue
            for folder in dirs:
                target = posixpath.normpath(posixpath.join(folder, name))
                if target.startswith(("../", "/")) or target == "..":
                    continue
                if read(target) is not None:
                    children.add(target)
                    break
            else:
                if kind == "quoted" or name.startswith(("models/", "kernels/", "runtime/", "loaders/", "xe2_", "tp_")):
                    unresolved.append({"source": path, "include": name, "reason": "missing local include"})
        graph[path] = sorted(children)
        pending.extend(graph[path])

    tus = {}
    consumers = {p: [] for p in sorted(graph) if p not in TUS}
    violations, known = [], []
    for tu in TUS:
        paths = {tu: [tu]}
        queue = deque([tu])
        while queue:
            parent = queue.popleft()
            for child in graph[parent]:
                reason = boundary(tu, parent, child)
                if reason:
                    issue = {"path": paths[parent] + [child], "reason": reason}
                    action = KNOWN.get((tu, parent, child))
                    if action:
                        known.append({**issue, "action": action})
                    else:
                        violations.append(issue)
                if child not in paths:
                    paths[child] = paths[parent] + [child]
                    queue.append(child)
        headers = sorted(paths.keys() & consumers.keys())
        for path in headers:
            consumers[path].append(tu)
        tus[tu] = {"source_loc": loc[tu], "transitive_loc": sum(loc[p] for p in paths),
                   "headers": headers}

    headers = {path: {"loc": loc[path], "fanout": len(users), "tus": users}
               for path, users in consumers.items()}
    hot = [p for p in headers if headers[p]["fanout"] >= HOT]
    hot.sort(key=lambda p: (-headers[p]["fanout"], -headers[p]["loc"], p))
    return {
        "source_sha256": digest.hexdigest(),
        "unique_loc": sum(loc.values()),
        "total_tu_loc": sum(row["transitive_loc"] for row in tus.values()),
        "tus": tus, "headers": headers, "includes": graph,
        "threshold": HOT, "high_fanout": hot,
        "violations": violations, "known_couplings": known, "unresolved": unresolved,
        "recommendations": recommendations(headers, violations, known),
    }


def analyze(root: Path = DEFAULT_ROOT) -> dict:
    root = Path(root).resolve()
    if (root / "arcane").is_dir():
        root /= "arcane"

    def read(name: str) -> str | None:
        path = root / name
        if path.is_file() and path.resolve().is_relative_to(root):
            return path.read_text(encoding="utf-8")
        return None

    return analyze_tree(read)


def summary(report: dict, show_all: bool = False) -> str:
    lines = [
        f"Arcane static includes ({report['source_sha256'][:12]}) — {len(report['tus'])} TUs, "
        f"{len(report['headers'])} headers, {report['unique_loc']:,} unique physical lines",
        f"{report['total_tu_loc']:,} lines summed across TU closures, counting each file once per TU",
        "Unknown conditionals include both arms. Verify rebuilds with compiler .d files.",
        "\n     LOC  headers  translation unit",
    ]
    for tu, row in report["tus"].items():
        lines.append(f"{row['transitive_loc']:8,}  {len(row['headers']):7}  {tu}")
    hot = report["high_fanout"]
    lines.append(f"\nHigh fan-out (>= {HOT} TUs) — {len(hot)} headers")
    def add_header(path: str) -> None:
        row = report["headers"][path]
        users = ", ".join(Path(p).stem.removesuffix("_tu") for p in row["tus"])
        lines.append(f"{row['fanout']}  {row['loc']:6,} LOC  {path}  [{users}]")

    for path in hot:
        add_header(path)
    if show_all:
        lines.append("\nOther headers")
        for path in report["headers"]:
            if path not in hot:
                add_header(path)
    for key, label in (("violations", "Boundary violations"), ("known_couplings", "Known couplings")):
        lines.append(f"\n{label} ({len(report[key])})")
        for issue in report[key]:
            lines.append(f"  {' -> '.join(issue['path'])}  ({issue['reason']})")
    for issue in report["unresolved"]:
        lines.append(f"  {issue['reason']} in {issue['source']} -> {issue['include']}")
    lines.append("\nRecommended splits")
    lines.extend(f"  - {tip}" for tip in report["recommendations"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Arcane directory or repository root")
    parser.add_argument("--json", action="store_true", help="print the entire graph as JSON")
    parser.add_argument("--all", action="store_true", help="also print headers below the three-TU threshold")
    parser.add_argument("--check", action="store_true", help="exit 1 on unreviewed boundary violations or unresolved includes")
    parser.add_argument("--strict", action="store_true", help="also fail on known couplings (implies --check)")
    parser.add_argument("--max-high-fanout", type=int, metavar="COUNT",
                        help="also fail above this many headers reaching >=3 TUs (implies --check)")
    args = parser.parse_args(argv)
    if args.max_high_fanout is not None and args.max_high_fanout < 0:
        parser.error("--max-high-fanout must be nonnegative")
    try:
        report = analyze(args.root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else summary(report, args.all))
    if args.max_high_fanout is not None and len(report["high_fanout"]) > args.max_high_fanout:
        return 1
    if args.strict and report["known_couplings"]:
        return 1
    check = args.check or args.strict or args.max_high_fanout is not None
    return int(check and bool(report["violations"] or report["unresolved"]))


if __name__ == "__main__":
    raise SystemExit(main())
