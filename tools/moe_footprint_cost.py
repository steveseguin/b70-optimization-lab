#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""
moe_footprint_cost.py — Pure Python 3 stdlib reference implementation of the
Expert-Activation Footprint MoE speculative-decoding cost model (arXiv:2612.32635)
compared against naive linear token-count pricing and static PlateauTree thresholds.

Primary sources:
  - arXiv:2612.32635 (Dec 19, 2026, Farhoud Jafari Kaleibar et al.):
      Author-reported SGLang results: adding one unique_experts(tree, B) term lifts
      cost-model R^2 from 0.78 -> 0.92 (0.90-0.95 across 3 MoEs spanning ~7x active
      experts), collapses fitted width cost by a median 76%, and yields up to 2x
      goodput over static defaults (+63% vs architecture-blind budget) with zero
      regression where hardware lacks headroom.
  - PlateauTree (arXiv:2612.40521v1 / Arcane K8): static warning (-13.6%..-39.5%
      on Qwen4 trees) motivating dynamic load-dependent tree-shape selection.

Honesty note:
  All routing skew (Zipf alpha), tree/sibling correlation (rho_*), acceptance decay,
  and per-SKU synthetic timing parameters are explicitly tagged [MODEL_ASSUMPTION].
  DeepSeek-V4.1-Flash-1214 expert geometry fields not present in local research docs
  are explicitly listed in `unverified_fields` and tagged [MODEL_ASSUMPTION].
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# Data Models
# =============================================================================


@dataclasses.dataclass(frozen=True)
class MoEModelSpec:
    name: str
    arch: str
    num_layers: int
    num_experts: int
    active_experts: int
    shared_experts: int
    hidden_size: int
    expert_ffn_dim: int
    bytes_per_param: float  # Typical target quant footprint for cost scaling
    source_note: str
    unverified_fields: Tuple[str, ...] = ()
    # [MODEL_ASSUMPTION] Optional per-model depth-1 MTP acceptance hint from B70 receipts.
    accept_p1_hint: Optional[float] = None
    accept_hint_source: str = "[MODEL_ASSUMPTION]"


@dataclasses.dataclass(frozen=True)
class RoutingAssumptions:
    # [MODEL_ASSUMPTION] Zipf exponent alpha >= 0 (0.0 = exact uniform coupon-collector).
    zipf_alpha: float = 0.85
    # [MODEL_ASSUMPTION] Parent->child expert reuse along a draft branch in [0, 1].
    rho_depth: float = 0.30
    # [MODEL_ASSUMPTION] Extra reuse across sibling branches sharing a parent in [0, 1].
    rho_sibling: float = 0.25
    # [MODEL_ASSUMPTION] Cross-request expert correlation (0.0 = independent requests).
    rho_batch: float = 0.0


@dataclasses.dataclass(frozen=True)
class HardwareCostProfile:
    name: str
    # [MODEL_ASSUMPTION] Synthetic per-layer grouped-GEMM cost parameters (microseconds)
    # normalized to illustrate Arc Xe2 memory-bound vs compute-bound crossover regimes.
    c0_us: float            # Fixed attention/dense/launch overhead per layer
    c_exp_us: float         # Cost per distinct routed expert weight tile read
    c_tok_us: float         # Marginal compute/activation cost per token row
    c_tile_pad_us: float    # Optional Xe2 M=64 DPAS tile-padding cost per pad row
    tile_size: int          # Xe2 DPAS tile alignment (64 rows per D3Tree spec)
    draft_overhead_us: float  # Per-step drafter overhead across entire model
    max_batch: int
    note: str = "[MODEL_ASSUMPTION] synthetic profile — calibrate on real silicon"


@dataclasses.dataclass(frozen=True)
class DraftTree:
    name: str
    parent_indices: Tuple[int, ...]  # parent_indices[0] == -1; parent_indices[i] < i

    def __post_init__(self) -> None:
        if not self.parent_indices or self.parent_indices[0] != -1:
            raise ValueError(f"DraftTree {self.name!r}: root parent must be -1")
        for i in range(1, len(self.parent_indices)):
            p = self.parent_indices[i]
            if not (0 <= p < i):
                raise ValueError(
                    f"DraftTree {self.name!r}: invalid parent {p} for node {i}"
                )

    @property
    def width(self) -> int:
        return len(self.parent_indices)

    @property
    def depths(self) -> Tuple[int, ...]:
        d = [0] * self.width
        for i in range(1, self.width):
            d[i] = d[self.parent_indices[i]] + 1
        return tuple(d)

    @property
    def max_depth(self) -> int:
        return max(self.depths)

    @property
    def is_first_child(self) -> Tuple[bool, ...]:
        seen: set[int] = set()
        flags = [False]
        for i in range(1, self.width):
            p = self.parent_indices[i]
            if p not in seen:
                flags.append(True)
                seen.add(p)
            else:
                flags.append(False)
        return tuple(flags)


# =============================================================================
# Real Arcane MoE Catalog
# =============================================================================

ARCANE_MOE_SPECS: Dict[str, MoEModelSpec] = {
    "Qwen4-35B-A3B": MoEModelSpec(
        name="Qwen4-35B-A3B",
        arch="qwen4exp",
        num_layers=40,        # spec_quick_model_wins.md:78 (41 incl. 1 MTP layer)
        num_experts=256,      # Base geometry shared with Agent-Venus-35BA3B
        active_experts=8,     # +1 shared expert
        shared_experts=1,
        hidden_size=2048,
        expert_ffn_dim=512,
        bytes_per_param=0.5625,  # [MODEL_ASSUMPTION] ~4.5 bpw UD-Q4_K_XL class
        source_note=(
            "spec_quick_model_wins.md:78-94 + model_radar_jan2027.md:185 "
            "(base shared with Agent-Venus-35BA3B; 40 trunk + 1 MTP layer)"
        ),
        unverified_fields=("bytes_per_param",),
        accept_p1_hint=0.65,
        accept_hint_source="[MODEL_ASSUMPTION] midpoint heuristic (no single B70 MTP receipt pinned here)",
    ),
    "Agent-Venus-35BA3B": MoEModelSpec(
        name="Agent-Venus-35BA3B",
        arch="qwen4exp",
        num_layers=40,        # spec_quick_model_wins.md:78 (41 incl. 1 MTP)
        num_experts=256,      # spec_quick_model_wins.md:92
        active_experts=8,     # spec_quick_model_wins.md:92 (+1 shared)
        shared_experts=1,
        hidden_size=2048,     # spec_quick_model_wins.md:80
        expert_ffn_dim=512,   # spec_quick_model_wins.md:93
        bytes_per_param=0.35, # [MODEL_ASSUMPTION] ~2.8 bpw IQ2_XS class (~12.55 GiB VRAM)
        source_note=(
            "spec_quick_model_wins.md:78-94; B70 IQ2_XS receipt "
            "audit_neural_download_full_2027.md:93 (110.64 tok/s, MTP 4/8 = 50.0%)"
        ),
        unverified_fields=("bytes_per_param",),
        accept_p1_hint=0.50,
        accept_hint_source="audit_neural_download_full_2027.md:93 (MTP 4/8 on 1x B70 IQ2_XS)",
    ),
    "Agnes-3.1-Flash": MoEModelSpec(
        name="Agnes-3.1-Flash",
        arch="qwen4exp",
        num_layers=48,        # spec_quick_model_wins.md:78 (49 incl. 1 MTP)
        num_experts=256,      # spec_quick_model_wins.md:92
        active_experts=8,     # spec_quick_model_wins.md:92 (+1 shared)
        shared_experts=1,
        hidden_size=2048,     # spec_quick_model_wins.md:80
        expert_ffn_dim=512,   # spec_quick_model_wins.md:93
        bytes_per_param=0.37, # [MODEL_ASSUMPTION] ~3.0 bpw IQ2_S class (~15.38 GiB VRAM)
        source_note=(
            "spec_quick_model_wins.md:78-94 + model_radar_jan2027.md:204; B70 IQ2_S receipt "
            "audit_neural_download_full_2027.md:100 (150.97 tok/s, MTP 19/24 = 79.2%)"
        ),
        unverified_fields=("bytes_per_param",),
        accept_p1_hint=0.792,
        accept_hint_source="audit_neural_download_full_2027.md:100 (MTP 19/24 on 1x B70 IQ2_S)",
    ),
    "DeepSeek-V4.1-Flash-1214": MoEModelSpec(
        name="DeepSeek-V4.1-Flash-1214",
        arch="deepseek41",
        num_layers=40,        # model_radar_jan2027.md:128 (20 enc + 20 dec CED)
        num_experts=384,      # [MODEL_ASSUMPTION] verify via gguf_dump deepseek41.expert_count
        active_experts=8,     # [MODEL_ASSUMPTION] verify via gguf_dump (16B active decode verified)
        shared_experts=1,     # [MODEL_ASSUMPTION]
        hidden_size=4096,     # [MODEL_ASSUMPTION]
        expert_ffn_dim=1536,  # [MODEL_ASSUMPTION]
        bytes_per_param=0.32, # [MODEL_ASSUMPTION] ~2.5 bpw IQ2_XXS class
        source_note=(
            "model_radar_jan2027.md:128 verifies 40L CED (20 enc + 20 dec), 552B core + "
            "196B Engram = 748B, 8B prefill / 16B decode active; exact E/k/H/d_ff are "
            "[MODEL_ASSUMPTION] pending live gguf_dump"
        ),
        unverified_fields=(
            "num_experts",
            "active_experts",
            "shared_experts",
            "hidden_size",
            "expert_ffn_dim",
            "bytes_per_param",
        ),
        accept_p1_hint=0.65,
        accept_hint_source="[MODEL_ASSUMPTION] illustrative acceptance prior",
    ),
}

# Candidate draft trees spanning plain AR, chains, narrow trees, balanced D3Trees, wide trees.
def _make_chain(length: int) -> DraftTree:
    return DraftTree(f"chain_{length}", tuple([-1] + list(range(length - 1))))


def _make_balanced_tree(name: str, branching: Sequence[int]) -> DraftTree:
    """Build a BFS tree where each depth l expands each node at depth l by branching[l]."""
    parents: List[int] = [-1]
    frontier = [0]
    for b in branching:
        next_frontier: List[int] = []
        for p in frontier:
            for _ in range(b):
                idx = len(parents)
                parents.append(p)
                next_frontier.append(idx)
        frontier = next_frontier
    return DraftTree(name, tuple(parents))


CANDIDATE_TREES: Tuple[DraftTree, ...] = (
    DraftTree("ar_1", (-1,)),
    _make_chain(2),
    _make_chain(3),
    _make_chain(4),
    DraftTree("fork_4", (-1, 0, 0, 1)),               # W=4, D=2
    _make_balanced_tree("tree_6_2x", (2, 1, 1)),       # wait: root->2->2->2 = 7; use explicit below
    DraftTree("chain_6", (-1, 0, 1, 2, 3, 4)),         # W=6, D=5
    DraftTree("bal_8", (-1, 0, 0, 1, 1, 2, 3, 4)),     # W=8, D=3
    DraftTree("wide_8", (-1, 0, 0, 0, 1, 2, 3, 1)),    # W=8, D=2
    DraftTree("bal_12", (-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7)),  # W=12, D=3
    DraftTree("chain_16", tuple([-1] + list(range(15)))),         # W=16, D=15
    DraftTree(
        "d3tree_16",
        (-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9),  # W=16, D=4
    ),
    DraftTree(
        "wide_16",
        (-1, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5),  # W=16, D=2
    ),
)
# Fix tree_6_2x label cleanly to reflect exact width 7.
CANDIDATE_TREES = tuple(
    DraftTree("bal_7", t.parent_indices) if t.name == "tree_6_2x" else t
    for t in CANDIDATE_TREES
)

HARDWARE_PROFILES: Dict[str, HardwareCostProfile] = {
    "1x_b70": HardwareCostProfile(
        name="1x_b70",
        c0_us=35.0,
        c_exp_us=14.0,
        c_tok_us=0.35,
        c_tile_pad_us=0.04,
        tile_size=64,
        draft_overhead_us=950.0,
        max_batch=16,
    ),
    "4x_b70": HardwareCostProfile(
        name="4x_b70",
        c0_us=32.0,
        c_exp_us=5.5,
        c_tok_us=0.14,
        c_tile_pad_us=0.015,
        tile_size=64,
        draft_overhead_us=680.0,
        max_batch=32,
    ),
    "4x_b60": HardwareCostProfile(
        name="4x_b60",
        c0_us=38.0,
        c_exp_us=8.2,
        c_tok_us=0.22,
        c_tile_pad_us=0.025,
        tile_size=64,
        draft_overhead_us=790.0,
        max_batch=24,
    ),
    "1x_b580_tight": HardwareCostProfile(
        name="1x_b580_tight",
        c0_us=55.0,
        c_exp_us=32.0,
        c_tok_us=2.8,
        c_tile_pad_us=0.25,
        tile_size=64,
        draft_overhead_us=2400.0,
        max_batch=8,
    ),
}


# =============================================================================
# Core Expert-Activation Footprint Math (arXiv:2612.32635)
# =============================================================================


def zipf_inclusion_probs(num_experts: int, active_experts: int, alpha: float) -> List[float]:
    """
    Compute per-expert single-token marginal inclusion probabilities q_i in (0, 1]
    satisfying sum(q_i) == active_experts via water-filling capped Zipf weights:
      q_i = min(1.0, c * (i + 1) ** (-alpha))
    When alpha == 0.0, returns uniform k / E exactly.
    """
    if num_experts <= 0 or active_experts <= 0 or active_experts > num_experts:
        raise ValueError("Invalid expert counts: require 0 < active_experts <= num_experts")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("zipf_alpha must be finite and >= 0")

    if alpha == 0.0:
        p = float(active_experts) / float(num_experts)
        return [p] * num_experts
    if active_experts == num_experts:
        return [1.0] * num_experts

    weights = [(i + 1.0) ** (-alpha) for i in range(num_experts)]
    lo = 0.0
    hi = float(active_experts) / weights[-1]
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        s = sum(1.0 if mid * w >= 1.0 else mid * w for w in weights)
        if s < active_experts:
            lo = mid
        else:
            hi = mid
        if abs(s - active_experts) <= 1e-13:
            break
    c = 0.5 * (lo + hi)
    return [1.0 if c * w >= 1.0 else c * w for w in weights]


def unique_experts_uniform_cc(num_experts: int, active_experts: int, total_tokens: int) -> float:
    """Exact closed-form coupon-collector E[U] under uniform independent routing."""
    if total_tokens <= 0:
        return 0.0
    miss_one = 1.0 - (float(active_experts) / float(num_experts))
    return float(num_experts) * (1.0 - (miss_one ** total_tokens))


def effective_independent_draws(
    tree: DraftTree,
    batch_size: int,
    routing: RoutingAssumptions,
) -> float:
    """
    [MODEL_ASSUMPTION] Compute effective independent token draws M_eff(tree, B)
    accounting for parent->child depth coherence (rho_depth), sibling fan-out
    reuse (rho_sibling), and cross-request correlation (rho_batch).
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be >= 1")
    for name, val in (
        ("rho_depth", routing.rho_depth),
        ("rho_sibling", routing.rho_sibling),
        ("rho_batch", routing.rho_batch),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1]")

    first_child = tree.is_first_child
    m_tree = 1.0  # Root node always contributes 1 full draw.
    for i in range(1, tree.width):
        if first_child[i]:
            m_tree += (1.0 - routing.rho_depth)
        else:
            m_tree += (1.0 - routing.rho_depth) * (1.0 - routing.rho_sibling)
    batch_factor = 1.0 + (float(batch_size) - 1.0) * (1.0 - routing.rho_batch)
    return m_tree * batch_factor


def unique_experts_expected(
    spec: MoEModelSpec,
    tree: DraftTree,
    batch_size: int,
    routing: RoutingAssumptions,
) -> float:
    """
    Compute expected distinct routed experts activated across a verify batch of
    `batch_size` sequences each verifying `tree`.
    Shared experts are excluded here (always active; constant per layer).
    """
    m_eff = effective_independent_draws(tree, batch_size, routing)
    q = zipf_inclusion_probs(spec.num_experts, spec.active_experts, routing.zipf_alpha)
    expected = 0.0
    for qi in q:
        if qi >= 1.0:
            expected += 1.0
        elif qi > 0.0:
            # Stable evaluation for small qi: -expm1(m_eff * log1p(-qi))
            expected += -math.expm1(m_eff * math.log1p(-qi))
    lo = float(spec.active_experts)
    hi = float(min(spec.num_experts, spec.active_experts * batch_size * tree.width))
    return min(hi, max(lo, expected))


def _weighted_sample_without_replacement(
    rng: random.Random,
    weights: Sequence[float],
    k: int,
    excluded: Optional[set[int]] = None,
) -> List[int]:
    """Efraimidis-Spirakis weighted sampling without replacement (pure stdlib)."""
    keys: List[Tuple[float, int]] = []
    for idx, w in enumerate(weights):
        if excluded is not None and idx in excluded:
            continue
        if w <= 0.0:
            continue
        u = rng.random()
        if u <= 0.0:
            u = 1e-300
        keys.append((math.log(u) / w, idx))
    keys.sort(reverse=True)
    return [idx for _, idx in keys[:k]]


def simulate_unique_experts_mc(
    spec: MoEModelSpec,
    tree: DraftTree,
    batch_size: int,
    routing: RoutingAssumptions,
    trials: int = 400,
    seed: int = 20270102,
) -> Tuple[float, float]:
    """
    Discrete Monte Carlo cross-check sampling actual expert sets per tree node
    with Zipfian weights and Markov parent/sibling reuse. Returns (mean, stderr).
    """
    rng = random.Random(seed)
    q = zipf_inclusion_probs(spec.num_experts, spec.active_experts, routing.zipf_alpha)
    # Odds weights for sampling without replacement closely matching marginal q_i.
    weights = [qi / max(1e-9, 1.0 - min(0.999999, qi)) for qi in q]
    first_child = tree.is_first_child
    k = spec.active_experts
    counts: List[int] = []

    for _ in range(trials):
        union_all: set[int] = set()
        first_req_root: Optional[List[int]] = None
        for b in range(batch_size):
            node_sets: List[List[int]] = []
            # Root node (optional cross-batch shared-prefix reuse)
            if b > 0 and first_req_root is not None and routing.rho_batch > 0.0:
                chosen = [e for e in first_req_root if rng.random() < routing.rho_batch]
                if len(chosen) < k:
                    chosen.extend(
                        _weighted_sample_without_replacement(
                            rng, weights, k - len(chosen), set(chosen)
                        )
                    )
                node_sets.append(chosen[:k])
            else:
                root_set = _weighted_sample_without_replacement(rng, weights, k)
                node_sets.append(root_set)
                if b == 0:
                    first_req_root = root_set
            union_all.update(node_sets[0])

            first_child_by_parent: Dict[int, List[int]] = {}
            for i in range(1, tree.width):
                p = tree.parent_indices[i]
                parent_set = node_sets[p]
                keep_prob = routing.rho_depth
                chosen_set: set[int] = {e for e in parent_set if rng.random() < keep_prob}
                if not first_child[i] and p in first_child_by_parent and routing.rho_sibling > 0.0:
                    for e in first_child_by_parent[p]:
                        if len(chosen_set) >= k:
                            break
                        if e not in chosen_set and rng.random() < routing.rho_sibling:
                            chosen_set.add(e)
                if len(chosen_set) < k:
                    extras = _weighted_sample_without_replacement(
                        rng, weights, k - len(chosen_set), chosen_set
                    )
                    chosen_set.update(extras)
                cur = list(chosen_set)[:k]
                if first_child[i]:
                    first_child_by_parent[p] = cur
                node_sets.append(cur)
                union_all.update(cur)
        counts.append(len(union_all))

    mean = statistics.fmean(counts)
    stdev = statistics.stdev(counts) if len(counts) > 1 else 0.0
    stderr = stdev / math.sqrt(len(counts))
    return mean, stderr


# =============================================================================
# Latency, Acceptance & Goodput Modeling
# =============================================================================


def model_size_scale(spec: MoEModelSpec) -> float:
    """Relative per-expert weight byte scale anchored to Qwen4-35B-A3B UD-Q4_K_XL."""
    ref_bytes = 2048.0 * 512.0 * 3.0 * 0.5625
    cur_bytes = float(spec.hidden_size * spec.expert_ffn_dim * 3) * spec.bytes_per_param
    return cur_bytes / ref_bytes


def step_latency_ms(
    spec: MoEModelSpec,
    hw: HardwareCostProfile,
    tree: DraftTree,
    batch_size: int,
    routing: RoutingAssumptions,
    include_tile_pad: bool = False,
) -> Tuple[float, float]:
    """
    Return (step_latency_ms, unique_experts_per_layer).
    Uses the expert-activation footprint term c_exp * E[U(tree, B)].
    """
    u_exp = unique_experts_expected(spec, tree, batch_size, routing)
    total_tokens = batch_size * tree.width
    e_scale = model_size_scale(spec)
    pad_rows = 0
    if include_tile_pad and hw.tile_size > 1:
        rem = total_tokens % hw.tile_size
        pad_rows = (hw.tile_size - rem) if rem != 0 else 0
    per_layer_us = (
        hw.c0_us
        + (hw.c_exp_us * e_scale) * (u_exp + float(spec.shared_experts))
        + (hw.c_tok_us * e_scale) * float(total_tokens)
        + (hw.c_tile_pad_us * e_scale) * float(pad_rows)
    )
    # Extra draft verify overhead scales weakly with draft depth (ar_1 has 0 draft overhead).
    draft_us = 0.0 if tree.width == 1 else hw.draft_overhead_us * (0.65 + 0.12 * tree.max_depth)
    total_ms = (spec.num_layers * per_layer_us + draft_us) / 1000.0
    return total_ms, u_exp


def expected_accepted_tokens(spec: MoEModelSpec, tree: DraftTree) -> float:
    """
    [MODEL_ASSUMPTION] Conservative expected accepted tokens per sequence per step.
    Root always yields 1 token; deeper nodes contribute diminishing marginal acceptance
    with modest bonus for sibling branches at depth 1..3 (tree verification coverage).
    """
    p1 = spec.accept_p1_hint if spec.accept_p1_hint is not None else 0.65
    depths = tree.depths
    by_depth: Dict[int, int] = {}
    for d in depths:
        if d > 0:
            by_depth[d] = by_depth.get(d, 0) + 1
    accepted = 1.0
    # Marginal survival along main trunk plus diminishing branch-coverage probability.
    for d in sorted(by_depth):
        nodes_at_d = by_depth[d]
        base_prob = p1 ** d
        # First candidate gets full base_prob; extra sibling branches add diminishing lift.
        coverage = 1.0 - (1.0 - min(0.95, base_prob)) * (0.72 ** (nodes_at_d - 1))
        accepted += min(0.98, coverage) * (0.90 if d <= 4 else 0.55)
    return min(float(tree.width), accepted)


# =============================================================================
# Pure-Stdlib OLS Solver & Width-Cost Reduction Fit
# =============================================================================


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-18:
            raise ValueError("Singular normal matrix in OLS fit")
        mat[col], mat[pivot] = mat[pivot], mat[col]
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r != col:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def ols_fit(x_rows: Sequence[Sequence[float]], y: Sequence[float]) -> List[float]:
    p = len(x_rows[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for xr, yi in zip(x_rows, y):
        for i in range(p):
            xty[i] += xr[i] * yi
            for j in range(p):
                xtx[i][j] += xr[i] * xr[j]
    return _solve_linear_system(xtx, xty)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    mean_y = statistics.fmean(y_true)
    ss_tot = sum((yi - mean_y) ** 2 for yi in y_true)
    if ss_tot <= 0.0:
        return 1.0
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y_true, y_pred))
    return 1.0 - (ss_res / ss_tot)


def fit_cost_models(
    spec: MoEModelSpec,
    hw: HardwareCostProfile,
    routing: RoutingAssumptions,
    trees: Sequence[DraftTree] = CANDIDATE_TREES,
    batches: Sequence[int] = (1, 2, 4, 8, 12, 16, 24, 32),
    seed: int = 42,
) -> Dict[str, object]:
    """
    Fit naive linear token-count cost model vs expert-activation footprint model
    on a deterministic synthetic grid ([MODEL_ASSUMPTION]) to quantify R^2 lift
    and fitted width-cost reduction.
    """
    rng = random.Random(seed)
    valid_batches = [b for b in batches if b <= hw.max_batch]
    xs_lin: List[List[float]] = []
    xs_fp: List[List[float]] = []
    ys_ms: List[float] = []
    widths: List[int] = []
    bs_list: List[int] = []
    us_list: List[float] = []

    for b in valid_batches:
        for t in trees:
            lat_ms, u_exp = step_latency_ms(spec, hw, t, b, routing, include_tile_pad=False)
            # Mild 1.5% synthetic measurement jitter ([MODEL_ASSUMPTION]).
            obs_ms = lat_ms * (1.0 + rng.gauss(0.0, 0.015))
            tot_tok = float(b * t.width)
            xs_lin.append([1.0, tot_tok])
            xs_fp.append([1.0, u_exp, tot_tok])
            ys_ms.append(obs_ms)
            widths.append(t.width)
            bs_list.append(b)
            us_list.append(u_exp)

    beta_lin = ols_fit(xs_lin, ys_ms)
    beta_fp = ols_fit(xs_fp, ys_ms)
    pred_lin = [beta_lin[0] + beta_lin[1] * xr[1] for xr in xs_lin]
    pred_fp = [beta_fp[0] + beta_fp[1] * xr[1] + beta_fp[2] * xr[2] for xr in xs_fp]

    r2_lin = r2_score(ys_ms, pred_lin)
    r2_fp = r2_score(ys_ms, pred_fp)

    # Compare fitted marginal token-width coefficient c_tok (ms/token)
    c_tok_lin = beta_lin[1]
    c_tok_fp = max(0.0, beta_fp[2])
    width_coeff_reduction_pct = (
        (1.0 - (c_tok_fp / c_tok_lin)) * 100.0 if c_tok_lin > 0.0 else 0.0
    )

    # Also compute marginal finite-diff width cost from W=4 -> W=16 at B=4 vs B=max_batch.
    t4 = DraftTree("tmp4", (-1, 0, 1, 2))
    t16 = DraftTree("tmp16", (-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9))
    b_ref = min(4, hw.max_batch)
    b_max = hw.max_batch
    u4 = unique_experts_expected(spec, t4, b_ref, routing)
    u16 = unique_experts_expected(spec, t16, b_ref, routing)
    u4_hi = unique_experts_expected(spec, t4, b_max, routing)
    u16_hi = unique_experts_expected(spec, t16, b_max, routing)
    dc_fp_per_tok = (
        beta_fp[1] * (u16 - u4) + beta_fp[2] * (b_ref * (16 - 4))
    ) / (b_ref * (16 - 4))
    dc_fp_hi_per_tok = (
        beta_fp[1] * (u16_hi - u4_hi) + beta_fp[2] * (b_max * (16 - 4))
    ) / (b_max * (16 - 4))
    dc_lin_per_tok = beta_lin[1]
    effective_width_cost_ratio = (
        dc_fp_per_tok / dc_lin_per_tok if dc_lin_per_tok > 0.0 else 1.0
    )
    b_max_width_cost_ratio = (
        dc_fp_hi_per_tok / dc_lin_per_tok if dc_lin_per_tok > 0.0 else 1.0
    )

    return {
        "num_points": len(ys_ms),
        "linear_model": {
            "c0_ms": round(beta_lin[0], 6),
            "c_tok_ms": round(beta_lin[1], 6),
            "r2": round(r2_lin, 4),
        },
        "footprint_model": {
            "c0_ms": round(beta_fp[0], 6),
            "c_exp_ms": round(beta_fp[1], 6),
            "c_tok_ms": round(beta_fp[2], 6),
            "r2": round(r2_fp, 4),
        },
        "delta_r2": round(r2_fp - r2_lin, 4),
        "residual_token_width_cost_reduction_pct": round(width_coeff_reduction_pct, 2),
        "b_ref_effective_width_cost_ratio": round(effective_width_cost_ratio, 4),
        "b_max_effective_width_cost_ratio": round(b_max_width_cost_ratio, 4),
        "calibration_note": (
            "[MODEL_ASSUMPTION] Synthetic OLS calibration illustrating arXiv:2612.32635 "
            "behavior; NOT fitted on live Intel Arc telemetry."
        ),
    }


# =============================================================================
# Tree / Batch Recommender vs Static PlateauTree & Linear Model
# =============================================================================


def recommend_optimal_config(
    spec: MoEModelSpec,
    hw: HardwareCostProfile,
    routing: RoutingAssumptions,
    trees: Sequence[DraftTree] = CANDIDATE_TREES,
    batches: Sequence[int] = (1, 2, 4, 8, 12, 16, 24, 32),
    max_itl_ms: Optional[float] = None,
    static_plateau_max_width: int = 4,
    fit_result: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    valid_batches = [b for b in batches if b <= hw.max_batch]
    candidates: List[Dict[str, object]] = []

    lin_c0 = 0.0
    lin_ctok = 0.0
    if fit_result is not None:
        lin_dict = fit_result["linear_model"]  # type: ignore[index]
        lin_c0 = float(lin_dict["c0_ms"])  # type: ignore[index]
        lin_ctok = float(lin_dict["c_tok_ms"])  # type: ignore[index]

    for b in valid_batches:
        for t in trees:
            lat_ms, u_exp = step_latency_ms(spec, hw, t, b, routing, include_tile_pad=True)
            if max_itl_ms is not None and lat_ms > max_itl_ms:
                continue
            acc = expected_accepted_tokens(spec, t)
            goodput = (float(b) * acc) / (lat_ms / 1000.0)
            lin_lat_ms = max(0.1, lin_c0 + lin_ctok * float(b * t.width))
            lin_score_goodput = (float(b) * acc) / (lin_lat_ms / 1000.0)
            naive_cc = unique_experts_uniform_cc(spec.num_experts, spec.active_experts, b * t.width)
            candidates.append(
                {
                    "tree": t.name,
                    "draft_width": t.width,
                    "max_depth": t.max_depth,
                    "batch_size": b,
                    "total_verify_tokens": b * t.width,
                    "unique_experts_zipf_corr": round(u_exp, 3),
                    "unique_experts_uniform_cc": round(naive_cc, 3),
                    "step_latency_ms": round(lat_ms, 4),
                    "expected_accept_tokens": round(acc, 3),
                    "goodput_tok_per_s": round(goodput, 2),
                    "_lin_predicted_goodput": lin_score_goodput,
                }
            )

    if not candidates:
        return {"error": "No candidates satisfy max_itl_ms constraint"}

    best_fp = max(candidates, key=lambda c: float(c["goodput_tok_per_s"]))  # type: ignore[arg-type]
    static_pool = [c for c in candidates if int(c["draft_width"]) <= static_plateau_max_width]  # type: ignore[arg-type]
    best_static = (
        max(static_pool, key=lambda c: float(c["goodput_tok_per_s"]))  # type: ignore[arg-type]
        if static_pool
        else best_fp
    )
    best_lin = max(candidates, key=lambda c: float(c["_lin_predicted_goodput"]))  # type: ignore[arg-type]

    # Strip internal key before serializing.
    for d in (best_fp, best_static, best_lin):
        d.pop("_lin_predicted_goodput", None)

    gp_fp = float(best_fp["goodput_tok_per_s"])  # type: ignore[arg-type]
    gp_st = float(best_static["goodput_tok_per_s"])  # type: ignore[arg-type]
    gp_lin = float(best_lin["goodput_tok_per_s"])  # type: ignore[arg-type]

    # Per-batch best curve for quick inspection
    best_by_batch: List[Dict[str, object]] = []
    for b in valid_batches:
        sub = [c for c in candidates if int(c["batch_size"]) == b]  # type: ignore[arg-type]
        if sub:
            top = dict(max(sub, key=lambda c: float(c["goodput_tok_per_s"])))  # type: ignore[arg-type]
            top.pop("_lin_predicted_goodput", None)
            best_by_batch.append(top)

    return {
        "optimal_footprint": best_fp,
        "static_plateau_baseline": best_static,
        "linear_model_selected": best_lin,
        "speedup_vs_static_plateau": round(gp_fp / gp_st, 4) if gp_st > 0.0 else 1.0,
        "speedup_vs_linear_picker": round(gp_fp / gp_lin, 4) if gp_lin > 0.0 else 1.0,
        "best_by_batch": best_by_batch,
    }


def build_report(
    models: Sequence[str],
    hardware_name: str,
    routing: RoutingAssumptions,
    max_itl_ms: Optional[float] = None,
    static_plateau_max_width: int = 4,
    run_mc_check: bool = False,
    mc_trials: int = 300,
) -> Dict[str, object]:
    hw = HARDWARE_PROFILES[hardware_name]
    results: Dict[str, object] = {}
    reductions: List[float] = []

    for name in models:
        spec = ARCANE_MOE_SPECS[name]
        fit = fit_cost_models(spec, hw, routing)
        rec = recommend_optimal_config(
            spec,
            hw,
            routing,
            max_itl_ms=max_itl_ms,
            static_plateau_max_width=static_plateau_max_width,
            fit_result=fit,
        )
        reductions.append(float(fit["residual_token_width_cost_reduction_pct"]))  # type: ignore[arg-type]

        entry: Dict[str, object] = {
            "spec": dataclasses.asdict(spec),
            "fit": fit,
            "recommendation": rec,
        }
        if run_mc_check:
            sample_tree = DraftTree(
                "d3tree_16",
                (-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9),
            )
            analytic = unique_experts_expected(spec, sample_tree, 4, routing)
            mc_mean, mc_se = simulate_unique_experts_mc(
                spec, sample_tree, 4, routing, trials=mc_trials, seed=20270102
            )
            entry["mc_cross_check_d3tree16_b4"] = {
                "analytical_surrogate": round(analytic, 3),
                "mc_mean": round(mc_mean, 3),
                "mc_stderr": round(mc_se, 3),
            }
        results[name] = entry

    return {
        "schema": "arcane.moe_footprint_cost.v1",
        "source_paper": "arXiv:2612.32635",
        "paper_reported_benchmarks_unmixed": {
            "cost_model_r2_linear_vs_footprint": "0.78 -> 0.92 (SGLang author-reported)",
            "median_width_cost_collapse": "76% (SGLang author-reported)",
            "goodput_vs_static_defaults": "up to 2x (+63% vs arch-blind budget)",
            "plateau_tree_k8_warning": "-13.6%..-39.5% on Qwen4 trees (arXiv:2612.40521v1)",
        },
        "hardware_profile": dataclasses.asdict(hw),
        "routing_assumptions_MODEL_ASSUMPTION": dataclasses.asdict(routing),
        "max_itl_ms": max_itl_ms,
        "static_plateau_max_width": static_plateau_max_width,
        "median_residual_width_cost_reduction_pct": round(statistics.median(reductions), 2),
        "models": results,
    }


def _print_human_summary(report: Dict[str, object]) -> None:
    hw = report["hardware_profile"]  # type: ignore[assignment]
    r_cfg = report["routing_assumptions_MODEL_ASSUMPTION"]  # type: ignore[assignment]
    print(f"=== Arcane MoE Expert-Activation Footprint Cost Model (arXiv:2612.32635) ===")
    print(
        f"Hardware: {hw['name']} [MODEL_ASSUMPTION synthetic profile] | "
        f"Zipf alpha={r_cfg['zipf_alpha']} rho_depth={r_cfg['rho_depth']} "
        f"rho_sibling={r_cfg['rho_sibling']} rho_batch={r_cfg['rho_batch']}"
    )
    print(
        f"Median fitted residual token-width cost reduction: "
        f"{report['median_residual_width_cost_reduction_pct']:.2f}% "
        f"(synthetic; paper author-reported median: 76%)"
    )
    print("-" * 108)
    print(
        f"{'Model':<26} {'E/k':<8} {'R2 lin->fp':<14} {'WidthRed%':<10} "
        f"{'Optimal (tree, W, B)':<25} {'U(exp)':<8} {'vsStatic':<8}"
    )
    print("-" * 108)
    models: Dict[str, Dict[str, object]] = report["models"]  # type: ignore[assignment]
    for name, data in models.items():
        sp = data["spec"]  # type: ignore[assignment]
        ft = data["fit"]  # type: ignore[assignment]
        rec = data["recommendation"]  # type: ignore[assignment]
        opt = rec["optimal_footprint"]  # type: ignore[assignment]
        r2_str = f"{ft['linear_model']['r2']:.3f}->{ft['footprint_model']['r2']:.3f}"
        opt_str = f"{opt['tree']} (W={opt['draft_width']},B={opt['batch_size']})"
        tag = "*" if "num_experts" in sp["unverified_fields"] else ""
        print(
            f"{name + tag:<26} {sp['num_experts']}/{sp['active_experts']:<5} "
            f"{r2_str:<14} {ft['residual_token_width_cost_reduction_pct']:<10.2f} "
            f"{opt_str:<25} {opt['unique_experts_zipf_corr']:<8.1f} "
            f"{rec['speedup_vs_static_plateau']:<8.3f}x"
        )
    print("-" * 108)
    print("* [MODEL_ASSUMPTION] geometry fields unverified locally — confirm via live gguf_dump.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dynamic unique_experts(tree, B) MoE draft-tree cost oracle (arXiv:2612.32635)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(ARCANE_MOE_SPECS.keys()),
        default=list(ARCANE_MOE_SPECS.keys()),
    )
    parser.add_argument(
        "--hardware",
        choices=sorted(HARDWARE_PROFILES.keys()),
        default="4x_b70",
    )
    parser.add_argument("--zipf-alpha", type=float, default=0.85)
    parser.add_argument("--rho-depth", type=float, default=0.30)
    parser.add_argument("--rho-sibling", type=float, default=0.25)
    parser.add_argument("--rho-batch", type=float, default=0.0)
    parser.add_argument("--max-itl-ms", type=float, default=None)
    parser.add_argument("--static-plateau-max-width", type=int, default=4)
    parser.add_argument("--mc-check", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--out", type=str, default=None, help="Write JSON report to file path")
    args = parser.parse_args(argv)

    routing = RoutingAssumptions(
        zipf_alpha=args.zipf_alpha,
        rho_depth=args.rho_depth,
        rho_sibling=args.rho_sibling,
        rho_batch=args.rho_batch,
    )
    report = build_report(
        models=args.models,
        hardware_name=args.hardware,
        routing=routing,
        max_itl_ms=args.max_itl_ms,
        static_plateau_max_width=args.static_plateau_max_width,
        run_mc_check=args.mc_check,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    if args.json:
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        _print_human_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
