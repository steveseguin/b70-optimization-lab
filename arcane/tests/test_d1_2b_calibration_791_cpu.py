#!/usr/bin/env python3
"""Offline CPU calibration, set-mask, and fail-closed routing oracle for #791 (LiquidAI d1-2B).

Strictly offline (zero weight downloads, zero network, zero time.sleep). Covers:
  1. Single-layer `d1_attention="set"` global visibility mask (`[state][q_1]..[q_N]` for
     N in {1, 2, 3, 16}, padding & overflow guards) AND explicit 2-layer `q_1 -> state -> q_2`
     indirect-coupling witness (per #791 auditor note: never conflate multi-layer packed
     sensitivity with independent-request isolation!).
  2. Single-pass raw answer-code logit softmax, temperature scaling (T = 1.33739845 pinned
     d1-2B default), option-order permutation invariance, and piecewise-linear isotonic
     calibration monotonicity & fail-closed validation.
  3. Exact Expected Calibration Error (ECE) & Brier score verification.
  4. Confidence thresholding & fail-closed abstention/escalation routing (accept vs escalate
     on near-ties / low confidence; reject NaN/Inf, missing calibration, unsupported types,
     or silent causal `/v1/chat/completions` fallback).
  5. Independent-request isolation (`no_batching=True` for `d1`) & static repo anchors
     confirming current LFM3 reuse surface and non-promotion in `cli/b70_cli/catalog.py`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
D1_DEFAULT_TEMPERATURE = 1.33739845
D1_MAX_POSITIONS = 128_000
D1_MAX_SET_QUESTIONS = 128
D1_SUPPORTED_PHASE1_QUESTION_TYPES = frozenset({"yes_no", "single_choice"})


class D1ContractError(ValueError):
    """Fail-closed contract violation for d1-2B single-pass decision routing."""


# ---------------------------------------------------------------------------
# 1. Exact `d1_attention="set"` Global Visibility Mask & Packing Contract
# ---------------------------------------------------------------------------


def build_d1_set_global_mask(
    state_len: int,
    question_lens: Sequence[int],
    *,
    pad_len: int = 0,
    max_positions: int = D1_MAX_POSITIONS,
    max_questions: int = D1_MAX_SET_QUESTIONS,
) -> list[list[int]]:
    """Build exact single-layer bidirectional `d1_attention='set'` visibility mask.

    Layout: `[state (state_len)][q_1 (q_len_1)]...[q_N (q_len_N)][pad (pad_len)]`.
    Global layer visibility:
      - Every state token attends bidirectionally to ALL state tokens AND ALL non-pad questions.
      - Every question token in `q_k` attends bidirectionally to ALL state tokens AND its own
        question `q_k`, NEVER directly to any other question `q_j` (`j != k`).
      - Padding tokens are strictly masked (0 as both query and key).
    """
    if not isinstance(state_len, int) or isinstance(state_len, bool) or state_len <= 0:
        raise D1ContractError(f"state_len must be a positive int, got {state_len!r}")
    if not isinstance(pad_len, int) or isinstance(pad_len, bool) or pad_len < 0:
        raise D1ContractError(f"pad_len must be a non-negative int, got {pad_len!r}")
    if not question_lens:
        raise D1ContractError("At least one question is required")
    if len(question_lens) > max_questions:
        raise D1ContractError(
            f"Question count {len(question_lens)} exceeds max_questions={max_questions}"
        )
    for idx, qlen in enumerate(question_lens):
        if not isinstance(qlen, int) or isinstance(qlen, bool) or qlen <= 0:
            raise D1ContractError(f"question_lens[{idx}] must be positive int, got {qlen!r}")

    total_active = state_len + sum(question_lens)
    total = total_active + pad_len
    if total > max_positions:
        raise D1ContractError(
            f"Packed sequence length {total} exceeds max_positions={max_positions}"
        )

    # Compute exact [start, end) spans for state and each question
    spans: list[tuple[int, int]] = []
    pos = state_len
    for qlen in question_lens:
        spans.append((pos, pos + qlen))
        pos += qlen

    mask = [[0] * total for _ in range(total)]
    # State rows: attend to entire active prefix [0, total_active)
    for r in range(state_len):
        for c in range(total_active):
            mask[r][c] = 1
    # Question rows: attend to state [0, state_len) + self span [s, e)
    for s, e in spans:
        for r in range(s, e):
            for c in range(state_len):
                mask[r][c] = 1
            for c in range(s, e):
                mask[r][c] = 1
    return mask


def two_hop_reachability(mask: Sequence[Sequence[int]]) -> list[list[bool]]:
    """Compute 2-layer attention reachability (M @ M > 0) for multi-layer coupling audit."""
    n = len(mask)
    reach = [[False] * n for _ in range(n)]
    for i in range(n):
        row_i = mask[i]
        for k in range(n):
            if row_i[k]:
                row_k = mask[k]
                for j in range(n):
                    if row_k[j]:
                        reach[i][j] = True
    return reach


# ---------------------------------------------------------------------------
# 2. Single-Pass Logit Softmax, Temperature Scaling & Isotonic Calibration
# ---------------------------------------------------------------------------


def calibrated_softmax(
    logits: Sequence[float],
    *,
    temperature: float = D1_DEFAULT_TEMPERATURE,
) -> list[float]:
    """Numerically stable temperature-scaled softmax over discrete answer-code logits."""
    if not logits or len(logits) < 2:
        raise D1ContractError("Single-pass decision requires at least 2 answer-code logits")
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise D1ContractError(f"temperature must be finite and > 0, got {temperature!r}")

    scaled: list[float] = []
    for idx, z in enumerate(logits):
        if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z):
            raise D1ContractError(f"Non-finite logit at index {idx}: {z!r}")
        scaled.append(float(z) / float(temperature))

    max_s = max(scaled)
    exps = [math.exp(s - max_s) for s in scaled]
    denom = sum(exps)
    if not math.isfinite(denom) or denom <= 0.0:
        raise D1ContractError("Softmax normalization failed (non-finite or zero denominator)")
    return [e / denom for e in exps]


def apply_isotonic_table(
    raw_prob: float,
    table: Sequence[tuple[float, float]],
) -> float:
    """Apply piecewise-linear monotonic isotonic calibration table (fail-closed on bad tables)."""
    if not isinstance(raw_prob, (int, float)) or isinstance(raw_prob, bool) or not math.isfinite(raw_prob):
        raise D1ContractError(f"raw_prob must be finite, got {raw_prob!r}")
    if raw_prob < 0.0 or raw_prob > 1.0:
        raise D1ContractError(f"raw_prob must be in [0, 1], got {raw_prob!r}")
    if not table or len(table) < 2:
        raise D1ContractError("Isotonic calibration table must contain at least 2 (x, y) knots")

    prev_x = -1.0
    prev_y = -1.0
    pts: list[tuple[float, float]] = []
    for idx, pair in enumerate(table):
        if len(pair) != 2:
            raise D1ContractError(f"Invalid isotonic knot at index {idx}: {pair!r}")
        x, y = float(pair[0]), float(pair[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise D1ContractError(f"Non-finite isotonic knot at index {idx}: {pair!r}")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise D1ContractError(f"Isotonic knot out of [0, 1] at index {idx}: {pair!r}")
        if x <= prev_x:
            raise D1ContractError(f"Isotonic knot x must be strictly increasing at index {idx}")
        if y < prev_y:
            raise D1ContractError(f"Isotonic knot y must be non-decreasing at index {idx}")
        prev_x, prev_y = x, y
        pts.append((x, y))

    if raw_prob <= pts[0][0]:
        return pts[0][1]
    if raw_prob >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= raw_prob <= x1:
            t = (raw_prob - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def compute_ece_and_brier(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute binary Expected Calibration Error (ECE) and Brier score."""
    if len(probs) != len(labels) or not probs:
        raise D1ContractError("probs and labels must be equal-length non-empty sequences")
    if n_bins <= 0:
        raise D1ContractError("n_bins must be positive")

    n = len(probs)
    brier_sum = 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise D1ContractError(f"Probability out of [0, 1]: {p!r}")
        if y not in (0, 1):
            raise D1ContractError(f"Binary label must be 0 or 1, got {y!r}")
        brier_sum += (p - float(y)) ** 2
        b_idx = min(n_bins - 1, int(p * n_bins))
        bins[b_idx].append((p, y))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return ece, brier_sum / n


# ---------------------------------------------------------------------------
# 3. Single-Pass Decision Router & Fail-Closed Escalation Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class D1CalibrationConfig:
    temperature: float = D1_DEFAULT_TEMPERATURE
    isotonic_table: tuple[tuple[float, float], ...] | None = None
    accept_threshold: float = 0.75
    min_margin: float = 0.15


def route_single_pass_decision(
    *,
    endpoint: str,
    question_type: str,
    option_labels: Sequence[str],
    answer_code_ids: Sequence[int],
    raw_logits: Sequence[float],
    calibration: D1CalibrationConfig | None,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Evaluate a single-pass d1-2B decision with strict fail-closed guards."""
    # 1. Zero silent causal fallback: d1 MUST run on /v1/system_one, NEVER /v1/chat/completions!
    if endpoint != "/v1/system_one":
        raise D1ContractError(
            f"d1-2B refuses causal endpoint {endpoint!r}; only '/v1/system_one' is permitted"
        )
    # 2. Enforce no_batching=True (matching llama.cpp d05706b4 is_lfm3_d1())
    if batch_size != 1:
        raise D1ContractError(
            f"d1-2B requires independent single-request execution (no_batching, batch_size=1), got {batch_size}"
        )
    # 3. Fail closed on unsupported Phase-1 question types or missing calibration
    if question_type not in D1_SUPPORTED_PHASE1_QUESTION_TYPES:
        raise D1ContractError(
            f"Unsupported Phase-1 question_type={question_type!r}; allowed={sorted(D1_SUPPORTED_PHASE1_QUESTION_TYPES)}"
        )
    if calibration is None:
        raise D1ContractError("Missing calibration.json metadata; refusing uncalibrated decision")
    if (
        not isinstance(calibration.accept_threshold, (int, float))
        or isinstance(calibration.accept_threshold, bool)
        or not math.isfinite(calibration.accept_threshold)
        or not (0.0 < float(calibration.accept_threshold) <= 1.0)
    ):
        raise D1ContractError(
            f"accept_threshold must be finite and in (0, 1], got {calibration.accept_threshold!r}"
        )
    if (
        not isinstance(calibration.min_margin, (int, float))
        or isinstance(calibration.min_margin, bool)
        or not math.isfinite(calibration.min_margin)
        or not (0.0 < float(calibration.min_margin) <= 1.0)
    ):
        raise D1ContractError(
            f"min_margin must be finite and in (0, 1], got {calibration.min_margin!r}"
        )
    if len(option_labels) < 2 or len(option_labels) != len(answer_code_ids) or len(option_labels) != len(raw_logits):
        raise D1ContractError("option_labels, answer_code_ids, and raw_logits must align with >= 2 options")
    uniform_floor = 1.0 / len(option_labels)
    if float(calibration.accept_threshold) <= uniform_floor:
        raise D1ContractError(
            f"accept_threshold={calibration.accept_threshold} must exceed uniform tie probability {uniform_floor:.4f}"
        )
    if len(set(option_labels)) != len(option_labels) or len(set(answer_code_ids)) != len(answer_code_ids):
        raise D1ContractError("Duplicate option labels or answer_code_ids are forbidden")
    if any(not isinstance(tid, int) or isinstance(tid, bool) or tid < 0 for tid in answer_code_ids):
        raise D1ContractError("answer_code_ids must be non-negative integer token IDs")

    uncalibrated_probs = calibrated_softmax(raw_logits, temperature=1.0)
    temp_probs = calibrated_softmax(raw_logits, temperature=calibration.temperature)

    ranked = sorted(
        zip(option_labels, temp_probs),
        key=lambda kv: (-kv[1], kv[0]),
    )
    top_label, top_prob = ranked[0]
    second_prob = ranked[1][1]
    margin = top_prob - second_prob

    calibrated_conf = (
        apply_isotonic_table(top_prob, calibration.isotonic_table)
        if calibration.isotonic_table is not None
        else top_prob
    )

    if calibrated_conf >= calibration.accept_threshold and margin > 0.0 and margin >= calibration.min_margin:
        action = "accept"
        abstain_reason = None
    elif margin <= 0.0 or margin < calibration.min_margin:
        action = "escalate"
        abstain_reason = "ambiguous_near_tie_margin"
    else:
        action = "escalate"
        abstain_reason = "below_calibrated_accept_threshold"

    return {
        "action": action,
        "selected_option": top_label if action == "accept" else None,
        "candidate_option": top_label,
        "abstain_reason": abstain_reason,
        "generated_tokens": 0,
        "raw_logits": dict(zip(option_labels, [float(z) for z in raw_logits])),
        "uncalibrated_probs": dict(zip(option_labels, uncalibrated_probs)),
        "probs": dict(zip(option_labels, temp_probs)),
        "top_prob": top_prob,
        "margin": margin,
        "calibrated_confidence": calibrated_conf,
    }


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class TestD12BCalibrationAndSetMask791(unittest.TestCase):
    def test_01_set_mask_1_2_3_16_questions_padding_and_overflow_bounds(self) -> None:
        # Verify exact single-layer d1_attention="set" visibility for 1, 2, 3, and 16 questions
        for n_q in (1, 2, 3, 16):
            state_len = 6
            q_lens = [3 + (i % 2) for i in range(n_q)]
            pad_len = 2 if n_q in (2, 16) else 0
            mask = build_d1_set_global_mask(state_len, q_lens, pad_len=pad_len)
            active = state_len + sum(q_lens)
            total = active + pad_len
            self.assertEqual(len(mask), total)
            self.assertTrue(all(len(row) == total for row in mask))

            # State tokens attend to all active tokens and 0 padding tokens
            for r in range(state_len):
                self.assertEqual(mask[r][:active], [1] * active)
                self.assertEqual(mask[r][active:], [0] * pad_len)

            # Each question attends ONLY to state + self (zero direct q_i -> q_j edges!)
            pos = state_len
            for qlen in q_lens:
                s, e = pos, pos + qlen
                for r in range(s, e):
                    self.assertEqual(mask[r][:state_len], [1] * state_len)
                    self.assertEqual(mask[r][state_len:s], [0] * (s - state_len))
                    self.assertEqual(mask[r][s:e], [1] * qlen)
                    self.assertEqual(mask[r][e:], [0] * (total - e))
                pos = e

            # Padding tokens have 0 visibility
            for r in range(active, total):
                self.assertEqual(mask[r], [0] * total)

        # Overflow boundaries fail closed
        with self.assertRaises(D1ContractError):
            build_d1_set_global_mask(D1_MAX_POSITIONS, [1])
        with self.assertRaises(D1ContractError):
            build_d1_set_global_mask(8, [1] * (D1_MAX_SET_QUESTIONS + 1))
        with self.assertRaises(D1ContractError):
            build_d1_set_global_mask(0, [2])
        with self.assertRaises(D1ContractError):
            build_d1_set_global_mask(4, [])

    def test_02_multilayer_indirect_coupling_witness_vs_single_layer_mask(self) -> None:
        """Per #791 auditor note: single-layer has 0 q1->q2 edge, but >=2 global layers couple via state."""
        mask = build_d1_set_global_mask(state_len=4, question_lens=[3, 3])
        q1_tok, q2_tok = 4, 7
        # Single global layer: strictly 0 direct edge q1 <-> q2
        self.assertEqual(mask[q1_tok][q2_tok], 0)
        self.assertEqual(mask[q2_tok][q1_tok], 0)
        # Two global layers (M @ M): q1 -> state -> q2 is reachable!
        reach2 = two_hop_reachability(mask)
        self.assertTrue(reach2[q1_tok][q2_tok])
        self.assertTrue(reach2[q2_tok][q1_tok])

    def test_03_softmax_temperature_option_order_invariance_and_extreme_logits(self) -> None:
        logits = [3.2, -0.4, 0.8]
        p_t1 = calibrated_softmax(logits, temperature=1.0)
        p_td1 = calibrated_softmax(logits, temperature=D1_DEFAULT_TEMPERATURE)
        self.assertAlmostEqual(sum(p_t1), 1.0, places=12)
        self.assertAlmostEqual(sum(p_td1), 1.0, places=12)
        # T > 1 softens peak probability (reduces overconfidence)
        self.assertLess(max(p_td1), max(p_t1))

        # Extreme logits (+/- 1000) remain numerically stable (no OverflowError / NaN)
        p_ext = calibrated_softmax([1000.0, 999.0], temperature=D1_DEFAULT_TEMPERATURE)
        self.assertTrue(all(math.isfinite(p) for p in p_ext))
        self.assertAlmostEqual(sum(p_ext), 1.0, places=12)

        # Option-order permutation invariance
        labels = ["allow", "escalate", "block"]
        code_ids = [101, 102, 103]
        cfg = D1CalibrationConfig(temperature=D1_DEFAULT_TEMPERATURE)
        r_abc = route_single_pass_decision(
            endpoint="/v1/system_one",
            question_type="single_choice",
            option_labels=labels,
            answer_code_ids=code_ids,
            raw_logits=logits,
            calibration=cfg,
        )
        r_cab = route_single_pass_decision(
            endpoint="/v1/system_one",
            question_type="single_choice",
            option_labels=["block", "allow", "escalate"],
            answer_code_ids=[103, 101, 102],
            raw_logits=[0.8, 3.2, -0.4],
            calibration=cfg,
        )
        self.assertEqual(r_abc["action"], r_cab["action"])
        self.assertEqual(r_abc["selected_option"], r_cab["selected_option"])
        for opt in labels:
            self.assertAlmostEqual(r_abc["probs"][opt], r_cab["probs"][opt], places=12)

        # Invalid temperatures & non-finite logits fail closed
        for bad_t in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(D1ContractError):
                calibrated_softmax([1.0, 0.0], temperature=bad_t)
        for bad_z in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(D1ContractError):
                calibrated_softmax([bad_z, 0.0])

    def test_04_isotonic_calibration_and_ece_brier_metrics(self) -> None:
        table = ((0.0, 0.05), (0.5, 0.45), (0.8, 0.78), (1.0, 0.97))
        self.assertAlmostEqual(apply_isotonic_table(0.0, table), 0.05, places=12)
        self.assertAlmostEqual(apply_isotonic_table(0.65, table), 0.615, places=12)
        self.assertAlmostEqual(apply_isotonic_table(1.0, table), 0.97, places=12)

        # Non-monotonic or out-of-range isotonic tables fail closed
        with self.assertRaises(D1ContractError):
            apply_isotonic_table(0.5, ((0.0, 0.1), (0.5, 0.6), (1.0, 0.4)))
        with self.assertRaises(D1ContractError):
            apply_isotonic_table(0.5, ((0.5, 0.5), (0.5, 0.6)))
        with self.assertRaises(D1ContractError):
            apply_isotonic_table(0.5, ())

        # ECE & Brier: overconfident uncalibrated logits improve after T = 1.33739845 scaling
        raw_pairs = [
            (2.2, 0.0, 1), (2.2, 0.0, 1), (2.2, 0.0, 1), (2.2, 0.0, 1), (2.2, 0.0, 0),
            (1.6, 0.0, 1), (1.6, 0.0, 1), (1.6, 0.0, 1), (1.6, 0.0, 0), (1.6, 0.0, 0),
        ]
        p_raw = [calibrated_softmax([z1, z0], temperature=1.0)[0] for z1, z0, _ in raw_pairs]
        p_cal = [calibrated_softmax([z1, z0], temperature=D1_DEFAULT_TEMPERATURE)[0] for z1, z0, _ in raw_pairs]
        ys = [y for _, _, y in raw_pairs]
        ece_raw, brier_raw = compute_ece_and_brier(p_raw, ys, n_bins=5)
        ece_cal, brier_cal = compute_ece_and_brier(p_cal, ys, n_bins=5)
        self.assertLess(ece_cal, ece_raw)
        self.assertLess(brier_cal, brier_raw)

        # Exact perfect-calibration fixture -> ECE == 0.0
        ece_perf, brier_perf = compute_ece_and_brier([0.8, 0.8, 0.8, 0.8, 0.8], [1, 1, 1, 1, 0], n_bins=5)
        self.assertAlmostEqual(ece_perf, 0.0, places=12)
        self.assertAlmostEqual(brier_perf, 0.16, places=12)

    def test_05_confidence_thresholding_abstention_and_fail_closed_guards(self) -> None:
        cfg = D1CalibrationConfig(
            temperature=D1_DEFAULT_TEMPERATURE,
            isotonic_table=((0.0, 0.0), (0.5, 0.45), (0.85, 0.82), (1.0, 0.98)),
            accept_threshold=0.75,
            min_margin=0.15,
        )

        # Confident yes -> accept with 0 generated tokens
        res_ok = route_single_pass_decision(
            endpoint="/v1/system_one",
            question_type="yes_no",
            option_labels=["yes", "no"],
            answer_code_ids=[10, 11],
            raw_logits=[3.5, 0.0],
            calibration=cfg,
        )
        self.assertEqual(res_ok["action"], "accept")
        self.assertEqual(res_ok["selected_option"], "yes")
        self.assertEqual(res_ok["generated_tokens"], 0)
        self.assertIsNone(res_ok["abstain_reason"])

        # Ambiguous near-tie -> abstain & escalate (never force a guess!)
        res_tie = route_single_pass_decision(
            endpoint="/v1/system_one",
            question_type="yes_no",
            option_labels=["yes", "no"],
            answer_code_ids=[10, 11],
            raw_logits=[0.12, 0.05],
            calibration=cfg,
        )
        self.assertEqual(res_tie["action"], "escalate")
        self.assertIsNone(res_tie["selected_option"])
        self.assertEqual(res_tie["abstain_reason"], "ambiguous_near_tie_margin")

        # Moderate margin (3-way) below calibrated threshold -> abstain & escalate
        res_low = route_single_pass_decision(
            endpoint="/v1/system_one",
            question_type="single_choice",
            option_labels=["a", "b", "c"],
            answer_code_ids=[10, 11, 12],
            raw_logits=[1.2, 0.2, 0.1],
            calibration=cfg,
        )
        self.assertEqual(res_low["action"], "escalate")
        self.assertIsNone(res_low["selected_option"])
        self.assertEqual(res_low["abstain_reason"], "below_calibrated_accept_threshold")

        # Fail closed on causal /v1/chat/completions endpoint, batch_size > 1, missing calibration,
        # unsupported Phase-1 question type (e.g. box/audio extraction), or duplicate options
        with self.assertRaises(D1ContractError):
            route_single_pass_decision(
                endpoint="/v1/chat/completions",
                question_type="yes_no",
                option_labels=["yes", "no"],
                answer_code_ids=[10, 11],
                raw_logits=[3.0, 0.0],
                calibration=cfg,
            )
        with self.assertRaises(D1ContractError):
            route_single_pass_decision(
                endpoint="/v1/system_one",
                question_type="yes_no",
                option_labels=["yes", "no"],
                answer_code_ids=[10, 11],
                raw_logits=[3.0, 0.0],
                calibration=cfg,
                batch_size=2,
            )
        with self.assertRaises(D1ContractError):
            route_single_pass_decision(
                endpoint="/v1/system_one",
                question_type="yes_no",
                option_labels=["yes", "no"],
                answer_code_ids=[10, 11],
                raw_logits=[3.0, 0.0],
                calibration=None,
            )
        with self.assertRaises(D1ContractError):
            route_single_pass_decision(
                endpoint="/v1/system_one",
                question_type="bounding_box",
                option_labels=["yes", "no"],
                answer_code_ids=[10, 11],
                raw_logits=[3.0, 0.0],
                calibration=cfg,
            )

        # #791 auditor residual: invalid/negative/zero/NaN/Inf thresholds MUST fail closed,
        # and exact tied logits MUST NEVER be accepted regardless of lexical option order!
        for bad_cfg in (
            D1CalibrationConfig(accept_threshold=-1.0, min_margin=-1.0),
            D1CalibrationConfig(accept_threshold=0.5, min_margin=0.1),   # <= 1/2 uniform tie floor
            D1CalibrationConfig(accept_threshold=0.8, min_margin=0.0),   # non-positive margin
            D1CalibrationConfig(accept_threshold=float("nan"), min_margin=0.1),
            D1CalibrationConfig(accept_threshold=0.8, min_margin=float("inf")),
            D1CalibrationConfig(accept_threshold=1.5, min_margin=0.1),
        ):
            with self.assertRaises(D1ContractError):
                route_single_pass_decision(
                    endpoint="/v1/system_one",
                    question_type="yes_no",
                    option_labels=["yes", "no"],
                    answer_code_ids=[10, 11],
                    raw_logits=[1.0, 1.0],
                    calibration=bad_cfg,
                )

        # Exact tie under valid config strictly abstains & escalates
        res_exact_tie = route_single_pass_decision(
            endpoint="/v1/system_one",
            question_type="yes_no",
            option_labels=["alpha", "beta"],
            answer_code_ids=[10, 11],
            raw_logits=[2.0, 2.0],
            calibration=cfg,
        )
        self.assertEqual(res_exact_tie["action"], "escalate")
        self.assertIsNone(res_exact_tie["selected_option"])
        self.assertEqual(res_exact_tie["abstain_reason"], "ambiguous_near_tie_margin")

    def test_06_repo_anchors_lfm3_reuse_non_promotion_and_zero_sleep_hygiene(self) -> None:
        # Confirm real repo anchors referenced by docs/d1-2b-intake-791-plan.md
        self.assertTrue((REPO_ROOT / "arcane" / "src" / "models" / "lfm3_graph.hpp").is_file())
        self.assertTrue((REPO_ROOT / "results" / "d1-2b-791-intake-screen.md").is_file())
        self.assertTrue((REPO_ROOT / "docs" / "d1-2b-intake-791-plan.md").is_file())

        # Confirm d1-2B is NOT prematurely promoted into cli/b70_cli/catalog.py
        catalog_text = (REPO_ROOT / "cli" / "b70_cli" / "catalog.py").read_text(encoding="utf-8")
        self.assertIn("B70_UNIVERSAL_LFM_ARCHS", catalog_text)
        self.assertNotIn("LiquidAI/d1-2B", catalog_text)
        self.assertNotIn("LiquidAI/d1-Omni-2B", catalog_text)

        # Static zero-sleep hygiene on this test file
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotEqual(node.func.attr, "sleep")


if __name__ == "__main__":
    unittest.main(verbosity=2)
