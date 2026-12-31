# LiquidAI `d1-2B` / `d1-Omni-2B` Single-Pass Calibrated Decision Intake & Serving Blueprint (`#791`)

- **Status:** Stage 1 code-grounded architecture, serving, and calibration contract blueprint (zero weights downloaded, zero catalog/default promotion, zero C++ runtime edits).
- **Issue:** `#791` — Model intake: `d1-2B` single-pass calibrated decisions for local agent routing and screen/audio triage.
- **Stage 1 License & Footprint Screen:** [results/d1-2b-791-intake-screen.md](../results/d1-2b-791-intake-screen.md).
- **Offline Calibration & Set-Mask CPU Contract Test:** [arcane/tests/test_d1_2b_calibration_791_cpu.py](../arcane/tests/test_d1_2b_calibration_791_cpu.py).

> **Hard Non-Promotion & Legal Gate:** Both `LiquidAI/d1-2B` and `LiquidAI/d1-Omni-2B` (including official GGUFs) are governed by **LFM Open License v1.0** (non-OSI; US\$10M commercial revenue cap, research/noncommercial terms, attribution — NOT Apache-2.0/MIT). Do **NOT** promote `d1-2B` into default catalog presets or run it through `/v1/chat/completions` causal generation.

---

## 1. Code-Grounded Arcane Compatibility Audit

Direct audit of the current `b70-optimization-lab` tree (`arcane/src/models/`, `arcane/serve/`, `cli/b70_cli/catalog.py`) establishes the exact reuse surface and every net-new gap required for Phase-1 text-only intake:

| Subsystem | Inspected Repo Anchor | Current Status | Phase-1 `d1-2B` Text-Only Delta |
|---|---|---|---|
| **Backbone & Hybrid Layers** | `arcane/src/models/lfm3_graph.hpp`, `lfm3_swa_kv_ring.hpp` | Active `LFM3` hybrid short-conv + SWA + GQA graph (`#715` / `lfm3`, `lfm2`, `lfm2moe` supported). | Reuse `24L` dense trunk (`H=2048, FF=7680, 16Q/4KV, HD=128`, `13` short-conv `conv_L=7`, `5` SWA-256 `rope_theta=10,000`, `6` global full-attention `partial_rotary=0.5, rope_theta=1,000,000`, `use_sandwich_norm=true`, `tie_word_embeddings=true`). Verify `conv_L=7` + `HD=128` + `partial_rotary=0.5` loader wiring and fail closed on missing/unsupported tensors. |
| **Global Attention Visibility (`d1_attention="set"`)** | `arcane/src/models/lfm3_graph.hpp`, `arcane/include/kernels/attention/` | Causal-only attention kernels (no bidirectional set-mask dispatch). | **Net-new kernel mask path** on the `6` global full-attention layers (`[2,6,10,14,18,22]`): state tokens attend bidirectionally to `[state, q_1..q_N]`, each question `q_k` attends bidirectionally to `[state, q_k]` (no direct `q_i -> q_j` edge within a global layer). Short-conv and SWA-256 layers remain causal over `[state][q_1]..[q_N]` matching training. **Zero silent causal fallback.** |
| **Batching / Sequence Separation** | Upstream `llama.cpp d05706b4` (`no_batching = is_lfm3_d1()`) | `Lfm3Graph` runs one sequence per slot; short-conv state lacks cross-sequence packing separation. | Enforce `no_batching = True` for `d1` single-pass evaluation; reset short-conv and SWA state cleanly between independent requests so sequential requests have **zero cross-request leakage**. |
| **Serving Logprobs / Single-Pass Readout API** | `arcane/serve/universal_server.py` | **0** matches for `logprobs`, `top_logprobs`, `logit_bias`, or `/v1/system_one` in `universal_server.py`. | **Net-new dedicated single-pass endpoint** (e.g., `/v1/system_one` Phase-1 subset: yes/no & small single-choice, `0` generated output tokens). Extract tied-head raw answer-code logits at fixed answer slots, apply `calibration.json` temperature (`1.33739845`) + isotonic calibration, and emit raw logits, normalized probabilities, calibrated probabilities, and fail-closed abstention/escalation decision. Reject `d1` checkpoints on `/v1/chat/completions` (fail closed). |
| **Managed CLI Catalog** | `cli/b70_cli/catalog.py` (`B70_UNIVERSAL_LFM_ARCHS = {"lfm3", "lfm2", "lfm2moe"}`) | `d1-2B` is NOT admitted or listed in catalog. | Keep `d1-2B` out of default catalog entries until legal sign-off + BF16 reference parity + B70 `≥ 20%` completed-correct-decision throughput gate pass. |
| **Vision / Omni Audio Encoders** | `lfm3_vision.hpp` (exists for LFM3-VL); no `lfm3_omni_encoder` audio path | Out of Phase-1 scope. | **Defer to Phase 2** (strictly after BF16 text-only parity passes; author report notes Omni spoken passages lose large accuracy). |

---

## 2. Exact Mask Visibility, Multi-Layer Packing Coupling, and Isolation Contract

Per `#791` review (`232afa59` note), **packed-question sensitivity** and **independent-request isolation** are distinct physical properties and MUST NEVER be conflated:

1. **Single-Layer Global Set Mask (`d1_attention = "set"`):**
   - Token spans are laid out as `[state (0..S-1)][q_1][q_2]..[q_N]` (optional right padding masked out).
   - For every global layer `l ∈ {2, 6, 10, 14, 18, 22}`:
     - `mask[state, state] = 1` and `mask[state, q_k] = 1` for all `k ∈ {1..N}`.
     - `mask[q_k, state] = 1` and `mask[q_k, q_k] = 1`, while `mask[q_k, q_j] = 0` for all `j != k`.
     - Any padding token is masked (`0`) as both key and query.
2. **Multi-Layer Indirect Coupling Inside a Packed Set (Honest Disclosure):**
   - Because `state` attends to all packed questions `q_1..q_N` in global layer `l_1`, the updated state representations feed into `q_2` in global layer `l_2 > l_1` (`q_1 → state → q_2`) even though direct `q_1 ↔ q_2` edges are `0`!
   - Likewise, the `13` short-conv (`conv_L=7`) and `5` SWA-256 layers run causally across `[state][q_1]..[q_N]` unless trained resets exist between questions.
   - This directly aligns with the author report's measured packing drop (`-1.2` pts at `16` packed questions, `-5.8` pts at `128`).
   - **Acceptance rule:** Do NOT write tests asserting "unchanged output when another packed question in the same set is modified." Instead prove:
     - **(a) Exact publisher mask & conv/SWA reset parity** against the pinned BF16 reference (`raw code logits`, `normalized probs`, `calibrated probs/abstention`) for `1`, `3`, and `16` packed questions, quantifying packing sensitivity separately.
     - **(b) Strict independent-request isolation:** Modifying or preceding Request A MUST produce bit-identical outputs on independent Request B (`no_batching = True`, full conv/SWA state reset between requests).

---

## 3. Single-Pass Calibration & Fail-Closed Escalation Contract

For a single-pass decision over discrete options `O = [o_1, ..., o_K]` (`K >= 2`, e.g. `yes/no` or small single-choice routing labels) with tied-head raw answer-code logits `z = [z_1, ..., z_K]`:

1. **Input & Metadata Validation (Fail Closed):**
   - Reject missing/non-finite logits (`NaN`/`±Inf`), empty or duplicate answer-code token IDs, `K < 2`, unsupported question types (e.g. audio/box/span extraction in Phase-1 text-only mode), missing `calibration.json`, or non-positive temperature (`T <= 0`).
   - Enforce context/packing bounds (`total_tokens <= max_position_embeddings = 128,000`, `1 <= N_questions <= max_set_size`).
2. **Temperature-Scaled Softmax & Isotonic Calibration:**
   - Compute numerically stable log-sum-exp probabilities `p_i = softmax(z / T)_i` (default `T = 1.33739845` from `d1-2B` `calibration.json`).
   - Option-order permutation invariance: permuting `(option, logit)` pairs permutes output probabilities identically (exact up to floating-point rounding).
   - When a per-head piecewise-linear isotonic calibration table `[(x_0, y_0), ..., (x_m, y_m)]` is present, verify strict x-monotonicity and non-decreasing y-values in `[0, 1]`, clamp outside `[x_0, x_m]`, and interpolate calibrated confidence `c = isotonic(max_i p_i)`.
3. **Confidence Thresholding & Fail-Closed Escalation:**
   - Let `top1 = max_i p_i`, `margin = top1 - top2`, and `conf = calibrated(top1)`.
   - **Accept (`action = "accept"`)** ONLY if `conf >= accept_threshold` AND `margin >= min_margin`.
   - **Abstain & Escalate (`action = "escalate"`)** otherwise (ambiguous near-tie, low calibrated confidence, or out-of-distribution prompt), handing control cleanly to the primary local LLM instead of guessing.
   - Track **ECE** (Expected Calibration Error), **Brier score**, **abstention/escalation rate**, and **false-negative rate** on held-out routing/triage benchmarks (exact BF16 reference first; any Q8_0/Q4_K threshold shift measured separately).

---

## 4. Minimal Single-B70 Qualification Gate (Phase-1 Text-Only)

Only after legal sign-off on **LFM Open License v1.0** and CPU/BF16 reference logit parity:

1. **Exactness & Isolation (`d1-2B-BF16.gguf`, text-only, `1× B70`):**
   - Compare same-checkpoint raw answer-code logits, normalized probabilities, and calibrated outputs/abstention against pinned upstream reference on `1`, `2`, `3`, and `16` questions across arbitrary JSON state, option-order permutations, ambiguous/unsupported questions, missing answers, contiguous/padded/overflow boundaries, and sequential independent requests.
2. **Latency, Calibration & Throughput vs Existing Baseline (`1× B70`, 16-bit KV):**
   - Matrix: `0.2K / 1K / 4K / 16K` states × `1 / 3 / 16` questions × independent `c1 / c4 / c16` (plus cold/warm and long-state controls).
   - Compare directly against an existing small LFM/Qwen text lane running **1-token constrained label logits** and short JSON output on the same labeled workload (no extra reasoning).
   - Measure p50/p95 request-to-answer time, **completed-correct-decision throughput** (including fallback cost!), ECE/Brier, false-negative rate, peak VRAM + workspace co-residency (confirming primary model is never evicted), and CPU/GPU fault deltas (`0`).
3. **Hard Stop Gate:** Stop and do NOT promote if calibrated accuracy drops, false negatives rise, or completed-correct-decision throughput fails to beat the existing small LFM/Qwen constrained-label lane by **`≥ 20%`** (including escalation fallback cost).
