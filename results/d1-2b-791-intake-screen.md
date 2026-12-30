# Stage 1 Intake Screen: LiquidAI `d1-2B` & `d1-Omni-2B` Single-Pass Calibrated Decision Models (`#791`)

- **Date:** 2026-12-30
- **Issue:** `#791` — Strictly zero-download, zero-remote-code Stage 1 license, architecture-diff, single-pass decision/mask/calibration contract, and `Xe-LPG` / `1× 32 GiB B70` footprint screen for `LiquidAI/d1-2B` and `LiquidAI/d1-Omni-2B`.
- **Verdict:** **`STAGE 1 CONDITIONAL GO (TEXT-ONLY PHASE 1; DEFER VISION & OMNI AUDIO TO PHASE 2)`** — High practical value for millisecond local agent routing, prompt/screen triage, and co-residency (`1.02–3.23 GiB` trunk, `0` generated tokens, builds on `LFM3` blocks already active in Arcane), **gated strictly** on: (1) legal sign-off on **LFM Open License v1.0** (NOT OSI-approved Apache-2.0 — US\$10M commercial revenue cap, attribution/noncommercial clauses), (2) implementing the exact bidirectional **`d1_attention="set"`** full-attention mask + tied-head calibration readout with **zero silent causal fallback**, and (3) proving `≥ 20%` higher completed-correct-decision throughput with no calibration/FN regression against an existing small LFM/Qwen 1-token constrained-label baseline on B70.

---

## 1. Pinned Artifacts & License Check (Zero Weights Downloaded)

| Artifact | Pinned Repo / Commit SHA | License | Exact Repo / GGUF Sizes |
| --- | --- | --- | --- |
| **`d1-2B` (BF16 safetensors)** | `LiquidAI/d1-2B @ 8d1a2371d74692795ed438fef5c425f2978c80f0` | **LFM Open License v1.0** *(non-OSI; US\$10M cap)* | `model.safetensors`: `3,836,417,920 B` (`3.573 GiB`, `1.92B` params; base `LFM3-VL-2B`) |
| **`d1-Omni-2B` (BF16 safetensors)** | `LiquidAI/d1-Omni-2B @ a0b7ef8eb06a45718a171cf08ac774a5d34432b8` | **LFM Open License v1.0** *(non-OSI; US\$10M cap)* | `model.safetensors`: `4,333,941,640 B` (`4.036 GiB`, `2.17B` params; base `LFM3-Omni-2B`) |
| **Official `d1-2B-GGUF`** | `LiquidAI/d1-2B-GGUF` (tree verified) | **LFM Open License v1.0** | `BF16/F16`: `3.229 GiB` (`3,466,629,888 B`), `Q8_0`: `1.719 GiB` (`1,846,242,048 B`), `Q4_K_M`: `1.024 GiB` (`1,099,636,928 B`); `mmproj-BF16`: `361 MiB` (`Q8_0`: `194 MiB`) |
| **Official `d1-Omni-2B-GGUF`** | `LiquidAI/d1-Omni-2B-GGUF` (tree verified) | **LFM Open License v1.0** | `BF16/F16`: `3.229 GiB` (`3,466,630,496 B`), `Q8_0`: `1.719 GiB` (`1,846,242,656 B`), `Q4_K_M`: `1.024 GiB` (`1,099,637,536 B`); `mmproj-BF16`: `582 MiB` (`Q8_0`: `311 MiB`) |

> **License Gate:** Both checkpoints and official GGUFs are governed by **LFM Open License v1.0** (custom license, NOT Apache-2.0/MIT). Commercial deployment above US\$10M revenue or hosted-product redistribution requires separate Liquid AI licensing. Upstream reference implementation in `llama.cpp` (`#31275` / `d05706b4`, MIT) is independently licensed.

---

## 2. Exact Architecture (`config.json`, `attention.py`, `calibration.json`) vs Existing Arcane Loaders

### A. Shared `LFM3` Text Backbone (`model_type = "lfm3"`, `architectures = ["D1Model"]`)
- **Geometry:** `hidden_size = 2048`, `intermediate_size = 7680`, `num_hidden_layers = 24`, `vocab_size = 128,000`, `tie_word_embeddings = true`, `use_sandwich_norm = true`, `norm_eps = 1e-5`, `max_position_embeddings = 128,000`.
- **24-Layer Hybrid Pattern (`layer_types`):**
  - **`13` short-conv layers** (`conv_L_cache = 7`, `conv_bias = false`): indices `[0,1,3,5,7,9,11,13,15,17,19,21,23]`.
  - **`5` sliding-window attention layers** (`sliding_window = 256`, `16Q / 4KV`, `head_dim = 128`, `rope_theta = 10,000`): indices `[4,8,12,16,20]`.
  - **`6` global full-attention layers** (`16Q / 4KV`, `head_dim = 128`, `partial_rotary_factor = 0.5`, `rope_theta = 1,000,000`): indices `[2,6,10,14,18,22]`.
- **Multimodal Encoders (Phase 2 only):**
  - `d1-2B` vision (`lfm3_vl_vision`): `14L` (`conv` + `full_attention`), `hidden=1024`, `ff=2560`, `16Q/8KV`, `patch=16`, `spatial_merge=2`, axial RoPE (`361 MiB` BF16 `mmproj`).
  - `d1-Omni-2B` audio (`lfm3_omni_encoder`): `128` mel bins, `17L` `lfm2` encoder (`hidden=768`, `ff=2560`, `8Q/4KV`, `conv_L=3`, `sliding_window=32`), plus `depth_config` (`582 MiB` BF16 `mmproj`).

### B. Single-Pass Calibrated Decision Contract (`d1_attention = "set"`, Zero Output Tokens)
Direct inspection of `attention.py` and `calibration.json` confirms why **`d1-2B` MUST NEVER be routed through ordinary causal chat/generation**:

1. **Non-Causal `d1_attention = "set"` Mask (Global Full-Attention Layers ONLY):**
   - Sequence is packed as `[state][q_1]..[q_N]` (default trained `set_size = 16`, up to `128`; author report notes `-1.2` pts accuracy at `16` packed questions, `-5.8` pts at `128`, and quality degradation beyond `~64K` state tokens).
   - On the **`6` global full-attention layers**:
     - Every **state token** attends **bidirectionally** to the **entire state AND every packed question `q_1..q_N`**.
     - Every **question token `q_k`** attends **bidirectionally** to the **entire state AND its own question `q_k`** — NEVER directly to any other question `q_j (j != k)` within a single global layer.
     - **Important multi-layer coupling nuance:** Because state tokens attend to all packed questions at global layer `l`, across **`≥ 2` global layers** packed questions can **indirectly couple through the updated state (`q_1 → state → q_2`)**, in addition to causal coupling through the `13` short-conv and `5` SWA-256 layers! Furthermore, pinned upstream `llama.cpp d05706b4` explicitly sets **`no_batching = is_lfm3_d1()`** because the short-conv layers lack per-sequence separation.
   - On the **`13` short-conv and `5` SWA-256 layers**: execution stays strictly **causal** over the packed sequence `[state][q_1]..[q_N]` (matching training).
2. **Fixed Answer-Slot Readout & Calibration (`calibration.json`):**
   - Each question terminates at a fixed answer slot. A single forward pass extracts raw tied-head logits over answer-code token IDs (plus optional hidden-state pointer/span/box readouts for extraction/grounding) — **zero autoregressive decode steps**.
   - Post-processing applies `calibration.json` temperature scaling (`default = 1.33739845`) and piecewise isotonic calibration tables (`found:text`, `found:number`, `found:date`, etc.) to emit calibrated probabilities and abstention scores.

### C. Diff Against Arcane's Existing LFM2 / LFM3 Loaders (`../arcane/src/models/lfm3_graph.hpp`, `lfm3_vision.hpp`)

| `d1-2B` Requirement | Existing Arcane Status | Engineering Delta |
| --- | --- | --- |
| `LFM3` `24L` dense trunk (`conv_L=7`, `SWA-256`, `GQA 16Q/4KV hd=128`, `partial_rotary=0.5`, `sandwich_norm`) | Existing `lfm3_graph.hpp` / `lfm3_swa_kv_ring.hpp` already implement LFM3 dense/conv/SWA/GQA kernels (`#715` active!) | **High kernel reuse** (verify `hd=128` + `conv_L=7` + `partial_rotary=0.5` config wiring) |
| **Bidirectional `d1_attention="set"` mask on 6 global layers** | Existing Arcane FA2 / GQA prefill kernels are **causal-only**! | **Net-new mask kernel path:** block/set visibility mask `[state↔all, q_k↔(state ∪ q_k)]` on the 6 global attention layers; fail closed if causal-only path attempted |
| **Single-pass answer-slot logit readout + `calibration.json` + `/v1/system_one` API** | Not present in `universal_server.py` (chat/completions/generate only) | **Net-new serving contract:** dedicated single-pass decision endpoint returning raw/calibrated probs + abstention, zero output tokens; fail closed on `/v1/chat/completions` |
| Vision (`d1-2B`) & Audio (`d1-Omni-2B`) encoders | `lfm3_vision.hpp` exists for LFM3-VL; no `lfm3_omni_encoder` audio path | **Defer to Phase 2** (issue notes Omni spoken passages lose large accuracy; prove text-only parity first!) |

---

## 3. `1× 32 GiB B70` & `Xe-LPG` (`Core Ultra 7 265K`) Footprint Estimates

- **Single-Pass Transient State (No Persistent KV Needed):** Because `d1_attention="set"` attends bidirectionally from `[state]` to `[q_1..q_N]` in one forward pass, single-pass execution requires **0 persistent KV cache** (only transient layer activations + `~0.1–0.5 GiB` prefill scratch at `≤ 16K` state).
- **Optional Cached-State Global KV (if caching `state` under `d1_attention="state"` mode):** `6` global layers × `2 (K+V)` × `4` KV heads × `128` hd × `2 B` = **`12,288 B/tok`** (`192 MiB` @ `16K`, `768 MiB` @ `64K`, `1.46 GiB` @ `128K`) + `5 × 256 × 2,048 B = 2.5 MiB` SWA-256 rings.

| Variant (Text-Only Phase 1) | Exact Weights | Transient Scratch (`≤ 16K`) | Total Single-Pass Footprint | `1× 32 GiB B70` Co-Residency (w/ `24 GiB` Primary Model) | `Xe-LPG` (`265K` Shared GPU RAM) |
| --- | ---: | ---: | ---: | :---: | :---: |
| **`d1-2B-BF16.gguf`** (exact reference) | `3.229 GiB` | `~0.50 GiB` | **`~3.73 GiB`** (`+0.35 GiB` w/ `mmproj`) | **YES** (`~3.6 GiB` margin remaining) | **YES** |
| **`d1-2B-Q8_0.gguf`** | `1.719 GiB` | `~0.50 GiB` | **`~2.22 GiB`** (`+0.19 GiB` w/ `mmproj`) | **YES (ideal co-resident router!)** | **YES** |
| **`d1-2B-Q4_K_M.gguf`** | `1.024 GiB` | `~0.50 GiB` | **`~1.52 GiB`** | **YES (ultra-light co-resident!)** | **YES** |

---

## 4. Honest Stage 1 Verdict & Minimal Phase-1 Admission Gate

- **Verdict:** **`STAGE 1 CONDITIONAL GO (TEXT-ONLY PHASE 1; DEFER VISION & OMNI AUDIO TO PHASE 2)`**
- **Why Conditional GO (not unconditional GO, not DEFER):**
  1. **Genuine architectural win for local agent routing:** `0` generated tokens + `1.72–3.23 GiB` footprint fits easily alongside a `24 GiB` coding model on `1× B70` or standalone on `Xe-LPG`, and reuses `LFM3` conv/SWA/dense blocks already in Arcane.
  2. **Hard Phase-1 Gates before any implementation merges default-ON:**
     - **License sign-off:** Confirm **LFM Open License v1.0** is acceptable for Steve's intended local/personal/commercial scope.
     - **Exactness gate (BF16 text-only, 1–16 questions):** Implement the exact bidirectional `d1_attention="set"` mask on the `6` global layers plus exact conv/SWA reset semantics (zero silent causal fallback!), fail closed on missing calibration metadata or ordinary chat endpoints, and prove: (i) **exact publisher mask/reset parity** (raw code-logit & calibrated-probability match against the pinned reference), (ii) **independent-request isolation** (zero cross-request state leakage across sequential requests, honoring `no_batching` where short-conv lacks sequence separation), and (iii) **separate quantitative measurement of `1 / 3 / 16` packed-question sensitivity** (acknowledging multi-layer `q_1 → state → q_2` & causal conv/SWA coupling inside a single packed set!).
     - **Throughput & calibration gate (`1× B70`):** Beat an existing small LFM/Qwen 1-token constrained-label baseline by **`≥ 20%`** completed-correct-decision throughput across `0.2K / 1K / 4K / 16K` states without ECE/Brier or false-negative regression.
