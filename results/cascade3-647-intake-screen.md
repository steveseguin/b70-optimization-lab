# Issue #647 — `Nemotron-Labs-Cascade-3-30B-A3B` + Matched DFlash2 Metadata-Only Intake Screen (Stage 1)

**Date:** 2026-12-30  
**Scope:** Strictly **zero weight downloads** and **zero remote code execution**. All facts verified directly from pinned Hugging Face JSON/Jinja/README metadata, a `64 KiB` HTTP Range safetensors shard-1 header peek, and Arcane's local source tree ([`arcane/src/models/model_factories.hpp`](../arcane/src/models/model_factories.hpp), [`arcane/include/loaders/gguf.hpp`](../arcane/include/loaders/gguf.hpp)).

---

## 1. Pinned Artifacts & License

| Artifact | Pinned Repo / Revision | License | Size / Tensor Count |
| :--- | :--- | :--- | :--- |
| **Target Model** | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` @ `382ac0c782af4bf77e1648df08cbfd219b99dcf1` | **`OpenMDW-1.1`** (commercial & non-commercial) | `31,577,937,344` params (`31.58B`), `63.16 GB` BF16 (`13` shards, `6,243` tensors) |
| **Base Checkpoint** | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16` (same base as Cascade-2) | `OpenMDW-1.1` | Identical `NemotronHForCausalLM` architecture |
| **Matched DFlash2 Drafter** | `leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2` @ `1f5c1ff56801b2048ac8dbaecb8d7981dc857400` | **`OpenMDW-1.1`** | `528.12M` params (`1.01 GB` BF16 `model.safetensors`; `0.58 GiB` EXL3 `8.0 bpw` companion) |

---

## 2. Exact Architecture & Diff vs Arcane's Existing Loaders

### A. Exact `config.json` Geometry (`NemotronHForCausalLM`, `model_type = "nemotron_h"`)

- **Total layers:** `52` — `hybrid_override_pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"`:
  - **`23` Mamba-2 (`M`) layers**, **`23` MoE (`E`) layers**, **`6` GQA full-attention (`*`) layers** (at layer indices `5, 12, 19, 26, 33, 42`).
- **Trunk & Vocab:** `hidden_size = 2688`, `vocab_size = 131072`, `tie_word_embeddings = false`, `max_position_embeddings = 1048576` (`1M`), `norm_eps = 1e-5`, `rescale_prenorm_residual = true`, `residual_in_fp32 = false`.
- **Full Attention (`6` layers):** `num_attention_heads = 32`, `num_key_value_heads = 2`, `head_dim = 128`, `rope_theta = 10000`, `partial_rotary_factor = 1.0`, `sliding_window = null`, `attention_bias = false`.
- **Mamba-2 (`23` layers):** `mamba_num_heads = 64`, `mamba_head_dim = 64` (`inner = 4096`), `ssm_state_size = 128`, `n_groups = 8`, `conv_kernel = 4`, `use_conv_bias = true`, `chunk_size = 128`, `mamba_hidden_act = "silu"`, `mamba_proj_bias = false`, `time_step_min/max/floor = 0.001 / 0.1 / 0.0001`.
- **Sparse MoE (`23` layers):** `n_routed_experts = 128`, `num_experts_per_tok = 6`, `moe_intermediate_size = 1856`, `n_shared_experts = 1`, `moe_shared_expert_intermediate_size = 3712`, `mlp_hidden_act = "relu2"` (non-gated 2-matrix `up_proj` + `down_proj`!), `norm_topk_prob = true`, `routed_scaling_factor = 2.5`, `n_group = 1`, `topk_group = 1`, bias-assisted routing (`e_score_correction_bias`).

### B. Exact Loader Audit Against Arcane (`arcane/src/models/`)

**Critical finding:** Arcane currently has **ZERO `nemotron_h` / Cascade-2 / Mamba-2 graph implementation** in [`arcane/src/models/model_factories.hpp`](../arcane/src/models/model_factories.hpp). Existing hybrid loaders are distinct architectures:

| Component | Cascade-3 (`nemotron_h`) | Closest Existing Arcane Code | Gap / Reuse Assessment |
| :--- | :--- | :--- | :--- |
| **Layer-type dispatch** | `52`-char `hybrid_override_pattern` (`M` / `E` / `*`) | `gguf.hpp` parses `ssm.*` (`L766-770`) but not `nemotron_h` 3-way `M/E/*` | **New parser branch** in `gguf.hpp` + new `nemotron_h_tu` |
| **Recurrent mixer** | **Mamba-2 SSD** (`64` heads × `hd=64`, `state=128`, `groups=8`, `conv1d` `[6144,1,4]` + bias, `A_log`, `D`, `dt_bias`, gated `RMSNorm[4096]`, `in_proj[10304,2688]`, `out_proj[2688,4096]`) | `qwen35`/`qwen4` use Gated DeltaNet (`xe2_gdn_fused.hpp`); `nemochonk` uses GDP `r=3`; `lfm3` uses short-conv | **Net-new Mamba-2 SSD decode + chunked-prefill ESIMD/SYCL kernel** (plus state snapshot/rollback for DFlash2!) |
| **Sparse MoE (`relu2`)** | `128` experts top-`6`, non-gated `relu2` (`up` `[1856,2688]` + `down` `[2688,1856]`) + `1` shared expert (`3712`) + `e_score_correction_bias` | `nemochonk_ops.hpp` already has `relu2` + `e_score_correction_bias`; `xe2_*_moe_dpas_m8.hpp` handles Q4_K/Q6_K/Q8_0 MoE | **High reuse** (adapt non-gated `relu2` MoE epilogue) |
| **Attention (`6` layers)** | Standard `32Q / 2KV`, `hd=128`, `RoPE` (`theta=10000`) | Existing `xe2` GQA `hd=128` (`muse_glimmer_fa2_128.hpp` / `xe2_ops.hpp`) | **Direct reuse** |

### C. Tensor Naming & Chat/Tool Template

- **Safetensors naming (`model.safetensors.index.json` + shard-1 header peek):**
  - Trunk: `backbone.embeddings.weight [131072, 2688]`, `backbone.norm_f.weight [2688]`, `lm_head.weight [131072, 2688]`.
  - Mamba-2 layer (e.g. layer `0`): `backbone.layers.0.norm.weight`, `mixer.{in_proj.weight [10304,2688], conv1d.{weight [6144,1,4], bias [6144]}, A_log [64], D [64], dt_bias [64], norm.weight [4096], out_proj.weight [2688,4096]}`.
  - MoE layer (e.g. layer `1`): `backbone.layers.1.norm.weight`, `mixer.gate.{weight, e_score_correction_bias}`, `mixer.shared_experts.{up_proj, down_proj}.weight`, `mixer.experts.{0..127}.{up_proj [1856,2688], down_proj [2688,1856]}`.
  - Attention layer (e.g. layer `5`): `backbone.layers.5.norm.weight`, `mixer.{q_proj, k_proj, v_proj, o_proj}.weight`.
- **Tokenizer & Chat/Tool Template (`tokenizer_config.json`, `generation_config.json`, `chat_template.jinja` `10,667 B`):**
  - `bos_token = "<s>"` (`1`), `eos_token = "<|im_end|>"` (`11`, `generation_config.json` lists `[2, 11]`), `pad_token_id = 0` (`config.json`) / `<|im_end|>` (`tokenizer_config.json`).
  - Jinja template supports `enable_thinking` (default `True`; instruct mode opens empty reasoning block), `truncate_history_thinking`, `render_tool_as_user`, and XML-keyed tool call/response serialization (`<key>value</key>`).

---

## 3. Matched DFlash2 Speculative Drafter Metadata (`leventct`)

- **Config (`config.json`, `DFlash2DraftModel`):** `5` sliding-window GQA layers (`32Q / 2KV`, `hd=128`, `sliding_window=2048`, `hidden_size=2688`, `intermediate_size=7168`, `silu`, `rope_theta=10M`, `has_embed_tokens=false`), grouped dynamic conv (`k=2, g=16`), `selector_rank=256`, `selector_top_k=16`.
- **Speculation contract:** `block_size = 8` (`7` draft tokens/round), `mask_token_id = 18` (`<|MASK|>`), **`target_layer_ids = [20, 27, 34, 43, 49]`** (all `5` indices lie cleanly inside `0..51` physical layers — unlike NemoChonk `#723`'s mismatched readout tap IDs!).
- **Published validation (RTX 4090, `205` prompts / `7` domains):** `4.024 tok/round` (`3.024/7` accepted + `1` bonus), `1.42×` in BF16 (`319.1 tok/s`) and `1.57×` in EXL3 `8.0 bpw` (`353.5 tok/s`).
- **Mamba-2 rollback requirement:** Verifying a `block_size=8` draft block requires snapshotting & restoring the `23`-layer Mamba-2 recurrent state (`47.6 MiB/slot`) on partial acceptance — a tiny `~90 µs` D2D copy at B70's `528.5 GB/s` D2D speed!

---

## 4. Exact Static `1× 32 GiB B70` VRAM, KV & Mamba-State Fit (`32K` / `128K`)

- **Usable `1× B70` VRAM:** `32,656 MiB - 512 MiB` reserve = **`31.39 GiB`**.
- **FP16 KV Cache (ONLY `6` attention layers × `2` KV heads × `128` hd × `2` (K+V) × `2 B` = `6,144 B/tok = 6.0 KiB/tok`):**
  - `32K` (`32,768` tok): **`0.188 GiB` (`192.0 MiB`)**
  - `128K` (`131,072` tok): **`0.750 GiB` (`768.0 MiB`)**
- **Mamba-2 Recurrent State (`23` layers, constant w.r.t. context length):**
  - SSM FP32 state: `23 × 64 × 64 × 128 × 4 B = 46.0 MiB`; Conv1d FP32 state (`k-1=3`, `6144` ch): `1.62 MiB` → **`47.6 MiB` (`0.046 GiB`) / slot** (+ `47.6 MiB` rollback copy if DFlash2 enabled).

| Quantization | Weight Size | `32K` Total (no DFlash2 / +BF16 DFlash2) | `128K` Total (no DFlash2 / +BF16 DFlash2) | Nominal Free Headroom on `1× 32 GiB B70` (`128K + DFlash2`) | Fits `1× B70`? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`Q4_K_M` (exact `#647` GGUF: `24.73 GB`)** | **`~23.03 GiB`** *(32-elem quant fallbacks on non-divisible rows)* | `24.26 / 25.32 GiB` | `24.83 / 25.88 GiB` (`~25.9 GiB`) | **`~5.5 GiB` nominal** (`31.39 - 25.88`) | **YES (single-slot plausible; NOT multi-slot contract)** |
| **`Q6_K` (`~6.56 bpw`, est. lower bound)** | `~25.9+ GiB` | `27.1 / 28.2+ GiB` | `27.7 / 28.8+ GiB` | `≤ 2.6 GiB` (tight / risky with quant fallbacks) | **MARGINAL (single-slot only)** |
| **`Q8_0` (`~8.5 bpw`)** | `~33.5+ GiB` | `> 34.7 GiB` | `> 35.3 GiB` | OOM (`-3.9+ GiB`) | **NO** (fits `2× B70`) |
| **`BF16` (`16 bpw`)** | `58.82 GiB` | `> 60.0 GiB` | `> 60.6 GiB` | OOM | **NO** (fits `2× B70`) |

*(Exact `128K + DFlash2` sum for the known `#647` `Q4_K_M` artifact: `23.03 GiB` weights + `1.00 GiB` workspace + `0.75 GiB` 128K FP16 KV + `0.0465 GiB` Mamba-2 recurrent state + `~1.01 GiB` BF16 DFlash2 + `0.0465 GiB` rollback copy ≈ **`25.88 GiB` (`~25.9 GiB`)** → **`~5.5 GiB` nominal headroom** on `31.39 GiB` usable `1× B70` VRAM — plausibly fits single-slot `1× B70`, not a multi-slot contract!)*

---

## 5. Honest Stage 1 Verdict

- **Verdict: `STAGE 1 GO` (High Strategic Value; Medium Implementation Effort — Dedicated `nemotron_h` / Mamba-2 TU Required).**
- **Why GO:**
  1. Solid single-slot `1× 32 GiB B70` fit even with the real **`24.73 GB` (`~23.03 GiB`)** `Q4_K_M` artifact (`31.58B` total / `~3.2B` active params, **`6.0 KiB/tok` FP16 KV**, and **`47.6 MiB`** constant Mamba-2 state → `~25.9 GiB` total / **`~5.5 GiB` nominal headroom at `128K`** even WITH BF16 DFlash2 + rollback state loaded; single-slot plausible, not multi-slot guaranteed).
  2. Clean, verified `OpenMDW-1.1` matched DFlash2 drafter (`target_layer_ids = [20, 27, 34, 43, 49]` map directly to physical layers `0..51`) with `4.02 tok/round` published acceptance.
  3. Building one clean `nemotron_h_tu` (Mamba-2 SSD + `relu2` MoE + `M/E/*` pattern dispatch) simultaneously unlocks the entire NVIDIA Nemotron-H family (**Cascade-3**, **Cascade-2**, and **Nemotron-3-Nano-30B-A3B**).
- **Honest engineering gate before Stage 2:** Arcane has no existing Mamba-2 SSD kernel (`nemotron_h` is NOT a variant of `qwen35`/`nemochonk`). Stage 2 must start with a standalone `0-ULP` FP32-reference CPU/GPU Mamba-2 SSD + conv1d + gated-RMSNorm kernel test (`grf=128, spill=0`) before wiring the full 52-layer graph and DFlash2 rollback.
