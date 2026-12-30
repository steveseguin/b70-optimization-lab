# Issue #688 — `Diffuspace/Clover-35B-A3B-Preview` Self-Speculative Diffusion Metadata-Only Intake Screen (Stage 1)

- **Date:** 2026-12-30
- **Issue:** `#688` — Strictly zero-download, zero-remote-code Stage 1 provenance, KV/GDN state byte math, `1× 32 GiB Intel Arc Pro B70` memory/bandwidth fit, and Arcane architectural-delta screen for **`Diffuspace/Clover-35B-A3B-Preview`** (`Diffuspace/Clover-35B-A3B-Preview-GGUF`).
- **Verdict:** **`STAGE 1 CONDITIONAL GO` (LOW PRIORITY / DISJOINT FROM ACTIVE LANES — AR-ONLY PARITY + CPU PREVIEW FIXTURE FIRST; DEFER FULL GPU SELF-SPEC ENGINE UNTIL ECONOMICS & LOSSLESS PARITY ARE PROVEN).**

> [!NOTE]
> **Strictly zero-download, zero-remote-code Stage 1 screen — ZERO `.gguf` or `.safetensors` weights downloaded, ZERO remote Python executed, ZERO GPU benchmarks claimed.** Every dimension, tensor name, checksum, and architectural fact below was verified directly from pinned Hugging Face API/JSON/text metadata, pinned upstream source code (static text inspection only), and Arcane's local source tree ([`gguf.hpp`](../arcane/include/loaders/gguf.hpp), [`engine.hpp`](../arcane/src/engine.hpp), [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp), [`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), [`qwen4_dflash2_host.hpp`](../arcane/src/models/qwen4_dflash2_host.hpp), [`xe2_ops.hpp`](../arcane/include/kernels/norm_hc/xe2_ops.hpp)).

---

## 1. Exact Pinned Provenance, License & Published Artifacts

| Artifact | Pinned Repository / Revision | License | Exact Byte Size / Metadata |
| --- | --- | --- | --- |
| **Upstream HF BF16 Checkpoint** | [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/tree/f306713b0bcb2da81af29cac460663fe0274273f) @ `f306713b0bcb2da81af29cac460663fe0274273f` | **Apache-2.0** (derived from `Qwen/Qwen3.6-35B-A3B`, Copyright 2026 Alibaba Cloud) | `69,322,701,696 B` (`64.56 GiB`, `34,661,350,848` params = `34.66B`), `26` shards + `2` BD-GDN sidecar files (`813` tensors in `model.safetensors.index.json`); text-only |
| **Official GGUF `Q4_K_M`** *(primary B70 candidate)* | [`Diffuspace/Clover-35B-A3B-Preview-GGUF`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF/tree/8391336978e58b1b189e8972da663de6e55be17c) @ `8391336978e58b1b189e8972da663de6e55be17c` | **Apache-2.0** | `22,998,009,248 B` (**`21.42 GiB`** / `23.00 GB`), `imatrix`-calibrated (`clover-imatrix.gguf`), `general.architecture = "clover_moe"`, SHA256 `4d439bb832487fbb91d0a739a5746cf3089bde4137c17050576b24e6dba3539c` |
| **Official GGUF `Q4_0`** | Same pinned revision `8391336978e58b1b189e8972da663de6e55be17c` | **Apache-2.0** | `19,586,909,600 B` (**`18.24 GiB`** / `19.59 GB`), SHA256 `3e2cf14ca47f6e41c251f08237ac79cd37ad81a2ea2a220fff731e34c66930d5` |
| **Official GGUF `Q8_0`** | Same pinned revision `8391336978e58b1b189e8972da663de6e55be17c` | **Apache-2.0** | `37,863,343,264 B` (**`35.26 GiB`** / `37.86 GB` — **exceeds `1× 32 GiB B70`**), SHA256 `834529e7aae000305ae94656782726bcf0ed77976f95a56383447d8903afddab` |
| **Upstream Reference Engines** | [`DiffuSpace/dllm.cpp @ 1a9fed72`](https://github.com/DiffuSpace/dllm.cpp/tree/1a9fed72beb18d69b01f11d8ad5db5c7aa99733f) (MIT); [`llama.cpp #31306`](https://github.com/ggml-org/llama.cpp/pull/31306) (AR-only); [`SGLang #46927 @ 64e8e4bd`](https://github.com/sgl-project/sglang/pull/46927); [`Strata-dllm @ 78c90841`](https://github.com/BoomMccloud/Strata-dllm/tree/78c9084156fa895c28abe588b7c73b3c13f33dde) | MIT / Apache-2.0 | Technical report: [`arXiv:2611.24636v1`](https://arxiv.org/abs/2611.24636v1). **Verify file SHA256 against `SHA256SUMS` before any approved Stage 2 download.** |

### Exact `config.json` & `generation_config.json` Specification

Verified directly from `config.json` and `generation_config.json` at revision `f306713b`:

- **Architecture family:** `architectures = ["CloverMoeModelLM"]`, `model_type = "clover_moe"`, `dtype = "bfloat16"`, `mamba_ssm_dtype = "float32"`, text-only (no vision/audio encoder).
- **Trunk & Vocab:** `num_hidden_layers = 40`, `hidden_size = 2048`, `vocab_size = 248,320`, `tie_word_embeddings = false`, `rms_norm_eps = 1e-6`, `max_position_embeddings = 131,072` (`128K` hard prompt+output ceiling — **disqualifies the lab's `~265K` chat-recap test at its original length**).
- **3:1 Hybrid Layer Pattern (`full_attention_interval = 4`):**
  - **`30` Gated DeltaNet (`linear_attention`) layers:** indices `0,1,2, 4,5,6, 8,9,10, ..., 36,37,38`.
  - **`10` Gated Full-Attention (`full_attention`) layers:** indices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`.
- **Full-Attention Dimensions (`10` layers):** `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`, `attn_output_gate = true` (`q_proj` emits `2 × 16 × 256 = 8192` for `[Q; gate]`), `attention_bias = false`, `q_norm`/`k_norm` RMSNorm (`dim=256`), partial RoPE `partial_rotary_factor = 0.25` (`rope_dim = 64`), `rope_theta = 10,000,000`.
- **Gated DeltaNet (`linear_attention`) Dimensions (`30` layers):** `linear_num_key_heads = 16`, `linear_key_head_dim = 128` (`qk_dim = 2048`), `linear_num_value_heads = 32`, `linear_value_head_dim = 128` (`v_dim = 4096`), `conv_dim = 2 × 2048 + 4096 = 8192`, `linear_conv_kernel_dim = 4`.
- **Sparse MoE FFN (all `40` layers):** `num_experts = 256`, `num_experts_per_tok = 8`, `moe_intermediate_size = 512`, `hidden_act = "silu"` (SwiGLU), `num_shared_experts = 1`, `shared_expert_intermediate_size = 512` (sigmoid-gated via `shared_expert_gate.weight`).
- **Diffusion / Preview Config:** `block_size = 32`, `mask_token_id = 151669`, `moe_block_coreset_enabled = true`, `moe_block_coreset_top_p = 0.9` (preview-only routing-mass coreset), `denoising_config = {"algorithm": "low_confidence", "threshold": 0.95}`.
- **Published Generation & Penalty Controls (`generation_config.json`):** `bos_token_id = 248044`, `eos_token_id = [248046, 248044]`, `max_new_tokens = 24576`, `presence_penalty = 0.9`, `frequency_penalty = 0.0`, `repetition_penalty = 1.05`, `dllm_length_penalty = 10.0` (ramp `8192..16384`), `dllm_think_end_bias = 10.0` (ramp `4096..8192`, `dllm_think_end_token_id = 248069`).

---

## 2. Exact Layer Breakdown, Parameter Split & KV / GDN State Byte Math

### A. Exact Parameter & Active-Weight Breakdown

Summing every tensor from `config.json` yields **`34,661,350,848` parameters (`34.661B`)**, matching HF's `gguf.total` (`34,661,350,848`) and BF16 `total_size` (`69,322,701,696 B`) exactly:

- **Routed MoE experts (`40L × 256 × 3 × 512 × 2048`):** `32.212B` params (**`92.9%` of total model weights**); at `M=1` (`top-8`), `1.007B` routed params are active per token.
- **Always-active dense trunk + shared experts + untied `lm_head` (`10L` full-attn + `30L` GDN + `40L` shared expert/router + `lm_head`):** `1.940B` params (`+0.509B` `embed_tokens` lookup).
- **Total active parameters at `M=1`:** **`2.947B`** (`~3B` active).
- **Clover-specific BD-GDN preview parameters (`30L`):** `conv_right_weight` (`30 × 8192 × 3 = 737,280` params; `1,478,024 B` BF16 sidecar / **`2.8125 MiB` F32** in GGUF) + `bd_softmax_{logit_scale, history_bias, history_c}` (`30 × 3 × 32 = 2,880` params; `15,584 B` sidecar / **`0.011 MiB` F32** in GGUF) = **`2.82 MiB` total** in VRAM.

### B. Exact Full-Attention KV Cache Math (`10` Full-Attention Layers)

- **FP16 KV (`Lossless` mainline):** `10 layers × 2 (K+V) × 2 KV heads × 256 head_dim × 2 B` = **`20,480 B/tok/seq` (`20.00 KiB/tok/seq`)**.
- **Q8_0 KV (`qwen35_graph.hpp` layout — `int8[512]` + `fp16[16]` block-32 scales = `544 B` per K or V per layer):** `10 layers × 2 (K+V) × 544 B` = **`10,880 B/tok/seq` (`10.625 KiB/tok/seq`, `0.531×` FP16)**.

| Context Length (`S=1`) | FP16 KV Bytes (`10L`) | Q8_0 KV Bytes (`10L`) | Notes |
| --- | ---: | ---: | --- |
| `4,096` (`4K`) | `80.00 MiB` (**`0.078 GiB`**) | `42.50 MiB` (**`0.042 GiB`**) | Minimal KV footprint |
| `16,384` (`16K`) | `320.00 MiB` (**`0.313 GiB`**) | `170.00 MiB` (**`0.166 GiB`**) | Matches `#688` shape-only comment |
| `32,768` (`32K`) | `640.00 MiB` (**`0.625 GiB`**) | `340.00 MiB` (**`0.332 GiB`**) | Primary single-card benchmark point |
| `131,072` (`128K` max) | `2,560.00 MiB` (**`2.500 GiB`**) | `1,360.00 MiB` (**`1.328 GiB`**) | Published prompt+output ceiling |

### C. Exact GDN Recurrent State & Self-Spec Rollback Math (`30` Linear-Attention Layers)

Per `config.json` (`mamba_ssm_dtype = "float32"`) and [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L1479-1480`, `L2924-2928`):

- **`conv_state` (FP32, `[conv_dim=8192, k-1=3]`):** `8192 × 3 × 4 B = 98,304 B/layer` → `30` layers = **`2.8125 MiB/slot`**.
- **`ssm_state` (FP32, `[H_v=32, V=128, K=128]`):** `32 × 128 × 128 × 4 B = 2.00 MiB/layer` → `30` layers = **`60.00 MiB/slot`**.
- **Committed GDN state per active sequence slot (FP32):** **`65,863,680 B = 62.8125 MiB` (`0.0613 GiB/slot`)** — constant w.r.t. context length. *(An FP16 SSM state would drop this to `32.81 MiB/slot`, but FP32 is mandatory for lossless target parity.)*
- **Self-Speculative Verification Rollback Overhead (`S=1`):**
  - **Arcane `DC-GDN` alt-state + saved replay inputs (`conv_alt`, `ssm_alt`, `rp_qkv[W,8192]`, `rp_g[W,32]`, `rp_beta[W,32]`):** `62.81 MiB` + `30 × W × 8256 × 4 B` = **`66.59 MiB` (`W=4`)**, **`70.37 MiB` (`W=8`)**, **`77.93 MiB` (`0.076 GiB`, `W=16`)**, **`93.05 MiB` (`0.091 GiB`, `W=32`)**.
  - **Upstream `dllm.cpp` per-step rollback ring (`SPEC_SELF_ROLLBACK=1`, `W+1` state slots):** `(W+1) × 62.81 MiB` = **`314 MiB` (`W=4`)**, **`565 MiB` (`W=8`)**, **`1,068 MiB` (`1.043 GiB`, `W=16`)**, **`2,073 MiB` (`2.024 GiB`, `W=32`)**.
  - **Preview-pass KV cache overhead:** **`0 B` extra full-length KV** if preview temporarily writes `[pos0, pos0+W)` into the target KV buffer (requiring `pos0 + W <= max_ctx`) and verification overwrites `[pos0, pos0+W)` without ever mutating `[0, pos0)`.

---

## 3. Exact `1× 32 GiB Intel Arc Pro B70` VRAM Fit & Bandwidth Economics

### A. Static `1× 32 GiB B70` VRAM Fit Table (`32K` & `128K`, `S=1` and Multi-Slot)

- **Usable `1× 32 GiB B70` budget:** Realistic usable budget **`30.50–31.00 GiB`** after Intel Level Zero / driver / allocator fragmentation overhead (Arcane's hard nominal ceiling is `32,656 - 512 MiB = 31.39 GiB`).
- **Workspace / activation / logits / XMX-pool budget:** Audited from [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L1655-1715`): base static tensor scratch at `prefill_chunk=256` is `66.3 MiB` (`131.7 MiB` at `512`), plus `W=16` verify logits (`15.2 MiB`; `30.3 MiB` at `W=32`), XMX BF16 activation-split pool (`~32 MiB`), GQA split-K workspace (`~16–64 MiB`), and SYCL/L0 runtime & planner headroom → conservatively budgeted at **`1.25 GiB` (`S=1`)** and **`1.50 GiB` (multi-slot)**.

| Configuration (`1× 32 GiB B70`, Static Estimate) | Weights | KV Cache | GDN State | Spec Rollback | Workspace Est. | **Total VRAM** | **Margin vs `30.5–31.0 GiB`** | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Q4_K_M` · `S=1` · `32K` · FP16 KV · AR-only** | 21.42 GiB | 0.63 GiB | 0.06 GiB | 0.00 GiB | 1.25 GiB | **23.35 GiB** | **`+7.15..+7.65 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=1` · `32K` · FP16 KV · Self-Spec DC-GDN (`W=16`)** | 21.42 GiB | 0.63 GiB | 0.06 GiB | 0.08 GiB | 1.25 GiB | **23.43 GiB** | **`+7.07..+7.57 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=1` · `32K` · FP16 KV · Self-Spec Ring (`W=16`)** | 21.42 GiB | 0.63 GiB | 0.06 GiB | 1.04 GiB | 1.25 GiB | **24.40 GiB** | **`+6.10..+6.60 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=1` · `32K` · Q8_0 KV · Self-Spec DC-GDN (`W=16`)** | 21.42 GiB | 0.33 GiB | 0.06 GiB | 0.08 GiB | 1.25 GiB | **23.14 GiB** | **`+7.36..+7.86 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=1` · `128K` · FP16 KV · AR-only** | 21.42 GiB | 2.50 GiB | 0.06 GiB | 0.00 GiB | 1.25 GiB | **25.23 GiB** | **`+5.27..+5.77 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=1` · `128K` · FP16 KV · Self-Spec DC-GDN (`W=16`)** | 21.42 GiB | 2.50 GiB | 0.06 GiB | 0.08 GiB | 1.25 GiB | **25.31 GiB** | **`+5.19..+5.69 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=1` · `128K` · FP16 KV · Self-Spec Ring (`W=16`)** | 21.42 GiB | 2.50 GiB | 0.06 GiB | 1.04 GiB | 1.25 GiB | **26.27 GiB** | **`+4.23..+4.73 GiB`** | **FITS** |
| **`Q4_K_M` · `S=1` · `128K` · Q8_0 KV · Self-Spec DC-GDN (`W=16`)** | 21.42 GiB | 1.33 GiB | 0.06 GiB | 0.08 GiB | 1.25 GiB | **24.13 GiB** | **`+6.37..+6.87 GiB`** | **FITS CLEANLY** |
| **`Q4_K_M` · `S=4` · `32K` · FP16 KV · AR-only** | 21.42 GiB | 2.50 GiB | 0.25 GiB | 0.00 GiB | 1.50 GiB | **25.66 GiB** | **`+4.84..+5.34 GiB`** | **FITS** |
| **`Q4_K_M` · `S=8` · `32K` · FP16 KV · AR-only** | 21.42 GiB | 5.00 GiB | 0.49 GiB | 0.00 GiB | 1.50 GiB | **28.41 GiB** | **`+2.09..+2.59 GiB`** | **TIGHT (AR only)** |
| **`Q4_K_M` · `S=8` · `32K` · Q8_0 KV · AR-only** | 21.42 GiB | 2.66 GiB | 0.49 GiB | 0.00 GiB | 1.50 GiB | **26.07 GiB** | **`+4.43..+4.93 GiB`** | **FITS** |
| **`Q4_K_M` · `S=4` · `128K` · Q8_0 KV · AR-only** | 21.42 GiB | 5.31 GiB | 0.25 GiB | 0.00 GiB | 1.50 GiB | **28.48 GiB** | **`+2.02..+2.52 GiB`** | **TIGHT (AR only)** |
| **`Q4_K_M` · `S=4` · `128K` · FP16 KV · AR-only** | 21.42 GiB | 10.00 GiB | 0.25 GiB | 0.00 GiB | 1.50 GiB | **33.16 GiB** | **`-2.66..-2.16 GiB`** | **SPILLS / OOM** |
| **`Q4_K_M` · `S=8` · `128K` · FP16 KV · AR-only** | 21.42 GiB | 20.00 GiB | 0.49 GiB | 0.00 GiB | 1.50 GiB | **43.41 GiB** | **`-12.91..-12.41 GiB`** | **SPILLS / OOM** |
| **`Q4_0` · `S=1` · `128K` · FP16 KV · Self-Spec DC-GDN (`W=16`)** | 18.24 GiB | 2.50 GiB | 0.06 GiB | 0.08 GiB | 1.25 GiB | **22.13 GiB** | **`+8.37..+8.87 GiB`** | **FITS (+3.2 GiB vs Q4_K_M)** |
| **`Q8_0` · any context** | 35.26 GiB | `≥0.63 GiB` | 0.06 GiB | — | 1.25 GiB | **`≥37.2 GiB`** | **`<-6.2 GiB`** | **NO-GO ON `1× B70`** |

> [!WARNING]
> **Honest multi-slot & headroom caveats:** (1) `S=1` fits comfortably at both `32K` and `128K` on `1× 32 GiB B70` with all `256` experts resident (which Strata `#11379` notes is a prerequisite for exact self-spec); (2) `S=8 × 32K` FP16 KV (`28.41 GiB`) leaves only `~2.1–2.6 GiB` margin — adding `8` slots of self-spec rollback rings would immediately spill, and `S=4 × 128K` FP16 KV (`33.16 GiB`) or `S=8 × 128K` FP16 KV (`43.41 GiB`) **hard-OOM** on `1× B70`; (3) `Q4_K_M` repacking (`B70_QWEN35_PLANAR` or MoE panel copies like `dllm.cpp`'s `repack_experts`) must be in-place or bounded — duplicating the `~19 GiB` MoE banks on `1× B70` is impossible.

### B. Bandwidth & Compute Reality Check: Shared Storage ≠ Free Second Pass (`W = 4 / 8 / 16`)

Clover eliminates separate draft weights (`0 GiB` extra VRAM vs `~0.5–1.0 GiB` for DFlash-2), **but every self-speculative round executes TWO full 40-layer MoE forward passes** (one bidirectional preview over `[pending, MASK×(W-1)]`, one causal verify over `[pending, draft_1..draft_{W-1}]`), plus GDN partial-accept replay when `commit < W`.

Using `Q4_K_M` effective averages (`~4.75 bpw` MoE experts → `~74.7 MB` per unique expert across `40` layers; `~7.0 bpw` dense trunk + shared expert + untied `lm_head` → `~1.70 GB/pass`):

| Width `W` (`1` pending + `W-1` drafts) | Expected Unique Experts / Layer (`corr` .. `uniform`) | Single-Pass Weight Traffic | **Two-Pass Round Traffic** (Preview + Verify) | **Traffic Ratio vs `M=1` AR (`~2.30 GB/tok`)** | Min Committed Tokens/Round to Break Even on Weight BW |
| --- | :---: | ---: | ---: | ---: | ---: |
| **`W = 1` (AR baseline)** | `8.0` | `~2.30 GB` | `2.30 GB` (1 pass) | `1.00×` | `1.0` |
| **`W = 4`** (`3` drafts) | `~19.3 .. 30.5` | `~3.14 .. 3.98 GB` | **`~6.27 .. 7.96 GB`** | **`2.73× .. 3.46×`** | **`≥ 2.7 .. 3.5` / `4` max** |
| **`W = 8`** (`7` drafts) | `~32.7 .. 57.4` | `~4.14 .. 5.99 GB` | **`~8.28 .. 11.98 GB`** | **`3.60× .. 5.21×`** | **`≥ 3.6 .. 5.2` / `8` max** |
| **`W = 16`** (`15` drafts) | `~55.0 .. 102.0` | `~5.81 .. 9.32 GB` | **`~11.61 .. 18.63 GB`** | **`5.05× .. 8.10×`** | **`≥ 5.1 .. 8.1` / `16` max** |

*(Notes: `uniform` = coupon-collector `256 × (1 - (1 - 8/256)^W)`; `corr` = 50% token-routing overlap. Preview-only `moe_block_coreset_top_p = 0.9` can trim unique experts during the preview pass, and identical `[MASK]` inputs correlate strongly in early layers, which shifts preview toward the lower end — **but exact lossless verification MUST run all 8 unpruned experts per token!** By contrast, a small dedicated drafter like `Qwen4` + `DFlash-2` pays only ONE target MoE verify pass plus a tiny 5-layer dense drafter pass. This bandwidth asymmetry is why Clover's `dllm.cpp` HTTP server defaults to lossy `6`-expert verification + entropy-threshold acceptance to chase headline tok/s.)*

---

## 4. Exact Architectural Delta vs Arcane's Existing `qwen35` & `qwen4` Loaders / Graphs

Audited directly against [`gguf.hpp`](../arcane/include/loaders/gguf.hpp), [`engine.hpp`](../arcane/src/engine.hpp), [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp), [`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), [`qwen4_dflash2_host.hpp`](../arcane/src/models/qwen4_dflash2_host.hpp), and [`xe2_ops.hpp`](../arcane/include/kernels/norm_hc/xe2_ops.hpp).

### A. Are There Any Custom Diffusion Head / Mask Token / Step-Scheduler Tensors?

- **NO separate diffusion head, NO timestep/noise-schedule embeddings, NO separate draft-model weights.** Both preview and causal verification share the exact `token_embd.weight` and untied `output.weight` (`[2048, 248320]`).
- **YES — exactly `4` custom per-GDN-layer tensors (`120` tensors across `30` GDN layers, `2.82 MiB` F32) + `3` GGUF metadata keys:**
  - Tensors (`dllm.cpp` current names vs legacy Clover GGUF aliases):
    1. `blk.{il}.ssm_conv1d_right` *(legacy: `ssm_conv1d.weight_right`)* — shape `[3, 8192]` F32 (learned right-side convolution taps for `distance = 1..3`, V-head-reordered to match GGUF GDN layout).
    2. `blk.{il}.ssm_bd_logit_scale` *(legacy: `ssm_bd_logit_scale.weight`)* — shape `[32]` F32 (init `10.0`, V-head-reordered).
    3. `blk.{il}.ssm_bd_history_bias` *(legacy: `ssm_bd_history.bias`)* — shape `[32]` F32 (init `5.0`, V-head-reordered).
    4. `blk.{il}.ssm_bd_history_c` *(legacy: `ssm_bd_history.weight`)* — shape `[32]` F32 (init `1.0`, V-head-reordered).
  - Metadata keys: `tokenizer.ggml.mask_token_id` (`151669`), `clover_moe.ssm.bd_reference_block_size` (`32`, legacy `clover_moe.block_size`), `clover_moe.expert_block_coreset_top_p` (`0.9`).
- **CRITICAL UPSTREAM TRAP (`llama.cpp #31306` vs `dllm.cpp`):** Merged upstream `llama.cpp #31306` (`conversion/clover.py`) **explicitly strips all `4` BD-GDN tensors** (AR-only)! And legacy early Clover GGUF exports stored raw `A_log` instead of normalized `-exp(A_log)` in `blk.{il}.ssm_a` (structurally detectable in `dllm.cpp/src/models/clover-moe.cpp` by checking legacy vs current BD-GDN tensor names — never guess from tensor values!).

### B. Subsystem-by-Subsystem Code & Kernel Delta Table

| Subsystem | Clover (`clover_moe`) Requirement | Closest Existing Arcane Code | Exact Delta Required |
| --- | --- | --- | --- |
| **1. Weight & Config Loader (AR Backbone)** | `general.architecture = "clover_moe"`, `40L` `3:1` GDN+Full-Attn (`16Q/2KV HD=256`, `rope_dim=64`), `256` top-`8` MoE + sigmoid-gated shared expert. Identical trunk math to `Qwen3.6-35B-A3B` (`qwen35moe`), **not** `qwen4exp` (no HC-4, no PLE, no QSA indexer, no `blk.40` MTP). | [`gguf.hpp`](../arcane/include/loaders/gguf.hpp) (`L724`, `L765-777`), [`engine.hpp`](../arcane/src/engine.hpp) (`L335`), [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L1372-1595`) | **Small delta for AR-only:** Add `"clover_moe"` arch branch in `gguf.hpp` (`rope_neox`, `layer_is_recurrent`) and `engine.hpp`; parse `mask_token_id`, `bd_reference_block_size`, `expert_block_coreset_top_p`; detect legacy-vs-current BD-GDN tensor names & normalize legacy `A_log -> -exp(A_log)` once at load; fail closed if self-spec requested on an AR-only GGUF missing the `4` BD-GDN tensors. |
| **2. Preview GDN Right-Conv (`bd_gdn_conv1d`)** | Causal left conv reading committed `conv_state` (**read-only — never mutated!**) PLUS learned right taps `conv_right_weight[:, d-1]` for `d = 1..min(3, W-1)` across the `W`-token draft block, followed by SiLU. | [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L4299`: `launch_conv1d_silu_split` is strictly causal & mutates `conv_state`) | **Net-new kernel:** `launch_bd_gdn_conv1d_silu_split` reading read-only `conv_state` + `ssm_conv1d` (left) + `ssm_conv1d_right` (right within block `[0..W)`) without touching committed `conv_state`. |
| **3. Preview GDN Bidirectional Attention (`bd_gdn_local_memory`)** | **HUGE structural difference from causal GDN:** In preview mode (`preview=True`), the `30` GDN layers do **NOT** run recurrent delta updates! Instead they run **intra-block bidirectional softmax attention** over `L2`-normalized `(Q, K)` (`[W, W]`) scaled by `ssm_bd_logit_scale`, augmented with a **read-only clean-state history bucket** (`history_logit = history_bias + history_c * log(W / 32.0)`, value = `q @ clean_ssm_state`), ignoring `beta` and leaving `ssm_state` untouched! | [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L4299-4312`: `launch_gdn_step` / `GdnPrefillSlm128Kernel` / `GdnXmxSeqKernel` are strictly causal delta recurrences) | **Net-new kernel:** `launch_bd_gdn_local_memory` (`32` V-heads, `16` K-heads repeated `2×`, `S=128`, `W ∈ {4,8,16,32}`), reading committed `ssm_state` read-only (`0` state mutation!) and producing `[W, 32, 128]` into existing `launch_gated_rmsnorm_silu`. |
| **4. Full-Attention Bidirectional Block Mask (`10` layers)** | During preview (`[pending, MASK×(W-1)]` at `[pos0, pos0+W)`), all `W` rows attend to **all `[0, pos0 + W)`** (causal prefix + bidirectional intra-block), without advancing `cur_pos`. | [`xe2_ops.hpp`](../arcane/include/kernels/norm_hc/xe2_ops.hpp) (`L2686-2760`: `launch_gqa_attn_impl` FA-XMX, flash-decode-256, and split-K all hardcode causal bound `pos0 + m + 1`) | **Net-new non-causal mask flag/kernel path:** Support `t_end = pos0 + W` for all `m ∈ [0, W)` on `HD=256`, `16Q/2KV` (`W ≤ 32`); temporarily write preview K/V at `[pos0, pos0+W)` (checking `pos0 + W <= max_ctx`) and never advance `cur_pos`. |
| **5. Causal Verify & GDN Rollback / Replay** | After preview proposes `W-1` drafts, verify runs a **strictly causal** pass over `[pending, draft_1..draft_{W-1}]` (`W` rows). On full accept (`commit = W`), keep updated state; on partial/zero accept (`1 ≤ commit < W`), roll back GDN `conv_state`/`ssm_state` to `pos0 + commit` and discard KV `[pos0 + commit, pos0 + W)`. | [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L392-398`, `L2920-2930`, `L3158-3172`): **ALREADY implements DC-GDN verify/rollback!** Writes verify to `conv_alt`/`ssm_alt`, saves `rp_qkv`/`rp_g`/`rp_beta`, swaps pointers on full accept, and replays `[0, commit)` on partial accept — but hardcoded to `VR = Qwen35Mtp::MAX_DRAFT + 1 = 5`! | **Medium reuse / generalization:** Decouple DC-GDN allocation from `attach_mtp_source()` and generalize `VR` from `5` to `W` (`16` or `32` → only `78–93 MiB` total vs `1.04–2.02 GiB` for a `W+1` rollback ring!). Verify `GdnPass::Replay` bit-exactness across `commit ∈ [1, W-1]`. *(Unlike [`qwen4_dflash2_host.hpp`](../arcane/src/models/qwen4_dflash2_host.hpp) & [`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), no separate drafter graph, feature tap concatenation, or `TOPK=16` selector lattice is needed.)* |
| **6. Preview MoE Coreset & Generation Penalties** | Preview optionally restricts block routing via `moe_block_coreset_top_p = 0.9` (cumulative routing-mass subset across the `W` tokens). `generation_config.json` enables repetition/presence penalties + soft `dllm_length_penalty` & `dllm_think_end_bias` ramps on committed response tokens only. | [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`L2678-2685`: standard per-token `launch_moe_route` top-`8`; no block coreset, no `dllm_*` ramp penalties) | **New preview-only router filter + penalty hooks:** Implement `coreset_top_p` **strictly inside preview only** (NEVER during lossless verify!); apply response penalties only to committed output tokens (never prompt or rejected drafts). |

### C. Exact Verification & Acceptance Semantics (Lossless vs Approximate)

- **Mainline Lossless Contract (mandatory for Stage 2 admission):**
  - **Preview pass (`causal = false`):** Runs on `[pending, MASK×(W-1)]` at `pos0` with read-only committed `conv_state`/`ssm_state` and non-advancing KV; may use `moe_block_coreset_top_p = 0.9` because preview proposals do not alter target verification math.
  - **Verify pass (`causal = true`):** Runs on `[pending, draft_1..draft_{W-1}]` from the exact same committed prefix state at `pos0` with **all `8` routed experts**, **no coreset pruning**, **FP16 KV**, **FP32 GDN state & accumulation**, and identical `VerifyScope` kernel arithmetic as AR decode (`M=1`).
  - **Acceptance rule:** Causal verify row `j` predicts token `j+1`. Accept consecutive proposals `draft_1..draft_n` iff `argmax(logits_verify[j]) == draft_{j+1}` (exact greedy match), then emit `draft_1..draft_n` plus the verifier's token `argmax(logits_verify[n])` (yielding `commit = n + 1 ∈ [1, W]` tokens), commit KV/GDN state at `pos0 + commit`, and make `argmax(logits_verify[n])` the next round's `pending` token.
- **Explicit Separation of Lossy / Approximate Modes (DO NOT report as lossless!):**
  - `dllm.cpp` HTTP server defaults (`SPEC_SELF_VERIFY_EXPERTS = 6` + entropy-threshold acceptance `p(draft) >= min(0.9, 0.6 * exp(-H))`) and `SGLang #46927`'s reported `450.59 tok/s` MATH500 threshold mode **alter target token IDs even at temperature 0**.
  - Upstream `SGLang #46927` also notes its exact mode is not yet bit-identical to plain AR due to kernel batch-vs-1 numerical drift — Arcane's `VerifyScope` + `DC-GDN` replay contract must explicitly test **bit-identical token IDs and recurrent/KV states** against same-checkpoint AR under identical arithmetic.
  - Sampled (`T > 0`) speculative verification or tree drafting requires a separate lossless rejection-sampling proof and is out of scope for initial intake.

---

## 5. Honest Stage 1 Verdict & Concrete Stage 2 Gating Criteria

- **Verdict:** **`STAGE 1 CONDITIONAL GO` (Low Priority / Strictly Disjoint from Active `Qwen4` & `Inkling` Lanes; AR-Only + CPU Preview Fixture First; Defer Full GPU Self-Spec Integration Pending Gate Proof).**

### Why Conditional GO (Neither Unconditional GO Nor Hard Reject)

1. **Clean fit & license:** Apache-2.0, `Q4_K_M` (`21.42 GiB`) fits **`1× 32 GiB B70`** at `S=1` across **`32K` (`23.43 GiB`, `+7.1–7.6 GiB` margin)** and **`128K` (`25.31 GiB`, `+5.2–5.7 GiB` margin)** with FP16 KV and `DC-GDN` rollback (`78 MiB`), requiring zero separate draft weights.
2. **High AR-backbone reuse, non-trivial self-spec delta:** The AR trunk is structurally identical to Arcane's `qwen35moe` (`Qwen35Graph`), and `DC-GDN` verify/replay already exists (`MAX_DRAFT=4` → generalize to `16/32`), **but** self-speculative preview still requires 3 net-new GPU kernels (`bd_gdn_conv1d`, `bd_gdn_local_memory`, non-causal full-attn block mask) plus preview coreset and penalty wiring.
3. **Unproven lossless B70 economics:** Two full 40-layer MoE passes per round (`~11.6–18.6 GB/round` at `W=16` vs `~2.3 GB/tok` AR) mean exact lossless self-spec needs **`≥ 5–8+` committed tokens/round** just to beat same-model AR — and must still compete on time-to-correct against already-shipped `1× B70` `Qwen4-35B-A3B` XeBit4 + `DBlaze-FT` (`1,026.5` agg tok/s at `c8`) and `Inkling` lanes.

### Concrete, Falsifiable Stage 2 Gates (Strictly Disjoint from Active Lanes)

- **Gate 2A — Pinned Acquisition & AR-Only Target Parity (`1× B70`):**
  1. Download only `Clover-35B-A3B-Preview-Q4_K_M.gguf` (`@ 8391336978e58b1b189e8972da663de6e55be17c`) and verify SHA256 `4d439bb832487fbb91d0a739a5746cf3089bde4137c17050576b24e6dba3539c`.
  2. Wire `"clover_moe"` into [`gguf.hpp`](../arcane/include/loaders/gguf.hpp), [`engine.hpp`](../arcane/src/engine.hpp), and [`qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (AR-only, FP16 KV, FP32 GDN, `legacy_a_log` structural check) and verify **exact AR token-ID parity** and measured peak VRAM at `c1 / 16K / 32K / 128K` against pinned `dllm.cpp @ 1a9fed72` (`SPEC_SELF_WIDTH=0`, biases `0`).
- **Gate 2B — Isolated CPU Reference Fixture for Preview + Exact Rollback:**
  1. Build a host-only CPU unit fixture covering `bd_gdn_conv1d`, `bd_gdn_local_memory`, bidirectional block-causal full attention, `W ∈ {4, 8, 16}`, full accept, partial accept, zero accept, suffix rejection, `DC-GDN` replay, EOS mid-block, slot reset, and cancel/failure safety.
  2. Require **100% exact greedy token-ID match and post-step GDN/KV state match** against same-checkpoint AR under identical FP32 arithmetic with all `8` experts and no entropy/coreset shortcut on the verifier.
- **Gate 2C — Matched Single-B70 A/B/B/A Economic Proof (before any mainline engine merge):**
  1. Run matched repeated A/B/B/A on `1× B70` at `4K / 16K / 32K` across code edits, JSON, math, free-form, and real long-context tasks (≤ `128K` total; never compare on the `265K` recap length).
  2. Record TTFT, p95 ITL, `proposed / accepted / committed` per round, separate preview vs verify vs replay time, peak VRAM, GPU faults (`0` required), and completed-task accuracy.
  3. **Stop / Reject for mainline merge** if exact lossless self-spec fails to materially beat same-model AR (extra MoE pass dominates) OR fails to show a material time-to-correct / VRAM-headroom advantage over existing `Qwen4` + `DBlaze-FT` and `Inkling` baselines. Report any `6`-expert or entropy-threshold experiments strictly as **approximate research only**.
