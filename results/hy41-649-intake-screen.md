# Issue #649 — `tencent/Hy4.1-flash` + `DFly2.1` Metadata-Only Intake Screen (Stage 1)

**Date:** 2026-12-30  
**Scope:** Strictly **zero weight downloads** and **zero remote code execution**. Verified directly from pinned Hugging Face API/JSON/LICENSE/README metadata and Arcane's local source tree ([`arcane/src/models/model_factories.hpp`](../arcane/src/models/model_factories.hpp), [`arcane/src/models/deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp)).

---

## 1. Pinned Artifacts & License Nuance (**Non-OSI `Tencent Hy License 1.0`**)

| Artifact | Pinned Repo / Revision | License | Exact Size / Notes |
| :--- | :--- | :--- | :--- |
| **Base BF16 Multimodal** | `tencent/Hy4.1-flash` @ `e08355106a4203e212bc512c809912a28d2509ff` | **Tencent Hy License 1.0 (`other`)** | `440.55 GB` (`410.29 GiB`, `132` shards; shard 1 alone `29.51 GiB` Engram/dense) |
| **Official INT4** | `tencent/Hy4.1-flash-INT4` @ `511b3709fccd1889fbc2f5abb8b957fbdbaf1872` | **Tencent Hy License 1.0** | `132` shards (`shard 1 = 29.51 GiB`, `shards 2..132 ≈ 1.16 GiB` each) |
| **Official AngelSlim GGUFs** | `AngelSlim/Hy4.1-flash-GGUF` @ `dae81fd333b6400ea9db8749f980235fa92946fe` | Inherits Tencent Hy License 1.0 | `Q4_K_M`: `97.78 + 59.01 GiB` (`156.79 GiB`); `Q3_K`: `85.69 + 59.01 GiB`; `IQ2_CH`: `58.43 + 59.01 GiB`; `mmproj-bf16`: `0.973 GiB` |
| **Extracted DFly2.1 Drafter** | `ryugyosoft/Hy4.1-flash-DFly2.1-GGUF` @ `af3ccdda5ca54553e72ec589cfd33caade5eef89` | **Tencent Hy License 1.0** | `dfly-Hy4.1-flash-IQ4_XS.gguf`: `0.848 GiB` (extracted directly from built-in DFly2.1 in `tencent/Hy4.1-flash`) |

> **Critical Licensing Nuance (`Tencent Hy License 1.0` — NOT OSI Open Source):**
> Although derived from Apache-2.0, **Section 10** adds commercial Model-as-a-Service ("MaaS") restrictions for products/services exceeding **100 million Monthly Active Users (MAU)** (with an internal-use carve-out in Section 10.3). It explicitly states *"This License is not the Apache License, Version 2.0"*. Safe for personal/internal/local research & benchmarking, but **not OSI-approved Apache-2.0** — must be flagged before any commercial redistribution or hosted MaaS deployment.

---

## 2. Exact Architecture & Diff vs Arcane (`HYV4FlashForConditionalGeneration`)

Verified from `tencent/Hy4.1-flash/config.json`:
- **Total layers (`42`):** `1` leading dense layer (`mlp_layer_types[0] = "dense"`, `intermediate_size = 13824`) + **`41` sparse MoE layers** (`512` routed experts, `num_experts_per_tok = 16`, `moe_intermediate_size = 1536`, `1` shared expert, `swiglu_limit = 10.0`, sigmoid + `moe_router_enable_expert_bias`, `routed_scaling_factor = 3.998`).
- **Hybrid Attention (`12` DSA + `30` SWA-512):**
  - `12` DeepSeek Sparse Attention (`deepseek_sparse_attention`) layers (`32` Q heads, `kv_lora_rank = 512`, `q_lora_rank = 1024`, `qk_nope = 192`, `qk_rope = 64`, `v_head_dim = 256`, **`gated_mla = true`**, `use_compressed_indexer = true` with `4×` gated key pooling & `index_topk = 2048`, `learnable_sink = true`, `sandwich_norm = true`, `rope_theta = 10M`).
  - `30` Sliding-Window Attention (`sliding_attention`) layers (`sliding_window = 512`, `swa_num_attention_heads = 64`, `swa_qk_nope = 192`, `swa_qk_rope = 64`, `swa_v_head_dim = 256`, `rope_theta = 10K`).
- **Hyper-Connections & Engram:**
  - `enable_ihc = true` (`hc_mult = 4`, `hc_magnitude = 2.0`).
  - **4 Engram layers** (`engram_layer_ids = [2, 12, 22, 32]`, `engram_max_ngram_size = 3`, `engram_n_head_per_ngram = 8`, `engram_n_embed_per_ngram = 768`, `~10.31M` prime-sized hash vocab/head → **`59.01 GiB` GGUF shard 2** in AngelSlim GGUFs; stays NVMe-paged like DeepSeek-V4.1!).
- **Vision & Context:** `max_position_embeddings = 1048576` (`1M`), `vocab_size = 120832`, interleaved M-RoPE `[12, 10, 10]`, ViT `1152`-dim AnyRes (`0.973 GiB` BF16 `mmproj`).
- **DFly2.1 Speculative Drafter (built into base checkpoint):** `block_size = 6` (`1` anchor + `5` draft tokens); each draft layer reads the target's paired DSA KV cache + indexer top-k positions (`~0.85 GiB` IQ4_XS/Q8_0 GGUF).

### Loader Gap vs Arcane's Existing `DeepSeek41Graph`
Despite sharing MLA + DSA + Engram + HC-4 DNA with [`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp), **`hy_v4_flash` is NOT drop-in compatible**:
1. **Compressed DSA Indexer (`4×` gated key pooling)** + **`gated_mla = true`** + **`learnable_sink = true`** + **`sandwich_norm = true`** + **`swiglu_limit = 10.0`**.
2. **Mixed `12` DSA (`32` heads) + `30` SWA-512 (`64` heads)** with separate `rope_theta` (`10M` vs `10K`) and interleaved M-RoPE.
3. **4-layer Engram (`[2, 12, 22, 32]`)** with per-layer per-head prime vocab sizes (`10.31M`) + `512`-expert top-`16` MoE (vs DeepSeek-V4.1's `384` experts top-`6`).
4. **DFly2.1 drafter** requires wiring target DSA KV + compressed indexer top-k indices directly into the draft layers.

---

## 3. Exact Multi-B70 VRAM Fit (`31.39 GiB` Usable / Card, NVMe-Paged Engram)

Separating the **`59.01 GiB` NVMe-paged Engram table** (`shard 2` of AngelSlim GGUFs) from resident trunk + MoE weights (`shard 1`), plus MLA/SWA FP16 KV (`12` DSA × `576` latent × `2 B` = `13.5 KiB/tok` → `0.42 GiB @ 32K`, `1.69 GiB @ 128K`; `30` SWA-512 × `576` latent × `2 B` × `512` window = **`16.9 MiB`** constant!):

| Quant (`AngelSlim` GGUF) | Resident Trunk + MoE (excl. `59.01 GiB` NVMe Engram) | `+ DFly2.1` + `128K` FP16 KV + Scratch | Min Homogeneous B70 Pool (`31.39 GiB/card`) | Headroom on Min Pool |
| :--- | ---: | ---: | :---: | ---: |
| **`IQ2_CH`** | `58.43 GiB` | `~64.0 GiB` | **`3× B70`** (`94.17 GiB`) — tight on `2× B70` (`62.78 GiB`) | `+30.2 GiB` (`3×`) |
| **`Q3_K`** | `85.69 GiB` | `~91.3 GiB` | **`3×–4× B70`** (`94.17 / 125.56 GiB`) | `+2.9 GiB` (`3×`) / `+34.3 GiB` (`4×`) |
| **`Q4_K_M`** | `97.78 GiB` | `~103.4 GiB` | **`4× B70`** (`125.56 GiB`) | **`+22.2 GiB`** (`4×`) |

---

## 4. Honest Stage 1 Verdict

- **Verdict: `STAGE 1 DEFER` (High Complexity New Multi-Card Graph + Non-OSI License; Lower Priority Than `#647` Cascade-3 and `#639` DeepSeek-V4.1 `IQ1_M`).**
- **Rationale:** Even with NVMe-paged Engram (`59.01 GiB`), `Hy4.1-flash` needs `3×–4× B70` (cannot run on `1×` or `2× B70`), requires a substantial net-new `hy_v4_flash` graph (compressed gated-pooling DSA indexer, gated MLA, learnable sinks, 64-head SWA-512, IHC-4, 4-layer Engram, DFly2.1 indexer-coupled drafter), and carries a non-OSI `Tencent Hy License 1.0` Section-10 MaaS restriction. Revisit only if multi-B70 demand explicitly prioritizes Hy4.1 over DeepSeek-V4.1 (`#639` already shares Arcane's existing `deepseek41_graph.hpp`!).
