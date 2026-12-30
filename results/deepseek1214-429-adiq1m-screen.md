# Stage 1 Intake & Comparison Screen: AtomicChat DeepSeek-V4.1-Flash-1214 `AD-IQ1_M` + `Q4_K` Engram (`#429`) vs GSQ-RCO `IQ1_M` (`#639`)

- **Date:** 2026-12-30
- **Issue:** `#429` — Zero-download provenance, kernel-readiness, `4× B70` `EP4` per-rank memory-fit, and head-to-head comparison screen for `AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF` (`AD-IQ1_M` + embedded `Q4_K` Engram) against `#639` (`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` `IQ1_M`).
- **Method:** Zero-download Hugging Face metadata API / `README.md` / `metrics.json` / `rco-allocation.txt` inspection + local Arcane source audit ([`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp), [`deepseek41_engram.hpp`](../arcane/src/models/deepseek41_engram.hpp), [`deepseek41_weight_upload.hpp`](../arcane/src/models/deepseek41_weight_upload.hpp), [`dsv41_ep.hpp`](../arcane/include/runtime/dsv41_ep.hpp), [`xe2_iq12_moe_dpas_m8.hpp`](../arcane/include/kernels/moe/xe2_iq12_moe_dpas_m8.hpp), [`xe2_iquant_gguf.hpp`](../arcane/include/kernels/quant/xe2_iquant_gguf.hpp)) + live `6× B70` VRAM receipts ([`deepseek41-wave31-fp4-668-turind8.md`](deepseek41-wave31-fp4-668-turind8.md), [`deepseek41-engram-654-cold-io-screen-turind8.md`](deepseek41-engram-654-cold-io-screen-turind8.md)) + [`deepseek1214-639-iq1m-screen.md`](deepseek1214-639-iq1m-screen.md). **No `.gguf` or `.safetensors` weights downloaded; no remote code executed.**
- **Verdict:** **`DEFER` for `4× B70` resident serving** — **`#639` (`GSQ-RCO IQ1_M`) leads on `4× B70`**, while **preserving Steve's requested `6× B70` support and native qualification gate for `#429`**. `#429` (`140.534 GiB` raw on-disk backbone / `140.805 GiB` GPU-widened after `+0.271 GiB` net `Q8_0 -> F32` staging) **physically overflows `4× 32 GiB B70`** even under Arcane block-owned `EP4` with NVMe-streamed Engram (`33.025 GiB/rank` routed experts alone exceed a single B70's `31.891 GiB` raw VRAM). `4× B70` non-fit is **not** a reason to drop `6× B70` support (`EP6`: `23.085–24.083 GiB/rank` weights): keep `#429` open for its **`6× B70` native no-draft first, then paired-draft** gate. Meanwhile, `#639` (`112.727 GiB` raw on-disk backbone / `112.983 GiB` GPU-widened after `+0.256 GiB` net `BF16 -> F32` widening) must lead on `4× B70`, subject to the conditional per-rank `EP4` and loader caveats in Sections 2–3.

---

## 1. Pinned Provenance, Exact Shard Accounting, & Quant Mix (`#429`)

| Field | Verified Value |
| --- | --- |
| **HF Repository** | `AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF` (subdir `AD-IQ1_M/`) |
| **Pinned Revision (`#429`)** | `3ab5853f99e8cded89e47990e212950cc0990fb2` (all 7 `AD-IQ1_M` shard sizes and LFS SHA-256 digests are bit-identical on repo `main` `19c82817fe2d889530dab87a1b3b0e12f07b3c8e`, which adds `metrics.json` and full README fidelity tables for the exact same files) |
| **Base Checkpoint** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (revision `8108c1f477ea07125394e8be834696f6f9b13cfe`; `748,494,643,824` total params = `551,880,794,224` backbone + `196,613,849,600` Engram) |
| **License** | **`MIT`** (`LICENSE` in repo; `license: mit`; OSI-approved, clean commercial & research redistribution) |
| **Quantization Tooling** | `llama.cpp` `a10292098171621ff1daae85e880f6db0c0aeea4`, imatrix calibrated on `456 × 4,096` windows (calibration rev `272005d1637ee97d8aa8f3c2e4698b04372875c4`), `1,043` GGUF v3 tensors across `7` split shards |
| **Embedded Engram** | Shard 3 (`split.no = 2`), `per_layer_token_embd.weight`, shape `[256, 768,022,850]`, **GGML type `12` (`Q4_K`)**, `144 B/row` (`4.50 bpw`), `192 B` header + `110,595,290,400 B` payload = `110,595,290,592 B` (`103.000 GiB`); `#429` 512-byte header probe SHA-256 `5a1ab2e3f2b03684960a5caf526151b83f65924546f9b0db4acbee49afe101b1` |
| **Optional Companion Files** | `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (`8,506,279,680 B` = `7.922 GiB`, LFS SHA-256 `d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c`); `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (`972,208,064 B` = `0.905 GiB`) |

### Exact 7-Shard File Sizes & LFS Digests (`3ab5853f99e8cded89e47990e212950cc0990fb2`)

| Shard (`AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-...`) | Exact Bytes | Decimal GB | Binary GiB | LFS SHA-256 | Role / Placement |
| --- | ---: | ---: | ---: | --- | --- |
| `00001-of-00007.gguf` | `5,779,232` | `0.006` | `0.005` | `30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c` | GGUF v3 header / metadata only |
| `00002-of-00007.gguf` | `703,303,904` | `0.703` | `0.655` | `aadfe2e773604091b523cf66b77e4dcd0dbe8821e941da655127c8cdf584fb26` | `token_embd.weight` (`Q8_0`, GPU or `--embed-host`) |
| **`00003-of-00007.gguf`** | **`110,595,290,592`** | **`110.595`** | **`103.000`** | `3ce217f45ad13cd81cb8d167226315132f5b6c9a569afec2ae4ce63707a3e0a3` | **`per_layer_token_embd.weight` (`Q4_K` Engram, NVMe `O_DIRECT`)** |
| `00004-of-00007.gguf` | `47,791,621,344` | `47.792` | `44.509` | `fb76ceda86e7e3265f16f25d4df2ebfac7ca38cf659caa42f98a14bef89eed74` | Backbone shard 4 (GPU VRAM) |
| `00005-of-00007.gguf` | `47,666,234,368` | `47.666` | `44.393` | `5e85385cde8a364b7cd3066386499dd3aa4519223a1fb9b19634aa99c987f541` | Backbone shard 5 (GPU VRAM) |
| `00006-of-00007.gguf` | `46,749,793,184` | `46.750` | `43.539` | `7df0b7a0a8bc6c9e761abc1bcc128700cedcedc6a493ee2151f8da691ed126a1` | Backbone shard 6 (GPU VRAM) |
| `00007-of-00007.gguf` | `7,980,348,288` | `7.980` | `7.432` | `49a7022fb22f154a186f949030e00a9db07f26a45373d9ab4f6ecb3820f0ca86` | Backbone shard 7 + `output.weight` (`Q8_0`) |
| **Non-Engram Backbone (shards 1, 2, 4–7)** | **`150,897,080,320`** | **`150.897`** | **`140.534`** | — | **GPU VRAM (`140.805 GiB` after `Q8_0 -> F32` staging)** |
| **Total Artifact (all 7 shards)** | **`261,492,370,912`** | **`261.492`** | **`243.534`** | — | **`2.7949 bpw` overall / `2.1874 bpw` backbone** |

### Exact Quant Mix & Bit-Per-Weight Breakdown (`1,043` Tensors)

Every tensor group below sums to `748,494,643,824` parameters (exact match to `metrics.json`) and `140.805 GiB` GPU-widened backbone (reproducing PR `#430`'s real-header 6-rank CPU replay `[23.583, 23.085, 23.240, 23.438, 23.377, 24.083] GiB` to `0.000 GiB` error on every rank):

| Tensor Group (`AD-IQ1_M`) | Count | GGML Type | Nominal BPW | Disk Payload (GiB) | GPU Footprint (GiB) | Notes |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Inner 36 blocks (`2..37`) routed `gate` + `up` | `72` | `IQ1_M` | `1.750` | `66.445` | `66.445` | Xe2 XMX DPAS native (`xe2_iq12_moe_dpas_m8.hpp`) |
| Inner 36 blocks (`2..37`) routed `down` | `36` | `IQ2_XS` | `2.313` | `43.901` | `43.901` | Asymmetric down; Xe2 XMX DPAS native |
| Outer 4 blocks (`0, 1, 38, 39`) routed `gate/up/down` | `12` | `Q3_K` | `3.438` | `21.753` | `21.753` | **Not XMX DPAS**; runs fused-hit / raw K-quant |
| **Subtotal — Sharded Routed Experts (`384` exp)** | **`120`** | Mixed | **`2.104`** | **`132.100`** | **`132.100`** | **`33.025 GiB/rank` at `EP4` (`96` exp/rank)** |
| MLA attention (`q_a, q_b, kv, o_a, o_b` × 40) | `200` | `Q8_0` | `8.500` | `5.012` | `5.012` | Dense projections; `Q8_0 -> Q8_0_P` in Balanced |
| Shared experts (`gate, up, down` × 40) | `120` | `Q8_0` | `8.500` | `1.401` | `1.401` | Dense projections |
| `token_embd.weight` | `1` | `Q8_0` | `8.500` | `0.655` | `0.655` | Single owner rank (`r0` in `EP4`) or `--embed-host` |
| `output.weight` + `output_norm.weight` | `2` | `Q8_0` / `F32` | `8.500` | `0.655` | `0.655` | Pinned to last rank (`r3` in `EP4`, `r5` in `EP6`) |
| `engram_kv.weight` (blocks `1, 14`) | `2` | `Q8_0` | `8.500` | `0.311` | `0.311` | Dense projections on block `1` & `14` owners |
| HC (`80`) + Compressor (`7`) + Indexer (`20`) | `107` | `Q8_0 -> F32` | `8.5 -> 32` | `0.100` | `0.377` | **Widened to `FP32` on upload** (`+0.277 GiB`, PR `#430`) |
| Routers (`ffn_gate_inp`), norms, sinks, biases, gates | `490` | `F32` | `32.000` | `0.295` | `0.295` | Already `F32` (passes `deepseek41_graph.hpp:2805`) |
| **Subtotal — Non-MoE Backbone** | **`922`** | `Q8_0`/`F32` | — | **`8.429`** | **`8.706`** | Block-owned in Arcane `EP4`/`EP6` (not 4× replicated) |
| GGUF headers & alignment padding (shards 1, 2, 4–7) | — | — | — | `0.005` | `0.000` | `5,846,592 B` metadata/alignment |
| **Total Non-Engram Backbone** | **`1,042`** | — | **`2.187`** | **`140.534`** | **`140.805`** | **`+27.822 GiB` heavier in VRAM than `#639`** |
| Engram table (`per_layer_token_embd.weight`, shard 3) | `1` | `Q4_K` | `4.500` | `103.000` | `0.000` (NVMe) | `110,595,290,592 B` incl. `192 B` header |

#### Published AtomicChat Fidelity Metrics (`metrics.json`, `llama-perplexity`, `12 × 4,096` windows vs BF16/MXFP4 ref)

| Corpus | `AD-IQ1_M` PPL | Ref PPL | Mean KL | p99 KL | Same Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neutral text | `2.8868` | `2.5149` | `0.2300 ± 0.0033` | `2.5411` | **`84.67% ± 0.23 pp`** |
| Code | `2.1153` | `1.8964` | `0.1463 ± 0.0026` | `1.8438` | **`90.44% ± 0.19 pp`** |

*(AtomicChat's own README notes `AD-IQ1_M` falls below its 90% neutral top-1 threshold — `AD-IQ2_XS` is its smallest build above 90% on both corpora at `307.36 GB` total — and points users seeking a smaller footprint to `GSQ-RCO`.)*

---

## 2. Side-by-Side Comparison: `#429` (`AD-IQ1_M`) vs `#639` (`GSQ-RCO IQ1_M`)

All `#639` numbers are pulled from [`deepseek1214-639-iq1m-screen.md`](deepseek1214-639-iq1m-screen.md), the `#639` auditor comment, and ISTA-DASLab's pinned `02631ea947c2548e52b520d72a8fe63d43804bf5` `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M.rco-allocation.txt` (`1,043` tensors).

### Footprint & Quantization Comparison

| Dimension | `#429` AtomicChat `AD-IQ1_M` | `#639` ISTA-DASLab `GSQ-RCO IQ1_M` | Delta (`#429` vs `#639`) |
| --- | --- | --- | --- |
| **Pinned HF Revision** | `3ab5853f99e8cded89e47990e212950cc0990fb2` | `02631ea947c2548e52b520d72a8fe63d43804bf5` | Both pinned & verified |
| **Total Download (with bundled/companion 4.5-bpw Engram)** | `261.49 GB` / **`243.534 GiB`** (`7` shards, embedded `Q4_K` Engram) | `231.63 GB` / **`215.727 GiB`** (`5` backbone shards + standalone `IQ4_NL` Engram) | **`+27.807 GiB` (`+12.9%`)** |
| **Non-Engram Backbone (Raw On-Disk Shards)** | `150.90 GB` / **`140.534 GiB`** (`2.187 bpw`; incl. `0.005 GiB` GGUF headers) | `121.04 GB` / **`112.727 GiB`** (`1.755 bpw` / `1.750` excl. `token_embd`; incl. `0.005 GiB` GGUF headers) | **`+27.807 GiB` (`+24.7%`)** |
| **Non-Engram Backbone (GPU VRAM, after `F32` widening)** | **`140.805 GiB`** (`140.534 + 0.271 GiB` net vs raw shards; `+0.277 GiB` from `107 × Q8_0 -> F32` minus `0.005 GiB` non-VRAM headers) | **`112.983 GiB`** (`112.727 + 0.256 GiB` net vs raw shards; `+0.262 GiB` from `67 × BF16 -> F32` minus `0.005 GiB` non-VRAM headers) | **`+27.822 GiB` (`+24.6%`)** |
| **Sharded Routed Experts (`120` tensors)** | **`132.100 GiB`** (`72× IQ1_M`, `36× IQ2_XS`, `12× Q3_K`) | **`106.985 GiB`** (`90× IQ1_S`, `19× IQ2_XXS`, `6× IQ1_M`, `4× IQ2_S`, `1× IQ2_XS`) | **`+25.115 GiB` (`+23.5%`)** |
| **Non-MoE Weights (Dense + Embed + Head + Norms/HC/Router)** | **`8.706 GiB`** (`Q8_0` dense/embed/head, `F32` routers, `Q8_0->F32` HC/comp/idx) | **`5.998 GiB`** (`Q5_K` dense/embed/head, `Q8_0` `q_a`/`kv`, `BF16->F32` routers/comp/idx) | **`+2.708 GiB` (`+45.1%`)** |
| **Engram Table (NVMe-streamed, `0 GiB` VRAM)** | Embedded shard 3: **`Q4_K` (`103.000 GiB`, `144 B/row`)**; supports `--ple` `MXFP8` override | Standalone file: **`IQ4_NL` (`103.000 GiB`, `144 B/row`)**; Stage 2 recommends existing **`MXFP8` (`188.833 GiB`)** first | Identical `103.000 GiB` 4.5-bpw disk size; different quant codec |
| **Published Quality Evidence** | Token KL/PPL/Top-1 with `Q4_K` Engram (`84.67%` neutral / `90.44%` code top-1, `2.8868` neutral PPL) | Reasoning avg `94.00` (`AIME25 99.17 / GPQA-D 91.58 / LCB v6 91.24`, `100.2%` of FP8/FP4) **with BF16 Engram** (`IQ4_NL`/`MXFP8` untested) | Different checkpoints, Engram codecs, and metrics — **no cross-checkpoint quality ranking without running identical scored tasks** |

*(Footprint context vs existing `6× B70` catalog entries in [`catalog.py`](../cli/b70_cli/catalog.py#L710-L799): `#429`'s `140.534 GiB` raw backbone is **`+11.7 GiB` larger** than AtomicChat `GSQ-RCO-IQ2_XXS` (`128.8 GiB`, already measured on `6× B70`) and **`-13.4 GiB` smaller** than Unsloth `UD-IQ2_XXS` (`153.95 GiB` + lossless `MXFP8` Engram). These are distinct checkpoints with different Engram configurations and evaluation setups; footprint comparison does not imply any quality ordering.)*

### Quantization Format & Arcane Xe2 Kernel Support Matrix (Source Support vs Live B70 Verification)

| Subsystem / Kernel Path | Arcane Source Reference | `#429` (`AD-IQ1_M` + `Q4_K` Engram) | `#639` (`GSQ-RCO IQ1_M` + `IQ4_NL`/`MXFP8` Engram) |
| --- | --- | --- | --- |
| **Routed MoE Xe2 XMX DPAS (`IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`)** | [`xe2_iq12_moe_dpas_m8.hpp`](../arcane/include/kernels/moe/xe2_iq12_moe_dpas_m8.hpp), [`xe2_dsv41_iquant_moe_dpas.hpp`](../arcane/include/kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp), [`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp#L505-L507) | **IN SOURCE (LIVE B70 UNVERIFIED):** 36 inner blocks (`gate=up=IQ1_M`, `down=IQ2_XS`) are admitted by `dsv41_is_dpas_quant_type_id` and `sync_moe_xmx_layout`. Full-model `AD-IQ1_M` execution has **not** yet been run on live B70 hardware. | **IN SOURCE (LIVE B70 UNVERIFIED):** all 40 blocks (`90× IQ1_S`, `19× IQ2_XXS`, `6× IQ1_M`, `4× IQ2_S`, `1× IQ2_XS`) are admitted in source, with zero `Q1_0` tensors. Full-model execution of this pinned checkpoint (including its `90× IQ1_S` routed tensors) remains **unverified on live B70 hardware**. **Separate `GSQ-RCO IQ1_S` (`96.71 GiB`) caveat:** contains **`52 × Q1_0` tensors**, which are **UNSUPPORTED** in current Arcane (`deepseek41_graph.hpp` does not admit `Q1_0`, and `Q1_0` must NOT be aliased to `IQ1_S`). |
| **Routed MoE Lossless I-Quant / K-Quant Fallback** | [`xe2_iquant_gguf.hpp`](../arcane/include/kernels/quant/xe2_iquant_gguf.hpp), [`deepseek41_moe_hits.hpp`](../arcane/src/models/deepseek41_moe_hits.hpp#L90-L92) | **DPAS GAP ON 4 OUTER BLOCKS (`0, 1, 38, 39`):** `12 × Q3_K` (`21.753 GiB`) are admitted in source by `dsv41_hits_iquant_supported` (`Q3_K` fused-hit), **not** XMX DPAS (`dsv41_is_dpas_quant_type_id` excludes `Q3_K`). In Balanced mode those 4 blocks skip DPAS and FP16/MXFP8 routed output fast paths; live B70 execution on this checkpoint is unverified. | **NO `Q3_K`/`Q2_K` FALLBACK IN `IQ1_M`:** all 40 routed blocks of `GSQ-RCO IQ1_M` are DPAS I-quant types in source (live B70 execution unverified). |
| **Dense Projections, Embed, LM Head** | [`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp#L708-L725) | **IN SOURCE (LIVE B70 UNVERIFIED FOR `#429`):** `Q8_0` dense/embed/head (`Q8_0 -> Q8_0_P` planar in Balanced). | **IN SOURCE (LIVE B70 UNVERIFIED FOR `#639`):** `Q5_K` dense/embed/head + `Q8_0` `q_a`/`kv` (XMX tile repack in Balanced). |
| **FP32-Kernel Tensors (`HC`, Compressor, Indexer, Router)** | [`deepseek41_weight_upload.hpp`](../arcane/src/models/deepseek41_weight_upload.hpp), [`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp#L2641-L2655) & [`L2797-L2826`](../arcane/src/models/deepseek41_graph.hpp#L2797-L2826) | **CPU-VERIFIED / LIVE B70 UNVERIFIED:** PR `#430` (`04a4e9f1ab`) widens all `107 × Q8_0` HC/comp/idx tensors to `F32`; routers are already `F32`. Passes 7-shard header replay (`270` CPU/ASan/UBSan checks in [`test_dsv41_w20j_1214_cpu.cpp`](../arcane/tests/test_dsv41_w20j_1214_cpu.cpp)); live GPU upload/execution still pending. | **LOADER BLOCKER FOUND:** `ISTA-DASLab` stores all `40 × ffn_gate_inp.weight` routers as **`BF16`**, but [`deepseek41_graph.hpp:2805`](../arcane/src/models/deepseek41_graph.hpp#L2804-L2806) throws if `router.type != GGML_F32` (even though `L.f32(router)` already widens `BF16 -> F32`). Requires a 1-line Stage 2 guard relaxation (`F32 || BF16`) plus CPU & live GPU tests. |
| **Engram Host Reader (`io_uring` `O_DIRECT` + `32`-worker pool)** | [`deepseek41_engram.hpp`](../arcane/src/models/deepseek41_engram.hpp#L39-L59) & [`L690-L739`](../arcane/src/models/deepseek41_engram.hpp#L690-L739) | **CPU-VERIFIED / LIVE B70 UNVERIFIED:** `Q4_K` (`kTypeQ4K=12`, `144 B/row`) is implemented & bit-exact vs `ggml` oracle (`270` CPU checks). **Performance note:** no GPU `raw_out` path (CPU decodes to `1,024 B/row` `FP32` vs `MXFP8`'s `264 B/row` GPU decode); not yet live-tested on B70. | **IN SOURCE (LIVE B70 UNVERIFIED FOR `IQ4_NL`):** `IQ4_NL` (`kTypeIq4Nl=20`, `144 B/row`) is implemented in `deepseek41_engram.hpp` (same `1,024 B/row` CPU-decode caveat as `Q4_K`; untested on live B70). `--ple` `MXFP8` already runs Wave-28V `raw_out` GPU decode on live `6× B70` (`0.0021%` cold wait in [`deepseek41-engram-654-cold-io-screen-turind8.md`](deepseek41-engram-654-cold-io-screen-turind8.md)). |
| **Multi-Card `EP4` Execution Path** | [`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp#L4465-L4473), [`dsv41_ep.hpp`](../arcane/include/runtime/dsv41_ep.hpp#L997-L1016) | **SHARED GAP:** `ep6_fast_` is strictly `n_ranks_ == 6 && ep_plan_.matches_ep6() && !offload_active_`. `4× B70` falls back to generic `epn` (`Dsv41EpComm`) **and** triggers Wave-22U Tier-0/1/2 expert offload. | **SHARED GAP:** `4× B70` runs generic `epn` (`Dsv41EpComm`), lacking `ep6_fast_` P2P/HC-fusion/Source-20 distributed-indexer paths and `EP_PLACE_AUTO`. |

### License, Redistribution & Reproducibility Comparison

- **License & Redistribution:** Both `#429` (`AtomicChat`) and `#639` (`ISTA-DASLab`) carry clean **`MIT`** licenses matching base `deepseek-ai/DeepSeek-V4.1-Flash-1214`, with no gating or commercial restrictions.
- **Reproducibility:** `#639` is the **original quantizer's own release** backed by peer-reviewed/arXiv papers (`GSQ` `arXiv:2604.18556`, `RCO` `arXiv:2605.00649`) and an explicit `1,043`-tensor `rco-allocation.txt` dump. `#429` publishes `metrics.json`, `SHA256SUMS`, exact base commit (`8108c1f4`), `llama.cpp` commit (`a1029209`), and calibration commit (`272005d1`), though `AD-IQ1_M/` does not ship a per-tensor `allocation.json` (unlike AtomicChat's newer `IQ*` builds). Both have fully pinned commits and verifiable LFS SHA-256 digests.

---

## 3. `4×` Intel Arc Pro B70 (`4 × 32 GiB`) Per-Rank `EP4` Fit Analysis

### Hardware Ceiling & Calibrated Runtime Overhead (Matching `#639` Auditor Notes)

Do **not** divide total weight bytes by 4 and claim fit. On real Intel Arc Pro B70 hardware (`turind8`, [`deepseek41-wave31-fp4-668-turind8.md`](deepseek41-wave31-fp4-668-turind8.md)):

- **Physical VRAM per B70 card:** `32,656 MiB = 31.891 GiB` (`4× = 127.563 GiB` actual raw pool, vs `128.000 GiB` nominal).
- **Live free VRAM before USM allocations** (`#668` `r0..r5` `usm + free`): **`31.723–31.768 GiB/card`** (`~0.12–0.17 GiB` Level Zero / NEO context baseline).
- **Arcane mandatory reserve** (`check_reserve`, `>= 512 MiB`): **`31.22–31.27 GiB/card` hard admission limit** (`124.9–125.1 GiB` aggregate).
- **Conservative usable steady-state ceiling** (leaving margin for Level Zero fragmentation + Balanced XMX dense repack scratch `repack_scratch_estimate` on `Q8_0`/`Q5_K` owner ranks): **`~30.0–30.5 GiB/card` (`120–122 GiB` aggregate)**.
- **Calibrated runtime + MLA KV + EP comm overhead (`slots = 1`, `--spec 0`):** On `6× B70` (`#668`), Unsloth `UD-IQ2_XXS` (`153.95 GiB` raw weights) measures **`159.02 GiB`** ready at `ctx = 64K, f16` (`+5.07 GiB` total = `~0.85 GiB/rank` avg; `f16` grows `+1.31 GiB` total from `16K -> 256K`). On `4× B70`, the same 4 MLA compressed KV sources (`blk 2, 8, 14, 20`) + 1 Source-20 mirror (`r3`) + `max_chunk = 512` activations/EP buffers + `128 MiB` preflight margin budget **`~1.0–1.5 GiB/rank`** (`64K–256K`, `f16`; `--kv fp4` recovers `~0.06–0.25 GiB/rank` in Balanced only).

### How Arcane Actually Partitions `EP4` (`Dsv41PlacementPlan::make_from_vram`)

In [`dsv41_ep.hpp`](../arcane/include/runtime/dsv41_ep.hpp#L997-L1200) (`n = 4`, equal B70 budgets, `pin_head_last = true`, legal indexer cuts `{8, 14, 20, 24, 28, 32, 36}`), Arcane selects cuts **`(8, 20, 32)`** (`r0: blk 0–7 + token_embd`, `r1: blk 8–19`, `r2: blk 20–31`, `r3: blk 32–39 + output head + Source-20 KV mirror`) and shards `384` routed experts **`96 / 96 / 96 / 96`** across all `40` layers. Because every rank gets `96/384 = 25%` of **every** layer's routed experts, mixed-precision layer heterogeneity cancels out across ranks; per-rank weight skew (`0.188–0.226 GiB`) comes from uneven dense-block ownership (`8 / 12 / 12 / 8` blocks), `token_embd`, `output` head, and `kv_source` / `engram_kv` placement.

### Exact Per-Rank `4× B70 EP4` Footprint Breakdown (NVMe-Streamed Engram = `0 GiB` VRAM, `--spec 0`)

| Rank / Layout | Owned Blocks + Special Tensors | `#429` Dense / Non-MoE (GiB) | `#429` Routed `96` Exp (GiB) | **`#429` Total Weights (GiB)** | `#639` Dense / Non-MoE (GiB) | `#639` Routed `96` Exp (GiB) | **`#639` Total Weights (GiB)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arcane `EP4` Rank 0** | `blk 0–7` (`8` blks, `engram 0`, `kv_src 2`) + `token_embd` | `2.221` | `33.025` | **`35.246`** | `1.508` | `26.746` | **`28.254`** |
| **Arcane `EP4` Rank 1 (Peak)** | `blk 8–19` (`12` blks, `engram 1`, `kv_src 8, 14`) | `2.292` | `33.025` | **`35.317`** | `1.596` | `26.746` | **`28.342`** |
| **Arcane `EP4` Rank 2** | `blk 20–31` (`12` blks, `kv_src 20` ratio-1) | `2.127` | `33.025` | **`35.151`** | `1.486` | `26.746` | **`28.232`** |
| **Arcane `EP4` Rank 3** | `blk 32–39` (`8` blks) + `output` head + `kv20` mirror | `2.066` | `33.025` | **`35.091`** | `1.408` | `26.746` | **`28.154`** |
| **Arcane `EP4` Peak Rank + Runtime/KV (`~1.0–1.5 GiB`)** | `64K–256K` `f16` KV, `slots=1`, `--spec 0`, NVMe Engram | — | — | **`~36.3–36.8 GiB` (FAIL: `+5.0 to +6.8 GiB` OVER)** | — | — | **`~29.3–29.8 GiB` (CONDITIONAL PASS: `+0.2 to +1.9 GiB` margin)** |
| **Hypothetical Replicated Non-MoE `EP4`/`TP4`** | All `40` dense blks + `embd` + `head` replicated on every rank | `8.706` | `33.025` | **`41.731`** (`~43+` w/ KV — **FAIL**) | `5.998` | `26.746` | **`32.745`** (`~34+` w/ KV — **FAIL**) |
| **VRAM-Resident Engram (`+103.000 GiB` `Q4_K`/`IQ4_NL`)** | Sharded `25.75 GiB/rank` in VRAM (not NVMe-streamed) | — | — | **`~61.1+ GiB/rank` (FAIL — needs `8–10× B70`)** | — | — | **`~54.1+ GiB/rank` (FAIL — needs `8× B70`)** |
| **Reference: `5× B70` Aggregate Only *(modeled arithmetic, NOT loaded/verified)*** | Aggregate `total / 5` (requires valid `EP5`/block placement & live admission) | — | — | **`28.161 GiB/rank` avg** *(modeled aggregate only — NOT verified)* | — | — | `22.597 GiB/rank` avg *(modeled only)* |
| **Reference: Arcane `6× B70 EP6` (`64` exp/rank)** | `0-7\|8-13\|14-19\|20-27\|28-31\|32-39`, `embd=r4`, `head=r5` | `1.07–2.07` | `22.017` | **`23.085–24.083` (CPU plan PASS: `~6–7 GiB/rank` free)** | `0.75–1.41` | `17.831` | **`18.579–19.239` (modeled PASS: `~10–11 GiB/rank` free)** |

### Explicit Conditional Per-Rank Fit Caveats

1. **`#429` (`AD-IQ1_M`) CANNOT run VRAM-resident on `4× B70` — but `6× B70` support stays intact (and `5× B70` is modeled-aggregate only):**
   - Routed experts alone (`132.100 GiB / 4 = 33.025 GiB/rank`) exceed a single B70 card's physical `31.891 GiB` VRAM by `+1.134 GiB/card` before counting a single dense projection, embedding, KV cache slab, or Level Zero context.
   - Adding owned dense weights (`2.07–2.29 GiB/rank`) + runtime/KV/comm (`1.0–1.5 GiB/rank`) creates a **`+5.0 to +6.8 GiB/card` overflow** on every rank (`--embed-host` saves only `0.655 GiB` on `r0`). Attempting `4× B70` forces **Wave-22U Tier-0/1/2 expert offloading** to host RAM / NVMe.
   - **`5× B70` aggregate arithmetic (unverified):** Dividing `140.805 GiB / 5 = 28.161 GiB/rank` average weights *may* be mathematically possible in aggregate subject to a valid 5-rank `EP5`/block placement layout, runtime/KV/repack budgets, and live admission checks — this is **modeled aggregate arithmetic only, NOT a loaded or verified proof**.
   - **`6× B70 EP6` support preserved:** `4× B70` non-fit is **not** a reason to drop Steve's requested `6× B70` support for `#429` (`23.085–24.083 GiB/rank` weights in PR `#430`'s real-header CPU replay, leaving `~6–7 GiB/rank` modeled headroom for `64K–256K` FP16 KV + DSpark).
2. **`#639` (`GSQ-RCO IQ1_M`) on `4× B70` is CONDITIONAL, NOT 100% proven until live preflight:**
   - **What conditionally fits:** Arcane **block-owned `EP4`** (`28.154–28.342 GiB/rank` weights) + **NVMe-streamed Engram** (`0 GiB` VRAM) + **`--spec 0`** (no DSpark), yielding `~29.3–29.8 GiB/rank` at `64K–256K` `f16` `slots=1` (`+1.4 to +1.9 GiB` below hard `31.26 GiB` reserve ceiling; `+0.2 to +1.2 GiB` below conservative `30.0–30.5 GiB` ceiling).
   - **What overflows a single 32 GiB card on `#639`:**
     * **Replicated non-MoE weights (`TP4` / llama.cpp-style replication):** `5.998 + 26.746 = 32.745 GiB/rank` weights alone → **overflows every 32 GiB card** by `~2.5–4.0 GiB` after KV/runtime.
     * **VRAM-resident Engram (`+103.000 GiB` `IQ4_NL` or `+188.833 GiB` `MXFP8`):** `54–75+ GiB/rank` → impossible without host/NVMe streaming.
     * **Adding resident DSpark (`+7.922 GiB` MXFP4 or `+7.429 GiB` Q8_0):** pushes `r3` (which pins both target LM head and DSpark owner weights) over `31.5–32.5+ GiB` → **overflows `r3`** (confirming the `#639` auditor note that `IQ1_M + DSpark` has no admission margin). Note that the smaller `GSQ-RCO IQ1_S` (`96.71 GiB`) contains **`52` unsupported `Q1_0` tensors** and is **not runnable on current Arcane** without new `Q1_0` kernels validated against a trusted `llama.cpp` oracle.
     * **Transient Balanced XMX repack & `max_chunk = 512` scratch on `r1` (`28.342 GiB`):** Accounting for `+0.256 GiB` net GPU-widened increase above `#639`'s raw on-disk `112.727 GiB` shards (`112.727 + 0.256 = 112.983 GiB`, reflecting `+0.262 GiB` `BF16 -> F32` widening minus `0.005 GiB` non-VRAM headers) plus `repack_scratch_estimate` could trigger Arcane's automatic `max_chunk` step-down (`512 -> 256`) or tight `min_free` on `r1`/`r3` unless verified live on `4× B70`.

---

## 4. Stage 1 Verdict & Concrete Stage 2 Gating Criteria

### Verdict: **`DEFER` `#429` on `4× B70` (`#639` Leads `4× B70`) — Preserve `#429` `6× B70` Support & Native Gate**

| Decision Question | Honest Assessment |
| --- | --- |
| **Which checkpoint must lead on `4× B70`?** | **`#639` (`ISTA-DASLab GSQ-RCO IQ1_M`)** — it is `27.822 GiB` lighter in GPU VRAM (`112.983` vs `140.805 GiB`), keeps all 40 routed blocks on source-supported Xe2 XMX DPAS types (no `Q3_K` outer-block fallback and zero `Q1_0` tensors), and is the **only** `IQ1_M`-class checkpoint that conditionally fits 100% resident on `4× 32 GiB B70` under Arcane block-owned `EP4` (`--spec 0`, NVMe Engram). |
| **Why defer `#429` on `4× B70` while preserving `6× B70` support?** | On `4× B70`, `#429` hard-overflows every card (`35.317 GiB` peak-rank weights vs `31.26 GiB` reserve ceiling) and forces expert offloading (`5× B70` `28.161 GiB/rank` avg is modeled aggregate arithmetic only, unverified). However, `4× B70` non-fit is **not** a reason to drop Steve's requested `6× B70` support (`EP6`: `23.085–24.083 GiB/rank` weights). Compared against `UD-IQ2_XXS` (`153.95 GiB` + `MXFP8` Engram) and `GSQ-RCO-IQ2_XXS` (`128.8 GiB`), `#429` is a different checkpoint with a different Engram codec (`Q4_K`) and different evaluation setup — **no unmeasured quality superiority is claimed**; any quality ranking requires running identical scored tasks on the exact pinned artifacts. |
| **What does `#429` uniquely test on `6× B70`?** | (1) First live B70 GPU execution of PR `#430`'s embedded **`Q4_K` Engram** path (`103.000 GiB`, GGML type `12`), (2) live GPU verification of PR `#430`'s **`107 × Q8_0 -> F32` upload staging** + `Q8_0` dense/embed/head alongside asymmetric `IQ1_M`/`IQ2_XS` DPAS + `Q3_K` outer blocks, and (3) empirical same-task comparison of `Q4_K` Engram vs `IQ4_NL` Engram vs lossless `MXFP8` Engram on `1214`. |

### Concrete Stage 2 Gating Criteria

1. **Primary `4× B70` Track — `#639` (`GSQ-RCO IQ1_M`) (Proceed First on `4× B70`):**
   - **Pre-fetch code gate:** Relax [`deepseek41_graph.hpp:2805`](../arcane/src/models/deepseek41_graph.hpp#L2804-L2806) to accept `GGML_BF16` for `ffn_gate_inp.weight` (already widened by `L.f32(router)`), and add a CPU unit test verifying `Dsv41PlacementPlan::make_from_vram(4)` per-rank bytes against ISTA-DASLab's `1,043`-tensor allocation (`max_rank <= 28.5 GiB` weights). Do **not** admit `Q1_0` (`IQ1_S` variant) without dedicated kernels validated against a trusted `llama.cpp` scalar oracle.
   - **Live admission gate (`4× B70 EP4`, `--spec 0`, `--kv f16`):** Confirm `offload=0` (zero Tier-1/2 counters), `min_free >= 512 MiB` across all 4 cards at `ctx = 8K / 64K / 128K`, `0` GPU faults, and live B70 verification of its `90× IQ1_S` / `IQ1_M` / `IQ2_*` DPAS blocks; measure cold/warm prefill & decode throughput vs `4× B70` offloaded `UD-IQ2_XXS` and `6× B70` reference.
   - **Engram isolation gate:** Evaluate `#639` backbone first with Arcane's existing verified lossless `MXFP8` Engram (`--ple`), then compare head-to-head against `Engram-IQ4_NL` (`103.000 GiB`) on identical scored coding/JSON/multilingual/long-context tasks (closing ISTA-DASLab's BF16-Engram caveat).
   - **Performance gate:** Only invest in an `EP4` fast-path (`ep4_fast` P2P/HC-fusion) if live `4× B70` resident `IQ1_M` clears quality parity and shows a meaningful end-to-end gain over offloaded `4× B70` `UD-IQ2_XXS`.
2. **Preserved `6× B70` Track — `#429` (`AD-IQ1_M`) Native Qualification Gate (Keep Open; Do Not Download `261.49 GB` Until Scheduled):**
   - Preserve Steve's requested `6× B70` support and execute the exact two-stage `#429` gate when a `6× B70` wave is scheduled (no weight download in Stage 1):
     1. **Native no-draft gate first:** pinned 7-shard `AD-IQ1_M` (`3ab5853f`) on `6× B70 EP6`, embedded `Q4_K` Engram (no `--ple`), `--kv f16`, `--spec 0` (no drafter / no vision), capturing exact binary and shard SHA-256 digests, per-rank actual ready and post-prefill VRAM, load-to-ready time, committed token IDs, and `0` GPU faults.
     2. **Paired-draft parity gate second:** same exact target bytes, prompts, and `--kv f16`, with a matched pinned `1214` drafter; verify parity-preserving speculative configuration against the no-drafter token IDs on that same checkpoint before any Balanced/quality-mode claims.
     3. **Matched-task comparison (before any catalog change):** run the exact same scored task suite across `#429` (`AD-IQ1_M` + `Q4_K` Engram) and existing `6× B70` baselines (`GSQ-RCO-IQ2_XXS`, `UD-IQ2_XXS` + `MXFP8` Engram) before drawing any cross-checkpoint quality conclusion or changing serving defaults.
