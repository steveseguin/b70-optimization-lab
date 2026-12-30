# Issue `#649` Zero-Download Preflight Triage — `tencent/Hy4.1-flash` + `DFly2.1` (`steve-TURIND8-2L2T`)

- **Verdict:** **`HOLD`** *(zero weights downloaded; zero GPU runs; do not start a native Arcane port on `steve-TURIND8-2L2T` ahead of `6× DeepSeek-V4.1-Flash`)*
- **Host:** `steve-TURIND8-2L2T` (`6×` Intel Arc Pro B70 `32 GiB` BMG G31, AMD EPYC 9015 8-core, `15.18 GiB` RAM total / `3.47 GiB` available, `36.0 GiB` swap / `13.44 GiB` used)
- **Repo HEAD:** `75128f509e` (Dec 30, 2026 UTC)
- **Machine-Readable Receipt:** [`results/hy41-flash-649-triage-turind8.json`](hy41-flash-649-triage-turind8.json)

## 1. Provenance (Metadata Only — Zero Weight Downloads)

| Artifact | Value |
|---|---|
| `tencent/Hy4.1-flash` revision | `e08355106a4203e212bc512c809912a28d2509ff` |
| `config.json` (`11,257 B`) SHA-256 | `ea28c5a4cd67012f4d5ba4a23f0fe6f7b7032eed2cc5c7cc700bbe721a3abb6f` |
| `LICENSE` (`13,942 B`) SHA-256 | `52755a6786f2f4b83b48cd7246aa9e34f7aac98563e4e60808ab02390799fdbd` |
| `nxtlvltech/Tencent-Hy4.1-Flash-B-Line` | Accessible (`gated=false`), rev `3f1bd9388010dec898bc439dddc404e0a8368233`; **`config.json` is `16,438 B` vs Tencent's `11,257 B`** (delta must be inspected before any download) |
| `AngelSlim/Hy4.1-flash-GGUF` | Accessible (`main`); shard #2 is identical Engram (`63,360,616,128 B` = `59.009 GiB`) |

## 2. Stop-Gate Summary

| Criterion | Status | Key Evidence |
|---|---|---|
| **Host RAM / I/O** | **FAIL (current host)** | `15.18 GiB` total RAM (`3.47 GiB` avail, `13.44 GiB` swap used) is below B-Line's documented **`16 GiB` `pread` minimum** (`80 GiB` `mmap`, `64 GiB` `1× B70` hybrid). NVMe random IOPS (`1.28–4.8K` decode) are fine; `sda` rotational USB HDD (`~1.56 tok/s`) fails. |
| **Disk Fit (single NVMe)** | **FAIL** | `/mnt/fast-ai` (`109 GiB` free) overflows `2xB70-IQ2S-Mix` (`119.04G`), `3xB70-IQ3S` (`132.62G`), `INT4-Main` (`142.00G`), and all 4 AngelSlim 2-shard sets (`117.44–156.79G`). Only `2xB60-IQ2XXS-Mix + Engram-FP8` (`107.45G`, `+0.36G` w/ DFly2.1) barely fits. |
| **Disk Fit (split NVMe)** | **CONDITIONAL** | Splitting Engram onto `/mnt/fast-ai` (`109G`) and main weights onto `/` (`101G`) fits all packs except `AngelSlim Q4_K_M` (`3.22G` left on OS root). `sdc1` USB SSD only has `27G` free. |
| **16-bit FP16 KV Reserve (`4K/64K/128K`)** | **PASS `3×/4×/6×`; FAIL `2×`** | `2× B70` `IQ2S-Mix` (`0.23G` left w/ DFly2.1 @ `128K`) and `IQ2_CH` (`-0.20G`) fail the `2–4 GiB/card` reserve. `3×` `INT4-Main` (`2.17G` w/ DFly2.1 @ `128K`) is marginal; `4×/6×` clear cleanly. |
| **License** | **CONDITIONAL (non-OSS)** | **Tencent Hy License 1.0** (not Apache-2.0): §10 MaaS gate at `>US$50M` annual gross revenue (all sources) OR `>100M` MAU, with viral §4 pass-through on quantized/modified weights. Separate engine code is excluded under §1. |
| **Runtime Reuse** | **LOW (heavy port)** | Hard-coded geometry/math mismatches vs `deepseek41_graph.hpp` require **3 heavy net-new subsystems** (hybrid DSA-12 + SWA-512 + `iHC` + interleaved MRoPE, 4-layer `HY41ENG1` Engram, and target-specific `DFly2.1`) plus missing `F8_E4M3` / `INT4-g128` loaders. |
| **Upstream `llama.cpp` Route** | **CONDITIONAL** | Verified via `gh api`: `#32517` (`closed`, `merged=false`), `#33194` (`closed`, `merged=false`), `#35929` (`open` DFly2), `#35059` (`open` `f8_e4m3` scale load bug), `#33876` (`open` unified KV graph-reuse bug). Verify exact commit before assuming upstream works cleanly. |
| **`DFly2.1` Reuse** | **NON-REUSABLE** | Target-specific to Hy4.1 layers `[25,29,33,37,41]`; does not replace DeepSeek `#576` DFly2/DSpark. |

## 3. Architecture Geometry (`tencent/Hy4.1-flash` `config.json`)

- **Backbone:** `HYV4FlashForCausalLM`, `42` layers (`12` `deepseek_sparse_attention` `[0,1,5,9,13,17,21,25,29,33,37,41]` + `30` `sliding_attention` window `512`), `hidden_size=3072`, `vocab_size=120832`, `max_position_embeddings=1048576`, `sandwich_norm=true`, `learnable_sink=true`.
- **MLA & Indexer:** `q_lora_rank=1024`, `kv_lora_rank=512`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`, `32` DSA heads / `64` SWA heads, `gated_mla=true`, interleaved MRoPE `[12,10,10]`, compressed indexer (`ratio=4`, `16` heads, `dim=128`, `group_topk=512`, `candidate_topk=2048`, `skip_fine_select=true`).
- **MoE & iHC:** Layer `0` dense (`13824`), layers `1..41` sparse (`512` routed experts, `top-16`, `1` shared, `moe_intermediate_size=1536`, `routed_scaling_factor=3.998`), `enable_ihc=true` (`hc_mult=4`, `hc_magnitude=2.0`, not Sinkhorn).
- **Engram:** `config.json` lists 1-based `[2,12,22,32]` (README/B-Line label 0-based `[1,11,21,31]`), `660,006,416` total rows × `96` dims = **`63,360,615,936` params** (`118.018 GiB` BF16 / `59.009 GiB` raw FP8; B-Line `Engram-FP8` = `61.470 GiB`, lossy `Engram-NF4-G32` = `33.194 GiB`).
- **DFly2.1:** `5` dense layers (`9216`), `block_size=8`, shared target KV/index layers `[25,29,33,37,41]`, `fuse012`, confidence head, rank-128 7-slot logit correction (`1.190 GiB` file).

## 4. Per-Rank FP16 KV Cache (Replicated per Rank)

- **DSA MLA (`12L`):** `13,824 B/tok` (`13.50 KiB/tok`)
- **Compressed Indexer FP16 (`12L`, `ratio=4`):** `768 B/tok` (`0.75 KiB/tok`) + `48 KiB` 16-slot tail
- **SWA-512 ring cap (`30L`):** `16.875 MiB` (MLA latent primary) | sensitivity: `480 MiB` (`32H` full K/V) or `960 MiB` (`64H` full K/V)

| Context | Primary (MLA+IdxF16+SWA-MLA) | +SWA-32H | +SWA-64H |
|---:|---:|---:|---:|
| `4,096` | `0.0722 GiB` | `0.5245 GiB` | `0.9932 GiB` |
| `65,536` | `0.9072 GiB` | `1.3594 GiB` | `1.8282 GiB` |
| `131,072` | `1.7978 GiB` | `2.2500 GiB` | `2.7188 GiB` |
| `1,048,576` | `14.2665 GiB` | `14.7188 GiB` | `15.1875 GiB` |

*(Full `2/3/4/6× B70` per-rank headroom matrix across all 8 weight packs with and without `DFly2.1` is stored in [`results/hy41-flash-649-triage-turind8.json`](hy41-flash-649-triage-turind8.json).)*

## 5. Engram Streaming I/O & Disk Fit (`steve-TURIND8-2L2T`)

- **Per-token random lookups:** `4 × 2 × 8 = 64` lookups/tok (`256 KiB/tok` buffered 4 KiB page amplification).
- **Decode IOPS:** `1,280` (`20 tok/s`), `2,560` (`40 tok/s`), `3,200` (`50 tok/s`), `4,800` (`75 tok/s`).
- **Storage devices:** `nvme0n1` Samsung 9100 PRO (`/mnt/fast-ai`, `109 GiB` free) and `nvme1n1` Samsung 960 EVO (`/`, `101 GiB` free) clear decode IOPS easily; `sda` WDC 3TB USB HDD (`ROTA=1`, `118 GiB` free) caps around `~1.56 tok/s` (unusable); `sdc` Kingston USB SSD (`27 GiB` free) is too small.

| Pack Combination | Total GiB | `/mnt/fast-ai` (`109G`) | Split (`Engram`→`/mnt/fast-ai`, main→`/`) |
|---|---:|---:|---|
| `2xB60-IQ2XXS-Mix + Engram-FP8 + DFly2.1` | `108.640` | `+0.360` | Fits (tight single NVMe) |
| `2xB70-IQ2S-Mix + Engram-FP8 + DFly2.1` | `120.225` | **`-11.225`** | `47.53G` / `42.25G` left |
| `3xB70-IQ3S-Flagship + Engram-FP8 + DFly2.1` | `133.813` | **`-24.813`** | `47.53G` / `28.66G` left |
| `INT4-Main + Engram-FP8 + DFly2.1` | `143.191` | **`-34.191`** | `47.53G` / `19.28G` left |
| `3xB70-IQ3S-Flagship + Engram-NF4-G32 + DFly2.1` | `105.537` | `+3.463` | Lossy 4-bit Engram |
| `AngelSlim IQ2_CH` (2 shards) | `117.437` | **`-8.437`** | `49.99G` / `42.57G` left |
| `AngelSlim IQ2_AH` (2 shards) | `125.725` | **`-16.725`** | `49.99G` / `34.28G` left |
| `AngelSlim Q3_K` (2 shards) | `144.701` | **`-35.701`** | `49.99G` / `15.31G` left |
| `AngelSlim Q4_K_M` (2 shards) | `156.785` | **`-47.785`** | `49.99G` / **`3.22G` left (unsafe)** |

## 6. Re-Admission Conditions

1. Clear higher-priority `6× DeepSeek-V4.1-Flash` (`#705` / Wave-75) work first.
2. Free host RAM/swap (or prove `O_DIRECT` `pread` streaming stays safely below `15 GiB` without thrashing) and reclaim NVMe capacity.
3. Diff B-Line `config.json` (`16,438 B`) vs Tencent `config.json` (`11,257 B`) and verify `SHA256SUMS` before any download.
4. Benchmark a pinned `llama.cpp` SYCL route first before authorizing 3 heavy net-new native Arcane subsystems.
