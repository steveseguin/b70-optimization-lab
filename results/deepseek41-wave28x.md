# Wave-28X — DeepSeek-V4.1-Flash-1214 `TopkDpasBatchScorer<8,4>` (Bit 15) + `q_a_norm → INT8` Fusion (Bit 16)

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `c40351cae908ada81615530a9849527a3568d49f3a1b7ce210d01782472fa5fc` (`226 MiB`, baseline W28W `2df3875568b2`)
- **Build:** 1-TU (`mla_moe_tu.o` only, `7/8` reused), `images=62`, `kernels=5310 (+3)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 76s warnings=0`, `XELPG rc=0 56s warnings=0`
- **Flags:** `B70_DSV41_TOPK_DPAS_BATCH=1` (`HostCacheKey` bit `15`), `B70_DSV41_QA_NORM_I8_FUSE=1` (`HostCacheKey` bit `16`, `M=17..255` only). Both gated by `balanced_mode_`; Lossless stays `0`.
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot / `27.543 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** Lossless `4/4` exact `0-ULP`; Balanced `P2048/P4096/P8192/prose` exact `0-ULP` (`code`/`math` differ slightly from FP32→INT8 rounding, `6/6` repeat-on deterministic); `0` WARN; `C=20` coherence `20/20 OK`; `TOTAL_NEW_GPU_FAULTS=0`.

## Audits & Fixes Folded

- **Carbon Pro `9ad7944d`:** `GO` (`0/0/5 P2`).
- **Codex Astra 6.3 `high` (`task-112343`):** `FIX-FIRST` (`0/2/3 P2`, independently verified all `329,728` batch/tile combos with zero gaps/dups). Folded: 16B scratch alignment + `(stride & 3) == 0` guard on `aligned16` (`xe2_dsv41_attn.hpp:1335-1355`, protecting both `TopkDpasBatchScorer` and inherited `TopkDpasScorer<true>` stores), `n_comp <= (1 << 24)` 2D surface extent guard, `local_mem_size >= B::kSlm && max_work_group_size >= B::kThreads` check, `size_t(M) <= (size_t(1) << 30)` (`xe2_dsv41_qkv_norm_rope_fuse.hpp:28`), and `if (!rk.attn) return false;` (`deepseek41_graph.hpp:4640`). Kept FP32→INT8 rounding in Balanced mode (bit `16`; `rk.q relL2` vs FP64 is equal or slightly better than FP16).

## Card-4 Microbenchmark (Opus 5.6, `/tmp/w28x_opus_report.md`)

- **Lever 1 (`TopkDpasBatchScorer<8,4>`):** Scorer **`1.43–1.97×`** faster (`M=256, 8192 keys: 523→278 µs [1.97×]`, `M=512: 1004→543 µs [1.93×]`); whole `select_lightning_topk` **`1.09–1.25×`**. Bit-identical (`460/460`), `32` threads, `128` GRF, `48 KiB` SLM, `0` spill.
- **Lever 2 (`q_a_norm → INT8 wq_b`):** `17–255` rows only (`Q8_0_P 1.007–1.045×`, `Q6_K 1.006–1.101×`), `295/295` bit-identical vs `rms_norm_f32 + QuantKernel<FromRows<float>>`, `<PosDev, false>` unchanged.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W28X=0 | W28X=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` |
| Balanced `canon_mean` (note FP32→INT8) | `93.50` | **`96.50`** | **`+3.20%`** |
| `P2048` (Balanced, `0-ULP` exact) | `1,733.26` | **`1,734.97`** | `+0.10%` |
| `P4096` (Balanced, `0-ULP` exact) | `1,869.05` | **`1,871.59`** | **`+0.14%` (ATH)** |
| `P8192` (Balanced, `0-ULP` exact, peak `2,171.66`) | `2,165.28` | **`2,170.79`** | **`+0.25%` (ATH)** |
| `ep_prof_P4096` (Balanced) | `1,749.25` | **`1,770.76`** | **`+1.23%`** |

*Short-prompt isolation note (`qa1_tb0` vs `qa0_tb1`):* `math` ran `62.98 ms` on 1st call and `54.51 ms` on repeat (`54.50 ms` baseline); `prose` (`M=28`) ran `65.54–67.03 ms` vs `59.58 ms` baseline (`+5.95 ms`).

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w28x_off` vs `w28x_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On RPM | Off / On ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 30.402` | `4096 / 30.398` | `134.7 / 134.8` | `31.6 / 31.6` | `47.54 / 47.49` |
| `independent` | 32 | `8192 / 50.199` | `8192 / 50.212` | `163.2 / 163.2` | `38.25 / 38.24` | `50.55 / 50.51` |
| `shared_prefix` | 16 | `4096 / 15.753` | `4096 / 15.788` | `260.0 / 259.4` | `60.94 / 60.81` | `47.30 / 47.31` |
| `shared_prefix` | 32 | `8160 / 19.527` | **`8060 / 19.463`** | `417.9 / 414.1`* | **`98.32 / 98.65` (ATH)** | **`50.39 / 50.12` (-0.27)** |

*\*`w28x_on` completed `-100` fewer tokens (`-1.2%`) across 32 requests; `wall_s`, `rpm`, and `ITL p50` all improved.*

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W28W (`17,089` tok) | W28X (`17,074` tok) | Delta |
|---|---:|---:|---:|
| **`qkv_proj_s`** | `2.164845 s` | **`2.025599 s`** | **`-139.2 ms` (`-6.43%`)** |
| `select_topk_s` | `0.597594 s` | `0.591180 s` | `-6.4 ms` |
| `RPM` / `ITL p50` | `91.6 / 55.1 ms` | **`91.7 / 55.0 ms`** | `+0.1 rpm` / `-0.1 ms` |
