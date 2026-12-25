# Wave-29K — DeepSeek-V4.1-Flash-1214 `0-ULP` `B70_DSV41_TOK_ROWS_512=1` (SLM 16-Row Token Rows `M=301..512`, `HostCacheKey` bit `23`)

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `9f871daee86e6d498bdec8ed5f5c56132d2905625085710aacd1b7f3ed50ba4f` (`240 MiB`, baseline W29J `4f1b249d8d850c8ee172ea5fdd31a0b147fc4e977bfa3d776d5c445ffb9061b3`, backup `/tmp/w29j_b70_engine.bak`)
- **Build:** `6/8` `.o` reused (`mla_moe_tu.o` + rebased `muse_tu.o` from `muse-1x wave-2g`), `images=63`, `kernels=5699 (+27)`, `spills=6`, `priv=21`, `tb=33`, **`new_or_changed=[]`**
- **Syntax:** `BMG rc=0` (`0` warnings), `XELPG rc=0` (`0` errors, `0` Wave-29K warnings)
- **Flag:** `B70_DSV41_TOK_ROWS_512=1` (Balanced/Speed only, `0` in Lossless, exact-`"0"` disables, requires `B70_DSV41_TOK_ROWS_300=1`, **`HostCacheKey` bit `23`** [next free: `24`], `0 B` extra VRAM)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity** (`4/4` Lossless + `6/6` Balanced across ALL 4 arms), `ll_banner_tok512_zero=True`, `bal_banner_ok=True`, **`0` WARN** across all runs, **`C=20` coherence `20/20 OK`**, **`Peak VRAM/card=27.545 GiB` (`165.98 LL / 166.21 Bal`, `0 B` extra)**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **Decision:** **KEEP `B70_DSV41_TOK_ROWS_512=1` default-ON (`IQ1_S` & `IQ2_S` GO; `IQ2_XXS` NO-GO gated off; `IQ2_XS` down excluded when `n_tiles_9to16 > 0`).**

## Shipped Design (`deepseek41_moe_int8_fast.hpp`, `deepseek41_graph.hpp`)

- Naive per-thread `RC=16` token rows lost `0.75–0.96×` on Card 4; Opus 5.6 switched the 16-row path to **load rows once into SLM** (`28 KiB` `IQ1_S` / `32 KiB` `IQ2_S`, `grf=128`, `0` spill, `0` private, `0` scratch; all 39 existing INT8 MoE kernels byte-identical).
- Saves **`3,840 B/tok/peer`** over PCIe P2P (`~3.15 / 6.29 GiB` on 4K/8K prefills) plus avoids redundant 6-rank `QuantKernel` on `x` (and `act` quant for `IQ1_S`/`IQ2_S`).
- Card-4 cold-DRAM ABBA (`M=301..512`, ~43 experts/rank, avg 4 routings):
  - **`IQ1_S`**: **`1.04–1.07×`** per rank (`1.01–1.03×` charging full owner export) — **GO**
  - **`IQ2_S`**: **`1.02–1.05×`** per rank (`1.00–1.04×` charging full owner export) — **GO**
  - **`IQ2_XXS`**: `0.99–1.00×` (`0.97–0.98×` w/ export) — **NO-GO (gated off)**
  - **`IQ2_XS` down**: strictly excluded when `n_tiles_9to16 > 0` (`52/52` declined cleanly).
- Shared `tok_rows_512_effective()` drives BOTH `HostCacheKey` **bit `23`** and startup banner `tok_rows_512=%d` (`14:14:14` format-arg match).

## Dual Audits & Fixes

- **Gemini 4 Carbon Pro (`1f491852`):** `GO` (`0 P0 / 0 P1 / 4 P2`).
- **Codex Astra 6.3 `high` (`task-115130`):** `FIX-FIRST` (`0 P0 / 0 P1 / 4 P2` — zero kernel/SLM/barrier/UB bugs).
- Folded before build: pinned `.tok512 = false` in `test_w29f_dsv41_moe_fast_gpu.cpp`, tightened `tok_rows_512_effective()` (`ep_comm->p2p_edge_count() > 0` + `m16 && packed_lut` at `max_chunk <= 300`), distinct `0x11`/`0x22` payload fills + `std::strtol` in `test_w29k_dsv41_tok512_gpu.cpp`.
- Card-4 gate: **`OK token rows 512: 4642 checks, 0 failed, 0-ULP`** (incl. NaN/Inf rows, `0` faults).

## Live `6× B70 EP=6` `slots=1` ABBA (`10/10` Exact `0-ULP`)

| Metric | `off (tok512=0)` ABBA | `on (tok512=1)` ABBA | Delta (`on` vs `off`) |
|---|---:|---:|---:|
| Lossless `P2048` | `337.95` (`6060.0 ms`) | `337.23` (`6073.0 ms`) | `-0.21%` (`tok_rows_512=0`) |
| Balanced `canon_mean` | `100.57` | `100.55` | `-0.02%` |
| **Balanced `P2048`** | `1,842.75` (`1111.4 ms`) | **`1,886.31` (`1085.7 ms`, ATH!)** | **`+2.36%` (`-25.7 ms`)** |
| **Balanced `P4096`** | `2,008.42` (`2039.4 ms`) | **`2,030.13` (`2017.6 ms`, peak `2,038.0` ATH!)** | **`+1.08%` (`-21.8 ms`)** |
| **Balanced `P8192`** | `2,308.58` (`3548.5 ms`) | **`2,334.49` (`3509.1 ms`, peak `2,336.6` ATH!)** | **`+1.12%` (`-39.4 ms`)** |
| **`ep_prof_P4096`** | `1,886.72` (`d2h 1.302s`, `enq 0.670s`, `wait 0.808s`) | **`1,924.63` (`d2h 1.256s`, `enq 0.611s`, `wait 0.785s`)** | **`+2.01%` (`-128 ms` total!)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm ABBA (`C=32`)

| Workload | Arm | Wall (s) | Out | Steady | PF | Hit | RPM | TTFT p50/p95 (ms) | ITL p50/p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared_prefix` | `off` avg (`a,a2`) | `17.922` | `447.7` | `469.2` | `7,099.7` | `5,938.8` | `107.15` | `3543/6112` | `45.6/175.9` |
| **`shared_prefix`** | **`on` avg (`b1,b2`)** | **`17.848 (-74.5 ms)`** | `442.0` | `463.2` | **`7,126.7 (+0.38%)`** | **`5,961.3`** | **`107.60 (peak 107.7 ATH!)`** | **`3534/6099`** | **`45.45 (peak 45.4 ATH!)`/176.0** |
| `independent` | `off` | `47.255` | `173.4` | `282.2` | `1,623.8` | `0.0` | `40.6` | `32865/35372` | `46.0/187.2` |
| **`independent`** | **`on`** | **`46.514 (-741 ms, -1.57%!)`** | **`176.1 (+1.56% ATH!)`** | **`288.3 (+2.16% ATH!)`** | **`1,658.2 (+2.12% ATH!)`** | `0.0` | **`41.3 (+1.72% ATH!)`** | **`31989/34631 (-876/-741 ms!)`** | **`46.0/185.6 (ATH!)`** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29J (`17,091` tok) | W29K (`16,867` tok) | Delta (W29K vs W29J) |
|---|---:|---:|---:|
| **`ep_moe_s`** | `9.489255 s` | **`9.385014 s`** | **`-104.2 ms (-1.10%, -678.0 ms / -6.74% vs W29G!)`** |
| `wo_ab_s` | `2.453043 s` | `2.458140 s` | `+5.1 ms` |
| `shexp_s` | `2.050733 s` | `2.042918 s` | `-7.8 ms` |
| `qkv_proj_s` | `2.000094 s` | `1.998765 s` | `-1.3 ms` |
| `mla_attn_s` | `1.988649 s` | `1.979460 s` | `-9.2 ms` |
| `hc_norm_s` | `1.445902 s` | `1.431813 s` | `-14.1 ms` |
| `handoff_engram_s` | `0.912727 s` | `0.922043 s` | `+9.3 ms` |
| `router_top6_s` | `0.467843 s` | `0.470838 s` | `+3.0 ms` |
| `head_s` | `0.438349 s` | `0.436155 s` | `-2.2 ms` |
| `select_topk_s` | `0.422756 s` | `0.420776 s` | `-2.0 ms` |
| `commit_src_s` | `0.110689 s` | `0.111639 s` | `+1.0 ms` |
| **`wall_s` / `PF` / `RPM`** | `19.577` / `6,854.1` / `98.1` | **`19.484` / `6,873.5` / `98.5`** | **`-93 ms` (`+19.4 PF`, `+0.4 rpm`)** |
