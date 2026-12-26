models: opus=W30B kimi=W30B astra=W30B carbon=W30B

# DeepSeek-V4.1 Wave-30B (#637) Receipt — Distributed Source-20 Index Selection (`B70_DSV41_DIST_IDX20`)

- Wave stamp: `models: opus=W30B kimi=W30B astra=W30B carbon=W30B`
- Config: `6× B70 EP=6`, `--ctx 65536`, `--kv f16`, `slots=1`, `spec=5`, toggled env `B70_DSV41_DIST_IDX20` only.
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf`; PLE: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file`; DSpark: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`
- Binary SHA-256: `3c0dc1828736d6a47316ec0ed298a6d826898168edc61bd36ec1497189fe2d08`
- Baseline binary SHA-256: `9316535cdd6e29dfe3e74e0cefc4bcf512017b131901f977c50d2adbaf4121c7`
- Live gate JSON: `/tmp/w30b_live/gate_all.json` (`sha256=d7a7ca5c30c10b48eba4aa648043332e8ab7c206b1c0823ca9ebc28574404767`), gate `ok=True`.
- **Overall parity, banner, WARN, GPU-fault and VRAM verdicts:** Balanced parity `3/3` exact `0-ULP` (all_exact=`True`, banner ok=`True`); Lossless parity `1/1` exact `0-ULP` (all_exact=`True`, banner ok=`True`); WARNs=`0`; GPU faults=`0`.

## Balanced `6× B70 EP=6` ABBA (`slots=1`, `spec=5`, FP16 KV)

- Exact `0-ULP` token/ID parity across all 4 arms per workload: **3/3** (`all_exact=True`, `tok_ids`+`eos_id`+`done_n`).
- Banner `dist_idx20=0` on `off_a`/`off_a2` and `dist_idx20=1` on `on_b1`/`on_b2`: `True` (banners `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}`).

| Workload | `off` prefill (tok/s) | `off` ms | `on` prefill (tok/s) | `on` ms | Speedup (`on`/`off`) | ms delta | `off` gen (tok/s) | `on` gen (tok/s) | Exact `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P16K` | 2694.55 | 6080.45 | **2691.80** | **6086.64** | **0.9990× (-0.10%)** | +6.18 | 113.14 | 113.63 | True |
| `P32K` | 2815.47 | 11638.56 | **2857.43** | **11467.67** | **1.0149× (+1.49%)** | -170.89 | 131.50 | 132.62 | True |
| `P64K` | 2740.94 | 23714.51 | **2845.24** | **22845.13** | **1.0381× (+3.81%)** | -869.38 | 136.90 | 137.95 | True |

Per-arm `Balanced` detail:

| Arm | `dist_idx20` banner | `P16K` tok/s (`ms`) | `P32K` tok/s (`ms`) | `P64K` tok/s (`ms`) | VRAM | `min_free` | WARNs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `off_a` | 0 | 2699.35 (6069.61) | 2818.77 (11624.91) | 2742.60 (23700.13) | 166.47 GiB | 3.139 GiB | 0 |
| `on_b1` | 1 | 2692.06 (6086.04) | 2858.54 (11463.21) | 2846.13 (22838.02) | 166.47 GiB | 3.139 GiB | 0 |
| `on_b2` | 1 | 2691.54 (6087.23) | 2856.31 (11472.13) | 2844.36 (22852.24) | 166.47 GiB | 3.139 GiB | 0 |
| `off_a2` | 0 | 2689.74 (6091.30) | 2812.17 (11652.21) | 2739.28 (23728.90) | 166.47 GiB | 3.139 GiB | 0 |

## Lossless `6× B70 EP=6` ABBA (`slots=1`, `spec=5`, FP16 KV)

- Exact `0-ULP` token/ID parity across all 4 arms per workload: **1/1** (`all_exact=True`, `tok_ids`+`eos_id`+`done_n`).
- Banner `dist_idx20=0` on `off_a`/`off_a2` and `dist_idx20=1` on `on_b1`/`on_b2`: `True` (banners `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}`).

| Workload | `off` prefill (tok/s) | `off` ms | `on` prefill (tok/s) | `on` ms | Speedup (`on`/`off`) | ms delta | `off` gen (tok/s) | `on` gen (tok/s) | Exact `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P32K` | 534.47 | 61308.79 | **538.05** | **60901.52** | **1.0067× (+0.67%)** | -407.26 | 74.25 | 75.12 | True |

Per-arm `Lossless` detail:

| Arm | `dist_idx20` banner | `P32K` tok/s (`ms`) | VRAM | `min_free` | WARNs |
|---|---:|---:|---:|---:|---:|
| `off_a` | 0 | 534.28 (61330.84) | 166.25 GiB | 3.254 GiB | 0 |
| `on_b1` | 1 | 537.71 (60940.28) | 166.25 GiB | 3.254 GiB | 0 |
| `on_b2` | 1 | 538.39 (60862.77) | 166.25 GiB | 3.254 GiB | 0 |
| `off_a2` | 0 | 534.67 (61286.74) | 166.25 GiB | 3.254 GiB | 0 |

## `B70_DSV41_BLOCK_PROFILE=1` — `select_topk_s` (and bucket deltas)

- `select_topk_s` per target request from the `block_profile:` line flushed by the post-request `R`; profiling flags (`BLOCK_PROFILE=1` and `EP_PROFILE=1`) were symmetric on `off` and `on`.

| Workload | `off` `select_topk_s` (s) | `on` `select_topk_s` (s) | Delta (ms) | Ratio (`on`/`off`) | `off` prefill (tok/s) | `on` prefill (tok/s) | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `P32K` | 1.142202 | 0.969056 | -173.146 | 0.8484× | 2770.18 | 2817.38 | True |
| `P64K` | 3.755435 | 2.861282 | -894.153 | 0.7619× | 2703.42 | 2810.34 | True |

## `B70_DSV41_EP_PROFILE=1` — `ep mirror` (`kMirror`) bytes/s and mirror time

- From `~DeepSeek41Graph()` cumulative `ep mirror calls … s … MiB` of each dedicated single-workload server (warmup was 128 tokens, below the `M >= 288` distributed threshold, so distributed source-20 mirror traffic comes from the target prefill). `bytes/s` = `MiB × 2^20 / mirror_s`.

| Workload | Side | `mirror` calls | `mirror` s | `mirror` MiB | `mirror` bytes/s | `mirror` MiB/s |
|---|---|---:|---:|---:|---:|---:|
| `P32K` | `off` | 78 | 0.476 | 468.9 | 1,032,935,476 | 985.08 |
| `P32K` | `on` | 78 | 0.309 | 631.9 | 2,144,320,953 | 2,044.98 |
| `P64K` | `off` | 142 | 1.840 | 1051.2 | 599,056,028 | 571.30 |
| `P64K` | `on` | 142 | 0.964 | 1588.4 | 1,727,757,384 | 1,647.72 |

## Parity, VRAM, WARNs and GPU Faults

- Balanced parity: `3/3` (`{'P16K': True, 'P32K': True, 'P64K': True}`).
- Lossless parity: `1/1` (`{'P32K': True}`).
- Profile-arm parity (`off` vs `on`): `{'P32K': True, 'P64K': True}`.
- **VRAM:** ABBA `off` mean `166.36 GiB` vs `on` mean `166.36 GiB` (diff `+0.000 GiB`); all-arm minimum `min_free` at ready = `3.139 GiB` (`vram_fit=True`, expected `~166.5 GiB` total VRAM on `--ctx 65536`).
- **WARNs:** `0` across all recorded arms. **GPU faults (`dmesg`/`journalctl -k`):** `0`.

## Provenance Inputs

- **`.ze_info`:** `/mnt/fast-ai/tmp/w30b/zeinfo_arcane_w30b.json` (`sha256=be289cd47df102da6daf945dfc612fc3aa6b7c54cfa636b80ade12b3cef10013`, `1594` B, format `json`)

- **Card-4 test summary:** `/mnt/fast-ai/tmp/w30b/gate2.txt` (`sha256=d02d4d170f38fbb242476429948a9def1c707be57a43bad1f95bf688b22bfb1b`, format `text`).

| Card-4 metric | Value |
|---|---|
| `pci` | `0000:a3:00.0` |
| `cases` | `405/405` (`transport 99/99`, `reject 69/69`, `select 237/237`) |
| `values` | `104721408` |
| `diff_bits` | `0` |
| `masked_blocks_kept` | `120` (row-0 masked tail `2038..2047` at `pos0=16300, M=512`) |
| `zeinfo` (standalone) | `images=58, kernels=58, spills=0, priv=0, tb=0` (`11s` compile) |
| `syntax` (`mla_moe_tu.cpp`) | `bmg rc=0 81s warnings=0` · `lpg rc=0 56s warnings=0` |

- **Dual audits & P0 lost-wakeup fix:**
  - **Gemini 4 Carbon Pro (`abe3ccfe`):** **`GO`** (`0 P0 / 0 P1 / 2 P2` — standalone unwind notes folded into `dsv41_ep.hpp`).
  - **Codex Astra 6.3 `high`:** initial `FIX-FIRST` (`0 P0 / 2 P1 / 6 P2` — all P1/P2 folded & re-verified: full `[M, iq_dim]`/`[M, iw_dim]` overlap checks, unified `try/catch` across abandoned-scatter recovery/producer copies/wait/pulls, stored `(m1, m2, M)` split match in `allgather_source20_idx`, plus GPU test hardening).
  - **P0 GCC 13 `libstdc++` PR 113148 lost-wakeup fix (`dsv41_ep.hpp` `:1589, :1698, :1706, :1729, :1742`):** Live-run #1 hit two pre-existing `EpRankWorkerPool` / `ep6_parallel_dispatch` deadlocks (`bal_off_a P32K` & `bal_on_b2 P64K`, `gdb` showed Thread 5 parked forever in `export_state.wait(0)` with `export_state == 1`). Upgraded all 3 `std::atomic::wait`/`notify_*` sites to `std::memory_order_seq_cst` + added 25,000-iter `SPIN_ITERS=0` stress test in `arcane/tests/test_w29h_ep_cpu.cpp` (passed `-O2`, `ASan+UBSan`, and `TSan [setarch -R]`). Live-run #2 completed all 12 arms with zero stalls.
  - **Companion Track B (`test_dsv41_w30b_dist_idx20_cpu.py`, registered in CI):** `2/2 OK`, `W30B_DIST_IDX20_CPU_TEST PASS` (`3.568s`, ASan+UBSan `-Werror`).

