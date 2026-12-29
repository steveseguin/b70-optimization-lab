# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AS Receipt

- **Date (UTC):** 2026-12-28
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0, `--kv f16` (full 16-bit KV)
- **Base commit (`HEAD == origin/main`):** `983631c4a85824257d69b9f6802faa5109bdc86f` ([Wave-2AR](muse-glimmer-1x-wave2ar.md))
- **Scope:** Production changes in four headers — [`arcane/src/models/muse_glimmer_iq_strip_q8p.hpp`](../arcane/src/models/muse_glimmer_iq_strip_q8p.hpp), [`arcane/src/models/muse_glimmer_q8p_int8.hpp`](../arcane/src/models/muse_glimmer_q8p_int8.hpp), [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp), [`arcane/src/models/muse_glimmer_q4k_raw_fast.hpp`](../arcane/src/models/muse_glimmer_q4k_raw_fast.hpp) — plus test/harness files [`test_muse_2am_wiring_cpu.cpp`](../arcane/tests/test_muse_2am_wiring_cpu.cpp), [`test_muse_2as_unpack_gpu.cpp`](../arcane/tests/test_muse_2as_unpack_gpu.cpp), [`test_muse_2as_q8p_narrow_gpu.cpp`](../arcane/tests/test_muse_2as_q8p_narrow_gpu.cpp), and [`bench_muse_2as_abba.py`](../arcane/tests/bench_muse_2as_abba.py). Uncommitted on `main` per wave instructions. Step-6 close-out edited **only** the 5 receipt/playbook docs (`results/muse-glimmer-1x-wave2as.{json,md}`, `CURRENT.md`, `playbook/PATTERNS.md`, `playbook/ANTI-PATTERNS.md`) — **no C++/Python/test/script edits, no `icpx`/`ocloc`/`build.sh`/GPU runs, no git commit or push**.
- **Stamps:**
  - `models: opus=TrackA-UnpackKernel kimi=TrackB-Q8Split-ABBA-Step6 astra=audit-high carbon=Scout-Audit-DeltaReAudit`
  - `playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`

## Headline Results & Honest `overall_ok=False` Note

- **Track A — `UnpackKernel` Direct-VNNI Integer Unpack + `IQ4_XS` Pair-LUT (`B70_MUSE_IQ_STRIP_CHAIN_ALL=1` default unchanged):** Integer code construction for `Q3_K`/`Q2_K`/`Q2_0`/`IQ1_*`, a `512 B` `int8` pair-LUT for `IQ4_XS` (one gather yields two weights), and **retained pre-expanded `FP16` SLM grids for `IQ3_*`/`IQ2_*`** (compact `int8` SLM grids regressed `IQ3_*`/`IQ2_*` `unpack_us` by `+1.4%` to `+22.5%` (exact `+1.36%` to `+22.55%`) and were not shipped). `M=512 warm` aggregate `chain_all` `unpack_us` over all **28 rows** (7 types × 4 projections) dropped **`4,236.4 → 3,704.8 us` (`-12.55%`)**.
- **Live Card-0 `iq_prefill` (`CHAIN_ALL` `0→1→1→0`):** **`1,406.328 → 2,000.812 tok/s` (`1.422721×`, `+42.2721%` ≈ `+42.27%` vs `CHAIN_ALL=0`; `1.016098×` / `+1.61%` vs Wave-2AR `1,969.113 tok/s` baseline)** — crossing **`2,000 tok/s`** on Balanced `GSQ-RCO-IQ3_XXS P2048` at **`12.29 → 12.29 GiB` VRAM (`0 B` delta)**.
- **Track B — Narrow `Q8_0_P` `Q8SplitKernel` `WK=13` (`B70_MUSE_Q8P_NARROW_WK=13` default, `=0` rollback verified):** Exact-divisor `WK=13` (`13 KiB` SLM, `2` superblocks/thread at `K=6656`, `AHEAD=true` prefetch) for narrow `Q8_0_P` `wk`/`wv` (`width<=512`, `K>4096` divisible by `WK`, `M<=16`, Balanced/Speed only). Standalone `wk+wv` `M=16` **`43.63 → 19.99 us` cold (`2.183×`) and `35.33 → 10.94 us` warm (`3.23×`)**; live DF2 Balanced decode **`156.6517 → 161.0562 tok/s` (`1.028117×`, `+2.81%`)** at **`14.11 → 14.11 GiB` VRAM (`0 B` delta)**.
- **`B70_MUSE_Q4K_RAW_FAST` kept default `false`:** An opt-in `0→1` ablation **helped** Lossless `DF2 LL` at `M<=16` (`93.9805 → 97.4365 tok/s`, `+3.68%`, exact SHA `63eccb280e00`) and opt-in `RAW_DPAS=1` helped Balanced `P2048` (`+3.47%`), **but opt-in `RAW_FAST=1` (`RAW_DPAS=0`) regressed Balanced `P2048` `1,986.298 → 1,918.0585 tok/s` (`ratio=0.965645`, `-3.44%`)** vs `bf16_split2` XMX and also changes Lossless `M>=8` arithmetic (Astra P1-1).
- **Why receipt `overall_ok=False` (honest label):** Runner marker **`WAVE_2AS_TRACK_B_PASS=0`**, top-level `pass=False`, `overall_ok=False` are caused **strictly** by that **opt-in `p2048_raw_fast_abba` ablation** failing its `0.98` non-regression gate (`nonreg_ok=False`), which sets `gsq_decode_df2.pass=False`. **Every other section and sub-block passed** (`iq_prefill`, `df2_bal_narrow_wk`, `df2_ll_raw_fast`, `p2048_dpas_abba`, `quality`, `ll_parity`, `golden`, `rollback` 5/5), with **`TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`**. The ablation empirically validates keeping `B70_MUSE_Q4K_RAW_FAST` default `false`.

## Production Binary & `.ze_info --baseline`

- **Dual-install verified on disk in close-out:** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` both have SHA-256 `31a78311ca4ea9b6e15bcffb92e2668a699e1e183995247cb2b272143b87e521`; `arcane/build/arcane -> b70_engine` symlink intact. Receipt `postflight_binary_sha_match=True`.
  - Wave-2AR baseline SHA-256: `bec0757cc69eb3290024ad5c814cf09e4a021995e72d92650398f3fa9d37609d` (`kernels=6338`).
- **`.ze_info` (`/tmp/muse_2as/zeinfo_2as.json`, baseline `bec0757c…`):** `images=69 (+0), kernels=6340 (+2 vs Wave-2AR 6338), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]`. Spills, private-memory kernels, and thread-buffer kernels all unchanged.

## Standalone Card-0 Verification (Exact Counts)

| Check | Codegen (spills / priv / thread-buffers) | Result |
|---|---|---|
| `env-check --strict-allowlist` | — | **`ok: true`, `scanned=88`, `violations=[]`, `stale_allowlist=[]`** |
| `test_muse_2am_wiring_cpu` | — | **`checks=267 failures=0 skipped_groups=0`** |
| `test_muse_2as_unpack_gpu` (`test_unpack_reverify`, `d913c472…`) | `images=3`, **`13` kernels, `0/0/0`** | **`336 checks, 0 failures`** (`unpack_reverify_exact.log` and `unpack_fp16g_exact.log`; all 11 types exact `ok`) |
| `test_muse_2ar_iq_strip_v3_gpu` (**pre-comment-edit**) (`test_iq_strip_v3_fp16g`) | `images=3`, **`29` kernels, `0/0/0`** | **`23,010/23,010 PASS`**: `guards 12,103` + `exact 3,293` + `parity 2,574` + `bench 5,040`, `NEW_FAULTS=0` (`v3_fp16g_{guards,exact,parity,bench}.log`) |
| `test_muse_2as_q8p_narrow_gpu` (`test_q8p_narrow_reverify`, `4f0833d8…`) | `images=6`, **`865` kernels, `0/0/0`** | **`checks=1054624 failures=0`** (`GPU_MUSE_2AS_Q8P_NARROW PASS`, `q8p_narrow_reverify_verify.log`); conflicting `--verify-only --bench-only` exits **`2`** before GPU access |
| `bench_muse_2as_abba.py --self-test` | — | **`SELF_TEST checks=297 failures=0`** (`kimi_abba_fixes.log`) |

*Note on Q8P-narrow logs:* `q8p_narrow_reverify_verify.log` (`--verify-only`) reports `checks=1054624`; the earlier combined verify+bench run in `q8p_narrow_run.log` ended `GPU_MUSE_2AS_Q8P_NARROW PASS checks=1054732 failures=0` (bench includes extra checks).

## Standalone Performance Tables

### 1. `chain_all` `gate_up` `19968×6656 M=512` — Wave-2AS (`v3_fp16g_bench.log`) vs Wave-2AR (`v3_post_bench.log`)

`UnpackKernel` `unpack_us` and total `wall_us` drop on **all 7 `M=512` types in both cold and warm arms** (`chain_all` impl):

| Type | Cache | `unpack_us` pre → post | `unpack` Δ% | `wall_us` pre → post | `wall` Δ% |
|---|---|---|---|---|---|
| `IQ3_S` | cold | `275.9 → 240.2` | `-12.94%` | `1029.0 → 984.0` | `-4.37%` |
| `IQ3_S` | warm | `287.3 → 249.4` | `-13.19%` | `995.9 → 963.3` | `-3.27%` |
| `IQ3_XXS` | cold | `270.5 → 226.6` | `-16.23%` | `1014.1 → 961.2` | `-5.22%` |
| `IQ3_XXS` | warm | `276.1 → 234.2` | `-15.18%` | `992.5 → 950.9` | `-4.19%` |
| `IQ2_S` | cold | `233.6 → 216.1` | `-7.49%` | `999.4 → 982.2` | `-1.72%` |
| `IQ2_S` | warm | `239.9 → 220.8` | `-7.96%` | `953.1 → 948.4` | `-0.49%` |
| `Q2_K` | cold | `214.3 → 188.5` | `-12.04%` | `1091.6 → 1051.9` | `-3.64%` |
| `Q2_K` | warm | `220.9 → 193.8` | `-12.27%` | `1058.9 → 1032.3` | `-2.51%` |
| `Q3_K` | cold | `258.8 → 227.1` | `-12.25%` | `1073.4 → 1064.5` | `-0.83%` |
| `Q3_K` | warm | `264.1 → 234.2` | `-11.32%` | `1031.7 → 965.3` | `-6.44%` |
| `IQ4_XS` | cold | `338.4 → 257.7` | `-23.85%` | `1110.8 → 1030.3` | `-7.25%` |
| `IQ4_XS` | warm | `361.1 → 271.2` | `-24.90%` | `1089.7 → 996.4` | `-8.56%` |
| `Q2_0` | cold | `196.0 → 168.8` | `-13.88%` | `1005.9 → 959.9` | `-4.57%` |
| `Q2_0` | warm | `199.1 → 173.6` | `-12.81%` | `990.6 → 938.9` | `-5.22%` |
| **7-type `gate_up` sum** | **cold / warm** | **`1,787.5 → 1,525.0` / `1,848.5 → 1,577.2`** | **`-14.69%` / `-14.68%`** | — | — |
| **28-row `M=512` warm sum (7 types × 4 projs)** | **warm** | **`4,236.4 → 3,704.8`** | **`-12.55%`** | — | — |

- **Whole-bench summary lines (`M=512`, all 28 rows):** Wave-2AR `Hybrid-B 2.14x`, `chain_all 2.97x` of `DpasKernel` (`1.39x` of Hybrid-B) warm → Wave-2AS **`Hybrid-B 2.19x`, `chain_all 3.06x` of `DpasKernel` (`1.40x` of Hybrid-B)** warm; cold `chain_all 2.93x → 3.01x` of `DpasKernel` (`1.38x → 1.39x` of Hybrid-B). Standalone `parity` `relL2` for `chain_all` remains `~1.2e-2–1.4e-2` (lossy Balanced/Speed weight requant + `x` rounding; Lossless excluded).
- **Rejected compact `int8` SLM grid variant (`v3_mad_bench.log` vs Wave-2AR):** `IQ3_*`/`IQ2_*` `chain_all` `unpack_us` rose **`+1.36%` (`IQ3_XXS qkv_gate` `512` warm) to `+22.55%` (`IQ2_S wo` `512` warm)** due to `grid8_to_slm` + `uint8->hf` + `sign_bytes` and integer `round4`/`tie` conversion ALU — reverted to `FP16` SLM grids for `IQ3_*`/`IQ2_*`.

### 2. Narrow `Q8_0_P` `Q8SplitKernel` `WK` Sweep (`q8p_narrow_run.log`, `M=16`, `width=512`, `K=6656`)

| Workload | Config | `cold_us` (`GB/s`) | `warm_us` (`GB/s`) | `warm_burst_us` (`GB/s`) | Cold speedup vs `WK=1` | Warm speedup vs `WK=1` | SLM / WG |
|---|---|---|---|---|---|---|---|
| `wk+wv (256+256)` | `WK=1_A0` | `43.63` (`82.99`) | `35.33` (`102.50`) | `29.51` (`122.69`) | `1.000` | `1.000` | `64 B` (`1` thread) |
| `wk+wv (256+256)` | **`WK=13_A1`** | **`19.99` (`181.15`)** | **`10.94` (`330.96`)** | `4.03` (`897.64`) | **`2.183×`** | **`3.23×`** (`3.229×`) | **`13 KiB` (`13` threads)** |
| `wk+wv (256+256)` | `WK=26_A1` | `19.72` (`183.60`) | `11.06` (`327.35`) | `3.47` (`1,043.42`) | `2.212×` | `3.19×` (`3.194×`) | `26 KiB` (`26` threads) |
| `single_N512` | `WK=1_A0` | `43.33` (`83.56`) | `35.43` (`102.21`) | `29.54` (`122.57`) | `1.000` | `1.000` | `64 B` |
| `single_N512` | **`WK=13_A1`** | **`19.37` (`186.92`)** | **`10.54` (`343.37`)** | `4.02` (`899.99`) | **`2.237×`** | **`3.36×`** (`3.361×`) | **`13 KiB`** |
| `single_N512` | `WK=26_A1` | `20.05` (`180.61`) | `11.08` (`326.78`) | `3.62` (`1,001.54`) | `2.161×` | `3.20×` (`3.198×`) | `26 KiB` |

- **Why `WK=13` beats `WK=26` despite fewer threads:** `K=6656` has `26` superblocks of `256 K`; `WK=13` gives **exactly `2` superblocks per thread** so the `AHEAD=true` prefetch of `b + WK` is live (for `WK=26` one thread covers all `K` and issues **no** `AHEAD` prefetch). `WK=13` wins warm on both workloads (`10.94` vs `11.06 us`; `10.54` vs `11.08 us`) while **halving SLM (`13 KiB` vs `26 KiB`)**.
- **Precision & guards:** Row reduction order differs from `WK=1` (`vsWK1` `relL2 ~1.1e-7–1.4e-7`, `cpuRef_relL2(13/26) ~2.2e-5–2.4e-5`); fixed for a given `WK` and `M` (Balanced/Speed only, never Lossless). Shape guards `K=4096` (`guard_K4096_w512`), `K=5120` (`guard_K5120_w512`), and `width=4608` (`guard_w4608_K6656`) passed.

## Live Card-0 ABBA Details

Raw receipt: `/tmp/muse_2as/abba_2as/run_20261228_205450/receipt.json`; run log: `/tmp/muse_2as/abba_2as_run.log`. `elapsed_s=465.2`, `postflight_binary_sha_match=True`, `faults_ok=True`, **`TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`**, `unreaped_pid=null`, no campaign or GPU-fault abort. Section `pass` flags: `iq_prefill=True`, `gsq_decode_df2=False` (sole sub-block `p2048_raw_fast_abba`), `quality=True`, `ll_parity=True`, `golden=True`, `rollback=True`.

### 1. `iq_prefill` (`pass=True`, Balanced `GSQ-RCO-IQ3_XXS P2048`, `--kv f16`)

| Arm | `CHAIN_ALL` | `P2048` Prefill (`tok/s`) | Prefill `ms` | Greedy `sha12` | `iq_strip` dispatches | `q8p_narrow` dispatches | VRAM (`GiB`) |
|---|---|---|---|---|---|---|---|
| `A0` | `0` | `1407.115` | `1455.46` | `9e2a3636e172` | `1232` | `0` | `12.29` |
| `B0` | `1` | `1999.219` | `1024.4` | `a035bd5b990f` | `1232` | `0` | `12.29` |
| `B1` | `1` | `2002.405` | `1022.77` | `a035bd5b990f` | `1232` | `0` | `12.29` |
| `A1` | `0` | `1405.541` | `1457.09` | `9e2a3636e172` | `1232` | `0` | `12.29` |
| **ABBA mean** | — | **`1406.328 → 2000.812`** (`1.422721×`, `+42.2721%` ≈ `+42.27%`) | — | — | `1232 → 1232` | `0` | `12.29 → 12.29` (`0 B` delta at `0.01 GiB` resolution) |

- `rb_equal=True` (`A0 == A1`, `0` differing tokens, SHA equal), `b_rep_ok=True` (`B0 == B1`), `speed_gate_mean_b_gt_a=True`, `dispatches_positive_ok=True`.
- **Vs Wave-2AR `chain_all` baseline:** `2000.812 / 1969.113` = **`1.016098×` (`+1.61%`)** (`wave2ar_chain_all_baseline_tok_s=1969.113`, `chain_all_1_vs_wave2ar_baseline_ratio=1.016098`). Note A and B both contain Wave-2AS `UnpackKernel`; `CHAIN_ALL=0` differs in strip GEMM chain/weight-requant routing, which is why the Wave-2AR historical ratio is also reported.
- **`V2=0` reference arm (`Wave-2AP` `p32`):** `1204.097 tok/s` (`sha12=4a3fcd551a13`, `disp=1140`, `12.29 GiB`, `gate_ok=True`).

### 2. `B70_PROF=1` (`2461` tokens, `5` steps, `492.20 tok/step`)

Prefill **`1202.2 → 1612.1 tok/s`**; `wall` **`344.460 → 243.482 ms/step`** (`gpu_busy` `329.513 → 226.917 ms/step`); `iq_strip_stats` `dispatches=1540` in both. `B70_PROF` attributes `UnpackKernel` time inside its enclosing GEMM scope.

| 4-GEMM bucket | `CHAIN_ALL=0` ms/step | `CHAIN_ALL=1` ms/step | Ratio | Launches/step (`0 → 1`) | Effective GB/s (`0 → 1`) |
|---|---|---|---|---|---|
| `gate_up` | `165.775` | `106.717` | `1.553×` | `4421.0 → 4264.0` | `29.1 → 45.2` |
| `down` | `82.818` | `56.161` | `1.475×` | `2120.8 → 2055.2` | `32.3 → 47.7` |
| `qkv_gate` | `40.112` | `27.598` | `1.453×` | `1124.0 → 970.0` | `27.7 → 40.3` |
| `wo` | `15.946` | `12.103` | `1.318×` | `461.0 → 461.0` | `37.3 → 49.1` |
| **4 GEMMs total** | **`304.651`** | **`202.579`** | **`1.504×` (`-102.072 ms/step`)** | — | — |

### 3. `gsq_decode_df2` (`pass=False` overall solely from `p2048_raw_fast_abba`)

#### 3a. `df2_bal_narrow_wk` (`pass=True`, `NARROW_WK` `0→13` ABBA, Balanced DF2 `--spec 15`, `gen=128`)

| Arm | `NARROW_WK` | `code` (`tok/s`) | `math` (`tok/s`) | `prose` (`tok/s`) | `q8p_narrow` dispatches | VRAM (`GiB`) |
|---|---|---|---|---|---|---|
| `A0` | `0` | `133.408` | `225.114` | `111.19` | `0` | `14.11` |
| `B0` | `13` | `135.412` | `233.717` | `114.299` | `1508` | `14.11` |
| `B1` | `13` | `135.168` | `233.739` | `114.002` | `1508` | `14.11` |
| `A1` | `0` | `132.524` | `227.253` | `110.421` | `0` | `14.11` |
| **Mean A vs Mean B** | — | `132.966 → 135.290` (`+1.75%`) | `226.1835 → 233.728` (`+3.34%`) | `110.8055 → 114.1505` (`+3.02%`) | **`0` on A, `1508` on B** | **`14.11 → 14.11`** |

- **Overall decode mean:** **`156.6517 → 161.0562 tok/s` (`1.028117×`, `+2.8117%` ≈ `+2.81%`)** (`mean_decode_tok_s_a0_b0_b1_a1 = [156.5707, 161.1427, 160.9697, 156.7327]`).
- `repeatability_ok=True` (`A0==A1` and `B0==B1` token parity pass), `14.11 → 14.11 GiB` (`0 B` delta at `0.01 GiB` resolution), `q8p_narrow_dispatches > 0` on `B0`/`B1` (`1508`) and `== 0` on `A0`/`A1` (`0`). `iq_strip_dispatches=0` on all four short-prompt/verify runs (expected). `math` output SHA `63eccb280e00` and `prose` SHA `5565db6978a0` match across all arms; `code` SHA matches within arm (`c09b906f6524` on A, `051759a01385` on B) reflecting the FP32 partial-sum reduction-order difference.

#### 3b. Opt-in `Q4K_RAW_FAST` / `Q4K_RAW_DPAS` Ablations (Defaults Remain `false`)

| Sub-block | `pass` | Env change | `tok/s` mean A → B | Ratio / gain | Non-reg / parity gates |
|---|---|---|---|---|---|
| `df2_ll_raw_fast` | **`True`** | Opt-in `RAW_FAST` `0→1` (`RAW_DPAS=0`, `NARROW_WK=0`, `DF2_GUMBEL=1`) | `93.9805 → 97.4365` (runs `94.089, 97.309, 97.564, 93.872`) | `1.036774×`, **`+3.68%`** | `sha256_exact_match=True`, `df2_plain_prefix_parity=True`; exact SHA12 **`63eccb280e00`** (`63eccb280e00d80b7c2d2ff738fac3d816d3347032c2d346830d5f59a0207efd`) on all 4 arms; VRAM `14.11 → 14.11 GiB` |
| `p2048_dpas_abba` | **`True`** | Opt-in `RAW_DPAS` `0→1` w/ `RAW_FAST=1` (`Q4K_RAW_FAST` also non-default here) | `1915.3285 → 1981.755` (`1917.908, 1985.015, 1978.495, 1912.749`) | `1.034682×`, **`+3.47%`** | `nonreg_ok=True` (`threshold=0.98`); VRAM `12.29 → 12.29 GiB`; lossy FP16 `x` DPAS (`sha12` `f177cc39333d → 4860d37f2891`) |
| **`p2048_raw_fast_abba`** | **`False`** | Opt-in `RAW_FAST` `0→1` w/ `RAW_DPAS=0` | **`1986.298 → 1918.0585`** (`1984.227, 1921.597, 1914.52, 1988.369`) | **`ratio=0.965645`, `-3.4355%` (`-3.44%`)** | **`nonreg_ok=False`** (`threshold=0.98`); VRAM `12.29 → 12.29 GiB` (`sha12` `f4f3b8b774a2 → f177cc39333d`) |

- **Mechanism of the `RAW_FAST=1` tradeoff:** `Q4kExactKernel` computes exact FP32 `Q4_K` dot products (matching `GemvMRKernel` / `B70_XMX_PREFILL=0`, slower vector FMA path at wide `M`) whereas default Balanced `M>=8` prefill uses two-plane BF16 XMX (`bf16_split2`, fast matrix units with one FP32 ULP rounding difference on `x`). At narrow DF2 `LL` (`M<=16` verify/decode) the exact kernel wins `+3.68%` with bit-exact outputs; at wide Balanced `P2048` (`M>=8` prefill) it loses `-3.44%` and changes Lossless `M>=8` tensor arithmetic. Keeping `B70_MUSE_Q4K_RAW_FAST=false` (and `B70_MUSE_Q4K_RAW_DPAS=false`) preserves both speed and Lossless `0-ULP` parity.

### 4. Quality, NIAH, Lossless Parity, Golden & Rollback

- **`quality` (`pass=True`, Balanced greedy `temp=0`, `legacy_off` [`NARROW_WK=0, RAW_FAST=0`] vs `w2as_default` [`NARROW_WK=13, RAW_FAST=0`]):** **`3/3` exact SHA match** (`sha256_equal=True`, `diverged=False`, `prefix_agr=1.0`, `jaccard=1.0`, non-degenerate) on `code` (`948` prompt tok, `sha12=4053c38add5b`), `math` (`964` tok, `ac626418e183`), `prose` (`940` tok, `c3b6122b637a`).
  - **`NIAH` (`1790` prompt tokens, needle `ARCANE-KEY-7391-DELTA`):** `pass=True` on both arms (`niah_pass_legacy_off=True`, `niah_pass_w2as_default=True`), identical text SHA-256 `dab04a25f451bbff5a4e6de17b08a9650373820aac13dd6f7db8dde2afe47294`.
- **`ll_parity` (`pass=True`, Lossless `long_prose` `940` tok, `NARROW_WK=0` vs `13` at default `RAW_FAST=0`):** `sha_exact=True` (`sha256_exact_match=True`), `active=[0, 0]`, `disp=[0, 0]`, `narrow_disp=[0, 0]` — `0-ULP` Lossless preserved (`long_prose` SHA-256 `9107b79e8909248e8dab8ea9116ffd5a6c6055b8be8b4209e30b201fe21f15e8` on both arms).
- **`golden` (`pass=True`, Lossless):** `UD-Q5_K_XL` and `UD-Q4_K_XL` both `pass=True shas_ok=True df2_sha_ok=True df2_parity=True`.
- **`rollback` (`pass=True`, `5/5` checks, all `parity_vs_ref=True`, `total_new_gpu_faults=0`):** `narrow_wk_0_rollback`, `q4k_raw_fast_0_rollback`, `chain_all_0_rollback`, `iq_strip_v2_0_rollback`, `iq_strip_q8p_0_rollback`.

## Audits & Folded Fixes

- **Codex Astra audit (`high`, read-only; `0 P0 / 7 P1 / 6 P2`, initial `VERDICT: BLOCK` — all folded):**
  - Independently emulated integer unpack/indexing in memory: `Q3_K` (`262,144` combinations), `Q2_K` (`4,096`), `IQ1_S/M` (`65,536`), `Q2_0` (`10,998,272`), `IQ4_XS` pair-LUT (`262,144`), all `512` VNNI byte positions, `grid8_to_slm` SLM offsets/barriers, `Q8SplitKernel` `13/26 KiB` SLM & `AHEAD` bounds, and `192` `narrow_wk_shape` `WK/K/M` combinations — all passed source-level consistency.
  - **P1-1 (`Q4K_RAW_FAST` Lossless arithmetic):** Fixed by keeping `B70_MUSE_Q4K_RAW_FAST` default `false` in `muse_glimmer_graph.hpp` (`env_flag(..., false)`), restoring historical `bf16_split2` XMX Lossless `M>=8` prefill arithmetic. Live `p2048_raw_fast_abba` independently confirmed `-3.44%` on Balanced `P2048`.
  - **P1-2/P1-3/P1-6 (harness telemetry & dispatch gates):** `B70_MUSE_IQ_STRIP_STATS=1` on stat-requiring arms; `expected_dispatches="zero"` on short DF2 prompts; real production `int8_rows()` selection exercised in `test_muse_2as_q8p_narrow_gpu.cpp` and live `q8p_narrow_dispatches` counters gated (`>0` on B, `0` on A/rollback/Lossless).
  - **P1-4 & P2-3 (`Q2_0` oracle & sentinel):** Per-block single reciprocal choice (whole-block reference acceptance only, never mixing `43`/`44` across identical factors in one block); `0x7e` sentinel (which is a valid code `126`) replaced by complementary fills on exactness runs.
  - **P1-5 (CPU wiring test API):** `test_muse_2am_wiring_cpu.cpp` migrated to graph-owned config (`checks=267 failures=0 skipped_groups=0`).
  - **P1-7 (self-test fault-reader restore):** `journal_faults_since_or_raise` original saved before first override and restored in outermost `finally`.
  - **P2-1/P2-2/P2-4/P2-5/P2-6:** No new `getenv` added in `muse_glimmer_q8p_int8.hpp` / `muse_glimmer_q4k_raw_fast.hpp` (all Wave-2AS env parsing in `muse_glimmer_graph.hpp`; `env-check --strict-allowlist` `ok: true, scanned=88, violations=[], stale_allowlist=[]`); conflicting CLI flags exit `2`; `chain_all_1_vs_wave2ar_baseline_ratio` explicitly recorded; `repeatability_ok` token parity added on `df2_bal_narrow_wk`; `ZE/UR_RESULT_ERROR_DEVICE_LOST` added to `RE_XE_FAULT` and `unreaped_pid` preserved on exception paths.

## Playbook Curation

- Curated into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md) (merged/refined, non-chronological): exact-divisor `WK=13` (`13 KiB` SLM, `2` superblocks/thread with live `AHEAD` prefetch) narrow `Q8SplitKernel` for narrow `Q8_0_P` `wk`/`wv`, and precision-matched `UnpackKernel` code generation (direct-VNNI integer unpack for `Q3_K`/`Q2_K`/`Q2_0`/`IQ1_*` + `512 B` `int8` pair-LUT for `IQ4_XS` while keeping pre-expanded `FP16` SLM grids for `IQ3_*`/`IQ2_*`), cross-linked from `Transpose-Free Direct-VNNI Strip Packing` and `CHAIN_ALL`.
- Refined [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md) with explicit `Re-open when` triggers: (1) replacing pre-expanded `FP16` SLM grids with compact `int8` SLM grids (`grid8_to_slm` + `uint8->hf` + `sign_bytes`) or integer `round4`/`tie` ALU on `IQ3_*`/`IQ2_*` (`+1.36%` to `+22.55%` `unpack_us` regression); and (2) defaulting `M>=8` prefill (or Lossless prefill) to FP32 `Q4kExactKernel` via `B70_MUSE_Q4K_RAW_FAST=1` (`-3.44%` Balanced `P2048` regression vs `bf16_split2` XMX plus Lossless `M>=8` arithmetic change; narrow opt-in `DF2 LL` `+3.68%` documented separately).
