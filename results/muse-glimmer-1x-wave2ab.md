# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2AB Receipt

models: opus=fa2-q8-s8-v3(ablation+paired-folds) kimi=k3.1-pro(simtxmx-m16-mode1-mode2-0ulp)+k3.2-flash(receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** Track A `0-ULP` `SimtXmxAheadKernel` `Mode=1` (Q5_K `M=16` wide) + `Mode=2`/`kRowV` (Q6_K `M=16`) behind `B70_MUSE_KQ_SIMTXMX_V2=1` default / `=0` rollback to `2W` + Track B `FA2-128 Q8 S8 V3` (`q8s8v2::kFold` paired 16-wide reductions) behind `B70_MUSE_FA2_Q8_S8_V3=1` default / `=0` rollback to `V2` (**Speed/Balanced `--kv q8_0` only**, Lossless `--kv f16` untouched) + Astra signed-zero (`+ 0.0f`) P1.1 fix + Carbon Pro & Codex Astra 6.3 `high` audit folds.
- **Base HEAD:** `6bdd8ec095` (`6bdd8ec095893e41953656aca29c51635112020c`, Wave-2AA commit `muse-glimmer(1x): Wave-2AA 0-ULP SimtXmxQ80M8 + signed-zero parity + audit hardening`) on `main`. Wave-2AB code/test changes remain **uncommitted** in the working tree.
- **Binary:** final dual-installed binary (`arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`) sha256 `2ca51c06b67c4e054bdeac9870cf4c50e335ed49727815ed1d214ceed57626ef` (`267,632,888` bytes, `255M` / `255.23 MiB`, re-verified identical via `sha256sum`). Baseline Wave-2AA binary sha256 `4ed07c6a1287e3c96e353b4b4a1722095cfa03d2ca5cb3848a3386e9e8b40a51`.
- **Scope:** **8 wave files total** — strictly **5 code/test files** (`muse_glimmer_{kq_int8,fa2_128}.hpp` + `arcane/tests/test_muse_{2r_simtxmx,2aa_fa2_bq16,2p_q8_kv_s8_dpas}_gpu.cpp`; `git diff --stat` = `5 files changed, 395 insertions(+), 71 deletions(-)`, all `M`, no untracked code/test files) plus **3 receipt files** (`results/muse-glimmer-1x-wave2ab.{json,md}` and `CURRENT.md`).
- **Zeinfo (`/tmp/wave2ab_zeinfo_diff.json`):** `images=64 (+0)`, `kernels=5965 (+4 vs Wave-2AA 5961)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`. **0 new spills.**
- **Structured receipt:** [muse-glimmer-1x-wave2ab.json](muse-glimmer-1x-wave2ab.json) (prior wave: [muse-glimmer-1x-wave2aa.md](muse-glimmer-1x-wave2aa.md) / [muse-glimmer-1x-wave2aa.json](muse-glimmer-1x-wave2aa.json)).

## Shipped Track A — `0-ULP` `SimtXmxAheadKernel` `Mode=1` / `Mode=2` (`B70_MUSE_KQ_SIMTXMX_V2`, `muse_glimmer_kq_int8.hpp`)

- **Dispatch & kernels (Kimi K3.1 Pro):** `SimtXmxAheadKernel<Q, MR, R, Mode>` adds two `M=16` specializations under `B70_MUSE_KQ_SIMTXMX_V2` (default `1`, `=0` rolls back to Wave-2W `kExact2W`; `SIMTXMX_FAST=0` → `kExact2Q` and `SIMTXMX_WM=0` → `kExact2S` still take precedence):
  - **`Mode=1`** (`SimtXmxAheadKernel<Q, 16, 1, 1>`): **Q5_K `M=16` wide (`width >= 16384`)**; two rows share each unpacked code vector.
  - **`Mode=2` / `kRowV`** (`SimtXmxAheadKernel<Q, 16, 1, 2>`): **Q6_K `M=16`** (all widths); rows are SIMD lanes with columns unpacked in turn, accumulators transposed in SLM to the original `SimtXmxKernel` layout before the **same halving reduction tree**.
  - `M<=8` stays on prior kernels and `M=9..15` stays on Wave-2W `Mode=0`. Both new modes keep scalar dot/scale-FMA order (`0-ULP` vs `2W`/`GemvMRKernel`, modulo the null-bias `+ 0.0f` fix).

### Standalone Cold-DRAM ABBA (`2W -> 2AB`, `/tmp/w2ab_bench.log`)

| Shape (`M=16`) | `2W` (µs) | `2AB` (µs) | Speedup |
|---|---:|---:|---:|
| `Q6_K down` | `559.420` | `469.716` (`194.9 → 232.1 GB/s`) | **`1.1910x`** |
| `Q6_K head` | `4970.315` | `4633.678` | **`1.0727x`** |
| `Q6_K gate_up` | `890.381` | `833.920` | **`1.0677x`** |
| `Q6_K qkv_gate` | `146.940` | `138.109` | **`1.0639x`** |
| `Q5_K gate_up` | `901.817` | `858.376` | **`1.0506x`** |
| `Q6_K wo` | `122.515` | `118.292` | **`1.0357x`** |
| `Q5_K head` | `5048.136` | `4888.291` | **`1.0327x`** |
| `Q5_K qkv_gate` / `wo` / `down` | `162.911 / 130.330 / 537.458` | `161.218 / 129.413 / 539.894` | `1.0105x / 1.0071x / 0.9955x` |

`M=8/12/15` are neutral (`0.9826x–1.0320x`, `M=8` all `0.9903x–1.0044x`), confirming non-target rows are untouched. Bench ended `GPU_MUSE_2R PASS checks=14 failures=0`.

## Shipped Track B — `FA2-128 Q8 S8 V3` Paired Reductions (`B70_MUSE_FA2_Q8_S8_V3`, `muse_glimmer_fa2_128.hpp`)

- **Kernel & env:** `q8s8v2::kFold = 2` uses `q8s8v2::fold<MAX>` (explicit paired 16-wide SIMD folds across all 8 rows) for online softmax max/mass and the V-quant max pass. `try_launch_fa2_128_q8_s8(..., v2, v3)` selects: `v2=0` → Wave-2P `V1`; `v2=1, v3=0` → Wave-2T `V2` (exact `V1` bits); default `v2=1, v3=1` → `V3` (`kFold`; `ROW=16` when `n_kv_heads==2`, else `ROW=0`). `B70_MUSE_FA2_Q8_S8_V3=1` default, `=0` rollback to `V2`; `B70_MUSE_FA2_Q8_S8_V2=0` still overrides `V3` back to `V1`. **Strictly Speed/Balanced `--kv q8_0`; Lossless `--kv f16` (`EsimdFa2Attn128ExactKernel`, `muse_glimmer_graph.hpp:3220–3232`) untouched.**
- **Opus 5.6 clean `0`-spill ablation** (`M=512, pos=64K`, `/tmp/w2ab_opus_trackb.log`, `V2 = 12.06 ms`, every row `0` spills / `0` private / `0` thread buffer):

| Removed (output wrong by design) | Latency (ms) | vs `V2` |
|---|---:|---:|
| All of `scores32` | `7.295` | `1.654x` |
| `scores32` convert and add only | `11.459` | `1.053x` |
| 16 softmax reductions | `11.404` | `1.058x` |
| V-quant max pass (duplicate `row(r)` + `hmax`) | `11.122` | `1.085x` |
| All V-quant | `10.162` | `1.187x` |
| Most of `add_rows` (separate run, `V2 = 12.006 ms`) | `11.908` | `1.008x` |

  **Findings:** most `scores32` cost is loads + DPAS (untouched by these axes); paired folds alone gave `~1.08–1.09x` (nearly all the gain). Removing duplicate converts, `fma`, and `load(1)` ahead gave no gain (`load(1)` + folds needed a thread buffer and was slower).
- **Accuracy contract (honest, NOT `0-ULP` vs `V2`):** `V2` itself has `relL2` up to `~4.9e-3` vs FP64 (normal `~4.66–4.69e-3`, outlier up to `1.73e-2` in 2P) from 8-bit softmax weight codes. `V3` matches `V2` within **`<1e-4` relL2** (2P `V2`/`V1`/`V3` printed `relL2` and `max_abs` identical to 5 digits) while intentionally reordering the FP32 reduction tree (`16,1,2,4,8` vs `V2` `16,8,4,2,1`; Astra P1.2 `[1,0,2^-24,2^-24,...]` gives `1.0` vs `1.0000001192`). Accepted **strictly on Speed/Balanced `--kv q8_0`**; rollback paths preserve exact `V2`/`V1` bits.
- **Two-arm standalone ABBA** (`M=512`, `0/0/0` spills, `/tmp/w2ab_2aa_bench.log` forward + `/tmp/w2ab_2aa_bench_rev.log` reverse): **`1.100x–1.115x` across `8K–131K`**.

| `pos` | Forward `V2 → V3` (ms) | Forward speedup | Reverse `V3` / `V2` (ms) | Reverse `V3` speedup vs `V2` |
|---:|---|---:|---|---:|
| 8,192 | `1.557 → 1.399` | `1.113x` | `1.402` / `1.563` | `1.1148x` |
| 16,384 | `3.071 → 2.769` | `1.109x` | `2.769` / `3.075` | `1.1105x` |
| 32,768 | `6.061 → 5.510` | `1.100x` | `5.541` / `6.123` | `1.1050x` |
| 65,536 | `12.202 → 10.984` | `1.111x` | `11.029` / `12.177` | `1.1041x` |
| 131,072 | `24.241 → 22.070` | `1.098x` | `22.196` / `24.450` | `1.1015x` |

- **2P verification & bench (`/tmp/w2ab_2p_run.log`):** `GPU_MUSE_2P_Q8KV PASS checks=1248 failures=0 SKIPS=0` (`0/0/0` spills on 9 kernels, `/tmp/w2ab_2p_ze.json`). `ROW=0` `s8-v2 → s8-v3`: `16K` `3811.99 → 3541.04 us` (**`1.077x`**, exact `1.0765x`), `64K` `15137.93 → 14052.95 us` (**`1.077x`**, exact `1.0772x`). *Note:* the pre-existing 4-arm `SUMMARY` printf indexes `med[2]` (`s8-v3`) under the label `f16`, so its `s8_over_f16_time=1.077` field is actually `s8-v2/s8-v3`; raw medians above are authoritative.

## Audits Folded & Standalone Verification

- **Audit verdicts:** Carbon Pro `0 P0, 1 P1 (test-only), 5 P2`; Codex Astra 6.3 `high` (`/tmp/w2ab_astra_audit.log`, `127,232` tokens) `0 P0, 4 P1, 5 P2`. All P1s and clean P2s folded across `kq_int8.hpp`, `fa2_128.hpp`, `test_muse_2r`, `test_muse_2aa`, `test_muse_2p`.
  - **Astra P1.1 (signed-zero `+ 0.0f`):** `Mode=1` previously omitted `+ 0.0f` (`Mode=2` had it). Now **`if constexpr (Mode != 0) v1 = v1 + 0.0f;`** on both new modes in `kq_int8.hpp`, matching `GemvMRKernel`'s null-bias add after the halving tree.
  - **Astra P1.2 (`V3` reduction tree not `0-ULP` vs `V2`):** resolved by explicit lane contract — intentionally reordered tree kept on lossy Speed/Balanced `--kv q8_0` only, `<1e-4` `relL2` vs `V2`, never claimed `0-ULP`, Lossless `f16` untouched, `V3=0`/`V2=0` rollback verified.
  - **Astra P1.3 (`test_muse_2aa` rollback oracle):** fixed expected oracle to `!v2 ? b : v3 ? e3 : a` (when `V2=0` and `V3` unset production selects `V1`, not `V3`).
  - **Astra P1.4 (`test_muse_2p` V2 label silently running V3):** V2 arms now pass `(true,false)` explicitly and separate named `(true,true)` `s8-v3` arms exist in both `muse` and `fa2` benches.
  - **Clean P2s folded:** `test_muse_2r` per-dispatched-chunk strict NaN coverage (fixing `M=17,31` first-chunk gap), explicit `2S`/`2W`/`2AB` comparisons restored, `2AB` labels fixed; `test_muse_2p` dedicated V3 poison checks (incl. `ROW=0`, SWA, subnormal scales) + victim-row empty guard; `test_muse_2aa` `B70_ARMS` rejects empty/invalid/duplicate arms, `ROW=0` signed cast + output guard and unwritten-sentinel checks.
  - **Astra CLEAN:** FMA order in both new KQ modes, all 28 `MR/R` SLM layouts (DWORD-aligned, in-bounds, race-free), FA2 masking/non-finite/blind-row handling, dispatch/rollback precedence, and Lossless F16 isolation all clean.
- **Standalone results (with honest pre/post test-stimulus note):**
  - **`test_muse_2r` full run (`/tmp/w2ab_v1.log`, also `v0.log`):** `10,184/10,185` checks passed (`checks=10185 failures=1`, `rows=71400`). **Q5_K negative-underflow signed-zero test passed.** The single failure was `Q6_K M=16 2AB negative-underflow`: `got0=0x80000004 ref0=0x80000004` — **`2AB` matched `GemvMRKernel` bit-for-bit**, but the pre-fix stimulus left `-2^-147` rather than underflowing to `-0.0f`, tripping the extra `== +0.0f` literal check.
  - **`Q6_K` post-stimulus-fix run (`-DMUSE_2R_ONLY=GGML_Q6_K`, input `2^-149` = `x_bits=0x00000001`, product `< 2^-150` → `-0.0f` → `+0.0f`):** `GPU_MUSE_2R PASS checks=5093 failures=0` (`/tmp/w2ab_q6_uf.log`, `rows=35700`). A full-format `test_muse_2r` re-run after this test-only stimulus tweak was not logged (only the `Q6_K`-only binary run).
  - **`test_muse_2aa`:** `PASS checks=3630 failures=0` on **`V3=1`** (`w2ab_2aa_v1.log`), **`V3=0`** (`w2ab_2aa_v0.log`), and **`V2=0`** (`w2ab_2aa_v2off.log`); V3 test binary `0/0/0` spills on 10 kernels (`/tmp/w2ab_fa2_v3_ze.json`).

## Live Card-0 Verification, ABBA, Regression & Safety (`/tmp/wave2ab_live.json`, `/tmp/w2ab_live.log`)

Verdict **`WAVE2AB_LIVE_ALL_PASS`** (`all_pass=True`, `failures=[]`), **`TOTAL_NEW_GPU_FAULTS=0`** (`total_new_gpu_faults=0`, 0 `fault_hits` in every case). **6 sections** (12 ABBA runs + `plain_ll` + `df2_spd_m16` = **14 timed server cases**, **36 timed generation jobs**, plus safety session): `0` SHA failures/mismatches, `load_s` `7.14–8.50 s`. All Lossless cases ran `kv=f16` (default 16-bit KV untouched).

- **Track A M=16 `0-ULP` ABBA (`trackA_s15_m16`, `B70_MUSE_KQ_SIMTXMX_V2` `0→1→1→0`, `kv=f16`, `lossless`, `ctx=8192`, `spec=15`, `DDTREE=0`, `math_g128` `n=128`):** `cross_arm_bit_identical=True` (`sha12` `41873888adcf` on all 4 arms), decode `85.083 → 87.16 tok/s` (**`ratio=1.0244`**, `+2.077 tok/s`), `wall_ms` `102.671 → 100.064 ms` (**`-2.607 ms/step`**, `1.0261x`).
- **Track A ddtree `0-ULP` ABBA (`trackA_s15_ddtree`, `DDTREE=1`, `kv=f16`, `lossless`, `ctx=8192`, `spec=15`):** `cross_arm_bit_identical=True`, all **4/4 golden SHAs** exact on every arm (`code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`, `math_g128 41873888adcf`). `meanD` (mean over `code/math/prose`) `46.41 → 47.676 tok/s` (**`meanD_ratio=1.0273`**); `mean_wall_ms` `119.655 → 116.311 ms` (**`-3.344 ms/step`**, `1.0288x`). Per-job decode (`V2=0 → V2=1`): `code` `37.725 → 38.768` (`1.0276x`), `math` `74.913 → 76.919` (`1.0268x`), `prose` `26.591 → 27.34` (`1.0282x`), `math_g128` `84.37 → 86.465` (`1.0248x`).
- **Track B Q8 KV prefill ABBA (`trackB_q8`, `B70_MUSE_FA2_Q8_S8_V3` `0→1→1→0`, `--kv q8_0`, `mode=speed`, `ctx=131072`, `HYBRID_KV=1`, `HOST_EMBED=1`):**
  - `P32768`: `prefill_ms` `18779.2 → 18528.04` (**`1.0136x`**), `prefill_tok_s` `1744.91 → 1768.56`, `attn_ms_per_chunk` `58.25 → 53.95` (**`1.0797x`**); SHA `495989c4e978` on all arms.
  - `P65536`: `prefill_ms` `42685.58 → 41641.72` (**`1.0251x`**), `prefill_tok_s` `1535.32 → 1573.81`, `attn_ms_per_chunk` `100.3 → 91.26` (**`1.0991x`**); SHA `8c613731fc2f` on all arms. (Observed identical SHAs on these two prompts; not a general `0-ULP` claim.)
- **Regression:** `plain_ll` (`lossless`, `kv=f16`) **5/5** golden SHAs (`dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0` / `72bbf20b2ce6` / `e3e04cea2f5e`); `df2_spd_m16` (`speed`, `kv=f16`, `WIDE_TREE=0`) `meanD=109.658 tok/s` (`code 94.544`, `math 172.653`, `prose 61.776`).
- **Safety:** `O mode` `0/1/0/2/0` ×5 all `14e42e803951`, `code64=874876ba89b7`, `cli_391=True` (`cli_rc=0`), `fault_hits=[]`, `new_gpu_faults=0`.

## Wave-2AC Next (Carbon Pro Scout `360363ed`)

1. **Track A:** `SimtXmxAheadKernel` `NC=2/4` column-tile `x`-reuse + `Mode=1/2` extended to `M=10..15` — estimated **`+8–16%` E2E `0-ULP`** on `df2_ll_s15_ddtree`.
2. **Track B:** single-byte per-group `int8` `Q` in `FA2-128 Q8` — halves `QK` DPAS (`16 → 8` DPAS), estimated **`1.16–1.24x` over `V3`**.
3. **Track C:** zero-kernel OOD matrix `WIDE_TREE=1 WIDE_ADAPT=0 DF2_HEAD_TOPK=1` (`30720` vs `49152` vs `M=16` shortlist) — estimated **`~128.7 tok/s`**.

*Receipts pass edited only `results/muse-glimmer-1x-wave2ab.{json,md}` and prepended this wave's entry to `CURRENT.md` (Wave-2AA and all older entries untouched). It edited no `.hpp`/`.cpp`/`.py` files and ran no GPU binary, compiler (`icpx`/`ocloc`), `build.sh`, or git `commit`/`push`/`rebase` commands.*
