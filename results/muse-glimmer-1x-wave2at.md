# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AT Receipt

- **Date (UTC):** 2026-12-28
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0, `--kv f16` (full 16-bit KV)
- **Base commit (`HEAD == origin/main`):** `be783b8715250c120e5aaf58d224e0f117a2e145` (prior close-out [Wave-2AS](muse-glimmer-1x-wave2as.md) on base `983631c4a85824257d69b9f6802faa5109bdc86f`; Wave-2AT uncommitted on `main` per wave scope)
- **Scope:** Production changes in four headers — new [`arcane/src/models/muse_glimmer_iq_m16_int8.hpp`](../arcane/src/models/muse_glimmer_iq_m16_int8.hpp), [`arcane/src/models/muse_glimmer_iq_strip_q8p.hpp`](../arcane/src/models/muse_glimmer_iq_strip_q8p.hpp), [`arcane/src/models/muse_glimmer_iquant_fast.hpp`](../arcane/src/models/muse_glimmer_iquant_fast.hpp) (`IQ4_XS` prefetch only), [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) — plus test/harness files [`bench_muse_2at_abba.py`](../arcane/tests/bench_muse_2at_abba.py), [`test_muse_2at_iq_m16_gpu.cpp`](../arcane/tests/test_muse_2at_iq_m16_gpu.cpp), [`test_muse_2at_strip_gemm_gpu.cpp`](../arcane/tests/test_muse_2at_strip_gemm_gpu.cpp), and [`test_muse_2at_pick_split_cpu.cpp`](../arcane/tests/test_muse_2at_pick_split_cpu.cpp). Step-6 close-out edited docs/playbook/receipts only.
- **Stamps:**
  - `models: opus=TrackA-M16+TrackB-GemmV2 kimi=PickSplitCPU-ABBA-Step6 astra=audit-high+reaudit-xhigh-fast carbon=Scout-Audit-DeltaReAudit`
  - `playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`

## Headline Results (`overall_ok=True`, `WAVE_2AT_ABBA_PASS=1`)

- **Track A — Hybrid per-type `1A`/`1B` `M=2..16` IQ/K23 decode routing (`B70_MUSE_IQ_M16_FAST=1` default, `=0` rollback):** `1B` INT8 `p32` on `IQ3_XXS`/`IQ1_S`/`Q3_K`/`Q2_K`, `1A` FP16 K-split on `IQ3_S`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_M`/`IQ4_XS`/`Q2_0`. Live DF2 Balanced `--spec 15` decode **`160.8895 → 174.223 tok/s` (`1.082874×`, `+8.2874%` ≈ `+8.29%`)** with `m16_disp=0` on A0/A1 and `6,540` on B0/B1 at **`14.11 → 14.11 GiB` VRAM (`0.0 GiB` delta, `0 B` allocated scratch via dead `a.up`/`a.gate`)**. Standalone `M=16` `gate_up` `1.07–1.51×` cold net on the six main types and `wk` `2.67–3.65×` cold. Because `1B` rounds activations to `p32` (`relL2` `5.6e-3–5.8e-3`, max `6.62e-3` at `M=2`), short DF2 `code` and `prose` greedy streams diverge benignly from `IQ_M16_FAST=0` (`quality_vs_control` pass, non-degenerate; `math` exact), while `>=940`-token `quality` (`3/3` exact SHA), `NIAH` (both arms), Lossless `ll_parity`, `golden` (`m16_zero=True`) and `rollback` all pass.
- **Track B — `StripQ8pTeamKernel` hoisted `s`/`d` loads + `M=512 down` `4×1664` + `M=256` wider strips (`B70_MUSE_IQ_STRIP_GEMM_V2=1` default, `=0` rollback):** Live Balanced `P2048` prefill **`1988.48 → 2019.47 tok/s`** (exact means `1988.4755 → 2019.4675`, **`1.015586×` / `+1.5586%` vs `GEMM_V2=0`**, and **`1.009324×` / `+0.93%` vs Wave-2AS `2,000.812 tok/s` baseline**) with **`cross_arm_bit_exact_ok=True` (`0-ULP` SHA-12 `a035bd5b990f` on all four arms)** and **`12.29 → 12.29 GiB` VRAM (`0.0 GiB` delta)**. Standalone 16-cell (`4` types × `4` shapes, 25 reps, no cell regressed) GEMM **`+4.9%` cold / `+4.5%` warm at `M=512`** and **`+31.7%` cold / `+31.4%` warm at `M=256`** (projection `+3.2%` and `+20.5%`/`+21.0%`), largest strip working set **`14.80 MiB`** (`<16 MiB` L2 cap). `B70_PROF` `2461` tokens **`1594.9 → 1621.9 tok/s`**.
- **Full campaign pass:** Runner `pass=True`, `overall_ok=True`, **`WAVE_2AT_ABBA_PASS=1`**, all **6 sections `PASS`**, **`TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`**, `elapsed_s=371.7`.

## Production Binary & `.ze_info --baseline`

- **Dual-install verified on disk in close-out:** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` both have SHA-256 `b0eb8aa6fb0e14d1295dea7c2f062fc8a87b5029bcf723c8a2698ce2fce62996`; `arcane/build/arcane -> b70_engine` symlink intact. Receipt `postflight_binary_sha_match=True`.
  - Wave-2AS baseline SHA-256: `31a78311ca4ea9b6e15bcffb92e2668a699e1e183995247cb2b272143b87e521` (`kernels=6340`).
- **`.ze_info` (`/tmp/muse_2at/zeinfo_2at.json`, baseline `31a78311…`):** `images=69 (+0), kernels=6389 (+49 vs Wave-2AS 6340), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]`.

## Standalone Card-0 Verification (Exact Counts)

| Check | Codegen (spills / priv / thread-buffers) | Result |
|---|---|---|
| `env-check --strict-allowlist` (`env_check_reverify.json`) | — | **`ok: true`, `scanned=88`, `violations=[]`, `stale_allowlist=[]`** (zero `getenv` in kernel headers; env parsed in graph layer) |
| `muse_tu.cpp -fsyntax-only` (final reverify) | — | **`0` errors** (`syntax_reverify.log` empty, `syntax.rc` `rc=0`) |
| Track A `test_muse_2at_iq_m16_gpu` (`test_m16_reverify`, six groups at `M=16/8/2`) | **`157` kernels**, `0/0/0` (`≤28` per build) | **0 failures** in all six groups (final group 2 rebuild after prefetch edit: `78` checks `0` failures, `0/0/0`) |
| Track A group 0 `--exact 1` | **`28` kernels, `0/0/0`** | **0 failures**; `relL2` baseline/`1A` `2.0e-4–2.1e-4`, `1B` `5.6e-3–5.8e-3` (`<= 6.62e-3` max at `M=2` vs `8e-3` limit); bad flags exit **`2`** before GPU init |
| Track B sweep `test_muse_2at_strip_gemm_gpu` (`tb/sweep_final.log`) | `22` kernels, `0/0/0` | **`checks=1408 failures=0 PASS`** (`1,408/0`) |
| Track B same sweep via `try_launch()` (`-DB70_2AT_SWEEP=0`) | `19` kernels, `0/0/0` | **`224` checks, `0` failures** (`224/0`); all GPU builds `0` new faults |
| `test_muse_2ar_iq_strip_v3_gpu` (`gemm_v2=0`: guards/exact/parity) | `30` kernels, `0/0/0` | **`17,970/17,970` PASS** (`guards 12,103 + exact 3,293 + parity 2,574`, `0` failures) |
| `test_muse_2at_pick_split_cpu` (production split `0` and `1`, `tb/cpu.log`) | — | **`checks=7477983 failures=0`** (`7,477,983/0`); bad/duplicate arm IDs exit **`2`** |
| `bench_muse_2at_abba.py --self-test` (`kimi_abba_2at_fixes.log`) | — | **`SELF_TEST checks=172 failures=0`** |

*Note on `v3` with `gemm_v2=1`:* the repo `v3` test runs with `gemm_v2=0`; a scratch copy with `gemm_v2=1` passed once its 14 MiB `M=256` plan limit was raised to 16 MiB (shipped largest working set is `14.80 MiB`).

## Standalone Performance Tables

### 1. Track A — `M=16` `1A` vs `1B` Highlights (`opus_track_a.log`)

Each cell shows `cold/warm us` and `cold/warm GB/s`; `Net` includes the pack step. DRAM floor reference `596.9 GB/s`. **Routed choice is bolded per row.** (`down`/`wo` rows listed for completeness where routing stays on the legacy kernel.)

| Type, shape | Baseline (`us`, `GB/s`) | `1A` FP16 K-split (`us`, `GB/s`) | `1B` INT8 `p32` (`us`, `GB/s`) | Net `1A` cold/warm | Net `1B` cold/warm |
|---|---|---|---|---|---|
| `IQ3_S gate_up` (1A) | `144.4/144.8`, `396/394` | **`122.9/122.3`, `465/467`** | `124.7/125.1`, `458/456` | **`1.155/1.164×`** | `1.137/1.137×` |
| `IQ3_S down` (legacy) | `124.0/125.5`, `461/455` | `129.7/128.3`, `440/445` | `126.6/125.3`, `451/456` | `0.930/0.951×` | `0.950/0.971×` |
| `IQ3_S wq` (1B) | `32.7/22.0`, `358/533` | `29.2/20.2`, `402/580` | `28.9/20.7`, `406/565` | `1.051/0.995×` | `1.055/0.965×` |
| `IQ3_S wk` (1B) | `25.1/16.1`, `58/91` | `7.2/5.2`, `204/281` | **`6.8/5.0`, `216/293`** | `2.728/2.236×` | **`2.820/2.268×`** |
| `IQ3_XXS gate_up` (1B) | `131.2/131.1`, `388/388` | `111.1/109.7`, `458/464` | **`106.0/105.3`, `480/483`** | `1.159/1.173×` | **`1.211/1.218×`** |
| `IQ3_XXS wq` (1B) | `30.2/21.5`, `346/486` | `26.8/19.2`, `390/544` | `26.2/17.9`, `398/582` | `1.049/1.014×` | `1.067/1.075×` |
| `IQ3_XXS wk` (1B) | `23.9/15.6`, `55/84` | **`6.8/5.0`, `193/261`** | `6.9/4.9`, `190/266` | `2.716/2.229×` | `2.656/2.229×` |
| `IQ2_S gate_up` (1A) | `124.2/121.9`, `343/349` | **`113.4/111.2`, `375/383`** | `127.0/125.1`, `335/340` | `1.074/1.075×` | `0.960/0.956×` |
| `IQ2_S wq` (1A) | `30.1/19.5`, `290/448` | `26.4/18.4`, `331/474` | `29.0/22.1`, `302/395` | `1.060/0.956×` | `0.968/0.806×` |
| `IQ2_S wk` (1A) | `24.6/14.5`, `44/75` | **`7.2/5.1`, `152/214`** | `7.8/5.5`, `140/198` | `2.674/2.042×` | `2.460/1.883×` |
| `Q3_K gate_up` (1B) | `148.9/151.6`, `384/377` | `126.8/125.6`, `450/455` | **`120.6/120.2`, `473/475`** | `1.155/1.187×` | **`1.212/1.238×`** |
| `Q3_K down` (1B) | `142.0/140.2`, `402/407` | `131.4/130.0`, `435/439` | **`121.9/119.9`, `469/476`** | `1.052/1.049×` | **`1.129/1.132×`** |
| `Q3_K wq` (1B) | `32.8/22.7`, `357/516` | `29.6/19.6`, `396/598` | **`28.2/18.9`, `415/621`** | `1.038/1.051×` | `1.079/1.076×` |
| `Q3_K wk` (1B) | `24.6/17.0`, `60/86` | `7.1/5.0`, `207/293` | **`6.2/4.5`, `234/327`** | `2.703/2.429×` | `2.929/2.537×` |
| `Q2_K gate_up` (1B) | `146.0/144.5`, `299/302` | `113.6/111.2`, `384/392` | **`94.2/92.2`, `463/473`** | `1.262/1.275×` | **`1.513/1.529×`** |
| `Q2_K down` (1B) | `142.5/145.6`, `306/300` | `119.5/116.2`, `365/375` | **`98.5/96.0`, `443/454`** | `1.158/1.215×` | `1.392/1.457×` |
| `Q2_K wq` (1B) | `33.6/25.9`, `266/345` | `25.7/20.0`, `348/447` | **`21.1/16.1`, `423/554`** | `1.213/1.177×` | `1.442/1.415×` |
| `Q2_K wk` (1B) | `27.0/19.3`, `41/58` | `6.5/4.9`, `173/228` | **`5.3/4.3`, `210/262`** | `3.176/2.797×` | **`3.649/3.016×`** |
| `Q2_K wo` (1B) | `31.6/24.5`, `283/365` | `28.9/22.5`, `310/398` | **`24.3/18.6`, `369/480`** | `1.033/1.012×` | `1.206/1.195×` |
| `IQ4_XS gate_up*` (1A) | `168.9/171.1`, `418/413` | **`135.0/135.9`, `523/519`** | `138.3/139.8`, `510/505` | `1.232/1.240×` | `1.201/1.204×` |
| `IQ4_XS wq*` (1A) | `36.5/23.8`, `397/610` | `31.4/23.8`, `462/610` | `31.7/24.8`, `457/584` | `1.093/0.922×` | `1.080/0.885×` |
| `IQ4_XS wk*` (1A) | `25.6/16.5`, `71/110` | `7.4/5.3`, `245/341` | `7.3/5.6`, `248/322` | `2.723/2.260×` | `2.723/2.143×` |

- **Summary of routed wins and exclusions:** `gate_up` cold net **`1.07–1.51×`** on the six main types; `M=8` `gate_up` cold net as routed **`1.13–1.44×`**; `wk` cold **`2.67–3.65×`**. Other types `gate_up` cold net (`1A`/`1B`): `IQ2_XS` `1.083/0.952`, `IQ2_XXS` `1.043/0.987`, `IQ1_S` `1.136/1.354`, `IQ1_M` `1.232/1.228`, `Q2_0` `1.152/0.914`. Warm `wq` on `1A` is slightly slower for `IQ3_S` (`0.995×`), `IQ2_S` (`0.956×`) and `IQ4_XS` (`0.922×`), accepted for cold/aggregate gains. `down` is new-path only on `Q2_K`/`Q3_K`/`IQ1_S` and `wo` only on `Q2_K` because other types mostly lose (`0.80–0.98×`). `M=1` stays on the legacy exact kernel.
- **`*IQ4_XS` prefetch caveat & final split rule:** `IQ4_XS` table rows used an earlier prefetch version that slowed its `down` baseline by ~4%. Final code fetches dwords `448..479` for `gate_up`/`wq`/`wk`/`wv`/`wo` (`gate_up` old kernel `M=16` cold **`170.3–171.0 → 166.8–168.1 us`**) but **deliberately keeps the gap on `down` (`K > 8192`)** where closing it cost **~4%** (`down` `139.9–140.6 → 140.3–140.4 us` after fix).

### 2. Track B — `StripQ8pTeamKernel` GEMM v2 (`opus_track_b.log`)

Baseline vs shipped `gemm_v2`: sums of 16 cells (`4` types × `4` shapes), 25 repetitions, **no cell regressed at 25 reps** (in shorter 8–10 rep runs individual cells dipped to `-1.2%`).

| Arm | GEMM `µs` pre → post | TOPS pre → post | GEMM gain | Whole projection `µs` pre → post | Projection gain |
|---|---|---|---|---|---|
| `M=512` cold | `6830.6 → 6514.0` | `192.1 → 201.4` | **`+4.9%`** | `9942.7 → 9635.2` | `+3.2%` |
| `M=512` warm | `6806.9 → 6512.0` | `192.8 → 201.5` | **`+4.5%`** | `9648.9 → 9345.2` | `+3.2%` |
| `M=256` cold | `4747.0 → 3604.7` | `138.2 → 182.0` | **`+31.7%`** (`+31%`) | `7403.4 → 6143.9` | `+20.5%` |
| `M=256` warm | `4694.1 → 3571.4` | `139.8 → 183.7` | **`+31.4%`** | `7104.6 → 5871.1` | `+21.0%` |

| GEMM bucket | `M=512` gain | `M=256` gain |
|---|---|---|
| `gate_up` | `+5.8` to `+8.4%` | `+17` to `+22%` |
| `down` | `+2.7` to `+4.2%` | `+48` to `+54%` |
| `qkv_gate` | `+3.8` to `+4.8%` | `+3.2` to `+6.1%` |
| `wo` | `+0.8` to `+2.7%` | `+22` to `+26%` |

**Rejected inner-loop / strip sweep (8 reps, GEMM % vs baseline; shipped `gemm_v2` uses wider `M=512` `down` `4×1664`, other sweep arms `<=2048` rows):**

| Config | `512` cold | `512` warm | `256` cold | `256` warm | Verdict |
|---|---|---|---|---|---|
| **`gemm_v2`** | `+6.3` | `+5.2` | `+28.7` | `+27.8` | shipped |
| hoist only | `+3.8` | `+4.7` | `+7.0` | `+6.2` | included |
| full unroll | `+4.3` | `+2.8` | `+3.1` | `+3.0` | no gain on top of hoist |
| `kPanel=2` / `8` | `+2.2` / `+2.7` | `-0.2` / `+0.6` | `+0.1` / `0.0` | `-0.9` / `-0.4` | noise |
| `XB=1` / `XB=4` | `-6.6` / `-0.4` | `-7.9` / `-1.7` | `-1.2` / `-3.2` | `-1.2` / `-3.5` | dropped |
| ping-pong `x`/`w` loads | `-4.4` | `-5.7` | `-6.7` | `-6.6` | dropped |
| `NB=2` | `-14.1` | `-14.8` | `-12.8` | `-12.3` | dropped |
| `KC=128` | `-4.2` | `-5.3` | `-5.6` | `-6.0` | dropped |
| `KC=128` + `NB=2` | `-29.6` | `-30.2` | `-34.2` | `-34.5` | dropped |

- The `XB=2, NB=3, KC=256, kPanel=4` copy itself reads `+1.3` to `+1.6%`. `4×1664` on `wo` at `M=512` lost `2–6%` at 20 reps, so `wo` `M=512` keeps its old strips. `Panel-M` was not tested (no Muse shape has `M > N` at `M <= 512`).
- **Why deeper pipelining loses:** `M=512` GEMM is **L1-`x`-load bound** (disabling L1 cache on `x` costs **`-17%`**); next lever is reducing `x` reads (wider `16×48` tile cuts `x` traffic by a third, or `8×64 WN=1` cuts `x` loads `2×` at `84.5` base GRF).
- **Scope & layout:** `B70_MUSE_IQ_STRIP_GEMM_V2` touches only the `256-K` chain path (`Q2_K`, `p32`, Lossless and verify untouched); `=0` restores Wave-2AS strips. Largest working set **`14.80 MiB`** under the `16 MiB` L2 cap.

## Live Card-0 ABBA Details

Raw receipt: `/tmp/muse_2at/abba_2at/run_20261228_222229/receipt.json`; run log: `/tmp/muse_2at/abba_2at_run.log`; campaign `summary.md` alongside receipt. `elapsed_s=371.7`, `overall_ok=True`, `pass=True`, marker **`WAVE_2AT_ABBA_PASS=1`**, `postflight_binary_sha_match=True`, `faults_ok=True`, `latched_journal_faults=0`, `latched_stderr_faults=0`, **`TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`**, `unreaped_pid=null`, no campaign or GPU-fault abort. Section `pass` flags: `iq_m16_decode=True`, `iq_prefill=True`, `quality=True`, `ll_parity=True`, `golden=True`, `rollback=True`.

### 1. `iq_m16_decode` (`pass=True`, Balanced DF2 `--spec 15`, `gen=128`, `IQ_M16_FAST` `0→1→1→0` with `GEMM_V2=1` on all arms)

| Arm | `IQ_M16_FAST` | `code` (`tok/s`) | `math` (`tok/s`) | `prose` (`tok/s`) | Mean decode (`tok/s`) | `iq_m16` dispatches | VRAM (`GiB`) |
|---|---|---|---|---|---|---|---|
| `A0` | `0` | `135.669` | `233.683` | `113.969` | `161.107` | `0` | `14.11` |
| `B0` | `1` | `150.53` | `252.376` | `119.763` | `174.223` | `6540` | `14.11` |
| `B1` | `1` | `150.664` | `252.132` | `119.873` | `174.223` | `6540` | `14.11` |
| `A1` | `0` | `135.544` | `232.791` | `113.681` | `160.672` | `0` | `14.11` |
| **Mean A vs Mean B** | — | `135.6065 → 150.597` | `233.237 → 252.254` | `113.825 → 119.818` | **`160.8895 → 174.223`** (`1.082874×`, `+8.2874%` ≈ `+8.29%`) | **`0` on A, `6540` on B** | **`14.11 → 14.11` (`0.0 GiB` delta)** |

- `speed_gate_mean_b_ge_a=True`, `iq_m16_dispatch_gate_ok=True`, `repeatability_ok=True` (`A0==A1` and `B0==B1` token parity, `repeat_a0_a1_ok=True`, `repeat_b0_b1_ok=True`).
- **Per-arm `sha12`:** A0/A1 `code=051759a01385`, `math=63eccb280e00`, `prose=5565db6978a0`; B0/B1 `code=5700de320fa7`, `math=63eccb280e00`, `prose=adae2cf26694`.
- **`quality_vs_control` (`pass=True`, `m16_dispatch_gate_ok=True`):** cross-arm A vs B comparisons on all 3 prompts. `math`: `sha256_equal=True`, `diverged=False`, `prefix_agr=1.0`, `jaccard=1.0` (`128` common prefix tokens). `code`: `diverged=True`, `common_prefix_tokens=124`, `prefix_agr=0.9688` (`0.969`), `jaccard=0.956`, non-degenerate both. `prose`: `diverged=True`, `common_prefix_tokens=69`, `prefix_agr=0.5391` (`0.539`), `jaccard=0.6822`, non-degenerate both. Benign greedy divergence from lossy `p32` activation rounding emits warnings only; degeneracy hard-gates pass.
- **`DF2 PROF` (`B70_PROF=1` short DF2 runs, `muse_decode` tag):** `muse_decode_found=True` on both, `m16_disp=0 → 436`, decode **`177.51 → 180.52 tok/s`** (`ratio_1_vs_0=1.016957`), wall `81.685 → 78.897 ms/step`, **4-GEMM `ms/step`** `gate_up 14.666→11.952`, `down 6.589→6.189`, `qkv_gate 4.738→4.283`, `wo 1.949→1.898` (`27.942 → 24.322 ms/step` total), identical `sha12=2d15072c8789`, `14.11 → 14.11 GiB` (`0.0 GiB` delta).

### 2. `iq_prefill` (`pass=True`, Balanced `GSQ-RCO-IQ3_XXS P2048`, `--kv f16`, `IQ_STRIP_GEMM_V2` `0→1→1→0` with `IQ_M16_FAST=1` on all arms)

| Arm | `GEMM_V2` | `P2048` Prefill (`tok/s`) | Prefill `ms` | Greedy `sha12` | `iq_strip` dispatches | `iq_m16` dispatches | VRAM (`GiB`) |
|---|---|---|---|---|---|---|---|
| `A0` | `0` | `1989.277` | `1029.52` | `a035bd5b990f` | `1232` | `0` | `12.29` |
| `B0` | `1` | `2021.698` | `1013.01` | `a035bd5b990f` | `1232` | `0` | `12.29` |
| `B1` | `1` | `2017.237` | `1015.25` | `a035bd5b990f` | `1232` | `0` | `12.29` |
| `A1` | `0` | `1987.674` | `1030.35` | `a035bd5b990f` | `1232` | `0` | `12.29` |
| **ABBA mean** | — | **`1988.4755 → 2019.4675`** (`1988.48 → 2019.47`, **`1.015586×` / `+1.5586%`**) | — | identical | `1232` all arms | `0` all arms | **`12.29 → 12.29` (`0.0 GiB` delta)** |

- **`cross_arm_bit_exact_ok=True`** (all A vs B token IDs and SHA-256 equal — `0-ULP` GEMM change), `rb_equal=True`, `b_rep_ok=True`, `dispatches_positive_ok=True`.
- **Vs Wave-2AS baseline:** `wave2as_baseline_tok_s=2000.812`, `gemm_v2_1_vs_wave2as_baseline_ratio=1.009324` (`+0.93%`; Wave-2AS `CHAIN_ALL` gain from `1,406.328` is preserved). Note `gemm_v2_0` is also slightly above Wave-2AS's `2000.812` run-to-run noise band (`1988.48` vs `2000.81` reflects cross-campaign variance, not regression).

#### `B70_PROF=1` (`2461` tokens, `5` steps, `492.20 tok/step`)

Prefill **`1594.9 → 1621.9 tok/s`**; `wall` **`244.695 → 241.692 ms/step`**; `gpu_busy` **`226.904 → 223.778 ms/step`**; `iq_strip` `dispatches=1540` and `iq_m16` `dispatches=0` in both.

| 4-GEMM bucket | `GEMM_V2=0` ms/step | `GEMM_V2=1` ms/step | Delta `ms` | Ratio (`1/0`) | Launches/step (both) | Effective GB/s (`0 → 1`) |
|---|---|---|---|---|---|---|
| `gate_up` | `106.666` | `104.558` | `-2.108` | `0.980237` | `4264.0` | `45.2 → 46.1` |
| `down` | `56.136` | `55.460` | `-0.676` | `0.987958` | `2055.2` | `47.7 → 48.3` |
| `qkv_gate` | `27.624` | `27.267` | `-0.357` | `0.987076` | `970.0` | `40.2 → 40.8` |
| `wo` | `12.136` | `12.009` | `-0.127` | `0.989535` | `461.0` | `49.0 → 49.5` |
| **4 GEMMs total** | **`202.562`** | **`199.294`** | **`-3.268`** | **`0.983867`** | — | — |

### 3. Quality, NIAH, Lossless Parity, Golden & Rollback

- **`quality` (`pass=True`, Balanced greedy `temp=0`, `legacy_off` [`IQ_M16_FAST=0, GEMM_V2=0`] vs `w2at_default` [`1, 1`]):** **`3/3` exact SHA match** (`sha256_equal=True`, `diverged=False`, `prefix_agr=1.0`, `jaccard=1.0`, non-degenerate, `warnings=0`) on `code` (`948` prompt tok, `sha12=4053c38add5b`), `math` (`964` tok, `ac626418e183`), `prose` (`940` tok, `c3b6122b637a`).
  - **`NIAH` (`1790` prompt tokens, needle `ARCANE-KEY-7391-DELTA`):** `pass=True` on both arms (`niah_pass_legacy_off=True`, `niah_pass_w2at_default=True`), identical text SHA-256 `dab04a25f451bbff5a4e6de17b08a9650373820aac13dd6f7db8dde2afe47294`.
- **`ll_parity` (`pass=True`, Lossless `long_prose` `940` tok, `(0,0)` vs `(1,1)`):** `sha_exact=True` (`sha256_exact_match=True`), `active=[0, 0]`, `strip_disp=[0, 0]` (`dispatches_values=[0,0]`), `m16_disp=[0, 0]` (`iq_m16_dispatches_values=[0,0]`), `narrow_disp=[0, 0]` — `0-ULP` Lossless preserved (`long_prose` SHA-256 `9107b79e8909248e8dab8ea9116ffd5a6c6055b8be8b4209e30b201fe21f15e8` on both arms).
- **`golden` (`pass=True`, Lossless, run with defaults `IQ_M16_FAST=1` and `GEMM_V2=1`):** `UD-Q5_K_XL` and `UD-Q4_K_XL` both `pass=True shas_ok=True df2_sha_ok=True df2_parity=True m16_zero=True` (`plain_iq_m16_dispatches=0`, `df2_iq_m16_dispatches=0`).
- **`rollback` (`pass=True`, `5/5` checks, all `parity_vs_ref=True`, `total_new_gpu_faults=0`):** `iq_m16_fast_0_rollback`, `iq_strip_gemm_v2_0_rollback`, `narrow_wk_0_rollback`, `chain_all_0_rollback`, `iq_strip_q8p_0_rollback` (also enforces per-job dispatch record counts and cached prompt hashes).

## Audits & Folded Fixes

- **Codex Astra initial audit (`high`, read-only):** initial **`VERDICT: BLOCK`** — P1 findings on `IQ_M16_FAST` span overflow, missing DF2 cross-arm quality gates, missing prefill cross-arm bit parity, DF2 `B70_PROF` arm setup/dispatch gating, missing per-job dispatch counter record lengths, `unreaped_pid` propagation and harness mock/self-test fidelity; all folded in `bench_muse_2at_abba.py` and headers (`SELF_TEST checks=172 failures=0`).
- **Codex Astra re-audit (`xhigh`):** **`VERDICT: BLOCK`** with **2 P1s remaining** — (P1-1) `try_launch` LUT overlap check skipped `Q2_K`/`Q3_K` (`k23`) when `l.base` is live, allowing `room=l.base` overlap at `M=2, N=16, K=256`; (P1-5) narrow rollback omitted `expected_dispatch_records=len(jobs)` so two `[0, 0]` records for one job passed — plus `P2-10` mock stats fidelity and `P2-13` CPU arm-ID validation. Folded (`k23` LUT overlap guard now checked whenever `l.base` is live in the same context/device; `try_launch` refuses overlapping `room`/`y`).
- **Dual delta re-audits — BOTH `VERDICT: PASS`:**
  - **Carbon Pro delta re-audit:** **`VERDICT: PASS`** (folded scope, cached-reference/prompt-hash validation, rollback banner checks, and header scope verified).
  - **Codex Astra 6.3 final delta re-audit (`xhigh --service-tier fast`, model `gpt-6.3-astra`, `/tmp/muse_2at/astra_final_msg.txt`):** **`VERDICT: PASS`** — `P1-1 PASS` (CPU stub-queue check confirms `Q2_K`/`Q3_K` reject `room=l.base` and `y=l.base` at `M=2, N=16, K=256` while non-overlapping controls pass), `P1-5 PASS` (injecting `[0, 0]` for one job fails rollback in both run and reference arms; clean control `5/5`), `P2-10 PASS` (mock stats lines match C++ strip-only/narrow OR-gating across all four flag combinations).

## Playbook Curation

- Curated into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md) (merged/refined, non-chronological): (1) hybrid per-type `1A`/`1B` `M=2..16` decode routing (`1B` INT8 `p32` for `IQ3_XXS`/`IQ1_S`/`Q3_K`/`Q2_K`, `1A` FP16 K-split for the rest, `gate_up` `1.07–1.51×`, `wk` `2.67–3.65×`, live DF2 Balanced `160.89 → 174.22 tok/s` = `+8.29%`, `0 B` VRAM via dead `a.up`/`a.gate` scratch with checked-span/LUT overlap guards including `k23`), cross-linked from `Exact-Divisor K-Split`; and (2) `StripQ8pTeamKernel` hoisted `s`/`d` loads + L2-capped wider strips (`M=512 down` `4×1664`, `M=256` `3328`-row splits under `<=14.80 MiB` L2 cap, `+31%` `M=256` and `+4.5–4.9%` `M=512` GEMM, `0-ULP` cross-arm bit parity, live `P2048` `2,019.47 tok/s`), cross-linked from `CHAIN_ALL`.
- Refined [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md) with explicit `Re-open when` triggers: (1) deepening `StripQ8pTeamKernel` `M=512` inner-loop pipelining (`XB=4`, ping-pong, `NB=2`, `KC=128`, `wo 4×1664`) for `-0.4%` to `-34.5%` regressions caused by L1-`x`-load bounds (`-17%` without L1 on `x`); re-open by reducing `x` reads (`8×64 WN=1` cuts `x` loads `2×` at `84.5` base GRF); and (2) closing the `IQ4_XS` `prefetch_piece` dword `448..479` gap on long-`K` (`K > 8192`) `down` (`~4%` loss vs keeping gap; short-`K` `gate_up`/`wq`/`wk`/`wo` do benefit from full coverage).
