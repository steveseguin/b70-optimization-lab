# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2AD Receipt

models: opus=exact-team-v3(2way+mt4+reorg-0ulp) kimi=k3.1-pro(fa2-kslm-killed-0.52-0.63x)+k3.2-flash(receipts) astra=high-audit(2AD) carbon=scout(2AE)+audit(2AD)

- **Date:** 2026-12-27 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** `ExactTeamKernel` consumer-loop **V3** shipped behind `B70_MUSE_EXACT_TEAM_V3` (`0-ULP` bit-exact): Q5_K `two_way` + Q6_K `two_way`/`MT4` (`q6_v3_mt4`) + Q8_0_P `four_way` consumer loops. Live Card-0 lossless ABBA is **modestly positive overall but mixed underneath**: `P2048_prose` **`+1.55%` (`1.0155x`)** and `P4096_prose` **`+0.37%` (`1.0037x`)** prefill, with strong `wo` (`-8.8%` ms, `+9.7%` faster), `qkv_gate` (`-3.0%`) and `down` (`-1.2%`) bucket gains largely offset by a **`Q5_K gate_up` V3 regression (`144.508 -> 146.898 ms`, `+1.65%` slower, `+2.39 ms/chunk`)**. Track B `FA2-128 Q8` Coop K/V-in-SLM **killed** (`0.527x-0.631x`, `tb=4`, `2116/2116` bitwise PASS).
- **Base HEAD:** `66ad41510f` (`66ad41510f32b4f09763b48bd5600fc353a4455b`, Wave-2AC commit `muse-glimmer(1x): Wave-2AC Astra/Carbon 0-ULP + FA2 sentinel fixes, Track C OOD & 4 ablations`) on `main`. (Working-tree HEAD at receipt time is `7b847aae73`, a docs-only commit on top of `66ad41510f`.) Wave-2AD code/test changes remain **uncommitted** in the working tree.
- **Binary:** final dual-installed binary (`arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`) sha256 `c11f9b2644e49d955335e99734092fb6df7fcaf5d9e8964f0f0c229de0a436f3` (`269,752,312` bytes, `258M`, both `sha256sum`-verified identical). Baseline Wave-2AC binary sha256 `d1e52affa6dfb79ef06cbabbdc20f3d5f9643daad88f7f3df527f9975f9bb2d9`.
- **Build:** `BUILD_RC=0`, `1290s` (log `/tmp/w2ad_build.log` ends `Built unified Arcane (/tmp/b70-engine-build/b70_engine) successfully.`).
- **Scope:** **Strictly 5 wave files total** — **2 modified code/test files** (`arcane/src/models/muse_glimmer_exact_team.hpp` and `arcane/tests/test_muse_2l_exact_prefill_gpu.cpp`, both in `muse_tu.o` / standalone test; `git diff --stat`: `2 files changed, 346 insertions(+), 15 deletions(-)`, per-file `212` and `149` stat lines) plus **3 receipt files** (`results/muse-glimmer-1x-wave2ad.json`, `results/muse-glimmer-1x-wave2ad.md`, `CURRENT.md`).
- **Zeinfo (`/tmp/wave2ad_zeinfo_diff.json`, `arcane_zeinfo.py --baseline`):** `images=64`, `kernels=6018`, `spills=19`, `private_kernels=17`, `thread_buffer_kernels=42`, **`new_or_changed=[]`** vs baseline sha256 `d1e52affa6df…` (**`0` new or changed spill / private-memory / thread-buffer kernels**).
- **Rollback switch:** `B70_MUSE_EXACT_TEAM_V3=0` rolls V3 back to Wave-2R `V2` (`B70_MUSE_EXACT_TEAM_V2=0` keeps precedence for Q5_K/Q6_K to select Wave-2L; Q8_0_P follows `B70_MUSE_EXACT_TEAM_V3` alone).
- **Structured receipt:** [muse-glimmer-1x-wave2ad.json](muse-glimmer-1x-wave2ad.json) (prior wave: [muse-glimmer-1x-wave2ac.md](muse-glimmer-1x-wave2ac.md) / [muse-glimmer-1x-wave2ac.json](muse-glimmer-1x-wave2ac.json)).

## Shipped Feature: `ExactTeamKernel` Consumer-Loop V3 (`0-ULP`)

Staging, SLM layout, barriers, and the exact DPAS and FMA sequence of every accumulator are unchanged from V2; V3 loads each weight piece once for all row tiles and each `x` tile once for both columns, and interleaves independent DPAS chains (`Consumer` / `XHint` template parameters, `team_v3()` default `1`):

- **`Q5_K` (`launch_bands`):** `two_way`, `MT=2, NT=2, WN=1, KC=64, XHint::none` (`WM=8` for bands `<=128` rows, `WM=16` for `>128`), `NBlocks=2` (`lsc_load_2d<uint32_t,8,8,2>`) `x` loads, hoisted `w0/w1/d/dm`, 2-way interleaved `c[0..1]`.
- **`Q6_K` (`launch_bands`):** `q6_v3_mt4` (`K<=4096 && Mpad%32==0 && band_rows>128`) → `two_way, MT=4, NT=2, WM=8, KC=64, XHint::none`; else `two_way, MT=2, NT=2, KC=64, XHint::cached` (`WM=8`/`16`).
- **`Q8_0_P` (`try_launch_q8p`, `variant==0 && width>512 && all_n32(a)`):** `four_way, MT=2, NT=2, WM=16, WN=1, XHint::none`, `KC=128` (`M<=256`) / `KC=64` (`M>256`), `NBlocks=2` `x` loads, 4-way interleaved `c[0..3]`, single launch.

## Audits & Standalone `0-ULP` Verification

- **Carbon Pro audit (`4a5c32df`):** **`PASS`, `0 P0 / 0 P1 / 3 minor P2s`**.
- **Codex Astra 6.3 `high` audit (`/tmp/w2ad_astra_audit.log`):** **`PASS_WITH_FIXES`, `0 P0 / 0 P1 / 4 test P2s`** (all four P2s test-only; **P2.2 and P2.3 folded**):
  - **P2.2 folded:** added `{M=385, Mpad=400}` and `{M=385, Mpad=416}` rows covering a final band of **129 rows at nonzero offset 256** with `Mpad%32 != 0` (`MT=2` cached vs `MT=4`).
  - **P2.3 folded:** trailing 256-float reference guard now checked for **every mode** (`kV2`, `kV3`, `kDefault`) inside `run()`.
  - Remaining test-only notes: P2.1 (rollback parity cannot distinguish V2 vs V3 consumer identity without a dispatch-observability hook) and P2.4 (pre-existing `B70_XE_LPG` / `B70_SHARED_HOST_ONLY` harness expectation; production guards verified correct).
  - Astra verified `0-ULP` DPAS/FMA ordering on all 3 consumers, `NBlocks=2` block-major layout, bounds, SLM/WG/GRF (`grf=128`) limits, and env rollback precedence; independently evaluated **57,904 shape/padding combinations (1,802,232 live tiles)** with `0` bounds/coverage violations.
- **Tightened final `test_muse_2l` verify (`/tmp/w2ad_2l_final_run.log`, `/tmp/w2ad_2l_final_ze.json`):** **`GPU_MUSE_2L PASS checks=6515 failures=0`** (**`6515/6515`**), **`0/0/0` spills / private kernels / thread-buffer kernels** (`20` kernels, `2` images, binary sha256 `0e8ea1c2e185a3d23ec1b62664d69fd14e3e984010edcd5fb9e5826e6f79ff5d`). `V3 PARITY: 960 run calls, 54203712 NaN checks, default is V3`; `accepted=321 refused_checked=61`; odd bands `111 launches (42 banded)` with `16724736 NaN, 0 with other bits`. (The pre-existing `edge 3` `2221` quiet-NaN sign diffs `0x7fc00000` vs `0xffc00000` are vs the legacy reference only; strict V3-vs-V2 uses `memcmp`.)
- **Pre-tightening 3-env verify (`/tmp/w2ad_2l_run{,_v3_0,_v2_0}.log`):** all **`4155/4155` (`checks=4155 failures=0`)** — default V3, `B70_MUSE_EXACT_TEAM_V3=0` (default is V2), and `B70_MUSE_EXACT_TEAM_V2=0` (default is Wave-2L for Q5_K/Q6_K).

## Standalone ExactTeam Microbenchmarks (Card 0, cold DRAM, 64 MiB flush, `0` spills)

All listed variants passed `0-ULP` `memcmp` vs V2 (`failures=0`). Ratios `x` are the harness's reported speedup vs its paired V2 baseline. Note that the standalone Q5_K `KC=64` consumer (`V3_reorg`) was flat/mixed (`x1.0113` median at `M=256`, `x0.9921` at `M=512`), while `V3_kc128` was stronger — a key lead for Wave-2AE.

| Type / shape | Best V3 variants vs V2 (`median ms`, `x` median, `(mean x)`) | Verify & `.ze_info` |
|---|---|---|
| `Q5_K gate_up` (`/tmp/w2ad_et_q5.log`) | `V3_reorg` (shipped `KC=64` family): `M=256` `2.5295 ms` `x1.0113` (`x1.0156`), `M=512` `5.0412 ms` `x0.9921` (`x0.9903`); **`V3_kc128`**: `M=256` `2.4781 ms` **`x1.0462` (`x1.0312`)**, `M=512` `5.1677 ms` **`x1.0335` (`x1.0234`)** | `W2AD_EXACT_TEAM PASS checks=210 failures=0`; `spills=0, private=0, tb=1` (`19` kernels; `tb`=thread_buffer_kernels) |
| `Q6_K wo` (`/tmp/w2ad_et_q6.log`) | **`V3_mt4`** (shipped `q6_v3_mt4` for `K<=4096, band>128`): `M=256` `0.2843 ms` **`x1.1974` (`x1.1896`)**, `M=512` `0.5704 ms` **`x1.1282` (`x1.1244`)**; `V3_reorg` `x0.9651` / `x0.9238` | `W2AD_EXACT_TEAM PASS checks=214 failures=0`; `spills=0, private=0, tb=0` (`18` kernels) |
| `Q6_K down` (`/tmp/w2ad_et_q6.log`) | `V3_mt4` `x0.9555` (`M=256`) / `x0.9762` (`M=512`); `V3_l1_cached` `x0.7240` / `x0.8104` (standalone cold-flush ratios differ from full-model L2 reuse) | same binary, `0` spills |
| `Q8_0_P qkv_gate` (`/tmp/w2ad_et_q8.log`) | `V3_reorg`: `M=256` `0.3760 ms` `x1.2377` (`x1.2053`), `M=512` `0.6920 ms` `x1.2344` (`x1.1626`); **`V3_kc128`**: `M=256` `0.3709 ms` **`x1.2568` (`x1.2586`)**, `M=512` `0.7041 ms` **`x1.2148` (`x1.2072`)** | `W2AD_EXACT_TEAM PASS checks=252 failures=0`; `spills=0, private=0, tb=1` (`19` kernels) |

## Live Card-0 ABBA + Regression + Safety (`/tmp/wave2ad_live.json`, `/tmp/w2ad_live.log`)

**Verdict: `WAVE2AD_LIVE_ALL_PASS`** — `all_pass=true`, `failures=[]`, **`TOTAL_NEW_GPU_FAULTS=0`**, **`DMESG_NEW_FAULTS=0`**, and **`5/5` Plain LL golden SHAs exact**. Load times `7.19–8.31 s`.

### Plain LL Lossless ABBA (`--mode lossless --kv f16`, `B70_MUSE_EXACT_TEAM_V3` order `0 → 1 → 1 → 0`)

- **Golden SHAs (`5/5` exact):** `code=dfddca5525e4`, `math=6b8fa94bc693`, `prose=2876ef1b54c0`, `P2048_prose=72bbf20b2ce6` (identical on all 4 ABBA arms), `P4096_prose=e3e04cea2f5e` (identical on all 4 ABBA arms).
- **`P2048_prose`:** `2603.72 -> 2564.07 ms` (`786.58 -> 798.84 tok/s`, **`+1.55%`**, **`1.0155x`**).
- **`P4096_prose`:** `5197.64 -> 5178.32 ms` (`788.07 -> 790.99 tok/s`, **`+0.37%`**, **`1.0037x`**).

### Exact `P4096` Bucket Breakdown (ms/chunk, per 256-token prefill step)

| Bucket | V3=0 (`ms`) | V3=1 (`ms`) | Change | Interpretation |
|---|---:|---:|---|---|
| `wo` | 18.239 | 16.630 | `18.239 -> 16.630 ms` (**`-8.8%`** time, **`+9.7%`** faster!) | Q6_K `MT4` win lands cleanly in model |
| `qkv_gate` | 43.636 | 42.335 | `43.636 -> 42.335 ms` (**`-3.0%`**) | Q8_0_P `four_way` win lands |
| `down` | 94.501 | 93.406 | `94.501 -> 93.406 ms` (**`-1.2%`**) | Modest gain |
| `gate_up` | 144.508 | 146.898 | `144.508 -> 146.898 ms` (**`+1.65%` slower**, **`+2.39 ms/chunk`**) | **Q5_K V3 `KC=64` regression** |
| `attention` | 12.029 | 12.466 | `12.029 -> 12.466 ms` (`+0.437 ms`, run noise) | Non-ExactTeam bucket |

**Honest net finding:** `gate_up` (`Q5_K` V3) regressed by **`+2.39 ms/chunk` (`+1.65%` slower)** — and also rose at `P2048` (`144.024 -> 146.435 ms`) — eating most of the `wo`/`qkv_gate`/`down` savings, so the live net `P4096` prefill gain (**`+0.37%`**) was far below standalone Q5_K `KC=128` microbenchmark predictions.

### Regression, Long-Context & Safety Checks

- **`df2_ll_s15`** (Lossless `--kv f16`, `DDTREE=1`, spec 15): `math_g128` golden SHA `41873888adcf` **exact** (`86.712 tok/s`, `1476.15 ms`).
- **`df2_spd_m16`** (Speed `--kv f16`, `WIDE_TREE=0`): `meanD = 109.736 tok/s` (`code 94.562`, `math 172.786`, `prose 61.861`).
- **`q8_p32k`** (Speed `--kv q8_0` **lossy KV**, `ctx=131072`, `HYBRID_KV=1`, `HOST_EMBED=1`): `P32768` prefill `18506.1 ms` / `1770.659 tok/s`, SHA `495989c4e978` **exact**.
- **Safety:** `O mode` `0/1/0/2/0` ×5 all `14e42e803951`, `code64` `874876ba89b7`, `cli_391=true` (`cli_rc=0`), `fault_hits=[]`.

## Killed Ablation: Track B `FA2-128 Q8` Coop K/V-in-SLM (Not Shipped)

- **Verdict: KILLED.** Coop K/V-in-SLM speedup **`0.527x-0.631x`** vs V3 (**`0.52x-0.63x`**, `tb=4`) — roughly `1.6x–1.9x` slower than V3 — despite passing **`2116/2116`** bitwise checks (`PASS checks=2116 failures=0` in `/tmp/w2ad_fa2_kslm_bench.log`) and `0` spills (`/tmp/w2ad_fa2_kslm_ze.json`: `kernels=14, spills=0, private_kernels=0, thread_buffer_kernels=4`).
- **Bench conditions & numbers (`/tmp/w2ad_fa2_kslm_bench_run.log`):** `M=512`, `pos=8192..131072`, `rounds=4`, 13 layers, 64 MiB flush. Across all four SLM variants, mean speedups span `0.524x–0.631x`: `KSLM_H8_4K` `0.524x–0.580x`, `KVSLM_H8_4K` `0.559x–0.617x`, `KSLM_H16_4K` `0.537x–0.602x`, and best variant `KVSLM_H16_8K` `0.557x–0.631x` (`34.272 ms` vs V3 `21.636 ms` at `pos=131072`).
- Source prototype kept only outside the repo (`/tmp/w2ad_fa2_kslm_bench.cpp`); zero FA2 header edits in the wave.

## Wave-2AE Scout & 12-Prompt OOD Probe (`/tmp/w2ad_ood_m16_combo.json`)

- **Config:** Card 0, `ctx=8192`, `kv=f16`, `gen=256`, `effort=low`, `UD-Q5_K_XL` + `dflash Q4_K_M`, `WIDE_TREE=0`. 12 prompts = `std` (n=3) + `ood` (n=9); categories `code`, `math`, `prose` (n=4 each = 1 `std` + 3 `ood` prompts). `WAVE2AD_OOD_M16_PASS`, `all_pass=true`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Exact means (tok/s)** — independently recomputed from per-prompt `runs` and matching `summary.means_by_group` to all 4 decimals:

| Arm | `overall` (n=12) | `std` (n=3) | `ood` (n=9) | `code` (n=4) | `math` (n=4) | `prose` (n=4) | Overall / OOD vs `spd_topk0` |
|---|---:|---:|---:|---:|---:|---:|---|
| `spd_topk0` (Speed, `TOPK=0`) | 115.4524 | 109.9100 | 117.2999 | 100.2467 | 169.6467 | 76.4638 | `1.0000x` / `1.0000x` |
| `spd_topk1_49k` (Speed, `TOPK=1 49K`) | 114.7453 | 116.6500 | 114.1104 | 103.8855 | 166.4670 | 73.8835 | `0.9939x` / **`0.9728x`** |
| **`bal_topk0`** (Balanced, `TOPK=0`) | **117.4511** | **114.3007** (vs `spd_topk0`) | **118.5012** | 102.5155 | **171.3317** | **78.5060** | **`1.0173x` / `1.0102x`** |
| `bal_topk1_49k` (Balanced, `TOPK=1 49K`) | 110.2964 | 117.6757 | 107.8367 | 101.9415 | 157.1937 | 71.7540 | `0.9553x` / **`0.9193x`** |

- **OOD findings:** **`bal_topk0` wins the 12-prompt OOD matrix** on overall (`117.4511`) and OOD (`118.5012`) as well as `math`/`prose`/`std` over `spd_topk0`; **`TOPK=1 49K` regresses OOD** on both Speed (`114.1104` vs `117.2999`) and Balanced (`107.8367` vs `117.2999`), so `TOPK=1 49K` is rejected.
- **Multi-slot (`--slots 2..8`) blocker:** blocked **strictly by 1 line** at `arcane/tools/b70_engine.cpp:2528` (`if ((cards.size() != 1 && cards.size() != 2 && cards.size() != 4) || slots != 1 || force_wide || wide_bench > 0)`). Touching shared CLI `arcane/tools/b70_engine.cpp` is outside `muse_tu.o` wave scope and **needs user approval**.
- **Wave-2AE #1 target:** fix the **`Q5_K gate_up` V3 regression** — test **skipping Q5_K V3** (keep V2 for Q5_K while retaining Q6_K `MT4`/`wo` and Q8_0_P `four_way` V3 wins) **or `KC=128`** for Q5_K V3 (standalone `x1.0462` / `x1.0335` median at `M=256`/`512`) — plus **tune `bal_topk0` adaptive two-gear policy**.
