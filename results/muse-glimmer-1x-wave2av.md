# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AV Receipt

- **Date (UTC):** 2026-12-29
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0
- **Base commit (`HEAD == origin/main` at close-out):** `eaa8ed7e2f965fb18eecb25a2872a17ea2dcb89f` (prior Muse wave [Wave-2AU](muse-glimmer-1x-wave2au.md); Wave-2AV uncommitted on `main` per wave scope)
- **Scope (`muse_tu.o` ONLY; disjoint from 6-GPU `mla_moe_tu.o` / `deepseek41_*.hpp`):** Track A in [`arcane/src/models/muse_glimmer_iq_m16_int8.hpp`](../arcane/src/models/muse_glimmer_iq_m16_int8.hpp); Track B2 new [`arcane/src/models/muse_glimmer_shadow_head.hpp`](../arcane/src/models/muse_glimmer_shadow_head.hpp) plus surgical edits to [`muse_glimmer_kq_int8.hpp`](../arcane/src/models/muse_glimmer_kq_int8.hpp), [`muse_glimmer_dflash.hpp`](../arcane/src/models/muse_glimmer_dflash.hpp), and [`muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp); tests/harness [`arcane/tests/bench_muse_2av_abba.py`](../arcane/tests/bench_muse_2av_abba.py), [`test_muse_2av_iq_m16_v2_gpu.cpp`](../arcane/tests/test_muse_2av_iq_m16_v2_gpu.cpp), [`test_muse_2av_shadow_head_gpu.cpp`](../arcane/tests/test_muse_2av_shadow_head_gpu.cpp), and negative-track [`test_muse_2av_gqa16_m16_split_gpu.cpp`](../arcane/tests/test_muse_2av_gqa16_m16_split_gpu.cpp) with archived kernels in [`patches/muse-2av-gqa16-m16-split-not-wired/`](../patches/muse-2av-gqa16-m16-split-not-wired/README.md). Structured record: [`results/muse-glimmer-1x-wave2av.json`](muse-glimmer-1x-wave2av.json).
- **Stamps:**
  - `models: opus=active(track-a+track-b+track-b2+audit-fixes) kimi=active(abba-harness+audit-fixes+closeout) astra=active(xhigh-fast-audit+reaudit+3fix-pass) carbon=active(scout+audit+reaudit+phase0-scout)`
  - `playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`

## Live Card-0 Track B2 Opt-In ABBA (`B70_MUSE_DF2_SHADOW_HEAD` `0` vs `2`/`q1`, `WAVE_2AV_ABBA_PASS=1`, `overall_ok=True`, `TOTAL_NEW_GPU_FAULTS=0`)

Default stays `B70_MUSE_DF2_SHADOW_HEAD=0` (`0 B` extra default VRAM, `vram_sh0_vs_default` delta `0.0 GiB` on all 5 pairs). Opt-in `q1` adds **`170.3 MiB`** (`1` band-width config, 1-bit, `64` bands/row, cap `512`, banner `[Muse] DFlash-2 shadow head: 1-bit of <fmt>, 64 bands per row, at most 512, +170.3 MiB VRAM`).

| Pair | Head / Mode / Args | E2E decode `sh0 → sh2` (`tok/s`) | Gain (`ratio`) | `df2_head` (`ms/step`, speedup) | `sh2` disp / pool | Token parity / spec acceptance | VRAM `sh0 → sh2` (`Δ`) |
|---|---|---|---|---|---|---|---|
| `gsq_balanced` | `IQ4_XS` (`GSQ-RCO-IQ3_XXS`), balanced, `--temp 0 --spec 15` | **`261.183 → 267.017`** | **`+2.23%`** (`1.022337`) | **`1.492 → 0.726`** (`2.055×`, `2.055096`) | `5` / `0` | SHAs identical on `code`/`math`; `acceptance_rate=0.753333` and `kept_per_step=8.692308` unchanged (`13` steps, `113/150` kept) | `14.11 → 14.28 GiB` (`+0.17 GiB`) |
| `gsq_lossless` | `IQ4_XS`, **Lossless**, `--temp 0 --spec 15` | **`106.048 → 111.668`** | **`+5.30%`** (`1.052995`) | — (`prof_ms_ok=False` by Lossless gating) | `5` / `0` | **`sha_exact=True` (`100% 0-ULP`)**; acceptance `0.777778`, `8.0 tok/step` identical (`7` steps, `56/72` kept) | `14.11 → 14.28 GiB` (`+0.17 GiB`) |
| `q4_balanced` | `Q4_K-VNNI` (`UD-Q4_K_XL`), balanced, `--temp 0 --spec 15` | **`226.164 → 230.365`** | **`+1.86%`** (`1.018575`) | — | `6` / `0` | `8` steps both, `55/80` kept both, `6.875 tok/step` unchanged | `16.19 → 16.35 GiB` (`+0.16 GiB`) |
| `gsq_sampled` | `IQ4_XS`, balanced sampled `temp=1.0, top_p=0.95, top_k=64, seed=42` | `115.822 → 116.051` | `+0.20%` (`1.001977`, flat) | — | `12` / `12` | `14` steps both, `49` kept both, `kept_per_step=3.5` both (`guessed 168 → 171`) | `14.11 → 14.28 GiB` (`+0.17 GiB`) |
| `q5_sampled` | `Q5_K` (`UD-Q5_K_XL`), balanced sampled `temp=1.0, top_p=0.95, top_k=64, seed=42` | **`95.929 → 103.915`** | **`+8.32%`** (`1.083249`) | — | `12` / `12` | Steps `14 → 13`, `kept` `49 → 50`, `kept_per_step 3.5 → 3.846154` | `22.63 → 22.80 GiB` (`+0.17 GiB`) |

Every `shadow_head` arm recorded `gate_ok=True` and the section closed with `pass=True`, `all_pairs_ok=True`, `faults_ok=True`, `total_new_gpu_faults=0`. Sampled `gsq_sampled` is honestly flat (`+0.20%`) — reported as non-regression, not a speed headline; the large sampled win is `q5_sampled` (`+8.32%`).

## Production Binary, Flags & `.ze_info --baseline`

- **Dual-installed & re-verified on disk at close-out (`sha256sum`):** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` both have SHA-256 **`7e7cbadf6f1c14f3bb083d9a098604c907d5daa21e47bd91398b33d32dbc1763`**; `arcane/build/arcane -> b70_engine` intact. Receipt `postflight_binary_sha_match=True`.
  - Wave-2AU baseline binary SHA-256: `cd352a1b4126f02585385f041e023f2720eb5534a515544ae6f7c6ff7e8df41f` (`images=69`, `kernels=6391`); saved baseline copy `/tmp/muse_2av/b70_engine_wave2au` re-hashed to the exact same `cd352a1b…`.
- **`.ze_info --baseline` (`/tmp/muse_2av/zeinfo_2av.log`):** **`images=71 (+2 vs 69), kernels=6414 (+23), spills=19 (+0), private=17 (+0), thread_buffer=42 (+0), new_or_changed=[]`** — `+23` new kernels with zero changes to pre-existing kernel code and zero new spills/private/thread-buffer kernels.
- **Flags & defaults:**
  - `B70_MUSE_IQ_M16_V2` — default **`1`**, **`0`** rollback; stats via `B70_MUSE_IQ_M16_V2_STATS=1` (`iq_m16_v2` banner + `iq_m16_v2` / `packs_saved` counters). Scoped to non-Lossless `M=2..16` paths; Lossless uses `0` dispatches.
  - `B70_MUSE_DF2_SHADOW_HEAD` — default **`0`** (`0 B` extra default VRAM); opt-in **`2` or `q1`** = 1-bit shadow (`+170.3 MiB`), **`1` or `q2`** = 2-bit shadow (`+340.7 MiB`).
  - `B70_MUSE_DF2_SHADOW_STATS` — default **`0`**, **`1`** prints `[Muse] df2_shadow_stats: dispatches=… pool_dispatches=…` consumed by the live gate.

## Track A — `qkv_gate` Dual-Arith `PackKernel<MT, both>` (`IQ_M16_V2`, Shipped Default `1`, `0 B` VRAM)

- **Mechanism (`muse_glimmer_iq_m16_int8.hpp`):** shares one dual-arithmetic `PackKernel<MT, both>` pack across the two `qkv_gate` matrices when `worth_it()` holds for **both** matrices, with `static_assert(SR > 0 && MT % SR == 0)`. Packed output is bit-identical to `v1`, so output tokens are `0-ULP` unchanged. `gate_up` was deliberately left on separate packs (negative below).
- **Standalone (`test_muse_2av_iq_m16_v2_gpu.cpp`):** **`3×167/0 PASS`** (groups `0/1/2`; `24` projection + `60` shared checks per group plus guard checks), `36/36` `qkv_gate` cold+warm cells faster by **`0.2–1.3 us`**, bit-identical to `v1`; `26` kernels per build at `grf_count=128`, `0/0/0` spills/private/thread-buffer; CLI bad options exit `2`.
- **Live Card-0 ABBA (`GSQ-RCO-IQ3_XXS` DF2 Balanced `--kv f16 --spec 15`):** `pass=True`, `gate_ok=True` on all arms and prof runs. ABBA B arms saved **`v2_packs_saved=216`** vs A `[0, 0]` (`b_arms_v2_dispatches=[432, 432]` vs A `[0, 0]`); `qkv_gate` **`launches_per_step 278.7 → 254.7` (`-24/step`, `1951 → 1783` launches)** and `3.996 → 3.995 ms/step` (`wall_ms_per_step 47.232 → 47.056`). **`sha_exact=True`**, `quality_vs_control` `code/math/prose` all `1.0` prefix/jaccard exact SHA, `repeatability_ok=True`, **`VRAM 14.11 → 14.11 GiB` (`0.0 GiB` delta)**. **Honest E2E note:** DF2 Balanced `GSQ` end-to-end decode mean was **`245.4732 → 245.1003 tok/s` (`ratio=0.998481`, `-0.1519%`)** — inside run-to-run noise (per-job `dec_tok_s` A0 `[203.381, 320.449, 212.858]` vs B0 `[200.031, 320.673, 213.768]`); the verified mechanism win is launch/pack elimination with `0-ULP` parity and `0 B` VRAM, not an E2E `GSQ` speedup. (Prof runs saved `168` packs / `336` dispatches on their shorter profiled span.)

## Track B2 — Multi-Quant `ShadowHead` + Sampled `k_pool=64` Gumbel Routing (Default `0`, Opt-In `q1`)

- **`muse_glimmer_shadow_head.hpp` (new, zero `getenv`):** derives a 1-bit `q1` (`+170.3 MiB`) or 2-bit `q2` (`+340.7 MiB`) shadow head from the model's existing `output.weight` formats (`IQ4_XS`, `Q4_K-VNNI`, `Q5_K`) instead of a separate FP/BF16 source. Decode uses a **branch-free `kvalues_iq4nl` register select** — indexing the 16-entry LUT in registers took `~870 us` and lost to the full head, whereas branch-free select brings exact rescore + merge to `~140–150 us` with no SLM/global table. For `PackedUniformQ4KTile16x256` rescore, `sum(x)` is computed **directly via `dpas`** because `launch_quant` negates odd `32-K` blocks, making Stage-1 `sums` unusable.
- **Surgical wiring:** `muse_glimmer_kq_int8.hpp` admits `out_k in 16..64` with a `shadow_weight_bytes` span guard; `muse_glimmer_dflash.hpp` adds an explicit `is_pool` flag and `gumbel_pool_on` routing through `p.conv` (disjoint from `p.s.logits`) so the sampled `k_pool=64` Gumbel pool never overwrites logits; `muse_glimmer_graph.hpp` parses `B70_MUSE_DF2_SHADOW_HEAD` / `B70_MUSE_DF2_SHADOW_STATS` once and prints the format-aware banner.
- **Exactness & recall boundary:** Shadow logits **only screen candidate bands/rows** — exact target-weight row rescore + target verification decide emitted tokens (`100% 0-ULP` in Lossless). Standalone on real `output.weight` (`N=202048, K=6656, M=15`): `q1` top-1 recall `30/30 (100%)` and top-16 `97.92%–98.96%`, cold+warm ABBA **`1.76×–2.63×`** (`IQ4_XS` `1.76×–2.06×`, `Q4_K-VNNI` `1.76×–2.05×`, `Q5_K` up to `2.63×`). At `out_k=64` with `15` rows sharing the `512`-band cap, only `~50%` of the true top-64 lie inside the selected bands (top-16 remains `~98.5%–99%` covered) — proposal-only effect, never an output change.

## Standalone Card-0 Verification Summary

| Test / Gate | Result |
|---|---|
| `test_muse_2av_iq_m16_v2_gpu.cpp` (Track A) | **`3×167/0 PASS`** (`groups 0/1/2`, `24` proj + `60` shared checks each), `36/36` cells faster (`0.2–1.3 us`), `0-ULP` vs `v1` |
| `test_muse_2av_shadow_head_gpu.cpp` (Track B2) | **`6422/0 PASS`** (`widths 16, 17, 31, 48, 63, 64`, 64 B aligned host tiles, logical boundary guards); standalone ELF `33` kernels at `grf=128`, `spills=0, private=0, thread_buffer=0` (`/tmp/muse_2av/zeinfo.log`) |
| Wave-2AF shadow regression & env/syntax gates | Wave-2AF regression suites passed (`1486/0` pre-fix run plus post-fix guard runs `32/32`, `534/534`, `32/32`, `84/84`, `804/804` in `/tmp/muse_2av/env.log`); `env-check` `ok=true, scanned=89, violations=[], stale_allowlist=[]`; `muse_tu.cpp` syntax `0` errors (normal and Xe-LPG) |
| Track B `test_muse_2av_gqa16_m16_split_gpu.cpp` (`NOT_WIRED`) | Oracle **`305/0`** (`worst relL2 5.00e-4`) and bench **`186/0`** — kernel `0/0/0` at `grf=128`, but lost on speed (below) |

## Default-Mode Regression & Rollback Gates (Live Receipt `run_20261229_015317`)

All 7 requested sections in `/tmp/muse_2av/abba_2av/run_20261229_015317/receipt.json` passed (`pass=True`, `overall_ok=True`, `WAVE_2AV_ABBA_PASS=1`, `elapsed_s=580.9`, **`TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`**, `postflight_binary_sha_match=True`):

- **`iq_m16_v2` `PASS`** and **`iq_prefill` `PASS`:** `1987.983 → 2013.7785 tok/s` (**`1988 → 2014 tok/s`**, `ratio=1.012976` / `+1.30%`), `mean_b` vs Wave-2AT `2019.47` reference ratio `0.997182 >= 0.99` (`non_regression_ok=True`), `cross_arm_bit_exact_ok=True`, `fp4_pf_slab_dispatches=[0,0,0,0]`, `iq_m16_v2` zero on prefill, VRAM `12.29 → 12.29 GiB`.
- **`quality` `PASS`:** defaults (`IQ_M16_V2=1, IQ_M16_FAST=1, GEMM_V2=1, FP4_PF_SLAB=1`) vs `legacy_off` `(0,0,0,0)` gave exact token SHA-12 `code=4053c38add5b`, `math=ac626418e183`, `prose=c3b6122b637a` (`prefix_agr=1.0`, `jaccard=1.0` on all 3); **`niah_pass=True`** on both arms (`needle=ARCANE-KEY-7391-DELTA`, `prompt_tokens=1069`, visible reply exactly `ARCANE-KEY-7391-DELTA`).
- **`ll_parity` `PASS`:** `sha_exact=True` (`long_prose` SHA-256 `9107b79e8909248e8dab8ea9116ffd5a6c6055b8be8b4209e30b201fe21f15e8` on both arms), all **7 fast counters `[0, 0]`** (`active`, `iq_strip`, `iq_m16`, `iq_m16_v2_disp`, `iq_m16_v2_packs`, `q8p_narrow`, `fp4_pf_slab`), `iq_m16_v2` banners `[0, 1]`.
- **`golden` `PASS` on both `UD-Q5_K_XL` and `UD-Q4_K_XL`:** all plain and DF2 SHAs matched (`Q5` `code/math/prose` `dfddca5525e4`/`6b8fa94bc693`/`2876ef1b54c0`, DF2 `math` `41873888adcf`; `Q4` `6c48b26035f1`/`99a6573e921d`/`8696824e2324`, DF2 `math` `580691e9c241`), `df2_parity=True`, all fast counters zero.
- **`rollback` `PASS` (`6/6`):** `iq_m16_v2_0`, `iq_m16_fast_0`, `iq_strip_gemm_v2_0`, `narrow_wk_0`, `chain_all_0`, `iq_strip_q8p_0` — all `parity_vs_ref=True`, and `iq_m16_v2_0_rollback` additionally verified **`parity_vs_baseline_binary=True`** against the Wave-2AU binary (`baseline_sha256=cd352a1b…` vs `candidate_sha256=7e7cbadf…`).

## Closed Negative Results (`NOT_WIRED`)

1. **Track B `EsimdGqa16M16S8Kernel` GQA16 `M=2..16` split (`patches/muse-2av-gqa16-m16-split-not-wired/`):** `32K+32V` FP16 DPAS, `H_WG=16`, `WG=64`, `16` splits, `29,696 B` SLM (`0/0/0` spills/priv/tb at `grf=128`). Lost **`0.69×–0.79×` vs `Roles`** across **all 9 `M×S` cells** (`M∈{2,8,16}×S∈{16K,131K,262K}`; `M=16, 131K` cold `619.86 → 812.96 us`, warm `624.68 → 825.57 us`) vs `>=1.25×` gate. Ablation at `M=16/131K` (`cold us`): full `813`, no V work `610`, no K work `708`, staging+loads+barriers alone **`285`** vs `Roles` `~595–620` — **K half alone (`610 us`) costs as much as the entire `Roles` kernel**, so V tuning cannot reach `1.25×`. Wave-2AO s8 row-tile at `64` splits won only `M=2` long context (`1.55×` at `131K`, `1.71×` at `262K`) while losing `0.45×–0.90×` elsewhere and failing the `3e-3` oracle cap at `M=2` (`3.27e-3`). Production `muse_glimmer_gqa16_decode.hpp` left untouched.
2. **`gate_up` dual-arith `PackKernel<MT, both>` on `GSQ`:** regressed up to **`+4.4 us`** (`IQ3_XXS+IQ3_S` warm `232.60 → 233.85 us`; `Q3_K+IQ2_S` cold `232.81 → 234.17 us`, warm `235.94 → 236.46 us`). `ff_gate` weights evict the second half of the shared pack from L2 before `up` reads it. Only `qkv_gate` ships dual-pack.
3. **`iq_m16 SplitKernel WK=8` (`SR=2` and `SR=8`) on `down`/`wo`:** **`0.45×–0.85×`** vs shipped `DpasKernel`/`WK=4` at `SR=2` (e.g. `Q2_K wo` `0.498/0.463`, `IQ3_S wo` `0.557/0.445`, `down` `0.738–0.854` cold/warm); `SR=8` also lost (`0.67–0.98×`). Cause: **`16` barriers/band at `SR=2`**. Only `IQ4_XS down` at `M=2` won (`1.06×/1.04×`), too narrow for DF2 `M=16`.
4. **`ShadowHead q2` (`+340.7 MiB`) on faster 4-bit heads (`IQ4_XS`, `Q4_K-VNNI`):** `q2` quant+scan alone takes **`~790 us`** (`785–807 us`), yielding only **`1.23×–1.48×`** reported screening speedup (specific `run_bench.log` rows `1.27×–1.59×` cold / `1.28×–1.43×` warm) vs the **`1.5×`** gate and `q1`'s **`1.76×–2.06×`** (`~460 us` scan). The faster 4-bit full heads (`~1.35–1.45 ms`) leave no headroom for a 2-bit scan. `q1` is the recommended opt-in.

## Dual Audits & Fixes

- **Carbon Pro:** `45db6675` (`PASS` with `8 P2`) → `c461b397` (`PASS 0/0/0`) → `73e31a5f` (`PASS 0/0/0` final).
- **Codex Astra 6.3 `--effort xhigh --service-tier fast`:** `task-21457` (`FAIL 0 P0 / 7 P1 / 9 P2`) → `task-21503` (`FAIL 0 P0 / 1 P1 / 8 P2`) → `task-21546` (`FAIL 0 P0 / 1 P1 / 2 P2`) → **`task-21597` `PASS 0/0/0`** (final). Fixes spanned harness fault-latching/cross-binary rollback/binary SHA pin (`bench_muse_2av_abba.py`), logical boundary and alignment guards in both GPU tests, `static_assert` on `SR`/`MT`, and `worth_it()` two-matrix gating on Track A. Logs: `/tmp/muse_2av/astra_audit.log`, `astra_reaudit.log`, `astra_final.log`, `astra_3fix.log`.

Playbook updates: merged the multi-quant `ShadowHead` `q1` + sampled `k_pool=64` Gumbel pool routing + branch-free 4-bit register select pattern into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md), and closed the four negative results with first-principles "Re-open when" triggers in [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md).

## Next Direction (`steve-b70s`)

After Wave-2AV, `steve-b70s` pivots to the **Arcane Multi-Model Studio, Swarm & Bare-Metal Zero-Dependency Voice/Translation Roadmap (Phase 0 → Phase 5)**: **NO LFM 2.5**, **NO** `espeak-ng` / `whisper.cpp` / `sherpa-onnx` / `openvino` / `onnxruntime` / `soundfile` / `numpy` / `ffmpeg` (bare-metal zero-dependency own-runtime stack), and model **weights strictly on `/mnt/raid-models`**. No model server is left running from Wave-2AV.
