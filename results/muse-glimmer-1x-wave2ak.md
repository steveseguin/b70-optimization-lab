# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AK Receipt

- models: opus=claude-opus-5-6(track-b-5types) kimi=k3.2-flash(track-a-wiring,receipts) astra=gpt-6.3-astra(high-audit) carbon=pro(scout,audit)
- playbook: updated(playbook/PATTERNS.md)

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0 at `0000:43:00.0`, `32 GiB` GDDR6)
- **Scope:** strictly **5 code/test files in `muse_tu.o`** — modified `arcane/src/models/muse_glimmer_loader.hpp` (`+58/-0`), `arcane/src/models/muse_glimmer_graph.hpp` (`+102/-7`), `arcane/src/models/muse_glimmer_iquant_fast.hpp` (`+348/-62`), `arcane/tests/test_muse_2aj_iquant_gpu.cpp` (`+74/-28`), plus new `arcane/tests/test_muse_2ak_iq_wiring_cpu.cpp` (`115` lines). Tracked diff across the 4 modified files: `4 files changed, 582 insertions(+), 97 deletions(-)`. Plus **4 doc files** (`results/muse-glimmer-1x-wave2ak.{json,md}`, `CURRENT.md`, `playbook/PATTERNS.md`) = **9 wave files total**. Closeout HEAD `d8eb13fe6d1b1e6d1daa7bc99162b30334ebe81a` on `main` (rebased over DeepSeek Wave-44/45). All code/test and doc changes are left uncommitted in the working tree; during closeout no `build.sh`, `icpx`, `ocloc`, `b70_engine` launch, `git commit`, or `git push` was run — only the 4 permitted doc/receipt files were written.
- **Binaries:**
  - **Build 1 (pre-flip defaults `false`, runtime env `0/1`):** sha256 `907e55335e6bad29ca5df18f931194776060effc851c93eb2479f2ca6de7e7cf` (log `/tmp/w2ak_build1.log`). `.ze_info` vs Wave-2AJ (`/tmp/w2ak_zeinfo1.json`, baseline `cc88542f35d4c093857122e9f008146129643973ec3e07e632798d3fc3d5ddd4`): `images=64`, `kernels=6100` (`+60`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`**.
  - **Build 2 (default-on flip, `muse_tu.o` only, dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`):** sha256 `18c2ae4fb5381977d9a4e1825ba3b75b615f216fa09b00e2d8b6e898bce886c5` (log `/tmp/w2ak_build2.log`), both copies re-verified byte-identical (`sha256sum` match) at closeout. `.ze_info` vs Build 1 (`/tmp/w2ak_zeinfo2.json`): `images=64`, `kernels=6100` (`+0`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`**.
- **Structured results:** [muse-glimmer-1x-wave2ak.json](muse-glimmer-1x-wave2ak.json). Playbook merge: [PATTERNS.md](../playbook/PATTERNS.md). Previous wave: [Wave-2AJ](muse-glimmer-1x-wave2aj.md). Raw host-local evidence (not Git-tracked): `/tmp/w2ak_gsq_abba.{json,log}`, `/tmp/w2ak_gsq_abba.py`, `/tmp/w2ak_gsq_abba_logs/`, `/tmp/w2ak_postflip_smoke.json`, `/tmp/w2ak_postflip_{gsq,q5,q4}.json`, `/tmp/w2ak_postflip_logs/`, `/tmp/w2ak_zeinfo{1,2}.json`, `/tmp/w2ak_build{1,2}.log`, and Track B artifacts under `/tmp/w2ak_b/` (`audit_final.txt`, `gates.txt`, `bench_final.out`, `logs/bench_t2_{4..8}`, `syn.txt`).

## 1. Decision Summary (Headline Outcomes)

All live numbers below use **full 16-bit `f16` KV** (`--kv f16`). The unchanged target model verified every emitted token (`df2_parity=True` on all LL/DF2 runs that report parity; Q5/Q4 golden suites `df2_parity=True`).

| Lever | Gate result | Disposition |
|---|---|---|
| Track A: wire I-quant fast path into Muse graph + `FastLoader::upload_iq_permuted` CPU band-permute load (`muse_tu.o` only) | Live GSQ-RCO-IQ3_XXS `kv=f16` ABBA `raw → exact → dpas → dpas → exact → raw` on Build 1: plain decode `~6.67–6.69 → 19.01–19.27 tok/s` (**`~2.86x`**), plain prefill `~18.2–18.5 → 113.8–125.3 tok/s` (**`~6.5x`**), DF2 LL math decode `11.14 → 28.61 tok/s`. **`100%` golden SHA match** on `code`/`math`/`prose` in raw, exact and dpas arms (`raw_exact_parity=True`, `raw_dpas_parity=True`, `lossless_dpas_isolation=True`, `df2_parity=True`, `omode_exact=True`), `new_gpu_faults=0` | **Wired and default-on.** `B70_MUSE_IQ_FAST=1` and `B70_MUSE_IQ_DPAS=1` defaults (`=0` rollbacks verified live). Lazy LUTs `52,224 B` (`51 KiB`) global VRAM on I-quant models only; `0 B` extra weight VRAM and `0 B` LUTs on `Q4`/`Q5` |
| Track B: extend `muse_glimmer_iquant_fast.hpp` from 4 to **all 9 I-quant/Q2_0 types** (`81.48%` of GSQ-RCO-IQ3_XXS non-embed bytes) | ELF `124` kernels `bad=0` (`grf=128`, `spill=0`, `priv=0`, `ptmb=False`, SLM `≤ 32,768 B`). `exact` `18,036,736` values/type `diffs=0` on all 9 types (`162,330,624` total), `scalar_model` `39,424`/type `diffs=0`, `-0.0f` `61 → 0`, `±Inf` scale `bad=0`. DPAS `3,366` checks `failures=0` (`relL2 ≤ 0.000345` vs FP64). `journal_faults_delta=0` | **Folded into live engine (Build 1 & Build 2).** Shared `16 KiB` `int8_t iq1s_grid` packed 2-bit into **`4 KiB` SLM** keeps `IQ1_S`/`IQ1_M` SLM at **`20,480 B`** (`≤ 32 KiB`) |
| Default-on flip (`B70_MUSE_IQ_FAST`, `B70_MUSE_IQ_DPAS`: `false → true`) on Build 2 (`18c2ae4f…`) | Post-flip default-env GSQ smoke: banner `iq_permuted=256 luts_bytes=52224 dpas_cfg=on`, Plain LL `21.128–21.182 tok/s` vs `B70_MUSE_IQ_FAST=0` rollback `6.907 tok/s` (**`~3.06x`**) with identical SHAs; DF2 LL math `29.355 tok/s` (`df2_parity=True`), DF2 Bal math `31.675 tok/s`. `UD-Q5_K_XL` and `UD-Q4_K_XL` goldens (`gen=256/4/128`) both `pass=True`, `df2_parity=True`, `iq_permuted=0`, `luts_bytes=0`, `dpas_cfg=on`. `all_pass=True`, `total_new_gpu_faults=0` | **Shipped default `true`** in Build 2; rollback switches `B70_MUSE_IQ_FAST=0` and `B70_MUSE_IQ_DPAS=0` verified |

### Precision and Quality Labels (No Cheating; Clarified per `#704`)

- **KV cache (separate from matrix operands):** full **`f16`** on all GSQ-RCO and Q5/Q4 golden runs in this wave. No FP8/compressed KV is used or claimed.
- **Exact FP32 path (`B70_MUSE_IQ_DPAS=0`, and forced in Lossless):** `ExactKernel` (`launch_exact_fp32`) matches the **canonicalized signed-zero oracle** (`ref + 0.0f` in `test_muse_2aj_iquant_gpu.cpp` on non-`IQ4_XS` types, where `61` `-0.0f` reference values are normalized to `+0.0f`; `IQ4_XS` is compared without `-0.0f` normalization; `18,036,736` values/type `diffs=0` across all 9 types; not universal raw bitwise `-0.0f`/NaN payload equality). In the separate FP64 comparison of the GPU kernels, `exact` vs FP64 reports `relL2 ≤ 7.13e-07`.
- **FP16-operand DPAS path (`B70_MUSE_IQ_DPAS=1`, Balanced/Speed `M >= 2` only):** `DpasKernel` uses **FP16 operands (`sycl::half`, clamped/rounded activations + FP16 grid values) and FP32 scaling/accumulation via `xmx::dpas<8,8,float>`** — **NOT INT8 DPAS**. `M=1` stays on `ExactKernel`; `M >= 2` uses the rounded FP16 path (`M=2..8` `DpasKernel<8>`, etc.). Elementwise it is approximate (`3,366` standalone checks `relL2 ≤ 0.000345` vs FP64, `all_vs_exact ≤ 0.000332`, not `0-ULP`).
- **Configured vs. executed dispatch in Lossless:** in the 6-arm GSQ `raw → exact → dpas → dpas → exact → raw` Plain Lossless and DF2 Lossless runs with `--kv f16`, `dpas_cfg=on` is configured on the `dpas` arms, while graph Lossless gating (`iq_use_dpas(is_lossless=true, ...) == false`) forces `ExactKernel` in both `dpas_cfg` states. Those golden SHA matches (`f674b5accbd7` / `5df2cb69ccca` / `ff7dd172c108`) therefore prove **Lossless isolation and exact permuted parity**, not live DPAS-path token equality. Live executed DPAS evidence in this receipt is the single DF2 Balanced `math` run (which also matched SHA `5df2cb69ccca` at `31.675 tok/s` decode / `148.561 tok/s` prefill) alongside the `3,366` standalone tolerance checks. The post-flip Lossless `6.907 → 21.128 tok/s` comparison remains a valid same-binary `B70_MUSE_IQ_FAST=0/1` rollback measurement.

## 2. Track A — Graph & Loader Wiring (`muse_tu.o`)

### Loader (`arcane/src/models/muse_glimmer_loader.hpp`)

`FastLoader::upload_iq_permuted(dst, src, type, N, K, mf, release)` performs the 16-row tile bijection on CPU **during load**, before bytes ever reach the device:

1. **Fail-closed guards:** throws on `N < 0`, `!active_` (`FastLoader::upload_iq_permuted: loader inactive`), null pointers, `!iqfast::valid_shape(type, N, K)`, and row-byte size overflow (`N == 0` is a no-op).
2. **Chunked read + parallel band permute:** each chunk covers a multiple-of-16 row count fitting `kStageBytes` (`≤ 32 MiB`, throwing if exceeded). `pread_parallel` reads raw GGUF bytes into `raw_scratch_` (using mapped-file `mf` when in range, optionally calling `mf->release_pages`), then the CPU worker pool (8 threads; task count `min(units, max(cap_tasks, ceil(units/62)))`) permutes each 16-row band's 16-bit halfwords via `iqfast::band_map(type, K)` from `raw_scratch_` into pinned staging slot `buf_[slot]` — **the exact same byte count and a true bijection**.
3. **Double-buffered async DMA:** `acquire_slot()` alternates `slot = 0,1`, waiting `ev_[slot].wait_and_throw()` on a busy slot before reusing it, and records `ev_[slot] = q_.memcpy(dst + r0*raw_row, buf_[slot], bytes)`. Only the small pre-existing 2-slot staging buffers are used: **zero `ConvertKernel` launches, zero `64 MiB` device staging spike, `0 B` extra weight VRAM**, and device-side layout inversion is never needed.

### Graph (`arcane/src/models/muse_glimmer_graph.hpp`)

- **Dispatch & eligibility:** pure helpers `iq_permute_eligible`, `iq_use_dpas`, and `assistant_head_hook_needed` isolate decisions from global state; `project()` fails closed when I-quant fast eligibility is not met (never silently falls into a mismatched layout).
- **Layout consistency & head fix:** `same_layout` / `same_ff_layout` checks keep permuted tensors paired only with consumers expecting the permuted layout. `set_kq_head` was fixed for `df2_head` on `IQ4_XS`, eliminating the slow head fallback that dominated `DF2` draft time.
- **LUT lifetime and honest accounting:** `Rank::iq_luts` holds `MuseIquantLuts`; `IqLutsUnwindGuard` frees partial LUT allocations on load unwind and `~MuseGlimmerGraph()` calls `free_luts` on normal teardown. Global LUT allocation is `MuseIquantLuts::kBytes = 52,224 B` (**`51 KiB`**), deducted from the spare-memory budget (`52,224 B` spare deduction) and allocated **only** when eligible I-quant tensors initialize — `0 B` on `Q4`/`Q5`. The load banner prints the honest allocation and effective config:
  `[Muse] IQ permuted: iq_permuted=<256|0>, luts_bytes=<52224|0>, dpas_cfg=<on|off> (lossless exact)`.
- **Default flip & rollbacks:** `B70_MUSE_IQ_FAST` and `B70_MUSE_IQ_DPAS` flipped default `false → true` between Build 1 and Build 2. Setting `B70_MUSE_IQ_FAST=0` restores raw I-quant loading (`iq_permuted=0, luts_bytes=0, dpas_cfg=off`); `B70_MUSE_IQ_DPAS=0` selects the bit-exact FP32 permuted kernels (`iq_permuted=256, luts_bytes=52224, dpas_cfg=off`).

## 3. Track B — 9-Type `muse_glimmer_iquant_fast.hpp` Extension

### Coverage and SLM packing

- **Types (`9` total, `81.48%` of `GSQ-RCO-IQ3_XXS` non-embed bytes, up from `4` types / `70.4%` in Wave-2AJ):** `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_XS` plus new `IQ2_XS`, `IQ2_XXS`, `Q2_0`, `IQ1_M`, `IQ1_S`.
- **`iq1s_grid` 2-bit SLM packing:** the `iq1s_grid` decode values are strictly `{-1, 0, +1}` (compile-time `static_assert` checked). The full `16 KiB` `int8_t` grid table is packed at **2 bits per entry** into **`4 KiB` (`4,096 B`) of SLM** (unpacked by shift/mask on read), so `IQ1_S` and `IQ1_M` `ExactKernel`/`DpasKernel` SLM totals **`20,480 B` (`20 KiB`)** — comfortably under the `32 KiB` budget and matching `IQ3_XXS` (`20,480 B`). The largest SLM anywhere in the header is `IQ2_S` at `32,768 B`.
- **Global LUT size:** `MuseIquantLuts::kBytes = 52,224 B` (`51 KiB`) on device when I-quants load, `0 B` on `Q4`/`Q5`.

### ELF audit (`/tmp/w2ak_b/audit_final.txt`)

`kernels 124 bad 0`: every kernel has `grf=128`, `spill=0`, `priv=0`, `ptmb=False`. Maximum SLM is `32,768 B` (`IQ2_S` `ExactKernel`/`DpasKernel`); `IQ1_S` and `IQ1_M` `ExactKernel`/`DpasKernel` SLM is `20,480 B` across `M=1/4/8/16` (exact) and `M=8/16` (DPAS) instantiations.

### GPU exactness and DPAS gates (`/tmp/w2ak_b/gates.txt`, card 0)

| Gate | Result |
|---|---|
| Permutation suite | **`642/642` checks PASS** across all 9 types (`failures=0`) |
| Exact FP32 (`exact`) | `18,036,736` values/type × `9` types = **`162,330,624` values `diffs=0`** (`90,183,680` for the 5 new types alone); `scalar_model = 39,424`/type **`diffs=0`**; **`checks=842 failures=0 PASS`** on all 9 |
| Signed zero canonicalization | `61` `-0.0f` constructed in reference → **`0` not `+0.0f`** in kernel output (all 61 canonicalized to `+0.0f` on all 9 types) |
| Non-finite scale oracle | `bad=0` on all 9 types: `inf=64, nan=0` on 8 types; **`Q2_0` `inf=56, nan=8` verified expected** for the `Q2_0` format under the `±Inf` scale oracle |
| DPAS accuracy (`dpas`) | **`3,366/3,366` checks PASS** (`checks=374` × 9 types, `failures=0`): `relL2 ≤ 0.000345` vs FP64, `all_vs_exact ≤ 0.000332`, `exact vs FP64 ≤ 7.13e-07` |
| Fault / exit status | `failed_parts=0`, `rc=0`, **`journal_faults_delta=0`** |

### Cold-DRAM ABBA on the 5 new types (`N×K = 19968×6656`, DPAS vs legacy `Gemm`)

Methodology (from `/tmp/w2ak_b/logs/bench_t2_{4..8}`): GB/s of weights, each counted once per launch; launch gaps included; median of ABBA ×3; cold DRAM. Speedups are `dpas / Gemm` in the same cell.

| Type | `M=8` DPAS GB/s (`x`) | `M=16` DPAS GB/s (`x`) | `M=188` DPAS GB/s (`x`) | `M=512` DPAS GB/s (`x`) |
|---|---:|---:|---:|---:|
| `IQ2_XS` | `389.0` (`25.3x`) | **`315.7` (`39.9x`)** | `29.8` (`44.4x`) | `11.5` (`46.5x`) |
| `IQ2_XXS` | `389.6` (`35.1x`) | **`302.5` (`54.0x`)** | `28.3` (`60.2x`) | `10.7` (`61.6x`) |
| `Q2_0` | **`471.1`** (`18.3x`) | **`409.4` (`33.4x`)** | `38.6` (`37.4x`) | `13.9` (`36.3x`) |
| `IQ1_M` | `229.9` (`20.2x`) | `176.1` (**`29.3x`**) | `18.0` (**`35.9x`**) | `6.3` (`33.3x`) |
| `IQ1_S` | `218.9` (`21.4x`) | `167.8` (**`31.0x`**) | `17.5` (**`39.0x`**) | `6.1` (`36.0x`) |

All cold-DRAM `bench_final` runs (`type 7, 8, 4, 5, 6`) returned `rc=0` with `journal_faults_delta=0` (`/tmp/w2ak_b/bench_final.out`).

## 4. Live GSQ-RCO-IQ3_XXS ABBA on Build 1 (`/tmp/w2ak_gsq_abba.json`)

Measured on the **pre-flip binary** `907e55335e6bad29ca5df18f931194776060effc851c93eb2479f2ca6de7e7cf` via explicit runtime env per leg: `raw` = `B70_MUSE_IQ_FAST=0, B70_MUSE_IQ_DPAS=0`; `exact` = `1, 0`; `dpas` = `1, 1`. Order `raw → exact → dpas → dpas → exact → raw`, fresh server per leg, `--kv f16`, `ctx=8192`, `gen=64`.

### Transparent note on harness exit code 1 (`banner_ok=False` is a regex typo, not a model failure)

The wrapper script exited **`1`** and wrote `"all_pass": false` with `"banner_ok": false` and `"banner": null` in `/tmp/w2ak_gsq_abba.json` **solely** because its banner regex at run time checked **`dpas=(on|off)` instead of `dpas_cfg=(on|off)`**. The engine prints `dpas_cfg=...` (not `dpas=...`), so the regex matched nothing. (`/tmp/w2ak_gsq_abba.py` on disk was patched at `09:19` after the `09:18` run — line 74 now reads `dpas_cfg=(on|off)` — but the 6-leg campaign was not re-run.)

Independent verification of the raw per-leg stderr logs during closeout using `iq_permuted=(\d+), luts_bytes=(\d+), dpas_cfg=(on|off)` confirmed **every leg's exact banner**:

| Log | Exact matched `(iq_permuted, luts_bytes, dpas_cfg)` tuples | Expected arm |
|---|---|---|
| `leg0_raw_plain_ll.stderr.log` | `[('0', '0', 'off')]` | `raw` ✓ |
| `leg1_exact_plain_ll.stderr.log` | `[('256', '52224', 'off')]` | `exact` ✓ |
| `leg2_dpas_plain_ll.stderr.log` | `[('256', '52224', 'on')]` | `dpas` ✓ |
| `leg3_dpas_plain_ll.stderr.log` | `[('256', '52224', 'on')]` | `dpas` ✓ |
| `leg4_exact_plain_ll.stderr.log` | `[('256', '52224', 'off')]` | `exact` ✓ |
| `leg5_raw_plain_ll.stderr.log` | `[('0', '0', 'off')]` | `raw` ✓ |
| `prof_dpas_df2_balanced.stderr.log` | `[('256', '52224', 'on')]` | `dpas` ✓ |

Every real model, parity and fault check in the JSON is **`True`**: `plain_det`, `raw_exact_parity`, `raw_dpas_parity`, `lossless_dpas_isolation`, `golden_sha_match`, `df2_parity`, `omode_exact`, `prof_buckets_present`, `new_gpu_faults_zero`. `new_gpu_faults=0`, `journal_fault_lines=[]`.

### Plain LL `code` / `math` / `prose` (`n=64`, all SHAs golden on all 6 legs)

Golden SHAs: `code=f674b5accbd7`, `math=5df2cb69ccca`, `prose=ff7dd172c108` — identical across `raw`, `exact`, and `dpas` arms.

| Arm | Env (`FAST`, `DPAS`) | Plain decode `tok/s` (`code` / `math` / `prose`) | Plain prefill `tok/s` (`code` / `math` / `prose`) | DF2 LL `math` decode `tok/s` | DF2 LL `math` prefill `tok/s` | `df2_parity` |
|---|---|---|---|---:|---:|---|
| `raw` (leg 0 / leg 5) | `0 / 0` | `6.691, 6.667` / `6.679, 6.670` / `6.682, 6.668` | `18.306, 18.200` / `18.499, 18.385` / `18.448, 18.372` | `11.144 / 11.098` (mean `11.121`) | `18.225 / 18.184` | `True` |
| `exact` (leg 1 / leg 4) | `1 / 0` | `19.006, 19.101` / `19.090, 19.226` / `19.115, 19.270` | `114.048, 114.060` / `125.349, 125.052` / `123.460, 122.912` | `28.624 / 28.610` (mean `28.617`) | `114.514 / 114.214` | `True` |
| `dpas` (leg 2 / leg 3) | `1 / 1` | `19.055, 19.077` / `19.125, 19.147` / `19.252, 19.224` | `114.018, 113.755` / `125.134, 125.076` / `123.249, 123.207` | `28.564 / 28.566` (mean `28.565`) | `114.179 / 114.347` | `True` |

Speedups of `exact` / `dpas` means over `raw` means: plain decode **`2.85–2.88x`**, plain prefill **`6.24–6.79x`**, DF2 LL math decode **`~2.57x`** (`11.121 → 28.617` / `28.565`). `exact` and `dpas` are within `~0.5%` of each other on decode here because end-to-end decode is now dominated by non-IQ or shared buckets (see §6).

`O mode` (`0 → 1 → 0 → 2 → 0`) check: `omode_exact=True` — all `mode0` SHAs match raw/exact (`code f674b5accbd7`, `math 5df2cb69ccca`), and `mode1`/`mode2` SHAs equal `mode0` (`code f674b5accbd7`, decode `19.637` / `19.602 tok/s` vs `mode0` `19.144–19.249 tok/s`).

## 5. Post-Flip Default-Env Smoke on Build 2 (`/tmp/w2ak_postflip_smoke.json`)

Binary `18c2ae4fb5381977d9a4e1825ba3b75b615f216fa09b00e2d8b6e898bce886c5`, **`all_pass=True`**, **`total_new_gpu_faults=0`**:

- **GSQ default environment (no `B70_MUSE_IQ_FAST`/`B70_MUSE_IQ_DPAS` overrides):** banner `iq_permuted=256, luts_bytes=52224, dpas_cfg=on` on all runs.
  - Plain LL decode `tok/s`: `code 21.182`, `math 21.128`, `prose 21.179` (**`21.13–21.18 tok/s`**), with golden SHAs `f674b5accbd7` / `5df2cb69ccca` / `ff7dd172c108`.
  - Rollback `B70_MUSE_IQ_FAST=0`: banner `iq_permuted=0, luts_bytes=0, dpas_cfg=off`, math decode **`6.907 tok/s`**, math SHA `5df2cb69ccca` (unchanged) → **`~3.06x`** default-on speedup over the rollback baseline.
  - DF2 LL `math`: decode **`29.355 tok/s`**, prefill **`116.282 tok/s`**, `parity=True` (`df2_parity=True`), SHA `5df2cb69ccca`.
  - DF2 Balanced `math`: decode **`31.675 tok/s`**, prefill **`148.561 tok/s`**, SHA `5df2cb69ccca`.
- **`UD-Q5_K_XL` golden (`bench_muse_suite.py` golden `gen=256/4/128`, `f16` KV):** `pass=True`, `df2_parity=True`, banner `iq_permuted=0, luts_bytes=0, dpas_cfg=on`, `faults=0`. SHAs: `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`, `P2048_prose 72bbf20b2ce6`, `P4096_prose e3e04cea2f5e` (all exact).
- **`UD-Q4_K_XL` golden (`bench_muse_suite.py` golden `gen=256/4/128`, `f16` KV):** `pass=True`, `df2_parity=True`, banner `iq_permuted=0, luts_bytes=0, dpas_cfg=on`, `faults=0`. SHAs: `code 6c48b26035f1`, `math 99a6573e921d`, `prose 8696824e2324`, `P2048_prose 0f095ae84a0d`, `P4096_prose e3e04cea2f5e` (all exact).

## 6. Next Wave — Wave-2AL Projection Bottleneck Map (Measured `B70_PROF` on Post-2AK Build)

Source: `/tmp/w2ak_gsq_abba_logs/prof_dpas_df2_balanced.stderr.log` (`B70_PROF=1` on `dpas` `DF2 Balanced`, `5` decode steps, `63` tokens, `12.60 tok/step`, wall `405.011 ms/step`, `gpu_span=404.840 ms/step`, `gpu_busy=403.932 ms/step` = `99.8%` of span, `idle_gaps=0.909 ms/step`). In `/tmp/w2ak_gsq_abba.json` the same profile block recorded `decode_tok_s=30.761`, `prefill_tok_s=145.643`.

- **`df2_head` is fixed:** dropped from **`25.9 ms` pre-2AK → `1.522 ms` (`0.38%` of wall)** in DF2 Balanced decode — **`17.0x` lower latency**. (`df2_head` in the non-balanced DF2 LL `B70_PROF` buckets was `2.74–2.78 ms` on exact/dpas vs `29.27 ms` raw.)
- **Remaining decode target projections now own the step:** `down` + `gate_up` + `wo` + `qkv_gate` sum to **`393.020 / 404.840 ms` of `gpu_span` (`97.1%`)**:

| Decode bucket | `ms/step` | `ms/tok` | `% wall` | Effective weight GB/s |
|---|---:|---:|---:|---:|
| `down` | `163.799` | `13.000` | `40.44%` | `16.4` |
| `gate_up` | `157.567` | `12.505` | `38.90%` | `30.6` |
| `wo` | `36.721` | `2.914` | `9.07%` | `16.2` |
| `qkv_gate` | `34.933` | `2.772` | `8.63%` | `31.8` |
| **Subtotal (4 target projections)** | **`393.020`** | **`31.191`** | **`97.04%` of wall / `97.1%` of span** | — |
| Remaining buckets (`df2_draft` `5.221`, `attention` `2.899`, `head` `1.407`, `df2_head` `1.522`, etc.) | `11.991` | — | `<3%` | — |

- **Wave-2AL lever (projection, not yet measured):** extend permuted SLM-LUT / DPAS or `M=16` kernel coverage to the remaining `Q3_K + Q2_K` weights (**`1,587.21 MB`, `16.00%`** of non-embed weight bytes) plus the **4 non-uniform `Q4_K` tensors** (**`61.34 MB`, `0.62%`**) sitting in those 4 decode buckets (`16–32 GB/s` effective bandwidth is far below the ~`300–470 GB/s` cold-DRAM DPAS bandwidth achieved on permuted I-quants).

## 7. Dual Read-Only Audits, Folded Fixes & Tests

- **Codex Astra 6.3 `high`:** `PASS_WITH_FIXES` — **`P0=0, P1=1, P2=5`**.
- **Carbon Pro `a7493543`:** `PASS_WITH_FIXES` — **`P0=0, P1=0, P2=6`**.
- **Disposition:** all `P1` findings and clean `P2` fixes from both audits were folded into `muse_glimmer_loader.hpp`, `muse_glimmer_graph.hpp`, `muse_glimmer_iquant_fast.hpp`, and the tests before final builds and live runs.
- **CPU tests & syntax gates (re-verified on prebuilt binaries at closeout where noted):**
  - `arcane/tests/test_muse_2ak_iq_wiring_cpu.cpp` (new): **`170/170` PASS** under ASan/UBSan — re-run at closeout (`/tmp/test_muse_2ak_iq_wiring_cpu_san` → `test_muse_2ak_iq_wiring_cpu: checks=170 failures=0 -> PASS`).
  - `test_muse_2r_loader_cpu`: **`377/377` PASS** — re-run at closeout (`/tmp/test_muse_2r_loader_cpu` → `CPU_MUSE_2R_LOADER PASS checks=377 failures=0`).
  - Unified syntax gate: **`W2AK_UNIFIED_SYNTAX_PASS`**. `/tmp/w2ak_b/syn.txt` also records `xe_lpg test rc=0`, `xe_lpg header rc=0`, and `layout_vs_reference rc=0`. (For transparency: `bench_final.out` includes an earlier intermediate line `track A muse_tu (bmg) rc=124` from a timed-out standalone syntax probe prior to the final unified syntax pass; `/tmp/w2ak_syn_bmg.log` and `/tmp/w2ak_syn_lpg.log` are the full warning-only logs.)
