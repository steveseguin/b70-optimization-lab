# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AL Receipt

- models: opus=claude-opus-5-6(track-a-k23,iq4xs-oracle) kimi=k3.2-flash(track-b-wiring,receipts) astra=gpt-6.3-astra(xhigh-audit,re-audit) carbon=pro(scout,audit)
- playbook: updated(playbook/ANTI-PATTERNS.md)

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0 at `0000:43:00.0`, `32 GiB` GDDR6)
- **Scope:** strictly **`muse_tu.o`** — **8 code/test files** in wave scope: modified `arcane/src/models/muse_glimmer_iquant_fast.hpp` (`+241/-13`), `arcane/src/models/muse_glimmer_graph.hpp` (`+97/-11`), `arcane/src/models/muse_glimmer_loader.hpp` (`+48/-14`), `arcane/tests/test_muse_2aj_iquant_gpu.cpp` (`+385/-10`), new `arcane/src/models/muse_glimmer_k23_fast.hpp` (`652` lines), new `arcane/tests/test_muse_2al_k23_gpu.cpp` (`627` lines), new `arcane/tests/test_muse_2al_k23_wiring_cpu.cpp` (`305` lines), plus carried Wave-2AK `arcane/tests/test_muse_2ak_iq_wiring_cpu.cpp` (unchanged in this wave, re-verified `170/170` PASS). Tracked diff of the 4 modified files vs HEAD `ba3bcb8512`: `4 files changed, 771 insertions(+), 48 deletions(-)`. Plus **4 doc files** (`results/muse-glimmer-1x-wave2al.{json,md}`, `CURRENT.md`, `playbook/ANTI-PATTERNS.md`). Base HEAD `ba3bcb8512cb81a80903e0766da955f803a448f9` on `main` (Wave-2AK commit). All Wave-2AL code/test changes remain **uncommitted** in the working tree: closeout ran **no** `build.sh`, `icpx`, `ocloc`, `b70_engine`, `git commit`, or `git push`.
- **Binaries:**
  - **Build 1 (pre-flip defaults `false`, runtime env `0/1`):** sha256 `e9bcc073292a0c47b705d8f5128de0fee2605cd6105dd3b9cb1c0fd3164c9f83`. `.ze_info` (`/tmp/w2al_zeinfo1.json`) vs Wave-2AK Build 2 (`18c2ae4f…`, `6100` kernels): `images=64`, `kernels=6115` (`+15`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`**.
  - **Build 2 (default-on flip, strictly 1-TU `muse_tu.o`, `7/8` TUs reused):** sha256 `b40c7362c2724dd7dfee173b95be39e7a44fe24cca2de1ab2cbd780971470f65`, dual-installed to `arcane/build/b70_engine` and `~/.local/bin/b70_engine`. `.ze_info` vs Build 1 (`/tmp/w2al_zeinfo2.json`): `images=64`, `kernels=6115` (`+0`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`**.
- **Structured results:** [muse-glimmer-1x-wave2al.json](muse-glimmer-1x-wave2al.json). Playbook merge: [ANTI-PATTERNS.md](../playbook/ANTI-PATTERNS.md). Previous wave: [Wave-2AK](muse-glimmer-1x-wave2ak.md). Raw host-local evidence (not Git-tracked): `/tmp/w2al_gsq_abba.json`, `/tmp/w2al_gsq_abba_logs/`, `/tmp/w2al_postflip_smoke.json`, `/tmp/w2al_zeinfo{1,2}.json`, and `/tmp/w2al_k23/` (`elf_k23_final.txt`, `elf_iq_final.txt`, `p1_elf.txt`, `gpu_k23_final.log`, `p1_exact.log`, `p1x_3.log`, `raw_check.log`, `p1_dpas.log`, `p1_perm.log`, `sidecar.log`, prebuilt CPU test binaries).

## 1. Decision Summary (Headline Outcomes)

All live numbers below use **full 16-bit `f16` KV** (`--kv f16`). The unchanged target model verified every emitted token (`df2_parity=True` on all LL/DF2 runs that report parity; Q5/Q4 golden suites `df2_parity=True`).

| Lever | Gate result | Disposition |
|---|---|---|
| **Q3_K + Q2_K permuted fast path** (`muse_glimmer_k23_fast.hpp` + graph/loader wiring) | Live GSQ-RCO-IQ3_XXS `kv=f16` ABBA `raw → exact → dpas → dpas → exact → raw` on Build 1: Plain LL decode `~19.12 → 29.62–30.66 tok/s` (best math `30.658`), DF2 LL math decode **`28.27 → 117.17 tok/s`** (`~4.14x`, prefill `113.70 → 216.02 tok/s`). **`100%` golden SHA match** on `code`/`math`/`prose` across all arms (`raw_exact_parity=True`, `raw_dpas_parity=True`, `lossless_dpas_isolation=True`, `golden_sha_match=True`, `df2_parity=True`, `plain_det=True`), `10/10` checks `True`, `all_pass=True`, `new_gpu_faults=0` | **Wired and default-on** in Build 2 (`B70_MUSE_K23_FAST=1`, `B70_MUSE_K23_DPAS=1`, `=0` rollbacks verified live). **`0 B` LUTs**, SLM `≤ 16,384 B`, `grf=128` |
| **IQ4_XS P1 exactness & dispatch closure** (`muse_glimmer_iquant_fast.hpp` + `graph.hpp` `M%8==1` / `DEC_FAST=0` fixes) | Counterexamples `x[0,4,5]` (GEMV) and `x[0,1,2]` (prefill) `= 1, 2^-24, -1` fixed via **explicit vISA `mul`** (`0x1p-24` preserved vs contracted `0x0p+0`). Final `1,922,400` values **`diffs=0`** vs real production `launch_gemm_typed<IQ4_XS,8>` and `launch_gemm (M%8!=1)`. Post-flip `B70_IQ4XS_DEC_FAST=0` parity `ok=True` (`33.917 tok/s`, SHA `5df2cb69ccca`) | **Closed.** Targeted final Astra 6.3 `high` re-audit: **`VERDICT PASS` (Residual P1 CLOSED, New P0=0 P1=0 P2=0)** |
| Default-on flip (`B70_MUSE_K23_FAST`, `B70_MUSE_K23_DPAS`: `false → true`) on Build 2 (`b40c7362…`) | Post-flip default-env GSQ smoke: banners `iq_permuted=256, luts_bytes=52224, dpas_cfg=on` and `k23_permuted=53, dpas_cfg=on`. Plain LL `34.038 / 34.976 / 35.068 tok/s` vs `B70_MUSE_K23_FAST=0` rollback `21.127 tok/s` (**`~1.66x`**) and vs Wave-2AG `6.68 tok/s` (**`~5.25x`**). DF2 LL math `123.129 tok/s` (`df2_parity=True`); DF2 Bal steady g128 code/math/prose `134.07 / 210.25 / 103.03 tok/s`. `UD-Q5_K_XL` and `UD-Q4_K_XL` goldens (`gen=256/4/128`) both `pass=True`. `all_pass=True`, `total_new_gpu_faults=0` | **Shipped default `true`** in Build 2 |

### Precision and Quality Labels (No Cheating)

- **KV cache:** full **`f16`** on all GSQ-RCO and Q5/Q4 runs in this wave. No FP8/compressed KV is used or claimed.
- **Exact FP32 path (`B70_MUSE_K23_DPAS=0`, and `B70_MUSE_IQ_DPAS=0` for I-quants):** bit-exact `0-ULP` against its matching kernel oracle: K23 `18,083,328` values (`9,041,664` per type) `diffs=0` (`exact vs FP64 relL2 ≤ 8.56e-7`); IQ4_XS `18,036,736` standalone values plus `8,329,520` prefill and `8,329,520` GEMV values and `1,922,400` production `launch_gemm` values all `diffs=0`. Unpermuted K23 `exact` also matched live golden SHAs 100%.
- **DPAS path (`B70_MUSE_K23_DPAS=1` default):** weights are exact; activations are rounded to FP16 (clamped to `±65504`) for INT8 DPAS — **not `0-ULP`** vs scalar FP32 (`relL2 ≤ 0.000306` vs FP64 on K23, `all_vs_exact ≤ 0.000306`; IQ4_XS DPAS `relL2 ≤ 0.000328`). On the live GSQ-RCO-IQ3_XXS greedy suite (`code`/`math`/`prose`, `n=64`, `ctx=8192`, `kv=f16`), `raw`, `exact`, and `dpas` arms all produced **byte-identical golden SHAs** (`f674b5accbd7` / `5df2cb69ccca` / `ff7dd172c108`) and passed `df2_parity=True`.

## 2. Code Changes (`muse_tu.o` Only)

- **`arcane/src/models/muse_glimmer_k23_fast.hpp` (new, `652` lines):**
  - Bijective 16-row tiles (`N%16==0`, `K%256==0`): **Q3_K `110 B` (`55` halfwords / `440` dwords)** and **Q2_K `84 B` (`42` halfwords / `336` dwords)**, using `bfn` bitfield merges to avoid 16-bit move chains.
  - **`0 B` global LUTs**, SLM **`≤ 16,384 B`**, `grf=128`, **12 production kernels** across exact FP32 GEMV/prefill and DPAS entry points (`launch_exact_fp32`, `launch_fast_dpas`).
  - Env flags `B70_MUSE_K23_FAST` and `B70_MUSE_K23_DPAS` flipped default `false → true` in Build 2 with `=0` rollbacks.
  - Explicit **`16 B` `y` alignment check** (`es::block_store<float, 16>` without an alignment property assumes a `16 B` OWORD boundary, not 4B), **`try/catch ScratchGuard`**, and **`NO_FMA` guard** (compile-time `can_dispatch == false` under `NO_FMA`).
- **`arcane/src/models/muse_glimmer_iquant_fast.hpp` (cumulative Wave-2AJ P1 closure):**
  - Added `Iq4xsExactGemvKernel<1/4/8>` and `Iq4xsExactPrefillKernel<4/8/16>` matching the exact rounding trees of production `launch_gemm_typed<IQ4_XS,8>` and GEMV `MrKernel` (`match_iq4xs_gemv=false` defaulted parameter selects the oracle).
  - **Explicit vISA `mul`:** `asm("mul (M1, 16) %0 %1 %2" : "=rw"(r.data_ref()) : "rw"(a.data()), "rw"(b.data()));` — in vISA on VC, `-ffp-contract=off` still allows the compiler to contract a product and sum into `mad`, which turns a subnormal `2^-24` residual into `0` when added to `1` then `-1`.
  - Added `B70_XE_LPG` stub, `16 B` `y` alignment check (plus `y+1` unaligned refusal test), `try/catch ScratchGuard`, and `NO_FMA` guard.
- **`arcane/src/models/muse_glimmer_loader.hpp`:**
  - Extracted private `upload_banded_permuted` shared by `upload_iq_permuted` and `upload_k23_permuted` with `bhw`/`map` bounds and size-overflow guards. CPU band permute happens during load into existing double-buffered pinned staging with async DMA: **`0 B` extra weight VRAM**.
- **`arcane/src/models/muse_glimmer_graph.hpp`:**
  - Wired `k23_permuted` (`53` tensors on GSQ-RCO-IQ3_XXS), `0 B` LUTs, fail-closed `project()`, pure `k23_permute_eligible` / `k23_use_dpas`, 4-arg `assistant_head_hook_needed`, `same_layout` / `repack_kq` symmetry, `NO_FMA` guard.
  - **IQ4_XS `M%8==1` trailing-row split** and dropped `iq4xs_dec_fast()` guard so `DEC_FAST=0` matches raw `launch_gemm` dispatch exactly.
  - Honest banner: `[Muse] K23 permuted: k23_permuted=%zu, dpas_cfg=%s…` (`53`/`0`, `on`/`off`), alongside the existing IQ banner.

## 3. Kernel & Exactness Gates (Card 0, Prebuilt Binaries on Disk)

### Q3_K / Q2_K (`test_muse_2al_k23_gpu.cpp`)

- **ELF audit (`/tmp/w2al_k23/elf_k23_final.txt`):** `K23_ELF kernels=24 spills=0 priv=0 tb=0 bad=0` (`grf=128`).
- **GPU gate (`/tmp/w2al_k23/gpu_k23_final.log`):** **`checks=4648 failures=0 PASS`**.
  - **Exact FP32 `0-ULP`:** Q3_K **`9,041,664` values `diffs=0`** (reference `165,618` denormals; `scalar_model=27,744 diffs=0`) and Q2_K **`9,041,664` values `diffs=0`** (`225,470` denormals; `scalar_model=27,744 diffs=0`) — **`18,083,328` total values `diffs=0`**.
  - **Special scales / non-finite / rounding:** Q3_K `276,480` single weights → `224 Inf`, `22,736 NaN`, `19,462 zero`, `wrong=0`; Q2_K `204,800` single weights → `432 Inf`, `42,128 NaN`, `4,330 zero`, `13,080` Q2_K weights that round (per log), `wrong=0`.
  - **Signed zero:** `61` constructed `-0.0f` sums → `wrong=0` on both Q3_K and Q2_K.
  - **DPAS accuracy:** `relL2 ≤ 0.000306` vs FP64 (`all_vs_exact ≤ 0.000306`; `exact` vs FP64 `relL2 ≤ 8.56e-07`) across `N×K` from `16×256` to `19968×6656` and `6656×19968`.
- **Cold-DRAM kernel bandwidth (`19968×6656` and `6656×19968`, GB/s of weights counted once, median ABBA ×3):**

| Type / `N×K` | `M` | Legacy `GemvMRKernel` | `exact` | `dpas` | `exact/Gemv` | `dpas/Gemv` |
|---|---:|---:|---:|---:|---:|---:|
| `Q3_K 19968×6656` | `1` | `72.88` | `426.3` | `427.9` | `5.8x` | `5.9x` |
| `Q3_K 19968×6656` | `8` | `53.15` | `239.0` | `440.4` | `4.5x` | `8.3x` |
| `Q3_K 19968×6656` | `16` | `23.34` | `138.9` | `374.7` | `6.0x` | `16.1x` |
| `Q3_K 6656×19968` | `16` | `18.19` | `95.4` | `393.2` | `5.2x` | `21.6x` |
| `Q2_K 19968×6656` | `1` | `78.21` | `373.1` | `374.0` | `4.8x` | `4.8x` |
| `Q2_K 19968×6656` | `16` | `22.13` | `114.6` | `294.8` | `5.2x` | `13.3x` |
| `Q2_K 6656×19968` | `16` | `16.96` | `86.7` | `306.0` | `5.1x` | `18.0x` |

Note: wide `M` prefill efficiency drops steeply above `M=32` (e.g. `Q3_K` `M=512` DPAS `15.4 GB/s`, `M=188` `40.9 GB/s` on `BANDS` splitting) — directly motivating Wave-2AM `BANDS=1`, `MT=32/64` DPAS prefill tiles.

### IQ4_XS P1 Closure (`test_muse_2aj_iquant_gpu.cpp`)

- **Test additions:** `RefGemvIq4xsMrKernel` + `RefGemmIq4xs8Kernel` + exact CPU models + counterexamples `x[0,4,5]` / `x[0,1,2]` + `y+1` unaligned store refusal.
- **Final ELF (`/tmp/w2al_k23/p1_elf.txt`, `10:36`):** **`kernels 137 bad 0`** (`grf=128`, `spill=0`, `priv=0`, `ptmb=False`). (The earlier `10:24` `/tmp/w2al_k23/elf_iq_final.txt` snapshot recorded `136` kernels `bad=0` before the final P1 test instantiations.)
- **Final exact run (`/tmp/w2al_k23/p1x_3.log`, `10:36`):** **`checks=3259 failures=0 PASS`** (the `10:31` `/tmp/w2al_k23/p1_exact.log` snapshot recorded `checks=3254` before the last 5 checks).
  - Main IQ4_XS exact: `18,036,736` values `diffs=0`, `scalar_model=39,424 diffs=0`, `-0.0f` `61 → 0` not `+0.0f`, nonfinite scale `inf=64, nan=0, bad=0`.
  - Prefill `8,329,520` values **`diffs=0`** (`scalar_model=12,424 diffs=0`); counterexample `M=2, x[0,1,2]=1, 2^-24, -1`: exact kernel yields **`0x1p-24`**, contracted `mad` mode and `GemmKernel` yield `0x0p+0` (`7,093,934` values differ between exact modes).
  - GEMV `8,329,520` values **`diffs=0`** (`scalar_model=12,424 diffs=0`); counterexample `M=2, x[0,4,5]=1, 2^-24, -1`: **`0x1p-24`** vs `0x0p+0`.
  - `launch_fast_dpas M=1 against GemmKernel: values=21,632 diffs=0`.
- **Production `launch_gemm` parity (`/tmp/w2al_k23/raw_check.log`):** `launch_gemm_typed<IQ4_XS,8>: values=1,922,400 diffs=0; launch_gemm (M%8!=1) diffs=0; mode2 raw +0:2848 raw -0:0` — proving production raw dispatch parity (and `+0` normalization on raw mode2) including the `M%8==1` tail path.
- **Other `10:36` subgates:** permutation `checks=76 PASS` (`p1_perm.log`); IQ4_XS DPAS `checks=376 PASS` with `relL2 ≤ 0.000328` (`p1_dpas.log`); sibling 8-type exact sweeps pass (`p1x_*.log`).

### CPU Wiring, Loader & Syntax Gates

- `test_muse_2al_k23_wiring_cpu.cpp` (new): real `k23fast` env/shape/permute/unpermute and exhaustive truth tables — **`681/681` PASS** under both `-O2` and ASan/UBSan+LSan (`/tmp/w2al_k23/test_2al_wiring`, `test_2al_wiring_san`).
- `test_muse_2ak_iq_wiring_cpu`: **`170/170` PASS** (`/tmp/w2al_k23/test_2ak_wiring`). `test_muse_2r_loader_cpu`: **`377/377` PASS** (`/tmp/w2al_k23/test_2r_loader`).
- Unified BMG + `XE_LPG` syntax OK (`sidecar.log`: `NO_FMA` `can_dispatch` static_asserts verified, `B70_XE_LPG` `-DWANT=false` OK, `2aj LPG` OK, host-only `B70_XE_LPG` GPU test skips GPU sections cleanly with `checks=30 failures=0 PASS`).

## 4. Live GSQ-RCO-IQ3_XXS ABBA on Build 1 (`/tmp/w2al_gsq_abba.json`)

Measured on pre-flip binary `e9bcc073…` via runtime env (`raw`: `B70_MUSE_K23_FAST=0, B70_MUSE_K23_DPAS=0`; `exact`: `1, 0`; `dpas`: `1, 1`; **`B70_MUSE_IQ_FAST=1, B70_MUSE_IQ_DPAS=1` fixed across all arms** so the ABBA isolates the K23 wave on top of Wave-2AK's I-quant default). Order `raw → exact → dpas → dpas → exact → raw`, fresh server per leg, `--kv f16`, `ctx=8192`, `gen=64`. Script exited cleanly with **`all_pass=True`**, **`10/10` checks `True`**, **`new_gpu_faults=0`**, `journal_fault_lines=[]`.

Every leg's banner matched expectations (`banner_ok=True` on `6/6` legs, including `df2_banner`):

| Arm (legs) | `K23_FAST` / `K23_DPAS` | Exact banner (`k23_permuted`, `dpas_cfg`) | Plain decode `tok/s` (`code` / `math` / `prose`) | Plain prefill `tok/s` (`code` / `math` / `prose`) | DF2 LL `math` decode `tok/s` | DF2 LL `math` prefill `tok/s` |
|---|---|---|---|---|---:|---:|
| `raw` (0, 5) | `0 / 0` | `k23_permuted=0, dpas_cfg=off` | `19.087, 19.064` / `19.120, 19.139` / `19.121, 19.201` | `114.352, 113.886` / `125.097, 124.156` / `123.330, 122.201` | `28.273 / 28.226` | `113.697 / 113.231` |
| `exact` (1, 4) | `1 / 0` | `k23_permuted=53, dpas_cfg=off` | `29.640, 29.621` / `30.593, 30.593` / `30.538, 30.387` | `216.945, 215.760` / `228.797, 228.300` / `223.248, 222.294` | `117.171 / 116.641` | `215.839 / 215.410` |
| `dpas` (2, 3) | `1 / 1` | `k23_permuted=53, dpas_cfg=on` | `29.629, 29.650` / `30.658, 30.616` / `30.537, 30.478` | `214.744, 217.736` / `229.044, 228.594` / `222.646, 222.571` | `116.207 / 117.023` | `215.873 / 216.022` |

- Golden SHAs `code=f674b5accbd7`, `math=5df2cb69ccca`, `prose=ff7dd172c108` matched on **all 6 legs** (`raw_exact_parity=True`, `raw_dpas_parity=True`, `lossless_dpas_isolation=True`, `golden_sha_match=True`, `df2_parity=True`).
- **Headline gains vs `raw` (pre-2AL Wave-2AK state):** Plain LL decode `19.12 → 30.66 tok/s` (math max; `1.60x`), plain prefill `~113.7–125.1 → ~215.8–229.0 tok/s` (`~1.8x`), **DF2 LL math decode `28.27 → 117.17 tok/s` (`4.14x`)**, DF2 LL math prefill `113.70 → 216.02 tok/s` (`1.90x`).
- `O mode` sequence `[0, 1, 0, 2, 0]`: `omode_exact=True` (`mode0` SHAs match raw/golden; `mode1`/`mode2` code SHAs equal `f674b5accbd7`; decode `29.59–31.36 tok/s`).

### `B70_PROF` Projection Profile on Build 1 (`prof_dpas_df2_balanced.stderr.log`, `prof_dpas_df2_speed.stderr.log`)

Target projection decode times collapsed vs Wave-2AK's `B70_PROF` (`down` `163.8 → 8.887 ms`, `gate_up` `157.6 → 15.250 ms`, `wo` `36.7 → 2.252 ms`, `qkv_gate` `34.9 → 6.256 ms` ms/step):

| Metric (DF2 Balanced `B70_PROF=1`) | Wave-2AL value |
|---|---|
| Decode throughput / prefill throughput | **`195.098 tok/s`** decode / **`522.367 tok/s`** prefill (`DF2 Speed`: `195.229` / `523.157`) |
| Wall / `gpu_span` / `gpu_busy` per decode step | `59.992 ms/step` (`4.761 ms/tok`) / `59.943 ms` / **`43.680 ms` (`72.9%` of span)** |
| Idle gaps | **`16.263 ms/step`** total (`span - busy`), of which **`qkv_gate → qkv_gate` is `15.599 ms/step`** (`15.575 ms` on Speed; mean `~15.58 ms`) |
| Top decode buckets (`ms/step`, GB/s) | `gate_up` `15.250` (`316.1 GB/s`), `down` `8.887` (`301.4 GB/s`), `qkv_gate` `6.256` (`177.7 GB/s`), `df2_draft` `5.231`, `attention` `2.941`, `wo` `2.252` (`264.1 GB/s`), `df2_head` `1.499`, `head` `1.444` |
| Prefill buckets (`ms/step` on the `204`-token step) | `gate_up` `170.113`, `down` `87.094`, `qkv_gate` `41.549`, `wo` `18.976` (prefill `gpu_busy=327.701 / gpu_span=383.991 ms`, `85.3%`) |

## 5. Post-Flip Default-Env Smoke on Build 2 (`/tmp/w2al_postflip_smoke.json`)

Binary `b40c7362c2724dd7dfee173b95be39e7a44fe24cca2de1ab2cbd780971470f65`, **`all_pass=True`**, **`total_new_gpu_faults=0`**:

- **GSQ default environment (no K23/IQ env overrides):** banners `iq_permuted=256, luts_bytes=52224, dpas_cfg=on` and `k23_permuted=53, dpas_cfg=on`.
  - **Plain LL decode `tok/s`:** `code 34.038`, `math 34.976`, `prose 35.068` (SHAs `f674b5accbd7` / `5df2cb69ccca` / `ff7dd172c108`, exact). That is **`~1.66x`** over the `B70_MUSE_K23_FAST=0` rollback (`21.127 tok/s`) and **`~5.25x`** over Wave-2AG's `6.68 tok/s` (`35.07 / 6.68`).
  - **DF2 LL `math`:** decode **`123.129 tok/s`**, prefill **`217.825 tok/s`**, `parity=True` (`df2_parity=True`), SHA `5df2cb69ccca`.
  - **DF2 Balanced steady `g128`:** decode `code 134.067`, `math 210.253`, `prose 103.031 tok/s`; prefill `code 628.952`, `math 599.771`, `prose 590.048 tok/s` (`590–629 tok/s`), `stderr_faults=0`.
  - **DF2 Speed steady `g128`:** decode `code 137.038`, `math 210.759`, `prose 102.978 tok/s`; prefill `code 624.294`, `math 598.539`, `prose 592.690 tok/s` (`592.69–624.29 tok/s`), `stderr_faults=0`.
  - **Rollback `B70_MUSE_K23_FAST=0`:** `k23_permuted=0, dpas_cfg=off`, math decode **`21.127 tok/s`**, SHA `5df2cb69ccca`, `ok=True`.
  - **IQ4_XS `B70_IQ4XS_DEC_FAST=0`:** math decode **`33.917 tok/s`**, SHA `5df2cb69ccca`, `ok=True`.
- **`UD-Q5_K_XL` golden (`bench_muse_suite.py` golden `gen=256/4/128`):** `pass=True`, `df2_parity=True`, `iq_permuted=0, luts_bytes=0, k23_permuted=0` (`dpas_cfg=on` config flags, inactive for non-IQ/K23 tensors), `faults=0`. SHAs `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0` / `72bbf20b2ce6` / `e3e04cea2f5e` all exact.
- **`UD-Q4_K_XL` golden (`gen=256/4/128`):** `pass=True`, `df2_parity=True`, `iq_permuted=0, luts_bytes=0, k23_permuted=0`, `faults=0`. SHAs `6c48b26035f1` / `99a6573e921d` / `8696824e2324` / `0f095ae84a0d` / `e3e04cea2f5e` all exact.

## 6. Dual Read-Only Audits & Disposition

- **Carbon Pro (`888c9458`):** **`PASS_WITH_FIXES`** (`P0=0, P1=2, P2=4`).
- **Codex Astra 6.3 `xhigh` (cumulative Wave-2AJ..2AL):** initial **`BLOCK`** (`P0=0, P1=2, P2=6`) → re-audit 1 closed **`7/9`** items, leaving residual **IQ4_XS prefill exactness** and **`DEC_FAST=0` production dispatch parity** P1s → after folding the `Iq4xsExactPrefillKernel` / vISA `mul` / `M%8==1` split and dropping the `iq4xs_dec_fast()` guard with real `launch_gemm` verification, **final targeted Astra 6.3 `high` re-audit: `VERDICT PASS` (Residual P1 CLOSED, New `P0=0, P1=0, P2=0`)**.
- **Contract clarification:** generic 8-type I-quant `PLUS_ZERO=true` canonicalization is an **intentional Wave-2AJ/2AK oracle contract**, not an audit defect.

## 7. Next Wave — Wave-2AM (Scout `f10bac74`)

1. **Grid-SLM reuse:** reclaim SLM residency to go from `4–7/8` to `8/8` work-groups per Xe-core with **`0` extra kernels**.
2. **DPAS prefill tiles (`BANDS=1`, `MT=32/64`):** address prefill buckets still spending `gate_up 170.113 ms` / `down 87.094 ms` / `qkv_gate 41.549 ms` per `204`-token prefill chunk and wide-`M` DPAS bandwidth drop above `M=32`.
3. **4 non-uniform `Q4_K` tensors on GSQ:** extend coverage to the remaining non-uniform `Q4_K` weights (`61.34 MB`).
4. **`GQA16 Q8 H_WG=8` / `kRoles=8`:** attention decode tuning on the residual non-GEMM buckets.
5. **`qkv_gate → qkv_gate` idle gap:** `15.58 ms/step` (`15.599` Balanced, `15.575` Speed) of the `16.263 ms/step` decode idle gap sits between `qkv_gate` events — a dominant non-GEMM target for keeping `gpu_busy` (`43.68 ms`) closer to `wall` (`59.99 ms`).
