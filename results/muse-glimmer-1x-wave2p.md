# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2P Receipt

models: opus=q8kv-s8-dpas kimi=k3.2-flash(harness+runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31)
- **Title:** Goldilocks Hybrid `Q8_0` KV `s8×s8` / `s8×u8` XMX DPAS + D8-VNNI Attention (`B70_MUSE_Q8_KV_S8_DPAS=1`, default ON for `--kv q8_0` Balanced/Speed)
- **Base HEAD:** `ae309d2803` (Wave-2O pushed cleanly over Wave-30D `478e2a8007`)
- **Final binary:** `6ad6ee13ee5f5e19f8dad5a16b018db71a251967663ab4e5d08f169b2394dcfd` (`244M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`)
- **Build:** `6/8` TUs reused; `mla_moe_tu.o` recompiled from upstream Wave-30D rebase + `muse_tu.o`; `SYN_EXPLICIT_LPG_OK`.
- **Scope (`muse_tu.o` ONLY):** zero edits to `arcane/include/**`, `deepseek41_*.hpp`, or `mla_moe_tu.o` source. New standalone test: `arcane/tests/test_muse_2p_q8_kv_s8_dpas_gpu.cpp` (compiles its own test TU).

## Architecture — Goldilocks Hybrid (3 Measured Iterations)

1. **Iteration 1 — 16-bit Q/P, 3,200 B/thread SLM:** `0` spills, `relL2=5e-5`, but halved occupancy and `1.9–2.4x` slower than `f16`.
2. **Iteration 2 — pure-8-bit Q/P, zero-SLM:** FA2 `4468 us` (`1.953x` vs Wave-2K) even with `2.1–2.4 KB` spills, but 24 big-scale/big-sm-scale failures at `relL2` `3.3–9.6%`.
3. **Iteration 3 — Goldilocks Hybrid (shipped):**
   - **Q staging:** 15-bit `(high, low)` Q in **exact `2,048 B/thread` SLM** → 100% of 64-thread Xe-core occupancy on BMG-G31's `128 KiB` SLM (FA2 `H_WG=8` → `16 KiB/WG`; GQA16 `H_WG=16` → `32 KiB/WG`).
   - **P in registers:** 8-bit `uint8` `|scale|*P` in registers (`0` SLM for S/P, `1x` `s8×u8` V DPAS, 1-row-at-a-time V quant), with rare `negative != 0u` `step *= -2.0f` fixup preserving strict `0-ULP` poison invariance on finite negative V scales.
   - **Zero spills:** `#pragma unroll 1` + static branch indexing eliminating all IGC `lsc_load_2d` hoisting spills; cooperative `lsc_prefetch_2d` in both FA2 and GQA16.

## Env Knob & Defaults

| Flag | Default | Isolation / Behavior |
|---|---|---|
| `B70_MUSE_Q8_KV_S8_DPAS` | `1` (default ON for `--kv q8_0` Balanced/Speed) | `=0` restores Wave-2K cleanly. **Triple-locked OFF** in `--mode lossless` and `--kv f16` default. |

## Spill & Audit Gates

- **Standalone GPU test** `arcane/tests/test_muse_2p_q8_kv_s8_dpas_gpu.cpp` (`B70_MUSE_KQ_NO_EXACT=1`):
  - `audit.py {'kernels': 412, 'bad': 0}`
  - `GPU_MUSE_2P_Q8KV PASS checks=1632 failures=0`
  - All **24 big-scale/big-sm-scale checks PASS** under `kRelCap=2e-2`.
  - All **6 poison patterns** (`+Inf`, `-Inf`, `NaN`, `60000`, `-0.5`, `-60000`) **`0-ULP` `memcmp==0`**.
  - `SYN_EXPLICIT_LPG_OK`.
- **Full binary** `arcane_zeinfo.py --baseline bc84fc00…`:
  - `images=62`, `kernels=5787 (+7)`, `spills=19 (+0)`, `private=19 (+0)`, `tb=44 (+0)`, `new_or_changed=[]`
  - raw `audit.py` on `b70_engine`: `{'kernels': 641 (+3), 'bad': 0}`.

## Dual Read-Only Audits & Promotion Caveat

- **Carbon Pro (`d3756a2b`):** `VERDICT: PASS (P0=0 / P1=0 / P2=2 / P3=6)`.
- **Codex Astra 6.3 `high` (`task-6365`):** `VERDICT: FIX-FIRST (P0=0 / P1=2 / P2=3 / P3=1)` — cleared **1,523,742** simulated GQA mask combinations, integer/DPAS/`kMagic`/negative-scale math, Lossless isolation, and launch geometry.
- **Both P1s folded strictly inside `muse_tu.o`:**
  1. `if (k0 > max_k) return 0;` in `q8s8::scales()` + branchless `safe_k0 = k0 > max_k ? 0u : size_t(k0)` in `q8kv::scales()` (avoided the `512/1536 B` Wave-2K spill from an early-return branch).
  2. `[[unlikely]]` `bad_sum` (`top=+Inf, sum=1.0f, acc=qNaN`) in `EsimdGqa16SplitKQ8S8` so `GqaSplitKMergeKernel<128>` and both `merge_two_heads` variants propagate visible NaN scores cleanly.
- **Owner review note (promotion caveat):** `uint8` P reduction is **lossy** next to Wave-2K FP16 P (`relL2 ~4.6–4.8e-3` vs Wave-2K's `~4e-4` on normal inputs). It ships **default ON only in `--kv q8_0` Balanced/Speed**, isolated from the `--kv f16` default and `--mode lossless`.

## Standalone Cold-DRAM ABBA vs Wave-2K Q8 (128 MiB flush, 5 rounds, 0 spills)

| Kernel / Shape | Wave-2K Q8 (`us`) | Wave-2P (`us`) | Speedup vs W2K | FP16 (`us`) | vs FP16 |
|---|---:|---:|---:|---:|---:|
| `FA2 M=512 pos=16384` | `8676.24` | `4359.60` | `1.990x` | `3366.52` | `1.295x` |
| `FA2 M=512 pos=65536` | `33682.60` | `17288.98` | `1.948x` | `13276.20` | `1.302x` |
| `GQA16 M=1 pos=4096 s=22` | `110.80` | `73.68` (min `58.97`) | `1.504x` | — | — |
| `GQA16 M=1 pos=16384 s=32` | `233.79` | `125.15` | `1.868x` | — | — |
| `GQA16 M=16 pos=4096 s=22` | `94.84` | `63.30` | `1.498x` | — | — |
| `GQA16 M=16 pos=16384 s=31` | `284.52` | `168.83` (min `149.24`) | `1.685x` | — | — |
| `GQA16 M=16 pos=32768 s=31` | `550.36` | `295.74` | `1.861x` | — | — |
| `GQA16 M=32 pos=16384 s=15` | `541.96` | `289.48` | `1.872x` | — | — |

## Live Card-0 Verification (`/tmp/wave2p_live.json`)

- **Verdict:** `WAVE2P_LIVE_ALL_PASS` — `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.

### `hyb_64k_p16k` `P16384` (`ctx=65536`, `--mode speed`, `B70_MUSE_HYBRID_KV=1`)

| Arm | Prefill (`tok/s`) | Prefill (`ms`) | `pf_attn` (`ms`) | `dec_attn` (`ms`) | `wall` (`ms/step`) | Decode (`tok/s`) | `tok/step` | SHA12 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `S8_DPAS=0` (`q8_0`) | `1679.4` (`1679.396`) | `9755.9` (`9755.89`) | `79.08` (`79.075`) | `5.67` (`5.673`) | `53.22` (`53.223`) | `93.353` | `5.25` | `614a4dd350db` |
| `S8_DPAS=1` (`q8_0`) | **`1851.3` (`1851.279`)** | **`8850.1` (`8850.1`)** | **`44.60` (`44.596`)** | **`3.46` (`3.46`)** | **`50.64` (`50.641`)** | `78.348` | `4.20` | `da6ccdc960d7` |
| FP16 KV (`f16`) | `1883.4` (`1883.437`) | `8699.0` (`8698.99`) | `40.16` (`40.156`) | `3.06` (`3.055`) | `49.37` (`49.368`) | `86.045` | `4.5` | `bb105f9acf2e` |

- **Headline prefill:** `S8_DPAS=0 → 1` lifts prefill **`1679.4 → 1851.3 tok/s`** (**`+10.24%` / `-906 ms`**, exact `-905.79 ms`), `pf_attn` **`79.08 → 44.60 ms` (`1.773x`)**, `dec_attn` **`5.67 → 3.46 ms` (`1.639x`)**, `wall` **`53.22 → 50.64 ms` (`-2.58 ms`)** — reaching **98.3% of FP16 KV** prefill (`1883.4 tok/s`, `8699.0 ms`).
- **Lossy-mode trade-off note (honest record):** in this `--mode speed` `q8_0` arm, output SHA changed (`614a4dd350db` → `da6ccdc960d7`) and speculative acceptance `tok/step` moved `5.25 → 4.20`, so batch-64 decode tok/s moved `93.353 → 78.348 tok/s` even as decode attention latency itself improved `5.673 → 3.46 ms` (`1.639x`).

### `all_q8_8k` (`ctx=8192`, `--mode speed`, `--kv q8_0`)

- **`P2048` prefill:** **`1911.6 → 2036.8 tok/s` (`+6.55%`)** (`1911.643 → 2036.757`, `1071.33 → 1005.52 ms`); `pf_attn` **`37.60 → 17.41 ms` (`2.160x`)** (`37.6 → 17.415 ms`); `dec_attn` **`4.32 → 3.16 ms` (`1.367x`)** (`4.317 → 3.161 ms`).
- **Decode mean (`code/math/prose`):** **`108.37 → 108.76 tok/s`** (`108.373 → 108.756`):
  - `code`: `98.477 → 93.195 tok/s` (SHA12 `5e3a178343ce` → `7d2bb08af427`)
  - `math`: `169.449 → 170.214 tok/s` (SHA12 `6e2c398b7abd` → `137ea453dd44`)
  - `prose`: `57.193 → 62.86 tok/s` (SHA12 `95ab5aba92f3` → `45696c80816d`)

### Regression & Safety (Lossless / `f16` default paths triple-locked OFF)

- **`plain_ll` 4/4 Lossless `0-ULP`:** `code/math/prose` decode `22.473 / 22.463 / 22.455 tok/s` (mean `22.464`; SHAs `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0`); `P2048_prose` prefill **`801.2 tok/s`** (`801.205`) with exact SHA **`72bbf20b2ce6`** (`sha_ok` all true).
- **`df2_ll_s3` 3/3 Lossless `0-ULP`:** `code/math/prose` decode `48.633 / 57.435 / 37.912 tok/s` (mean `47.993`; SHAs `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0`).
- **`df2_bal` (`f16`):** mean decode **`114.30 tok/s`** (`114.3`; `code 97.621 / math 185.573 / prose 59.707`).
- **Safety:** `O mode` ×5 all **`14e42e803951`**, `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`), `total_new_gpu_faults=0`.

### Token-Match Sanity (`--kv q8_0 --mode speed`, 96 tokens, `S8_DPAS=0` vs `=1`)

- `math (17*23+19)`: **`96/96` exact match**.
- `fa (FlashAttention)`: **`55/96` common prefix**.

## Next (Wave-2Q via Carbon Pro Scout `fd52db7d`)

- **Rank #1 — `B70_MUSE_WIDE_ADAPT` adaptive `M=16/M=32` DDTree width:** oracle **`115.68 tok/s`** (**`+5.5%`** vs `m16`), **`+0` kernels**, **`0` spills**. Also resolved the `0.889 ms` sampled `pick -> df2_commit` gap: `prof.end()` stopped before `sample_*_1rank()`.
- **Rank #2 — `ExactTeamKernel` Lossless `0-ULP` prefill:** `UNITS=2/16` idle threads, `4x` `hdr/qh` reloads, `2x` `a.P` loads → expected **`+10–25%` on `P2048/P4096`**.
