# Muse-1x Wave-1I — `SplitGateUp32Kernel` (`1.93×` vs `TeamKernel`) + Opt-In `Wide-DDTree M=32` (`+7.80%` Balanced ATH, `+5.52%` Speed `f100`) (`steve-b70s`)

- **Engine:** `b70_engine` `9988543d4a919d5e5d7095d077266af5a5a5301c0ac7de092b547cb7f182a2a4` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`, `7/8` TUs reused, strictly `muse_tu.o` + tests).
- **`.ze_info`:** `images=62`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`.
- **Controls:** `B70_MUSE_WIDE_TREE=0` (default **OFF**, `0 B` extra scratch) | `1` (`32`) | `25..32`; `B70_MUSE_DDTREE_CUT=0.02` (default) | `0.01` | `0.005`. Strictly OFF in Lossless, `q8_kv`, `tp>1`, sampling, or non-VNNI.
- **Note:** This is the final Meta `INT4-Q4_K` optimization wave before pivoting the primary Muse-1x benchmark lane to Unsloth `UD-Q5_K_XL` + `dflash-Q4_K_M` (Wave-2A+).

## Changes (strictly `muse_tu.o` + tests)
1. **`SplitGateUp32Kernel<MO, KS>`** (`muse_glimmer_int8_fast.hpp`): `2 * KS` threads/WG (`r = tid/KS`, `part = tid%KS`) sharing Q4_K weight tiles in L1 with disjoint SLM halves and 1 uniform barrier. `0-ULP` vs `SplitKernel<MO, 2, KS, true>` across `54,632,448` values (`p256` & `p32`). `wide_ks` tuned to `ks8` for `gate_up` (`p256`: `280.8 us`, **`1.020×` of `M=16`**, **`1.931×` faster than `TeamKernel`**; `p32` duel winner `ks8`, `1.691×` vs `TeamKernel`). `Config::split_ks(..., M)` returns `0` for `M > 16` so `wide_ks` applies even with `B70_MUSE_INT8_BW_TUNE=1`.
2. **`Wide-DDTree M=32`** (`muse_glimmer_dflash_host.hpp`, `muse_glimmer_tree.hpp`, `muse_glimmer_gqa16_decode.hpp`, `muse_glimmer_graph.hpp`):
   - `kVerifyTreeMaxRows=32`, `uint32_t anc_mask[32]`, `frontier[496]`, 16B `TreePathRows {lo, hi}`, `TreeWideDepth`, `verify_rows()` default-OFF isolation, `parse_wide_tree` leading-zero rejection, null/ring source-extent guard in `launch_compact_muse_kv_path`.
   - **Flat POD `GqaXmxWideArgs` (`see0..see3` + `wsee0..wsee7`, no inheritance, no array):** fixed IGC `tb=True`/`private_space=512`/`spill_fill_space=1088` and cut `EsimdGqa16SplitK<16,1,2,1,true>` latency from `71.0 us` → **`14.7 us` (`4.83×`!)** at `0` spills / `0` private / `tb=False`!
   - `EsimdGqa16MergeGateQuantKernel` extended to `M <= 32` (`full_tiles(M)` covers `25..32`).
   - Updated legacy regression tests `test_muse_w24o_deep_draft_m16_gpu.cpp` & `test_muse_w24j_ddtree_gpu.cpp` for widened contracts.

## Verification & Dual Audits (`TOTAL_NEW_GPU_FAULTS=0`)
- **Dual audits:** Carbon Pro `5ad71dd6` (`0` P0, 2 P1 legacy tests + 3 P2 hardening folded) + Codex Astra 6.3 `high` `task-1912` (`CODEX_RC=0`, `GqaXmxWideArgs` scalarization + P1/P2 fixes folded; noted `8704` `try_project4` width & default-OFF prompt-chunk note for future tuning).
- **Standalone:** `GPU_MUSE_W1I PASS checks=74639 failures=0` (`.ze_info`: `{'kernels': 382, 'bad': 0}`), ASan+UBSan host `54946/54946 PASS`, `MUSE_W24O_HOST_PASS checks=980 sizeof_meta=136 sizeof_path=16`, `MUSE_W24J_HOST_PASS shapes=626 checks=312148`, `tu.sh rc=0 0w`, `lpg.sh rc=0 0e`.
- **`M=32` vs `M=16` attention latency (`WIDE=true`):** `@316` linear `12.9→14.7 us (1.136×)`, tree `13.0→14.7 us (1.133×)`, tree+merge `1.114× (p32) / 1.117× (p256)`; `@2048` linear `26.0→31.6 us (1.217×)`, tree `26.5→32.0 us (1.207×)`, tree+merge `24.8→29.8 us (1.204×)`. `992` normal (`worst 9.71e-05`) + `518` outlier (`worst 5.46e-04`) + ring wrap + merge + path all `0-ULP`.
- **Safety:** `O mode 1→0→2→0` lossless (`sha256=c5ecf595b3f0...`, `61.593 tok/s`), mid-seq `pos_>0` `O mode 1` rejected (`@@ERR bad_option`), `17*23=391` wide Bal (`139.43 tok/s`) & Spd (`167.75 tok/s`) identical tokens, `DMESG` fault lines unchanged (`2→2`).

## Live Card-0 Sweep (`kv=f16`, `--draft $DRF`, `faults=0`)
| Mode | Config | `code` (`f100`) | `math` (`f100`) | `prose` (`f100`) | **Mean Decode** | **vs `w0`** | `f100` mean | VRAM |
|---|---|---|---|---|---|---|---|---|
| Plain LL | `w0` | `36.19` | `36.13` | `36.16` | **`36.157`** (`3/3` oracle) | W1H parity | `36.35` | `14.37 GiB` |
| DF2 LL | `w0` (`spec=3`) | `60.87` | `68.63` | `46.85` | **`58.781`** (`3/3` oracle, **ATH**) | W1H parity | `62.89` | `16.19 GiB` |
| DF2 Balanced | `w0` | `126.78` (`163.35`) | `191.89` (`286.18`) | `75.96` (`105.21`) | `131.543` | baseline | `184.91` | `16.19 GiB` |
| DF2 Balanced | `w32 cut=0.02` | `140.45` (`158.68`) | `185.13` (`299.76`) | `84.21` (`122.95`) | `136.596` | `+3.84%` | `193.79` (`+4.80%`) | `16.20 GiB` |
| DF2 Balanced | **`w32 cut=0.01`** | `136.21` (`156.64`) | **`204.90`** (`294.32`) | `84.31` (`121.21`) | **`141.803`** (**ATH**) | **`+7.80%`** | `190.72` (`+3.14%`) | `16.20 GiB` |
| DF2 Balanced | `w32 cut=0.005` | `136.90` (`154.42`) | `203.02` (`293.55`) | **`84.57`** (`120.69`) | `141.494` | `+7.56%` | `189.55` (`+2.51%`) | `16.20 GiB` |
| DF2 Balanced | `w28 cut=0.01` | `134.31` (`156.88`) | `184.34` (`294.93`) | **`87.55`** (`122.27`) | `135.401` | `+2.93%` | `191.36` | `16.20 GiB` |
| DF2 Speed | `w0` | `164.74` (`180.78`) | `246.92` (`319.31`) | `93.89` (`111.40`) | `168.514` | baseline | `203.83` | `16.19 GiB` |
| DF2 Speed | `w32 cut=0.02` | **`167.52`** (`178.10`) | `243.17` (`323.10`) | **`94.98`** (`133.63`) | `168.557` | `+0.03%` | `211.61` (`+3.82%`) | `16.20 GiB` |
| DF2 Speed | **`w32 cut=0.01`** | `166.59` (`177.97`) | `245.33` (**`333.68`**) | `94.91` (`133.58`) | **`168.943`** (**ATH**) | **`+0.25%`** | **`215.08` (`+5.52%`)** | `16.20 GiB` |
| DF2 Speed | `w32 cut=0.005` | `166.67` (`178.09`) | `244.84` (`333.08`) | `94.89` (`133.54`) | `168.796` | `+0.17%` | `214.90` (`+5.43%`) | `16.20 GiB` |
| DF2 Speed | `w28 cut=0.01` | `154.10` (`179.73`) | `230.92` (`336.49`) | `83.11` (`128.48`) | `156.044` | `-7.40%` | `214.90` | `16.20 GiB` |

- **`B70_PROF=1` (`math` 256-tok, `df2_spd`, `sha=7ceca87da58d`):** `w0` (`30` steps, `8.50 tok/step`, `35.504 ms/step`, `520.0 lnch/stp`, `f100=283.19`) vs `w32 cut=0.01` (**`28` steps**, **`9.11 tok/step [+7.18%]`**, `tree_branch_hits 6→10`, `38.447 ms/step`, `529.2 lnch/stp`, **`f100=298.55 [+5.42%]`**). Remaining wide-tree headroom: `down +0.848 ms`, `qkv_gate (8704) +0.454 ms`, `head (p256) +0.411 ms`, `attention +0.463 ms`, `wo +0.187 ms`.
