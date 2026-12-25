# Muse-1x Wave-1H — `0-ULP` Fused Merge+Gate+Quant (`-52` launches) + `EsimdDf2Attn` XMX (`4.25×` `pos=2048`, cold-start gone!) + `M=32` Microbench (`steve-b70s`)

- **Engine:** `b70_engine` `95e122495eaeebe2b7660698769e0c84af06c465f2916823478cce39cb46deb6` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`, 7/8 TUs reused, strictly `muse_tu.o`).
- **`.ze_info`:** `images=62`, `kernels=5464 (+4)`, `spills=19 (+0)`, `new_or_changed=[]`, `0 B` extra weight or scratch VRAM (`16.19 GiB` DF2 / `14.37 GiB` Plain).
- **Controls:** `B70_MUSE_MERGE_GATE_QUANT=auto|0` (`0-ULP`, default ON), `B70_MUSE_DF2_ATTN_XMX=auto|0` (`!lossless`, default ON).

## Changes (strictly `muse_tu.o`)
1. **`EsimdGqa16MergeGateQuantKernel`** (`muse_glimmer_gqa16_decode.hpp`, `muse_glimmer_graph.hpp`): fuses `GqaSplitKMergeKernel<128>` + `AttnGateQuantKernel` (`0-ULP` `600/600` `memcmp==0`, `32.97 MB` compared), skips writing dead `a.attn`, saves **`52` launches/step** (`572.0 → 519.2`).
2. **`EsimdDf2Attn` + `EsimdDf2Merge`** (`muse_glimmer_df2_fast.hpp`, `muse_glimmer_dflash.hpp`): `H_WG=8` XMX ring-wrap attention reusing `p.pO/p.pM/p.pL` (`0 B` extra VRAM, strictly OFF in Lossless / `tp>1` / `n<2`). Dual-audit hardening added exact FP32 fallbacks in `tail()` for `Q/K > 65504` and `V > 65504`/nonfinite plus `NAN_MASS=true` NaN mass propagation in `EsimdDf2Merge` (`323/323` test kernels `bad=0`).
3. **Standalone `M=32` vs `M=16` microbench** (`test_muse_1x_w1h_gpu.cpp`, NO graph changes yet): gates **Wave-1I (`Wide-DDTree M=32`)**.

## Live Card-0 ABBA (`TOTAL_NEW_GPU_FAULTS=0`)
| Cell | OFF | `merge_only` (`0-ULP`) | ON (`merge + df2_attn`) | Notes |
|---|---|---|---|---|
| Plain LL (`--spec 0`) | — | — | **36.161 tok/s** (`P2048 707.04`) | `3/3` golden oracle |
| DF2 LL (`--spec 3`) | — | — | **58.743 tok/s** (`P2048 647.72`) | `3/3` golden oracle (**ATH**) |
| DF2 Balanced | 131.234 tok/s | **131.884 tok/s** (`+0.50%`) | 131.578 tok/s (**`f100 185.04`**, **`P2048 1901.28`**) | `merge_only` exact `0-ULP` vs OFF & W1G |
| DF2 Speed | 163.762 tok/s | **164.841 tok/s** (`+0.66%`) | **168.511 tok/s** (**`+2.90%`**, **`f100 203.84`**, **`P2048 2788.86`**) | `merge_only` exact `0-ULP` vs OFF & W1G (**+40.7% vs W1A!**) |

- **`B70_PROF=1` highlights:** `launches/step 572.0 → 519.2 (-52.8)`, `attn_gate 0.156 → 0.000 ms`, `attention+merge p2048 1.691 → 1.551 ms`, `df2_attn` cold-start (`code g256`) **`1.845 → 0.131 ms (14.1×!)`**, warmed `pos=2048` `df2_attn` **`0.807 → 0.190 ms (4.25×!, -0.617 ms/step)`**, warmed `pos=2048` `wall` **`37.670 → 36.805 ms/step (-0.865 ms/step)`**. *(Note: single `p2048` run had 12 vs 14 drafter steps — `285.76` vs `252.34` on same SHA `f499f672e1f7` — purely step-count jitter despite faster per-step wall.)*
- **Safety:** `O mode 1→0→2→0` PASS (`feee0474631c`), mid-seq `pos_>0` `@@ERR bad_option` PASS, `17*23=391` PASS, `DMESG_FAULTS=0`.

## Wave-1I Gate: `M=32` vs `M=16` `int8_fast` Cold-DRAM ABBA
| Op | `p256` (`M=16 → M=32` / best KS) | `p32` (`M=16 → M=32` / best KS) |
|---|---|---|
| `qkv_gate` | `37.7 → 42.5 us` (`1.087×` at `ks6`) | `38.3 → 42.4 us` (`1.063×` at `ks6`) |
| `wo` | `31.8 → 35.8 us` (`1.128×`) | `33.0 → 36.3 us` (`1.100×`) |
| `down` | `136.2 → 183.6 us` (`1.206×` at `ks4`) | `137.1 → 188.9 us` (`1.198×` at `ks8`) |
| `head` | `1360.6 → 1799.9 us` (`1.323×`) | `1376.1 → 1670.3 us` (`1.142×` at `ks2`) |
| **`gate_up` (`TeamKernel`)** | **`274.6 → 549.1 us (2.000×!)`** | **`273.2 → 474.9 us (1.738×!)`** |

All 12 `MT=4` and `TeamKernel<..., true>` kernels compiled at `GRF 128, 0 spills`. **Solving `gate_up` `M=32` (streaming `SplitKernel` / `MT=4` / dual-row split instead of `TeamKernel`) unlocks `Wide-DDTree M=32` at only ~`1.15–1.20×` target step cost!**
