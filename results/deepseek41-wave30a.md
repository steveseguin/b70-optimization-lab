# Wave-30A — DeepSeek-V4.1-Flash-1214 Register-Tiled Lossless `Q8_0` / `Q5_K` Prefill (`B70_DSV41_LL_PF_FAST=1`, `0` New `HostCacheKey` Bits)

models: opus=W30A kimi=W30A astra=W30A carbon=W30A

- **Date (UTC):** 2026-12-26
- **models:** `models: opus=W30A kimi=W30A astra=W30A carbon=W30A`
- **Binary SHA-256:** `9316535cdd6e29dfe3e74e0cefc4bcf512017b131901f977c50d2adbaf4121c7` (baseline `bb80167470c884553c18990896b54c8614c0e7f7904b93f96ca504ebb722a83c`)
- **Build / `.ze_info` (linked unified binary):** `images=63`, `kernels=5744`, `spills=6`, `priv=21`, `tb=33`
- **`.ze_info` (standalone kernel test binary):** `sha256=bcb261557e3afa45d4ce6aa4f5933c0ed3646e51f72ebe767b94d0002a379417`, `images=14`, `kernels=14`, `spills=0`, `priv=0`, `tb=0`
- **Syntax (`mla_moe_tu.cpp` `-fsyntax-only`):** `BMG: bmg rc=0 82s warnings=0` · `Xe-LPG: lpg rc=0 58s warnings=0` · `NO_FMA: nofma rc=0 81s warnings=0`
- **Flag:** `B70_DSV41_LL_PF_FAST` default-ON (exact-`"0"` disables; `0` new `HostCacheKey` bits, `0 B` extra VRAM)
- **Gate / Live Parity / Faults:** Card-4 gate **`940/940`** cells, **`1,438,412,800` values, `0` differing bits** (`55` invalid calls rejected, canary intact=`1`); live Lossless `6/6` exact `0-ULP` parity; Balanced `5/5` parity; **`0` WARN**, **`0 B` extra VRAM**, **`0` GPU faults**.
- **Decision:** KEEP `B70_DSV41_LL_PF_FAST=1` default-ON for Lossless prefill — bit-exact vs `M = 1` (`940/940` gate cells, `1,438,412,800` values, `0` differing bits; live LL parity `6/6`), Balanced untouched (`5/5` parity, `ll_pf_fast=0`), `0` `HostCacheKey` bits, `0 B` extra VRAM.
- **Opus Track A summary:** 0 differing bits. Q8_0 at M=512 is 1.19x-1.29x per shape (1.249x over the six shapes of a block); the Q5_K shared expert is 1.62x. The hoped-for 1.35x-1.65x on Q8_0 was not reached.

## Card-4 Cold-DRAM ABBA (`M=17,32,64,128,256,512`, µs baseline → new, speedup)

Device: `Intel(R) Arc(TM) Pro B70 Graphics pci=0000:a3:00.0`. Median of 8 vs 8 with 96 MiB read-only L2 scrub before each launch. All 54 cells have `diff=0` (`diff_nonzero_cells=0`).

| Shape | M=17 | M=32 | M=64 | M=128 | M=256 | M=512 |
|---|---:|---:|---:|---:|---:|---:|
| `q8_wq_b` | 354.1 → 232.3 (1.525×) | 384.5 → 305.8 (1.258×) | 748.7 → 593.7 (1.261×) | 1451.8 → 1166.0 (1.245×) | 2947.3 → 2431.6 (1.212×) | 6118.4 → 5129.8 (1.193×) |
| `q8_wo_b` | 577.1 → 249.7 (2.311×) | 648.0 → 470.0 (1.379×) | 908.7 → 709.2 (1.281×) | 1486.4 → 1193.4 (1.246×) | 2990.5 → 2401.9 (1.245×) | 6194.4 → 4893.4 (1.266×) |
| `q8_sh_down` | 170.5 → 78.4 (2.173×) | 187.6 → 139.0 (1.350×) | 273.2 → 217.1 (1.258×) | 447.2 → 354.2 (1.263×) | 874.1 → 694.3 (1.259×) | 1738.5 → 1377.7 (1.262×) |
| `q8_wq_a` | 132.3 → 96.5 (1.371×) | 147.1 → 97.9 (1.504×) | 160.2 → 156.2 (1.026×) | 383.3 → 274.9 (1.394×) | 556.7 → 443.5 (1.255×) | 942.3 → 732.2 (1.287×) |
| `q8_wo_a` | 284.1 → 242.6 (1.171×) | 295.2 → 243.0 (1.215×) | 610.9 → 473.4 (1.290×) | 1252.4 → 953.1 (1.314×) | 2457.6 → 1917.5 (1.282×) | 4969.1 → 3915.1 (1.269×) |
| `q8_shexp` | 361.2 → 162.1 (2.229×) | 397.6 → 312.2 (1.274×) | 578.2 → 461.2 (1.254×) | 944.8 → 764.6 (1.236×) | 1735.0 → 1369.3 (1.267×) | 3551.6 → 2761.6 (1.286×) |
| `q8_dual_qkv` | 145.0 → 91.4 (1.586×) | 145.6 → 106.1 (1.372×) | 208.6 → 172.2 (1.211×) | 403.2 → 324.3 (1.244×) | 741.9 → 590.5 (1.256×) | 1430.2 → 1134.2 (1.261×) |
| `q5k_shexp` | 256.6 → 284.3 (0.902×) | 365.6 → 323.9 (1.129×) | 643.2 → 487.8 (1.319×) | 1008.1 → 785.8 (1.283×) | 2435.9 → 1425.5 (1.709×) | 4864.8 → 2939.8 (1.655×) |
| `q5k_sh_down` | 107.4 → 135.4 (0.794×) | 155.6 → 152.6 (1.019×) | 287.6 → 219.5 (1.310×) | 569.4 → 357.2 (1.594×) | 1118.1 → 702.3 (1.592×) | 2223.3 → 1426.9 (1.558×) |

## Bit-Exactness Gate, Guards & `.ze_info`

- Gate (`gate2.txt`): **`940/940`** cells passed (`failed=0`), **`1,438,412,800` values** compared against the independent `M = 1` oracle, **`0` differing bits**.
- Guards: **`55`** invalid calls rejected, canaries intact = `1`. Pass marker: `True`.
- Per-family gate cells: `q8_wq_b` 105, `q8_wo_b` 105, `q8_sh_down` 105, `q8_wq_a` 100, `q8_wo_a` 105, `q8_shexp` 105, `q8_dual_qkv` 105, `q5k_shexp` 105, `q5k_sh_down` 105.
- Standalone `.ze_info`: `images=14`, `kernels=14`, `spills=0`, `priv=0`, `tb=0`.
- Linked unified binary `.ze_info`: `images=63`, `kernels=5744`, `spills=6`, `priv=21`, `tb=33`, `new_or_changed=[]`.
- Standalone Wave-30A kernel `.ze_info` per-kernel properties (all `grf=128`, `slm=0`, `spill=0`, `priv=0`, `scratch=0`, `tb=0`):

```text
_ZTSN3b7016dsv41_ll_pf_fast16LlPfFastQ8KernelILi3ENS0_3CfgILi8ELi8ELi16ELi8EEEEE grf=128 simd=1 slm=0 spill=0 priv=0 scratch=0 tb=0
_ZTSN3b7016dsv41_ll_pf_fast16LlPfFastQ8KernelILi2ENS0_3CfgILi8ELi8ELi16ELi16EEEEE grf=128 simd=1 slm=0 spill=0 priv=0 scratch=0 tb=0
_ZTSN3b7016dsv41_ll_pf_fast16LlPfFastQ8KernelILi1ENS0_3CfgILi8ELi8ELi32ELi4EEEEE grf=128 simd=1 slm=0 spill=0 priv=0 scratch=0 tb=0
_ZTSN3b7016dsv41_ll_pf_fast16LlPfFastQ8KernelILi0ENS0_3CfgILi8ELi8ELi32ELi4EEEEE grf=128 simd=1 slm=0 spill=0 priv=0 scratch=0 tb=0
_ZTSN3b7016dsv41_ll_pf_fast16LlPfFastQ5KernelILi2ENS0_3CfgILi16ELi4ELi16ELi8EEEEE grf=128 simd=1 slm=0 spill=0 priv=0 scratch=0 tb=0
_ZTSN3b7016dsv41_ll_pf_fast16LlPfFastQ5KernelILi0ENS0_3CfgILi16ELi4ELi16ELi8EEEEE grf=128 simd=1 slm=0 spill=0 priv=0 scratch=0 tb=0
```

### Confirmed Toolchain Ceilings

- Confirmed toolchain ceiling: icpx/ocloc ignores ESIMD `grf_size<256>` and caps ESIMD kernels at `128` GRFs (re-confirmed in Wave-30A: 256-GRF tiles report `grf=128` in `.ze_info`).
- Confirmed `HostCacheKey` ceiling: `k.moe_top_k` uses all 32 `HostCacheKey` bits (`0..31`). Wave-30A is bit-exact vs `M = 1` and adds `0` `HostCacheKey` bits.

## Dual Audits (`all P1 & production P2 fixes folded`)

- **Gemini 4 Carbon Pro:** **`GO`** (`0 P0 / 0 P1 / 4 P2` — `GO 0/0/4`).
- **Codex Astra 6.3 `high`:** initial `FIX-FIRST` (`0 P0 / 2 P1 / 7 P2` — `0/2/7`), **all P1 & production P2 fixes folded** and re-verified:
  - P1: No-FMA bitwise parity — fast path disabled under B70_NO_FMA and INK_NO_FMA (env_enabled()/selected() false even under Mode::on).
  - P1: strict-aliasing UB in bitwise comparator — replaced uint32_t* float loads with typed float loads + sycl::bit_cast / bit-cast canary fills.
  - Production P2: banner false negatives/positives — ll_pf_fast_effective() now checks max_chunk < 17, !balanced_mode_, row_invariant, !dense_xmx_packed_, lossless_pf_slice_, and lossless_dual_qkv_ with lossless_q8_dual_qkv_.
  - Production P2: standalone Q8-only Q5_K leak — GGML_Q5_K pf_fast_q5k() hooks moved inside #ifndef B70_DSV41_PF_SLICE_Q8_ONLY.
  - Test hardening P2s folded: reduction-sink/alloc checks, strict `strtol` family/reps parsing, dedicated sized `WO_A` negative buffer, and `ooo.wait_and_throw()` (automatic-mode threshold and `B70_DSV41_LL_PF_FAST=0` checks are covered by `test_dsv41_w30a_ll_pf_fast_cpu.py` plus `wire.txt`/`wire_env0.txt`).

## Kernel Configs & Rejected Candidates (`opus_w30a.md`)

Launch configuration (`MT` tokens × `R` weight rows per thread, `WGT` threads per work-group, `BAND` row blocks per band):

| Kernel | Config (`MT × R`, `WGT`, `BAND`) |
|---|---|
| Q8_0 wq_a / wq_b / wo_b / sh_down, wo_a | 8 x 8, 32, 4 |
| Q8_0 shexp (4 gate + 4 up rows) | 8 x 8, 16, 16 |
| Q8_0 dual_qkv (wkv: 4 rows) | 8 x 8, 16, 8 |
| Q5_K shexp, sh_down | 16 x 4, 16, 8 |

Rejected candidates:
- `grf_size<256>`: the compiler ignores it for ESIMD (ze_info reports 128), so MT=32 and 256-GRF tiles were not testable. SPMD at 256 GRF was not tried.
- Q8_0 16 x 8: spills, 0.43x at M=17.
- Q8_0 16 x 4: 1.17-1.25x with spill, 1.10-1.21x without; dual_qkv 0.82-0.90x with spill.
- Q5_K 8 x 6 / 8 x 5 with per-row scale decode: 0.94-1.20x at M>=64.
- Q6_K (optional target): not attempted.

## Live `6× B70 EP=6` Lossless ABBA (`slots=1`, `spec=5`, exact `0-ULP`)

- Parity across all 4 Lossless arms (`off_a → on_b1 → on_b2 → off_a2`): **6/6 exact `0-ULP`** (`{'code': True, 'math': True, 'prose': True, 'P2048': True, 'P4096': True, 'P8192': True}`), banner `ll_pf_fast=0` on off and `ll_pf_fast=1` on on = `True`.

| Metric | `off` (`ll_pf_fast=0`) ABBA | `on` (`ll_pf_fast=1`) ABBA | Delta (`on` vs `off`) |
|---|---:|---:|---:|
| Lossless `canon_mean` (tok/s) | 67.78 | 67.78 | ratio `1.0000` (+0.00%) |
| **Lossless `P2048`** | 337.65 tok/s (`6065.41 ms`) | **366.00 tok/s** (`5595.69 ms`) | **1.0839× (+8.39%, -469.72 ms)** |
| **Lossless `P4096`** | 401.89 tok/s (`10191.96 ms`) | **434.20 tok/s** (`9433.57 ms`) | **1.0804× (+8.04%, -758.39 ms)** |
| **Lossless `P8192`** | 453.86 tok/s (`18049.69 ms`) | **493.25 tok/s** (`16608.22 ms`) | **1.0868× (+8.68%, -1441.47 ms)** |

Per-arm Lossless detail:

| Arm | `ll_pf_fast` banner | `canon_mean` | `P2048` tok/s | `P4096` tok/s | `P8192` tok/s | VRAM | WARNs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `off_a` | 0 | 67.87 | 338.30 | 403.55 | 454.68 | 165.98 GiB | 0 |
| `on_b1` | 1 | 67.79 | 367.12 | 434.42 | 493.82 | 165.98 GiB | 0 |
| `on_b2` | 1 | 67.76 | 364.88 | 433.97 | 492.68 | 165.98 GiB | 0 |
| `off_a2` | 0 | 67.70 | 337.01 | 400.24 | 453.04 | 165.98 GiB | 0 |

## Lossless `BLOCK_PROFILE=1` Deltas (`ll_bprof` off vs on)

- Matched profile pairs: `2` (table shows final matched profile pair; `off_tokens=4103`, `on_tokens=4103`).

| Bucket | `off` (`ll_pf_fast=0`) | `on` (`ll_pf_fast=1`) | Delta (`on - off`) |
|---|---:|---:|---:|
| `wo_ab_s` | 2.269919 s | 1.841105 s | **-428.814 ms** |
| `qkv_proj_s` | 1.557554 s | 1.343639 s | **-213.915 ms** |
| `shexp_s` | 1.118201 s | 0.857157 s | **-261.044 ms** |
| `ep_moe_s` | 3.286588 s | 3.429284 s | **+142.696 ms** |
| `mla_attn_s` | 1.255050 s | 1.268435 s | **+13.385 ms** |

## Balanced Control (`slots=1`, Lossless-only kernel must stay off)

- **Parity: `5/5` exact `0-ULP`** (`{'code': True, 'math': True, 'prose': True, 'P2048': True, 'P4096': True}`).
- **Banner `ll_pf_fast=0` on both Balanced arms:** `True` (`off`=`0`, `on`=`0`).
- **WARNs:** `0` total across all live arms. **VRAM:** `0 B` extra (`ll` off/on unchanged=`True` [165.98 GiB vs 165.98 GiB], `bal` off/on unchanged=`True` [166.21 GiB vs 166.21 GiB]). **GPU faults:** `0`. **`HostCacheKey` bits added:** `0`.

| Balanced Metric | `off` (`ll_pf_fast=0`) | `on` (`ll_pf_fast=1`) |
|---|---:|---:|
| `canon_mean` | 100.44 | 100.34 |
| `P2048` tok/s | 1921.22 | 1922.43 |
| `P4096` tok/s | 2087.63 | 2084.61 |

## Companion Track B Host Contract Test & CI

- `arcane/tests/test_dsv41_w30a_ll_pf_fast_cpu.py` (registered in `.github/workflows/repository-hygiene.yml`): host-only `g++ -std=c++20 -O2 -fsanitize=address,undefined -Werror` checks of `min_m`, `q8_multi_family`, `ranges_ok` (null/alignment/zero/overflow/all-pair overlap), `Swizzle::at` bijection, `ModeScope`/env selection, and `-DB70_NO_FMA` / `-DINK_NO_FMA` / `-DB70_XE_LPG` forced-off builds, plus source contracts for the `#ifndef B70_DSV41_PF_SLICE_Q8_ONLY` `GGML_Q5_K` hooks, `ll_pf_fast_effective()` guards and `ll_pf_fast=%d` banner.
