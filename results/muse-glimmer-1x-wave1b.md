# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-1B: Native Xe2 `s8 × s8` XMX DPAS + Fused `PrefillGateUpSwiglu`

- **Binary:** `b70_engine` `ddc36bc1b28793d5eca74f4b7137e993c3162d4f86f11c1823767176d053ea2e` (`229 MiB`, dual-installed at `arcane/build/b70_engine` & `~/.local/bin/b70_engine`)
- **TU Scope:** Strictly `muse_tu.o` (`arcane/src/models/muse_glimmer_{int8_fast,graph,dflash}.hpp`, `arcane/tests/test_muse_1x_w1b_int8_gpu.cpp`; zero edits to `arcane/include/**` or `deepseek41_*.hpp`)
- **VRAM:** **`0 B` extra VRAM** (`14.31 GiB` plain / `16.09 GiB` w/ DFlash-2; reuses `PackedUniformQ4KTile16x256` & `prefill_packed` scratch)
- **Spills / Faults:** `ZERO_MUSE_SPILLS` (`66/66` new kernels `grf=128`, `0` spills, `0` private, `0` scratch); `images=62`, `kernels=5407 (+66)`; `TOTAL_NEW_GPU_FAULTS=0`
- **Controls:** `B70_MUSE_INT8_DPAS=auto|1|0` (`=0` restores exact Wave-1A BF16/SIMT path), `B70_MUSE_INT8_MODE=auto|p32|p256` (default `auto`: Balanced=`p32`, Speed=`p256`), `B70_MUSE_INT8_MIN_M=2..16` (default `2`), `B70_PROF=1` (opt-in stderr per-section GPU profiler)

## Standalone Card-0 Cold-DRAM ABBA (`GPU_MUSE_W1B PASS checks=7045 failures=0`)
All `110/110` `(shape, M, mode)` cells beat both `BF16-2p` and `BF16-1p` (highlights):
- `project4` (`N=8704, K=6656`): `M=16` `153.1 → 91.1 p32 / 89.6 p256 µs` (`1.68× / 1.71×` vs 2p); `M=64` `323.2 → 160.5 p32` (`2.01×`); `M=256` `871.6 → 301.3 p32 / 286.4 p256` (`2.89× / 3.04×`)
- `wo` (`N=6656, K=4096`): `M=256` `353.0 → 151.1 p32 / 119.6 p256` (`2.34× / 2.95×`)
- `gate_up_swiglu` (fused, `N=19968, K=6656`): `M=2` `437.5 → 306.7 p32` (`1.43×`, `460 GB/s`); `M=16` `360.3 → 303.4 p32` (`1.19×`, `465 GB/s`); `M=128` `1623.9 → 617.0 p32` (`2.63×`); `M=256` `2754.9 → 1119.2 p32 / 827.2 p256` (`2.46× / 3.33×`); `M=512` `5763.2 → 2234.4 p32 / 1459.5 p256` (`2.58× / 3.95×`)
- `down` (`N=6656, K=19968`): `M=32` `709.1 → 188.3 p32 / 184.2 p256` (`3.77× / 3.85×`); `M=256` `1666.0 → 850.6 p32 / 673.7 p256` (`1.96× / 2.47×`)
- `df2_fc` (`N=6656, K=33280`): `M=32` `1213.6 → 291.1 p32 / 282.7 p256` (`4.17× / 4.29×`); `M=256` `2926.2 → 1624.9 p32 / 1192.6 p256` (`1.80× / 2.45×`)

## Live Card-0 ABBA (`--card 0 --ctx 8192 --slots 1 --kv f16 --gen 256`)

| Arm | Mean Dec (`f100`) | Code / Math / Prose (tok/s) | `P2048` (tok/s) | `P4096` (tok/s) | Oracle Match |
|---|---:|---|---:|---:|---|
| Plain Lossless | `32.39` (`32.31`) | `32.13 / 32.55 / 32.48` | `702.48` | `673.91` | **3/3 exact `0-ULP`** |
| DF2 Lossless (`spec=3`) | `55.42` (`58.68`) | `56.68 / 65.18 / 44.41` | `644.43` | `643.40` | **3/3 exact `0-ULP`** |
| DF2 Balanced `=0` (BF16) | `90.64` (`115.50`) | `83.10 / 126.18 / 62.62` | `693.41` | `662.53` | 3/3 |
| **DF2 Balanced `p32` (default)** | **`113.47`** (`151.60`) | **`101.11 / 163.91 / 75.40`** | **`1,457.64` (`2.10×`!)** | **`1,318.17` (`1.99×`!)** | prose exact `8696824e2324` |
| DF2 Balanced `p32` `MIN_M=5` | `110.74` (`150.28`) | `97.29 / 161.82 / 73.09` | `1,456.08` | `1,330.96` | (`MIN_M=2` wins `+2.5%`) |
| DF2 Balanced `p256` | `115.84` (`152.57`) | `107.03 / 163.73 / 76.74` | `1,729.79` (`2.49×`) | `1,546.78` (`2.33×`) | — |
| DF2 Speed `=0` (BF16) | `119.98` (`165.36`) | `113.57 / 174.90 / 71.46` | `889.86` | `842.43` | 3/3 |
| **DF2 Speed `p256` (default)** | **`139.13`** (`165.22`) | **`127.30 / 209.12 / 80.95`** | **`1,724.95` (`1.94×`!)** | **`1,547.41` (`1.84×`!)** | math `P2048 2,003.1`! |
| DF2 Speed `p32` | `136.96` (`174.98`) | `119.82 / 215.44 / 75.62` | `1,456.95` | `1,315.85` | prose exact `8696824e2324` |

- **Live `O mode` round-trip:** `1 (87fe9284f945) → 0 (6c48b26035f1 EXACT) → 2 (197d5f2f3995) → 0 (6c48b26035f1 EXACT)` — **PASS (`faults=0`)**.

## Dual Read-Only Audits (All 5 Findings Folded)
- **Codex Astra 6.3 `high`:** `FIX-FIRST` (`0 P0 / 1 conditional P1 / 2 P2`) — invalidated `s.use.int8` on refused `int8_launch`/`!int8_rows`/`vnni_simt_chunks` fallback, added `&& quality_.bf16x2_dpas` to target `int8_rows()`, replaced `std::atoi` with `std::from_chars` + `--ks` validation in test.
- **Carbon Pro (`ae9852bd`):** `GO` (`0 P0 / 0 P1 / 4 P2`) — also closed `prof.end()` on active-sampling path and guarded `max_k > 0` in `prefill_packed_bytes`.

## Live `B70_PROF=1` Breakdown & Wave-1C Targets
- **`df2_commit` (`P2048`):** `35.61 → 2.13 ms` (Balanced, **`16.7×`!**) / `1.81 ms` (Speed, **`19.7×`!**)
- **Decode (`spd`, `67.98 ms/step`):** `df2_draft = 21.23 ms (31.2%)` (#1!) · `attention = 15.11 ms (22.2%)` (#2!) · `gate_up = 14.18 ms (518 GB/s)` · `down = 7.19 ms (510 GB/s)`
- **`P2048` prefill (`spd`, `147.67 ms/chunk`):** `attention = 43.55 ms (29.5%)` (#1!) · `gate_up = 42.09 ms` · `down = 33.57 ms` · `qkv_gate = 13.87 ms` · `wo = 5.30 ms`
- **Next:** **Wave-1C** (Carbon Pro scout `07184e71` running) — attack `df2_draft` (`21.2 ms`) & `16:1 GQA` `attention` (`15.1 ms` decode / `43.5 ms` prefill)!
