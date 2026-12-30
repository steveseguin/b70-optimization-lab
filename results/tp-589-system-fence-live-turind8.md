# Issue #589 — Live Standalone SYCL GPU ABBA: Small TP Exchange System-Fence Minimization (TurinD8)

- **Wave:** `b70-589-579-turind8` | **Status:** `QUALIFIED_PASS`
- **Upstream commit:** `0b725152` | **Compiler:** `icpx 2026.1.1` + `NEO 26.44 ocloc 26.44.40734.8`
- **`.ze_info` audit (both binaries):** **`0` spills / `0` private / `0` SLM** across all 14 kernel entries in each binary (`grf=128`, `simd=16` for pack/publish/reduce, `simd=32` for upstream peer consume).

## 1. Unmodified Upstream `test_tp_small_exchange_589_gpu.cpp` (`0b725152`)

- **`1× B70` (Card 4, `0000:a3:00.0`):** **`TP_SMALL_EXCHANGE_589 PASS mode=SYCL_GPU checks=7605 failures=0`** (note: upstream times host-USM payload fill + poisoning + launch inside the loop).
- **`2× B70` (Cards `0,1`, `0000:03:00.0, 0000:23:00.0`):** **`FAIL`** — printed `[FAIL] GPU multi-rank peer visibility 0-ULP FP32+BF16 across every seq & phase`, hit `timeout 180` (`exit 124`), and triggered a real CCS engine reset at `11:04:11` (`xe 0000:23:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=2, state=0x289`). Root cause: upstream `Tp589PeerConsumeKernel` spins `18M` times on a `sycl::malloc_host` cross-GPU flag without `peer_access`, exceeding the 5s Xe CCS watchdog. `sycl-ls` confirmed `6/6` B70s healthy afterward.

## 2. Companion Device-Local P2P ABBA (`ext_oneapi_enable_peer_access` + `malloc_device`, `1×/2×/4× B70`)

- **Hardening:** `kPollLimit=2,000,000`, immediate fail-fast, `std::max(2, world)` for `plan_chunk_publisher`.
- **Verdicts:** `world=1`: `P2P_589_MULTICARD PASS world=1 checks=180 failures=0` | `world=2`: `P2P_589_MULTICARD PASS world=2 checks=360 failures=0` | `world=4`: `P2P_589_MULTICARD PASS world=4 checks=720 failures=0` (**`1,260/1,260` `0-ULP` checks, `0` timeouts, `0` new GPU faults**).

### `4× B70` (`0000:03:00.0, 23:00.0, 43:00.0, 83:00.0`) — Mirrored 6-Arm ABBA (`us/exchange`)

| Model | `M` | `count` | `256x4` base | `128x8` base | `64x16` base | `256x4` min | `128x8` min | `64x16` min | Best Base/Min |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen4` | 1 | 2,048 | 40.14 | 37.69 | 37.16 | **24.82** | **27.61** | 33.92 | **1.50×** |
| `Qwen4` | 2 | 4,096 | 29.23 | 27.18 | 27.64 | **24.64** | **23.79** | 23.30 | **1.17×** |
| `Qwen4` | 4 | 8,192 | 23.39 | 24.43 | 23.18 | **23.43** | **23.34** | 23.71 | **0.99×** |
| `Qwen4` | 8 | 16,384 | 23.29 | 23.22 | 23.62 | **24.50** | **27.65** | 36.08 | **0.95×** |
| `Qwen4` | 16 | 32,768 | 31.77 | 30.69 | 30.87 | **32.10** | **27.87** | 28.41 | **1.10×** |
| `Qwen3.8` | 1 | 5,120 | 23.78 | 24.65 | 23.52 | **23.98** | **23.64** | 24.91 | **0.99×** |
| `Qwen3.8` | 2 | 10,240 | 23.85 | 24.29 | 23.29 | **24.26** | **24.39** | 26.56 | **0.96×** |
| `Qwen3.8` | 4 | 20,480 | 24.67 | 24.83 | 25.14 | **23.44** | **23.44** | 23.57 | **1.05×** |
| `Qwen3.8` | 8 | 40,960 | 35.95 | 35.88 | 36.26 | **33.77** | **33.05** | 37.46 | **1.09×** |
| `Qwen3.8` | 16 | 81,920 | 57.52 | 58.41 | 59.53 | **55.06** | **55.95** | 56.66 | **1.04×** |
| `Muse` | 1 | 6,656 | 23.21 | 23.46 | 23.13 | **23.18** | **23.19** | 23.51 | **1.00×** |
| `Muse` | 2 | 13,312 | 23.27 | 23.19 | 24.20 | **23.79** | **24.63** | 31.31 | **0.97×** |
| `Muse` | 4 | 26,624 | 29.27 | 28.47 | 28.77 | **27.20** | **25.48** | 26.19 | **1.12×** |
| `Muse` | 8 | 53,248 | 42.72 | 43.55 | 44.23 | **40.27** | **40.57** | 41.20 | **1.06×** |
| `Muse` | 16 | 106,496 | 69.63 | 71.42 | 74.15 | **67.17** | **68.93** | 71.06 | **1.04×** |

### `2× B70` (`0000:03:00.0, 23:00.0`) — Highlight Rows (`us/exchange`)

| Model | `M` | `count` | `256x4` base | `128x8` base | `64x16` base | `256x4` min | `128x8` min | `64x16` min | Best Base/Min |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen4` | 1 | 2,048 | 26.08 | 25.25 | 26.64 | 23.14 | 26.38 | 32.87 | 1.09× |
| `Qwen4` | 4 | 8,192 | 16.01 | 14.98 | 12.01 | 11.98 | 13.52 | 17.72 | 1.00× |
| `Qwen4` | 8 | 16,384 | 11.97 | 11.93 | 12.05 | 15.50 | 20.39 | 28.80 | 0.77× |
| `Qwen3.8` | 16 | 81,920 | 28.62 | 28.90 | 29.98 | 28.45 | 29.03 | 29.95 | 1.01× |
| `Muse` | 4 | 26,624 | 16.64 | 15.27 | 15.76 | 16.53 | 15.18 | 15.71 | 1.01× |
| `Muse` | 8 | 53,248 | 22.91 | 22.57 | 23.51 | 22.74 | 22.45 | 23.16 | 1.00× |
| `Muse` | 16 | 106,496 | 34.11 | 35.24 | 36.89 | 33.74 | 35.22 | 36.78 | 1.01× |

## Key Silicon Findings & Kernel Accounting

- **Real multi-WG win on `4× B70` (`> 16,384` elements):** `SinglePublisherSystem` with `256x4`/`128x8` beats baseline by **`4–12%`** (`Muse M=4`: `28.47→25.48 us`, `1.12×`; `Qwen4 M=16`: `30.69→27.87 us`, `1.10×`; `Qwen3.8 M=8`: `35.88→33.05 us`, `1.09×`; `Muse M=8`: `42.72→40.27 us`, `1.06×`).
- **Real `single_wg_fast_path` regression (`<= 16,384` elements):** forcing 1 WG regresses **`1.55×–5.7×`** on real B70 hardware (e.g., `Qwen4 M=8 16,384`: `1× 4.43→25.10 us`, `2× 11.93→28.80 us`, `4× 23.22→36.08 us`), worst with `64x16`. **Recommendation:** keep multi-WG launch + `SinglePublisherSystem` with `256x4`/`128x8` rather than forcing 1 WG below `16,384`.
- **Kernel fault accounting:** `dmesg_fault_delta: null` (restricted). `upstream_2x` triggered **1 CCS reset** (`11:04:11`, `0000:23:00.0`). Two unrelated external BCS resets occurred on `0000:03:00.0` at `11:28:40`/`11:29:08` (~3 min before our companion run at `11:31:52`). Companion `1×/2×/4×` B70 P2P caused **`0` new GPU faults**.
