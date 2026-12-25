# Wave-29B — DeepSeek-V4.1-Flash-1214 `0-ULP` Batched Wide `mirror_source20` (`96 → 3` Waits) + Fused `WideDirectH64Kernel` Ring Write

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `3e64d334fe2166e1327e1ad028cc6e3bb7560710841f96549769f34f8a41cd76` (`228 MiB`, baseline W29A `7c36e325d2d1`)
- **Build:** 1-TU (`mla_moe_tu.o` only, `7/8` reused), `images=62`, `kernels=5341 (+3)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 78s`, `XELPG rc=0 58s` (`0` warnings each)
- **Flags:** `B70_DSV41_MIRROR_WIDE_FAST=1` (`0-ULP`, Lossless-safe), `B70_DSV41_MLA_FUSE_RING=1` (`0-ULP`, Balanced/Speed `M=17..32`), `B70_DSV41_Q8P_WK_V2=0` (inert: `kWkV2=false`, `HostCacheKey` bit `18` stays `0`).
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity (`4/4` Lossless + `6/6` Balanced)**, `0` WARN across all runs, `C=20` coherence `20/20 OK`, `TOTAL_NEW_GPU_FAULTS=0`.

## Levers

1. **Batched wide `mirror_source20` (`B70_DSV41_MIRROR_WIDE_FAST=1`, `0-ULP`):** Replaces the per-slot `mirror_source20` loop (`96` serialized synchronous cross-card `memcpy + wait_and_throw()` calls/step at `M=32`) with owner `PackSource20WideKernel` into idle `rk3.attn`, **one** `mirror_source20` exchange (`3` waits), and async mirror `ScatterSource20WideKernel`. Card-4 (`std::memcpy` UB-free fix): `51/51 memcmp`, **`M=32` `478.6 → 23.4 µs` (`20.46×` even same-card)**.
2. **`Q8_0_P` `M=17..32` `SplitKernel` `WK` sweep (`kWkV2=false`):** Kept Wave-29A splits because no candidate cleared `>= 1.03×` across all `M=17..32` (`wo_b WK=5/6/8`: `0.925–0.998×`; `wqb_rope WK=2`: `0.940–0.967×`; `dual_qkv WK=16`: `0.962–0.970×`; `dual_qkv WK=10`: `1.019–1.024×` at `17..24` and `1.035×` at `28/32`, `0.4–0.7 µs/layer`). `HostCacheKey` bit `18` stays free.
3. **Fused `WriteRingFromKvKernel` inside `WideDirectH64Kernel<true>` (`B70_DSV41_MLA_FUSE_RING=1`, `0-ULP`):** Threads `0..7` store `FP16(kv)` into `ring[pos % 128]` right after the existing post-loop `es::barrier()` (`0` extra barriers, `rings_disjoint` verified), eliminating `40` launches/step at `M=17..32`. Card-4: `497/497 memcmp`, `1.008–1.014×` (`-0.8 to -1.3 µs/layer`).

## Audits & Fixes Folded

- **Carbon Pro `1c969800`:** **`GO`** (`0 P0 / 0 P1 / 4 P2`).
- **Codex Astra 6.3 `high` (`ASTRA_W29B_RC=0`, `359s`):** **`FIX-FIRST`** (`0 P0 / 2 P1 / 5 P2`, Lever 2 & Lever 3 `GO`). Folded:
  - **P1:** Replaced `sycl::vec<uint32_t, 4>*` pointer cast on `sycl::half*` with `alignas(16) unsigned char buf[16]` + `std::memcpy` in `deepseek41_commit_fast.hpp` (re-verified on Card 4: `51/51 memcmp`, `M=32: 478.6 → 23.4 µs`, `20.46×`).
  - **P1:** Added `if (!ep6_fast_ && epn_comm_ && src.n && epn_comm_->p2p_edge_count() < epn_comm_->edge_count()) devs[b.owner].q.wait_and_throw();` in `deepseek41_graph.hpp` to eliminate the EP-N staged readback hazard under NEO 26.44 (zero cost on all-P2P EP-6).
  - **P2:** Added explicit `<cstddef>/<cstdint>/<stdexcept>/<exception>/<cstring>` includes across `deepseek41_commit_fast.hpp` and `test_w29b_*.cpp`, and sequential `q.wait()` after each H2D copy in `test_w29b_dsv41_mla_fuse_ring_gpu.cpp`.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W29B=0 | W29B=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` (`hc_qkv_i8_fuse=0`, `mla_fuse_ring=0` in LL) |
| Balanced parity (`code/math/prose/P2048/P4096/P8192`) | — | `6/6` exact | `0-ULP` |
| `canon_mean` (Balanced ABBA) | `92.31` | **`92.52`** | `+0.22%` |
| `P2048` (Balanced ABBA) | `1,759.25` | **`1,760.16`** | `+0.05%` |
| `P4096` (Balanced ABBA) | `1,914.24` | **`1,914.77`** | `+0.03%` (peak `1,917.51` on `on_b1`) |
| `P8192` (Balanced ABBA) | `2,207.57` | **`2,208.06`** | `+0.02%` (peak `2,209.14` on `on_b1`) |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29b_s32_off` vs `w29b_s32_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 29.886` | `4096 / 29.891` | `137.1 / 137.0` | `212.5 / 209.4` | `1566.0 / 1559.5` | `32.1 / 32.1` | `46.4/48.1 / `**`46.1/47.8`** |
| `independent` | 32 | `8192 / 49.363` | **`8192 / 49.104`** | `165.9 / `**`166.8 (+0.54% ATH)** | `270.3 / `**`276.0 (+2.11% ATH)** | `1559.8 / `**`1564.2`** | `38.9 / `**`39.1 (ATH)** | `48.8/198.2 / `**`48.2/197.5`** |
| `shared_prefix` | 16 | `4096 / 15.432` | **`4096 / 15.369`** | `265.4 / `**`266.5 (+0.41% ATH)** | `282.3 / `**`283.8 (+0.53% ATH)** | `6701.4 / `**`6712.2`** | `62.2 / `**`62.5 (ATH)** | `46.1/47.4 / `**`46.0/47.3`** |
| `shared_prefix` | 32 | `7942 / 18.871` | **`8039 / 18.732`** | `420.9 / `**`429.1 (+1.95% ATH)** | `441.3 / `**`449.8 (+1.93% ATH)** | `6770.3 / `**`6771.6 (ATH)** | `101.8 / `**`102.5 (+0.69% ATH)** | `48.3/184.4 / `**`47.7/183.8`** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29A (`17,050` tok) | W29B (`17,026` tok) | Delta |
|---|---:|---:|---:|
| **`select_topk_s`** | `0.579599 s` | **`0.422224 s`** | **`-157.4 ms (-27.2%, 1.37×)`** |
| **`mla_attn_s`** | `2.225702 s` | **`2.200558 s`** | **`-25.1 ms (-1.13%)`** |
| `ep_moe_s` | `10.110496 s` | **`10.060087 s`** | `-50.4 ms` |
| `shexp_s` | `2.061778 s` | **`2.040907 s`** | `-20.9 ms` |
| `wall_s` (`bprof`) | `20.3786 s` | **`20.1865 s`** | **`-192.1 ms`** |
| `Out / Steady / RPM / ITL p50` | `393.4 / 411.2 / 94.2 / 53.3 ms` | **`396.0 / 413.8 / 95.1 / 52.6 ms`** | **`+0.64%` / `+0.63%` / `+0.9` / `-0.7 ms`** |
