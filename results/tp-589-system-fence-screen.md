# Stage 1 Audit & Comparator: Minimize System-Fence Count in Small TP Exchanges (`#589`)

- **Date:** 2026-12-30
- **Issue:** `#589` — Audit exact work-item, work-group, and `memory_scope::system` release/acquire fence counts in Arcane's actual `TP=2/4` exchanges (`../arcane/include/runtime/tp_allreduce.hpp`, `../arcane/include/runtime/tp_p2p_hc_fused.hpp`, `../arcane/include/runtime/tp_row_gather.hpp`), and deliver a strictly default-OFF policy header + dual-mode CPU/SYCL-GPU 6-arm ABBA comparator (`../arcane/include/runtime/tp_small_exchange_policy.hpp`, `../arcane/tests/test_tp_small_exchange_589_gpu.cpp`).
- **Status:** Stage 1 audit & standalone CPU/SYCL-GPU 6-arm ABBA harness complete and verified on CPU (GCC/Clang ASan+UBSan, GCC TSan); ready for live `2×/4× B70` ABBA on TurinD8 before any default flip.

---

## 1. Codebase Audit: Actual System Fences Emitted Today

Inspecting Arcane's three TP exchange headers directly reveals four distinct transport paths:

| Path | Actual Source Location | Work-Group Geometry | System Release Fences / Rank / Collective | System Acquire Fences / Rank / Collective | Notes |
| --- | --- | --- | --- | --- | --- |
| **Host-staged AVX-512 (`B70_TP_P2P=0`)** | `../arcane/include/runtime/tp_allreduce.hpp` (`sum_overwrite_rank_overlap`, `allreduce_sum_bf16_rank`) | CPU pageable D2H → `TPSyncBarrier` → AVX-512F → H2D | `0` GPU system fences | `0` GPU system fences | Pays full PCIe D2H+H2D round-trip + host barrier; used automatically above `65,536` elems in `TPAllReduce`. |
| **P2P FP32 Separate Mailbox** | `../arcane/include/runtime/tp_allreduce.hpp` (`TpP2pGpuBarrier` L1322–1359) | `1` single-task WG (`1` WI) + separate `launch_tp_p2p_reduce` (`WG=256`, `4` elems/WI) | **`2`** (`atomic_fence(release, system)` before **and** after `Slot::store(..., release)`) | `1` | Second release fence is redundant with the pre-fence + release stores; separate launch adds launch latency. |
| **P2P FP32 Inline Barrier** | `../arcane/include/runtime/tp_p2p_hc_fused.hpp` (`TpP2pInlineBarrier` / `TpP2pWithBarrier` L459–513, `count <= 16384`) | `ceil((count/4 + count%4) / 256)` WGs × `256` WIs | **`1`** (first claiming WG only via `own_claim.exchange(seq)`) | **`G`** (every WG executes `atomic_fence(acquire, system)`) | Good release count (`1`), but scales acquire fences linearly with `G`. |
| **P2P BF16 Pack + Mailbox** | `../arcane/include/runtime/tp_allreduce.hpp` (`TpP2pPackBf16GpuBarrier` L1363–1402, L2029), `../arcane/include/runtime/tp_p2p_hc_fused.hpp` (`TpP2pPackBf16InlineBarrier` L518–555, L629), `../arcane/include/runtime/tp_row_gather.hpp` (L345–346, L417–418) | `WG=256`, `4` elems/WI (`1024` elems/WG), `G = clamp(ceil(count/1024), 1, 16)` (`cap=32` in `tp_row_gather.hpp`) | **`G + 2`** (`G + 1` in inline variant!) — **every WG calls `group_barrier(group, memory_scope::system)`!** | `1` | **Primary `#589` hotspot:** `tp_p2p_hc_fused.hpp:515-517` even states *"a work-group fence per thread instead of a system one"*, yet line 536 still calls `sycl::group_barrier(it.get_group(), sycl::memory_scope::system)`! |

---

## 2. Exact Work-Item, Work-Group, and Source-Level System-Release Barrier/Fence Sites (`M = 1..16` vs Bulk Prefill)

Baseline (`256×4`, `BaselinePerWgSystem`) vs proposed `SinglePublisherSystem` (`64×16` / `128×8` / `256×4`, default `single_wg_max_elems = 16,384`, `multi_wg_max_elems = 65,536`, gather cap=`32` matching `tp_row_gather.hpp`, all-reduce cap=`16` matching `tp_allreduce.hpp`). Counts below are **source-level** `group_barrier(..., system)` + `atomic_fence(release, system)` invocations per rank per collective (not assumed 1:1 hardware cache flushes):

| Workload | Hidden `H` | Rows `M` | Elements `N = M·H` | Actual Arcane Path | Baseline WGs × WIs | Baseline Source Sys-Release Sites | `SinglePublisherSystem` WGs × WIs (`64×16`) | `SinglePublisherSystem` Source Sys-Release Sites | Reduction |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | ---: | --- |
| **Qwen4** | `2048` | `1` | `2,048` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `2 × 256` (`512` WIs) | **`4`** (`3` inline) | `1 × 64` (`64` WIs, single-WG) | **`1`** | **`4.0×` (`-75%`)** |
| **Qwen4** | `2048` | `4` | `8,192` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `8 × 256` (`2,048` WIs) | **`10`** (`9` inline) | `1 × 64` (`64` WIs, single-WG) | **`1`** | **`10.0×` (`-90%`)** |
| **Qwen4** | `2048` | `8` | `16,384` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `16 × 256` (`4,096` WIs) | **`18`** (`17` inline) | `1 × 64` (`64` WIs, single-WG) | **`1`** | **`18.0×` (`-94%`)** |
| **Qwen4** | `2048` | `16` | `32,768` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `16 × 256` (`4,096` WIs) | **`18`** (`17` inline) | `16 × 64` (`1,024` WIs, dev-staged) | **`1`** | **`18.0×` (`-94%`)** |
| **Qwen3.8** | `5120` | `1` | `5,120` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `5 × 256` (`1,280` WIs) | **`7`** | `1 × 64` (`64` WIs, single-WG) | **`1`** | **`7.0×` (`-86%`)** |
| **Qwen3.8** | `5120` | `4` | `20,480` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `16 × 256` (`4,096` WIs) | **`18`** | `16 × 64` (`1,024` WIs, dev-staged) | **`1`** | **`18.0×` (`-94%`)** |
| **Qwen3.8** | `5120` | `8` | `40,960` | `TpP2pPackBf16GpuBarrier` (`cap=16`) | `16 × 256` (`4,096` WIs) | **`18`** | `16 × 64` (`1,024` WIs, dev-staged) | **`1`** | **`18.0×` (`-94%`)** |
| **Qwen3.8** | `5120` | `16` | `81,920` | `TPAllReduce` (`>65536` host fallback) | Host barrier (`0` GPU) | `0` (host sync) | Host fallback (`0` GPU) | `0` | N/A (host fallback) |
| **Muse** | `6656` | `1` | `6,656` | `TpRowGather` uncapped (`cap=32`) | `7 × 256` (`1,792` WIs) | **`9`** | `1 × 64` (`64` WIs, single-WG) | **`1`** | **`9.0×` (`-89%`)** |
| **Muse** | `6656` | `4` | `26,624` | `TpRowGather` uncapped (`cap=32`) | `26 × 256` (`6,656` WIs) | **`28`** | `26 × 64` (`1,664` WIs, dev-staged, `cap=32`) | **`1`** | **`28.0×` (`-96%`)** |
| **Muse** | `6656` | `8` | `53,248` | `TpRowGather` uncapped (`cap=32`) | `32 × 256` (`8,192` WIs) | **`34`** | `32 × 64` (`2,048` WIs, dev-staged, `cap=32`) | **`1`** | **`34.0×` (`-97%`)** |
| **Muse** | `6656` | `16` | `106,496` | `TpRowGather` (`>65,536` default cutoff) | `32 × 256` (`8,192` WIs) | **`34`** | **Baseline fallback** (`32 × 64`, `minfence_applied=false` unless `multi_wg_max_elems ≥ 106,496`) | **`34`** (`1` if opt-in extended) | N/A at default `65,536` cutoff |
| **Bulk Prefill** | `5120` | `128..2048` | `655K..10.5M` | `TPAllReduce` (`>65536` host/BCS) | Host / `TPBcsPipe` | `0` GPU (PCIe-bound) | Unchanged (bulk path) | `0` | Amortized over bulk DMA |

Across a full 64-layer decode step (`128` collectives/token) within the `≤ 65,536` cutoff, baseline BF16 P2P exchanges contain **`512`–`4,352` source-level `memory_scope::system` release barrier/fence sites per token**, whereas `SinglePublisherSystem` reduces this to **`128`** (`1` per collective).

---

## 3. Memory-Model Correctness Contract & Mandatory Live Multi-GPU Verification

Neither the single-WG nor multi-WG minimized-fence path may be assumed sound or promoted to default-ON without live multi-rank cross-GPU peer visibility verification on physical `2×/4× B70` hardware:

1. **Small Decode Cutoff (`count <= 16,384` elems = `<= 32 KiB` BF16 / `<= 64 KiB` FP32):**
   - Runs as **exactly `1` work-group** looping with `256×4`, `128×8`, or `64×16`, using `sycl::group_barrier(group, sycl::memory_scope::work_group)`, `0` device-scope arrival atomics, and **`1` `sycl::atomic_fence(release, system)` + release store** by lane 0.
   - **Hardware Gate:** Must still pass the live 2-GPU concurrent peer-consumer visibility test (`test_tp_small_exchange_589_gpu.cpp`, sequence-varying poisoned payloads across both double-buffer phases, NO host-wide wait between publisher and consumer) to confirm Intel NEO/Xe2 L1→PCIe peer visibility.
2. **Medium Payloads (`16,384 < count <= 65,536` elems = `cfg.multi_wg_max_elems`):**
   - Runs `G` work-groups (`cap=16` for `P2pAllReduce*`, `cap=32` for `P2pRowGatherUncapped`), each finishing with `sycl::group_barrier(group, sycl::memory_scope::device)` + `device`-scope `acq_rel` arrival RMW; **only the final arriving group** issues **`1` `sycl::atomic_fence(release, system)` + release store**.
   - Payloads above `cfg.multi_wg_max_elems` (including Muse `M=16 = 106,496` under default `65,536`) strictly fall back to baseline (`minfence_applied = false`).
   - **Hardware Gate:** Must pass live `2×/4× B70` cross-card peer visibility + `test_p2p_gpu_barrier` before enabling default-ON.

---

## 4. Deliverables & Verification

- **Policy Header (default-OFF):** `../arcane/include/runtime/tp_small_exchange_policy.hpp` (`B70_TP_SMALL_EXCHANGE_MIN_FENCE` strictly default-OFF; enforces `multi_wg_max_elems` consistently across `account_exchange` and `plan_chunk_publisher`, matches `tp_row_gather.hpp` `cap=32` vs `tp_allreduce.hpp` `cap=16`, 0-ULP FP32/BF16 pairwise & chunked helpers, non-finite fail-closed validator).
- **Dual-Mode CPU/SYCL-GPU 6-Arm ABBA Comparator:** `../arcane/tests/test_tp_small_exchange_589_gpu.cpp` comparing all 6 arms (`256x4`, `128x8`, `64x16` × `baseline`, `minfence`) in mirrored ABBA order (`0..5, 5..0`) across production shapes (`2,048`, `5,120`, `6,656`, `6,659`, `16,384`, `26,624`, `53,248`, `65,536`, `65,537`, `106,496`) and both `ar16` (`cap=16`) and `gather32` (`cap=32`) kinds.
  - **Strict Comparable Physical GPU Identity Rule:** Multi-GPU peer mode activates **only** when two devices on the same SYCL platform are proven physically distinct via **comparable** identifiers: (1) both expose valid canonical PCI BDFs (`dddd:bb:dd.f`) that differ, **or** (2) both share the **same** non-empty platform/backend and expose valid non-zero canonical UUIDs that differ. Mixed-form comparisons (`bdf:` vs `uuid:`), cross-backend UUID comparisons (e.g., Level Zero vs OpenCL on the same physical card), all-zero UUIDs (`0000...`), and `name=`-only identities are strictly rejected as **unqualified** and fall back to single-device mode with an explicit disclaimer (unit-tested in CPU mode via `test_device_physical_identity_comparator()`).
  - **Host-USM Staging & Watchdog Caveat:** When qualified, GPU mode runs distinct queues over **host-USM cross-GPU staging (`sycl::malloc_host` — explicitly distinct from `tp_allreduce.hpp` L1338–1402 rank-local device mailbox + peer allocation, which Stage 2 must additionally validate via `test_p2p_gpu_barrier`)** with sequence-varying poisoned FP32+BF16 payloads on every iteration & both phases and a concurrent remote peer consumer doing system-scope acquire (NO host-wide wait between publisher and consumer). The consumer spin bound `kMaxSpins = 18,000,000` matches `tp_allreduce.hpp`'s `TpP2pGpuBarrier::poll_limit` spin count constant, **not** an identical wall-time watchdog duration: `18,000,000` host-USM cross-GPU PCIe polls do not equate to the same elapsed wall time as `18,000,000` rank-local device peer-mailbox polls in `tp_allreduce.hpp` because per-iteration poll latency differs between PCIe/host-USM and device-memory/P2P mailboxes.
- **TurinD8 Live B70 ABBA Command:**
  ```bash
  icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fp-model=precise -pthread \
    -Iarcane/include/runtime arcane/tests/test_tp_small_exchange_589_gpu.cpp -o /tmp/test_tp_589_gpu && /tmp/test_tp_589_gpu
  ```
- **Stage 1 Verdict:** **`STAGE 1 GO (PENDING LIVE 2×/4× B70 PEER-VISIBILITY GATE)`** — `4×`–`34×` reduction in source-level per-collective `memory_scope::system` release barrier/fence sites for `≤ 65,536`-element decode payloads, zero-ULP verified across all 6 ABBA arms on CPU (ASan/UBSan/TSan), strictly default-OFF until TurinD8 live multi-GPU peer-visibility ABBA passes and confirms real wall-clock gain.
