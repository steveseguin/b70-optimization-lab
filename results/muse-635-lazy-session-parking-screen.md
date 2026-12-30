# Issue #635 — Lazy Incremental Muse Session Parking (Stage 1 CPU Oracle & Screen)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 stdlib host oracle, zero SYCL)  
**Scope:** Stage 1 default-OFF CPU oracle & analytical D2H-savings screen for lazy Muse session parking (patterned after upstream `xe-serve #435 lineage_parking.hpp`): leave parked sessions' global full-attention KV rows and mirrored `8192`-row SWA rings resident in VRAM (**0 bytes D2H** on park; **0 bytes H2D** on un-overwritten fast resume), issuing bounded incremental delta D2H spills ONLY for global KV pages (and SWA ring slot) actually overwritten by another active request.  
**Oracle header:** [`arcane/include/runtime/lazy_session_parking.hpp`](../arcane/include/runtime/lazy_session_parking.hpp) (`B70_LAZY_SESSION_PARKING=0` default-OFF; core coordinator reads zero env vars).  
**Test harness:** [`arcane/tests/test_lazy_session_parking_635_cpu.cpp`](../arcane/tests/test_lazy_session_parking_635_cpu.cpp) (`54/54 PASS` under GCC ASan+UBSan, Clang ASan+UBSan with `detect_leaks=1`, and GCC TSan with `setarch -R`).

---

## 1. Exact Muse-1.5-30B KV & Mirrored `8192`-Row SWA Ring Accounting

| Geometry Parameter | Exact Value (FP16, TP2) | Notes |
| :--- | ---: | :--- |
| Total / Global / SWA layers | `52` = `13` global + `39` SWA | Every 4th layer is global full-attention |
| SWA window / `cap` / mirrored ring rows | `W = 2048`, `cap = 4096`, **`8192` rows** | Dual-half mirrored ring `[0, 4096)` + `[4096, 8192)` |
| FP16 K+V bytes / tok / layer | `1,024 B` agg (`512 B/rank` TP2) | `n_kv_heads = 2`, `head_dim = 128` |
| **Mirrored `8192`-row SWA ring bytes** | **`312.0 MiB` agg (`156.0 MiB/rank` TP2)** | `39 × 8192 × 1024 = 327,155,712 B` (preserved atomically across both halves) |
| Global full-attention KV (`256`-tok page) | `3.25 MiB` agg (`1.625 MiB/rank` TP2) | `13 × 256 × 1024 = 3,407,872 B` incremental D2H granularity |
| Global full-attention KV (`8K / 32K / 128K`) | `104.0 / 416.0 / 1,664.0 MiB` agg | `52.0 / 208.0 / 832.0 MiB/rank` TP2 |

---

## 2. Day-1 Memory-Safety & Concurrency Invariants Verified (`54/54` ASan/UBSan/TSan)

1. **Pre-allocated `std::list` rollback/quarantine nodes:** `ensure_spare_nodes_locked()` pre-allocates quarantine nodes BEFORE DMA/reclaim; failure quarantine splices in `O(1)` with `0` heap allocations.
2. **Copy callbacks before state mutation (lock-free DMA):** `ParkingCallbacks` are copied under `mu_` and executed OUTSIDE `mu_` before committing any mutating residency transition; concurrent `resume_session` and `close_session` fail closed if any page/SWA slot is `DmaInFlight`, and `Resuming` state prevents concurrent reclaim/resume races.
3. **Quarantine nonzero partial DMA/BCS fences BEFORE overwrite or free:** Any nonzero `DmaResult::status` or callback exception transitions the physical VRAM page/SWA slot to `Quarantined` (blocking any active request from overwriting it!), retains the host spill buffer, and charges BOTH `pending_failed_free_host_bytes` and `pending_failed_free_vram_bytes` until `drain_quarantine()` confirms fence completion.
4. **Hard host budget accounting including pending failed frees & in-flight reservations:** `total_charged_host_bytes = live_host_spill_bytes + pending_failed_free_host_bytes + reserved_inflight_host_bytes <= host_budget_bytes`. Failed `free_host` keeps charging `pending_failed_free_host_bytes` until a later retry succeeds.
5. **Monotonic `session_incarnation` & `lease_seq` ABA guards:** Stale active, parked, closed, or reused-`session_id` handles are rejected fail-closed (`stale_handle_rejections` tracked).
6. **Explicit dual-half SWA ring preservation:** Both `[0, 4096)` and `[4096, 8192)` halves are verified (`dual_half_mirror_verified()`) before park, reclaim, and resume.
7. **4-thread TSan concurrency stress:** `4` threads × `15` concurrent `create -> park -> reclaim -> resume -> close` cycles (`60/60` completed, `0` leaks, `0` double-frees, `0` data races under GCC TSan).

---

## 3. Stage 1 Analytical Screen: Eager Full-Snapshot vs Lazy Incremental Parking

Comparison of aggregate D2H traffic and modeled PCIe D2H time (`24.0 GB/s` aggregate across TP2 = `2 × 12.0 GB/s`) for one parked Muse-1.5-30B FP16 session across overwrite ratios (`0%`, `25%`, `50%`, `100%` of global KV pages overwritten by competing requests; SWA ring spilled whenever `overwrite > 0%`):

| Context Length | Global KV Overwritten | SWA Ring Spilled (`312 MiB` agg) | Eager Full-Snapshot D2H (`MiB` / `ms`) | Lazy Incremental D2H (`MiB` / `ms`) | D2H Bytes Saved |
| ---: | ---: | :---: | ---: | ---: | ---: |
| `8,192` | `0%` | no | `416.0 MiB` (`18.2 ms`) | **`0.0 MiB`** (`0.0 ms`) | **`100.0%`** |
| `8,192` | `25%` | yes | `416.0 MiB` (`18.2 ms`) | `338.0 MiB` (`14.8 ms`) | `18.8%` |
| `8,192` | `50%` | yes | `416.0 MiB` (`18.2 ms`) | `364.0 MiB` (`15.9 ms`) | `12.5%` |
| `8,192` | `100%` | yes | `416.0 MiB` (`18.2 ms`) | `416.0 MiB` (`18.2 ms`) | `0.0%` |
| `32,768` | `0%` | no | `728.0 MiB` (`31.8 ms`) | **`0.0 MiB`** (`0.0 ms`) | **`100.0%`** |
| `32,768` | `25%` | yes | `728.0 MiB` (`31.8 ms`) | **`416.0 MiB`** (`18.2 ms`) | **`42.9%`** |
| `32,768` | `50%` | yes | `728.0 MiB` (`31.8 ms`) | `520.0 MiB` (`22.7 ms`) | `28.6%` |
| `32,768` | `100%` | yes | `728.0 MiB` (`31.8 ms`) | `728.0 MiB` (`31.8 ms`) | `0.0%` |
| `131,072` | `0%` | no | `1,976.0 MiB` (`86.3 ms`) | **`0.0 MiB`** (`0.0 ms`) | **`100.0%`** |
| `131,072` | `25%` | yes | `1,976.0 MiB` (`86.3 ms`) | **`728.0 MiB`** (`31.8 ms`) | **`63.2%`** |
| `131,072` | `50%` | yes | `1,976.0 MiB` (`86.3 ms`) | **`1,144.0 MiB`** (`50.0 ms`) | **`42.1%`** |
| `131,072` | `100%` | yes | `1,976.0 MiB` (`86.3 ms`) | `1,976.0 MiB` (`86.3 ms`) | `0.0%` |

---

## 4. Honest Stage 1 Verdict

- **Verdict: STAGE 1 GO for multi-session idle/turn-taking & long-context (`>= 32K`) Muse workloads behind default-OFF `B70_LAZY_SESSION_PARKING=0`.**
- **Where it wins big:**
  - Un-overwritten idle/turn-taking resumes (`0%` overwrite): **100% D2H + H2D elimination** (`0.0 ms` vs `18.2–86.3 ms` each direction).
  - Long-context (`32K–128K`) partial VRAM pressure (`25%–50%` global page overwrite): **`28.6%–63.2%` D2H savings** (and matching H2D savings on resume!), with **0% byte overhead** even at `100%` full eviction.
- **Honest limitation (short-context SWA floor):** At short `8K` context when SWA slot reclamation is forced (`312.0 MiB` fixed mirrored SWA ring vs `104.0 MiB` global KV), the fixed `312.0 MiB` mirrored SWA ring dominates `75%` of total parked bytes, limiting `25%–50%` overwrite savings to `12.5%–18.8%` unless SWA slots outnumber concurrent active requests (which avoids SWA spill altogether!).
- **Next (Stage 2 on live B70 TP2 hardware):** Wire `LazySessionParkingCoordinator` into `VmmKvPool` / Muse multi-slot parking behind `B70_LAZY_SESSION_PARKING=1`, pair with `#588` coalesced H2D/D2H batches (`364 -> 6` batches), and benchmark real TTFT / park-resume latency on 2× B70.
