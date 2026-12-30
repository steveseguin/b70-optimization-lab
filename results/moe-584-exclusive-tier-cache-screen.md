# Issue #584 — Exclusive VRAM + Pinned-Host MoE Cache Residency & Demand-Priority Backfill (Stage 1 Screen)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 host oracle)  
**Scope:** Stage 1 default-OFF C++20 exclusive-tier residency & demand-priority backfill oracle + analytical residency screen (zero GPU kernel or model-graph edits).  
**Oracle header:** [`arcane/include/runtime/moe_exclusive_tier_cache.hpp`](../arcane/include/runtime/moe_exclusive_tier_cache.hpp) (`B70_MOE_EXCLUSIVE_TIER_CACHE=0` default-OFF; core class never reads env vars).  
**Test harness:** [`arcane/tests/test_moe_exclusive_tier_cache_584_cpu.cpp`](../arcane/tests/test_moe_exclusive_tier_cache_584_cpu.cpp) (`45/45 PASS` under GCC ASan+UBSan, Clang ASan+UBSan with `detect_leaks=1`, and GCC TSan with `setarch -R`).

---

## 1. Current Arcane MoE Offload Residency Audit

Audited directly against [`arcane/src/models/nemochonk_graph.hpp`](../arcane/src/models/nemochonk_graph.hpp) (`L9-13`, `L1484-1573`) and [`arcane/src/models/deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp) (`L1025-1075`):

1. **NemoChonk-Nano-95B-A7B (`nemochonk_graph.hpp`):**
   - `28` MoE layers × `512` experts = **`14,336` experts** (`44.6 GiB` MXFP4 banks, `~3.26 MiB/expert`), `5.07 GiB` dense F32/Q8_0 resident on card, leaving `~24.4 GiB` for the VRAM `ExpertSlru` cache (`~7,843` slots, `54.7%` of experts).
   - Under current inclusive `prewarm=ram` (`ram_experts.resize(44.6 GiB)`), host RAM stores all `14,336` experts — **duplicating all `~7,843` VRAM-resident experts (`~23.83 GiB` duplicated bytes)**.
   - Upstream B70 measurements showed **`32.36 -> 70.53 tok/s`** when eliminating inclusive VRAM/RAM duplication and prioritizing foreground demand over background backfill.
2. **DeepSeek-V4.1 (`6× B70`, `TurinD8` `15 GiB` Host RAM Limit):**
   - `6` B70 cards (`192 GiB` total VRAM -> `~156 GiB` aggregate Tier-0 VRAM expert budget across `6` ranks after dense/KV/reserve).
   - **Strict `TurinD8` host RAM constraint (`15 GiB` total system RAM):** After OS, runtime, and Tier-2 worker bounce reserves, only **`~9 GiB`** is safely available for Tier-1 host expert caching (`plan_dsv41_offload`). Under inclusive caching, hot VRAM experts duplicate inside Tier-1 RAM (wasting `~8.99 GiB` on already-VRAM-resident experts), whereas **strictly exclusive** VRAM ⊕ Host ⊕ NVMe residency ensures `100%` of TurinD8's `~9 GiB` Tier-1 RAM holds **complementary non-VRAM experts**!

---

## 2. Analytical Residency Gain (Inclusive vs Exclusive Complementary Tiers)

Computed by `compute_exclusive_vs_inclusive_residency()` in [`test_moe_exclusive_tier_cache_584_cpu.cpp`](../arcane/tests/test_moe_exclusive_tier_cache_584_cpu.cpp):

| Deployment | Total Experts | VRAM Expert Budget | Host Tier-1 Budget | Inclusive Unique Resident (Coverage) | Inclusive Duplicated RAM | Exclusive Unique Resident (Coverage) | Unique Expert Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NemoChonk `1× B70` + `117 GiB` host** (`prewarm=ram`) | `14,336` | `24.4 GiB` (`7,843`) | `44.6 GiB` (`14,336`) | `14,336` (`100.0%`) | **`23.83 GiB`** wasted | `14,336` (`100.0%`) | Frees **`23.83 GiB`** host RAM (`0 B` dup) |
| **NemoChonk `1× B70` + tight `20.2 GiB` host Tier-1** | `14,336` | `24.4 GiB` (`7,843`) | `20.2 GiB` (`6,492`) | `7,843` (`54.7%`) | `19.72 GiB` | **`14,335` (`100.0%`)** | **`+6,492` experts (`+45.3 pp`)** |
| **DeepSeek-V4.1 `6× B70` + `TurinD8` `15 GiB` host (`9 GiB` T1)** | `15,616` | `156 GiB` (`11,073`) | **`9.0 GiB`** (`638`) | `11,073` (`70.9%`) | `8.99 GiB` | **`11,711` (`75.0%`)** | **`+638` experts (`+4.1 pp`, `0 B` dup)** |

*(Note: On `TurinD8`, keeping total host footprint strictly inside the `15 GiB` physical RAM budget is mandatory; exclusive residency turns every byte of the `~9 GiB` safe Tier-1 allocation into strictly non-VRAM coverage.)*

---

## 3. Stage 1 Oracle Hardening & Invariants Verified

Verified across `45/45` assertions under GCC ASan+UBSan, Clang ASan+UBSan (`detect_leaks=1`), and GCC TSan (`setarch -R`):
1. **Strict XOR Exclusivity (`uniqueness_violations == 0`):** Promoting an expert from `PinnedHost -> Vram` atomically releases its old `PinnedHost` slot; evicting a `Vram` LRU expert demotes it exclusively to a free `PinnedHost` slot; attempting to backfill an already-VRAM-resident expert returns `AlreadyResident`.
2. **Foreground Demand-Priority Preemption:** `pop_next_work()` strictly drains `demand_queue_` before `backfill_queue_`, and `begin_migration(..., BackgroundBackfill)` immediately yields `PreemptedByDemand` whenever foreground demand is pending.
3. **Zero-Alloc Quarantine, Pending Failed-Free Byte Charging & ABA Guards:**
   - Pre-allocates `std::list<QuarantineRecord>` nodes at construction (`0` heap allocations on `abort_migration_noexcept()`).
   - Copies wait/free callbacks locally before mutating state and runs waits outside the mutex.
   - Failed frees keep slots quarantined and charge `pending_failed_free_vram_bytes` / `pending_failed_free_host_bytes` so capacity cannot overcommit.
   - Monotonic `lease_seq` and per-slot `incarnation` reject stale ABA commit/abort replays fail-closed (`StaleLease`).

---

## 4. Stage 1 Verdict

- **Verdict: STAGE 1 GO (default-OFF `B70_MOE_EXCLUSIVE_TIER_CACHE=0`).**
- **Next (Stage 2 on live B70 hardware):** Wire `ExclusiveTierCache` into NemoChonk (`1× B70`) and DeepSeek-V4.1 (`6× B70` `TurinD8` `15 GiB` host cap) behind `B70_MOE_EXCLUSIVE_TIER_CACHE=1`, measuring real cold/warm decode tok/s, NVMe miss reduction, and host RSS ceiling (`< 15 GiB` on `TurinD8`).
