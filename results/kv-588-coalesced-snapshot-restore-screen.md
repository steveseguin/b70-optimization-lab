# Issue #588 — Coalesced Base Snapshot Restore for Long-Prefix / Session Switches (Stage 1 Screen)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 host oracle)  
**Scope:** Stage 1 default-OFF C++20 bounded coalesced snapshot restore planner/oracle + audit of current Arcane host-prefix restore paths (zero GPU kernel or model-graph edits).  
**Oracle header:** [`arcane/include/runtime/coalesced_snapshot_restore.hpp`](../arcane/include/runtime/coalesced_snapshot_restore.hpp) (`B70_COALESCED_SNAPSHOT_RESTORE=0` default-OFF; core planner/coordinator never reads env vars).  
**Test harness:** [`arcane/tests/test_coalesced_snapshot_restore_588_cpu.cpp`](../arcane/tests/test_coalesced_snapshot_restore_588_cpu.cpp) (`30/30 PASS` under GCC ASan+UBSan, Clang ASan+UBSan with `detect_leaks=1`, and GCC TSan with `setarch -R`).

---

## 1. Audit of Current Arcane Host-Prefix Restore Paths

Audited directly against [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) (`L2045-2125`), [`arcane/include/runtime/xe2_host_cache.hpp`](../arcane/include/runtime/xe2_host_cache.hpp), and [`arcane/include/runtime/dense_prefix_ckpt.hpp`](../arcane/include/runtime/dense_prefix_ckpt.hpp):

| Path | Current Behavior | Bottleneck / Gap on Long-Prefix & Multi-Rank Session Switches |
| :--- | :--- | :--- |
| **`muse_glimmer_graph.hpp:2092-2122`** (`upload_hc_target`) | Direct `visit_layer_kv` loop submits individual `q.memcpy(primary, ...)` + `if (twin) q.memcpy(twin, ...)` per layer/slice (`182` H2D calls/rank for Muse `52L` = `13` global + `39` mirrored SWA K/V; `364` total on TP2). | Even with `B70_MUSE_HC_PINNED_STAGE=1`, `L2095` restricts pinned staging to **`r == 0` ONLY** (`if (use_stage && r == 0 ...)`); TP ranks `r >= 1` still execute uncoalesced per-layer pageable `q.memcpy` calls! |
| **`dense_prefix_ckpt.hpp`** | Verifies full-blob SHA-256 sequentially on CPU before streaming KV rows. | Serial verification adds latency on multi-hundred-MiB 32K/128K prefixes and has no bounded per-batch parallel chunk digesting. |
| **Partial-DMA & Session-Switch Races** | `with_host_cache_copy_batch` waits synchronously per rank; no monotonic `session_epoch` ABA token or pre-allocated staging fence quarantine on cancel/failure. | Cancelled or failed mid-restore H2D batches must never reuse or free a staging buffer with an unknown DMA fence, and superseded restores must never commit over a newer session. |

---

## 2. Coalesced Plan Reduction & Measured Oracle Results

Simulated in [`test_coalesced_snapshot_restore_588_cpu.cpp`](../arcane/tests/test_coalesced_snapshot_restore_588_cpu.cpp) on a 2-rank TP2 Muse-shaped `52`-layer (`13` global + `39` mirrored SWA primary+twin, K+V) snapshot:

| Metric | Current Uncoalesced TP2 Path | Coalesced Bounded Staging Plan (`coalesced_snapshot_restore.hpp`) |
| :--- | ---: | ---: |
| **H2D Submissions (TP2, 52 layers × K/V + SWA twins)** | **`364`** (`182 / rank`) | **`6`** bounded contiguous batches (`<= stage_cap_bytes`) — **`60.7×` fewer H2D calls** |
| **Staging Memory Cap** | Unbounded pageable slices / `r == 0` only | Strictly bounded `<= stage_cap_bytes` (`16 MiB` default, `<= 512 MiB` max) across **all TP ranks** |
| **Integrity Verification** | Single-threaded full-file hash | Parallel chunked CRC32C (`compute_batch_crc32c`, verified bit-identical `4`-thread vs `1`-thread) **before** any GPU write |
| **Corruption Handling** | Partial overwrite risk if checked late | **Zero-loss atomic rollback** (`CrcMismatchRolledBack`, `0` H2D calls issued on 1-bit flip) |
| **Partial-DMA / Cancel Safety** | Synchronous `q.wait()` fallback | Pre-allocated `std::list` fence quarantine (`0` heap allocs on unwind) + `pending_failed_free_bytes` budget charging (`StagingBudgetExhausted` prevents overcommit) |
| **Session-Switch Concurrency** | No ABA token | Monotonic `session_epoch` + `restore_seq` ABA guard (`StaleSessionEpoch` refuses stale commits) |

---

## 3. Stage 1 Verdict

- **Verdict: STAGE 1 GO (default-OFF `B70_COALESCED_SNAPSHOT_RESTORE=0`).**
- All `30/30` assertions pass under GCC ASan+UBSan (`detect_leaks=1`), Clang ASan+UBSan (`detect_leaks=1`), and GCC TSan (`setarch -R`), proving `100%` byte-exact parity across all `208` primary + `156` mirrored twin slices, `0`-write rollback on 1-bit CRC32C corruption, strict staging-budget enforcement under failed frees, and race-free concurrent `session_epoch` switching.
- **Next (Stage 2 on live B70 hardware):** Extend `muse_glimmer_graph.hpp` (all TP ranks `r >= 0`) and `qwen4_graph.hpp` behind default-OFF `B70_COALESCED_SNAPSHOT_RESTORE=1` with `16 MiB` bounded staging + overlapped multi-rank H2D + parallel CRC32C, measuring real 32K/128K session-switch TTFT improvement on `steve-b70s`.
