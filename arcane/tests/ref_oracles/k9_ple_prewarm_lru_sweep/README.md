# `k9_ple_prewarm_lru_sweep_ref` — Pure ISO C99 MIT-0 Reference Kit (`K9`)

Standalone, **zero-heap**, **zero-`libm`**, freestanding **ISO C99** reference kit for **`BACKLOG_2027.md` ticket `K9`** (runtime policy portion — `spec_xe2_runtime_and_kernel_wins.md §5A.2` & `BACKLOG_2027.md:98`):

1. **Standby `PLE` / `Engram` Background Pre-Warm Admission & Chunk Planner (`k9pl_prewarm_*`)**
2. **Non-Polluting Dual-Position `O(1)` LRU Expert Cache (`k9pl_lru_*`)**
3. **Deterministic Trace-Replay Stats Collector & Naive-vs-K9 Comparator (`k9pl_trace_*`)**

- **License:** MIT-0 (`SPDX-License-Identifier: MIT-0`)
- **Namespace:** Collision-free `k9pl_` / `K9PL_`
- **Freestanding Headers (`k9_prewarm_lru.h` / `k9_prewarm_lru.c`):** `<limits.h>`, `<stddef.h>`, `<stdint.h>` only (no `<stdlib.h>`, `<math.h>`, `<string.h>`, `<stdio.h>`, `<stdbool.h>`).
- **Zero Allocation / Zero Undefined Symbols:** Caller supplies `k9pl_lru_node_t[capacity]` and `uint32_t[hash_bucket_count]`. Verified `nm -u` completely empty under `-ffreestanding -fno-stack-protector` at `-O0`, `-O2`, and `-O3`.

> **Honesty Note:** All prompt-sweep replay numbers and backlog headline references below are **`[MODEL_ASSUMPTION]`** synthetic simulations or backlog targets — **not** live Intel Arc silicon receipts. Real-silicon `B580` / `B50` / `B60` / `B65 Super` receipts remain `N/A` until captured on target hardware.

---

## Files & Exact Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `k9_prewarm_lru.h` | `18,552` | `444` | Public `k9pl_` / `K9PL_` C99 & C++17-clean API, constants, flags, status codes |
| `k9_prewarm_lru.c` | `61,632` | `1,636` | Freestanding zero-heap, zero-`libm`, overflow-safe ISO C99 implementation |
| `test_k9_prewarm_lru.c` | `41,460` | `892` | `6`-suite test harness (`41,219` assertions), 20,000-op fuzz, 16K sweep replay |
| `README.md` | (see `stat`) | — | Spec summary, exact verification commands/outputs, `[MODEL_ASSUMPTION]` notes |

---

## Implemented Semantics

### 1. Standby `PLE` / `Engram` Pre-Warm Admission & Chunk Planner
- **Strict standby RAM floor:** Computes overflow-checked `admit_floor = table_bytes + headroom_bytes` (default `headroom_bytes = 4 GiB`, `K9PL_DEFAULT_RAM_HEADROOM_BYTES`). Skips pre-warm (`K9PL_PREWARM_SKIPPED_LOW_RAM`, `can_issue_io = 0`) if `free_ram_bytes < admit_floor` (exact `-1 B` skips; exact equality allows).
- **Hysteresis & immediate cancel:** Computes `cancel_floor = table_bytes + (headroom_bytes - hysteresis_bytes)` (default `hysteresis_bytes = 512 MiB`, validated `<= headroom_bytes`). While `ACTIVE`, stays active inside `[cancel_floor, admit_floor)` with `K9PL_REASON_HYSTERESIS_WAIT`; cancels **immediately** (zero dwell) if:
  - `free_ram_bytes < cancel_floor` (`CANCELLED_LOW_RAM`),
  - `active_decode_requests > max_active_decode_requests` (default `0`), `decode_pressure_permille > max_decode_pressure_permille` (default `0`), or `pressure_level >= cancel_pressure_level` (default `YELLOW`) (`CANCELLED_DECODE_PRESSURE`),
  - `enabled == 0` (`ARC_PLE_WARM=0` kill switch -> `CANCELLED_DISABLED`), or
  - `telemetry_valid == 0` (fail-closed abstain/cancel).
- **Re-admission dwell:** Returning from any `CANCELLED_*` state requires `resume_clean_polls` consecutive clean polls (default `4`). Optional `K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL` resets `cursor_bytes = 0` when RAM drops below `cancel_floor` (preserving cursor across transient decode bursts).
- **Bounded sequential chunk descriptors (`k9pl_prewarm_next_chunk`):**
  - Strictly sequential offsets starting at `0`; non-final chunks rounded down to `chunk_align_bytes` (default `4096 B`) and capped at caller `max_chunk_bytes` (default `4 MiB`); sets `direct_io_aligned`, `is_final`, and `priority_hint = K9PL_IO_PRIO_IDLE` (`SCHED_IDLE` / `IDLE_PRIORITY_CLASS`).
  - Handles short reads (`bytes_read < inflight_length_bytes`) and re-aligns subsequent chunks cleanly. Rejects out-of-order `seq_index`, over-length completions, and `inflight` overlaps fail-closed.
- **`LM4` DFlash advisory:** Setting `table_kind = K9PL_TABLE_PLE_LM4` emits `K9PL_REASON_LM4_DFLASH_WARN` (`spec_xe2_runtime_and_kernel_wins.md:795`: `xe-serve #106` `-30%` DFlash acceptance note).
- **Fail-closed math & config guards:** Rejects `NULL`, `table_bytes == 0`, `max_chunk_bytes == 0`, non-power-of-two `chunk_align_bytes`, `headroom_bytes == 0` (unless `K9PL_PREWARM_FLAG_ALLOW_ZERO_HEADROOM`), `hysteresis_bytes > headroom_bytes`, `table_bytes > UINT64_MAX - headroom_bytes` (`K9PL_ERR_OVERFLOW`), `decode_pressure_permille > 1000`, `resume_clean_polls == 0`, invalid enums, and unknown flag bits.

### 2. Non-Polluting Dual-Position `O(1)` LRU Expert Cache
- **Zero-heap caller-supplied pools:** `k9pl_lru_node_t[capacity]` + power-of-two `uint32_t[hash_bucket_count]` (`hash_bucket_count >= capacity`; `k9pl_lru_recommended_buckets` recommends `2×` rounded up to power of two).
- **Strict `O(1)` insert / lookup / touch / pin / evict:** Four disjoint doubly-linked lists (`hot`, `prob`, `pinned`, `free`) plus doubly-linked SplitMix64 hash chains (`hash_prev` / `hash_next`). Pinning moves nodes out of `hot`/`prob` into `pinned`, so eviction **never scans** past pinned nodes.
- **Admission & eviction policy (`K9PL_POLICY_NON_POLLUTING`):**
  - `DECODE_HOT` misses and hits enter/move to `hot_head` (MRU head). When `min_probation_slots > 0`, `hot` is capped at `hot_cap = capacity - min_probation_slots` (demoting `hot_tail -> prob_head` on overflow).
  - `PROMPT_SWEEP` admissions enter `prob` (`prob_head` by default for layer-by-layer chunk reuse, or `prob_tail` with `K9PL_LRU_FLAG_PROMPT_INSERT_TAIL` for strict 1-shot scan resistance).
  - Eviction prefers `prob_tail`. Only when `prob_count == 0` (zero probation slots remain): by default evicts `hot_tail` once and places the new prompt entry in `prob` (so subsequent prompt misses reuse that single probation slot, saving `capacity - 1` hot experts!); or with `K9PL_LRU_FLAG_NEVER_EVICT_HOT_ON_PROMPT`, bypasses admission (`K9PL_OUTCOME_MISS_BYPASSED`, `0` hot evictions).
  - **Promotion rules:** Any `DECODE_HOT` hit on a probation entry promotes immediately to `hot_head`. Repeated `PROMPT_SWEEP` hits promote only when `prompt_promote_threshold >= 2` and `hit_count >= prompt_promote_threshold` (`hit_count = 0` on admission, incremented per hit; `0` disables prompt-only promotion; `1` rejected fail-closed). `K9PL_LRU_FLAG_PROTECT_HOT_FROM_PROMOTE` blocks prompt-triggered promotion from demoting a full `hot` set.
- **Built-in invariant verifier (`k9pl_lru_verify_invariants`):** Checks acyclicity, bidirectional links, list-count conservation, zone/pin flags, `hot_count <= hot_cap`, exact `resident_bytes` sum, hash-bucket membership, and key uniqueness.
- **Also includes `K9PL_POLICY_NAIVE_LRU`** inside the same engine for exact apples-to-apples comparisons.

### 3. Deterministic Trace-Replay Stats Collector
- `k9pl_trace_replay` runs deterministic event arrays (with optional per-step invariant verification) and populates `k9pl_replay_stats_t` (`prompt_ssd_reads`, `prompt_ssd_read_bytes`, `decode_hits`, `hot_evictions`, `bytes_avoided`, etc.) with `is_simulated_model_assumption = 1`.
- `k9pl_trace_compare` computes `prompt_ssd_bytes_saved`, `prompt_ssd_reads_saved`, `hot_evictions_prevented`, and zero-division-guarded overflow-free permille ratios using portable ISO C99 64×64→128-bit multiplication and shift-subtract division (no `__int128`, no `libm`).

---

## Exact Verification Commands & Observed Results

Verified with `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` on Linux x86-64 (compiled binaries and `.o` files removed after running):

```sh
# 1. Freestanding zero-undefined-symbol & size checks (-O0, -O2, -O3)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 $OPT -ffreestanding -fno-stack-protector \
      -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
      -Wstrict-prototypes -Wmissing-prototypes -Werror \
      -ffp-contract=off -c k9_prewarm_lru.c -o /tmp/k9_fs_${OPT#-}.o
  nm -u /tmp/k9_fs_${OPT#-}.o
  size /tmp/k9_fs_${OPT#-}.o
  rm -f /tmp/k9_fs_${OPT#-}.o
done

# 2. C++17 header compatibility check
printf '#include "k9_prewarm_lru.h"\n' | \
  g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -I. -

# 3. Full test harness under ASan + UBSan (-O0, -O2, -O3; no -lm)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 $OPT -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
      -ffp-contract=off -fsanitize=address,undefined \
      k9_prewarm_lru.c test_k9_prewarm_lru.c -o /tmp/build_test_k9_${OPT#-}
  /tmp/build_test_k9_${OPT#-}
  rm -f /tmp/build_test_k9_${OPT#-}
done
```

### Observed Outputs
- **`nm -u` (`-O0`, `-O2`, `-O3` under `-ffreestanding -fno-stack-protector`):** *(completely empty — `0` undefined symbols)*
- **`size`:**
  - `-O0`: `text = 19284`, `data = 0`, `bss = 0`
  - `-O2`: `text = 13036`, `data = 0`, `bss = 0`
  - `-O3`: `text = 15452`, `data = 0`, `bss = 0`
- **`g++ -std=c++17 -fsyntax-only`:** `OK` (zero warnings/errors)
- **ASan + UBSan test matrix (`-O0`, `-O2`, `-O3`):** `SUMMARY: tests=6 checks=41219 failures=0`

---

## `[MODEL_ASSUMPTION]` — 16K Prompt-Sweep Head-to-Head Replay

> Synthetic CPU trace simulation (`32` layers, `8 × 2K` prompt chunks, `24` shared + `4` chunk-unique prompt experts/layer disjoint from `64` hot decode experts, cache capacity `96 = 64 hot + 32 probation`, `2.5 MiB/expert`). **`[MODEL_ASSUMPTION]` — NOT a measured GPU/NVMe benchmark.**

Verbatim output from `test_k9_prewarm_lru`:

```text
[MODEL_ASSUMPTION] 16K Prompt Sweep Head-to-Head (32L, 8x2K chunks, cap=96 [64 hot + 32 prob], 2.5 MiB/expert):
  Case | Policy + Order                 | prompt_ssd_reads | prompt_ssd_GiB | decode_hits | hot_evictions | bytes_avoided_GiB
  A    | NAIVE_LRU + chunk-by-chunk     |             7168 |          17.50 |     0/64    |            64 |              0.00
  B    | NAIVE_LRU + layer-by-layer     |             1792 |           4.38 |     0/64    |            64 |             13.12
  C    | K9 NON_POLLUTING + layer-major |             1792 |           4.38 |    64/64    |             0 |             13.28
  Savings (C vs A) [MODEL_ASSUMPTION]: 5376 reads avoided (75.0% SSD cut, 64 hot evictions prevented)
```

- **Backlog target context (`[MODEL_ASSUMPTION]`):** `BACKLOG_2027.md:98` targets `1.6 s → 16 ms` cold `PLE` stall elimination and `~3–4×` (`31 → 8.4 GB`) 16K prompt SSD byte reduction once wired into `b70_engine`. Real-silicon confirmation on `B70` / `B580` / `B50` / `B60` remains pending.

---

## Integration Notes (`steve-b70s` / `AI-5090`)

1. **Thread synchronization:** Oracle structs are intentionally single-threaded/lock-free for freestanding portability; protect calls with the scheduler mutex or a dedicated standby IO thread.
2. **RAM telemetry input:** Pass reclaimable-aware available RAM (`MemAvailable` on Linux, `AvailPhys` on Win11 — not bare `MemFree`) into `sample.free_ram_bytes`, and keep `telemetry_valid = 0` when OS memory counters are unavailable.
3. **Chunk priority & `O_DIRECT`:** Execute emitted chunks on an `IDLE_PRIORITY_CLASS` / `SCHED_IDLE` worker; honor `direct_io_aligned == 0` (final unaligned tail byte or post-short-read re-alignment slice) by falling back to buffered read or aligned bounce buffer.
4. **Prefill ordering:** Pair `K9PL_POLICY_NON_POLLUTING` (`K9PL_ACCESS_PROMPT_SWEEP`, `min_probation_slots >=` per-layer prompt working set) with layer-by-layer prefill ordering to realize both the hot-decode survival and `~3–4×` SSD read reduction.
5. **K9 scope note:** This kit covers the freestanding runtime policy & oracle (`PLE`/Engram pre-warm + non-polluting LRU sweep). Planar `Q6_K` / `Q4_0` / `MXFP8` `xetile16` Xe2 GPU kernels remain separate SYCL/ESIMD/OpenCL work in `b70_engine`.
