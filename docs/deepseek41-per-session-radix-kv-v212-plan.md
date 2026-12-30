# DeepSeek-V4.1 Multi-Slot Per-Session Radix Prefix Cache & Slot-Affinity Blueprint (`v2.12`)

- **Status:** Post-`arcane-v2.11-universal` design blueprint + standalone C++20 CPU reference oracle (no production C++ engine header edits in this wave; zero GPU speedup claims beyond the measured `51c27a07ec` baseline).
- **Baseline Measurement (`51c27a07ec`, TurinD8 `6x Arc Pro B70`, `15 GiB` Host RAM):** [results/deepseek41-ep6-shared-prefix-and-multiturn-turind8.md](../results/deepseek41-ep6-shared-prefix-and-multiturn-turind8.md).
- **CPU Reference Oracle:** [arcane/tests/test_dsv41_radix_prefix_cache_v212_cpu.cpp](../arcane/tests/test_dsv41_radix_prefix_cache_v212_cpu.cpp).

---

## 1. Root-Cause Diagnosis of TurinD8's `8x3` Multi-Turn Finding (`51c27a07ec`)

In `51c27a07ec`, a single managed `b70 serve --cards 0,1,2,3,4,5 --slots 16 --ctx 65536 --quality balanced --kv fp4 --tool-dialect deepseek_dsml` (`B70_HOST_CACHE_MB=1024`; `capabilities: wide_cache=1, host_cache=false, prefix_ckpt=false`) demonstrated:
- **16-user shared `~30K` prefix burst:** `82.2%` prefix restore (`434,882 / 529,151` tokens), `4.10x` burst wall speedup (`147.26 s -> 35.92 s`), `16/16 PASS`, `0/16` bleed.
- **8 concurrent 3-turn agent sessions (`8K -> 16K -> 24K`, `24/24 PASS`, `0/24` bleed):** `wide_cache` restored only the single global system+tools prefix (`9,786` tok on Turn 1 = `13.4%`; `11,184` tok = `1,398 tok/user` on Turns 2 & 3 = `8.3%` and `5.7%`), re-prefilling every user's unique `~8K` and `~16K` conversation history on every turn.

Read-only inspection of `arcane/src/models/deepseek41_graph.hpp`, `arcane/include/runtime/xe2_host_cache.hpp`, `arcane/tools/b70_engine.cpp`, and `arcane/serve/universal_server.py` identifies **five exact causes**:

1. **Why `host_cache=false` and `prefix_ckpt=false`:**
   - `xe2_host_cache.hpp:parse_host_cache_env(wide_slots)` disables the single-slot host cache when `wide_slots > 1`; `DeepSeek41Graph` activates `wide_host_cache_active()` (`wide_cache=1`) instead (`deepseek41_graph.hpp:4756, 9868`).
   - `b70_engine.cpp:open_prefix_ckpt` (`L427–435`) restricts on-disk prefix checkpoints to 1-card, 1-slot, `Lossless`, dense models (`expert_count == 0`).
2. **Primary Silent Save-Skip Bug (`slot_hc_short_` -> `kMixedWidth` in Balanced mode):**
   - In `restore_wide_slot_prefix` (`deepseek41_graph.hpp:9909`), after `WR` restores `restored = 1,398` tokens (the global system+tools LCP), the graph sets:
     `slot_hc_short_[slot] = uint8_t(restored > 0 && (restored % effective_prefill_chunk()) != 0);`
   - Because `1,398 % 512 != 0`, `slot_hc_short_[slot]` is immediately `1`. On the very next `prefill_slot_chunk` (`WC`, `deepseek41_graph.hpp:9961`), `slot_hc_short_[slot]` forces `slot_hc_width_[slot] = kMixedWidth`.
   - At end-of-prefill (`L10011`), `dsv41_save_slot_snapshot` hits `deepseek41_graph.hpp:10607`:
     `if (balanced_mode_ && slot_hc_width_[slot] == kMixedWidth) return false;`
   - **Result:** Every Balanced multi-turn request that restores a non-chunk-aligned shared prefix (`1,398` tokens) **silently refuses to save its Turn-1 or Turn-2 snapshot**! Only the cold Turn-1 leader's initial `1,398`-token LCP snapshot ever enters `hc.cache`.
3. **No Post-Decode Turn-End Checkpoint:**
   - `dsv41_save_slot_snapshot` is invoked only at the end of `prefill_slot_chunk` (`L10011`), never when a slot finishes decoding its assistant response in `forward_wide_batch_masked` (`W`/`WN`). Even if Turn-1 prefill saved, the assistant's generated tokens would still require re-prefill on Turn 2.
4. **Monolithic Per-Entry Snapshots (No Radix Block Sharing):**
   - `HostPrefixCache` (`xe2_host_cache.hpp`) copies the entire `[0, pos)` state into an independent `rank_blobs` vector per entry. Storing 8–16 long conversations duplicates shared prefixes `8x–16x` in host RAM and duplicates source-20 mirror rows across ranks `4` and `5`.
5. **No Slot-Affinity Routing in `ContinuousBatchScheduler`:**
   - `universal_server.py` allocates the first free slot without checking whether any free slot already holds a warm resident VRAM prefix matching the arriving turn, discarding live GPU state that could be reused with zero H2D transfer.

---

## 2. Exact DeepSeek-V4.1 MLA Compressed KV Byte-Budget Accounting (`f16` vs `fp4`, `6x B70` & `4x B70`)

Derived directly from `deepseek41_graph.hpp` (`kLayers=40`, `kSwa=128`, `kHeadDim=512`, `kIdxDim=128`, `kCompRowHalfs=640`, KV source ratios `(1, 2, 2, 2)` at layers `(2, 8, 14, 20)`, `hc_visit` `L10515–10545`) and `xe2_dsv41_kv_fp4.hpp` (`kFp4RowBytes = 256 + 32 + 64 + 4 = 356 B/row`):

- **Per-Snapshot Raw SWA Window Rings (constant across `pos`):**
  `40 blocks × 128 rows × 512 dims × 2 B (FP16) = 5,242,880 B = 5.00 MiB` (stored only at active radix leaves / turn boundaries, NOT per interior block!).
- **MLA Compressed Rows per Token:**
  - **Canonical primary (mirror-deduplicated host RAM):** `1 + 0.5 + 0.5 + 0.5 = 2.5 rows/token` (layer-20 mirror copies on EP ranks 4/5 are byte-identical to source 20 and fanned out during H2D restore!).
  - **EP4 raw mirrored (1 mirror rank):** `3.0 rows/token`.
  - **EP6 raw mirrored (2 mirror ranks, ranks 4 & 5):** `3.5 rows/token`.
- **Even-Aligned Radix Block Size (`B = 256` tokens):**
  Because `256` is divisible by `ratio = 2` (and by `128`, dividing `512` cleanly), **every radix block boundary has zero odd-position pending compressor rows** (`pending_kv` / `pending_gate = 0 B` at block boundaries!).

| Layout & Topology | Row Bytes | Compressed B/tok | Per `256`-tok Block | `8K` (`8,192` tok) | `16K` (`16,384` tok) | `24K` (`24,576` tok) | `64K` (`65,536` tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fp4` Canonical Host (Mirror-Dedup, EP4 & EP6)** | `356 B` | **`890 B`** | `222.5 KiB` | **`6.95 MiB`** | **`13.91 MiB`** | **`20.86 MiB`** | **`55.63 MiB`** |
| **`fp4` EP4 Raw Mirrored (`3.0 rows/tok`)** | `356 B` | `1,068 B` | `267.0 KiB` | `8.34 MiB` | `16.69 MiB` | `25.03 MiB` | `66.75 MiB` |
| **`fp4` EP6 Raw Mirrored (`3.5 rows/tok`)** | `356 B` | `1,246 B` | `311.5 KiB` | `9.73 MiB` | `19.47 MiB` | `29.20 MiB` | `77.88 MiB` |
| **`f16` Canonical Host (Mirror-Dedup, EP4 & EP6)** | `1,280 B` | **`3,200 B`** | `800.0 KiB` | **`25.00 MiB`** | **`50.00 MiB`** | **`75.00 MiB`** | **`200.00 MiB`** |
| **`f16` EP4 Raw Mirrored (`3.0 rows/tok`)** | `1,280 B` | `3,840 B` | `960.0 KiB` | `30.00 MiB` | `60.00 MiB` | `90.00 MiB` | `240.00 MiB` |
| **`f16` EP6 Raw Mirrored (`3.5 rows/tok`)** | `1,280 B` | `4,480 B` | `1,120.0 KiB` | `35.00 MiB` | `70.00 MiB` | `105.00 MiB` | `280.00 MiB` |

*(Each active turn leaf adds `+5.00 MiB` for its 40-layer SWA window ring; DSpark rings on rank 5 are absent in multi-slot mode because `--slots > 1` runs plain target.)*

### 15 GiB Host-RAM Safety Envelope (`TurinD8`: `15 GiB` Total RAM, `MemAvailable` Floor `1.12 GiB`)

On a `15 GiB` host (`TurinD8`), keeping total pageable host prefix cache strictly bounded at **`<= 1,024 MiB`** (`B70_HOST_CACHE_MB=1024`, hard safety cap `<= 2,048 MiB` only when `MemAvailable > 4 GiB`) eliminates OOM risk:

| Workload | Monolithic EP6 (All Turns Unshared) | Block-Radix `fp4` Canonical (+Leaf Rings) | Block-Radix `f16` Canonical (+Leaf Rings) | Fits `1,024 MiB` Cap? |
|---|---:|---:|---:|---|
| **`8x3` Multi-Turn (`8K->16K->24K`, `1.5K` shared)** | `fp4`: `587 MiB` / `f16`: `1,800 MiB` | **`194.3 MiB`** (`1.3` shared + `153.0` unique + `40.0` rings) | **`601.0 MiB`** (`4.7` shared + `556.3` unique + `40.0` rings) | **YES (`fp4` & `f16`)** |
| **`16x32K` Shared-Prefix Burst (`30K` shared + `2K` leaf)** | `fp4`: `696 MiB` / `f16`: `2,320 MiB` | **`133.9 MiB`** (`26.1` shared + `27.8` leaves + `80.0` rings) | **`273.8 MiB`** (`93.8` shared + `100.0` leaves + `80.0` rings) | **YES (`fp4` & `f16`)** |
| **`32x16K` Multi-Session Agent Pool (`2K` shared + `14K` leaf)** | `fp4`: `783 MiB` / `f16`: `2,400 MiB` | **`541.4 MiB`** (`1.7` shared + `379.7` leaves + `160.0` rings) | `1,566.3 MiB` (clean LRU eviction to `<= 1,024 MiB`) | **YES (`fp4` 100%, `f16` LRU-bounded)** |

---

## 3. Drop-In `v2.12` Architecture

1. **Chunk-Aligned Radix Restore (`B = 256` tokens) + Fix `kMixedWidth` Save Skip:**
   - Quantize restored prefix length to a radix block boundary `kBlockTokens = 256` (always even for `ratio=2` MLA sources and aligned to prefill chunk divisors), keeping `slot_hc_short_[slot] == 0` for clean block-aligned restores.
   - Replace the global `slot_hc_width_ == kMixedWidth` veto with explicit per-block arithmetic domain keys so Balanced mode safely saves Turn-1 and Turn-2 leaves after restoring a shared prefix.
2. **Cryptographically Chained Radix Tree (SHA-256 / SHA-NI):**
   - Each 256-token block is keyed by `block_hash = SHA-256(domain_key || parent_hash || block_tokens[0..255])`.
   - Lookup walks from the root down the incoming prompt's 256-token blocks and performs **exact token-vector comparison** (`tokens == node.tokens`) on every matched block to guarantee **zero cross-session bleed even under hypothetical hash collisions**.
   - **Domain separation (`DomainKey`):** encodes `kv_layout` (`f16` vs `fp4`, `HostCacheKey` bit 24), `quality_mode` (`Lossless=0 / Balanced=1 / Speed=2`), `ep_ranks` (`4` vs `6`), `kernel_flags`, and `model_digest`. Cross-layout or cross-mode lookups return `0` restored tokens.
3. **Post-Decode Turn-End Checkpoint + Mirror-Deduplicated Host Storage:**
   - When a slot completes generation (or before recycling a completed slot), snapshot only the newly materialized 256-token blocks (delta from its restored radix parent!) plus the single `5.00 MiB` SWA leaf ring into pageable 4 KiB-aligned RAM (`PageAlignedBuffer`, zero `sycl::malloc_host`, zero `mlock`).
   - Store source-20 compressed rows once per block in host RAM and broadcast to mirror ranks (`4, 5` on EP6) during H2D restore.
4. **Refcount-Pinned Bounded LRU Eviction:**
   - Active slots hold a `pin_count > 0` on their radix leaf (and transitively its ancestor chain).
   - Eviction only reclaims unpinned leaves (`pin_count == 0 && children.empty()`) in strict LRU order BEFORE allocating new blocks/rings, guaranteeing `used_host_bytes <= max_host_bytes` at every instant; oversize requests fail closed (skip caching without disturbing live entries).
5. **Slot-Affinity Scheduler Routing (`ContinuousBatchScheduler`):**
   - On incoming request arrival, rank free slots by longest matching resident VRAM radix prefix (zero-copy VRAM reuse when the exact session's previous slot is still free!).
   - Otherwise allocate an idle slot (evicting the least-recently-used unpinned slot's VRAM residency) and restore the longest host-RAM radix chain via H2D block copy.
   - Active/busy slots are never preempted; concurrent turns from different sessions never alias.

---

## 4. Verification Contract (CPU Reference Oracle)

[arcane/tests/test_dsv41_radix_prefix_cache_v212_cpu.cpp](../arcane/tests/test_dsv41_radix_prefix_cache_v212_cpu.cpp) verifies all seven invariants on CPU under MSVC `/std:c++20 /W4 /WX`, GCC `-Wall -Wextra -Werror -fsanitize=address,undefined`, and Clang `-Wall -Wextra -Werror -fsanitize=address,undefined`:
1. NIST FIPS 180-4 SHA-256 KATs + chained prefix & domain-separation avalanche.
2. Exact MLA KV byte accounting (`f16` vs `fp4`, EP6 vs EP4, raw vs canonical mirror-dedup, `15 GiB` host-RAM safety envelope).
3. `8x3` multi-turn (`8K -> 16K -> 24K`) simulation: baseline single-global-prefix (`~8.3% / ~5.7%`) vs v2.12 radix cache (**`>90%` Turn 2 & Turn 3 restore** across all 8 sessions, `< 220 MiB` host RAM, `0` bleed).
4. `16`-user shared `30K` prefix + hierarchical team branching (`4` branches × `4` leaves) with exact `16x` shared-block deduplication.
5. Adversarial forced hash-collision & boundary-divergence tests (`0` false hits, `0` cross-session bleed).
6. Hard bounded VRAM & host-RAM eviction under tight budgets with active-slot pin safety and fail-closed oversize refusal.
7. Strict `fp4` vs `f16` / quality-mode / EP-rank domain isolation + slot-affinity zero-copy VRAM vs H2D fallback routing.
