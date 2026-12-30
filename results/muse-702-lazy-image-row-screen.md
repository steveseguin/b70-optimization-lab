# Issue #702 — Cheap First Gate Screen: Muse Lazy Image-Row Materialization

- **Date (UTC):** `2026-12-30`
- **Audited files:** [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp), [muse_glimmer_vision.hpp](../arcane/src/models/muse_glimmer_vision.hpp), [muse_glimmer_vision_host.hpp](../arcane/src/models/muse_glimmer_vision_host.hpp), [qwen35_graph.hpp](../arcane/src/models/qwen35_graph.hpp), [b70_engine.cpp](../arcane/tools/b70_engine.cpp), [universal_server.py](../arcane/serve/universal_server.py)
- **Verdict:** **GO** (build isolated, opt-in CPU-only state machine first in [lazy_image_row_cache.hpp](../arcane/include/runtime/lazy_image_row_cache.hpp) + [test_lazy_image_row_cache_702_cpu.cpp](../arcane/tests/test_lazy_image_row_cache_702_cpu.cpp), keeping default eager behavior unchanged and staying disjoint from `muse_glimmer_graph.hpp`)

## 1. Exact Footprint Math for Muse Screenshot-Agent Histories

From [muse_glimmer_vision_host.hpp](../arcane/src/models/muse_glimmer_vision_host.hpp#L24-L32) and [muse_glimmer_vision.hpp](../arcane/src/models/muse_glimmer_vision.hpp#L112-L133):
- `patch_size = 14`, `merge = 2` (stride `28`), `projection_dim = n_embd = 6656`, `max_tokens = 4096` (`B70_MUSE_VISION_MAX_TOKENS`), FP32 projected row size = `6656 × 4 = 26,624` bytes/row.
- **720p screenshot (`1280 × 720`):** `46 × 26 = 1,196` projected rows → **`31,842,304` B (`30.37 MiB`)** FP32 rows + `2.64 MiB` raw RGB.
- **1080p screenshot (`1920 × 1080`):** `69 × 39 = 2,691` projected rows → **`71,645,184` B (`68.33 MiB`)** FP32 rows + `5.93 MiB` raw RGB.
- **Default engine cap:** `B70_MUSE_PICTURE_CACHE_MB = 512 MiB` (`536,870,912` B) in [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L2282-L2290) and [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L3547-L3548).

## 2. What Current Arcane Does for 4 / 16 / 40 / 100 Distinct Screenshots + 1 New/Turn

| History Size `N` | 720p FP32 Rows (`30.37 MiB`/img) | 1080p FP32 Rows (`68.33 MiB`/img) | 1080p Transient Server RGB (`5.93 MiB`/img) | Default `512 MiB` Cap Behavior |
|---:|---:|---:|---:|---|
| **`4`** | `121.5 MiB` | `273.3 MiB` | `23.7 MiB` | Fits `512 MiB`. Engine hits `pictures_` on turn 2+, **but** `universal_server.py` still eagerly decodes RGB, writes `.rgb` temp files to `/dev/shm`, and sends `I <key>` + SHA-256 on all 4 historical images before checking prefix replay. Engine holds `273.3 MiB` FP32 rows permanently even when already baked into `HostPrefixCache` KV. |
| **`16`** | `485.9 MiB` | **`1,093.2 MiB`** (`2.14×` cap) | `94.9 MiB` | **1080p breaks inside one turn at image #8:** `trim_picture_cache()` evicts images #1..#9 while registering #8..#16 **before `F <tokens>` runs**. `prefill_tokens()` then rejects evicted image #1's token ID (`token outside vocabulary`), or across turns LRU thrash forces full GPU re-encodes + new `first_id`s that invalidate `HostPrefixCache`! |
| **`40`** | **`1,214.7 MiB`** (`2.37×` cap) | **`2,733.1 MiB`** (`5.34×` cap) | `237.3 MiB` | **Both 720p (evicts at #17) and 1080p (evicts at #8) exceed `512 MiB`:** within-turn eviction before `F`, LRU thrash, redundant ViT encodes, and `HostPrefixCache` prefix invalidation. |
| **`100`** | **`3,036.7 MiB`** (`5.93×` cap) | **`6,832.7 MiB`** (`13.35×` cap) | `593.3 MiB` | **Unbounded eager growth if cap raised (`6.83 GiB` FP32 @ 1080p + `593 MiB` RGB), or immediate mid-request eviction failure under default `512 MiB` cap.** |

## 3. Concrete Code Findings (Line-Exact)

1. **Server eagerly decodes, stages, and sends `I <key>` for every historical image before checking the prefix replay boundary:**
   - [universal_server.py](../arcane/serve/universal_server.py#L5482-L5493) (`_decode_images`): fetches, decodes, and resizes every image in `messages` concurrently (`4` workers), holding every `w×h×3` RGB buffer simultaneously in Python RAM.
   - [universal_server.py](../arcane/serve/universal_server.py#L5527-L5539) (`_register_image`), called from `_encode_image_segments` ([L5574-L5585](../arcane/serve/universal_server.py#L5574-L5585)) and `_splice_native_markers` ([L5588-L5617](../arcane/serve/universal_server.py#L5588-L5617)): stages each image to `/dev/shm` and sends `I <key> <w> <h> <rgb>` over the worker pipe **before** `F <tokens>` and before `prefill_tokens()` computes the `HostPrefixCache` replay boundary ([muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L3466-L3505)).
   - [universal_server.py](../arcane/serve/universal_server.py#L5531-L5533): derives `key` from a **29-bit truncated SHA-256** (`digest[:4] & ((1 << 29) - 1)`), risking birthday collisions (`image-id-collision` at [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L3570)).
2. **Engine couples image identity/token-ID lifetime to eager resident FP32 rows and evicts without replay-boundary pinning:**
   - [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L2249-L2290) (`Picture`, `pictures_`, `picture_ranges_`, `trim_picture_cache()`): `Picture` holds `std::vector<float> rows` directly alongside `content` (SHA-256), `projector`, `first_id`, and `count`. Evicting a victim in `trim_picture_cache()` deletes BOTH `rows` AND `picture_ranges_[first_id]`.
   - [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L3541-L3624) (`add_picture()`): on every cache miss (including post-eviction re-registration), eagerly calls `vision_->encode(...)`, allocates full FP32 `rows`, mints a new `first_id` (`next_picture_id_ += geo.rows`), and calls `trim_picture_cache()`. Minting a new `first_id` changes the prompt token IDs, breaking `HostPrefixCache::find_longest_prefix` ([L3473-L3474](../arcane/src/models/muse_glimmer_graph.hpp#L3473-L3474)) and forcing full KV recomputation.
   - [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L3454-L3457) (`prefill_tokens()`): validates `is_picture(tokens[i])` across **all `n` tokens including tokens before `restored`**, so any image evicted before `F` fails even when `HostPrefixCache` already covers its prefix!
   - [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp#L5654-L5666) (`forward_chunk()`): only actually reads `pic->rows.data()` for chunks at/after `restored` (`off >= restored`) — confirming that rows strictly before the replay boundary are never read when KV is restored.
   - [qwen35_graph.hpp](../arcane/src/models/qwen35_graph.hpp#L4081-L4092) (`trim_picture_host_cache()`): exhibits the same identity/row coupling under `picture_host_cap_` (`256 MiB` default).

## 4. Decision & Phased Architecture

Because current native Arcane eagerly materializes and evicts historical screenshot rows without replay-boundary awareness, **#702 is a clean `GO`**:
1. **Phase 1 (this wave — strictly disjoint, zero edits to `muse_glimmer_graph.hpp`):** Build the standalone, default-OFF C++20 state machine [lazy_image_row_cache.hpp](../arcane/include/runtime/lazy_image_row_cache.hpp) enforcing:
   - Full `ImageIdentity` (256-bit content SHA-256 + 256-bit projector identity + geometry + precision + vision epoch) decoupled from resident FP32 projected rows;
   - Checked prefix-span ownership at the actual replay boundary (0 encodes / 0 row allocations for fully-covered prefix images; safe handling of partial-image boundary straddles and rollback replays);
   - Strictly request-local bounded source retention (zero global cross-request screenshot cache, zero disk persistence, zero cross-conversation leakage);
   - Pinning of projected rows through their last consumer and exception-safe bounded budgets under GCC ASan+UBSan, Clang ASan+UBSan, and GCC TSan ([test_lazy_image_row_cache_702_cpu.cpp](../arcane/tests/test_lazy_image_row_cache_702_cpu.cpp)).
2. **Phase 2 (future wave, once `muse_glimmer_graph.hpp` is free):** Wire opt-in `LazyImageRowCache` behind `B70_MUSE_LAZY_IMAGE_ROWS=1` into `MuseGlimmerGraph` + `universal_server.py` and qualify live on B70/Xe-LPG.
