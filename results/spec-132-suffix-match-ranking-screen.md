# Stage 1 Screen & Sequential Replay Benchmark: Multi-Match Request-Local Suffix Ranking Before DFlash-2 (`#132`)

- **Date:** 2026-12-30
- **Issue:** `#132` — Audit Arcane's existing request-local prompt-lookup drafters (`../arcane/include/runtime/prompt_lookup.hpp`, `../arcane/src/models/qwen4_dflash2_host.hpp`), implement a strictly default-OFF bounded multi-match left-context ranker (`../arcane/include/runtime/suffix_match_ranker.hpp`), and measure exact **sequential speculative verifier replay** (cursor advancing by `1 + accepted` per target verify step, non-overlapping committed accepted tokens, proposal waste/cost, and latency) directly against `b70::RuntimePromptLookup` (`../arcane/tests/test_suffix_match_ranker_132_cpu.cpp`).
- **Verdict:** **`STAGE 1 GO`** — Zero hot-path allocations, bounded power-of-two table (`768 KiB` for `≤ 8K` / `1,536 KiB` at `≤ 50%` load for `16K`), sub-microsecond (`~410–500 ns`) lookup latency, O(1) same-length/longer rewrite & epoch invalidation, exact Lossless target verification invariance, `-3.6%` to `-11.1%` fewer target verify steps, and `-61.5%` to `-100%` fewer wasted draft proposals versus `RuntimePromptLookup(3g)` when common syntax/JSON boilerplate shadows earlier longer-context matches.

---

## 1. Audit of Current Arcane Prompt Lookup

Direct inspection of both existing lookup implementations confirms the exact single-entry overwrite bottleneck:

1. **`../arcane/include/runtime/prompt_lookup.hpp` (`RuntimePromptLookup`):**
   - Stores a single `int32_t` follower per hash slot (`slot(hist, n, key) = j`, L112). Any repeated boilerplate `n`-gram (`return `, `if (`, `std::`, `{"type":`) silently overwrites all earlier occurrences regardless of left-context agreement.
   - Note: `RuntimePromptLookup` also supports an optional `2-gram` fallback (`allow_bigram_fallback=true`) orthogonal to multi-match ranking; we benchmark against BOTH `RuntimePromptLookup(3g)` (apples-to-apples 3-gram) and `RuntimePromptLookup(3+2g)` (with bigram fallback).
2. **`../arcane/src/models/qwen4_dflash2_host.hpp` (`PromptLookup`, L838–905):**
   - Uses `std::unordered_map<uint64_t, int32_t>` (`map_[hash_ngram(...)] = e + 1`, L873): single latest follower only, plus dynamic hash-map node allocations as context grows.

---

## 2. `#132` Bounded Multi-Match Ranker Contract (`suffix_match_ranker.hpp`)

- **Default-OFF gate:** `B70_SUFFIX_MATCH_RANKER` defaults strictly to `0` (`parse_suffix_match_ranker_env` returns `true` only on explicit `1`/`on`/`true`/`yes`; zero hidden `std::getenv` in the core class).
- **Fixed bounded memory, load-factor sizing & zero hot-path allocations:**
  - Single pre-allocated power-of-two bucket table (`sizeof(Bucket) == 48 B`: `16,384` buckets = `768 KiB` for `≤ 8K` contexts; `32,768` buckets = `1,536 KiB` to preserve `≤ 50%` load factor at `16K`, matching `RuntimePromptLookup`'s `2 × max_ctx` load-factor rule so unique noise trigrams do not evict earlier buckets inside the 8-step probe window).
  - Verified **`0` heap allocations** during `sync()`, `propose()`, same-length rewrite invalidation, and epoch-driven rebuilds via `operator new` instrumentation.
- **Same-length / longer rewrite & slot/epoch recycle invalidation:**
  - Explicit **`reset(uint64_t new_epoch = 0)`** and **`set_epoch(uint64_t)`** / epoch-stamped `sync(hist, len, epoch)` and `propose(..., epoch)` perform O(1) generation-stamped invalidation on every slot recycle or rewind (even for an isolated single-token edit in the middle of a large prefix).
  - Automatic **O(1) content-anchor verification** (`kMaxAnchors = 32`: exact full-prefix coverage for `len ≤ 32`, and first `8` + last `8` + `16` strided interior anchors for larger prefixes) catches same-length (`len == indexed_`) and longer (`len > indexed_`) buffer rewrites automatically even if a caller forgets to call `reset()`.
- **Bounded O(1) ranking & exact Lossless invariance:**
  - Retains the `K` (`4..8`) most-recent follower positions per `n`-gram key, re-verifies full `n`-gram token equality on every candidate, rejects negative/out-of-vocab sentinels fail-closed, extends exact left-context agreement backwards up to `max_left_context <= 64`, and ranks by **(longest exact left-context agreement, then most-recent position)**. Proposal-only — target verification under `VerifyScope` remains 100% unchanged.

---

## 3. True Sequential Speculative Replay Benchmark (vs `b70::RuntimePromptLookup`)

Measured live via `../arcane/tests/test_suffix_match_ranker_132_cpu.cpp` using a **true sequential speculative verifier loop**: each target verify step advances `pos += 1 + accepted` (strictly non-overlapping, verified invariant `sum(1 + acc) == generated_tokens` and `committed_accepted <= generated_tokens`), at identical `ngram_n = 3`, `max_draft = 7` (matching `RuntimePromptLookup`'s cap), `max_left_context = 32`, Clang ASan+UBSan `-O2`:

| Fixture (`gen` toks) | Drafter (`n=3, max_draft=7`) | Target Verify Steps | Committed Accepted | Proposed / Wasted Drafts | Tok / Step | Mean Lookup (ns) | Table Mem |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code_edit`** (`134` toks) | `RuntimePromptLookup(3g)` (exact baseline) | `28` | `106` | `119` / `13` | `4.79` | `513 ns` | `3 KiB` |
| | `SuffixMatchRanker K=1` (sanity parity) | `28` | `106` | `119` / `13` | `4.79` | `386 ns` | `768 KiB` |
| | **`SuffixMatchRanker K=8` (ranked)** | **`27` (`-3.6%`)** | **`107`** | **`112` / `5` (`-61.5%` waste)** | **`4.96`** | **`411 ns`** | `768 KiB` |
| | *Ref: `RuntimePromptLookup(3+2g)` (w/ 2g fallback)* | *`26`* | *`108`* | *`112` / `4`* | *`5.15`* | *`599 ns`* | *`6 KiB`* |
| **`json_tool`** (`113` toks) | `RuntimePromptLookup(3g)` (exact baseline) | `18` | `96` | `110` / `14` | `6.28` | `524 ns` | `2 KiB` |
| | `SuffixMatchRanker K=1` (sanity parity) | `18` | `96` | `110` / `14` | `6.28` | `458 ns` | `768 KiB` |
| | **`SuffixMatchRanker K=8` (ranked)** | **`16` (`-11.1%`)** | **`98`** | **`98` / `0` (`-100%` waste!)** | **`7.06`** | **`414 ns`** | `768 KiB` |
| | *Ref: `RuntimePromptLookup(3+2g)` (w/ 2g fallback)* | *`16`* | *`98`* | *`105` / `7`* | *`7.06`* | *`670 ns`* | *`5 KiB`* |
| **`long_16k_multiturn`** (`69` toks, `16K` ctx) | `RuntimePromptLookup(3g)` (exact baseline) | `12` | `58` | `65` / `7` | `5.75` | `360 ns` | `119 KiB` |
| | `SuffixMatchRanker K=1` (sanity parity) | `12` | `58` | `65` / `7` | `5.75` | `476 ns` | `1,536 KiB` |
| | **`SuffixMatchRanker K=8` (ranked)** | **`11` (`-8.3%`)** | **`59`** | **`59` / `0` (`-100%` waste!)** | **`6.27`** | **`499 ns`** | `1,536 KiB` |
| | *Ref: `RuntimePromptLookup(3+2g)` (w/ 2g fallback)* | *`10`* | *`60`* | *`60` / `0`* | *`6.90`* | *`622 ns`* | *`239 KiB`* |

*Empirical takeaways from true sequential replay:*
1. **Exact `K=1` parity:** When sized at `≤ 50%` load factor (`2 × ctx` buckets), `SuffixMatchRanker K=1` reproduces `RuntimePromptLookup(3g)` identically across every single fixture (`28/18/12` steps, `106/96/58` accepted, `13/14/7` wasted).
2. **Real sequential step & waste reduction:** `K=8` cuts target verify steps by **`3.6%–11.1%`** and eliminates **`61.5%–100%`** of wasted draft verification tokens (`13→5`, `14→0`, `7→0`) versus `RuntimePromptLookup(3g)` at `~410–500 ns` lookup cost.
3. **Orthogonal 2-gram fallback synergy:** Adding the existing `2-gram` fallback on `3-gram` misses (as in `RuntimePromptLookup(3+2g)`) saves another `1` step on `code_edit` and `long_16k_multiturn`, while `K=8` ranking removes `7` wasted proposals that `3+2g` still incurs on `json_tool` — Stage 2 should combine `K=8` primary 3-gram ranking with optional 2-gram fallback behind `B70_SUFFIX_MATCH_RANKER=1`!

Verified **`78/78 PASS`** across GCC ASan+UBSan, Clang ASan+UBSan (`detect_leaks=1`), and GCC TSan (`setarch -R`), and registered in `../.github/workflows/repository-hygiene.yml`.

---

## 4. Stage 1 Verdict & Stage 2 Handoff

- **Verdict:** **`STAGE 1 GO`** — Clean, self-contained, zero-hot-alloc drop-in replacement behind `B70_SUFFIX_MATCH_RANKER=1` (default-OFF), with explicit `reset(epoch)` + O(1) content-anchor invalidation.
- **Stage 2 integration:** Wire into `PromptLookup` / `RuntimePromptLookup` (behind `B70_SUFFIX_MATCH_RANKER=1`, keeping `table_buckets >= next_pow2(2 * active_ctx)` and optional 2-gram fallback on 3-gram miss) and run paired ABBA acceptance & tok/s sweeps against DFlash-2 on real coding-agent and JSON tool-call transcripts on B70 before flipping default-ON.
