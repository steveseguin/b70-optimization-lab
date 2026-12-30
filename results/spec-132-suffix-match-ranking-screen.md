# Stage 1 Screen & Replay Benchmark: Multi-Match Request-Local Suffix Ranking Before DFlash-2 (`#132`)

- **Date:** 2026-12-30
- **Issue:** `#132` — Audit Arcane's existing request-local prompt-lookup drafters (`../arcane/include/runtime/prompt_lookup.hpp`, `../arcane/src/models/qwen4_dflash2_host.hpp`), implement a strictly default-OFF bounded multi-match left-context ranker (`../arcane/include/runtime/suffix_match_ranker.hpp`), and measure exact proposal hit-rate, matched-length lift, latency, and memory on deterministic code-edit, JSON-tool, and `16K` multi-turn replay fixtures (`../arcane/tests/test_suffix_match_ranker_132_cpu.cpp`).
- **Verdict:** **`STAGE 1 GO`** — Zero hot-path allocations, fixed `768 KiB` bounded memory (`16,384` buckets × `48 B` for `K=8`), sub-microsecond lookup latency, exact Lossless target verification invariance, and substantial matched-length lift over single-latest lookup wherever common syntax/JSON envelopes shadow earlier longer-context matches.

---

## 1. Audit of Current Arcane Prompt Lookup

Direct inspection of both existing lookup implementations confirms the exact single-entry overwrite bottleneck:

1. **`../arcane/include/runtime/prompt_lookup.hpp` (`RuntimePromptLookup`):**
   - Stores a single `int32_t` follower per hash slot (`slot(hist, n, key) = j`, L112). Any repeated boilerplate `n`-gram (`return `, `if (`, `std::`, `{"type":`) silently overwrites all earlier occurrences regardless of left-context agreement.
2. **`../arcane/src/models/qwen4_dflash2_host.hpp` (`PromptLookup`, L838–905):**
   - Uses `std::unordered_map<uint64_t, int32_t>` (`map_[hash_ngram(...)] = e + 1`, L873): single latest follower only, plus dynamic hash-map node allocations as context grows.

---

## 2. `#132` Bounded Multi-Match Ranker Contract (`suffix_match_ranker.hpp`)

- **Default-OFF gate:** `B70_SUFFIX_MATCH_RANKER` defaults strictly to `0` (`parse_suffix_match_ranker_env` returns `true` only on explicit `1`/`on`/`true`/`yes`; zero hidden `std::getenv` in the core class).
- **Fixed bounded memory & zero hot-path allocations:**
  - Single pre-allocated power-of-two bucket table (`sizeof(Bucket) == 48 B`, `16,384` buckets = **`768 KiB`** regardless of `K=4` or `K=8` and regardless of context length up to `256K+`).
  - Verified **`0` heap allocations** during `sync()` and `propose()` via `operator new` instrumentation.
  - O(1) generation-stamped `clear()` and bounded `kMaxProbeSteps = 8` open addressing with deterministic stalest-bucket eviction.
- **Bounded O(1) ranking per step:**
  - Retains the `K` (`4..8`) most-recent follower positions per `n`-gram key.
  - Re-verifies full `n`-gram token equality on every candidate (immune to 64-bit hash collisions), rejects negative/out-of-vocab sentinel token IDs fail-closed, extends exact left-context match backwards up to `max_left_context <= 64` (strictly `≤ 8 × 64` int comparisons), and ranks by **(longest exact left-context agreement, then most-recent position)**.
- **Exact Lossless invariance:** Proposal-only — target verification under `VerifyScope` remains 100% unchanged.

---

## 3. Deterministic CPU Replay Benchmark Results

Measured live via `../arcane/tests/test_suffix_match_ranker_132_cpu.cpp` (`ngram_n=3`, `max_draft=8`, `min_draft=2`, `max_left_context=32`, `16,384` buckets = `768 KiB`, Clang ASan+UBSan `-O2` timings):

| Fixture | `K=1` Latest-Only (`hit>=2` / `acc toks` / mean ns) | `K=4` Ranked (`hit>=2` / `acc toks` / delta) | `K=8` Ranked (`hit>=2` / `acc toks` / delta / mean ns) | Memory (`16,384` buckets) |
| --- | --- | --- | --- | ---: |
| **`code_edit`** (`6` functions, shared `if (`/`return`/`const auto&`) | `113/134` · `884` · `186 ns` | `113/134` · `884` (`+0.0%`) | **`121/134` · `948` (`+7.2%`) · `187 ns`** | `768 KiB` |
| **`json_tool`** (`6` tool envelopes, repeated schemas `0..2`) | `101/113` · `788` · `192 ns` | `101/113` · `788` (`+0.0%`) | **`110/113` · `860` (`+9.1%`) · `219 ns`** | `768 KiB` |
| **`long_16k_multiturn`** (`16K` ctx, `5` later decoy intros) | `33/69` · `255` · `200 ns` | `33/69` · `255` (`+0.0%`) | **`35/69` · `271` (`+6.3%`) · `205 ns`** | `768 KiB` |

*Empirical takeaway on `K=4` vs `K=8`:* Because common syntax/JSON envelopes often repeat `5–8` times between an earlier code block and the active edit, `K=4` evicts matches `5–6` occurrences back, whereas **`K=8` recovers `+6.3%` to `+9.1%` more accepted draft tokens at essentially identical `~200 ns` lookup latency and fixed `768 KiB` memory** (`0` hot-path heap allocations!). Verified `26/26 PASS` across GCC ASan+UBSan, Clang ASan+UBSan (`detect_leaks=1`), and GCC TSan; registered in `../.github/workflows/repository-hygiene.yml`.

---

## 4. Stage 1 Verdict & Stage 2 Handoff

- **Verdict:** **`STAGE 1 GO`** — Clean, self-contained, zero-hot-alloc `768 KiB` drop-in replacement behind `B70_SUFFIX_MATCH_RANKER=1` (default-OFF).
- **Stage 2 integration:** Wire into `PromptLookup` / `RuntimePromptLookup` (behind `B70_SUFFIX_MATCH_RANKER=1`) and run paired ABBA acceptance & tok/s sweeps against DFlash-2 on real coding-agent and JSON tool-call transcripts on B70 before flipping default-ON.
