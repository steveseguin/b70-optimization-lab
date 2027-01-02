# K14 Reference Kit — Common-Vocab MTP Drafting (`MTP_VOCAB=65536`, Locale-Safe) + `CoPyro` Bounded Suffix Matcher

**License:** MIT-0 (`SPDX-License-Identifier: MIT-0`)  
**Standard:** Pure freestanding ISO C99 — zero heap (`malloc`/`calloc`/`realloc`/`free`), zero `libm`, zero libc headers (`<stddef.h>`, `<stdint.h>`, `<limits.h>` only), clean `nm -u` under `-ffreestanding -fno-stack-protector -O2`.  
**Namespace:** `k14_` / `K14_` (collision-free with sibling reference kits such as `k10s_`).  
**Backlog ticket:** `K14` (`BACKLOG_2027.md`) and `NODE_FLAG_COPY_SUFFIX` hook (`research/spec_dmtp_d3tree_and_gpu_sampler.md:74,92`).

---

## Contents

| File | Purpose |
| :--- | :--- |
| `k14_vocab_copyro.h` | Public freestanding C99/C++17 header, bounds constants, status codes, structs, and API contracts. |
| `k14_vocab_copyro.c` | Implementation of locale/script safety detector, common-vocab mapper/drafter/verifier (`ndiff = 0`), and `CoPyro` bounded suffix matcher. |
| `test_k14_vocab_copyro.c` | Host verification suite (`4,033` checks covering fail-closed errors, max `262144`/`65536` vocab, script auto-disable, RFC 3629 streaming UTF-8, `ndiff = 0` equivalence, ring wraparound, 1-bit collision rejection, probe cap, and DMTP attachment). |
| `README.md` | Build, verification, architecture, and `[MODEL_ASSUMPTION]` timing notes. |

---

## Build & Verification Commands

All commands tested on GCC 13.3.0 (Ubuntu 24.04):

```sh
# 1. Strict C99 + ASan + UBSan at -O0, -O2, -O3
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
      -ffp-contract=off -fsanitize=address,undefined "$OPT" \
      k14_vocab_copyro.c test_k14_vocab_copyro.c -o "/tmp/test_k14_${OPT#-}"
  "/tmp/test_k14_${OPT#-}"
done

# 2. C++17 header compatibility check
printf '#include "k14_vocab_copyro.h"\nint main() { return (int)K14_OK; }\n' > /tmp/k14_cpp_check.cpp
g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
    -I. /tmp/k14_cpp_check.cpp -c -o /tmp/k14_cpp_check.o

# 3. Freestanding zero-dependency object check (must print empty output)
gcc -std=c99 -ffreestanding -fno-stack-protector \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
    -ffp-contract=off -O2 -c k14_vocab_copyro.c -o /tmp/k14_fs.o
nm -u /tmp/k14_fs.o
```

Verified result:
- `GCC -O0 / -O2 / -O3` (ASan+UBSan): `4033 checks run, 0 failed`
- `g++ -std=c++17`: clean compile, 0 warnings
- `nm -u k14_fs.o` (`-ffreestanding -fno-stack-protector -O2`): empty (0 undefined symbols)

---

## Design Overview

### 1. Common-Vocab MTP Drafting & Locale Safety (`MTP_VOCAB <= 65536`, `V <= 262144`)
- **Bijection map (`k14_vocab_init`):** Caller supplies `compact_to_full[C]` and workspace `full_to_compact_ws[V]` (zero malloc). Rejects `0`, out-of-range, `C > 65536`, `V > 262144`, `C > V`, and duplicates. On error, `map->initialized` is cleared to `0` so stale contexts fail closed; if `compact_to_full` contains an out-of-range ID, `full_to_compact_ws` is never touched.
- **Deterministic locale/script auto-disable (`k14_locale_*`):**
  - Incremental streaming RFC 3629 UTF-8 decoder (`utf8_pend[4]` handles split multi-byte characters across chunks, rejects overlongs, UTF-16 surrogates `U+D800..U+DFFF`, and codepoints `> U+10FFFF`, and re-syncs byte-by-byte after corrupt bytes).
  - Classifies **CJK**, **Hangul**, **Kana**, **Arabic** (excluding BOM `U+FEFF`), **Cyrillic**, and **Indic** via exact Unicode ranges (no lookup tables, zero heap).
  - Auto-disables (default latched until `k14_locale_reset()`) when:
    - named script count `>= 4` OR `>= 2.0%` (`20 permille`),
    - general non-ASCII (`>= U+0080`) density `>= 8.0%` (`80 permille`) after `16` codepoints (catches Thai/Greek/Hebrew/Emoji while allowing occasional English `—`/`→`/curly quotes),
    - invalid UTF-8 byte count `>= 1` (fail-safe against GBK/Shift-JIS/Big5/Win-1251),
    - consecutive OOV token misses `>= 3` OR OOV rate `>= 15.0%` after `16` tokens.
  - Once disabled, compact-length drafting (`len == C < V`) strictly returns `K14_ERR_LOCALE_DISABLED` and leaves destination buffers untouched; callers must fall back to full-vocab length `V` (`used_common_vocab = 0`).
- **Exact full-vocab verification (`ndiff = 0`):**
  - `k14_mtp_draft_greedy` / `k14_mtp_draft_topk` break ties by lowest `full_token_id` and canonicalize `-0.0f` to `+0.0f`. Any `NaN` returns `K14_ERR_NAN_LOGIT` without touching outputs.
  - `k14_verify_greedy_exact` always scans the entire full vocabulary `[0, V)`, guaranteeing `ndiff = 0` bit-identical greedy output regardless of draft misses or OOV winners.
  - `k14_verify_reject_step` handles `T > 0` speculative rejection with clamped `u in [0.0f, 0x1.fffffep-1f]` (`0x3F7FFFFFu`); `q_draft == 0.0f` (OOV token) always rejects safely without division by zero.

### 2. `CoPyro` Bounded Suffix Matcher (Caller Workspace, Zero `malloc`)
- **Ring + fixed-way table:** Power-of-two `ring_tokens[ring_cap]` (`16..65536`) plus `num_buckets * bucket_ways` table of 16-byte `k14_copyro_entry_t { uint64_t hash; uint64_t end_pos_plus1; }`.
- **Rolling hash:** Odd golden-ratio polynomial hash mod `2^64` updated in `O(1)` per pushed token, with SplitMix64 avalanche for bucket indexing.
- **Ring-wraparound safety:** Monotonic 64-bit `total_written` rejects stale entries (`gram_start < valid_start`) and non-continuable tail self-matches (`end_pos + 1 >= total_written`) without dangling pointers or wraparound resurrection.
- **Collision safety & O(1) bound:** Never trusts hash equality alone; verifies all `ngram_k` tokens directly against `ring_tokens` (counting `collision_rejects`), extends backward up to `max_ctx_cmp` (`<= 64`) to prefer longer context matches (breaking ties by most recent `end_pos`), and enforces `probes_used <= max_probes` (`<= 64`).
- **DMTP/D3Tree ABI hook:** Proposals set `node_flags = K14_NODE_FLAG_COPY_SUFFIX` (`0x02u`, matching `D3Node.flags` bit 1). `k14_copyro_attach_dmtp` anchors under `T_1` (depth `2..`, skipping duplicate `tokens[0]`) when `T_1` matches, or under root `A` (depth `1..`) otherwise.

---

## `[MODEL_ASSUMPTION]` Timing & Footprint Notes (No Fabricated Silicon Claims)

This kit contains **no measured GPU/CPU silicon benchmarks**. Reference figures below strictly separate cited research documents from analytical `[MODEL_ASSUMPTION]` estimates:

- **Cited external research (`research/competitor_inferzero_llamacpp.md`):** `MTP_VOCAB=65536` (~25% of 202K–248K `lm_head`s, ~69–140 MB VRAM) cited `+9–10%` decode on Pro B70 Qwen4 and `+13–22%` on 140V-class on English/code, while regressing Chinese CJK (`31.6 -> 26.7 t/s`) — motivating the locale/OOV auto-disable gate.
- **Cited paper (`CoPyro`, `arXiv:2611.27217v1`, via `research/kernel_and_hybrid_optimizations.md`):** `+2.2–5.1%` code-edit acceptance at `0.24 ms` cited overhead.
- **`[MODEL_ASSUMPTION]` C99 matcher footprint & lookup budget:**
  - `ring_cap = 4096` (`16 KiB`) + `1024 buckets × 4 ways × 16 B` (`64 KiB`) = **`80 KiB`** workspace (fits L2 cache). One 4-way bucket is `64 B` (one cache line).
  - With defaults `max_probes = 16`, `max_ctx_cmp = 16`, `ngram_k = 4`, lookup work is strictly bounded at `O(1)` (`<= 16` slot probes, `<= 16` token compares per hit) — estimated **`~0.2–2.0 µs`** CPU host lookup `[MODEL_ASSUMPTION]`, leaving headroom below `BACKLOG_2027.md` K14's `< 0.3 ms` acceptance gate. Actual host/device latency must be measured on target hardware before claiming receipts.
