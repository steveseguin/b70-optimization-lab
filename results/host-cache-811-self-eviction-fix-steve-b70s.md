# Wave #811: Host Prefix Cache Self-Eviction Fix (`steve-b70s`)

- **Wave:** `b70-issue811-host-cache-self-eviction-fix` (Issue `#811`)
- **Host / GPU:** `steve-b70s`, 1× Intel Arc Pro B70 (`BMG-G31`, card 0, 32,656 MiB)
- **Binary SHA-256:** `97bc6cbf90d46d317c81b97cb7c19046b8a291d0519b9dcf5d21a5a31d7ef659` (baseline `b3af4ed3a2a334780fac95e79e385cdd1210ad199afa350b973c47993d192d4d`; dual-install synced)
- **`.ze_info`:** `(75, 6583, 19, 17, 42)` (`images, kernels, spills, private_kernels, thread_buffer_kernels`), `new_or_changed = []`
- **Models:** `opus=impl kimi=k3.2-flash-tests+bench astra=xhigh-audit-v1+v2+v3 carbon=pro-audit-v1+v2+v3`
- **Playbook:** `no-change(existing protected_prefix_len and host-cache verification procedures apply)`

## Summary of Changes

Reused existing `HostPrefixCache::prepare_slot` / `insert` and `ram_integrity::insert_with_digests` `protected_prefix_len` plumbing (zero edits to `xe2_host_cache.hpp`, `ram_integrity.hpp`, or forbidden files) across 8 headers: `hc_glue.hpp`, `dense_graph.hpp`, `muse_glimmer_graph.hpp`, `deepseek41_graph.hpp`, `gemma4_graph.hpp`, `qwen35_graph.hpp`, `mla_moe_graph.hpp`, and `lfm3_graph.hpp`.

- Tracked `last_prompt_snapshot_len` (`hc_last_prompt_snapshot_len_` on Muse) with RAII `PromptProtectGuard` clearing on cancel/exception and committing only on normal non-cancelled return.
- Added exact-hit cancellation checks, mode-change clears, `B70_HOST_CACHE_STATS` `req_done` reporting including `skips_protected` and `prot_len`, and `finish_request()` protection (preserving `last_lcp_snapshot_len_` / `last_cut_len_` precedence on DeepSeek-V4.1 and LFM3).
- **Amendment A (sampled-prompt retry dedup):** Added optional `bool* already_present = nullptr` using `skips_oversize`/`skips_protected` deltas around `prepare_slot` (zero `hits`/`misses` pollution) so resending an already-cached sampled prompt (`lookup_n = n - 1`) retains prompt protection at length `n`.

## CPU & Static Gates

- `test_gemma4_w23c_exact_prefix_257.py`: **PASS**
- `test_lfm3_shortconv_and_dense_safety.py`: **PASS**
- `test_host_cache_self_eviction_cpu.cpp` (Wave FE `#811` oracle): **PASS** (ASan+UBSan and TSan)
- `test_issue811_host_cache_protection_cpu.cpp` (Muse + sidecar + vision epoch, DeepSeek Turn-1/LCP, `ChecksSnapshots`/`PromptProtectGuard`, Gemma4 `hc_term_h_`, Qwen3.5/LFM3, edge cases, negative mutations, 4-thread concurrent lookup/verify, `sampled_prompt_retry_dedup_already_present`, `v2_gemma_dsv_lfm3_edge_contracts`): **PASS** (ASan+UBSan and TSan)
- `test_dsv41_w25b_lcp_split_cpu.cpp`: **`96,341` checks, `0` failures** (ASan+UBSan; single-threaded, 0 threads)
- `test_lfm3_host_cache_think_tail_cpu.cpp`: **`21/21 PASS`** (ASan+UBSan and TSan)
- `env-check --strict-allowlist`: `ok: true` (`0/69` violations, `0` stale); `tools/analyze_arcane_tu_coupling.py --check`: `Boundary violations (0)`; `git diff --check`: clean

## Live Card-0 Verification (`dmesg 4224 -> 4224 DIFF=0`, Faults `11 -> 11 NEW=0`)

Live weights note: Muse-Glimmer-1.5 GGUF is not mounted locally on `steve-b70s` (dangling symlink to unmounted external storage) and DeepSeek-V4.1 504K EP6 runs on `steve-TURIND8-2L2T`. Proofs below ran on `Qwen3-4B-Q4_K_M.gguf` (`DenseGraph` + `ChecksSnapshots` + `ram_integrity` sidecar) and `Qwen3.5-9B-Q8_0.gguf` (`Qwen35Graph` + `hc_glue`) using 3-turn reasoning-stripped prompts from `arcane_tokenizer` (64 greedy tokens/turn). Speedups are computed directly from raw millisecond timings (2 decimals `< 2.0×`, 1 decimal `>= 2.0×`).

| Suite | Budget (MiB) | Turn | BASE hit % (ms) | NEW hit % (ms) | Speedup vs BASE | `NEW` `skips_protected` / `entries` / `evictions` / `finish_keep_ms` | Exact token-stream vs `OFF` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `qwen3_4b__balanced__kvq8_0` | tight (472) | T1 | 0.00% (3422.67) | **0.00% (3428.14)** | **1.00×** | `1` / `1` / `0` / `0.00` | YES |
| `qwen3_4b__balanced__kvq8_0` | tight (472) | T2 | 0.00% (3485.85) | **98.53% (438.49)** | **7.9×** | `2` / `1` / `1` / `0.00` | YES |
| `qwen3_4b__balanced__kvq8_0` | tight (472) | T3 | 0.00% (3598.36) | **98.57% (438.18)** | **8.2×** | `3` / `1` / `2` / `0.00` | YES |
| `qwen3_4b__balanced__kvq8_0` | generous (944) | T1 | 0.00% (3431.81) | **0.00% (3431.28)** | **1.00×** | `0` / `2` / `0` / `229.96` | YES |
| `qwen3_4b__balanced__kvq8_0` | generous (944) | T2 | 98.53% (436.00) | **98.53% (432.14)** | **1.01×** | `0` / `2` / `2` / `258.12` | YES |
| `qwen3_4b__balanced__kvq8_0` | generous (944) | T3 | 98.57% (440.25) | **98.57% (434.13)** | **1.01×** | `0` / `2` / `4` / `264.01` | YES |
| `qwen3_4b__lossless__kvf16` | tight (883) | T1 | 0.00% (3825.97) | **0.00% (3844.27)** | **1.00×** | `1` / `1` / `0` / `0.00` | YES |
| `qwen3_4b__lossless__kvf16` | tight (883) | T2 | 0.00% (3906.96) | **98.53% (748.25)** | **5.2×** | `2` / `1` / `1` / `0.00` | YES |
| `qwen3_4b__lossless__kvf16` | tight (883) | T3 | 0.00% (4056.37) | **98.57% (760.73)** | **5.3×** | `3` / `1` / `2` / `0.00` | YES |
| `qwen3_4b__lossless__kvf16` | generous (1766) | T1 | 0.00% (3842.07) | **0.00% (3842.51)** | **1.00×** | `0` / `2` / `0` / `437.38` | YES |
| `qwen3_4b__lossless__kvf16` | generous (1766) | T2 | 98.53% (730.11) | **98.53% (725.13)** | **1.01×** | `0` / `2` / `2` / `503.39` | YES |
| `qwen3_4b__lossless__kvf16` | generous (1766) | T3 | 98.57% (744.15) | **98.57% (742.14)** | **1.00×** | `0` / `2` / `4` / `497.00` | YES |
| `qwen35_9b__balanced__kvq8_0` | tight (169) | T1 | 0.00% (3354.83) | **0.00% (3354.22)** | **1.00×** | `1` / `1` / `0` / `0.00` | YES |
| `qwen35_9b__balanced__kvq8_0` | tight (169) | T2 | 0.00% (3377.01) | **98.52% (159.02)** | **21.2×** | `2` / `1` / `1` / `0.00` | YES |
| `qwen35_9b__balanced__kvq8_0` | tight (169) | T3 | 0.00% (3396.81) | **98.56% (158.44)** | **21.4×** | `3` / `1` / `2` / `0.00` | YES |
| `qwen35_9b__balanced__kvq8_0` | generous (338) | T1 | 0.00% (3359.84) | **0.00% (3353.90)** | **1.00×** | `0` / `2` / `0` / `65.63` | YES |
| `qwen35_9b__balanced__kvq8_0` | generous (338) | T2 | 98.52% (162.60) | **98.52% (156.27)** | **1.04×** | `0` / `2` / `2` / `73.53` | YES |
| `qwen35_9b__balanced__kvq8_0` | generous (338) | T3 | 98.56% (162.38) | **98.56% (157.65)** | **1.03×** | `0` / `2` / `4` / `73.28` | YES |
| `qwen35_9b__lossless__kvf16` | tight (263) | T1 | 0.00% (3334.12) | **0.00% (3329.04)** | **1.00×** | `1` / `1` / `0` / `0.00` | YES |
| `qwen35_9b__lossless__kvf16` | tight (263) | T2 | 0.00% (3386.70) | **98.52% (196.85)** | **17.2×** | `2` / `1` / `1` / `0.00` | YES |
| `qwen35_9b__lossless__kvf16` | tight (263) | T3 | 0.00% (3415.10) | **98.56% (203.17)** | **16.8×** | `3` / `1` / `2` / `0.00` | YES |
| `qwen35_9b__lossless__kvf16` | generous (525) | T1 | 0.00% (3326.84) | **0.00% (3320.47)** | **1.00×** | `0` / `2` / `0` / `97.74` | YES |
| `qwen35_9b__lossless__kvf16` | generous (525) | T2 | 98.52% (204.04) | **98.52% (196.38)** | **1.04×** | `0` / `2` / `2` / `112.31` | YES |
| `qwen35_9b__lossless__kvf16` | generous (525) | T3 | 98.56% (200.92) | **98.56% (199.44)** | **1.01×** | `0` / `2` / `4` / `112.59` | YES |

Every single turn across all 4 suites and all 5 arms (`OFF`, `BASE_tight`, `NEW_tight`, `BASE_generous`, `NEW_generous` — **60/60 turns**) matched `OFF` identically (`exact token-stream parity`, zero `next_tok` or generated-token diffs), and every process exited gracefully via `Q\n` (`exit_code=0`, `bench_811.py` RC=0). Under tight budgets (`1× snap <= cap < 2× snap`), `BASE` had `0.00%` warm hit rate due to self-eviction on T2/T3 in all 4 suites, while `NEW` achieved **`98.52%–98.57%`** warm hits with `skips_protected=1→2→3`, `entries=1`, `evictions=0→1→2` (clean prompt turnover only), and `finish_keep_ms=0.00 ms`. Generous budgets kept `entries=2`, `skips_protected=0` (zero regression).
