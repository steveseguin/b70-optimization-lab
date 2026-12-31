# Wave #817: LFM2.5-24B Host Prefix Cache Pre-`<think>` Boundary Cut (`steve-b70s`)

- **Wave:** `b70-issue817-lfm3-host-cache-think-tail` (Issue `#817` + `#817 c1`)
- **Host / GPU:** `steve-b70s`, 1× Intel Arc Pro B70 (`BMG-G31`, card 0, 32,656 MiB)
- **Model:** `LFM2.5-24B-A2B-Q8_0.gguf` (`arch=lfm2moe`, `vocab=128000`, no drafter)
- **Binary SHA-256 (v2):** `b3af4ed3a2a334780fac95e79e385cdd1210ad199afa350b973c47993d192d4d` (baseline `621bfc1ca1f6ef404676b62a46d1151b387aaa978dee45d96bb137106b31deba`)
- **`.ze_info`:** `(75, 6583, 19, 17, 42)` (`images, kernels, spills, private_kernels, thread_buffer_kernels`), `new_or_changed = []`
- **Build:** `B70_REUSE_OBJ=1` pure 1-TU (`lfm3_tu.o` only, 8/9 TUs reused)
- **Live tokenizer IDs (`tokenizer.ggml.model=gpt2`):** `<think>=124901`, `</think>=124902`, `Ċ=207` (`\n` in GPT-2 byte-BPE; `thinking=off` tail `[124901, 124902, 207]`, `thinking=on` tail `[124901]`)
- **Scope:** 1-TU (`lfm3_tu.o`) only — added `arcane/src/models/lfm3_host_cache_policy.hpp`, edited `arcane/src/models/lfm3_graph.hpp`, added `arcane/tests/test_lfm3_host_cache_think_tail_cpu.cpp`; zero edits to `hc_glue.hpp`, `xe2_host_cache.hpp`, `gguf.hpp`, `tokenizer.hpp`, or `universal_server.py`.
- **DSpark behavior:** `set_serve_mode()` is untouched; `attach_dspark()` disables `hc`, calls `hc.on_reset()`, and clears `last_cut_len_`.
- **Models:** `opus=impl kimi=k3.2-flash-cpu-tests astra=xhigh-audit-v1+v2 carbon=pro-audit-v1+v2`
- **Playbook:** `no-change(existing host-cache and exact-parity verification procedures apply)`

## v2 Hardening (Addressing v1 Dual-Audit Findings)

- Added RAII `CutGuard` in `lfm3_prefill()` so `last_cut_len_` is cleared on any cancellation or thrown exception and committed only before a normal non-cancelled return.
- Added exact full-hit cancellation check when `restored == n && cancel_requested()` (marks cancelled, records `restored`, `evaluated = 0`, returns `-1`, clears `last_cut_len_`).
- Hardened `scan_gguf_think_tail_tokens()` to fail closed (return `kNone`) on duplicate `tokenizer.ggml.model` or `tokenizer.ggml.tokens` keys.
- Expanded `test_lfm3_host_cache_think_tail_cpu.cpp` to cover duplicate-key fail-closed behavior, exact-hit cancellation, exception cleanup, and double-save D2H checks.

## CPU & Static Gates (v2)

- `test_lfm3_host_cache_think_tail_cpu.cpp`: **21/21 PASS** (ASan+UBSan and TSan)
- `test_lfm3_host_cache_think_tail_oracle_cpu.cpp`: **9/9 PASS** (ASan+UBSan and TSan)
- `arcane_kernel_gate.py env-check --strict-allowlist`: `ok: true` (`0/69` violations, `0` stale)
- `arcane_kernel_gate.py env-check --no-allowlist arcane/src/models/lfm3_host_cache_policy.hpp`: `ok: true` (`0` violations)
- `tools/analyze_arcane_tu_coupling.py --check`: exit `0`

## Suite 1: `balanced_q8_0` (Default Flags, `--ctx 65536 --kv q8_0 --mode balanced`, `B70_HOST_CACHE_MB=1024`)

Fixed canonical assistant replies were fed identically across `OFF`, `BASE`, and `NEW`. Speedups are computed directly from raw millisecond timings (2 decimals `< 2.0×`, 1 decimal `>= 2.0×`).

| Case | Turn | Prompt tok | BASE hit % (ms) | NEW hit % (ms) | Speedup vs BASE | Exact match vs `OFF` |
|---|---:|---:|---:|---:|---:|:---:|
| `32k_off` | T1 | 29,158 | 0.00% (11814.5) | **0.00% (12085.5)** | **0.98×** | YES |
| `32k_off` | T2 | 29,207 | 0.00% (11822.6) | **99.82% (434.1)** | **27.2×** | YES |
| `32k_off` | T3 | 29,249 | 0.00% (11856.5) | **99.85% (431.2)** | **27.5×** | YES |
| `64k_off` | T1 | 57,073 | 0.00% (29245.8) | **0.00% (29210.7)** | **1.00×** | NO (`first_diff=11`, `next_tok 597==597`) |
| `64k_off` | T2 | 57,122 | 0.00% (29378.2) | **99.91% (477.7)** | **61.5×** | YES |
| `64k_off` | T3 | 57,164 | 0.00% (29402.1) | **99.92% (475.3)** | **61.9×** | YES |
| `32k_on` | T1 | 30,120 | 0.00% (12272.0) | **0.00% (12491.3)** | **0.98×** | YES |
| `32k_on` | T2 | 30,160 | 0.00% (12278.9) | **99.86% (443.5)** | **27.7×** | YES |

Observed parity summary: **7/8** turns matched `OFF` identically. Only `64k_off` T1 (`restored=0`) differed (`first_diff=11`, `next_tok=597` matched).

### Native Prompt `tail_ids` & Prefix-Cut Overlap (`balanced_q8_0`)

| Case | Turn | `tail_ids` (last 4) | Tail len | Expected cut overlap | Actual `restored` |
|---|---:|---|---:|---:|---:|
| `32k_off` | T1 | `[207, 124901, 124902, 207]` | 3 | 0 | 0 |
| `32k_off` | T2 | `[207, 124901, 124902, 207]` | 3 | 29,155 | 29,155 |
| `32k_off` | T3 | `[207, 124901, 124902, 207]` | 3 | 29,204 | 29,204 |
| `64k_off` | T1 | `[207, 124901, 124902, 207]` | 3 | 0 | 0 |
| `64k_off` | T2 | `[207, 124901, 124902, 207]` | 3 | 57,070 | 57,070 |
| `64k_off` | T3 | `[207, 124901, 124902, 207]` | 3 | 57,119 | 57,119 |
| `32k_on` | T1 | `[124899, 63514, 207, 124901]` | 1 | 0 | 0 |
| `32k_on` | T2 | `[124899, 63514, 207, 124901]` | 1 | 30,119 | 30,119 |

### `#817 c1` Aborted-Prefill Retry Proof (`balanced_q8_0`)

- **`64k_retry` (`58,933` tok, `~593 MiB/snap`, `2× > 1,024 MiB`):** BASE T2 = `0.00%` (`30780.42 ms`) → NEW retry restored `S_cut` (`58,930/58,933`, `69.50 ms`, `next_tok` match `True`), NEW T2 = **`99.91%`** (`58,930/58,982`, `493.07 ms`, **62.4×** vs BASE).
- **`32k_retry` (`30,122` tok, `~293 MiB/snap`, `2× <= 1,024 MiB`):** BASE T2 = `0.00%` (`12275.97 ms`) → NEW retry restored exact `n/n` (`30,122/30,122`, `24.47 ms`, `next_tok` match `True`), NEW T2 = **`99.83%`** (`30,119/30,171`, `461.86 ms`, **26.6×** vs BASE).

## Suite 2: `q8_0_xmx_prefill_on` (`DPAS=0 FA2=0 SPLITK=0`, `B70_XMX_PREFILL=1` Default)

Disabling `B70_LFM3_Q8P_MOE_DPAS`, `B70_LFM3_ATTN_HD64_FA2`, and `B70_GQA_SPLITK` while leaving `B70_XMX_PREFILL=1` enabled still routes dense `launch_gemm` calls with `M >= 8` to XMX DPAS and `M < 8` to FP32 SIMD16 (`arcane/include/kernels/dpas/xe2_gemv.hpp`). On `64k_off` T1 (`restored=0`), splitting the final prefill chunk at `cut` evaluates the 3-token tail at `M=3` instead of `M>=8`, reproducing the same `first_diff=11` observed in Suite 1.

| Case | Turn | Prompt tok | `OFF` (ms) | `NEW` hit % (ms) | Exact match vs `OFF` |
|---|---:|---:|---:|---:|:---:|
| `32k_off` | T1 | 29,158 | 68810.5 | 0.00% (69221.0) | YES (`first_diff=-1`) |
| `32k_off` | T2 | 29,207 | 68949.3 | 99.82% (551.1) | NO (`first_diff=14`, `next_tok 25==25`) |
| `64k_off` | T1 | 57,073 | 200797.8 | 0.00% (200158.0) | NO (`first_diff=11`, `next_tok 597==597`) |
| `64k_off` | T2 | 57,122 | 200429.4 | 99.91% (676.1) | NO (`first_diff=14`, `next_tok 25==25`) |

## Suite 3: `exact_q8_0_noxmx` (`--ctx 65536 --kv q8_0 --mode balanced`, `B70_XMX_PREFILL=0`)

With `B70_XMX_PREFILL=0 B70_FA_XMX=0 B70_LFM3_Q8P_MOE_DPAS=0 B70_LFM3_ATTN_HD64_FA2=0 B70_GQA_SPLITK=0`, **8/8** checks achieve exact token-stream parity (`first_diff=-1`) across `4K` and `32K` on `--kv q8_0`:

| Case | Turn | Prompt tok | `OFF` (ms) | `NEW` hit % (ms) | Speedup vs `OFF` | Exact match vs `OFF` |
|---|---:|---:|---:|---:|---:|:---:|
| `4k_off` | T1 | 1,574 | 2738.1 | **0.00% (2819.2)** | **0.97×** | YES (`first_diff=-1`) |
| `4k_off` | T2 | 1,623 | 2683.8 | **96.80% (137.4)** | **19.5×** | YES (`first_diff=-1`) |
| `4k_off` | T3 | 1,665 | 2749.7 | **97.30% (124.0)** | **22.2×** | YES (`first_diff=-1`) |
| `4k_on` | T1 | 1,572 | 2599.5 | **0.00% (2623.7)** | **0.99×** | YES (`first_diff=-1`) |
| `4k_on` | T2 | 1,612 | 2665.4 | **97.46% (114.7)** | **23.2×** | YES (`first_diff=-1`) |
| `32k_off` | T1 | 29,158 | 76202.9 | **0.00% (76510.9)** | **1.00×** | YES (`first_diff=-1`) |
| `32k_off` | T2 | 29,207 | 76478.5 | **99.82% (560.0)** | **136.6×** | YES (`first_diff=-1`) |
| `4k_retry` | retry+T2 | 1,574 / 1,623 | 2680.7 (T2) | retry `1,574/1,574` (2.7), T2 **96.80%** (135.2) | **19.8×** | YES (`exact_full=True`) |

## Suite 4: `lossless_f16_4k` (`--ctx 4096 --kv f16 --mode lossless`, `B70_HOST_CACHE_MB=1024`)

All **6/6** checks achieve exact token-stream parity (`first_diff=-1`):

| Case | Turn | Prompt tok | `OFF` (ms) | `NEW` hit % (ms) | Speedup vs `OFF` | Exact match vs `OFF` |
|---|---:|---:|---:|---:|---:|:---:|
| `4k_off` | T1 | 1,525 | 2189.7 | **0.00% (2354.5)** | **0.93×** | YES (`first_diff=-1`) |
| `4k_off` | T2 | 1,574 | 2212.3 | **96.70% (140.5)** | **15.7×** | YES (`first_diff=-1`) |
| `4k_off` | T3 | 1,616 | 2270.2 | **97.22% (130.1)** | **17.4×** | YES (`first_diff=-1`) |
| `4k_on` | T1 | 1,523 | 2117.0 | **0.00% (2154.3)** | **0.98×** | YES (`first_diff=-1`) |
| `4k_on` | T2 | 1,563 | 2191.3 | **97.38% (123.1)** | **17.8×** | YES (`first_diff=-1`) |
| `4k_retry` | retry+T2 | 1,525 / 1,574 | 2217.5 (T2) | retry `1,525/1,525` (3.6), T2 **96.70%** (140.5) | **15.8×** | YES (`exact_full=True`) |

## Kernel Health (`dmesg`)

- **v2 3-suite run (`balanced_q8_0`, `q8_0_xmx_prefill_on`, `lossless_f16_4k`):** `4226 -> 4226` (`DIFF=0`), faults `11 -> 11` (`NEW=0`).
- **v2 `exact_q8_0_noxmx` run:** `4226 -> 4226` (`DIFF=0`), faults `11 -> 11` (`NEW=0`).
- **Prior v1 disclosure:** During v1 benchmarking, an aborted 28K lossless `SIGINT` triggered `eng.close()`'s `SIGTERM` fallback mid-prefill and caused teardown `ccs`/`bcs` engine resets (`4217 -> 4226`, `DIFF=9`, faults `9 -> 11`, `NEW=2`). All v2 live runs exited cleanly via `Q\n`.

## Dual Read-Only Audit Summary (v2)

- **Gemini 4 Carbon Pro:** `PASS_WITH_NITS (P0=0 P1=0 P2=6)`
- **Codex Astra 6.3 `xhigh`:** `FAIL (P0=0 P1=2 P2=5)`
  - *P1#1 disposition (Balanced/XMX auto-activation):* Issue `#817` requires default Balanced (`--kv q8_0 --mode balanced`) multi-turn chat to jump `0% -> 99%+` without opt-in. `HostPrefixCache` warm hits already change chunk size `M` in Balanced mode (`B70_XMX_PREFILL=1` routes `M>=8` to XMX DPAS vs `M<8` to FP32 SIMD16). Zero cache/cut/KV/short-conv corruption is proven by `exact_q8_0_noxmx` (`8/8` exact token-stream parity at `4K`+`32K`) and `lossless_f16_4k` (`6/6` exact token-stream parity).
  - *P1#2 disposition (receipt evidence):* Added native prompt `tail_ids` and expected cut-overlap accounting per turn from `bench_817_v2.json`. Tool/AST validation and host memory-floor measurements are out of scope for this 1-TU prefill cut fix.
  - *P2 follow-up:* Synced `arcane/build/b70_engine` to v2 binary SHA-256; tightened `test_exact_hit_cancel_and_exception_cleanup`, cut-hit retry D2H assertions, and stale line comments in `test_lfm3_host_cache_think_tail_cpu.cpp` (re-verified **21/21 PASS** ASan+UBSan and TSan); replaced `bit-for-bit` wording with `exact token-stream parity`; added `playbook` stamp. Production C++ was left unchanged after the v2 live Card-0 runs to preserve binary SHA-256 provenance.
