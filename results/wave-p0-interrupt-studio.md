# Wave-P0 — Out-of-Band `X` Pipe Interrupt, Seq-Isolated Stdin Reader, Exact-`tx` `send_cancel` & Live-VRAM `KP` Prefix Retention (Phase 0 of Arcane Multi-Model Studio Roadmap)

- Date: 2026-12-29 (UTC)
- Host: `steve-b70s` (`1× Intel Arc Pro B70`, Card 0 `0000:43:00.0`, `32 GiB` VRAM, `128 GiB` host RAM)
- Scope: Phase 0 of the Arcane Multi-Model Studio, Swarm & Bare-Metal Zero-Dependency Voice/Translation Roadmap — zero-dependency cooperative cancellation and warm-prefix reuse for `--serve` workers and `universal_server.py`.
- models: opus=impl(C++/py-fixes) kimi=impl(py/harness/receipt) astra=audit-xhigh(PASS) carbon=scout+audit(PASS)
- playbook: updated(playbook/PATTERNS.md)
- Receipts: `results/wave-p0-interrupt-studio.md` and `results/wave-p0-interrupt-studio.json` (raw live run: `/tmp/wave_p0/live/wave_p0_cancel_receipt.json`)

## Summary (Honest Verdict)

- **Functional verification: `PASS`.** Cooperative cancellation (`X`), `g2_cancel` mid-decode cancel, live-VRAM `KP` prefix retention, divergent host-cache suffix prefill, `20/20` cancel-resoak + EOF drain, and exact output SHA parity all passed on Card 0 under `--mode lossless` (full 16-bit KV) for both `qwen35-4b` and `muse-glimmer-30b` (`GSQ-RCO-IQ3_XXS`), on both `raw` and `worker` backends.
- **`raw_harness_overall_ok: false` (`overall_ok: false`, `passed=10`, `failed=18`, `skipped=0`) is recorded honestly and not overridden.** All 18 non-passing rows are wall-clock budget collisions with real **Lossless `1-chunk` prefill compute floors**, not functional failures:
  - 16 `prefill_chunk_cancel` rows fail solely on `lat_ok=false` against a hardcoded `60 ms` chunk-cancel budget, while every functional flag passes (`fed_n_ok=true` for `fed_n=4096`, `eval_ok=true` with `eval==64` or `eval==128`, `cancelled_ok=true`, `cancelled_reply=true`, `wire_mode_ok=true`, `synced=true`).
  - 2 `prefix_retention` rows on `muse-glimmer-30b` (`raw` and `worker`) fail solely on `ttft_ok=false` for `divergent_host_cache` against a hardcoded `250 ms` TTFT budget for a `176`-token Lossless suffix (`ttft=751.049 / 743.3 ms`), while `restored=224`, `eval=176`, `restore_ms=11.72 / 11.87 ms`, and `sha_exact=true` all hold.
- **GPU & process hygiene clean:** `TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0, stdout=0)`, `faults_clean=true`, `journal_ok=true`, `unreaped_processes=false`, `unsuccessful_teardowns=0`, `leftover_processes=0`, `aborted=false`, `interrupted=false`. No model server left running.

## Mechanism Shipped

- **Out-of-band `X` pipe interrupt (`arcane/tools/serve_stdin_reader.hpp`):** a dedicated host reader thread consumes the `--serve` stdin pipe while the main engine thread is blocked in prefill/decode. A bare `X` line sets the atomic cancel flag immediately (advertised via `cancel=1` in `@@CAP`; swallowed when `cancel=0`).
- **Seq-isolated stdin reader:** every non-empty, non-`X` command line gets a monotonically increasing sequence number; `X` cancels only commands received *before* it (`cancel_target_seq >= active_seq`), never commands arriving after it. An `X` arriving while idle names only already-finished commands and has no effect on the next request.
- **Exact-`tx` `send_cancel` (`arcane/serve/universal_server.py`):** `send_cancel(timeout, tx_id=None)` captures `expected_tx` before waiting on locks, uses one absolute deadline for lock waits and pipe write, serializes through `_tx_lock` (independent of `self.lock`, so it never queues behind a running transaction), re-checks `_active_tx == expected_tx` before writing, writes `b"X\n"` at most once (`_cancel_sent` latch; failed write latches `_cancel_write_failed`), and never retires the worker from an external thread. Prefill `on_prefill(cached_tokens)` callback is guarded *after* `cached_tokens` is computed.
- **Final-chunk cancel recheck & live-VRAM `KP` prefix retention (`arcane/src/engine.hpp`):** both `prefill()` and `prefill_append()` (`KP`) poll `cancel_requested()` at loop entry **and again after the loop** (catching an `X` during the last chunk), rewind sampling history to committed rows only, and keep committed KV live (`cur_pos == restored + evaluated`). `KP` evaluates the suffix behind live VRAM rows `[0, orig_pos)` with **no reset, no host-cache lookup, and no snapshot**, reporting `restored=orig_pos`, `restore_ms=0.0` on pure VRAM continuation and `cancelled=1` on partial prefill while keeping the pipe synced.

## Binary, `.ze_info` & Protected Scope

- **Dual-installed binary:** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` (`arcane/build/arcane -> b70_engine` symlink preserved). SHA-256 re-verified on disk at both paths in close-out: **`bcadac9506cf31522fe2f0638af5ef947a0cf19c4d237be6c3b968dd9ca87fbe`**.
- **`.ze_info --baseline` vs Wave-2AV:** `images=71 (+0)`, `kernels=6421 (+7 from upstream Wave-69 cff45a5ee2)`, `spills=19 (+0)`, `private=17 (+0)`, `tb=42 (+0)`, `new_or_changed=[]`.
- **Protected files untouched:** all **33** tracked `deepseek41_*.hpp` files unchanged (`0` Git changes); `mla_moe_tu.o` untouched in source (rebuilt only via the `ARCANE_PACK_ABI_ID` dependency on `model_graph.hpp` / Wave-69 shared base-class layout change).

## Audits

- **Carbon Pro (`ba8d4798`):** `P0=0 P1=0 P2=0` — **`VERDICT: PASS`**.
- **Codex Astra 6.3 `xhigh` (`task-22095`):** `P0=0 P1=0 P2=1` — **`VERDICT: PASS`**. The single remaining P2 (`@@DONE` grammar) is **intentionally preserved**: bare `@@DONE` and `@@DONE json_complete=1` are accepted alongside `@@DONE <tokens> <ms> [key=value ...]` for 3 legacy repo tests — `test_cache_usage.py:30`, `test_universal_server.py:712`, and `test_vision_routing.py:64`.
- Earlier audit rounds caught and fixed real defects before sign-off (including `on_prefill` running after `send_cancel` succeeded during `fed_cached_tokens()` — fixed by computing `cached_tokens` before the final cancellation guard — and missing per-iteration `_check_client_abort` in worker G2 and soak loops — fixed so fault injection aborts immediately).

## CPU / Sanitizer / Gate Tests

| Gate | Result |
|---|---|
| `test_wave_p0_cancel_cpu.cpp` ASan+UBSan | `72/72` |
| `test_wave_p0_cancel_cpu.cpp` TSan | `72/72` (3 runs) |
| `icpx -fsyntax-only` | `11/11` (0 errors) |
| `audio_helper_server.py --self-test` | `28/28` (default card `5 -> 0`) |
| `test_cancel_prefix_cpu.py` | `44/44` (32/32 under load) |
| `universal_server` regressions | `234/234 OK (skipped=5)` |
| `bench_wave_p0_cancel_live.py --self-test` | `88/88` |
| `arcane_kernel_gate.py env-check --strict-allowlist` | `ok: true (89/65/12/0/0)` |

## Live Card-0 Results (`--mode lossless`, `/tmp/wave_p0/live/wave_p0_cancel_receipt.json`)

### `qwen35-4b`

| Probe | Backend | Result | Key Numbers |
|---|---|---|---|
| `g2_cancel` | `raw` | `PASS` | `p95=8.084 ms` (latencies `7.998, 8.036, 8.021, 8.084, 8.022`), budget `60 ms`, `extra=0` |
| `g2_cancel` | `worker` | `PASS` | `p95=8.112 ms` (latencies `8.035, 7.992, 8.052, 8.017, 8.112`), budget `60 ms`, `extra=0` |
| `live_vram_kp` (`host_cache=0`) | `raw` | `PASS` | `restored=364, eval=40, restore_ms=0.0, ttft=57.019 ms, sha_exact=true` |
| `live_vram_kp` (`host_cache=0`) | `worker` | `PASS` | `restored=364, eval=40, restore_ms=0.0, ttft=44.526 ms, sha_exact=true` |
| `divergent_host_cache` (`host_cache=1`) | `raw` | `PASS` | `restored=224, eval=176, restore_ms=5.17 ms, ttft=140.91 ms, sha_exact=true` |
| `divergent_host_cache` (`host_cache=1`) | `worker` | `PASS` | `restored=224, eval=176, restore_ms=4.97 ms, ttft=126.652 ms, sha_exact=true` |
| `cancel_resoak_eof` | `raw` & `worker` | `PASS` | `20/20` cycles each, `0` hangs, `0` desync, `4` EOF tests each, `unreaped=false` |
| `prefill_chunk_cancel` `chunk=64` (`KP`/`F`) | `raw` | `FAIL (lat_ok only)` | `cancel_ms=68.273 / 68.354 ms` vs `60 ms`; `eval=64` of `fed_n=4096`, `cancelled_ok`, `synced` |
| `prefill_chunk_cancel` `chunk=64` (`KP`/`F`) | `worker` | `FAIL (lat_ok only)` | `cancel_ms=66.324 / 68.038 ms` vs `60 ms` (overall range **`66.32–68.35 ms`**); `eval=64` of `4096` |
| `prefill_chunk_cancel` `chunk=128` (`KP`/`F`) | `raw` | `FAIL (lat_ok only)` | `cancel_ms=89.491 / 87.195 ms` vs `60 ms`; `eval=128` of `4096` |
| `prefill_chunk_cancel` `chunk=128` (`KP`/`F`) | `worker` | `FAIL (lat_ok only)` | `cancel_ms=88.476 / 83.908 ms` vs `60 ms` (overall range **`83.91–89.49 ms`**); `eval=128` of `4096` |

### `muse-glimmer-30b` (`GSQ-RCO-IQ3_XXS`)

| Probe | Backend | Result | Key Numbers |
|---|---|---|---|
| `g2_cancel` | `raw` | `PASS` | `p95=29.796 ms` (latencies `29.584, 29.757, 29.704, 29.688, 29.796`), budget `60 ms`, `extra=0` |
| `g2_cancel` | `worker` | `PASS` | `p95=30.144 ms` (latencies `29.824, 30.055, 30.033, 30.144, 30.003`), budget `60 ms`, `extra=0` |
| `live_vram_kp` (`host_cache=0`) | `raw` | `PASS` | `restored=364, eval=40, restore_ms=0.0, ttft=196.482 ms, sha_exact=true` |
| `live_vram_kp` (`host_cache=0`) | `worker` | `PASS` | `restored=364, eval=40, restore_ms=0.0, ttft=185.237 ms, sha_exact=true` |
| `divergent_host_cache` (`host_cache=1`) | `raw` | `FAIL (ttft_ok only)` | `restored=224, eval=176, restore_ms=11.72 ms, ttft=751.049 ms, sha_exact=true` (budget `250 ms`) |
| `divergent_host_cache` (`host_cache=1`) | `worker` | `FAIL (ttft_ok only)` | `restored=224, eval=176, restore_ms=11.87 ms, ttft=743.3 ms, sha_exact=true` (budget `250 ms`) |
| `cancel_resoak_eof` | `raw` & `worker` | `PASS` | `20/20` cycles each, `0` hangs, `0` desync, `4` EOF tests each, `unreaped=false` |
| `prefill_chunk_cancel` `chunk=64` (`KP`/`F`) | `raw` | `FAIL (lat_ok only)` | `cancel_ms=294.436 / 292.615 ms` vs `60 ms`; `eval=64` of `fed_n=4096` |
| `prefill_chunk_cancel` `chunk=64` (`KP`/`F`) | `worker` | `FAIL (lat_ok only)` | `cancel_ms=310.484 / 295.96 ms` vs `60 ms` (overall range **`292.62–310.48 ms`**); `eval=64` of `4096` |
| `prefill_chunk_cancel` `chunk=128` (`KP`/`F`) | `raw` | `FAIL (lat_ok only)` | `cancel_ms=557.271 / 557.763 ms` vs `60 ms`; `eval=128` of `4096` |
| `prefill_chunk_cancel` `chunk=128` (`KP`/`F`) | `worker` | `FAIL (lat_ok only)` | `cancel_ms=553.102 / 563.457 ms` vs `60 ms` (overall range **`553.10–563.46 ms`**); `eval=128` of `4096` |

### Lossless `1-chunk` Compute Floor Insight

Cooperative prefill cancellation polls between prefill chunks — a running GPU chunk is never preempted mid-kernel, which is what preserves Lossless `0-ULP` arithmetic. Therefore chunk-cancel wall latency has a hard lower bound of **one full chunk's Lossless compute time plus reply/pipe round-trip**. On `muse-glimmer-30b`, doubling the chunk from `64` to `128` tokens scales the observed cancel latency from `292.62–310.48 ms` to `553.10–563.46 ms` (**`~1.89×` linear chunk scaling**), proving the latency is real chunk compute rather than pipe or scheduler overhead. Likewise, `divergent_host_cache` on 30B genuinely evaluates `176` new Lossless tokens (`eval=176`, `sha_exact=true`) in `743.3–751.049 ms` (`restore_ms=11.72–11.87 ms` from host cache), which cannot fit a `250 ms` budget. Harness budgets must be calibrated from per-model, per-chunk Lossless floors rather than fixed constants — never by switching to lossy kernels or dropping partial-chunk arithmetic.

## Next Step

**Wave-P1A** — Muse Multi-Slot Phase B + Swarm `S=8 -> 16` (Blueprint `dab536e8`), building on Wave-P0 cooperative cancel and live-VRAM `KP` prefix retention.
