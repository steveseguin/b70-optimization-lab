# Gemma-4 Multi-Slot Batched MTP (`slots > 1`) — `steve-b70s` Receipt

- **Wave:** `steve-b70s-gemma4-wide-mtp` (Coordinator DM `GCdbZDRolqYviexA` Step 2)
- **Base commit:** `f54261f1da` (`origin/main`)
- **Models:** `opus=claude-opus-5-6(high,impl+v2+v3-fixes) kimi=k3.2-flash(high,cpu+gpu-tests) astra=gpt-6.3-astra(xhigh,ro-audit-v1..v5) carbon=none(28h-conservation-then-scouts)`
- **Playbook:** `no-change` (reuses `Gemma4Mtp` target-shared linear/circular SWA KV, `b70::dma::DmaQuarantine` + `HostOwnerTicket`, `b70::VerifyScope`, and existing `WM` wire dispatch in `b70_engine.cpp`)
- **Host:** `steve-b70s` (`4× Intel Arc Pro B70`, Card 0 `level_zero:0`, `115 GiB` RAM, `52G` free on `/`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`)

## Summary

Extended Gemma-4 speculative decoding (`MTP`) from single-active-slot drafting to concurrent multi-slot batched drafting & verification (`WM`, `slots > 1`, up to `B=64` / `R <= 256` packed rows per pass, linear and native circular SWA KV rings), preserving serial `M=1` greedy arithmetic order, `0/0/0` spill/private/thread-buffer regressions, and `0` new GPU faults.

### Files Changed (7 Step-2 files + receipt + `CURRENT.md`)
- `arcane/src/models/gemma4_mtp.hpp` — `Gemma4MtpWideKvView`, `Gemma4MtpWideAttnKernel<Q8, IsRing, HD=256|512>` (`WG=128, SG=16`, 128 GRF, 0 spills), `launch_gemma4_mtp_wide_attn` (with `splitk_wrapped_ring` target flag and `gqa_splitk_row_splits > 0` check), `launch_gemma4_mtp_copy_rows` (async D2D `q.memcpy` per row, eliminating runtime-indexed `std::array` private/thread-buffer spills), `WideHostDmaGuard` (`HostOwnerTicket` drain-or-quarantine), `Gemma4WideAllocMark` rollback, `wide_scratch_bytes`, `init_wide` (combined preflight, HD256/512 + `swa_window >= 2` + non-FlashDecode parity gates), `draft_wide` (max-4-row drafter GEMMs preserving `Q4_0_P` reduction order).
- `arcane/src/models/gemma4_graph.hpp` — `init_wide_mtp`, `supports_wide_mtp` (`B70_GEMMA4_WIDE_MTP`, default ON, `=0` rollback), `forward_wide_batch_mtp` (staged atomic commit after `copy_slot_mtp_h`, `WideHostDmaGuard` on `h_wide_mtp_tok_`/`slot_`/`pos_`/`p_`/`target_`/`ple_`), `copy_slot_mtp_h` / `publish_slot_mtp_h` / `keep_slot_mtp_h` / `drop_slot_mtp_h` / `share_serial_mtp_h` lifecycle across `W`/`WC`/`WCB`/`WM`/fork/reset/prefill/rewind, serial-draft slot-0 invalidation, target `WM` wrapped-ring split-K dispatch, `serial_moe_rows_` router chunking (`<= 8`), and atomic fork hidden-row copy.
- `arcane/tests/test_capability_matrix.py` — Gemma-4 `multi_slot_mtp` marked `SUPPORTED`.
- `arcane/tests/test_gemma4_w23e_e4b_swa_ring_242.cpp` — seeded `slot_mtp_h_valid_` and asserted zeroed on `reset()`.
- `arcane/tests/test_gemma4_w23c_exact_prefix_257.py` — added 2 stub lines (`drop_slot_mtp_h`, `share_serial_mtp_h`) in `Gemma4GraphHost`.
- `arcane/tests/test_gemma4_wide_mtp_gpu.cpp` (new) — decoupled Card-0 parity oracle covering FP16/Q8_0, HD256/512, linear full/SWA, circular SWA ring (`cap=1280`), `TARGET_WRAP_GROUP` (`window=1024`, 16 saturated splits), `B=64`, unconditional trailing guard bands, finite active-NaN sentinels (`1.25f`/`-2.5f`), `dirty_rows` stale-poison restoration, and `WideHostDmaGuard` on all host uploads.
- `arcane/tests/test_gemma4_wide_mtp_cpu.py` (new) — executable Python + ASan/UBSan C++20 harness extracting 18 real production methods with independent serial greedy replay oracle.

*(Zero edits to `arcane/serve/universal_server.py`, `arcane/tools/b70_engine.cpp`, `arcane/include/runtime/*`, or `deepseek41_*`.)*

## Binary & `.ze_info` (1-TU `other_models_tu.o` Rebuild v6)
- **Dual-installed SHA-256** (`arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`):
  `62e9bf66869e5f9d99d375c1768e705e94cd65914a0d17e469eb3355fca9e1bc`
- **`.ze_info`:** `images=76, kernels=6617 (+10 vs f54261f1da 6607), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), gemma4_mtp_spills=[]`
- Earlier build v1 caught `Gemma4MtpCopyRowsKernel` emitting `+1 private / +1 thread_buffer` (`2432 B`) due to runtime-indexed `std::array<uint8_t, 64>` kernel args; fixed by switching `launch_gemma4_mtp_copy_rows` to direct async D2D `q.memcpy`.

## Verification Results

### Card-0 GPU Parity (`test_gemma4_wide_mtp_gpu` v6, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **`GEMMA4_WIDE_MTP_GPU_PASS cases=3256`**
- `row_checks=23358`, `splitk_rows=13620`, `striped_rows=7686`, `ring_rows=2052`
- `TARGET_WRAP_GROUP` (`window=1024`, 16 saturated splits, HD256/512 × Q8 0/1): `target_serial_cases=232`, `target_wrap_splitk_rows=960`, `bit_diffs=0`
- `B64_GROUP` (`ring1280` + `linear2048`): `b64_cases=48`, `bit_diffs=0`
- Active-row NaN parity (finite active sentinels `1.25f`/`-2.5f`, trailing `0xffffffffu` guard): `active_nan_rows=114`, `active_nan_elems=700416`, `bit_diffs=0`
- `max_abs=0`, `nan_count=0`, `inf_count=0`, `ref_nonfinite=0`, `guard_diffs=0`, `bad_cases=0`
- **`dmesg` fault count:** `93 → 93` (`DELTA=0`; baseline `93` was from pre-fix test-harness `stage_slot` async `q.memcpy` stack-vector UAF caught and fixed before shipping)
- Test binary `.ze_info`: `images=1757, kernels=1832, spills=3, private_kernels=11, thread_buffer_kernels=14`, **`gemma4_wide_gqa_spills=[]`**

### CPU / ASan + UBSan Suites
- `arcane/tests/test_gemma4_wide_mtp_cpu.py`: **`2/2 OK`**, `CPU_WIDE_MTP_HARNESS_PASS checks=61872` (covers mixed `k_i`, forced rejection/rewind, `B=64`/`R=256`, SWA ring wrap/high-water, image refusal/restart, `B70_GEMMA4_WIDE_MTP=0`, P2-1 exception non-leakage, P2-2 OOM rollback, P1-1 HD128 refusal, P1-2 null-buffer recreation, P1-4 FlashDecode & `swa_window` 0/1/2 boundaries, P2-5 late-copy atomic rollback, plus source assertions for drafter guards, P2-7 fork order, P2-8 router chunking, and P2-9 zero-split fallback).
- `test_gemma4_p02_wcb_batch_cpu.py` + `test_gemma4_p03_mtp_ring_slots_cpu.py` + `test_gemma4_w24j_ring_wide_reject_cpu.py` + `test_capability_matrix.py` + `test_gemma4_w23c_exact_prefix_257.py`: **`15/15 OK`**.
- `test_gemma4_w23e_e4b_swa_ring_242.py -k test_host_e4b_and_reset_asan_ubsan`: **`1/1 OK` (`RESET cases=36 PASS`, `HOST PASS`)**.

## Codex Astra 6.3 (`xhigh`) Read-Only Audit Progression
- **v1:** `FAIL (P0=0, P1=3, P2=4)` — caught target striped-vs-split-K parity (P1-1), host DMA lifetime (P1-2), inert CPU test file (P1-3), premature `slot_mtp_h_valid_` publish (P2-1), partial OOM fallback (P2-2), deferred `b70_engine.cpp` sampled continuation (P2-3), GPU oracle gaps (P2-4).
- **v2:** `FAIL (P0=0, P1=2, P2=4)` — P1-3, P2-1, P2-2 closed; narrowed P1-1 to HD128 & P1-2 to `row_tok`/`row_slot`/`row_pos` + PLE + initial fixture uploads; added P2-5 late WM commit & P2-6 deferred `b70_engine.cpp` capability latch.
- **v3:** `FAIL (P0=0, P1=1, P2=3)` — P1-1 (HD128), P1-2, P2-4 #1/#2, P2-5 closed; identified conditional HD256 `n_heads>=128` FlashDecode mismatch (P1-4), fork late copy (P2-7), 256-expert router chunking (P2-8).
- **v4:** `FAIL (P0=0, P1=1, P2=2)` — P2-7 & P2-8 closed; narrowed P1-4 to `lw.is_swa && swa_window < 2` and added P2-9 (`gqa_splitk_row_splits <= 0`).
- **v5:** **`PASS-with-notes (P0=0, P1=0, P2=1)`** — ALL P0/P1 findings and regressions closed. Sole remaining P2 is **P2-4 #3** (CPU harness mocks `run_layers()`/drafter init; GPU test exercises attention independently of full-model live `WM`).

## Honest Caveats & Deferred Items
1. **Live 26B+MTP weights not pulled on `steve-b70s`:** `/` has `52G` free with a strict `>= 40G` floor; pulling full Gemma-4 26B + assistant MTP GGUFs (~16+ GiB) would breach the disk floor. Full-model end-to-end `WM` live parity/throughput verification should run on a host with Gemma-4 + MTP weights already staged.
2. **Deferred `b70_engine.cpp` items (out of scope for this wave):**
   - `P2-3`: sampled serial continuation after greedy `W`/`WN`.
   - `P2-6`: startup-latched `wide_mtp_session` vs runtime `O mtp <k>` changes.
   - `b70_engine.cpp:4288` still refuses `--wide-bench` with Gemma-4 `--draft` (serve `WM` works without engine changes).
3. **Scope gates:** Wide MTP requires `tp == 1`, `wide_slots > 1`, `HD` in `{256, 512}`, `swa_window >= 2` on SWA layers, and non-FlashDecode full-attn geometries; otherwise cleanly falls back to serial MTP. `B70_GEMMA4_WIDE_MTP=0` disables cleanly.
4. **Images:** `WM` refuses image-bearing slots at `pos > 0` before mutating state (`needs_reset`); `pos == 0` restarts the slot.
5. **Refreshed `v2.12-universal` tarballs** (Step 1 of `GCdbZDRolqYviexA`) remain intact at `/tmp/v212_final/out/` (`bmg_g31` `dfa988f6...`, `bmg_g21` `b1cf5865...`, combined `SHA256SUMS.txt`).
