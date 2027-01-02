# `hybrid_wc_ring_ref` — H1 Pure ISO C99 Zero-Heap Reference Oracle

**License:** `MIT-0` (`SPDX-License-Identifier: MIT-0`)
**Namespace:** `hwcr_` / `HWCR_` (clean, isolated; zero git repo edits)
**Target Backlog Ticket:** `H1` — *Cross-Vendor Tier-A Lock-Free WC Double-Buffered Transport* (`BACKLOG_2027.md`, line 112), supporting `H5` Gate 2 (`SQNR >= 34 dB` & echo integrity).

> **Scope & Honesty Notice:** This directory is a **pure software reference oracle and concurrency harness** verified on Linux x86-64 (`gcc 13.3.0`). It contains **no GPU silicon benchmarks** and **no PCIe BAR/WC hardware receipts**. Analytical hop-time estimates below are tagged strictly `[MODEL_ASSUMPTION]` and kept separate from the Win11 `46–67 µs/hop` baseline cited in `BACKLOG_2027.md`.

---

## Files & Exact Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `hybrid_wc_ring.h` | `22,116` | `469` | Public API, wire layout spec, constants, compile-time checks, 3-mode atomic abstraction |
| `hybrid_wc_ring.c` | `72,644` | `1,931` | Pure ISO C99 zero-heap, zero-`libm` implementation (CRC-32C, FP16, `Q8_0`, Dekker 3-phase ring, ping-pong echo) |
| `test_hybrid_wc_ring.c` | `49,631` | `1,041` | Single-threaded oracle, RFC 3720 CRC-32C, exhaustive FP16 (65,536 codes), FP64 `Q8_0` SQNR, 23 negative fail-closed checks (`0xA5` sentinel intact), `[MODEL_ASSUMPTION]` model |
| `test_hybrid_wc_ring_mt.c` | `12,143` | `343` | C11 `pthread` + TSan 2-thread depth-2 pipelined ping-pong echo harness (`4,096` frames + live `10 ms` timeout failsafe) |

---

## Protocol Summary

- **Double-Buffered Ping-Pong Slots:** Two slots (`slot 0` / `slot 1`) per unidirectional channel, strictly alternating `slot_id = (seq - 1) & 1`. Bidirectional `hwcr_pingpong_t` pairs `fwd` (`HWCR_DIR_FWD`) and `echo` (`HWCR_DIR_ECHO`) with strict `fwd -> echo` lock order.
- **`128 B`-Aligned Burst Framing:**
  - Every `hwcr_slot_ctrl_t` control block is exactly `128 B` (no false sharing).
  - Every wire header is exactly `128 B` in explicit little-endian byte order (`magic = 0x48574331`, `version = 1`, `header_bytes = 128`, 64-bit `seq`, 64-bit non-zero splitmix64 `aba_nonce`, `slot_id`, `direction`, `codec`, `flags`, `m_tokens`, `hidden_dim`, `elem_count`, `payload_bytes`, `burst_bytes`, `q8_block_count`, 64-bit `echo_seq`, 64-bit `echo_aba_nonce`, `crc32c_payload`, zero-verified `reserved[40]`, `crc32c_header`).
  - Payloads are written/read in `128 B` (`8 × 16 B` `uint4`-equivalent) lanes and zero-padded to a `128 B` multiple; trailing pad bytes are verified `0x00` fail-closed.
  - Alignment (`(uintptr_t)ptr % 128 == 0`) is enforced fail-closed (`HWCR_ERR_MISALIGNED`) on channel base, header, payload, `slot_payload_cap`, and optional anti-TOCTOU `opt_scratch`.
- **3-Phase Dekker / Acquire-Release Spin + `<50 ms` WDDM Failsafe:**
  1. **Claim (Dekker):** Producer/Consumer contend on `prod_want` / `cons_want` / `turn` (`memory_order_seq_cst`) only to inspect/transition `phase` (`IDLE -> WRITING` or `READY -> CONSUMING`).
  2. **Publish (WC Burst + Release):** Exclusive owner writes payload burst + zero pad + `128 B` header, stores `slot_seq` / `slot_aba`, and release-publishes `phase = READY`.
  3. **Consume & Echo (Acquire Verify + Release):** Consumer acquires `READY`, snapshots header (and optional `opt_scratch` payload), verifies control-plane/header-plane match, CRC-32C, sequence, ABA nonce, echo fields, bounds, padding, and finiteness **before writing a single byte to caller output**, then echoes **exact validated wire bytes** (no double-quantization loss on `Q8_0`, preserving bit-exact CRC-32C echo), and releases `phase = IDLE`.
  - Default timeout: `HWCR_DEFAULT_TIMEOUT_NS = 45,000,000 ns` (`45 ms`, strictly `<50 ms` WDDM cap). Configs requesting `> 49 ms` without `HWCR_CFG_ALLOW_EXTENDED_TIMEOUT` fail closed (`HWCR_ERR_INVALID_ARG`). Backwards-jumping clocks fail closed immediately (`HWCR_ERR_TIMEOUT`). On timeout, `prod_want` / `cons_want` are rolled back to `0` cleanly with no stranded lock.
- **`Q8_0` Prefill Codec (`M >= 4`) & Safety Fallback:**
  - `M < 4`: exact lossless `HWCR_CODEC_FP32_RAW` (`4 B/elem`).
  - `M >= 4` (when `enable_q8_0 != 0`): `HWCR_CODEC_Q8_0` (`32` elems → `2 B` IEEE-754 binary16 scale + `32 B` `INT8` = `34 B/block`, `3.76×` smaller payload for multiples of 32; partial tail zero-padded and verified `0x00` on decode). Decoder safely handles `INT8_MIN` (`-128`) without negation UB.
  - Extreme finite values outside FP16 `Q8_0` scale range (`overflow` or `subnormal underflow to 0`) automatically fall back to exact `HWCR_CODEC_FP32_RAW` with `HWCR_FLAG_FALLBACK_RAW`.
  - In `hwcr_codec_pack(..., allow_nonfinite_fallback=1)`, `NaN`/`Inf` falls back to raw FP32 preserving exact bit patterns (`HWCR_FLAG_FALLBACK_RAW | HWCR_FLAG_NONFINITE_RAW`). In ring transport (`hwcr_channel_send` / `hwcr_channel_recv`), strict mode rejects `NaN`/`Inf` fail-closed (`HWCR_ERR_NONFINITE`) and leaves caller `0xA5` sentinel untouched.
- **Zero-Heap Proof (`nm -u`):** Verified identical across C99 volatile, C99 `HWCR_USE_BUILTIN_ATOMICS=1`, and C11 `stdatomic`:
  ```text
                   U memcpy
                   U memset
                   U __stack_chk_fail
  ```
  Zero `malloc`/`calloc`/`realloc`/`free`/`aligned_alloc`, zero `libm`, zero `pthread`, zero `stdio`.
- **Compile-Time Atomic Modes:**
  - `c99-single-threaded-volatile` (default under `-std=c99 -Wpedantic`): **single-threaded oracle only**, NOT safe for concurrent threads or GPU/CPU DMA.
  - `c11-stdatomic` (default under `-std=c11` when `!__STDC_NO_ATOMICS__`, or `-DHWCR_USE_C11_ATOMICS=1`).
  - `compiler-builtin-atomic` (`-DHWCR_USE_BUILTIN_ATOMICS=1` for GCC/Clang under C99 or C11).
  - *TSan note:* Under GCC `-fsanitize=thread` (`__SANITIZE_THREAD__`), redundant standalone `atomic_thread_fence` calls are omitted because GCC rejects fences with `-Werror=tsan`; all Dekker and phase transitions already use per-variable `seq_cst` / `release` / `acquire` semantics. Non-TSan builds retain the standalone fences as defense-in-depth.

---

## Verification Results (`gcc 13.3.0`, Linux `x86_64`)

All compiled binaries and `.o` files were removed after verification.

| Suite | Flags | Result |
| :--- | :--- | :--- |
| Object `nm -u` (`c99`, `c99+builtin`, `c11`) | `-O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -c` | **PASS** — only `memcpy`, `memset`, `__stack_chk_fail` |
| Single-threaded oracle (C99 ASan+UBSan) | `-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined` | **PASS** — `assertions=231685 failures=0` |
| Single-threaded oracle (C11 ASan+UBSan) | `-std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined` | **PASS** — `assertions=231685 failures=0` |
| 2-thread depth-2 MT echo (C11 + TSan) | `-std=c11 -O2 -Wall -Wextra -Werror -pthread -fsanitize=thread` | **PASS** — `fail=0`, `4096/4096` frames (`1536` FP32 raw, `2560` `Q8_0`), `min_q8_sqnr=47.84 dB`, `wall=0.652 s`, live timeout `10 ms (<50 ms cap)`, **0 data races** |
| 2-thread depth-2 MT echo (builtin atomics + TSan) | `-std=c11 -O2 -Wall -Wextra -Werror -pthread -fsanitize=thread -DHWCR_USE_C11_ATOMICS=0 -DHWCR_USE_BUILTIN_ATOMICS=1` | **PASS** — `fail=0`, `4096/4096` frames, `min_q8_sqnr=47.84 dB`, `wall=0.654 s`, live timeout `10 ms (<50 ms cap)`, **0 data races** |
| 2-thread depth-2 MT echo (C11 release, fences ON) | `-std=c11 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off` | **PASS** — `fail=0`, `4096/4096` frames, `min_q8_sqnr=47.84 dB`, `wall=0.110 s`, live timeout `10 ms (<50 ms cap)` |

### Achieved `Q8_0` SQNR vs Independent FP64 Oracle (`M=8, H=1024`, `8,192` elems; target `>= 34.0 dB`)

| Distribution | SQNR (dB) | Margin vs `34.0 dB` |
| :--- | ---: | ---: |
| Gaussian `N(0, 1)` | `45.41 dB` | `+11.41 dB` |
| Laplace `(0, 1)` | `43.41 dB` | `+9.41 dB` |
| Outlier-spiked (`1%` channels `×8`) | `41.56 dB` | `+7.56 dB` |
| Small-scale (`1e-3 × N(0, 1)`) | `45.42 dB` | `+11.42 dB` |
| MT deterministic corpus (`2,560` `Q8_0` frames, min) | `47.84 dB` | `+13.84 dB` |

---

## `[MODEL_ASSUMPTION]` Audit — Synthetic One-Way Hop-Time Model

- **Cited Reference Baseline (NOT measured here):** `BACKLOG_2027.md` line 112 cites a Win11 cross-vendor blocking hop baseline of **`46–67 µs/hop`**.
- **Analytical Model Parameters (all `[MODEL_ASSUMPTION]`):** `fixed = 3.5 µs` (doorbell + `sfence` + spin wake), `WC_BW = 20.0 GB/s`, `CRC = 12.0 GB/s`, one-way formula `fixed + (128 + burst_bytes) / WC_BW + (128 + payload_bytes) / CRC`.

| Case | Payload | `128 B` Burst | Modeled One-Way `[MODEL_ASSUMPTION]` |
| :--- | ---: | ---: | ---: |
| Decode `M=1, H=1024` (FP32) | `4,096 B` | `4,096 B` | `4.06 µs` |
| Prefill `M=4, H=256` (FP32 raw) | `4,096 B` | `4,096 B` | `4.06 µs` |
| Prefill `M=4, H=256` (`Q8_0`) | `1,088 B` | `1,152 B` | `3.67 µs` |
| Prefill `M=4, H=4096` (FP32 raw) | `65,536 B` | `65,536 B` | `12.26 µs` |
| Prefill `M=4, H=4096` (`Q8_0`) | `17,408 B` | `17,408 B` | `5.84 µs` |

*Do NOT cite these modeled values as real silicon receipts; replace with live `pingpong_probe` receipts from `AI-5090` and `steve-b70s`.*

---

## Integration Checklist

### `steve-b70s` (Linux comm / `L0` & cross-vendor transport)
1. Vendor `hybrid_wc_ring.{h,c}` behind the engine's transport oracle/fallback layer (compile with `-DHWCR_USE_C11_ATOMICS=1` or `-DHWCR_USE_BUILTIN_ATOMICS=1`).
2. Back `aligned_mem` with pinned host WC or shared DMA-buf mapping aligned to `>= 4096 B` (satisfies `128 B` alignment).
3. Replace `hwcr_burst_write_128()` `memcpy` lanes with streaming `uint4` / `_mm_stream_si128` stores + `_mm_sfence()` (and PCIe read-after-write ordering barrier if targeting BAR aperture).
4. Wire hardware `CRC32C` (`_mm_crc32_u64` / SSE4.2) behind a runtime feature check, keeping `hwcr_crc32c()` as portable oracle and cross-verifying against RFC 3720 `"123456789" -> 0xE3069283`.
5. Measure real `pingpong_probe` p50/p99/max latency @ `4 KiB` FP32 + `M>=4` `Q8_0` and verify `H5` Gate 2 SHA-256 echo + `SQNR >= 34 dB` on real activations.

### `AI-5090` (Win11 `B70 + RX 9060 XT` hybrid)
1. Keep `HWCR_DEFAULT_TIMEOUT_NS` (`45 ms`, strictly `<50 ms`) active on Win11 WDDM paths; wire `QueryPerformanceCounter` as `cfg.now_ns` monotonic callback and `_mm_pause()` / bounded backoff as `cfg.spin_hook`.
2. Allocate ring slots in `128 B`+ aligned pinned/write-combined host memory shared across Intel L0/SYCL and AMD PAL/HIP (remember `clang-cl` / MSVC: if not using C11 `<stdatomic.h>`, map the `hwcr_a*` wrappers to `_Interlocked*` / `std::atomic` while keeping wire format identical).
3. Enforce **separate** `hwcr_channel_t` handles per endpoint thread via `hwcr_channel_attach()` (never share `next_prod_seq`/`next_cons_seq` structs across threads).
4. Add `HWCR_ERR_TIMEOUT` clean abort + `HostCopy` fallback path for WDDM preemption events; never spin unboundedly near TDR.
5. Run Win11 `pingpong_probe` acceptance gate (`<= 30 µs/hop` @ `4 KB`, SHA-256 echo bit-exact, `Q8_0` `SQNR >= 34 dB` on real `Qwen3-8B` / `Qwen3-30B-A3B` prefill activations) and record signed receipt separate from the `46–67 µs` baseline.
