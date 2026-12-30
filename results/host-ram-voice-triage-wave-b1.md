# Wave-B1 — Host-RAM, Studio VRAM Reclaim, Kokoro `weight_norm`, and Whisper VAD Retry (`#765`, `#766`, `#770`, `#756`, `#757`)

- **models:** `opus=task-26524+task-26626 kimi=task-26523+task-26625 astra=task-26574+task-26689 carbon=cc2d08e1+ffa59a50+44b57e23+61e53ee6`
- **playbook:** `no-change(host-ram/studio/voice bugfix triage; no new GPU kernel pattern or anti-pattern)`
- **IKC Core diff (`2afd494a60 -- tools/ikc/*.py`):** `0` lines
- **Host / GPU:** `steve-b70s`, CPU-only fixes (`TOTAL_NEW_GPU_FAULTS=0`)

## Fixes
1. **`#765` (`arcane/serve/host_ram.py`, `test_host_ram_cpu.py`):** Sibling import fallback so direct and package test discovery both run cleanly (`23/23 OK` each).
2. **`#766` (`arcane/serve/host_ram.py`, `test_host_ram_cpu.py`):** Paired hex grammar in `_BADRAM_FENCE_RE` requiring complete `0xaddr,0xmask` pairs.
3. **`#770` (`arcane/serve/residency.py`, `universal_server.py`, `test_residency_cpu.py`):**
   - Wired `default_vram_free_mib_fn()` (`read_xpu_smi_vram_free_mib` with validated card regex, `stdin=DEVNULL`, `encoding="utf-8", errors="replace"`, `timeout=3.0`, strict non-bool int / ASCII-digit parsing catching `ValueError` on >4300 digits) into Studio via `_studio_registry_memory_kwargs()`.
   - Carried `measured` provenance through `_shortfall_detail()` / `_claim_victim(..., measured=...)`, kept `_shortfall()` 3-tuple compatible, reclaimed idle parked residual VRAM only on measured shortfalls, and pinned `card` in `measured_reclaimed_cards` on **every** measured VRAM reclaim (both already-parked reclaim and parking/evicting a ready victim) so probe loss fails closed without over-admission or spinning.
4. **`#756` (`arcane/voice/tts_kokoro.hpp`, `test_voice_p2d_cpu.cpp`):** Double-guarded `get_weight_norm` preserving bitwise parity on the ordinary finite float path while handling float-overflowing `scale_d` in double and rejecting non-finite or `> FLT_MAX` derived weights with tensor prefix and row number. All 89 Kokoro weight-norm pairs (57,636,300 floats) hashed identically.
5. **`#757` (`arcane/voice/stt_whisper.hpp`, `voice_server.hpp`, `test_voice_p2e_cpu.cpp`, `test_voice_p2f_cpu.cpp`):** Preserved failed frame, unread suffix (`30 s` cap), and undelivered events across recoverable scorer errors; enforced `kMaxReadyEvents` unconditionally (`StreamBackpressure(0)`); guarded backlog insert OOM with rollback and nested cause preservation; added `fail_backpressure()` in `WsSession` emitting `stream_backpressure` + nested cause + WS close `1011` on both `commit` and binary paths.

## Verification
- **Serve:** `test_residency_cpu.py` **`62/62 OK`**, `test_host_ram_cpu.py` **`23/23 OK`** (direct & package); full `arcane/serve` discovery ran `1082` tests (`9` skipped; only the 4 `subprocess.run` mock kwarg assertions failed before updating to `stdin=DEVNULL, encoding="utf-8", errors="replace"`, which then passed in `62/62 OK`).
- **Voice (4-mode CPU matrix, `-j1`, 0 failed / 0 skipped / 0 sanitizer reports):** `foundation` `42/42`, `p2d` `28/28`, `p2e` `35/35`, `p2f` `29/29` across `portable`, `scalar`, `avx2`, and `asan+ubsan`.
- **Dual Audits:**
  - R1: Carbon Pro serve `PASS (0/0/1)`, Carbon Pro voice `PASS (0/0/4)`, Astra combined `FAIL (0/3/3)`.
  - R2: Carbon Pro serve `PASS (0/0/5)`, Carbon Pro voice `PASS (0/0/3)`, Astra combined `FAIL (0/1/2)` — sole P1 (`measured_reclaimed_cards` missing on ready-victim park) + P2 (`UnicodeDecodeError`/oversized digits) fixed and regression-tested directly after R2 (`test_post_ready_park_probe_goes_dark_fails_closed`, `test_xpu_smi_probe_rejects_oversized_digits_and_unicode_error`).
