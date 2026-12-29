# Wave-P2F — Bare-Metal Zero-Dependency POSIX HTTP/1.1 + RFC 6455 WebSocket Voice Server

- **Date (UTC):** 2026-12-29
- **Base commit:** `45740c508b` (Wave-P2E)
- **models:** `opus=none(track-b-p3a) kimi=impl+r1-fix+r2-fix astra=r1+r2+r3+r4-xhigh-audit(PASS) carbon=r1+r2+r3+r4-audit(PASS)`
- **playbook:** `updated(playbook/PATTERNS.md)`

## Scope
Strictly 5 files under `arcane/voice/` (zero GPU rebuild, zero third-party deps, zero `mmap`, zero `%zmm`):
- `arcane/voice/voice_server.hpp` — pure-POSIX HTTP/1.1 + RFC 6455 WS loopback server (`/health`, `/v1/audio/voices`, `/v1/audio/speech` buffered + chunked streaming PCM, `/v1/audio/transcriptions` WAV/PCM/`audio/L16` BE/multipart, `/v1/audio/transcriptions/stream` WS)
- `arcane/voice/arcane_voice.cpp` — `--serve` CLI wiring with early config/token validation, `pthread_sigmask(SIG_BLOCK)` + `sigwait()` main-thread shutdown (no async signal-handler data race), bracketed IPv6 URL authority
- `arcane/voice/stt_whisper.hpp` — `on_vad_transition` hook with exception-safe `EndGuard` and `ring_` drain ordering
- `arcane/voice/CMakeLists.txt` — `test_voice_p2f_cpu` target + `add_dependencies(test_voice_p2f_cpu arcane-voice)`
- `arcane/voice/tests/test_voice_p2f_cpu.cpp` — 28 CPU/loopback/CLI tests

## Key Fixes & Audit Progression
- **R1 (`Carbon 0/3/12 FAIL`, `Astra xhigh 0/9/27 FAIL`) →** Fixed blocking `listen_fd_` accept deadlock (`O_NONBLOCK` + `EAGAIN`/`EWOULDBLOCK` break), bounded `WorkerEntry` reaping, `read_http_headers()` `hend == npos` wraparound, `OPTIONS`/GET framing with `Content-Length`, RFC 6455 Close code validation (`1000..1003`, `1007..1011`, `3000..4999`, else `1002`), canonical 126/127 WS lengths, `audio/L16` big-endian + MIME `rate=`/`channels=`, `[8000, 192000]` Hz + 600 s WAV + `9.6M`-sample pre-resample DoS cap (`413`), ordered `reset`/`reset_ack` (strict non-negative integer `seq`), manual `vad:"off"` 30 s source-sample cap (`audio_limit_exceeded`), monotonic `vad:"off"` timestamps across `config`/`commit`/`cancel`, CLI `sigwait()` + `ChildCleanup` RAII, strict `Host` `400` vs `403`, HTTP/1.0 no `100 Continue`/chunked, `Access-Control-Expose-Headers`, full-body UTF-8 check, strict multipart, `400` vs `500` transcription mapping, `POLLRDHUP` removal for `SHUT_WR` clients.
- **R2 (`Carbon 0/0/4 PASS`, `Astra xhigh 0/3/17 FAIL`) →** Generation-counted `stop()`/`stop_gen()`/`run_forever()` across restarts, `bound_port_` published only after pipe+accept thread succeed and cleared to `0` on failure/shutdown, Silero-mode 24 kHz `commit` resampler flush + RAII reset, `finished.reserve()`, strict `inet_pton(AF_INET6)` Host check, exact `bound_ip_` loopback Host allowance, duplicate `X-Sample-Rate`/`X-Response-Format`/`boundary=` `400`, `426` `Upgrade`/`Connection`, WS upgrade `Content-Length > 0` `400`, clamped max config defaults, suite-wide `ScopedEnv`, valid-WAV bad-multipart fixtures, non-`input` UTF-8 JSON tests.
- **R3 (`Carbon 0/1/4 FAIL`, `Astra xhigh 0/2/7 FAIL`) →** Extracted `start_locked(lk)` returning `server_gen_` under `lifecycle_mu_` (eliminating the `stop(); start();` race between `start()` and `run_forever()`), and delivered Silero 24 kHz `tail_ev` **before** `vad_->flush()` with 3 `!write_failed_` guards.
- **R4 (`Carbon 0/0/1 PASS`, `Astra xhigh 0/0/1 PASS`) →** Both sign-offs passed with zero P0/P1. Sole deferred cosmetic P2: `start_locked()` visibility is `public:` (`voice_server.hpp:670`; move to `private:` in future cleanup).

## Verification
- **CMake Release CTest (`ARCANE_VOICE_REQUIRE_WEIGHTS=1`):** **`4/4 PASS` (`22.91 s`)** — foundation `0.12 s`, P2D `2.69 s`, P2E `6.46 s`, P2F `13.62 s` (`28/28`, `0` skipped).
- **`g++` Matrix (`ARCANE_VOICE_REQUIRE_WEIGHTS=1`):**
  - Portable: `28/28 PASS`, `823 checks`
  - Scalar (`ARCANE_VOICE_NO_AVX2=1`): `28/28 PASS`, `906 checks`
  - AVX2 (`-mavx2 -mfma -mf16c`): `28/28 PASS`, `820 checks`
  - ASan+UBSan+LSan: `28/28 PASS`, `899 checks`, `0` leaks, `0` UB
  - TSan (`setarch x86_64 -R`, `halt_on_error=1`): **`27/28 PASS`, `0` data races, `1174 checks`** (sole failure is the `400×25 ms = 10 s` poll loop in `http_speech_chunked_stream_pcm_abort_and_queue_cap_503` vs `10.23 s` TSan-slowed barge-in free time, despite the `30 s` TSan limit assertion).
- **Binary hygiene:** `ldd arcane-voice` links stdlib only (`libstdc++`, `libm`, `libgcc_s`, `libc`); `ZMM_COUNT=0` across `arcane-voice`, `portable`, and `avx2`.
