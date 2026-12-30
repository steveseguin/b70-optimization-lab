# Wave D — Release Packaging (`arcane-voice` + `residency.py`) & Ecosystem Bridge Verification

- **Date (UTC):** 2026-12-30
- **Host:** Windows 11 x64 (`AI-5090`, Intel Core Ultra 7 265K) + WSL2 Ubuntu 24.04 (`bash` + Python 3.12)
- **Disjoint scope:** Strictly limited to release packaging (`arcane/scripts/make-release.sh`, `scripts/make-b70-runtime-release.sh`), offline release tests (`arcane/tests/test_make_release_voice_residency_cpu.py`), ecosystem bridge tests (`arcane/serve/test_ecosystem_bridges.py`), and `.github/workflows/repository-hygiene.yml`. No public tags or GitHub releases published.

## 1. Release Packaging (`make-release.sh` & `make-b70-runtime-release.sh`)

Both Linux release packaging scripts now cleanly bundle and verify `arcane-voice`, `residency.py`, and all stdlib serving dependencies for `v2.9-universal`:

- **`--voice-bin <path>` + auto-discovery:** Explicit `--voice-bin` overrides discovery and fails loudly if the path does not exist. When omitted, the script auto-discovers `arcane-voice` beside `--engine-bin` / `--univ-bin`, under `arcane/build/voice/arcane-voice`, or under `arcane/voice/build/arcane-voice`, skipping cleanly with an explicit log line on engine-only builds.
- **Bundled voice & Studio assets:** Stages `bin/arcane-voice` (`0755`), `share/ARCANE-VOICE-LICENSES.md` (BSD-2-Clause / MIT / Apache-2.0 notices from `arcane/voice/LICENSES.md`), `serve/{host_ram.py,residency.py,ws_stdlib.py,realtime_bridge.py}`, and `serve/examples/{tts_browser_demo.html,arcane-studio.example.json,arcane-studio.phase3.example.json}`.
- **Manifest & post-extraction verification:** Records `arcane_voice`, `studio_residency`, `realtime_bridge`, `binaries.voice`, and `server.{host_ram,residency,ws_stdlib,realtime_bridge,studio_config_example,studio_phase3_example,voice_licenses}` in `manifest.json`; verifies `SHA256SUMS.txt`, `ldd -r` (zero oneAPI leaks / zero missing symbols), `env -i PATH=/usr/bin:/bin bin/arcane-voice --help`, isolated `python3 -I` imports of all bundled `serve/` modules, and `residency.load_studio_config(...)` parsing of bundled Studio example configs.
- **Offline CPU tests (WSL Ubuntu 24.04):**
  - `bash -n arcane/scripts/make-release.sh` & `bash -n scripts/make-b70-runtime-release.sh`: PASS
  - `arcane/tests/test_make_release_packs_613.py` (5/5) + `arcane/tests/test_make_release_voice_residency_cpu.py` (5/5): **10/10 PASS** (registered in `.github/workflows/repository-hygiene.yml`).

## 2. Live Ecosystem Bridge Verification (`socialstream.ninja`, `caption.ninja`, `tts.rocks`)

Executed `arcane/serve/test_ecosystem_bridges.py` (`run_live`) plus Social Stream Ninja `/v1/chat/completions` against **real** `arcane/serve/universal_server.py` (`make_http_handler`, `residency.CorsConfig`, `_voice_proxy`, `realtime_bridge.serve_realtime`, `ws_stdlib`) wired to a **real** compiled `arcane-voice.exe` (MSVC AVX2 from `5dae4144c2`, 6 threads) backed by real Kokoro-82M, Whisper-tiny.en, and Silero VAD v6.3 weights (`arcane/build/voice-data`). LLM generation in this Windows loopback bridge check used a deterministic local `EngineWorker`/scheduler shim so voice/WS/CORS/PNA/streaming contracts ran deterministically end-to-end.

| Check | Origin / Contract | Result | Measured Live Telemetry |
|---|---|---|---|
| `health` | `GET /health` (`https://socialstream.ninja`) | **PASS** | `200`, `realtime: true`, `stt_stream_ws: true` (`11.49 ms`) |
| `cors_pna` | `OPTIONS` PNA + foreign HTTP/WS deny | **PASS** | `204` exact `ACAO` + `ACAPN: true` + `Vary: Origin` for `socialstream.ninja`, `caption.ninja`, `tts.rocks`; foreign HTTP `ACAO: null`; foreign WS `/v1/audio/transcriptions/stream` & `/v1/realtime` rejected `403` |
| `voices` | `GET /v1/audio/voices` (`https://tts.rocks`) | **PASS** | `200`, `af_heart`, `af_bella`, `am_adam` (`13.14 ms`) |
| `tts_speech_and_stt_roundtrip` | `POST /v1/audio/speech` (WAV + chunked PCM + 3-way multi-voice + `SHUT_RDWR` barge-in) & `/v1/audio/transcriptions` | **PASS** | Buffered WAV `24 kHz` mono `183,600 B` (`193.06 ms`) → real Whisper STT `97.25 ms` (`"Hello world, this is the Arcane Voice Bridge Test."`); chunked PCM TTFA `206.06 ms` (`296,400 B`, `X-Arcane-Audio-*` exposed); 3-way concurrent multi-voice all `200`; `SHUT_RDWR` barge-in aborted mid-stream and released slot |
| `translate_live_8lang` | `POST /v1/translate/live` (`https://caption.ninja`, 8 languages) | **PASS** | `200` SSE (`fork_kv`), `8/8` distinct outputs, `1.18 ms` TTFT, `8/8` exact non-streaming parity |
| `stt_stream_ws` | `WS /v1/audio/transcriptions/stream` (`https://caption.ninja`) | **PASS** | Real Silero VAD `speech_start` `6.56 ms`, first partial `63.02 ms`, `3` `stable` events, verbatim `final`, ordered `reset_ack` `[501, 502]` (`1.02 ms`) |
| `realtime_ws` (P3A) | `WS /v1/realtime` (`https://socialstream.ninja`) | **PASS** | Real Whisper `135.38 ms`, commit-to-first-audio `258.73 ms`, `response.cancel → response.done(cancelled)` `0.70 ms`, `spoken_only_truncate: true`, `0` post-cancel audio deltas |
| `ga_realtime_wav_collector` (GA `#759`) | `WS /v1/realtime` (`https://tts.rocks`, `session.audio.output.{voice: "af_bella", speed: 1.15}`, inline `response.input`, `conversation: "none"`) | **PASS** | First `response.output_audio.delta` `83.03 ms`, total `312.93 ms`, `303,600 B` PCM16 → `303,644 B` valid `24 kHz` mono WAV (`6,325.0 ms`), `response.output_audio.done` + `response.output_audio_transcript.done` + `response.done(status="completed", content_type="output_audio")` |
| `ssn_chat_completions` | `POST /v1/chat/completions` (`https://socialstream.ninja`) | **PASS** | `bot.html` non-streaming JSON `200` + `cohost-overlay.html` SSE `200` with `[DONE]` |

### Additional Automated Checks
- `arcane/serve/test_ecosystem_bridges.py` (including new GA `/v1/realtime` `tts.rocks` WAV collector mock + live contract): **26/26 PASS** on WSL Ubuntu 24.04 and Windows 11.
- `arcane/serve/test_phase3b_wire_cpu.py` (fixed `MockVoice` streaming `first_chunk_seen` default so `RealtimeTests` streaming TTS no longer stalls 10 s while keeping `test_chunks_are_relayed_as_they_come` synchronized): **68/68 PASS** on WSL Ubuntu 24.04 (`94/94` combined with `test_ecosystem_bridges.py`).
- `node arcane/serve/examples/tts_browser_demo.test.cjs`: **5/5 PASS**.
- Zero orphan `arcane-voice.exe` processes after completion.
