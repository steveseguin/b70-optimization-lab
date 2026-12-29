# Phase-3B — Realtime & Voice Studio Wiring + Live 3-Tenant `1× B70` Soak

- **Base commit:** `0913a5a1bf` (Wave-P3A)
- **models:** `opus=impl+r1-fix+r2-fix+r4-fix+r5-fix kimi=test-ecosystem-bridges+r1-fix+r2-fix+r4-fix astra=r1+r2+r3+r4+r5+r6-xhigh-audit(PASS) carbon=scout+r1+r2+r3+r4-audit(PASS)`
- **playbook:** `updated(playbook/PATTERNS.md)`
- **Binaries:** `arcane/build/b70_engine` SHA-256 `762729616df091e724ece11e35c7dda56be6663dc4b673d37c18196d44f73a4d` (unchanged from Wave-P2A); `/tmp/wave_p2/cmake_p2f/arcane-voice` (Wave-P2F, stdlib-only `ldd`, `ZMM=0`).

## Scope (Strictly `arcane/serve/`)
- `arcane/serve/universal_server.py`: `--voice-server` / `ARCANE_VOICE_SERVER` / studio `"voice_server"` (canonical loopback-only URL, zero token echo), `/v1/realtime` + `/v1/audio/transcriptions/stream` WS routes (`501`/`426`/`403` exact-origin/`401` non-echo subprotocol & `?token=` stripped), HTTP audio proxies (`/v1/audio/{speech,transcriptions,voices}` + aliases, HTTP/1.0 close-delimited PCM, `32 MiB + 64 KiB` cap, duplicate `Content-Length` `400`, `Transfer-Encoding` `501`, missing length `411`, pre-header/buffered `_StreamCancel(..., server=...)`, `X-Response-Format` + CORS preflight), `EngineWorker._generate_cancellable` `on_tx_id` outside `_tx_lock`, strict nonzero temp rejection under `--strict-params`, and hardened multi-slot cancel/drain/shutdown lifecycle (atomic `track_generator()` `_closed` gate, non-blocking multi-slot stdin + shared deadline across `_tx_lock`/write/reply + Windows `_PipeWriter` deadline tuple, wakeup abort pipe + guaranteed `_retire_unresponsive()`, deferred stdin/stdout/abort-pipe closes, complete-line `_last_rx_line_at` silence detection in `_wait_drained()`, `broken` partial-line EOF guard, exclusive/wide `drained` lease retention with scoped `#438` HTTP hang-up exemption).
- `arcane/serve/examples/arcane-studio.phase3.example.json`: 3-tenant `--kv f16` profile (`muse-gsq-iq3xxs` + `qwen3.5-4b-q4km` + `qwen3-4b-q4km`).
- `arcane/serve/test_phase3b_wire_cpu.py`: `68/68` unit & concurrency regression tests.
- `arcane/serve/test_ecosystem_bridges.py`: `24/24` mock tests + live `--soak-s` suite (nested `capabilities`, `16 kHz` input rate, `model="translator"`, verbatim `8/8` parity, `decode_http_chunked()` + `complete is False` barge-in, independent spoken-only assistant history, no synthetic-tone fallback on `rt_prompt` 503, final health `200` + per-workload soak counters, URL/token redaction).

## Dual Read-Only Audit Trail
- R1: Carbon Pro `0/1/8 FAIL`, Astra `xhigh` `0/3/16 FAIL`
- R2: Carbon Pro `0/0/3 FAIL`, Astra `xhigh` `0/3/8 FAIL`
- R3: Carbon Pro `0/0/0 PASS`, Astra `xhigh` `0/3/4 FAIL`
- R4: Carbon Pro `0/0/2 PASS`, Astra `xhigh` `0/3/1 FAIL`
- R5: Astra `xhigh` `0/1/1 FAIL` (POSIX/deferred-close/drain/timed-poll all `PASS`; sole P1: Windows `_PipeWriter` deadline tuple)
- **R6: Astra `xhigh` `0/0/0 VERDICT: PASS` & Carbon Pro R4 `0/0/2 VERDICT: PASS`**

## Unit Tests
- `test_phase3b_wire_cpu` + `test_ecosystem_bridges` + `test_ws_realtime_cpu`: **`197/197 OK` in `16.858s`** (post `_PipeWriter` fix); `test_phase3b_wire_cpu` `3× 68/68 OK`; `test_ecosystem_bridges` `24/24 OK` post `enable_thinking=false` soak fix. `0` leaked threads, clean stderr, clean `git diff --check`.

## Live `1× B70` + `arcane-voice --serve` 3-Tenant Soak (`--soak-s 30`)
Measured boot VRAM (total **`20.73 GiB` / `32 GiB`**, **`11.27 GiB` free**):

| Tenant | Mode / KV / Ctx / Slots | Measured VRAM | Load | Configured `vram_est_mib` |
|---|---|---:|---:|---:|
| `muse-gsq-iq3xxs` (`main`, `HOST_EMBED=1`) | `balanced` / `f16` / `8192` / `4` | **`11.01 GiB`** | `7.56 s` | `14,336 MiB` |
| `qwen3.5-4b-q4km` (`fast`) | `balanced` / `f16` / `4096` / `1` | **`2.81 GiB`** | `4.01 s` | `3,200 MiB` |
| `qwen3-4b-q4km` (`translator`) | `lossless` / `f16` / `4096` / `8` | **`6.91 GiB`** | `2.07 s` | `8,192 MiB` |

Live suite result (`SOAK_WRAPPER_EXIT=0`, **`TOTAL_NEW_GPU_FAULTS=0`**, **`ORPHANS=0`**):
- **`health`:** `PASS` (`2.02 ms`, nested `capabilities.{realtime,stt_stream_ws}=true`).
- **`cors_pna`:** `PASS` (`socialstream.ninja`, `caption.ninja`, `tts.rocks` `204` exact-origin + `ACAPN: true`; foreign HTTP/WS `403`).
- **`voices`:** `PASS` (`3` voices: `af_heart`, `af_bella`, `am_adam`).
- **`tts_speech_and_stt_roundtrip`:** `PASS` (`WAV 383.52 ms`, `STT 214.65 ms`, `WER 0.2222` punctuation/case vs bare ref; chunked `PCM` `563.26 ms` TTFA; `barge_in_slot_released=true, complete=false`).
- **`translate_live_8lang`:** `PASS` (`mode="fork_kv"`, **`8/8` exact verbatim parity**, `ttft_ms=315.34 ms`, `total_ms=3251.57 ms`).
- **`stt_stream_ws`:** `PASS` (`ready_ok=true`, `vad_start=1.69 ms`, `first_partial=124.04 ms`, `3` stable events, `final_after_speech_end=744.74 ms`, `reset_ack_seqs=[501, 502]`, `reset_rtt=1.12 ms`).
- **`realtime_ws`:** `PASS` (30B `muse-gsq-iq3xxs` default `main` + CPU Whisper `263.38 ms`: `commit_to_first_audio_delta_ms=1047.82 ms`, **`t_cancel_to_response_done_cancelled_ms=1.16 ms`**, `post_cancel_audio_deltas=0`, `spoken_only_truncate=true`, `done_status="cancelled"`).
- **`soak` (`30.0 s` concurrent):** **`PASS`** (`tts=65`, `chat=20`, `realtime_barge_in=31`, `frames=1192`, `errors=[]`, `unfinished_workers=[]`, `active_workloads_ok=true`, `health_after_status=200`, client RSS `+2,996 KiB`, `MemAvailable` `105,739 -> 105,015 MiB`, `109,366 MiB` post-stop).

## Notes
- Run 1 failed only `worker_chat` (`text_len=0`) because `max_tokens=32` on `muse-gsq-iq3xxs` was consumed inside `<think>...</think>`. Run 2 passed 100% with `max_tokens=64` and `chat_template_kwargs: {"enable_thinking": False}`.
- Qwen3.5 appends `<think>\n\n</think>\n\n` during generation and omits it from assistant history, so greedy `KP` prefix restore is `0` on turn 2 for `qwen35` (non-thinking `qwen3` restores prompt + 2 tokens).
- Graceful `_close_locked()` retains its 20 s `quit_timeout` for clean shutdown flush (non-blocking abort path uses `0.1 s` `_tx_lock` wait).
