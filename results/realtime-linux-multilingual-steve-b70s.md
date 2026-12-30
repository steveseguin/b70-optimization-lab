# North Star #1 Track 1: Linux `/v1/realtime` Voice (`<500 ms`) & Multilingual Whisper STT (`steve-b70s`)

- **Date (UTC):** 2026-12-30
- **Host:** `steve-b70s` — AMD Ryzen Threadripper PRO 5955WX (16C/32T), `117 GiB` RAM, `1× Intel Arc Pro B70` card 0 (`0000:43:00.0`), `/mnt/raid-models` (`3.1T` free; `/` untouched at `50G` free)
- **Models & Toolchain:** `b70_engine` (`Qwen3-4B-Q4_K_M.gguf`, Lossless `kv=f16`, `ctx=4096`, `B70_PROF=0`), `arcane-voice` (`g++ 13.3.0`, `cmake 4.3.2`, AVX2-only `ZMM_COUNT=0`, stdlib-only `ldd`, 16 threads), `kokoro-82m` (`312 MiB`), `silero-vad-v5` (`1.2 MiB`), `whisper-base` (`282 MiB`, 245 F32 tensors, 99 languages, 80 mel bins, **`0 MiB` VRAM**), `whisper-tiny-en` (`145 MiB`, English-only baseline)
- **Base Commit:** `6b66f5ebf0` (post-`Wave-NC10` `9d01882a95`, `Wave-75M3B` `2fe30f1cf8`, `Wave C` `6b66f5ebf0`)
- **Models Stamp:** `opus=task-662+task-822 kimi=task-663+task-823+task-903 astra=task-791+task-883 carbon=7e947ab8+17bc66c4`
- **GPU Faults & Cleanup:** `PRE_FAULTS=6 POST_FAULTS=6 TOTAL_NEW_GPU_FAULTS=0`, `ZERO_ORPHANS=1`

## Summary

1. **Multilingual Whisper STT (`0 MiB` VRAM, pure C++20/g++ CPU):** Extended `arcane/voice/stt_whisper.hpp`, `voice_server.hpp`, and `arcane_voice.cpp` to load multilingual Whisper models (`80` and `128` mel bins, dynamic token IDs across `config.json`/`generation_config.json`/`added_tokens.json`/`tokenizer.json`, IEEE-754 F16→F32 safetensors loading verified across all `65,536/65,536` patterns, auto language detection + forced `<|lang|>` incl. `haw`/`yue` + bidirectional `jw`/`jv` alias parity, `task=transcribe|translate`, `no_speech_prob` / repetition-loop / RMS silence gates, UTF-8 model-name sanitization, `/v1/models`, and WS `ready.multilingual`). Exact `whisper-tiny-en` parity and default `{"text":...}` HTTP JSON compatibility preserved.
2. **Realtime Bridge & Telemetry:** Extended `arcane/serve/realtime_bridge.py` with P3A & GA `language` forwarding (explicit `"language":""` on clear, synchronous English-only rejection via `ready.multilingual`, FIFO per-`seq` rollback preserving unrelated keys like `instructions`), per-utterance bounded timing/language metadata, writer-dequeue `t_first_audio_delta` (`on_dequeue`), and opt-in `arcane.latency` (`B70_REALTIME_LATENCY_EVENTS=1`, default OFF preserving `#759` strict wire contract). Added standalone stdlib benchmark `arcane/tests/bench_realtime_multilingual_linux.py` (`--self-test 161/161` after `#784`).
3. **Issue `#780` Fixed:** `StreamingVadStt::finalize()` now unconditionally calls `recognize()` (dead `speculative_text_` removed; built-in `WhisperHypothesis` bit-exact `+0.0f` memoizer preserved; `-0.0f`, quiet nonzero, custom length-sensitive callbacks, rollover, flush, and exception guards covered and mutation-tested in `test_voice_p2e_cpu.cpp`).

## Live Solo-GPU `1× B70` (Card 0) `/v1/realtime` Results (`Qwen3-4B-Q4_K_M`, Lossless `kv=f16`)

*Prior Phase-3B Linux baseline ([`results/realtime-phase3b.json`](realtime-phase3b.json), 30B Muse `muse-gsq-iq3xxs` LLM + 6-thread CPU Whisper configuration): Clock A `1,047.82 ms`. That run used a different model and configuration from the `Qwen3-4B` + 16-thread `whisper-base` / `whisper-tiny-en` runs below, so `3.46×` / `4.67×` compare **system configurations**, not a controlled same-model optimization A/B (see [Raw Receipts & `#784` Audio-End Semantics](#raw-receipts-provenance--784-audio-end-semantics)).*

### Clock A (`commit_to_first_audio_delta_ms`, excluding VAD hold) & Per-Stage Breakdown

| STT Model | Turn | Wire First Audio | `commit → stt` | `stt → llm` | `llm → clause` | `clause → tts` | `tts → wire` | Target (`<500 ms`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`whisper-base`** (99 langs) | T1 (cold) | **`448.90 ms`** | `197.88 ms` | `131.86 ms` | `24.02 ms` | `93.22 ms` | `0.50 ms` | **PASS** |
| **`whisper-base`** (99 langs) | T2 (warm) | **`305.64 ms`** | `153.28 ms` | `51.92 ms` | `17.11 ms` | `82.29 ms` | `0.46 ms` | **PASS** |
| **`whisper-base`** (99 langs) | T3 (warm) | **`299.33 ms`** | `150.16 ms` | `52.66 ms` | `18.15 ms` | `77.31 ms` | `0.37 ms` | **PASS** |
| `whisper-tiny-en` (EN-only) | T1 (cold) | **`343.43 ms`** | `96.35 ms` | `125.23 ms` | `23.97 ms` | `96.34 ms` | `0.34 ms` | **PASS** |
| `whisper-tiny-en` (EN-only) | T2 (warm) | **`227.26 ms`** | `73.90 ms` | `52.03 ms` | `17.55 ms` | `82.77 ms` | `0.53 ms` | **PASS** |
| `whisper-tiny-en` (EN-only) | T3 (warm) | **`221.50 ms`** | `70.17 ms` | `50.23 ms` | `17.84 ms` | `82.29 ms` | `0.47 ms` | **PASS** |

- **`whisper-base` warm mean:** **`302.49 ms`** (**`3.46×` ratio** vs `1,047.82 ms` — different-model/configuration comparison, **not** a controlled same-model A/B).
- **`whisper-tiny-en` warm mean:** **`224.38 ms`** (**`4.67×` ratio** vs `1,047.82 ms` — different-model/configuration comparison, **not** a controlled same-model A/B).

### Clock B (`speech_stopped_to_first_audio_delta_ms`, VAD `silence_duration_ms=384`, `speculative_silence_ms=128`) & Barge-In

| STT Model | Clock B Run 1 | Clock B Run 2 | Clock B Mean | `stt → llm` | Barge-in Cancel → `done(cancelled)` | Deltas After `done` |
|---|---:|---:|---:|---:|---:|---:|
| **`whisper-base`** | **`269.56 ms`** | **`272.45 ms`** | **`271.00 ms`** | `2.74–2.98 ms` | **`0.59 ms`** | **`0`** (`2` in-flight pre-`done`) |
| `whisper-tiny-en` | **`180.14 ms`** | **`183.05 ms`** | **`181.59 ms`** | — | **`0.72 ms`** | **`0`** (`4` in-flight pre-`done`) |

*Clock B reports elapsed time from client receipt of `input_audio_buffer.speech_stopped` (i.e., after the `384 ms` VAD overhang hold); the pre-`#784` field `audio_end_sent_to_first_audio_delta_ms` (`scheduled_clip_end` theoretical estimate — **not** actual send completion and **not** speaker playback latency) was `255.60 / 264.35 ms` for `whisper-base` and `166.45 / 173.01 ms` for `whisper-tiny-en`.*

## Raw Receipts, Provenance, & `#784` Audio-End Semantics

### Retained Raw JSON Receipts and Exact Counts

Both raw pre-`#784` live receipts are retained byte-for-byte (verified identical SHA-256 to the `/tmp/track1_bench/` originals; inspected and confirmed free of bearer tokens, API keys, secrets, and user-home paths — they contain only loopback URLs `127.0.0.1:18081` / `18082` and temporary `/tmp/track1_bench/audio/...` clip paths):

- [`results/realtime-linux-multilingual-whisper-base.json`](realtime-linux-multilingual-whisper-base.json) — SHA-256 `a55c987038cb672d4f117f9497651ac25bcb0153877c861f79a2f576d8753a73`, `started_utc = 2026-12-30T04:26:16.554112+00:00`, `elapsed_s = 14.548`.
- [`results/realtime-linux-multilingual-whisper-tiny-en.json`](realtime-linux-multilingual-whisper-tiny-en.json) — SHA-256 `0f278dd5996f7c2f60391a527801b7297a35206fe76f96697cc45cc0ee027955`, `started_utc = 2026-12-30T04:26:37.302635+00:00`, `elapsed_s = 10.684`.

Exact counts across both files:

- **Clock A turns: `6` total** (`3` per receipt: `T1` cold + `T2`, `T3` warm). All `6` completed (`done_status="completed"`, `ok=True`), with `commit_to_first_audio_delta_ms` `[448.9, 305.64, 299.33]` (`whisper-base`) and `[343.43, 227.26, 221.5]` (`whisper-tiny-en`), and `latency_events_captured=True` (`arcane.latency` breakdowns on every turn).
- **Clock B runs: `4` total** (`2` per receipt). All `4` had `ok=True` and `done_status="completed"`; `speech_end_to_first_audio_delta_ms` values `[269.56, 272.45]` (mean `271.00 ms`) and `[180.14, 183.05]` (mean `181.59 ms`). All `4` transcripts matched `"What is the capital of France?"`.
- **Barge-in cancellation receipts: `2` total** (`1` per receipt). Both reached `done_status="cancelled"` on the matching `response.id` (the cancellation loop only records `done_status` when `response.done.response.id == response_id`). Recorded item IDs and cancel timings:
  - `whisper-base`: `item_id = "item_b57b2525211d4c999226"`, cancel→`done(cancelled)` = **`0.59 ms`**, `post_cancel_audio_deltas = 2` (in-flight after cancel sent, before `done`), `post_cancel_audio_deltas_after_done = 0`.
  - `whisper-tiny-en`: `item_id = "item_3b46a51ee7554b5b929b"`, cancel→`done(cancelled)` = **`0.72 ms`**, `post_cancel_audio_deltas = 4`, `post_cancel_audio_deltas_after_done = 0`.
- **Matched response IDs:** On all **`4/4` Clock B runs**, `ok=True` with `done_status="completed"` proves the pre-`#784` strict completion check passed — i.e., `response.audio.delta` carried a non-null `response_id` and `response.done` carried the exact same `response.id` (`done_response_id == response_id`). Likewise on the **`2/2` barge-in receipts**, `done(cancelled)` was accepted only for the cancelled `response.id`. The pre-`#784` schema did **not** serialize literal `resp_...` strings into the JSON (so none can be quoted retroactively); post-`#784` runs now serialize both `response_id` and `done_response_id` on every Clock B run. Clock A's `6` turns record `done_status="completed"` without response-ID fields.
- **Why both raw receipts have `ok: false` / `functional_ok: false` despite `errors: []` and `schema_errors: []`:** The benchmark's functional gate required `barge_in.ok` (`post_cancel_audio_deltas == 0`) and `hallucination_free_all`. Both failed honestly: `2` and `4` in-flight audio deltas arrived after `response.cancel` was sent (though `0` arrived after `done(cancelled)`), and the `-53.98 dBFS` hiss clips produced non-empty transcripts (`whisper-base`: fan & pink; `whisper-tiny-en`: fan, white & pink — below). Clock A / Clock B timing samples themselves are complete and valid.

### Model, Binary, and Input Provenance

- **LLM & realtime server:** `universal_server.py` (`0.5.0-arcane`, `p3a` dialect) on `http://127.0.0.1:18081` wrapping `b70_engine` (`$HOME/.local/bin/b70_engine`, SHA-256 `774fc3ef80c9ca3d4b0cf5f2c5abe55f80bcacf2640b70f3730e7ddf78a0777c`), model `/mnt/raid-models/models/unsloth--Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf` served as `qwen3-4b-q4km` (`--card 0`, `--ctx 4096`, `--kv f16`, `--mode lossless`, `B70_PROF=0`, `B70_REALTIME_LATENCY_EVENTS=1`, `2.94 GiB` VRAM). Session `max_response_output_tokens=128`, `voice=af_heart`.
- **Voice binary & STT/TTS models:** `/tmp/arcane-voice-matrix/avx2/arcane-voice` (AVX2 matrix build, SHA-256 `b4b1661fdbea7184bff386f4064e3273db46d561bb4ae48fb3467c33645edc6d`, `g++ 13.3.0` CMake release) on `http://127.0.0.1:18082`, weights dir `/mnt/raid-models/models/voice`:
  - `whisper-base`: 245 tensors bound, `72,593,920` params, 80 mel bins, 99 languages, **16 threads**, `0 MiB` VRAM.
  - `whisper-tiny-en`: 167 tensors bound, `37,760,256` params, 80 mel bins, English-only, **16 threads**, `0 MiB` VRAM.
  - `kokoro-82m` TTS: `546/548` tensors bound, 16 threads, `24 kHz` s16le output.
- **Clock B VAD config:** `server_vad` (`create_response=True`, `interrupt_response=True`), `silence_duration_ms=384`, derived `speculative_silence_ms=128`, `input_audio_sample_rate=24000`, realtime `language` omitted (`realtime_language=""`, auto/en per model).
- **Clock A / Clock B input audio:** `audio-dir:/tmp/track1_bench/audio/en/q1.wav` — mono 16 kHz PCM16LE WAV of SHA-256 `9546fa303c167178796be39534dd47c9d4e48f06eaf7f9542ddbead73ed76db5` (`72,800` PCM bytes = `2,275.0 ms`), reference `"What is the capital of France?"`. Resampled linearly to `24 kHz` for realtime streaming (`109,200` bytes = `2,275.0 ms`, PCM SHA-256 `e593a60782e2a35a80e728c5af76e990fe7da41652a2e66bff49e934724751d7`). Computed deterministically from those PCM samples at threshold `256`, `last_voiced_sample_end_bytes` is `87,866` bytes (embedded trailing silence inside the clip = `444.46 ms`) — the pre-`#784` receipt did not record post-send timestamps to pair with it.
- **HTTP SNR / silence fixtures:** `clips_loaded=4` (`clip_languages=['en', 'unknown']`): `en/q1.wav` (`72,800` bytes PCM @ 16 kHz, SHA-256 prefix `9546fa30…`), `en/q2.wav` (`91,200` bytes @ 16 kHz, WAV SHA-256 `72c54b8222d490e3b91d50aee7abae0373f1590a657d262da2c8efe31ff578a0`), and `q1_24k.wav` / `q2_24k.wav` (24 kHz resamples). Base commit recorded for the campaign: `6b66f5ebf0`; cleanup verified `PRE_FAULTS=6 POST_FAULTS=6 TOTAL_NEW_GPU_FAULTS=0`, `ZERO_ORPHANS=1`.

### Pre-`#784` `audio_end_sent_to_*` vs Post-`#784` Audio-End Separation

- **What pre-`#784` `audio_end_sent_to_*` actually measured:** In the retained raw receipts, `audio_end_sent_to_speech_stopped_ms` and `audio_end_sent_to_first_audio_delta_ms` were computed from `t_speech_end_wall = t_start + len(pcm) / (rate * 2.0)` — a **theoretical real-time schedule estimate** of when the clip ought to finish being paced out. They are **NOT actual send completion** (they ignore WebSocket/socket send stalls, scheduling lag, and partial-frame boundaries) and **NOT speaker playback latency** (no client acoustic-playback timestamp is observed). In the retained data, `audio_end_sent_to_speech_stopped_ms` was negative (`-13.96 / -8.10 ms` on `whisper-base`, `-13.69 / -10.04 ms` on `whisper-tiny-en`) because `speech_stopped` arrived slightly before that theoretical clip-end instant (retained unclamped). The new `scheduled_clip_end_*` fields report the identical quantity under an honest name.
- **Issue `#784` separation in `arcane/tests/bench_realtime_multilingual_linux.py`:** Clock A (`commit_to_first_audio_delta_ms`) and client-receipt Clock B (`speech_end_to_first_audio_delta_ms` from `input_audio_buffer.speech_stopped` receipt time) are unchanged. Each Clock B run additionally reports **three** distinct end-of-clip references (metadata in `clock_b.audio_end_note` and `clock_b.audio_end_references`, all explicitly **none of which is speaker playback latency**):
  1. **`scheduled_clip_end`** (`t_start + len(pcm)/(rate*2.0)`): `scheduled_clip_end_to_speech_stopped_ms`, `scheduled_clip_end_to_first_audio_delta_ms` — theoretical schedule only, explicitly not actual send completion.
  2. **`last_source_pcm_sent`**: `last_source_pcm_sent_to_speech_stopped_ms`, `last_source_pcm_sent_to_first_audio_delta_ms` — single `clock()` sample immediately after `conn.send("input_audio_buffer.append", ...)` returns on the **final 20 ms frame containing any byte of source `pcm`** (`pos < len(pcm)` before incrementing `pos`). Captures real client send completion of source PCM, including send stalls and partial final frames.
  3. **`last_voiced_pcm_sent`** (plus `voiced_end_bytes` and `embedded_trailing_silence_ms`): `last_voiced_pcm_sent_to_speech_stopped_ms`, `last_voiced_pcm_sent_to_first_audio_delta_ms`, `embedded_trailing_silence_ms` — measured at post-`send` time on the final frame containing any byte before `voiced_end_bytes`, computed by `last_voiced_sample_end_bytes(pcm, threshold=256)` (last PCM16LE sample with `abs(sample) >= 256`, deterministic threshold **`256`**, `0` if none). `embedded_trailing_silence_ms = (len(pcm) - voiced_end_bytes) / (rate * 2.0) * 1000.0` quantifies trailing silence embedded inside the source PCM. When `voiced_end_bytes == 0` (all-silent input), `last_voiced_*` timestamps/metrics are `None` while `embedded_trailing_silence_ms` equals the full clip duration.
- **Strictness & negative-delta policy (`#784`):** Negative deltas (first audio arriving before a reference timestamp) are preserved and **never clamped to `0`**. A run has `ok=True` iff `speech_end_ms is not None and done_status == "completed"` with a nonempty string `response_id` equal to `done_response_id` (first audio delta has nonempty base64-decoded PCM and that nonempty `response_id`), and `error_ev is None` (`response.done` and `error` are terminal for event processing; `done → audio` and terminal errors fail closed). Receipts use `schema_version: 2` (`validate_receipt` rejects legacy v1 and non-finite timing fields). `run_clock_b` timing aggregates (`speech_end_to_first_audio_delta_ms` list and `mean_ms`) include only `ok=True` runs with non-null `speech_end_to_first_audio_delta_ms`; missing audio, `error` events, failed statuses (`failed`/`cancelled`), and mismatched/missing `response.id` all yield `ok=False` and are excluded from aggregates. `run_clock_b_once` accepts injectable `clock`, `mono_clock`, `sleeper`, and `conn_factory` defaults (`time.perf_counter`, `time.monotonic`, `time.sleep`, `RtConn`), and `--self-test` covers all 5 required `#784` cases offline with zero real sleeping.

## Multilingual Sweep, Noise SNR WER, & Honest Silence/Hiss Findings

- **10-Language HTTP Sweep (`auto,en,fr,es,de,ja,ko,pt,it,nl`):**
  - **`whisper-base`:** **`10/10 HTTP 200`** (`155.7–189.1 ms`, all 10 accepted and echoed `detected_language`).
  - **`whisper-tiny-en`:** **`2/10 HTTP 200`** (`auto`, `en`); all 8 non-English codes cleanly rejected `HTTP 400`.
- **`whisper-base` Clean & Additive Noise SNR (`16 kHz` `q1.wav` / `q2.wav`):**
  - `q1.wav` (`"What is the capital of France?"`): **`WER = 0.0000`** across `clean` (`165.8 ms`, `no_speech=0.0905`), `+10 dB` (`172.7 ms`, `0.1037`), `+5 dB` (`173.3 ms`, `0.1039`), and **`0 dB` (`169.7 ms`, `0.1014`)**.
  - `q2.wav` (`"Name one major river that flows through it."`): **`WER = 0.0000`** across `clean` (`182.8 ms`, `0.0203`), `+10 dB` (`182.9 ms`, `0.0344`), and `+5 dB` (`178.3 ms`, `0.0857`); `0 dB`: `WER = 0.75` (`0.2186`, `"No more major weapon that plays too much."`).
- **Silence & `-53.98 dBFS` Hiss (`--stt-min-rms` default `0` / off):**
  - **`whisper-base`:** `pure_silence` (`0.85 ms`) → `""` (`PASS`); `white_hiss_low` (`no_speech_prob=0.9378`) → `""` (`PASS`); **`fan_hiss_low` (`no_speech_prob=0.9142`) & `pink_hiss_low` (`no_speech_prob=0.9172`)** emitted `"Thank you."` (`FAIL` under strict zero-text gate because `avg_logprob` exceeded `logprob_threshold=-1.0`, despite `>91%` `no_speech_prob` vs `0.02–0.10` on real speech — callers can gate with `--stt-min-rms`, Silero VAD, or `no_speech_prob`).
  - **`whisper-tiny-en`:** `pure_silence` → `""`; all 3 `-53.98 dBFS` hiss clips hallucinated (`FAIL`, English-only gates off by default for exact backward compatibility): in the retained receipts, `fan_hiss_low` and `pink_hiss_low` emitted `"."` (`no_speech_prob=0.9198` and `0.9169`) and `white_hiss_low` emitted `"you"` (`no_speech_prob=0.9049`), all with non-empty text so `hallucination_free=False` (`hallucination_free_all=False`).
  - **Equal-power SNR (`0 dB`, signal power equals noise power — not negative SNR; `q2.wav` @ `0 dB`) remains a hard miss** (`WER = 0.75`, `"No more major weapon that plays too much."` vs `"Name one major river that flows through it."`), and the 8 non-English language codes on `whisper-tiny-en` were all rejected `HTTP 400` (`2/10` accepted, never counted as multilingual support).

## Verification Matrix & Audits

- **4-Mode `arcane/voice` C++ CPU Matrix (`ARCANE_VOICE_REQUIRE_WEIGHTS=1`):**
  - `portable` (`Release`): `4/4 PASS` (`26.61 s`)
  - `scalar` (`-DARCANE_VOICE_NO_AVX2=1`): `4/4 PASS` (`27.18 s`)
  - `avx2` (`-mavx2 -mfma -mf16c`): `4/4 PASS` (`26.36 s`)
  - `asan+ubsan` (`-DARCANE_VOICE_POISON_BUFFERS=1`): `4/4 PASS` (`75.55 s`)
  - Suites: `foundation 44/44`, `p2d 29/29`, `p2e 55/55` (`242,892` checks), `p2f 38/38` (`1,039` checks).
  - `ldd` stdlib-only (`libstdc++`, `libm`, `libgcc_s`, `libc`), **`ZMM_COUNT=0`**.
  - `whisper-base --verify`: **PASS** (`245/245` tensors bound, `72,593,920` params, `259 ms` load, `0.0000` WER ignoring compound spelling, `213.7 ms` / `223.2 ms` bit-identical).
- **Python Serve Suite:** `test_ws_realtime_cpu` **`131/131 OK`** (`-B` and `-O`, 1 skipped), `bench_realtime_multilingual_linux.py --self-test` **`86/86 OK`** at campaign time, now **`161/161 OK`** after `#784` clock-semantics additions (wired into `.github/workflows/repository-hygiene.yml`).
- **Audits:** Carbon Pro (`7e947ab8` scout + `17bc66c4` audit `0/2/9`), Codex Astra 6.3 `high` (`task-791` r1 `0/5/9` → `task-883` r2 `0/1/8` with **0 P0 / 0 P1** on all C++ / `#780` / receipt / silence-failure paths; remaining 1 P1 + 6 Python P2s resolved and regression-tested in Kimi r3 `task-903`).
- **Remaining Caveats:** Real `large-v3` (128-mel/F16) tested only on synthetic checkpoints; native non-English recordings (vs IPA-spoken English Kokoro) and Track 2 (`Qwen3-ASR-0.6B`) remain deferred unless real noisy 8-lang WER warrants it; Kokoro TTS (`g2p_en.hpp`) remains English-only.
