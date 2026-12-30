# North Star #1 Track 1: Linux `/v1/realtime` Voice (`<500 ms`) & Multilingual Whisper STT (`steve-b70s`)

- **Date (UTC):** 2026-12-30
- **Host:** `steve-b70s` — AMD Ryzen Threadripper PRO 5955WX (16C/32T), `117 GiB` RAM, `1× Intel Arc Pro B70` card 0 (`0000:43:00.0`), `/mnt/raid-models` (`3.1T` free; `/` untouched at `50G` free)
- **Models & Toolchain:** `b70_engine` (`Qwen3-4B-Q4_K_M.gguf`, Lossless `kv=f16`, `ctx=4096`, `B70_PROF=0`), `arcane-voice` (`g++ 13.3.0`, `cmake 4.3.2`, AVX2-only `ZMM_COUNT=0`, stdlib-only `ldd`, 16 threads), `kokoro-82m` (`312 MiB`), `silero-vad-v5` (`1.2 MiB`), `whisper-base` (`282 MiB`, 245 F32 tensors, 99 languages, 80 mel bins, **`0 MiB` VRAM**), `whisper-tiny-en` (`145 MiB`, English-only baseline)
- **Base Commit:** `6b66f5ebf0` (post-`Wave-NC10` `9d01882a95`, `Wave-75M3B` `2fe30f1cf8`, `Wave C` `6b66f5ebf0`)
- **Models Stamp:** `opus=task-662+task-822 kimi=task-663+task-823+task-903 astra=task-791+task-883 carbon=7e947ab8+17bc66c4`
- **GPU Faults & Cleanup:** `PRE_FAULTS=6 POST_FAULTS=6 TOTAL_NEW_GPU_FAULTS=0`, `ZERO_ORPHANS=1`

## Summary

1. **Multilingual Whisper STT (`0 MiB` VRAM, pure C++20/g++ CPU):** Extended `arcane/voice/stt_whisper.hpp`, `voice_server.hpp`, and `arcane_voice.cpp` to load multilingual Whisper models (`80` and `128` mel bins, dynamic token IDs across `config.json`/`generation_config.json`/`added_tokens.json`/`tokenizer.json`, IEEE-754 F16→F32 safetensors loading verified across all `65,536/65,536` patterns, auto language detection + forced `<|lang|>` incl. `haw`/`yue` + bidirectional `jw`/`jv` alias parity, `task=transcribe|translate`, `no_speech_prob` / repetition-loop / RMS silence gates, UTF-8 model-name sanitization, `/v1/models`, and WS `ready.multilingual`). Exact `whisper-tiny-en` parity and default `{"text":...}` HTTP JSON compatibility preserved.
2. **Realtime Bridge & Telemetry:** Extended `arcane/serve/realtime_bridge.py` with P3A & GA `language` forwarding (explicit `"language":""` on clear, synchronous English-only rejection via `ready.multilingual`, FIFO per-`seq` rollback preserving unrelated keys like `instructions`), per-utterance bounded timing/language metadata, writer-dequeue `t_first_audio_delta` (`on_dequeue`), and opt-in `arcane.latency` (`B70_REALTIME_LATENCY_EVENTS=1`, default OFF preserving `#759` strict wire contract). Added standalone stdlib benchmark `arcane/tests/bench_realtime_multilingual_linux.py` (`--self-test 86/86`).
3. **Issue `#780` Fixed:** `StreamingVadStt::finalize()` now unconditionally calls `recognize()` (dead `speculative_text_` removed; built-in `WhisperHypothesis` bit-exact `+0.0f` memoizer preserved; `-0.0f`, quiet nonzero, custom length-sensitive callbacks, rollover, flush, and exception guards covered and mutation-tested in `test_voice_p2e_cpu.cpp`).

## Live Solo-GPU `1× B70` (Card 0) `/v1/realtime` Results (`Qwen3-4B-Q4_K_M`, Lossless `kv=f16`)

*Prior Phase-3B Linux baseline (`results/realtime-phase3b.json`, 30B `muse-gsq-iq3xxs`, `whisper-tiny-en` 6t): Clock A `1,047.82 ms`.*

### Clock A (`commit_to_first_audio_delta_ms`, excluding VAD hold) & Per-Stage Breakdown

| STT Model | Turn | Wire First Audio | `commit → stt` | `stt → llm` | `llm → clause` | `clause → tts` | `tts → wire` | Target (`<500 ms`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`whisper-base`** (99 langs) | T1 (cold) | **`448.90 ms`** | `197.88 ms` | `131.86 ms` | `24.02 ms` | `93.22 ms` | `0.50 ms` | **PASS** |
| **`whisper-base`** (99 langs) | T2 (warm) | **`305.64 ms`** | `153.28 ms` | `51.92 ms` | `17.11 ms` | `82.29 ms` | `0.46 ms` | **PASS** |
| **`whisper-base`** (99 langs) | T3 (warm) | **`299.33 ms`** | `150.16 ms` | `52.66 ms` | `18.15 ms` | `77.31 ms` | `0.37 ms` | **PASS** |
| `whisper-tiny-en` (EN-only) | T1 (cold) | **`343.43 ms`** | `96.35 ms` | `125.23 ms` | `23.97 ms` | `96.34 ms` | `0.34 ms` | **PASS** |
| `whisper-tiny-en` (EN-only) | T2 (warm) | **`227.26 ms`** | `73.90 ms` | `52.03 ms` | `17.55 ms` | `82.77 ms` | `0.53 ms` | **PASS** |
| `whisper-tiny-en` (EN-only) | T3 (warm) | **`221.50 ms`** | `70.17 ms` | `50.23 ms` | `17.84 ms` | `82.29 ms` | `0.47 ms` | **PASS** |

- **`whisper-base` warm mean:** **`302.49 ms`** (**`3.46×` faster** than `1,047.82 ms`).
- **`whisper-tiny-en` warm mean:** **`224.38 ms`** (**`4.67×` faster** than `1,047.82 ms`).

### Clock B (`speech_stopped_to_first_audio_delta_ms`, VAD `silence_duration_ms=384`, `speculative_silence_ms=128`) & Barge-In

| STT Model | Clock B Run 1 | Clock B Run 2 | Clock B Mean | `stt → llm` | Barge-in Cancel → `done(cancelled)` | Deltas After `done` |
|---|---:|---:|---:|---:|---:|---:|
| **`whisper-base`** | **`269.56 ms`** | **`272.45 ms`** | **`271.00 ms`** | `2.74–2.98 ms` | **`0.59 ms`** | **`0`** (`2` in-flight pre-`done`) |
| `whisper-tiny-en` | **`180.14 ms`** | **`183.05 ms`** | **`181.59 ms`** | — | **`0.72 ms`** | **`0`** (`4` in-flight pre-`done`) |

*Clock B reports elapsed time from client receipt of `input_audio_buffer.speech_stopped` (i.e., after the `384 ms` VAD overhang hold); `audio_end_sent → first_audio_delta` for `whisper-base` was `255.60 / 264.35 ms`.*

## Multilingual Sweep, Noise SNR WER, & Honest Silence/Hiss Findings

- **10-Language HTTP Sweep (`auto,en,fr,es,de,ja,ko,pt,it,nl`):**
  - **`whisper-base`:** **`10/10 HTTP 200`** (`155.7–189.1 ms`, all 10 accepted and echoed `detected_language`).
  - **`whisper-tiny-en`:** **`2/10 HTTP 200`** (`auto`, `en`); all 8 non-English codes cleanly rejected `HTTP 400`.
- **`whisper-base` Clean & Additive Noise SNR (`16 kHz` `q1.wav` / `q2.wav`):**
  - `q1.wav` (`"What is the capital of France?"`): **`WER = 0.0000`** across `clean` (`165.8 ms`, `no_speech=0.0905`), `+10 dB` (`172.7 ms`, `0.1037`), `+5 dB` (`173.3 ms`, `0.1039`), and **`0 dB` (`169.7 ms`, `0.1014`)**.
  - `q2.wav` (`"Name one major river that flows through it."`): **`WER = 0.0000`** across `clean` (`182.8 ms`, `0.0203`), `+10 dB` (`182.9 ms`, `0.0344`), and `+5 dB` (`178.3 ms`, `0.0857`); `0 dB`: `WER = 0.75` (`0.2186`, `"No more major weapon that plays too much."`).
- **Silence & `-53.98 dBFS` Hiss (`--stt-min-rms` default `0` / off):**
  - **`whisper-base`:** `pure_silence` (`0.85 ms`) → `""` (`PASS`); `white_hiss_low` (`no_speech_prob=0.9378`) → `""` (`PASS`); **`fan_hiss_low` (`no_speech_prob=0.9142`) & `pink_hiss_low` (`no_speech_prob=0.9172`)** emitted `"Thank you."` (`FAIL` under strict zero-text gate because `avg_logprob` exceeded `logprob_threshold=-1.0`, despite `>91%` `no_speech_prob` vs `0.02–0.10` on real speech — callers can gate with `--stt-min-rms`, Silero VAD, or `no_speech_prob`).
  - **`whisper-tiny-en`:** `pure_silence` → `""`; all 3 `-53.98 dBFS` hiss clips hallucinated (`FAIL`, English-only gates off by default for exact backward compatibility).

## Verification Matrix & Audits

- **4-Mode `arcane/voice` C++ CPU Matrix (`ARCANE_VOICE_REQUIRE_WEIGHTS=1`):**
  - `portable` (`Release`): `4/4 PASS` (`26.61 s`)
  - `scalar` (`-DARCANE_VOICE_NO_AVX2=1`): `4/4 PASS` (`27.18 s`)
  - `avx2` (`-mavx2 -mfma -mf16c`): `4/4 PASS` (`26.36 s`)
  - `asan+ubsan` (`-DARCANE_VOICE_POISON_BUFFERS=1`): `4/4 PASS` (`75.55 s`)
  - Suites: `foundation 44/44`, `p2d 29/29`, `p2e 55/55` (`242,892` checks), `p2f 38/38` (`1,039` checks).
  - `ldd` stdlib-only (`libstdc++`, `libm`, `libgcc_s`, `libc`), **`ZMM_COUNT=0`**.
  - `whisper-base --verify`: **PASS** (`245/245` tensors bound, `72,593,920` params, `259 ms` load, `0.0000` WER ignoring compound spelling, `213.7 ms` / `223.2 ms` bit-identical).
- **Python Serve Suite:** `test_ws_realtime_cpu` **`131/131 OK`** (`-B` and `-O`, 1 skipped), `bench_realtime_multilingual_linux.py --self-test` **`86/86 OK`**.
- **Audits:** Carbon Pro (`7e947ab8` scout + `17bc66c4` audit `0/2/9`), Codex Astra 6.3 `high` (`task-791` r1 `0/5/9` → `task-883` r2 `0/1/8` with **0 P0 / 0 P1** on all C++ / `#780` / receipt / silence-failure paths; remaining 1 P1 + 6 Python P2s resolved and regression-tested in Kimi r3 `task-903`).
- **Remaining Caveats:** Real `large-v3` (128-mel/F16) tested only on synthetic checkpoints; native non-English recordings (vs IPA-spoken English Kokoro) and Track 2 (`Qwen3-ASR-0.6B`) remain deferred unless real noisy 8-lang WER warrants it; Kokoro TTS (`g2p_en.hpp`) remains English-only.
