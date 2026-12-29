# Wave-P2E — Bare-Metal Zero-Dependency Whisper-tiny.en STT + `StreamingVadStt` + Kokoro→Whisper Round-Trip

- **Date:** 2026-12-29 (UTC)
- **Base commit:** `1108fb2fba` (Wave-P2D)
- **models:** `opus=impl kimi=r1-fix+r2-fix astra=r1+r2+r3+r4-xhigh-audit(PASS) carbon=scout+r1+r2+r3-audit`
- **playbook:** `no-change(CPU-only zero-dep Whisper-tiny.en STT + StreamingVadStt; no GPU kernel or hardware-ceiling changes)`

## Summary
Implemented clean-room, **zero-third-party-dependency** C++20 **Whisper-tiny.en STT** (`arcane/voice/stt_whisper.hpp`: `167/167` pure `F32` tensors, `37,760,256` params, Apache-2.0, `[50257, 50362]` English-only prompt, Slaney `n_fft=400` log-mel, exact `erff` GELU, tied `lm_head`, KV-cached decoder, `> 30 s` quiet-cut chunking) plus **`StreamingVadStt`** (Silero v6.3 `224 ms` pre-roll, onset/overhang, `28 s` rollover, LocalAgreement-2 `stable`, monotonic `rev`), in-memory WAV/PCM16 helpers (`audio_io.hpp`), and CLI `--stt` + `--verify` Kokoro→Whisper round-trip (`arcane_voice.cpp`). Zero `mmap`, zero `%zmm`, portable runtime dispatch (`ldd` stdlib-only).

## Audit Closure (R1 → R4)
- **R1:** Carbon Pro (`0/1/9 FAIL`) + Astra `xhigh` (`0/6/9 FAIL`) → folded all 6 P1s (`norm()` vs `cfg_.d_model`, `DecoderState` owner/dim checks, `LogMel` overflow/null/non-finite guards, non-copyable `WhisperModel` + locked `run_locked()`, `has_speech_` partial gate, `equivalent()` alias check) + clean P2s.
- **R2:** Carbon Pro (`0/0/0 PASS`) + Astra `xhigh` (`0/1/8 FAIL`) → folded moved-from `tts::Mat` zeroing + `cross_v.data() != nullptr`, monotonic atomic `owner_id_`, explicit JSON `Kind::Null` rejection, `symlink_status()` for dangling `generation_config.json`, lock-free `tensors()`/`parameters()`, `flush()`/overhang/rollover scope guards, `weakly_canonical()` + missing `--in` check.
- **R3:** Carbon Pro (`0/0/2 FAIL` test-only, prod `0/0`) + Astra `xhigh` (`0/1/2 FAIL`) → folded `flush()` calling `process_pending(events, /*allow_partials=*/false)`, rejecting explicit empty `--in=`/`--in ""`, and adding `"no_timestamps_token_id":591` + key-name assertion to `null_gens` fixtures.
- **R4 Final Sign-Off:** **Codex Astra 6.3 `xhigh` R4 (`task-23777`): `P0=0 P1=0 P2=0` — `VERDICT: PASS`.**
- *Intentionally deferred P2:* `audio_io.hpp:121,209-212` trailing 1–7 byte incomplete chunk header inside declared RIFF boundary (kept clear of Wave-P2B parser).

## Verification (CMake Release Portable, no `-mavx2`)
- **Live `--verify` (`PASS`, `149 ms` Whisper load):**
  - **Kokoro-82M (`4.550 s`, `af_heart`):** `225.3 ms` (`RTF 0.0495`, `20.2×` RT).
  - **`"Hello world, this is Arcane Voice running completely bare metal."`:** **`115.8 ms` (`RTF 0.0255`, `39×` RT)** (`mel 1.5`, `enc 59.7`, `dec 52.4 ms`, `12 tok`), **strict WER `0.0000` / compound `0.0000`**.
  - **Pangram (`"The quick brown fox jumps over the lazy dog near the river bank."`):** **`117.4 ms` (`RTF 0.0262`)** (`mel 1.4`, `enc 57.2`, `dec 56.8 ms`, `14 tok`), heard `"…riverbank."` — **strict WER `0.1538` / compound-normalized `0.0000`** (matches reference `mini_whisper` verbatim).
  - **Streaming VAD+STT round-trip:** `12` partial, `8` stable, `2` final — **both utterances strict WER `0.0000`**.
- **Accuracy:** Slaney `mel_filters` vs `preprocessor_config.json` `max_abs_err = 1.86265e-9`; cached decoder vs FP64 `5.79e-6`.
- **Test matrix (`ARCANE_VOICE_REQUIRE_WEIGHTS=1`, `0` skipped):** `test_voice_foundation_cpu` `41/41` × 4, `test_voice_p2d_cpu` `27/27` × 4, **`test_voice_p2e_cpu` `29/29` × 4 (`87,050` checks each)** across Portable / Scalar / AVX2 / ASan+UBSan+LSan, plus TSan `26/26` (`0` data races on R1 pass) and CMake `ctest` **`3/3 PASS` (`8.81 s`)**.
- **Hygiene:** `ldd` stdlib-only, `objdump %zmm == 0`, `--in=`/`--in ""` exit `2` with no output file created, `env-check --strict-allowlist` `ok: true (65/22/7/0/0)`.
