# Windows realtime latency and interruption

29 December 2026 · AI-5090 · Intel Core Ultra 7 265K · 64 GiB installed · Windows 11 Pro 25H2 26200.7840 x64 · Intel Graphics Xe-LPG 8086:7d67, 64 CUs, driver 32.0.101.9261 · Intel oneAPI icx 2026.2.1 build 20261118

- models: opus=none kimi=none astra=none carbon=none codex=windows-realtime+voice+xe-lpg
- playbook: no-change(Windows application measurements and an exact resampling cache)

## What changed

The original Qwen3 generation prompt let the models spend their response budget on hidden reasoning. Studio now uses the non-thinking branch only for the recognized hybrid template. It replays the empty block at assistant role boundaries so the live prefix includes the same tokens next turn. The single-slot protocol uses KP. WR belongs to the wide scheduler. There was no reason to switch protocols. This leaves ordinary HTTP chat and unrecognized templates alone.

Studio sends final-only transcription and explicitly requests an empty final for wordless speech. The native streaming transcription endpoint retains partials. Its Whisper reuse is intentionally narrow. Only an append-only utterance extended by positive zero samples has an identical padded encoder input. New speech, background noise or a reset invalidates reuse. Stable text alone is insufficient. This change makes no general claim about recognition quality.

The first clause can end at a short natural break or a completed word around four to six words into an unpunctuated answer. Later chunks keep the previous 80–200 character policy. A 288 ms hold split a synthetic “Please open … the next project” at a 320 ms gap. The selected 384 ms hold and 480 ms control kept the phrase together at 160, 224 and 320 ms gaps. All three split at 480 ms. The standalone Silero stream retains its original hold. Set `session.turn_detection.silence_duration_ms` in Studio to accommodate longer pauses.

## Measurement

See [the probe and invocation](../arcane/windows/voice/README.md), [per-turn results](../arcane/windows/voice/realtime.csv) (including all 18 `sub800-e4`, `sub800-q06`, and `sub800-q4` rows), and the [sub800 machine-readable timing, parity, and interruption receipt](windows-xelpg-realtime-sub800.json). Each test starts two fresh single-card processes at 32,768 context, one slot, lossless FP16 KV, greedy, no draft, maximum 256 generated tokens. The worker was the W1–4 Xe-LPG build `6c05f9149aaacd3a70bf537ff6114405594682bd5d6d6356a117cf5fb4141a16`. Each process keeps one native voice service and one worker for all three questions. Kokoro synthesized the input before the timed turns. Whisper and Kokoro loaded once per service. There is no shared prompt state between workers.

The client sends 24 kHz synthetic PCM at real time in 20 ms packets. The clock starts at the end of the last 10 ms block with a peak of at least −40 dBFS. It stops when the client receives the first nonempty audio delta. This includes loopback scheduling, excludes audio hardware and does not measure acoustic echo or subjective prosody. The earlier accelerated Qwen2.5 check used a different clock and model.

## Median first audio in milliseconds

Stages use a shared Windows performance clock. Columns show speech end to endpoint, endpoint to final transcript, transcript to first visible token (including prompt submission), visible token to first TTS call, TTS to PCM, then PCM to the client's audio event. The CSV also records submission and encoding separately, in milliseconds. Medians are independent.

| Model and configuration | Audio turns | VAD | STT | LLM | Clause | Kokoro | Wire | End to audio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M raw | 4/6 | 600.2 | 154.0 | 4873.5 | 271.0 | 460.3 | 1.1 | 6375.2 |
| Qwen3-0.6B Q4_K_M matched | 6/6 | 569.8 | 176.0 | 397.7 | 333.0 | 502.8 | 1.1 | 2005.5 |
| Qwen3-0.6B Q4_K_M replay | 6/6 | 584.1 | 172.7 | 109.5 | 223.5 | 506.3 | 1.0 | 1619.4 |
| Qwen3-0.6B Q4_K_M tuned | 6/6 | 451.2 | 160.4 | 110.4 | 105.8 | 309.3 | 1.0 | 1227.7 |
| Qwen3-0.6B Q4_K_M final | 6/6 | 457.7 | 170.7 | 113.7 | 145.9 | 314.5 | 1.0 | 1235.3 |
| Qwen3-0.6B Q4_K_M sub800 | 6/6 | 417.2 | 0.5 | 110.5 | 63.2 | 113.8 | 0.8 | 729.2 |
| Qwen3-4B Q4_K_M raw | 4/6 | 616.9 | 171.7 | 17622.9 | 1152.4 | 408.8 | 1.0 | 19973.3 |
| Qwen3-4B Q4_K_M matched | 6/6 | 586.4 | 166.8 | 2761.1 | 1210.0 | 480.0 | 1.0 | 5418.0 |
| Qwen3-4B Q4_K_M replay | 6/6 | 577.2 | 155.2 | 652.5 | 1179.5 | 482.6 | 1.0 | 3312.1 |
| Qwen3-4B Q4_K_M tuned | 6/6 | 452.8 | 159.9 | 645.0 | 657.0 | 303.9 | 1.0 | 2303.9 |
| Qwen3-4B Q4_K_M final | 6/6 | 447.5 | 166.5 | 700.4 | 664.5 | 313.0 | 1.0 | 2343.0 |
| Qwen3-4B Q4_K_M sub800 | 6/6 | 419.1 | 0.4 | 651.3 | 438.1 | 111.0 | 0.5 | 1718.3 |
| Gemma 4 E4B Q8_0 raw | 6/6 | 606.8 | 167.0 | 419.1 | 1804.8 | 488.5 | 1.0 | 3489.0 |
| Gemma 4 E4B Q8_0 tuned | 6/6 | 454.8 | 168.6 | 423.0 | 851.4 | 296.3 | 1.0 | 2184.0 |
| Gemma 4 E4B Q8_0 final | 6/6 | 449.5 | 168.9 | 422.3 | 896.3 | 296.9 | 1.0 | 2217.9 |
| Gemma 4 E4B Q8_0 sub800 | 6/6 | 421.1 | 0.6 | 423.8 | 780.8 | 119.2 | 0.5 | 1752.5 |

- **raw** used the original server and voice. Both Qwen3 sizes ran out of tokens inside reasoning on the third question in both processes. Silent turns are failures, excluded from the latency median and retained in the CSV.
- **matched** switched only the Qwen3 generation suffix. Every follow-up missed the prefix. One development run crossed a server edit between workers. The parity guard rejected it and both 4B workers were rerun against frozen source.
- **replay** also kept the historical assistant prefix. Speech settings still used the control. Qwen3-0.6B restored 76 and 113 tokens. Qwen3-4B restored 81 and 123. Both evaluated only 20 tokens on each follow-up. Gemma restored 59 and 88, evaluating 16 each.
- **tuned** changed speech endpointing, Whisper scheduling and opening clauses. **final** also cached the exact integer and half-integer Kaiser resampling phases. The output IDs and input hashes matched the replay control for both Qwens and the raw control for Gemma. Switching the prompt policy intentionally changes the raw Qwen3 answers.
- **sub800** (30 December 2026, MSVC `arcane-voice.exe` SHA-256 `a837f9f474aee94165fe848cef4aa54fae56e7854d4d612472f23efcc9060cde`, Xe-LPG worker `2185f589f7b93a9890a98def2461bb3ca2968e9155477276beaeafdd9fe0a2aa`, full per-turn & interruption receipt in [windows-xelpg-realtime-sub800.json](windows-xelpg-realtime-sub800.json) and `sub800-*` rows in [realtime.csv](../arcane/windows/voice/realtime.csv)) adds speculative silence pre-decode during the 352 ms VAD hold (hiding Whisper STT to 0.4–0.6 ms while keeping the synthetic `"Please open ... the next project"` phrase intact at 160, 224 and 320 ms gaps and splitting at 480 ms), shorter 3-word opening clause flushes, streaming multi-sentence TTS, physical-core thread defaults via `GetLogicalProcessorInformationEx` (16 threads on the 20-physical-core non-SMT Core Ultra 7 265K), a scoped `MatCache` slab recycler (eliminating Windows `VirtualAlloc`/`VirtualFree` page faults), lock-free `ThreadPool` wake fast path, and `ARCANE_VOICE_INLINE_AVX2` inlining for inner AVX2 helpers (`sin_squared_avx2`, `hsum256_ps`, `exp256_ps`, `ukernel_avx2`, `add_panel_avx2`) plus single-dispatch `conv_region_avx2` (`kernel == 1` specialized) and AVX2 `add_in_place`. All 18 generated token-ID SHA-256 digests across all three models matched the **final** control bit-for-bit (Gemma also matched **raw** 6/6; Qwen3 **raw** used the earlier thinking-enabled prompt policy and exhausted its 256-token budget on 2/6 turns).

| Model | Raw to final | Raw to sub800 | Final to sub800 | Sub800 follow-up p50 ms |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 5.16× | 8.74× | 1.69× | 718.3 |
| Qwen3-4B Q4_K_M | 8.52× | 11.62× | 1.36× | 1666.6 |
| Gemma 4 E4B Q8_0 | 1.57× | 1.99× | 1.27× | 1659.6 |

Qwen3-0.6B Q4_K_M now clears the sub-800 ms target at microphone pace (**729.2 ms** overall median across all 6 turns, **718.3 ms** follow-up p50), with Kokoro synthesis down from 314.5 ms to 113.8 ms (2.76× faster in loopback; 176.6 ms / RTF 0.0388 in `--verify`) and Whisper STT down from 170.7 ms to 0.5 ms exposed latency (66.3–72.8 ms / RTF 0.0148–0.0160 in `--verify`). Qwen3-4B and Gemma 4 E4B drop by 625 ms and 465 ms respectively, limited now by Xe-LPG LLM prefill and token generation speed.

The transcript was identical for every repeated question. “Brakes” became “breaks” in all variants, one substitution in 15 English words. These three synthetic prompts cannot establish general WER. SHA-256 covers ASCII comma-separated decimal token IDs including emitted EOS. The raw, matched and replay prompts are different inputs. All reported comparisons require exact greedy replay within each configuration.

## Cancellation and regressions

| Two fresh workers per model | Spoken ms before tap cache | Spoken ms after | Spoken ms sub800 | Manual ms sub800 | Stale deltas |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 6.20 / 4.84 | 3.34 / 2.94 | 3.48 / 3.56 | 0.71 / 0.72 | 0 |
| Qwen3-4B Q4_K_M | 5.02 / 5.69 | 2.46 / 2.73 | 2.44 / 2.82 | 0.68 / 0.60 | 0 |
| Gemma 4 E4B Q8_0 | 4.52 / 5.75 | 2.54 / 2.40 | 3.15 / 3.74 | 0.68 / 0.43 | 0 |

The cancellation check uses the existing accelerated audio fixture. It measures from sending the interruption to receiving the cancelled response, including detection processing. Microphone capture time is additional. Responses already in flight before the acknowledgement are separate from stale audio after it. Checks continue through truncation, follow-up transcription and clear. Interrupted generations agree through their common token prefix.

The final MSVC, Intel icx and WSL builds each passed all 131 weighted tests, including output-bit comparisons against the uncached Kaiser formula, and had zero ZMM instructions. One earlier parallel icx run saw a short response in the existing HTTP framing case. That server suite passed in isolation, followed by a complete green icx run. Final Windows voice SHA-256 was `532805bd19afbf25b4f63f86dc05082845f26fda5981f67c1f985d1e158de814` on MSVC and `3bbc89f9a5b189e887982d0db4e40aaf9a53e73671a0e0ed838b715f3f6b1772` on icx. For **sub800**, MSVC AVX2 and MSVC scalar (`-DARCANE_VOICE_AVX2=OFF`) builds each passed all 142/142 native C++ voice tests (43 foundation, 29 P2D, 39 P2E, 31 P2F; 0 failed, 0 skipped), `arcane-voice.exe --verify` passed, `dumpbin /disasm` confirmed zero ZMM instructions, and `test_ws_realtime_cpu.py` passed 109/109.

Direct WSL execution of `python3 -B arcane/serve/test_host_ram_cpu.py` previously failed on the package import. Root discovery already worked on this host. Standalone tests now share residency's resolved sibling module. No runtime memory policy changed. All 21 direct tests passed, followed by `python3 -B -m unittest discover -s arcane/serve -v` from the repository root with no path adjustment. The suite ran 1,069 tests, 1,060 passed and nine skipped. The eight Windows-specific skips passed natively, as did 110 targeted realtime tests. The optional Inkling template fixture was absent.
