# Windows voice checks

Run from the repository root in an x64 Visual Studio developer PowerShell with CMake, Ninja and Python 3.10 or newer. The scripts use the Python standard library. The C++ voice worker can run without Python.

## Prepare the test files

```powershell
py -3 -I arcane/windows/voice/prepare.py
$env:ARCANE_VOICE_WEIGHTS_DIR = (Resolve-Path arcane/build/voice-data).Path
$env:ARCANE_VOICE_REQUIRE_WEIGHTS = '1'
cmake -S arcane/voice -B arcane/build/voice-win -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build arcane/build/voice-win --parallel 4
ctest --test-dir arcane/build/voice-win --output-on-failure
& .\arcane\build\voice-win\arcane-voice.exe --verify --weights-dir $env:ARCANE_VOICE_WEIGHTS_DIR
```

[prepare.py](prepare.py) downloads pinned files from hexgrad, OpenAI, Silero and CMUSphinx. Allow about 800 MiB for the originals and conversions. It checks sizes and SHA-256 hashes and refuses to replace an existing file. Use `--weights-dir DIR` for a separate directory. With `--offline`, all publisher files must already be present. Missing conversions can still be rebuilt.

The Kokoro conversion reads only the expected ZIP metadata and F32 slices. It never unpickles or runs model code. Its SafeTensors file hashes differ from the repack listed in [the voice manifest](../../voice/LICENSES.md). The directory `silero-vad-v5` contains v6.3 for compatibility with the CLI. Keep the license notices with the weights.

## Check a running Studio gateway

Point [check_live.py](check_live.py) at the loopback port of [universal_server.py](../../serve/universal_server.py) configured with a loaded text model and a native voice server. Allow the exact origin `https://socialstream.ninja` and private network access. For paired sessions, use the same process-local `ARCANE_STUDIO_TOKEN` for the client, gateway and voice worker.

```powershell
py -3 -I arcane/windows/voice/check_live.py --port 8001 --out arcane/build/voice-data/studio.json
```

Select a specific Studio model with `--model ID`. For only the HTTP and streaming speech checks, use `--barge none`. The client starts no processes and leaves server shutdown to the caller.

The client checks browser preflight headers and a synthetic Kokoro to Whisper round trip. It sends the same 24 kHz recording in a burst and in paced 20 ms frames. Only the paced result measures timing against a real-time input clock. Realtime tests inject speech at accelerated speed, check explicit cancellation and a second spoken interruption, then check truncation and late audio. This tests the local protocol without opening an external site, playing audio or capturing a microphone.

## Measure conversational latency on Xe-LPG

Run [measure_realtime.py](measure_realtime.py) with the local engine, native voice binary, GGUF and a **new** output directory. This starts two fresh pairs of loopback services. Each pair uses a single 32K worker with greedy decoding, lossless mode, FP16 KV and no draft.

```powershell
py -3 -B arcane/windows/voice/measure_realtime.py `
  arcane/build/windows-xe-lpg/arcane.exe arcane/build/voice-win/arcane-voice.exe `
  C:\Models\Arcane\Qwen3-0.6B-Q4_K_M.gguf arcane/build/voice-timing-01 `
  --expect-reuse --interrupt
```

The probe synthesizes three questions with Kokoro and sends them at microphone speed in 20 ms packets. Each worker's `rows.json` records the input hash, transcript, generated IDs, prefix counters and six elapsed times in milliseconds. They cover speech end to VAD stop, final transcription, first visible token, first TTS request, first returned PCM and the first audio event received by the client. The total excludes device playback. Speech end is the end of the last 10 ms block with a peak of at least −40 dBFS. The default test fails on silent turns or changes in input, transcript or token IDs between runs.

Use `--expect-reuse` with a model that supports a warm prefix. Use `--interrupt` to add manual and spoken cancellation checks with accelerated input and compare the common generated prefixes. The spoken check measures loopback processing after injecting the interruption. A real microphone also needs time to capture the speech onset.

Studio's realtime VAD waits for 384 ms of silence by default. For users who pause more often, try `--hold 480` or set `session.turn_detection.silence_duration_ms` to 480 in a `session.update` with `type` set to `server_vad` inside `turn_detection`. The standalone transcription stream keeps its original 480 ms hold and partial transcripts.
