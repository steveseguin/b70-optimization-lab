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
