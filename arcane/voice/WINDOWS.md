# Arcane Voice on Windows x64

Use an x64 Visual Studio Developer PowerShell with CMake and Ninja. The voice CLI runs on the CPU and builds independently of the SYCL engine. The default build checks the processor and Windows register support before using AVX2, FMA and F16C. Set `-DARCANE_VOICE_AVX2=OFF` when configuring to test the scalar fallback.

Run from the repository root.

```powershell
$b = 'arcane\build\voice-win'
cmake -S arcane/voice -B $b -G Ninja -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Release
cmake --build $b --parallel 3
& "$b\arcane-voice.exe" --help
```

## Weights and tests

Place the prepared `voice-data` directory next to `arcane-voice.exe`, or specify its path with `--weights-dir`. The loader expects these subdirectories. See [model licenses and provenance](LICENSES.md).

| Directory | Contents |
| --- | --- |
| `cmudict` | `cmudict.dict` |
| `kokoro-82m` | `config.json`, `kokoro-v1_0.safetensors` and voice files such as `voices/af_heart.safetensors` |
| `silero-vad-v5` | `silero_vad_16k.safetensors` from Silero VAD v6.3, under the original directory name |
| `whisper-tiny-en` | Whisper tiny.en safetensors, vocabulary, tokenizer and configuration files |

For full coverage, require the staged models. Without this setting the suites can skip tests when files are missing. The link-handling cases need permission to create local symbolic links.

```powershell
$env:ARCANE_VOICE_WEIGHTS_DIR = (Resolve-Path 'arcane\build\voice-data').Path
$env:ARCANE_VOICE_REQUIRE_WEIGHTS = '1'
ctest --test-dir $b --output-on-failure
& "$b\arcane-voice.exe" --verify --weights-dir $env:ARCANE_VOICE_WEIGHTS_DIR
```

## Local server

```powershell
& "$b\arcane-voice.exe" --serve --host 127.0.0.1 --port 0 --weights-dir $env:ARCANE_VOICE_WEIGHTS_DIR
```

Use the printed loopback URL for `/health`, `/v1/audio/voices`, `/v1/audio/speech` and `/v1/audio/transcriptions`. Streaming transcription uses the WebSocket path `/v1/audio/transcriptions/stream`. The Python universal server handles the separate `/v1/realtime` conversation API.

Use **Ctrl+C** or **Ctrl+Break** to stop. A Windows parent application can create the child in its own process group on a shared console, send `CTRL_BREAK_EVENT` to that group and wait for exit code zero.

For browser access, specify only the client origins you trust with `--cors-origins`. The optional `--allow-private-network` flag requires explicit origins. The optional `--auth-token-file` must be a regular file owned by the current user, SYSTEM or Administrators. Its Windows access list may grant access only to those principals. Reparse points and files with a missing access list are rejected. The server also accepts `ARCANE_STUDIO_TOKEN` at startup.
