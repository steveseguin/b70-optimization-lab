# Run a local model with b70

Use **`b70 run`** for a terminal conversation. Use **`b70 serve`** when a browser,
application or API client needs to talk to the model. Both start with the same
weights.

[Install](#install) · [Check fit](#check-the-machine-and-model) · [Chat](#chat-in-the-terminal) · [Dashboard](#serve-and-open-the-dashboard) · [Multiple GPUs](#multiple-gpus) · [Troubleshooting](#troubleshooting)

## Install

The [prebuilt Arcane v2.3 bundle](../docs/release-notes/arcane-v2.3-universal.md)
targets Intel Arc Pro B70 on Ubuntu 24.04 x86-64. Start with the Intel GPU
driver, Level Zero, Python 3 and curl. The bundle supplies the runtime libraries.
You only need the oneAPI compiler to [build from source](../arcane/README.md#from-this-checkout).

From the repository root, install the [CLI](../scripts/install-b70.sh) for your user.

```bash
bash scripts/install-b70.sh
export PATH="$HOME/.local/bin:$PATH"
b70 --version
```

Without installing, use `./cli/b70` in place of `b70` from the repository root.
Without a checkout, follow the [download instructions](../README.md#60-second-quickstart).

**Other hardware or Windows?** Check the [Intel GPU support matrix](../docs/intel-gpu-support-matrix.md)
and the [Windows port and validation plan](../docs/windows-port-and-validation-plan.md)
before choosing a build. The commands here use a Linux shell.

## Check the machine and model

```bash
b70 doctor
b70 list
b70 info qwen3.5-4b --ctx 8k --mode lossless
```

| Command | What to look for |
| --- | --- |
| `doctor` | GPU indices and PCI addresses, busy cards, Level Zero, driver, host RAM, disk and optional media tools. A missing bundled runtime before the first pull is expected. |
| `list` | Copy an ID from the [catalog](b70_cli/catalog.py) or find an installed model. Check the engine column for local GGUFs. Some need the optional `llama-server` fallback. |
| `info` | Estimated weights, key/value (KV) cache, companions and headroom per card, plus a suggested command. It does **not** load the model. Actual runtime workspace needs additional room. |

All three accept `--json` for machine-readable command output. To control
the model's reply, use [constrained JSON](../docs/faq.md#constrained-json)
in the API request.

Use `--mode` with `info` and `--quality` with `run` or `serve`. Lossless is
the default. [Balanced and Speed](../arcane/README.md#quality-modes) can
change tokens.

### Download weights or use a local file

```bash
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
```

This example downloads the Q4_K_M GGUF, its matching image projector and the
pinned runtime if needed. Omit `--vision` for a text-only download. Run `info`
again after the pull to use local file sizes. `b70 pull --engine-only` installs
the pinned runtime without weights.

The default home is `~/.local/share/b70`. Weights go in `models/` and engine
bundles in `engines/` under that directory. Set `B70_HOME` to change the home.
To discover existing files, use `b70 config add-dir /path/to/models` and
`b70 list`. You can also pass a GGUF path directly. Use the first shard for a
split GGUF, or the checkpoint directory for Qwen4 XeBit4 or BF16 safetensors.

### Muse Glimmer 1.5 with an optional draft

Use a [source build](../arcane/README.md#from-this-checkout) and the CLI in the same checkout. The pinned v2.3 bundle predates Glimmer 1.5. From the repository root, this example downloads the 14.61 GiB INT4 Q4_K text model and its 1.75 GiB DFlash-2 file. It uses two cards for a single chat.

```bash
./cli/b70 pull muse15 --no-engine
root="${B70_HOME:-$HOME/.local/share/b70}/models/meta-models--Muse-Glimmer-1.5-30B-GGUF"
draft="$root/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
./cli/b70 run muse15 --engine "$PWD/arcane/build/b70_engine" --cards 0,1 \
  --ctx 12288 --quality lossless --lookup 0 --draft "$draft" --reasoning-effort low --prompt "Why are sunsets red?"
```

`pull` prints the local `--draft` argument when it downloads the companion. Add `--no-drafter` to fetch just the target. The model runs on one card by default. Use `--cards 0,1` or `--cards 0,1,2,3` to split it. Each configuration uses one slot and FP16 KV. Only an explicit `--draft` turns on DFlash-2. The default depth with a draft is 3. Use `--reasoning-effort low` for the benchmark setting. Glimmer defaults to `xhigh`. The DeepSeek 1214 benchmark uses `--reasoning-effort none` for chat without thinking. See the [card comparisons and exactness tests](../notes/2026-12-19-muse-glimmer-15-tp.md).

### DeepSeek 1214 with streamed experts

In Lossless mode the CLI skips automatic DSpark when the plan indicates that experts may stream from host memory or NVMe. Two [recorded runs](../results/2026-12-19-glimmer-deepseek.md#checks) produced different tokens with DSpark. Use `--spec 0` without `--draft` for target-only generation. In the daemon use `--no-drafter`.

The measured six-card IQ2 layout kept all experts on the cards. Actual placement depends on available GPU memory at load time. If you explicitly request DSpark with `--draft` or a positive `--spec` on a layout expected to stream experts, the CLI marks the run experimental.

## Chat in the terminal

For one answer, supply a prompt. The temporary worker exits when the command ends.

```bash
b70 run qwen3.5-4b --ctx 8k --prompt "Why does the Moon have phases?" --max-tokens 128
```

For a conversation, run `b70 run qwen3.5-4b`. Type `/clear` to clear the chat
history. Type `/exit` or press **Ctrl+D** to free the worker before serving.

## Serve and open the dashboard

Run the server in the foreground in one terminal.

```bash
b70 serve qwen3.5-4b --port 8001 --slots 1
```

Open **[http://127.0.0.1:8001/ui](http://127.0.0.1:8001/ui)**. The daemon
serves the dashboard at `GET /ui` on the same port as chat. With Pillow and
the projector installed, drop an image into **Multimodal Quick-Test** and ask
the model to read a line of text. The CLI auto-attaches a compatible local
projector for a one-slot GGUF launch. Use `--no-vision` to skip it. Pass
`--vision` to request it explicitly. This flag takes no path in `b70`.

From a second terminal, check the active model and send a request.

```bash
b70 ui
b70 ps
b70 top --once
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

- `b70 ui` prints the URL. `b70 ps` shows what's loaded. `b70 top` refreshes
  continuously unless you add `--once`.
- `/health` can return `idle` when the daemon has no active model. Check
  `/v1/models` for a usable ID. Read `mode`, `kv` and media capabilities at
  `/health` after the worker loads.
- The default host is `127.0.0.1`. The default port is 8001 unless changed
  in the saved configuration. With `B70_API_KEY` configured, the daemon
  expects a bearer token for the dashboard and API. Plain `GET /health` remains open.

**Stop** with **Ctrl+C** in the server terminal or `b70 stop --port 8001`
in the second terminal. Closing the browser leaves the server running.

For OpenAI and Ollama chat, see the [API examples](../README.md#try-the-apis).
For Anthropic Messages, Ollama `/api/generate`, native video or transcription,
use a [matching source engine and server](../arcane/README.md#use-your-build-with-b70).

### Browser chat and speech

Start on loopback. Allow the exact origin of your page on every slot, including
the primary slot which answers preflight requests. For example, run
`b70 serve qwen3.5-4b --host 127.0.0.1 --port 8001 --cors-origins https://socialstream.ninja`.
Use `https://beta.socialstream.ninja` for the beta page. If you set an API key,
pass the bearer token on authenticated requests.

1. Choose a loaded ID from `GET /v1/models`. An idle daemon has no chat model.
2. On the daemon, read **chat** settings from `GET /health?model=<encoded ID>`.
   Use `encodeURIComponent(id)`, including for `+ctx` aliases. Use the same
   ID in `POST /v1/chat/completions`. With a direct worker, use `GET /health`.
3. Always read **speech and transcription** settings from plain `GET /health`.
   On the daemon, audio requests go to the primary slot even if you selected
   another chat model. The audio fields in a model-specific response describe
   only that worker. Check `X-B70-Slot` on the actual response after a switch.

Updated source builds add `client_capabilities` alongside the native
`capabilities`. Check `chat`, `text_parts`, `sampling`, `thinking_control`
(`enable_thinking`), `vision` (including a helper), `audio_input` and
`json_schema` on the selected worker. `max_context` counts tokens.
`max_concurrent_generations` counts ready generation slots, including busy
ones. Sampling, image and schema requests can still require exclusive access.
On the v2.0 release these new fields can be absent. Start with plain text and
omit sampling options if support is unknown.

On the audio route, check `tts.enabled`, `tts.formats` and `tts.streaming`
before requesting WAV or streamed PCM from `POST /v1/audio/speech`.
`audio_helper` enables `POST /v1/audio/transcriptions` with a multipart
`file` field. These helpers are optional. The new `client_capabilities.tts`
and `client_capabilities.audio_transcriptions` indicate configuration.
Read PCM metadata from `X-Arcane-Audio-Sample-Rate`, `X-Arcane-Audio-Channels`
and `X-Arcane-Audio-Sample-Format`. See the [browser demo](../arcane/serve/examples/tts_browser_demo.html).

Speak only SSE `choices[0].delta.content`. On interruption, abort both fetches
and discard queued audio. The daemon propagates stream disconnects during
silent intervals. Scheduled generation releases the cancelled slot after the
current device step. A single-slot worker can still need to drain its native
generation before reuse. Read `body.error?.code ?? body.code` for `unsupported_input`,
`context_length_exceeded`, `model_not_found`, `worker_busy` (auto-switch)
or `slot_changed` (recheck the model list).

## Multiple GPUs

Use `b70 doctor` to find the indices, then check the [model limits](../arcane/README.md#supported-models)
and [PCIe topology](../docs/pcie-topology-and-llm-inference.md).
These are alternative launches. Stop the previous server before trying another.

| Goal | Example |
| --- | --- |
| Estimate a split across two cards | `b70 info qwen3.5-4b --cards 0,1 --ctx 8k` |
| Split one compatible model with tensor parallelism | `b70 serve qwen3.5-4b --cards 0,1` |
| Pass a standalone Engram / PLE table (`deepseek41`, `qwen4exp`) | `b70 run deepseek-v4.1-flash-1214 --cards 0,1,2,3,4,5 --ple /path/to/engram-MXFP8.gguf_file` |
| Stage transfers through host RAM (`--p2p off`) | `b70 serve qwen3.5-4b --cards 0,1 --no-p2p` |
| Serve independent copies for different requests | `b70 serve qwen3.5-4b --replicas 2 --replica-cards '0;1'` |

Each replica needs space for a full copy. Keep the quotes around the replica
groups so the shell passes the semicolon to `b70`. For native Inkling-2-Mini,
add `--profile concurrent` for replicas or multiple slots.

Check the cards selected by `info` before launching. The CLI uses one card per
replica for `gemma4` and `qwen3moe`. After launch, check `cards`, `tp` and
`replica_status` at `/health`. Verify [PCI addresses in the load log](../arcane/ARCHITECTURE.md#device-identity)
when changing device masks.

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| `b70` is missing or lacks `info` | Run `./cli/b70 --help` in the checkout. Reinstall the CLI from the checkout and check `PATH`. An engine-only pull leaves the CLI unchanged. |
| No usable card | Read `b70 doctor` for the driver, Level Zero, render device access and busy cards. |
| Out of memory | Try `--ctx 4096 --slots 1`, a smaller checkpoint or a supported split. |
| `/ui` returns 404 | Use `b70 serve`. A direct [Python server](../arcane/serve/universal_server.py) exposes the APIs only. The engine's `--serve` flag opens a [pipe](../arcane/ARCHITECTURE.md#worker-pipe-protocol). |
| Image input fails | Check **Vision mmproj** in `b70 info qwen3.5-4b` with your model ID. Install Pillow for common formats and follow the [vision checks](../docs/faq.md#vision). |

[CLI options](b70_cli/main.py) · [Launch planner](b70_cli/planner.py) · [FAQ](../docs/faq.md) · [Directory map](../DIRECTORY_MAP.md)
