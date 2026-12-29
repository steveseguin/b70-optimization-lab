# Run a local model with b70

Use **`b70 run`** for a terminal conversation. Use **`b70 serve`** when a browser,
application or API client needs to talk to the model. Both start with the same
weights.

[Install](#install) · [Check fit](#check-the-machine-and-model) · [Chat](#chat-in-the-terminal) · [Dashboard](#serve-and-open-the-dashboard) · [Multiple GPUs](#multiple-gpus) · [Troubleshooting](#troubleshooting)

## Install

The [prebuilt Arcane v2.7.1 bundle](../docs/release-notes/arcane-v2.7.1-universal.md)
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

For a new Linux host or a kernel firmware warning, see
[Check the Intel driver and firmware](#check-the-intel-driver-and-firmware).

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
the pinned runtime without weights. The v2.6 quickstart with vision uses
about 3.5 GiB on disk after installation. Allow extra room for temporary files.

Installing the CLI from a checkout still selects the pinned runtime by default.
After [building the current source](../arcane/README.md#b70-ahead-of-time-build),
select that executable explicitly from the repository root in the same
oneAPI shell. If you opened a new Linux shell, load the runtime libraries
first with `source /opt/intel/oneapi/setvars.sh` for a standard install.

```bash
b70 serve qwen3.5-4b --engine "$PWD/arcane/build/b70_engine" --ctx 8k --port 8001
```

This uses the checkout’s server and leaves the downloaded bundle available.
Omit `--engine` to use the managed runtime again in a shell without overrides.

The default home is `~/.local/share/b70`. Weights go in `models/` and engine
bundles in `engines/` under that directory. Set `B70_HOME` to change the home.
To discover existing files, use `b70 config add-dir /path/to/models` and
`b70 list`. You can also pass a GGUF path directly. Use the first shard for a
split GGUF, or the checkpoint directory for Qwen4 XeBit4 or BF16 safetensors.

### Muse Glimmer 1.5 with optional DFlash-2, `--vision`, and `muse_atem` tools

The pinned [Arcane v2.6 bundle](../docs/release-notes/arcane-v2.6-universal.md) supports Muse Glimmer 1.5 natively (1, 2 or 4 B70s, FP16 KV, Megatron K-sharded TP in Balanced/Speed, 16-row DFlash-2/DDTree, `--vision`, and `--tool-dialect muse_atem`). This example downloads the 14.61 GiB INT4 Q4_K text model, its 1.75 GiB DFlash-2 drafter, and (with `--vision`) its 1.55 GiB `mmproj` projector:

```bash
b70 pull muse15 --vision
b70 serve muse15 --cards 0,1 --ctx 8192 --quality balanced --vision --port 8001
```

For standalone `universal_server.py`, pass `--vision <mmproj-Muse-Glimmer-1.5-30B-INT4.gguf>` and `--tool-dialect muse_atem` (auto-detected when omitted). Use `--draft <dflash.gguf>` for speculative decoding (`Lossless` defaults to depth 3, `Balanced` adapts 3..7/15, `Speed` defaults to 15). For shorter replies, set `"reasoning_effort": "low"` in the JSON body of `POST /v1/chat/completions` (Glimmer defaults to `xhigh`). This is a request option, not a server startup flag. See the [v2.6 release notes](../docs/release-notes/arcane-v2.6-universal.md) and [card comparisons and exactness tests](../notes/2026-12-19-muse-glimmer-15-tp.md).

### DeepSeek 1214 with streamed experts

`v2.6-universal` also supports opt-in `--kv fp4` on DeepSeek-V4.1 (6× B70 `EP=6`): **lossy FP4 KV** at `890 B/tok` (`3.60×` smaller KV) for `256K`–`1M` configured contexts. It requires `--quality balanced` or `speed` (lossy modes) and is rejected under `lossless`; FP16 KV remains the Lossless default. See the [v2.6 release notes](../docs/release-notes/arcane-v2.6-universal.md) for verified `256K`/`512K`/`1M` free-VRAM and needle results.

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

### Check the Intel driver and firmware

On Ubuntu, start with these read-only checks. Run them on the host so
you can see the kernel messages from this boot.

```bash
b70 doctor
uname -r
apt-cache policy libze-intel-gpu1 libze1 linux-firmware linux-firmware-intel-graphics
journalctl -k -b --no-pager | grep -iE 'xe .*firmware|GuC|HuC'
```

- **GPU detected, but the engine cannot use it.** Check the render device
  permissions and Level Zero driver. Follow [Intel’s Linux installation guide](https://dgpu-docs.intel.com/driver/client/overview.html)
  for your GPU and distribution. A PCI listing alone cannot verify compute.
  For a source build, load the full oneAPI environment with
  `source /opt/intel/oneapi/setvars.sh` before `sycl-ls`. The compiler-only
  environment can leave the Level Zero adapter unavailable.
- **GPU video acceleration fails while text generation works.** On Linux,
  run `vainfo --display drm --device /dev/dri/renderD128` with the render
  node for your card. If libva tries `xe_drv_video.so` and fails, check
  `apt-cache policy libva2 intel-media-va-driver` on Ubuntu. Updating those
  packages together enabled the iHD driver on a B70. This check is optional
  for text inference.
- **The kernel recommends a newer GuC.** Record the loaded version,
  recommended version and firmware filename. Ubuntu can ship the same
  file across package revisions. Check the boot log again after the next
  planned boot. On one B70, the driver recommended 70.54.0 and loaded
  70.44.1. A recommendation alone does not establish an inference failure.
  If the journal is empty, check whether your account can read kernel logs.
- **Checking the card itself.** If available, `fwupdmgr get-devices` and
  `fwupdmgr get-updates` report devices and updates covered by the configured
  firmware catalogs. A missing update there says nothing about the GuC file
  loaded by Linux. A GuC recommendation alone is no reason to flash the card.

[CLI options](b70_cli/main.py) · [Launch planner](b70_cli/planner.py) · [FAQ](../docs/faq.md) · [Directory map](../DIRECTORY_MAP.md)
