# Arcane on Intel Arc Pro B70

Arcane runs local models on Intel Xe2 using SYCL, ESIMD and XMX. The `b70` CLI
downloads weights and starts a dashboard. The [HTTP server](serve/universal_server.py)
handles chat, streaming, media and batching. One `b70_engine` process (also called
`arcane`) loads a model and executes the [worker protocol](ARCHITECTURE.md#worker-pipe-protocol).

[Install](#60-second-quickstart) · [Model matrix](#supported-models) · [Quality](#quality-modes) · [API and media](#http-and-multimodal-inputs) · [Build](#from-this-checkout) · [Troubleshooting](#troubleshooting)

## 60-second quickstart

Use Ubuntu 24.04 x86-64, one B70, an Intel GPU driver with Level Zero, Python 3
and `curl`. The [installer](../scripts/install-b70.sh) puts `b70` in `~/.local/bin`.
The [v1.6 runtime](../docs/release-notes/arcane-v1.6-universal.md) includes its Intel
libraries. No oneAPI install is needed. Budget extra time for the initial download.

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 pull qwen3.5-4b --vision
b70 run qwen3.5-4b --prompt "Explain a solar eclipse in one sentence."
b70 serve qwen3.5-4b --port 8001
```

`pull` downloads the model, projector and runtime. `run` answers once, then frees the
worker. Omit `--prompt` for interactive chat (`/exit` to quit). While `serve` runs,
open [the dashboard](http://127.0.0.1:8001/ui) or check
[worker health](http://127.0.0.1:8001/health). Stop with **Ctrl+C**.

Run any one request in a second terminal. OpenAI and Ollama chat work with the
pinned v1.6 server. [Switch to a source build](#use-your-build-with-b70) for
Anthropic Messages, Ollama `/api/generate`, native video and transcription.

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'
# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
# Anthropic Messages (current server required)
curl -fsS http://127.0.0.1:8001/v1/messages --json '{"model":"qwen3.5-4b","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

## Supported models

The [host CLI](tools/b70_engine.cpp) and [engine](src/engine.hpp) dispatch on **17
GGUF architecture keys**. Only Qwen4 also loads a safetensors target directory.
This table describes the **current source**. Use the [v1.6 sweep](../docs/release-notes/arcane-v1.6-sweep-receipts.json)
for release measurements and the [tracker](../notes/2026-12-06-master-tracker-and-north-star.md)
for later changes. A model can have several weight variants and a key can cover
several models.

TP means tensor parallelism across cards. One slot holds one sequence. The limits
below are engine limits for compatible shapes with enough VRAM.

| Graph and GGUF keys | Checkpoint examples | Cards and slots | Drafting and native media |
| --- | --- | --- | --- |
| [Qwen4](src/models/qwen4_graph.hpp) · `qwen4exp` | 35B-A3B UD-Q4_K_XL or GSQ-RCO-IQ3_S GGUF, XeBit4 or BF16 safetensors | TP 1/2/4, up to 64 plain slots or 8 with drafts | Block 40 MTP or DFlash-2 with optional DDTree. Images and video. |
| [Inkling-2](src/models/inkling2_graph.hpp) · `inkling2`, `inkling2_loop` | Mini UD-IQ4_XS, GSQ-RCO-IQ2_S, mixed NVFP4 experts | TP 1/2/4 on one slot. [Wide](src/models/inkling2_wide.hpp) uses one card and up to 32 slots. | Single sequence supports DFlash-2, images and prefix files. Wide uses plain text decoding. |
| [Qwen3.5 family](src/models/qwen35_graph.hpp) · `qwen35`, `qwen35moe` | Qwen3.5/3.6/3.8 and Ornith-1.5 9B or 35B-A3B, including Q4_K_M | TP 1/2/4, one slot | Embedded `nextn` or external MTP. Images and video with compatible weights. |
| [Ternary-Bonsai](src/models/ptq10_ops.hpp) · `qwen35` | 2.5-27B with Prism rotations and PTQ1_0 | One card, one slot | Embedded MTP. Reduced-precision [XMX prefill](include/kernels/quant/xe2_ptq1.hpp) is limited to eligible lossy work. |
| [Gemma-4](src/models/gemma4_graph.hpp) · `gemma4` | 26B-A4B MoE (UD-Q8_K_XL), 12B dense, E4B with per-layer embeddings | TP 2/4 for compatible 26B and 12B models on one slot. E4B and wide batches use one card. | Assistant MTP and 12B `gemma4uv` images each need one slot. |
| [MLA MoE](src/models/mla_moe_graph.hpp) · `glm4moelite`, `deepseek2` | GLM-4.7-Flash UD-Q4_K_XL, DeepSeek-Coder-V2-Lite Q4_K_M | TP 1/2/4, one slot | Absorbed-latent FlashMLA and PromptLookup. |
| [LFM](src/models/lfm3_graph.hpp) · `lfm3`, `lfm2`, `lfm2moe` | LFM3 NVFP4, LFM2/2.5 dense or MoE, LFM2-VL Q8_0 or Q2_K | One card, one slot | PromptLookup. LFM2-VL uses an `lfm2` or `lfm2v` image projector. |
| [DenseGraph](src/models/dense_graph.hpp) · `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5` | Llama, Qwen2/3, Qwen3 MoE, Phi3 and MiniCPM5-2B Q4_K_M | TP 1/2/4, up to 64 slots | PromptLookup on one slot. |

[Arcane's FlashMLA implementation](include/kernels/attention/xe2_mla_attn.hpp)
keeps 512 latent values and 64 rotary features per position and layer. The
[GLM-4.7-Flash checks](../docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json)
compare prefill and verified lookup with the reference path.

Use `--cards 0,1` to split a compatible model or `--slots 2` for continuous batching
on a wide graph. The `b70` CLI caps `--slots` at 32. For two independent model
copies use `--replicas 2 --replica-cards '0;1'` on the server. Check the load log
for the [physical PCI addresses](ARCHITECTURE.md#device-identity) in card order.

### Weight formats

Pass the first GGUF shard with its siblings in the same directory. For Qwen4
safetensors pass the directory containing `config.json` and all required shards.
A checkpoint label such as `UD-Q8_K_XL` describes a mix of tensors. The
[loader](include/loaders/gguf.hpp) recognizes the following formats, and each
graph checks the type and dimensions of each tensor it uses.

| Family | Tensor formats or layout | Where to look |
| --- | --- | --- |
| Floating point and standard GGUF blocks | `F32`, `F16`, `BF16`, `Q2_0`, `Q4_0`, `Q5_0`, `Q8_0` | [GGUF reader](include/loaders/gguf.hpp) |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | [Dense kernels](include/kernels/dpas/xe2_gemv.hpp) |
| I-quants | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` | [I-quant kernels](include/kernels/quant/xe2_iquant_gguf.hpp) |
| NVFP4 | 4-bit floating-point blocks in LFM3 and mixed Inkling experts | [Dense and MoE kernels](include/kernels/quant/xe2_nvfp4.hpp) |
| Prism | `PQ2_0` and ternary `PTQ1_0` on the dense Bonsai path | [Prism transforms](src/models/ptq10_ops.hpp) |
| Qwen4 safetensors | XeBit4 (`xebit_qwen4/1`) or full BF16 | [Shard loader](include/loaders/safetensors.hpp) |

### Drafting

Choose one method per sequence. Lossless mode verifies the proposals with the
unchanged target. These are **engine flags**. For `b70 run` and `b70 serve`,
see the [CLI options](../cli/b70_cli/main.py).

| Method | Configuration and limits |
| --- | --- |
| [PromptLookup](include/runtime/prompt_lookup.hpp) | `--lookup 5` proposes up to five tokens from repeated n-grams with no draft weights. Use 1–7 or 0 to disable. One slot on DenseGraph, LFM or MLA. Omit `--draft`, `--dflash` and MTP. |
| Qwen4 multi-token prediction (MTP) | `--mtp 2` uses block 40. Use depth 1–7 on one slot with optional `--mtp-adaptive`, or 1–3 on 2–8 slots. For the **1207 MTP** head, `--mtp 2 --mtp-weights /path/to/1207` overrides only block 40. A compatible GGUF, safetensors file or drafter shard directory works with either target format. |
| [Qwen3.5-family MTP](src/models/qwen35_mtp.hpp) | `--mtp 2` uses an embedded `nextn` block. For an external head use `--draft head.gguf --spec 2`. Depth 1–4, one slot. |
| [Gemma-4 MTP](src/models/gemma4_mtp.hpp) | `--draft assistant.gguf --spec 2` requires a matching assistant. Depth 1–4, one slot. |
| [Qwen4 DFlash-2](src/models/qwen4_dflash2.hpp) | `--dflash DIR --spec 7` takes a drafter directory. Depth 1–7, 1–8 slots. Omit `--mtp-weights` and positive MTP depth. Use the engine or direct Python server for `--dflash`. |
| [Inkling DFlash-2](src/models/inkling2_dflash2.hpp) | `--draft dflash2.gguf --spec 7` takes a matching GGUF. Depth 1–7, one slot. |

On eligible single-slot Qwen4 text requests with DC-GDN enabled, DFlash-2 uses
[DDTree](src/models/qwen4_dflash2_host.hpp) by default to check branching draft
paths. `B70_DDTREE=0` selects a single chain. Picture prompts use the chain.
A separate Qwen4 `--ple FILE.gguf` supplies the n-gram embedding table independently
of the drafter.

### Quality modes

Pass `--quality lossless` to `b70` or `--mode lossless` to the engine. Check
`mode`, `kv`, `spec` and `mtp` at `/health` or in `@@READY` after launch.

| Preset | KV cache | What changes |
| --- | --- | --- |
| **Lossless** (default) | FP16 | Strict arithmetic and target verification. Compare greedy token IDs with plain decoding at the same quantization. |
| **Balanced** (lossy) | Usually Q8_0 | Uses less cache memory and can change tokens. Inkling retains FP16 KV but may use FP16 NVFP4 arithmetic and partial sums across cards. |
| **Speed** (lossy) | As in Balanced | Qwen4 can relax draft acceptance or prune experts. With DFlash-2 all experts remain eligible by default. |

The universal CLI falls back from Speed to Balanced outside Qwen4. Inkling
negotiates its own modes. Add `--strict-quality` to reject CLI fallback.

## HTTP and multimodal inputs

The current server implements the following API subsets. For [Open WebUI](../README.md#connect-open-webui),
use `http://127.0.0.1:8001/v1` for OpenAI or `http://127.0.0.1:8001` for Ollama.
Check `tool_dialect` before sending `tools` and `tool_choice`. The client executes
the calls streamed as `delta.tool_calls`.

| Request | What it does |
| --- | --- |
| `GET /health`, `GET /v1/models` | Inspect effective settings, `capabilities`, `replica_status` and available model IDs. Look for `capabilities.vision`, `native_video`, `vision_helper` and `audio_helper`. |
| `POST /v1/chat/completions`, `POST /v1/completions` | OpenAI-style chat with content parts, or prompt-based text completion. Streaming uses server-sent events. |
| `POST /api/chat`, `POST /api/generate` | Ollama chat and templated generation. Set `"stream":false` for one JSON response. Discovery uses `GET /api/version`, `GET /api/tags` and `POST /api/show`. |
| `POST /v1/messages` | Anthropic-style text and image blocks, with JSON or server-sent events. Include a positive `max_tokens`. |
| `POST /v1/audio/transcriptions`, `POST /audio/transcriptions` | Transcribe a multipart upload on the main HTTP port with a configured audio helper. |
| `GET /ui` | The [b70d dashboard](../cli/b70_cli/dashboard.py) served by `b70 serve` shows model capabilities, helper presets and a drag-and-drop media tester. Direct `universal_server.py` launches expose the APIs only. |

### Images and video

**Vision with a local projector.** For catalog weights, fetch the projector once
with `b70 pull qwen3.5-4b --vision`. For local GGUFs, the
[catalog](../cli/b70_cli/catalog.py) looks beside the model for a projector such as
`mmproj-BF16.gguf`. The [planner](../cli/b70_cli/planner.py) attaches the local file
for a compatible one-slot launch unless a vision helper was requested. Use
`--no-vision` to opt out or `--vision` to request it explicitly. Automatic attachment
doesn't download a missing file. Direct engine and Python server launches take
`--vision /path/to/mmproj.gguf`. For a text-only model, `--vision-helper qwen3.5-4b`
or a helper URL supplies OCR or descriptions as text.

For OpenAI chat, send this body to `POST /v1/chat/completions` with the media in the
user's `content` array. The example assumes `start.png` and `clip.mp4` are under
`ARCANE_IMAGE_ROOT`. Remove either media part to send just the other.

```json
{
  "model": "qwen3.5-4b",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "start.png", "detail": "auto"}},
      {"type": "video_url", "video_url": {"url": "clip.mp4"}},
      {"type": "text", "text": "What changed after the first frame?"}
    ]
  }]
}
```

- **Ollama.** Send base64 stills in `messages[].images` for `/api/chat` or top-level
  `images` for `/api/generate`. An ordered list of stills works for sampled frames.
  To send a clip to `/api/chat`, omit `images` and use the `video_url` content part
  above as an Arcane extension. Keep encoded video out of the `images` array.
- **Sources.** Use base64 data URLs, public HTTP(S) URLs or files under
  `ARCANE_IMAGE_ROOT` (default server working directory). The server limits each
  image or clip to 32 MiB and raster images to 16 megapixels. Install Pillow for
  common image formats. P6 PPM also works with the Python standard library.
  `detail` caps the long edge at 512 pixels for `low` and 1920 for `auto` or `high`.
- **Safe SVG rasterization.** Send a local `.svg` or a base64 or percent-encoded
  `data:image/svg+xml` URL. The server checks self-contained UTF-8 input up to 4 MiB
  and rejects scripts, event handlers, foreign objects, DTDs, entity declarations
  and external references. Pipe-only `/usr/bin/ffmpeg` with `librsvg` renders one
  frame with a 10-second timeout. Pillow composites it on white. The long edge is
  limited to 2048 pixels or the smaller `detail` cap.
- **Video.** Install `ffmpeg` and `ffprobe` for clips, or use
  `{"type":"video_url","video_url":{"frames":["a.png","b.png"]}}`.
  `ARCANE_VIDEO_MAX_FRAMES` defaults to 8 and accepts 1–64. The server samples
  uniformly. Qwen4 and Qwen3.5-family workers (including Qwen3.8 and Ornith) with
  `video=1` encode the frames together. Image-only workers and helpers get labeled
  frames. `ARCANE_VIDEO_NATIVE=0`
  selects this fallback explicitly.

### Audio on the main port

Add `--audio-helper asr:whisper-tiny.en` to the server command for the managed
[XPU/CPU speech helper](serve/audio_helper_server.py). It requires PyTorch, Transformers
and NumPy and also supports Qwen3-ASR. Alternatives
include `whisper:<model.bin>`, an OpenAI-compatible transcription URL or
`cmd:<template with {wav}>`. The server uses FFmpeg to normalize audio when needed.

With a helper enabled, send one `file` field to the same port as chat. The
[daemon](../cli/b70_cli/daemon.py) forwards uploads to the active worker.

```bash
curl -fsS http://127.0.0.1:8001/v1/audio/transcriptions \
  -F file=@speech.wav -F response_format=json
```

The default response is `{"text":"…"}`. `text` and `verbose_json` are also supported.
For chat, send `input_audio` with base64 `data` and a `format` such as `wav`, or
`audio_url` with a data URL or public HTTP(S) URL. Add `--video-audio` to transcribe
a clip's soundtrack and include the transcript with its frames.

On `universal_server.py`, `--audio-helper-idle-ttl 60` starts a managed ASR or Whisper
process on demand and unloads it after 60 idle seconds. The default `0` starts it at
launch and keeps it until shutdown. With the CLI, set `ARCANE_AUDIO_HELPER_IDLE_TTL`
when starting the daemon, for example
`ARCANE_AUDIO_HELPER_IDLE_TTL=60 b70 serve qwen3.5-4b --audio-helper asr:whisper-tiny.en`.

## From this checkout

Work from the repository root in Bash. The [seven translation units](ARCHITECTURE.md#dispatch-and-translation-units)
link into **one engine**. Five model files cover Qwen4, Inkling, Qwen3.5, LFM
and MLA. The sixth (`other_models_tu.cpp`) covers Gemma and DenseGraph.
[`tools/b70_engine.cpp`](tools/b70_engine.cpp) owns the host CLI and worker loop.
The CPU tokenizer builds separately.

### CPU-only tests

Start here with Python 3, Git and a C++20 host compiler. These checks need no
oneAPI, GPU or model download. The first two cover repository hygiene and the
experiment ledger. The last two test CLI parsing, loaders and build dependencies.

```bash
python3 -B -m unittest tools/test_repository_hygiene.py
python3 -B arcane/scripts/lint-do-not-repeat.py
python3 -B arcane/tests/test_b70_engine_cli_flags.py
python3 -B arcane/tests/test_loader_and_build_safety.py
```

See [Contributing](../CONTRIBUTING.md#cpu-only-checks) for the shared C++ tests.

### Fast development build

With Intel oneAPI `icpx` and the Level Zero driver, use [build_dev.sh](scripts/build_dev.sh)
for quick iterations. It builds all seven units as portable `spir64`. The driver
compiles kernels on first use. Set `SYCL_CACHE_PERSISTENT=1` when running to
reuse compiled kernels. Replace `MODEL` with a local checkpoint.

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build_dev.sh
MODEL=/path/to/Qwen3.5-4B-Q4_K_M.gguf
SYCL_CACHE_PERSISTENT=1 arcane/build/arcane_dev --model "$MODEL" --chat "Explain a solar eclipse." --gen 64
```

### B70 ahead-of-time build

For B70 validation use [build.sh](scripts/build.sh) with the default G31 target.
Run the same build command after each edit. `B70_REUSE_OBJ=1` reuses an object
when its compiler dependency list (`.d`) is current and its flags, paths and
toolchain match the `.stamp`. A shared header can trigger several recompiles.
The script relinks and creates `arcane` as an alias for `b70_engine`.

```bash
source /opt/intel/oneapi/setvars.sh
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine
MODEL=/path/to/Qwen3.5-4B-Q4_K_M.gguf
arcane/build/arcane --model "$MODEL" --print-dispatch
arcane/build/arcane --model "$MODEL" --chat "Explain a solar eclipse." --gen 64
```

**Hardware invariants.** For B70 kernels, keep the 128-GRF register budget,
SG16 for subgroup kernels and zero spills. Check the G31 AOT `.ze_info` for
spill/fill, private and scratch bytes. Use one [SYCL context per card](include/runtime/device.hpp).
[Host staging](include/runtime/tp_allreduce.hpp) and [prefix snapshots](include/runtime/xe2_host_cache.hpp)
use only 4096-byte-aligned pageable host RAM. Avoid `sycl::malloc_host` and
`mlock`. Check [token parity and kernel accuracy](../CONTRIBUTING.md#b70-hardware-invariants)
before measuring performance.

### Use your build with b70

Building locally leaves the installed bundle in place. After the [AOT build](#b70-ahead-of-time-build),
stop any quickstart server with Ctrl+C. In the same oneAPI shell, point the CLI
at this checkout's engine and server together. This example uses the model from
the [quickstart](#60-second-quickstart).

```bash
export B70_ENGINE_DIR="$(mktemp -d)"
ln -s "$PWD/arcane/build" "$B70_ENGINE_DIR/bin"
ln -s "$PWD/arcane/serve" "$B70_ENGINE_DIR/serve"
ln -s "$PWD/arcane/share" "$B70_ENGINE_DIR/share"
B70_UNIVERSAL_ENGINE_DIR="$B70_ENGINE_DIR" b70 serve qwen3.5-4b --port 8001
```

Check `multimodal_apis` at [/health](http://127.0.0.1:8001/health) and try the
Anthropic request above. Press Ctrl+C and run `unset B70_ENGINE_DIR` to remove
the override from this shell.

### Direct HTTP server

For HTTP, start [universal_server.py](serve/universal_server.py) directly. The example
uses a matching local projector and the optional [CPU tokenizer](tools/arcane_tokenizer.cpp).
Omit `--vision` for text only and `--native-tokenizer-helper` if the host compiler
was unavailable. This launch serves the APIs only. Stop with Ctrl+C when finished.

```bash
python3 -B arcane/serve/universal_server.py \
  --engine-bin arcane/build/arcane --model "$MODEL" --model-name qwen3.5-4b \
  --native-tokenizer-helper arcane/build/arcane_tokenizer \
  --vision /path/to/mmproj-BF16.gguf --slots 1 --host 127.0.0.1 --port 8001
```

With a host C++20 compiler (`CXX_HOST`, default `g++`), the build also produces
`arcane/build/arcane_tokenizer`. This CPU sidecar can encode prompts while the GPU
worker decodes. The CLI detects it beside the engine automatically. The server
checks its vocabulary against the worker's and falls back to the worker on failure.
An active sidecar appears as `"tokenizer": "native-cpu"` in `/health`.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `b70: command not found` or no B70 detected | Add `$HOME/.local/bin` to `PATH` and run `b70 doctor`. Check the Intel driver, Level Zero and your access to the render device. |
| Unknown flag, missing model support or HTTP 404 | Check the bundle with `b70 doctor`. `b70 pull --engine-only` installs the CLI's pinned version. For newer features [select a source build](#use-your-build-with-b70). The universal loader checks `B70_UNIVERSAL_ENGINE_DIR` before `B70_ENGINE_DIR`. Only `b70 serve` provides `/ui`. |
| Images ignored or audio unavailable | Check `vision`, `native_video` and `audio_helper` at `/health`. Pull the matching projector with `--vision`, use one slot and install Pillow. For speech, enable a helper and install FFmpeg for compressed inputs. |
| `icpx` missing or build short of host RAM | Source `/opt/intel/oneapi/setvars.sh`. The AOT script needs at least 5 GiB available. Set `B70_COMPILE_JOBS=1 B70_LINK_JOBS=1` for a smaller build. Look in `arcane/build/obj/logs/` for compiler errors. |
| Model exceeds VRAM | Try `--slots 1 --ctx 4096`, a smaller checkpoint or a supported card split. Check card IDs in the load log. |
| A draft flag fails | Match the [method](#drafting) to the architecture. Start with a single slot and one drafter. Verify the selected `spec` and `mtp` at `/health`. |

## Full prompt replay and incremental input on Qwen4

For direct clients, `arcane/build/arcane --model "$MODEL" --slots 1 --serve` opens a
line-oriented pipe. Wait for `@@CAP` and `@@READY`. The distinction in
[Issue #272](https://github.com/steveseguin/b70-optimization-lab/issues/272) and
[PR #274](https://github.com/steveseguin/b70-optimization-lab/pull/274) matters for every
request that resends history.

| Input | Worker sequence |
| --- | --- |
| Fresh, repeated or growing **full prompt** | `R` → `@@OK`, then `F <all IDs>` → `@@FED`, then `G <limit>`. This `R+F` sequence lets `HostPrefixCache` match a retained prefix at position zero. |
| **Incremental append** to the live sequence | Bare `F <unprocessed IDs only>` adds tokens at the current position. Resending the full transcript duplicates history or exceeds the remaining context. |

`@@FED <count> <next> <ms> restored=N eval=M restore_ms=T` acknowledges the feed.
A hit requires `N > 0` and `N + M` should equal the submitted count. Only `M` tokens
were evaluated. `G` streams `@@TOK` lines, an optional `@@EOS` and `@@DONE`.
Send `Q` for `@@BYE`. See the [pipe reference](ARCHITECTURE.md#worker-pipe-protocol)
for `S` seeded Gumbel-max sampling, `O mode` live switching, `I`/`V` registration and
the `WN` zero-demand wide tick.

### Qwen4 prefix reuse over HTTP

The server sends the full prompt for each single-slot request. To check reuse, run
one replica and one slot with greedy settings. Send a cold prompt, an identical replay
and a growing replay. Compare with a fresh worker using `B70_HOST_CACHE=0`.
Read `usage.prompt_tokens_details.cached_tokens`. For streaming, request
`"stream_options": {"include_usage": true}` and inspect the final usage event.
Missing accounting leaves the hit status unknown. Count time to the first generated
token from content, excluding initial metadata events.

The [host cache](include/runtime/xe2_host_cache.hpp) defaults to `B70_HOST_CACHE=auto`
for single-slot serving, `B70_HOST_CACHE_MB=1024` and `B70_HOST_CACHE_MIN=16`.
It lives in each worker's pageable RAM until eviction or exit. Replicas route by load,
so a follow-up can reach a cold cache. With sampling, Qwen4 evaluates at least the last
prompt token and never saves a sampled prediction. Inkling uses separate snapshots and
`--cache-load` / `--cache-save` files.

The [original v1.5 contributor report](https://github.com/steveseguin/b70-optimization-lab/issues/272#issuecomment-7601540615)
covers a 22,334-token Qwen4 replay in balanced mode with Q8_0 KV and a 4,096 MiB cache.
Keep replay latency separate from fresh-prompt performance.

## Experimental Arc B580/B570 developer build (Battlemage G21)

The Arc Pro B70 build defaults to `intel_gpu_bmg_g31`. For kernel development on
Intel's [Arc B580/B570 G21 target](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-1/ahead-of-time-compilation.html),
use a oneAPI toolchain that advertises `intel_gpu_bmg_g21`.

```bash
B70_AOT_TARGET=intel_gpu_bmg_g21 B70_REUSE_OBJ=0 \
  bash arcane/scripts/build.sh
```

That builds `/tmp/arcane-g21-build/arcane-g21` with a separate `obj-g21` directory.
Keep custom paths separate from B70 output. Use `B70_AOT_TARGET` so both compilation
and linking see the target. The build rejects `-fsycl-targets` in `B70_CFLAGS`.
G21 uses the active oneAPI toolchain by default. Set `B70_USE_NEO2644_OCLOC=1` only
for a separately pinned comparison with the staged G31 toolchain. GPU selection,
release packaging and the CLI's installed engine stay unchanged.

Before relying on this build, verify the embedded device image targets G21, isolate one G21 device, and compare the same small GGUF, flags, prompt, and generated token IDs against a known-good B70 build. Include one kernel canary relevant to the code you plan to develop, with device faults and build spill/scratch diagnostics recorded. A successful host option test does not establish compatibility or performance on the card.

### Fast iteration vs. G21 AOT validation

For kernel iteration, [`build_dev.sh`](scripts/build_dev.sh) uses portable SPIR-V.
The selected card and driver compile the kernels at runtime without `B70_AOT_TARGET`.
Check the ahead-of-time (AOT) image and its spill and scratch usage separately.

```bash
bash arcane/scripts/build_dev.sh /tmp/arcane-g21-dev/arcane_dev
```

For an AOT canary that needs **no model download**, compile the existing XeBit4 shared-expert test for G21. Set `G21_CARD` to the intended card's Level Zero index under PCI device ordering and confirm the test's printed device name before interpreting the result.

```bash
: "${G21_CARD:?Set G21_CARD to the verified Level Zero index of the G21 card}"
ARCANE_INC=(-Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders)
for k in dpas moe attention ssm norm_hc quant sampling; do ARCANE_INC+=("-Iarcane/include/kernels/$k"); done
icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -Wall -Wextra \
  -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
  -Wno-overriding-option "${ARCANE_INC[@]}" arcane/tests/test_shexp_hc_gpu.cpp \
  -o /tmp/arcane-g21-shexp-gate
ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZE_AFFINITY_MASK="$G21_CARD" \
  ONEAPI_DEVICE_SELECTOR='level_zero:*' /tmp/arcane-g21-shexp-gate gate
```

A pass checks the shared-expert gate/up and down kernels and HC/FWHT against their references with synthetic inputs. It does not validate every Arcane kernel or replace the full-engine token-parity test above. Keep G31 AOT validation for B70 changes.
