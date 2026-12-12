# Arcane on Intel Arc Pro B70

Arcane runs local models on Intel Xe2 using SYCL, ESIMD and XMX. One executable,
`b70_engine` (also called `arcane`), loads the model, runs inference and can stay open
as a token worker. The [HTTP server](serve/universal_server.py) handles chat, streaming,
media and batching. The architecture guide maps models to the
[five engine translation units](ARCHITECTURE.md#dispatch-and-translation-units)
and specifies the [worker protocol](ARCHITECTURE.md#worker-pipe-protocol).

This guide describes the **current source tree**. The [v1.6 release](../docs/release-notes/arcane-v1.6-universal.md)
bundles the Intel runtime libraries and predates several features below. Use the
[release sweep](../docs/release-notes/arcane-v1.6-sweep-receipts.json) for measurements
of that binary and the [Arcane tracker](../notes/2026-12-06-master-tracker-and-north-star.md)
for subsequent work. Check the running worker's capabilities before using an optional feature.

## Quick start

### With the b70 CLI

For a catalog model, fetch the matching image projector once. Later launches can use it
without a vision flag. These commands start a foreground server on the loopback interface.

```bash
b70 pull qwen3.5-4b --vision
b70 serve qwen3.5-4b --slots 1 --port 8001
```

In another terminal, run `b70 ui --port 8001` to print the dashboard URL, or open
`http://127.0.0.1:8001/ui`. Check `curl -fsS http://127.0.0.1:8001/health` for the loaded
model. Stop the foreground server with Ctrl+C. For one prompt, use
`b70 run qwen3.5-4b --prompt "What is a solar eclipse?"`.

### From this checkout

Run from the repository root with Intel oneAPI `icpx`, the Level Zero GPU driver and a
supported local checkpoint. The explicit output path keeps the build in `arcane/build/`.
The CLI above selects its installed bundle independently. Use the direct launch below
to try features such as native video and managed audio from this checkout.

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build.sh arcane/build/b70_engine
MODEL=/path/to/Qwen3.5-4B-Q4_K_M.gguf
arcane/build/arcane --model "$MODEL" --print-dispatch
arcane/build/arcane --model "$MODEL" --chat "What is a solar eclipse?" --gen 64
```

For HTTP, start [universal_server.py](serve/universal_server.py) directly. The example
uses a matching local projector and the optional [CPU tokenizer](tools/arcane_tokenizer.cpp).
Omit `--vision` for text only. Stop with Ctrl+C when finished.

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

## Supported models

The engine selects a graph from checkpoint metadata. The table uses **engine flags**.
TP means tensor parallelism across cards. A slot holds one sequence. Limits depend on
checkpoint dimensions, available memory and the selected features.

| Model and architecture key | Execution and optional features |
| --- | --- |
| [Qwen4-35B-A3B](src/models/qwen4_graph.hpp) · `qwen4exp` | GGUF or safetensors directory, including XeBit4. TP 1/2/4, up to 64 plain slots. Choose DFlash-2 (`--dflash DIR --spec 1..7`, 1–8 slots) or block 40 MTP (`--mtp 0..7`, optional `--mtp-adaptive` on one slot). Wide MTP uses depth 1–3 with 2–8 slots. Native images and video. |
| [Inkling-2-Mini](src/models/inkling2_graph.hpp) · `inkling2`, `inkling2_loop` | Single sequence on 1/2/4 cards with optional DFlash-2 (`--draft FILE.gguf --spec 1..7`), images and prefix files. [Wide mode](src/models/inkling2_wide.hpp) uses one card, 1–32 sequences, text only, no drafter or prefix files. |
| [Qwen3.5, Qwen3.6, Qwen3.8 and Ornith-1.5](src/models/qwen35_graph.hpp) · `qwen35`, `qwen35moe` | Single sequence, TP 1/2/4 where supported. Includes Ornith-1.5-9B and 35B-A3B. Use `--draft FILE.gguf --spec 1..4` for an external MTP head or `--mtp 1..4` for embedded `nextn`. Native images and video with a matching projector. |
| [Ternary-Bonsai-2.5-27B](src/models/ptq10_ops.hpp) · `qwen35`, `PTQ1_0` | Dense ternary projections with Prism Hadamard transforms on one card. Supports embedded MTP. The [XMX prefill path](include/kernels/quant/xe2_ptq1.hpp) is restricted to eligible non-lossless work. |
| [Gemma-4](src/models/gemma4_graph.hpp) · `gemma4` | 26B-A4B MoE, 12B dense and E4B with per-layer embeddings. Compatible 26B/12B layouts support TP 2/4 with one slot. E4B and wide batches use one card. Matching assistant MTP (`--draft FILE.gguf --spec 1..4`) and 12B `gemma4uv` images each require one slot. |
| [MlaMoe](src/models/mla_moe_graph.hpp) · `glm4moelite`, `deepseek2` | GLM-4.7-Flash and DeepSeek-Coder-V2-Lite. One slot, TP 1/2/4, multi-head latent attention and sparse experts. |
| [LFM3 and LFM2 family](src/models/lfm3_graph.hpp) · `lfm3`, `lfm2`, `lfm2moe` | One card, one slot. Includes LFM2.5 and LFM2-VL with an `lfm2` or `lfm2v` image projector. |
| [DenseGraph](src/models/dense_graph.hpp) · `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5` | Llama, Qwen2, Qwen3 including MoE, Phi3 and MiniCPM5-2B. TP 1/2/4 for compatible shapes, up to 64 slots. |

- **Quality.** The default `--mode lossless` keeps FP16 KV and verifies speculative tokens
  against the target. `balanced` and `speed` are lossy options. They normally select
  Q8_0 KV. Inkling always keeps FP16 KV, though its optional partial TP sums can change
  output. Check the effective `mode` and `kv` in `@@READY` or `/health`.
- **Drafting.** Qwen4 accepts `--ple FILE.gguf` for a separate n-gram table and
  `--mtp-weights PATH` for a block 40 override. Omit the override and any positive
  MTP depth when using DFlash-2. MlaMoe, LFM and DenseGraph offer target-verified
  n-gram drafting with `--lookup 1..7` on one slot. Prompt lookup is mutually
  exclusive with `--draft`, `--dflash` and positive MTP. Use `--lookup 0` to disable it.
- **Concurrency.** `--cards 0,1` splits one model where supported. `--slots 2` or more
  enables continuous batching on wide graphs. For independent copies the direct server
  accepts, for example, `--replicas 2 --replica-cards '0;1'`. Inspect the engine's
  `Loaded` line on stderr for the [physical PCI BDFs](ARCHITECTURE.md#device-identity)
  corresponding to the selected card indices.

## HTTP and multimodal inputs

| Request | What it does |
| --- | --- |
| `GET /health`, `GET /v1/models` | Inspect effective settings, `capabilities`, `replica_status` and available model IDs. Look for `capabilities.vision`, `native_video`, `vision_helper` and `audio_helper`. |
| `POST /v1/chat/completions`, `POST /v1/completions` | OpenAI-style chat with content parts, or prompt-based text completion. Streaming uses server-sent events. |
| `POST /api/chat`, `POST /api/generate` | Ollama chat and generation. Discovery uses `GET /api/version`, `GET /api/tags` and `POST /api/show`. |
| `POST /v1/messages` | Anthropic-style messages, including image blocks. |
| `POST /v1/audio/transcriptions`, `POST /audio/transcriptions` | Transcribe a multipart upload on the main HTTP port with a configured audio helper. |
| `GET /ui` | The [b70d dashboard](../cli/b70_cli/dashboard.py) served by `b70 serve` shows model capabilities, helper presets and a drag-and-drop media tester. Direct `universal_server.py` launches expose the APIs only. |

### Images and video

**Zero-flag vision** works through `b70 run`, `b70 serve` and `b70d`. The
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
