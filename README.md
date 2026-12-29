# Intel Arc Pro B70 Optimization Lab

**Arcane** runs local AI models on Intel Arc Pro B70 GPUs. Use the [b70 CLI](cli/README.md)
to download a model, chat in a terminal or serve an API and browser dashboard on
one port. This lab also keeps the source code, test inputs and results behind each release.

| I want to… | Start here |
| --- | --- |
| Try a model | [Quickstart](#60-second-quickstart) · [CLI guide](cli/README.md) · [FAQ](docs/faq.md) |
| Check my hardware | [Intel GPU support matrix](docs/intel-gpu-support-matrix.md) · [Windows port and validation plan](docs/windows-port-and-validation-plan.md) · [Multiple GPUs](cli/README.md#multiple-gpus) |
| Connect an app | [API examples](#try-the-apis) · [Open WebUI](#connect-open-webui) · [Constrained JSON](docs/faq.md#constrained-json) · [Images, video and audio](#multimodal-inputs) |
| Compare models | [Supported architectures](#supported-architectures) · [Quality modes](#choose-a-quality-mode) · [Code-swarm & prefill](#code-swarm-charts) · [Glimmer and DeepSeek](#glimmer-15-and-deepseek-flash-1214) · [Release results](#earlier-release-measurements) |
| Work on the engine | [Directory map](DIRECTORY_MAP.md) · [Architecture](#how-arcane-uses-xe2) · [Build](arcane/README.md#from-this-checkout) · [Contribute](CONTRIBUTING.md) |

## 60-second quickstart

Start with one B70, Ubuntu 24.04 x86-64, an Intel GPU driver with Level Zero,
Python 3 and curl. The [prebuilt v2.7.1 bundle](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.7.1-universal)
includes the Intel runtime libraries. Allow extra time for the first download.

**1. Install the CLI and check the machine.** If you already have a checkout, use
`bash scripts/install-b70.sh` in place of the first line.

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 list
```

**2. Try one answer.** The [installer](scripts/install-b70.sh) sets up the CLI.
`pull` fetches the runtime, Qwen3.5-4B Q4_K_M weights and matching image projector.
`info` estimates memory use without loading the model.

```bash
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."
```

For interactive chat, omit `--prompt` and type `/exit` when done. Already have
weights? Pass a local GGUF file or a Qwen4 XeBit4 or BF16 checkpoint directory
in place of the [catalog ID](cli/b70_cli/catalog.py).

**3. Open the dashboard.** Start the server in the foreground.

```bash
b70 serve qwen3.5-4b --port 8001
```

Open **[the dashboard](http://127.0.0.1:8001/ui)** and check [worker health](http://127.0.0.1:8001/health).
With Pillow installed, drop a screenshot into **Multimodal Quick-Test** and ask
“What text do you see?” In a second terminal, `b70 ui` prints the URL and
`b70 top` shows per-card statistics. Press **Ctrl+C** in the server terminal to stop.

### Try the APIs

With the server running, try one request in a second terminal. **OpenAI,
Ollama, and Anthropic Messages APIs** share one server alongside native video,
Whisper ASR (`--audio-helper`), and local GPU TTS (`--tts-helper` -> `POST /v1/audio/speech`).
These examples use the default loopback setup.

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'

# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
```

**Anthropic Messages** is also served on the same port (`POST /v1/messages`):

```bash
curl -fsS http://127.0.0.1:8001/v1/messages \
  --json '{"model":"qwen3.5-4b","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

For [structured replies](docs/faq.md#constrained-json), check the current
worker's `/health` response for `capabilities.json_schema` set to `true`
before requesting a JSON object or schema.

### Connect Open WebUI

These URLs assume both programs share the host network.

| Connection | Base URL | Client settings |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8001/v1` | Select the ID from `GET /v1/models`. Choose **Native** function calling on tool-capable models. |
| Ollama | `http://127.0.0.1:8001` | Discover models with `GET /api/tags` and `POST /api/show`. Chat streams by default. |
| Speech to text | `http://127.0.0.1:8001/v1` | Choose OpenAI transcription with an [audio helper](arcane/README.md#audio-on-the-main-port) on the current server. |

OpenAI chat accepts `tools` and `tool_choice`. The client executes calls streamed as `delta.tool_calls`. Check `tool_dialect` at `/health`.

### Multimodal inputs

| Input | How to enable it | What reaches the model |
| --- | --- | --- |
| Images | Keep the matching `mmproj-*.gguf` beside the GGUF weights. For a compatible model with one slot, the CLI attaches it automatically. Use `--no-vision` to disable it. | Native image embeddings, or OCR and descriptions via a [vision helper](arcane/README.md#images-and-video) on a text model. |
| Video | Install FFmpeg and send `video_url`. Check `native_video` at `/health`. | Qwen4 and Qwen3.5-family video workers encode ordered frame pairs. Other vision paths get labeled stills. |
| Audio | Start the current server with `--audio-helper asr`. Send `input_audio` in chat or upload a file to `POST /v1/audio/transcriptions`. | A speech helper supplies text. Add `--video-audio` to include the soundtrack of a clip. |

[Media formats and request bodies](arcane/README.md#http-and-multimodal-inputs) · [Troubleshooting](arcane/README.md#troubleshooting) · [Downloads](https://neural.download/downloads.html) · [Model guides](https://neural.download/guides.html)

## Choose a quality mode

Use `--quality` with `b70 run` or `b70 serve`. Lossless compares against plain decoding of the **same checkpoint and quantization**. Changing the weights changes the reference.

| Mode | KV cache | Effect on output |
| --- | --- | --- |
| **Lossless** · `--quality lossless` | Full FP16 | Default. The unchanged target verifies draft tokens using strict arithmetic. Use this mode for exact-token comparisons. |
| **Balanced** · `--quality balanced` | Usually Q8_0 | Lossy. Many models reduce cache memory. Glimmer 1.5, DeepSeek 1214 and Inkling retain FP16 KV. Other changes to arithmetic can affect output. |
| **Speed** · `--quality speed` | As in Balanced | Lossy. Qwen4 can relax draft acceptance or prune experts. DeepSeek 1214 defaults to keeping five of six routed experts with `DSpark p_min=0.30`. The Glimmer CLI falls back to Balanced. |

Use `--strict-quality` to reject a fallback. Check `mode` and `kv` at `/health` for the effective settings.

## Intel Arc Pro B70 benchmarks

### [Context and first-token tests](https://neural.download/#recent-benchmarks)

Source builds tested December 27–28, 2026. These single-user tests used Lossless mode and FP16 KV. Use the separate release tables for packaged binaries.

<!-- ARCANE_LIVE_DATA:START recent_summary -->
- [Muse Glimmer 1.5 30B](https://neural.download/results/muse-glimmer-1x-3quant-scorecard.json) on one B70, UD-Q4_K_XL, no draft. At 32,768 tokens the retrieval test read 698.7 and wrote 29.1 tokens/s. All 11 measured context and weight combinations retrieved the code. IQ3 at 262,144 was unmeasured.
- DeepSeek V4.1 Flash 1214 on six B70s, UD-IQ2_XXS with MXFP8 and DSpark Q8_0 at depth 5. Median time to first token went from [5.17 s](https://neural.download/data/inference-results/fab5cb6fddce29e1ba3a65e43aa47a57a415f156fd1b0f9d7ee0139fce91a5c0.json) to [4.29 s](https://neural.download/data/inference-results/c660787d9475eeade0a3132d88aa0f49131f22ac85b714ef3ec6fe6e9600a90c.json) across two builds with different settings. Each had three fresh 2,048-token prompts after warmup and the same 32-token output.
<!-- ARCANE_LIVE_DATA:END -->

The [Windows 265K measurements](arcane/tests/xe_lpg_265k/README.md) include short text, held-out requests and memory probes for Qwen4, both Gemma conversions and Muse. The [checkpoint explorer](https://mlbottleneck.com/checkpoints.html#desktop) compares saved Desktop measurements locally.

The [Windows Xe1 capacity test](notes/windows-xe-lpg/2026-12-27-qwen4-32k.md) used a private Qwen4 worker on the Core Ultra 7 265K integrated GPU. Reading 32,760 tokens took nearly 18 minutes. The lookup succeeded, but one of 29 CPU reference checks differed.

### Glimmer 1.5 and DeepSeek Flash 1214 on 12 tasks

**Source build · <!-- ARCANE_LIVE_DATA:START /native/date_utc -->2026-12-20<!-- ARCANE_LIVE_DATA:END --> UTC.** One chat at a time on 32 GiB B70s, greedy Lossless decoding, FP16 KV and no prompt reuse. We ran the same [12 tasks](repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json) twice with the target alone and twice with a draft. Glimmer used low reasoning effort and DFlash-2 at depth 3. DeepSeek used chat mode without thinking, DSpark at depth 5 and MXFP8 Engram. Glimmer was measured again on 20 December on a faster engine, with every output token, stop and draft count identical to the 19 December run; the DeepSeek row is from 19 December. DeepSeek layouts that stream experts from host memory or NVMe are [held](results/2026-12-19-glimmer-deepseek.md#checks) while an assisted fault is investigated.

<!-- ARCANE_LIVE_DATA:START native -->
| Model and weights | B70s | Read 512 | First token | Target only | 1st 100 | Full reply | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_1_suite.json) | 1 | [488.1](data/2026-12-20-glimmer-lossless/muse_1_quality.json) | 1,049 ms | 31.54 | 63.19 | 48.51 | +100.4% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_2_suite.json) | 2 | [719.0](data/2026-12-20-glimmer-lossless/muse_2_quality.json) | 712 ms | 48.45 | 100.28 | 76.89 | +107.0% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_4_suite.json) | 4 | [901.7](data/2026-12-20-glimmer-lossless/muse_4_quality.json) | 568 ms | 66.36 | 131.92 | 101.94 | +98.8% |
| [DeepSeek V4.1 Flash 1214 · UD-IQ2_XXS](data/2026-12-19-arcane-lossless/iq2_6_suite.json) | 6 | [234.9](data/2026-12-19-arcane-lossless/iq2_6_quality.json) | 2,180 ms | 32.26 | 48.55 | 45.91 | +50.5% |
<!-- ARCANE_LIVE_DATA:END -->

Rates are in tokens/s. **Read 512** and **First token** cover a separate 512-token prompt with the draft loaded. Reply speeds count generated reasoning and control tokens: **1st 100** uses the 99 intervals between tokens 1 and 100 (median of six task-class medians averaged across two runs), and **Full reply** pools every generated token interval across all twelve tasks. The timer excludes model loading, tokenization and HTTP. Model names link to raw response records. Prompt rates link to the separate checks.

[Commands and full results](results/2026-12-19-glimmer-deepseek.md) · [What the optimizations changed](results/2026-12-19-glimmer-deepseek.md#what-the-optimizations-changed) · [Build from source](arcane/README.md#from-this-checkout)

<a id="code-swarm-charts"></a>

### 6× B70 code-swarm and multi-model prefill + decode

Separate lab runs across Waves 20–38 cover high-concurrency `6×` B70 (`192 GiB` VRAM) multi-replica / `EP=6` serving alongside single-card prefill, wide DFlash-2, and single-stream decode across the model stack (`0` new GPU faults):

- **6× B70 aggregate code-swarm ([Wave-27E report](results/code-swarm-wave27e.md) · [Wave-27C](results/code-swarm-wave27c.md) · [Wave-27A](results/code-swarm-wave27a.md) · [Wave-26Z](results/code-swarm-wave26z.md) · [Wave-25N](results/code-swarm-wave25n.md) · [Wave-25A baseline](results/code-swarm-baseline-wave25a.md)):** `Qwen4-35B-A3B XeBit4` (`6×1`) reaches **`1,165.2 tok/s`** Lossless / **`3,330.8 tok/s`** Balanced aggregate output (`3,430.1` steady; Wave 25N, `2K` shared prefix, `s32`, `C=192`), **`2,112.9 tok/s`** Balanced `8K` shared-prefix (`C=96`, `77.9%` hit; Wave 27A), **`1,432.6 tok/s`** independent `s8 + DF2` (`C=48`, `2K`; Wave 27E), **`1,962.2 / 103,945.4`** `s32` shared (`76.1%` hit; Wave 27E), and **`37,774 tok/s`** uncached / **`119,663 tok/s`** shared-prefix prefill (Waves 26Z–27A); `Qwen4 UD-Q4_K_XL` (`6×1`) reaches **`1,903.0 tok/s`** Balanced `8K` shared-prefix (`C=96`, `77.0%` hit; Wave 26Z), **`1,399.8 tok/s`** independent `s8 + DF2` (`C=48`, `2K`; `1,715.2` steady; Wave 27E), and **`33,047 tok/s`** uncached / **`105,028 tok/s`** shared-prefix prefill (Wave 26Z); `Inkling-2-Mini` (`6×1`, `s16..s32`) reaches **`680.9`** Lossless / **`1,371.0 tok/s`** Balanced output and **`28,412 tok/s`** LCP prefill (Wave 25K); `DeepSeek-V4.1-Flash-1214 748B` (`1×EP6`, `s32`) reaches **`73.5`** Lossless / **`262.4 tok/s`** Balanced HTTP output and **`6,406 tok/s`** `8K` LCP prefill (Wave 25N).
- **Single-card / single-user prefill & decode:** Uncached `1×` `P4096` prefill reaches **`13,103.9 tok/s`** Speed / **`12,543.2`** Balanced (`XeBit4`, `WC 8K` Bal `10,812.2`) and **`10,861.1`** Speed / **`10,045.2`** Balanced (`UD-Q4_K_XL`, `WC 8K` Spd `9,577.3`; Wave 26Z); wide `1×` `c=8` DFlash-2 Balanced decode reaches **`530.4 tok/s`** (`XeBit4` `f16` ATH, **`516.8`** `q8_0`) and **`518.6 tok/s`** (`UD-Q4_K_XL` `q8_0`; Wave 27E); `6×` DeepSeek-V4.1-Flash-1214 `v2.5` `P8192` reaches **`443.8` Lossless / `1,666.2` Balanced** (Wave 28A); single-stream `4×` `XeBit4` decode reaches **`473.1` / `533.0` / `574.0 tok/s`** (Lossless / Balanced / Speed), alongside `Muse Glimmer 1.5 30B`, `Inkling-2-Mini`, `Gemma-4 26B-A4B`, `Qwen3.8-27B`, `DeepSeek-V4.1-Flash-1214 748B`, and `Ternary-Bonsai-2.5-27B`.
- **Stage 4 Native Video `v2.7.1-universal` ([v2.7.1 release notes](docs/release-notes/arcane-v2.7.1-universal.md) · [Wave-62 duet](results/minimax-h3-duet-wave62.md) · [Wave-63 `--vae-bf16` & `DBlaze-V4`](results/wave63-minimax-vae-bf16-dblaze-v4.md) · [LTX Wave-58C](results/ltx25-speed-wave58c.md)):** Zero-oneAPI bundle with verified exact-tag source provenance (`#731` fixed) ships standalone C++/SYCL/Level Zero **`bin/arcane_ltx25`** (`4.95 s` `4× B70` `145f 256×256` @ `24 fps` + `48 kHz` stereo, **`1.059×`** vs ComfyUI `4×` `5.2415 s`, `59/59` `0/0/0` spills) and **`bin/arcane_minimax_h3`** (**`170.87 s/clip`** `6× B70` `50`-NFE ping-pong `--duet`, **`1.830×`** vs W60B / **`2.321×`** vs legacy; opt-in **`--vae-bf16`** **`2.55×`** `2×` / **`2.15×`** `6×` VAE at **`66.14 dB` PSNR**, `-49.9%` weights, strict FP32 default; `56/56` `0/0/0` spills, `--strict-g2` PASS). Exposed via `b70 video` and `POST /v1/videos/generations`.
- **DeepSeek-V4.1-Flash-1214 `v2.6-universal` (`6×` B70 `EP=6`, [Wave-38 report](results/deepseek41-wave38.md) · [v2.6 release notes](docs/release-notes/arcane-v2.6-universal.md)):** `s64 → s128` wide serving (`2M` resident context) reaches **`1,205–1,248.6 tok/s`** with **lossy FP4 KV** (Balanced lossy mode). Opt-in **`--kv fp4`** (**lossy FP4 KV**, `890 B/tok`, `3.60×` smaller KV) was verified at `256K` / `512K` / `1M` configured contexts with `4.95` / `4.89` / `4.71 GiB` free per card and passing needles. `BAL_ROW_CONE=1` default-ON with `ramp256=0` (Balanced lossy mode, FP16 KV) reaches **`P4K` `2,666 tok/s`** (`+26.1%` vs W36) and **`P8K` `2,976 tok/s`** (`+21.1%` vs W36) with `3/3` 60K needles. Lossless `0-ULP` wins include W33 `NM=4` ESIMD MoE prefill (`P4096` **`+11.80%`** `436.1→487.5 tok/s`), `#641` wide causal-cone **`1.71×`** Lossless (`1.27×` Balanced lossy), and real `WR→WC` cache **`17.41×`** (`76.38→4.39 s`). The pre-release Astra `xhigh` dirty-cone `WR`-miss fix (`b9cb55b998`) is verified live on the shipped `08eebe105042` binary (`rc=0`, `0` stderr issues).
- **Muse-Glimmer-1.5-30B `1×` B70 (`Waves 2B–2Z`, Wave-2Z `muse_tu.o` in `v2.6`, [Wave-2Z receipt](results/muse-glimmer-1x-wave2z.md)):** Lossless `0-ULP` plain prefill improved from `444.20` to `726.42 tok/s` at `P2048` (W2L `ExactTeam`) and `723.7 → 792.2 tok/s` at `P2048` (W2M `FA2-128 Exact`); Wave-2Z `plain_ll` matches `5/5` golden Lossless SHAs. Lossless `0-ULP` DFlash-2 drafter/target GEMM ABBA gains include W2W `SimtXmxAhead` `+12.63%` (`s15_ddtree`) and W2Z `SimtXmxQ80Col16` `+1.97%` (`45.27→46.16 tok/s`, `0-ULP` bit-identical). Lossy Speed (`DF2 Speed`) climbed from `23.77 tok/s` pre-W2C to a **`125.00 tok/s`** ATH at W2I (`109.73 tok/s` at W2Z `effort=low`), and cold-NVMe load dropped `4.20×` (`34.31→8.14–8.20 s`, W2R).

The six-card chart shows selected results from different configurations, not a matched before/after. The Wave 25A `334.5 tok/s` result used Lossless mode, independent prompts, 8 slots per replica, and 48 concurrent requests.

![6× Intel Arc Pro B70 aggregate code-swarm decode and prompt-processing throughput across Qwen4, Inkling-2-Mini and DeepSeek-V4.1-Flash-1214](docs/assets/arcane-six-b70-code-swarm-selected.svg)

![Single-user decode and uncached prompt-processing throughput across the Arcane Intel Arc Pro B70 model stack](docs/assets/arcane-v2.5-b70-single-decode-prefill-chart.png)

### DeepSeek V4.1 Flash 1214 (1×–6× B70 · Lossless & Balanced)

These earlier multi-mode runs (Waves 21N–23K, code/math/prose prompts) show **both Lossless (0-ULP) and Balanced (FP16 KV + XMX)** throughput across 1×–6× Intel Arc Pro B70s. Streamed-expert Lossless 12-task rows are held pending live re-verification of the Wave-24A pinned kernel-store router readback fix ([stage-visibility note](notes/2026-12-19-dsv41-offload-stage-visibility.md)).

| Model release | Weights &amp; Engram | Context | Lossless (tok/s) | Balanced FP16 KV (tok/s) | Prefill &amp; HostCache |
| --- | --- | ---: | --- | --- | --- |
| [DeepSeek-V4.1-Flash-1214 (Wave-22M)](docs/release-notes/arcane-v2.2m-deepseek41-1214-r4-lean-dec-bal-nogo-282-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1)** + `--ple` `MXFP8` + `DDTree` + `R=4` MoE (`dspark-Q8_0 k=5`) | `32K` | **62.9** mean (**`76.2`** code / **`70.1`** math / **`42.4`** prose, `paris64` `79.0`, `0-ULP`) | **97.6** mean (**`124.4`** code / `110.4` math / `58.0` prose) | Lossless `P4096` **`320.5`**; Balanced **`1,658.9`** (`P8192`) |
| [DeepSeek-V4.1-Flash-1214 `1×..6×` &amp; Asym (Waves 22V–22W)](docs/release-notes/arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1)** + `--ple` `MXFP8` 3-tier offload (`--embed-host --moe-host-gb auto`, warm `.xeh`, `dspark-Q8_0 k=5`) | `8K` | `6×` **`67.8`** · `5×` **`59.0`** · `4×` **`54.2`** · `3×` **`21.9`** · `asym` **`14.5`** · `2×` **`9.25`** · `1×` **`3.91`** code | `6×` **`107.5`** · `5×` **`83.2`** · `4×` **`66.4`** · `3×` **`23.8`** · `asym` **`14.9`** · `2×` **`9.36`** | `P512` `6×` `282.1`/`1,115.5` · `5×` `210.3`/`652.9` · `4×` `203.3`/`533.0` |
| [DeepSeek-V4.1-Flash-1214 offload (Wave-23K)](docs/release-notes/arcane-v2.3k-deepseek41-1214-prob64-ddtree-receipts.json) | **Unsloth `UD-IQ2_XXS` / `UD-Q3_K_XL`** + `--ple` `MXFP8` 3-tier offload (`--embed-host --moe-host-gb auto`, cold first launch = no `.xeh`, up to 64 LRU probation slots per block, `dspark-Q8_0 k=5`, 15.5 GiB host) | `8K` | code/math/prose mean: `6×` Q3 warm **`29.9`** · `4×` IQ2 cold **`30.0`** · `4×` Q3 cold **`12.5`** · `2×` IQ2 cold **`13.5`** ([Lossless token checks](data/2026-12-19-w23k-auto-confirmation.json)) | `6×` Q3 **`31.7`** · `4×` IQ2 **`32.5`** · `4×` Q3 **`12.4`** · `2×` IQ2 **`13.0`** | `P512` `4×` IQ2 cold `243.6` / `384.1`; `6×` Q3 `113.7` / `406.6`; cold load `4×` IQ2 `14.0 s`. |
| [DeepSeek-V4.1-Flash-1214 (Wave-23A)](docs/release-notes/arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json) | **Unsloth `UD-Q3_K_XL` (`262.9 GiB` `MXFP4`+`IQ3_S`)** + `--ple` `MXFP8` + `dspark-Q8_0` (`6×` &amp; `4×`, warm `.xeh`) | `8K` | `6×` **`36.6`** (**`50.3`** code, `51.4` restored; **`16.6`** combined `.xeh`) · `4×` **`6.95`** (`0-ULP`) | `6×` **`36.3`** (**`62.5`** code; **`21.3`** combined `.xeh`) · `4×` **`6.91`** | Combined `P512`: `6×` **`76.6` / `124.6`**, `4×` `43.2` / `49.2` |
| [DeepSeek-V4.1-Flash-1214 (earlier Wave-21N)](docs/release-notes/arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json) | `GSQ-RCO-IQ2_XXS` (`IQ4_NL` NVMe Engram) + `DSpark-BF16` (`k=5`) | `16K` | **57.2** mean (`62.8` code / `68.2` math / `40.6` prose) | **99.9** mean (`110.4` code / `127.6` math / `61.5` prose) | Balanced uncached `1,375.1` (`P2048`) / `1,397.1` (`P8192`); `HostCache` `2.2 ms` (`711×`) |

> See [`arcane-v2.7.1-universal.md`](docs/release-notes/arcane-v2.7.1-universal.md) for v2.7.1 tarball digests (`ceeb8219…`, `93,616,463` bytes, bundling `bin/arcane`, `bin/arcane_ltx25`, and Wave-62/63 `bin/arcane_minimax_h3`, fixing `#731` tag provenance) and [`arcane-v2.6-universal.md`](docs/release-notes/arcane-v2.6-universal.md) for v2.6 DeepSeek Waves 28A–38 / Muse Waves 2B–2Z highlights, zero-oneAPI packaged verification, and `b70 pull --engine-only` notes. `b70` defaults `deepseek-v4.1-flash-1214` to `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) with auto-attached `--ple` `engram-MXFP8.gguf_file`, and the catalog covers the full Unsloth quant ladder (`UD-IQ1_S` through `UD-Q3_K_XL` / `BF16`), `GSQ-RCO-IQ2_XXS`, and `AD-IQ1_M` ([#429](https://github.com/steveseguin/b70-optimization-lab/issues/429)).

### Earlier release measurements

**Arcane v2.0-universal · Lossless · single-user decode in tokens/s**

The [release sweep](docs/release-notes/arcane-v2.0-sweep-receipts.json) measures
how fast one user receives generated tokens after prompt processing. Each cell
averages three fixed prompts (code, math and prose), with a fresh process per
prompt, a 256-token output cap and temperature 0. Inputs used **48–113 tokens**
of the 8,192-token window. A dash marks an unmeasured configuration.

| Model | Weights | Draft method | 1× B70 | 2× B70 | 4× B70 | 6× B70 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | XeBit4 | DFlash-2 | **313.1** | **414.0** | **473.1** | — |
| Qwen4-35B-A3B | UD-Q4_K_XL | DFlash-2 | 250.7 | 327.2 | — | — |
| Qwen4-35B-A3B | GSQ-RCO-IQ3_S | DFlash-2 | 217.7 | 289.6 | — | — |
| Inkling-2-Mini | UD-IQ4_XS | DFlash-2 | 162.8 | 213.4 | 252.7 | — |
| Qwen3.8-27B | Q4_K_M | MTP | 53.9 | 85.0 | — | — |
| Gemma-4 26B-A4B | UD-Q8_K_XL | MTP | 122.4 | 150.3 | — | — |
| Ternary-Bonsai-2.5-27B | PTQ1_0 | MTP | 83.4 | — | — | — |
| DeepSeek-V4.1-Flash-1017 | UD-IQ2_XXS | DSpark | — | — | — | 42.5 |

Prompt choice matters. The one-card XeBit4 mean of **313.1** spans **207.63 to
376.38 tokens/s** across those three prompts. The sweep skipped four-card
Qwen4 BF16 because the checkpoint was unavailable on the fast model disk. See the [benchmark script](scripts/bench_arcane_v16_chart_sweep.py)
for the exact drafts and flags.

![Qwen4-35B-A3B with DFlash-2. Blue shows Lossless decode, orange and green show the two lossy modes.](docs/assets/arcane-v2.0-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png)

[Per-prompt measurements](docs/release-notes/arcane-v2.0-sweep-receipts.json) · [previous v2.0 sweep notes](docs/release-notes/arcane-v2.0-universal.md) · [previous v2.1 notes](docs/release-notes/arcane-v2.1-universal.md) · [v2.3 release notes](docs/release-notes/arcane-v2.3-universal.md) · [Lab scoreboard](results/scoreboard.md)

<details>
<summary>Compare the two lossy modes on the same prompts</summary>

Each cell shows **Balanced / Speed** decode tokens/s. The sweep measured Speed only for Qwen4. DeepSeek-V4.1-Flash keeps FP16 KV in Balanced while enabling XMX DPAS expert kernels. Two IQ3_S math responses in Speed mode ended cleanly at EOS (250 tokens on one card and 239 on two).

| Model and weights | 1× B70 | 2× B70 | 4× B70 | 6× B70 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 XeBit4 | 328.6 / 367.8 | 450.3 / 492.1 | 533.0 / 574.0 | — |
| Qwen4 UD-Q4_K_XL | 277.9 / 301.7 | 377.0 / 437.8 | — | — |
| Qwen4 GSQ-RCO-IQ3_S | 331.0 / 343.8 | 373.6 / 398.5 | — | — |
| Inkling-2-Mini UD-IQ4_XS | 178.7 / — | 237.1 / — | 271.6 / — | — |
| Qwen3.8-27B Q4_K_M | 67.3 / — | 100.3 / — | — | — |
| Gemma-4 26B-A4B UD-Q8_K_XL | 122.1 / — | 144.3 / — | — | — |
| Ternary-Bonsai-2.5-27B PTQ1_0 | 82.4 / — | — | — | — |
| DeepSeek-V4.1-Flash-1017 UD-IQ2_XXS | — | — | — | 69.5 / — |

![v2.0 Lossless and Balanced rates for Inkling, Qwen3.8, Gemma-4, Bonsai and DeepSeek-V4.1 on the tested card counts](docs/assets/arcane-v2.0-b70-qwen4-chart-flagship-multi-model-stack.png)

</details>

<details>
<summary>Explore filled context and image inputs in separate development tests</summary>

**Long prompts.** The [Wave 17E journal entry](notes/2026-12-06-master-tracker-and-north-star.md),
[Wave 17E 128K receipts](docs/release-notes/arcane-v1.7e-128k-mla338-win344-receipts.json), and
[Wave 17Q Inkling receipts](docs/release-notes/arcane-v1.7q-inkling2-128k-full-attn-363-receipts.json)
record separate cold tests with up to 128,000 real input tokens and a 192-token
output cap. The release JSON above covers the short prompts and excludes filled-context runs.

![Decode tests at four filled context lengths, grouped by quality mode](docs/assets/arcane-v2.0-b70-long-context-128k-chart.png)

**Vision.** The [image and OCR runs](docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json)
measure a different workload. The [chart guide](docs/README.md#arcane-charts-and-receipts)
explains the cached follow-up, replica tests and earlier measurements.

![Image encoding and multimodal responses with separate replica and cached helper rows](docs/assets/arcane-v2.0-b70-vision-multimodal-chart.png)

</details>

## Supported architectures

The [current engine](arcane/README.md#supported-models) recognizes **20 GGUF architecture keys**. Several models share a key. Only `qwen4exp` also loads a **safetensors** target directory. Weights are examples, and available features depend on the checkpoint.

| Model family | GGUF architecture keys | Weights | Drafting and native media |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4exp` | UD-Q4_K_XL, GSQ-RCO-IQ3_S, or XeBit4 / BF16 safetensors | Block 40 with optional 1207 MTP weights, or DFlash-2 (DBlaze-FT / RadixArk) + DDTree. Images and video. |
| Inkling-2-Mini | `inkling2`, `inkling2_loop` | UD-IQ4_XS, IQ2_S, mixed NVFP4 experts | DFlash-2 and images on one slot. |
| Qwen3.5 / 3.6 / 3.8, Ornith-1.5 | `qwen35`, `qwen35moe` | Q4_K_M, Q8_0 | Embedded `nextn` or external MTP. Images and video with a compatible projector. |
| Ternary-Bonsai-2.5-27B | `qwen35` | Prism PTQ1_0 and PQ2_0 | Embedded MTP on one card. |
| Gemma-4 26B-A4B, 12B, E4B | `gemma4` | Mixed GGUF including UD-Q8_K_XL | Matching assistant MTP. 12B supports images. |
| GLM-4.7-Flash, DeepSeek-Coder-V2-Lite | `glm4moelite`, `deepseek2` | UD-Q4_K_XL, Q4_K_M | [Absorbed-latent FlashMLA](arcane/include/kernels/attention/xe2_mla_attn.hpp) and PromptLookup (`1×` B70). |
| [DeepSeek-V4.1-Flash-1214](results/2026-12-19-glimmer-deepseek.md#deepseek-v41-flash-1214) | `deepseek41` | 21-format GGUF ladder (`UD-IQ1_S..UD-Q3_K_XL`, `GSQ-RCO-IQ2_XXS`, `AD-IQ1_M`) + 7-format NVMe Engram (`MXFP8` `--ple`, `Q8_0`, `IQ4_NL`, `Q4_K`, `Q5_K`) | `1×..8×` B70 3-tier offload (VRAM / host RAM / `O_DIRECT` NVMe), `30/30` L0 P2P, `DSpark` (`Q8_0`/`MRE-IQ2_XXS`/`BF16`) + `DDTree`, `--lookup 1..5`, `mmproj-BF16` vision. |
| [Muse Glimmer 1.5 30B](notes/2026-12-19-muse-glimmer-15-tp.md) (source build) | `muse-glimmer` | INT4 Q4_K | Text on one, two or four B70s. Image input with a matching projector on one slot. Optional prompt lookup or a local [DFlash-2 companion](notes/2026-12-19-muse-glimmer-15-dflash.md). |
| [NemoChonk-Nano-95B-A7B Preview](results/nemochonk-1x-wave4.md) (source build) | `nemochonk` | UD-Q4_K_XL with host RAM for experts | One B70, one slot and FP16 KV. Optional block 40 MTP. |
| LFM3, LFM2 / 2.5, LFM2-VL | `lfm3`, `lfm2`, `lfm2moe` | NVFP4, Q8_0, Q2_K | PromptLookup. LFM2-VL supports images. |
| Llama, Qwen2, Qwen3, Qwen3 MoE, Phi3, MiniCPM5 | `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5` | Dense and MoE GGUF, including Q4_K_M | PromptLookup on one slot. |

**Quantization.** The [tensor format table](arcane/README.md#weight-formats) lists standard blocks, K-quants (`Q2_K` through `Q6_K`), I-quants (`IQ1` through `IQ4`), NVFP4, Prism and XeBit4. A filename such as `Q4_K_M` describes a mix of tensor formats.

**Drafting.** [PromptLookup, multi-token prediction (MTP) and DFlash-2](arcane/README.md#drafting) propose tokens from repeated text, a prediction head or a separate model. Choose one method. On eligible Qwen4 text requests DDTree lets the target check multiple DFlash-2 continuations at once.

<details>
<summary>Check individual features against development builds</summary>

These tests use their own prompts and builds. Read each receipt for the exact
workload before comparing it with another result.

| Feature | What the lab checked |
| --- | --- |
| Multi-card communication | [Qwen4 and Inkling](docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) compare peer transfers and exactness. [Qwen3.8 and Ornith](docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) compare push on and off. |
| Shared experts | [Qwen3.5 family](docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json) checks stacked experts. [Inkling](docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json) checks Lossless output across card counts. |
| Attention and drafting | [GLM-4.7-Flash](docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) compares FlashMLA with the reference. [Bonsai](docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) checks plain decoding against MTP. |
| Cache and worker state | [Mode switches and slot reuse](docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json) · [Qwen4 prefix restoration](docs/release-notes/arcane-v1.7a-7tu-gpumtp-k18-shortconv-receipts.json) |

[Experiment tracker](notes/2026-12-06-master-tracker-and-north-star.md) · [Evidence by feature](arcane/ARCHITECTURE.md#evidence-by-feature)

</details>

## Build and contribute

Start with [CPU-only tests](CONTRIBUTING.md#cpu-only-checks) on a machine with Python 3, Git and a C++20 compiler. For engine work, choose a build from the repository root with Intel oneAPI installed.

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build_dev.sh  # portable spir64 for quick iteration
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine  # B70 validation
```

The [eight translation units](arcane/ARCHITECTURE.md#dispatch-and-translation-units) let the B70 build reuse unchanged model code. Follow the [developer workflow](CONTRIBUTING.md#develop-arcane) to check kernels and [try your build with the CLI](arcane/README.md#use-your-build-with-b70).

## How Arcane uses Xe2

![The b70 CLI, HTTP APIs and worker pipe reach one ModelGraph engine and shared Xe2 kernels. Features include peer transfers, virtual KV memory, prefix snapshots and media.](docs/assets/arcane-architecture-overview.svg)

The [Python server](arcane/serve/universal_server.py) schedules requests and talks
to each worker over a [line-oriented pipe](arcane/ARCHITECTURE.md#worker-pipe-protocol).
Each worker loads one model. Its graph calls the same shared GPU kernels as
the other graphs.

| Feature | What happens |
| --- | --- |
| [Peer-to-peer transfers](arcane/include/runtime/tp_p2p_hc_fused.hpp) | On supported multi-card setups, Level Zero lets GPUs read peer memory over PCIe. Host staging is the fallback. |
| [Paged KV cache](arcane/include/runtime/xe2_vmm_kv.hpp) | The runtime reserves virtual addresses and maps physical pages as the sequence grows, with a 2 MiB minimum page size. A configured window alone tells you little about [memory at full context](https://github.com/steveseguin/b70-optimization-lab/issues/212). |
| [Host prefix cache](arcane/README.md#qwen4-prefix-reuse-over-http) | A worker can restore a matching prefix from host RAM. Count reused tokens separately from fresh prompt processing. |
| [Images](arcane/include/kernels/dpas/xe2_vit_ops.hpp), [video](docs/release-notes/arcane-v1.6q-video-receipts.json) and [speech](docs/release-notes/arcane-v1.6r-preproc-audio-receipts.json) | Compatible graphs encode images and ordered frame pairs. A speech helper turns audio into text for the model. |

## Find your way around

[Full directory map](DIRECTORY_MAP.md) · [Documentation index](docs/README.md) · [b70 commands](cli/README.md)

![Repository layout with the Arcane source tree expanded alongside the CLI, tools, documentation and lab records](docs/assets/arcane-repo-layout.svg)

| Goal | Start here |
| --- | --- |
| Run a model | [Arcane and B70 FAQ](docs/faq.md) · [Model packages](packages/README.md#model-packages) · [Reproduction guides](repro/README.md) |
| Build or extend Arcane | [Architecture](arcane/ARCHITECTURE.md) · [Build script](arcane/scripts/build.sh) · [Kernels](arcane/include/kernels/) · [CLI](cli/README.md) |
| Verify a result | [Results](results/README.md) · [Model effort index](docs/model-effort-index.md) · [Patches](patches/README.md) · [Documentation](docs/README.md) |
| Work on an experiment | [Current handoff](CURRENT.md) · [Working rules](AGENTS.md) · [Experiments](experiments/README.md) · [Optimization guide](docs/model-optimization-guide.md) |
| Suggest a model or technique | [Intake queue](model-intake/README.md) · [Ideas](suggestions/README.md) · [External B70, Arc and XPU repositories](suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory) |
| Use the data | [Package catalog JSON](packages/catalog.json) · [Guide classifications JSON](repro/guide-catalog.json) |

<details>
<summary>Earlier releases, result packets and other lab runtimes</summary>

- **Arcane** · [Earlier v1.6 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal) · [v1.5 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.5-universal) · [v1.2 chart](docs/assets/arcane-v1.2-b70-qwen4-chart.png) · [Earlier Xe engine](experiments/own-xpu-runtime/engine/)
- **Qwen4 LocalMaxxing** · [4× XeBit4](data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json) · [4× UD-Q4_K_XL](data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json)
- **Inkling-2-Mini** · [Quickstart](archive/own-xpu-runtime-legacy/inkling2/QUICKSTART.md) · [Recipe](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Scoreboard](archive/own-xpu-runtime-legacy/inkling2/SCOREBOARD.md) · [Negative results](archive/own-xpu-runtime-legacy/inkling2/DO-NOT-REPEAT.md)
- **Other text benchmarks** · [Qwen3.5 4B W4A16](repro/qwen35-4b-w4a16-b70/README.md) · [Qwen3.8 27B INT4](repro/qwen38-27b-autoround-int4-b70/README.md) · [Flash-Next startup](archive/own-xpu-runtime-legacy/research/aot-tp-2026-10-31/RESULT.md) · [Gemma 4 26B Q8](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md)
- **DeepSeek V4.1 Flash** · [Six-card run](archive/own-xpu-runtime-legacy/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) · [Server](https://github.com/steveseguin/deepseek-v4.1-flash-b70)
- **Video generation** · [LTX 2.5](repro/ltx25-continuation-stream-b70-145f-20261010/README.md) · [MiniMax-H3](repro/minimax-h3-pruned-bf16-tp2-b70-20261004/README.md)

</details>

## Community

Steve Seguin maintains this independent community lab. Reruns on other Intel GPUs, patches and failed experiments are welcome. Include the GPU count, model and quantization, runtime version, exact command and what you compared.

[How to contribute](CONTRIBUTING.md) · [Contributors and their work](community/README.md#runnable-contribution-index) · [Field reports](community/README.md#field-report-index) · [Community build photos](docs/community-results.md#build-photos)

<details>
<summary>Inside the lab’s four-card B70 host</summary>

<img width="460" alt="Four Intel Arc Pro B70 cards installed in the lab host" src="https://github.com/user-attachments/assets/e6ce5633-17ff-4a73-924d-31dcbc913ede" />

</details>

[License](LICENSE) · [Experimental use](DISCLAIMER.md)
