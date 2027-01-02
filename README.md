# Arcane for Intel Arc Pro B70

**Arcane** runs local AI models on Intel Arc Pro B70 graphics cards: chat, images and
video with sound, on one card or several. The [b70 command](cli/README.md) downloads a model, chats in a
terminal and serves an API that works with OpenAI, Ollama and Anthropic apps.

This repository also holds the source code, the tests and the results behind each release.
The newest release is **<!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END -->**.

| I want to… | Start here |
| --- | --- |
| See if my model runs | [Supported models](#supported-models) · [Should work, not tested yet](#should-work-not-tested-yet) |
| Try a model | [Quickstart](#60-second-quickstart) · [Command guide](cli/README.md) · [FAQ](docs/faq.md) |
| Make a video | [Video with sound](#video-with-sound) |
| Check my hardware | [Intel GPU support](docs/intel-gpu-support-matrix.md) · [Windows plan](docs/windows-port-and-validation-plan.md) · [Several GPUs](cli/README.md#multiple-gpus) |
| Connect an app | [API examples](#try-the-apis) · [Open WebUI](#connect-open-webui) · [Images, video and audio](#multimodal-inputs) · [JSON replies](docs/faq.md#constrained-json) |
| Compare speeds | [Benchmarks](#intel-arc-pro-b70-benchmarks) · [Quality modes](#choose-a-quality-mode) |
| Work on the engine | [Directory map](DIRECTORY_MAP.md) · [How it works](#how-arcane-uses-xe2) · [Build](arcane/README.md#from-this-checkout) · [Contribute](CONTRIBUTING.md) |

## Supported models

Newest first. We ran every setup in this table on real B70 cards.

| Model | Good for | Tested weights and B70 cards | Extras | Tuning | Details |
| --- | --- | --- | --- | --- | --- |
| **MiniMax-H3** | Video + stereo sound | BF16 (pruned) with an INT8 text encoder: **2 or 6 cards** | Two clips at a time per pair of cards | Deep | [Results](results/minimax-h3-duet-wave62.md) |
| **LTX 2.5 22B** | Video + stereo sound | BF16 distilled: **4 or 6 cards** | Sound and picture in one run | Deep | [Results](results/ltx25-speed-wave58c.md) |
| **[MiniCPM-o 5.5](https://neural.download/minicpm-o.html)** | Chat, images, live video, audio in, speech out | Q4_K_M: **1 card** | Needs v2.10. Live video and faster speech need v2.11. Audio and speech use the `bin/arcane` engine, not `b70`, for now | Deep | [Results](results/minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.md) |
| **NemoChonk Nano 95B-A7B Preview** | Chat | UD-Q4_K_XL: **1 card**, or **2 or 4 cards** with a source build | MTP draft. Uses the `bin/arcane` engine, not `b70`. One card also needs about 45 GiB of system RAM | Tuned | [Results](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/nemochonk-2x-4x-vram-ep-steve-b70s.md) |
| **Muse Glimmer 1.5 30B** | Chat, images | INT4 Q4_K: **1, 2 or 4 cards**<br>UD-Q4_K_XL, UD-Q5_K_XL, GSQ-RCO-IQ3_XXS: **1 card** | DFlash-2 draft. Also tested as six one-card copies | Deep | [Results](results/muse-glimmer-1x-3quant-scorecard.md) |
| **DeepSeek V4.1 Flash 1214 748B** | Chat, code | UD-IQ2_XXS: **1 to 6 cards**<br>UD-Q3_K_XL: **4 or 6 cards**<br>GSQ-RCO-IQ2_XXS: **6 cards** | DSpark draft. On fewer than six cards, the Lossless draft is [on hold](results/2026-12-19-glimmer-deepseek.md#checks): add `--no-drafter` | Deep | [Results](results/deepseek41-wave33.md) |
| **Qwen4 35B-A3B** | Chat, images, video input | XeBit4, UD-Q4_K_XL, GSQ-RCO-IQ3_S: **1, 2 or 4 cards**<br>BF16: **4 cards** | DFlash-2 or MTP draft. Also tested as six one-card copies | Deep | [Results](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| **Inkling-2-Mini** | Chat, images | UD-IQ4_XS with NVFP4 experts: **1, 2 or 4 cards**<br>GSQ-RCO-IQ2_S: **1 card** | DFlash-2 draft. Also tested as six one-card copies | Deep | [Results](results/code-swarm-wave26b.md) |
| **LFM2.5 24B-A2B and 2.6B** | Chat | Q8_0: **1 card** | Prompt lookup. The 24B-A2B can also use a DSpark draft in the `bin/arcane` engine (v2.8 or newer) | Tuned | [Results](results/lfm25-1x-wave2.md) · [Draft](results/lfm25-dspark-wave67.md) |
| **LFM3 1.7B** | Small chat model | NVFP4: **1 card** | Prompt lookup | Tuned | [Results](#speeds-for-every-model) |
| **LFM2-VL 1.6B** | Images, reading text in screenshots | Q8_0: **1 card** | Can act as an image helper for a text model | Tuned | [Results](#speeds-for-every-model) |
| **Gemma 4 26B-A4B** | Chat | UD-Q8_K_XL: **1 or 2 cards**<br>UD-Q4_K_XL, Q4_K_M: **1 card**, with a [new source build](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/gemma4-3bugs-q51-wide4-bos-steve-b70s.md) | MTP draft. With v2.11, use two cards for long prompts | Tuned | [Results](#speeds-for-every-model) |
| **Gemma 4 12B** | Chat, images | Q8_0: **1 card** | Bring your own GGUF file | Tuned | [Results](docs/release-notes/arcane-v1.6-universal.md) |
| **Qwen3.8 27B** | Chat, images, video input | Q4_K_M: **1, 2 or 4 cards**<br>Q8_0: **1 or 2 cards** | MTP draft | Tuned | [Results](#speeds-for-every-model) |
| **GLM-4.7-Flash 30B-A3B** | Chat, code | UD-Q4_K_XL: **1, 2 or 4 cards** | Prompt lookup | Tuned | [Results](#speeds-for-every-model) |
| **Ornith 1.5 35B-A3B** | Chat, images | Q4_K_M: **1, 2 or 4 cards** | MTP draft | Tuned | [Command](https://neural.download/downloads.html?model=ornith&cards=1#configurator) |
| **Ternary-Bonsai 2.5 27B** | Chat, from a 5.8 GiB file | PTQ1_0: **1 card** | MTP draft | Tuned | [Command](https://neural.download/downloads.html?model=bonsai&cards=1#configurator) |
| **MiniCPM5 2B** | Small chat model | Q4_K_M: **1, 2 or 4 cards** | Up to 16 chats in one batch tested | Runs | [Results](#speeds-for-every-model) |

A **draft** is a small helper that guesses the next words to speed up replies. **Tuning:** *Deep* models get the
most speed work, *Tuned* ones have some GPU code of their own, and *Runs* means shared code only.

**Also runs:** Ornith 1.5 9B, Qwen3.5 4B and 9B, DeepSeek-Coder-V2-Lite, Nemotron 3.5 Bolt E4B, Qwen2.5-Coder 0.5B and SmolLM2 135M.
The newest source also runs [Ajax-9B](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/ajax9b-gguf-lora-steve-b70s.md) (Q4_K_M, chat and images, one card) and can add a LoRA file to
Qwen3.5-family models with `--lora`. We have tried one LoRA, on Ajax-9B.

### Should work, not tested yet

The engine accepts these, but we have no results yet. Please [tell us](CONTRIBUTING.md#before-opening-an-issue-discussion-or-pull-request) how they go.

- **MiniMax-H3** on four cards
- **DeepSeek V4.1 Flash 1214** in UD-IQ1_S, UD-IQ1_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q4_K_XL, UD-Q8_K_XL, Q8_0, BF16 and AD-IQ1_M
- **Gemma 4 26B-A4B** on four cards, and Google's own **Gemma 4 E4B** files
- **Qwen3.8 27B** UD-IQ4_XS, **LFM2.5 24B-A2B** and **8B-A1B** Q4_K_M, **LFM3 1.7B** Q8_0, **MiniCPM5 2B** Q8_0
- Other **Llama, Qwen2, Qwen3, Qwen3 MoE and Phi-3** GGUF files
- **Arc Pro B60 and B50** cards, which we have only simulated

<a id="supported-architectures"></a>

<details>
<summary>Check a file you already have: model families and weight formats</summary>

Run `b70 inspect /path/to/model` to see what the engine makes of a local file. The
[current source](arcane/README.md#supported-models) reads **20 GGUF model families**:

`qwen4exp`, `inkling2`, `inkling2_loop`, `qwen35`, `qwen35moe`, `gemma4`, `glm4moelite`, `deepseek2`,
`deepseek41`, `muse-glimmer`, `nemochonk`, `lfm3`, `lfm2`, `lfm2moe`, `llama`, `qwen2`, `qwen3`,
`qwen3moe`, `phi3` and `minicpm5`.

Only `qwen4exp` also loads a safetensors folder (XeBit4 or BF16). The
[weight format table](arcane/README.md#weight-formats) lists the rest: `Q2_K` to `Q6_K`, `Q8_0`,
`IQ1` to `IQ4`, NVFP4, Prism and XeBit4. A name such as `Q4_K_M` describes a mix of formats.

[Drafting](arcane/README.md#drafting) speeds up replies. A small helper guesses the next words and the
main model checks them. The helpers are prompt lookup, MTP, DFlash-2 and DSpark. Use one at a time.

Other models in this lab run on vLLM, llama.cpp or ComfyUI instead of Arcane. Browse them in the
[model library](https://neural.download/models/#families).

</details>

## 60-second quickstart

You need one B70, Ubuntu 24.04 on x86-64, an Intel GPU driver with Level Zero,
Python 3 and curl. The [prebuilt <!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END --> bundle](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.11-universal)
includes the Intel runtime libraries. The first download takes longer.

**1. Install the command and check the machine.** If you already have a checkout, use
`bash scripts/install-b70.sh` in place of the first line.

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 list
```

**2. Get one answer from a small model.** Qwen3.5 4B is about 3.5 GB and can also look at pictures.

```bash
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."
```

For a newer and smaller text-only model, use `lfm3-1.7b` and leave out `--vision`.
For a back-and-forth chat, leave out `--prompt` and type `/exit` when done.

**3. Move up to a bigger model and open the dashboard.** Inkling-2-Mini fits on one card.

```bash
b70 pull inkling-2-mini
b70 serve inkling-2-mini --port 8001
```

Open **[the dashboard](http://127.0.0.1:8001/ui)** and check [server health](http://127.0.0.1:8001/health).
In a second terminal, `b70 ui` prints the address and `b70 top` shows each card. Press
**Ctrl+C** in the server terminal to stop.

Other good picks are `qwen4-35b-a3b` and `muse-glimmer-1.5-30b`. To use weights you already have, pass a
GGUF file, or a Qwen4 XeBit4 or BF16 folder, in place of the [model name](cli/b70_cli/catalog.py).

### Try the APIs

OpenAI, Ollama and Anthropic requests all work on the same port.

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'

# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat \
  --json '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hello."}],"stream":false}'

# Anthropic Messages
curl -fsS http://127.0.0.1:8001/v1/messages \
  --json '{"model":"inkling-2-mini","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

See also [JSON replies](docs/faq.md#constrained-json) and [speech](arcane/README.md#audio-on-the-main-port).

### Connect Open WebUI

These URLs assume both programs share the host network.

| Connection | Base URL | Client settings |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8001/v1` | Select the ID from `GET /v1/models`. Choose **Native** function calling on tool-capable models. |
| Ollama | `http://127.0.0.1:8001` | Discover models with `GET /api/tags` and `POST /api/show`. Chat streams by default. |
| Speech to text | `http://127.0.0.1:8001/v1` | Choose OpenAI transcription with an [audio helper](arcane/README.md#audio-on-the-main-port) on the current server. |

OpenAI chat accepts `tools` and `tool_choice`. The client executes calls streamed as `delta.tool_calls`. Check `tool_dialect` at `/health`.
Codex needs `/v1/responses`, which is on `main` but not in v2.11. So are the calls that llama.cpp apps use, `/props`, `/slots`, `/tokenize` and `/apply-template`. [What works with coding agents](https://neural.download/downloads.html#coding-agents)

### Multimodal inputs

<details>
<summary>How to send images, video clips and audio</summary>

| Input | How to enable it | What reaches the model |
| --- | --- | --- |
| Images | Keep the matching `mmproj-*.gguf` beside the GGUF weights. For a compatible model with one slot, the CLI attaches it automatically. Use `--no-vision` to disable it. | Native image embeddings, or OCR and descriptions via a [vision helper](arcane/README.md#images-and-video) on a text model. |
| Video input | Install FFmpeg and send `video_url`. Check `native_video` at `/health`. | Qwen4 and Qwen3.5-family video workers encode ordered frame pairs. Other vision paths get labeled stills. |
| Audio | Start the current server with `--audio-helper asr`. Send `input_audio` in chat or upload a file to `POST /v1/audio/transcriptions`. | A speech helper supplies text. Add `--video-audio` to include the soundtrack of a clip. |

</details>

[Media formats and request bodies](arcane/README.md#http-and-multimodal-inputs) · [Troubleshooting](arcane/README.md#troubleshooting) · [Downloads](https://neural.download/downloads.html) · [Model guides](https://neural.download/guides.html)

### Video with sound

The <!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END --> bundle includes two video makers: **MiniMax-H3** (two or more cards, in pairs) and **LTX 2.5**
(four or six cards). They are for advanced users today, because they take a file of prompt
**token numbers** instead of plain text. You also need to download the model files yourself.

```bash
b70 video --model minimax-h3 --model-dir /models/minimax-h3 --tokens-file prompt.tokens --out clip
b70 video --model ltx-2.5 --model-dir /models/ltx-2.5 --tokens-file prompt.tokens --out clip --devices 0,1,2,3
```

Add `--dry-run` to see the full command without running it. With six cards, `--duet` makes two MiniMax-H3
clips at a time on each pair. `--vae-bf16` speeds up the last step with a tiny loss in picture accuracy.
[Release notes](docs/release-notes/arcane-v2.11-universal.md) · [Video speeds](#video)

## Choose a quality mode

Use `--quality` with `b70 run` or `b70 serve`.

| Mode | KV cache | What you get |
| --- | --- | --- |
| **Lossless** · `--quality lossless` | Full 16-bit | The default. The same words your weights would give without our shortcuts. |
| **Balanced** · `--quality balanced` | Usually 8-bit | Faster, but answers can change. Glimmer 1.5, DeepSeek 1214 and Inkling keep 16-bit KV. |
| **Speed** · `--quality speed` | As in Balanced | The fastest and least exact. Qwen4 and DeepSeek 1214 can skip some experts. Glimmer uses Balanced instead. |

Use `--strict-quality` to reject a fallback. Check `mode` and `kv` at `/health` for the effective settings.

## Intel Arc Pro B70 benchmarks

Speeds are in tokens per second. **Prefill** is how fast a model reads your prompt, and **decode** is how fast it writes.
Each group used its own prompts and builds, so compare numbers within a group only.

### Video

MiniMax-H3 was measured on December 28, and LTX 2.5 on v2.8.

| Model | Cards | Weights | What it made | Time |
| --- | ---: | --- | --- | ---: |
| [MiniMax-H3](results/minimax-h3-duet-wave62.md) | 6 | Pruned BF16, INT8 text encoder | 960×544, 124 frames, stereo sound, 50 steps | **170.87 s per clip**, six clips at once |
| [LTX 2.5](results/ikc-phase0c-wave71.md) | 4 | BF16, distilled | 256×256, 145 frames, stereo sound | **5.03 s**. ComfyUI took 5.24 s on the same cards |

The optional `--vae-bf16` decoder for MiniMax-H3 ran that step 2.55 times as fast on two cards. Its picture
is not identical (66.14 dB PSNR). [How we checked](results/wave63-minimax-vae-bf16-dblaze-v4.md)

### [Prefill and decode speeds](https://neural.download/#recent-benchmarks)

Source builds, December 2026, one chat at a time. The [website](https://neural.download/#recent-benchmarks) shows these as
charts, and a table further down has [every model](#speeds-for-every-model).

**Muse Glimmer 1.5 30B on one B70.** Weights: UD-Q5_K_XL (20.3 GiB). Draft: DFlash-2 Q4_K_M. [Test details](results/muse-glimmer-1x-3quant-scorecard.md)

| Test | Lossless | Balanced |
| --- | ---: | ---: |
| Prefill, 8K prompt | 784.3 | 1,953.6* |
| Prefill, 262K prompt | 469.5 | 962.0* |
| Decode with draft, 12 short prompts | 55.5 | 128.6 |
| Decode without draft, 8K prompt | 23.8 | 24.7* |
| Decode without draft, 262K prompt | 12.1 | 19.0* |

\* Uses 8-bit memory (Q8_0 KV) with extra engine settings, listed in the test. The other numbers use full 16-bit KV. The smaller UD-Q4_K_XL weights decode faster with the
draft: 63.5 Lossless and 168.1 Balanced.

**Several Muse chats on one card.** `--slots 16` runs up to [16 chats at once](results/muse-glimmer-1x-wave-p1a.md) with v2.9 or newer, and v2.8 stops at eight. These speeds are for all of them together,
with 16-bit KV and no draft. The report doesn't give the prompt length. [Test details](results/muse-glimmer-1x-wave2an.md)

| Decode, 8 chats together | Lossless | Balanced |
| --- | ---: | ---: |
| UD-Q5_K_XL | 112.9 | 195.2 |
| UD-Q4_K_XL | 107.9 | 273.6 |

Each copy of the model needs its own card. Drafts, prompt lookup and images don't work in this mode, and `b70` always picks the
most likely word.

**Many coding requests at once.** One copy of the model per card, 16 short tasks for each, Balanced mode. Finished answers in tokens/s,
prompt reading included, on a source build from just before v2.11. [More settings](https://neural.download/downloads.html#many-chats)

| Model | 1 card | 2 cards | 4 cards | 6 cards | Test |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen4 35B-A3B XeBit4 + DBlaze-V4 | 881 | 1,691 | 3,056 | 5,193 | [Dec 31](results/qwen4-35b-a3b-xebit4-1x-2x-4x-6x-scaling-turind8.md) |
| Inkling-2-Mini UD-IQ4_XS + DFlash-2 | 402 | 772 | 1,479 | 2,183 | [Dec 31](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/inkling-2-mini-1x-2x-4x-6x-scaling-turind8.md) |
| Muse Glimmer 1.5 INT4 Q4_K, no draft | 203 | 382 | 764 | 1,195 | [Dec 31](results/muse-glimmer-15-int4-1x-2x-4x-6x-scaling-turind8.md) |

Prompts of about 1.4K tokens are slower: Muse finished [126 on one card](results/muse-dp-multislot-scaling-turind8.md) and [714 on six](results/muse-dp-48burst-unstaggered-turind8.md).

**DeepSeek V4.1 Flash 1214 on six B70s.** Weights: UD-IQ2_XXS (about 2-bit) with MXFP8 Engram. Draft: DSpark Q8_0, up to
five tokens at a time. Full 16-bit KV in both modes. Prefill and decode are from separate builds: [prefill](results/deepseek41-wave49.md), [decode](results/deepseek41-wave33.md)

| Test | Lossless | Balanced |
| --- | ---: | ---: |
| Prefill, 2K prompt | 476.9 | 2,580.5 |
| Prefill, 8K prompt | 645.8 | 3,485.0 |
| Decode with draft, code | 62.9 | 93.1 |
| Decode with draft, math | 89.6 | 141.2 |
| Decode with draft, prose | 56.3 | 87.0 |

In Lossless mode, the first token of a 2K prompt took 4.29 seconds.

**DeepSeek with long prompts.** Same weights and draft, Balanced mode, 4-bit KV, on a source build from just before v2.11. One prompt per size, with short
replies that were the same without the draft. Speed depends on the text: other 64K tests ran at 74.4 on six cards and 46 to 58 on four.

| Prompt | Cards | Prefill | Decode, no draft | Decode, DSpark |
| ---: | ---: | ---: | ---: | ---: |
| 64K | 6 | 3,509 | 34.9 | 124.4 |
| 126K | 6 | 3,432 | 33.0 | 117.7 |
| 252K | 6 | 3,189 | 29.7 | 94.4 |
| 504K | 6 | 2,784 | 25.4 | 62.8 |
| 1M | 6 | 2,234 | 19.6 | 50.7 |
| 64K | 4 | 1,963 | 31.0 | 76.8 |
| 126K | 4 | 1,982 | 27.5 | 71.6 |
| 252K | 4 | 1,903 | 25.3 | 69.1 |

In a long chat on six cards, the next question starts in under a second: 0.48 to 0.88 seconds at 503K tokens, where the first read took 181.
It also worked at 999K tokens, with [two settings raised](results/waveec-dsv41-1m-coding-agent-turind8.md).
Tests: [64K to 252K](results/deepseek41-ep6-fp4-dspark-sustained-252k-turind8.md), [504K, 1M and four cards](results/deepseek41-fp4-dspark-504k-1m-and-ep4-turind8.md),
[four cards at 64K and 252K](results/minicpmo-wavedv-realtime-and-ep4-252k-turind8.md), [long chat](results/waveee-ws-video-and-504k-agent-turind8.md)

The [12-task test](#glimmer-15-and-deepseek-flash-1214) below also shows speeds without the draft.

**Also in v2.8 and newer**

- **Muse Glimmer 1.5, very long prompts:** with UD-Q4_K_XL and 4-bit KV in Balanced mode, it read a 262K-token prompt at
  [909.4 tokens/s](results/muse-glimmer-1x-wave2au.md). This is an engine setting that `b70` does not have yet.
- **LFM2.5 24B-A2B:** with a DSpark draft it wrote [165.5 tokens/s](results/lfm25-dspark-wave67.md) on 2K prompts, against
  143.9 without. On a 16K prompt the draft was slower, 59.4 against 88.7. The draft works in `bin/arcane` with
  `B70_LFM3_DSPARK_PMIN=0.35` (156.3 without that setting), not in `b70` yet. Its license is for personal research only.

### Glimmer 1.5 and DeepSeek Flash 1214 on 12 tasks

<a id="glimmer-15-and-deepseek-flash-1214"></a>

**Source build · <!-- ARCANE_LIVE_DATA:START /native/date_utc -->2026-12-20<!-- ARCANE_LIVE_DATA:END --> UTC.** One chat at a time on 32 GiB B70s in Lossless mode. We ran the same
[12 tasks (JSON)](repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json) with the main model alone, then with a draft helper.

<details>
<summary>Show the results</summary>

<!-- ARCANE_LIVE_DATA:START native -->
| Model and weights | B70s | Read 512 | First token | Target only | 1st 100 | Full reply | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_1_suite.json) | 1 | [488.1](data/2026-12-20-glimmer-lossless/muse_1_quality.json) | 1,049 ms | 31.54 | 63.19 | 48.51 | +100.4% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_2_suite.json) | 2 | [719.0](data/2026-12-20-glimmer-lossless/muse_2_quality.json) | 712 ms | 48.45 | 100.28 | 76.89 | +107.0% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_4_suite.json) | 4 | [901.7](data/2026-12-20-glimmer-lossless/muse_4_quality.json) | 568 ms | 66.36 | 131.92 | 101.94 | +98.8% |
| [DeepSeek V4.1 Flash 1214 · UD-IQ2_XXS](data/2026-12-19-arcane-lossless/iq2_6_suite.json) | 6 | [234.9](data/2026-12-19-arcane-lossless/iq2_6_quality.json) | 2,180 ms | 32.26 | 48.55 | 45.91 | +50.5% |
<!-- ARCANE_LIVE_DATA:END -->

Rates are in tokens/s. **Read 512** and **First token** use a separate 512-token prompt. **1st 100** covers the first 100
tokens of a reply and **Full reply** covers all of it. Thinking and control tokens count. Loading the model does not.

</details>

<details>
<summary>Settings and limits for this test</summary>

Greedy decoding, FP16 KV, no prompt reuse. Glimmer used low reasoning effort and DFlash-2 at depth 3. DeepSeek used chat mode without thinking, DSpark at depth 5 and MXFP8 Engram. Glimmer was measured again on 20 December on a faster engine, with every output token, stop and draft count identical to the 19 December run. The DeepSeek row is from 19 December. **1st 100** is the median of six task-class medians averaged across two runs. The timer excludes model loading, tokenization and HTTP. Lossless results for DeepSeek layouts that stream experts from system RAM or NVMe are [held](results/2026-12-19-glimmer-deepseek.md#checks) while a fault is investigated.

</details>

[Commands and full results](results/2026-12-19-glimmer-deepseek.md) · [What made it faster](results/2026-12-19-glimmer-deepseek.md#what-the-optimizations-changed) · [Build from source](arcane/README.md#from-this-checkout)

<a id="code-swarm-charts"></a>

### Six cards, many requests at once

Total writing speed for everyone sharing a six-card server. These tests differ in prompts and
settings, so they do not show which model is faster.

| Model and layout | Requests at once | Lossless | Balanced (lossy) | Test |
| --- | ---: | ---: | ---: | --- |
| Qwen4 XeBit4, six one-card copies, shared 2K prompt | 192 | — | **4,015.1** | [Report](results/code-swarm-wave25s.md) |
| Qwen4 XeBit4, six copies, shared 2K prompt, DFlash-2 | 48 | **1,203.9** | — | [Report](results/code-swarm-wave25h.md) |
| Qwen4 XeBit4, six copies, every prompt different, DFlash-2 | 48 | — | **1,879.6** | [Report](results/qwen4-wave42.md) |
| Qwen4 UD-Q4_K_XL, six copies, every prompt different, DFlash-2 | 48 | — | **1,752.7** | [Report](results/qwen4-wave42.md) |
| DeepSeek V4.1 Flash 1214 UD-IQ2_XXS, one copy, compressed 4-bit memory | 128 | — | **1,205 to 1,248.6** | [Report](results/deepseek41-wave38.md) |

### DeepSeek V4.1 Flash 1214 on one to six cards

With fewer than six cards, part of this 748B model sits in system RAM and on an NVMe drive, so it slows down. These are
UD-IQ2_XXS writing speeds for one user, after a warm-up. A [first run on four cards (JSON)](docs/release-notes/arcane-v2.3k-deepseek41-1214-prob64-ddtree-receipts.json) wrote 30.0 tokens/s.

| B70 cards | 6 | 5 | 4 | 3 | 2 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lossless, tokens/s | 67.8 | 59.0 | 54.2 | 21.9 | 9.25 | 3.91 (code only) |
| Balanced (lossy), tokens/s | 107.5 | 83.2 | 66.4 | 23.8 | 9.36 | — |

[Two, four and six cards (JSON)](docs/release-notes/arcane-v2.2v-deepseek41-offload-velocity-receipts.json) ·
[One, three and five cards (JSON)](docs/release-notes/arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) ·
[UD-Q3_K_XL on four and six cards (JSON)](docs/release-notes/arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json) ·
[GSQ-RCO-IQ2_XXS on six cards (JSON)](docs/release-notes/arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json)

<details>
<summary>Longer windows and compressed memory on six cards</summary>

These v2.6 tests used Balanced mode, which is lossy. Each row read one prompt with no draft (`--spec 0`) and `--kv fp4`,
which shrinks the KV part of memory to 890 bytes per token, 3.60 times smaller. The model found the hidden
code each time. **The window was set to the size shown, but the prompts were shorter.**

| Window set | Prompt used | Reading | Writing | Free memory per card |
| --- | ---: | ---: | ---: | ---: |
| 256K | 65,584 tokens | 3,030.3 | 29.19 | 4.95 GiB |
| 512K | 32,816 tokens | 2,958.6 | 25.98 | 4.89 GiB |
| 1M | 16,432 tokens | 2,765.6 | 30.02 | 4.71 GiB |

A newer test on December 30 filled a 256K window with a real 252,000-token prompt on six cards. The model found all three hidden
codes, with 16-bit and with 4-bit KV, and read at about 3,505 and 3,380 tokens/s in Balanced mode. [Full-window test](results/deepseek41-wave31-fp4-668-turind8.md)

[v2.6 release notes](docs/release-notes/arcane-v2.6-universal.md) · [Six-card report](results/deepseek41-wave38.md)

</details>

<details>
<summary>Windows and integrated graphics</summary>

The [Windows 265K tests](arcane/tests/xe_lpg_265k/README.md) cover short text and memory checks for Qwen4, Gemma and Muse on
the graphics built into a Core Ultra 7 265K. They are experiments with a source build. In a
[long-prompt test](notes/windows-xe-lpg/2026-12-27-qwen4-32k.md), Qwen4 took nearly 18 minutes to read 32,760
tokens. It found the answer, but one of 29 CPU checks differed. The
[checkpoint explorer](https://mlbottleneck.com/checkpoints.html#desktop) compares saved Desktop measurements.

</details>

### Speeds for every model

<details>
<summary>Show the table: one chat, tokens per second</summary>

Where prefill has two numbers, they are Lossless / Balanced. Every row has its own prompts, so the rows do not rank the models.
Tests from before December 29 used source builds, and so did those from December 30. The LFM2.5 24B and Muse rows without a draft, and the four-card DeepSeek row, ran on builds from just before v2.11. A dash means not measured.

| Model | Weights and draft | B70 cards | Prefill | Lossless decode | Balanced decode (lossy) | Test |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen4 35B-A3B | XeBit4 + DFlash-2 | 1 | 12,543.2 Balanced (4K) | 267.3 | — | [Six prompts, Dec 28](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| Qwen4 35B-A3B | XeBit4 + DFlash-2 | 2 | — | 372.8 | — | Three short prompts, Dec 14 · [data (JSON)](docs/release-notes/arcane-v2.0b-gqa-splitk-minv-gemma4-mtp259-qwen4-373-tok405-receipts.json) |
| Qwen4 35B-A3B | XeBit4 + DFlash-2 | 4 | — | 428.8 | — | [Six prompts, Dec 28](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| Qwen4 35B-A3B | UD-Q4_K_XL + DFlash-2 | 1 | 12,034.7 Balanced (4K) | 224.2 | — | [Six prompts, Dec 28](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| Qwen4 35B-A3B | GSQ-RCO-IQ3_S + DFlash-2 | 1 | — | 219.9 | — | Three short prompts, Dec 14 · [data (JSON)](docs/release-notes/arcane-v2.0a-iq3s-moe-ssn426-receipts.json) |
| Qwen4 35B-A3B | GSQ-RCO-IQ3_S + DFlash-2 | 2 | — | 293.8 | — | Three short prompts, Dec 14 · [data (JSON)](docs/release-notes/arcane-v2.0a-iq3s-moe-ssn426-receipts.json) |
| Muse Glimmer 1.5 30B | UD-Q5_K_XL + DFlash-2 | 1 | 784.3 / 1,953.6\* (8K) | 55.5 | 128.6 | [12 prompts, Dec 27](results/muse-glimmer-1x-3quant-scorecard.md) |
| Muse Glimmer 1.5 30B | UD-Q4_K_XL + DFlash-2 | 1 | 734.5 / 1,775.5\* (8K) | 63.5 | 168.1 | [12 prompts, Dec 27](results/muse-glimmer-1x-3quant-scorecard.md) |
| Muse Glimmer 1.5 30B | GSQ-RCO-IQ3_XXS + DFlash-2 | 1 | 233.1 / 652.1\* (8K) | 64.5 | 141.9 | [12 prompts, Dec 27](results/muse-glimmer-1x-3quant-scorecard.md) |
| Muse Glimmer 1.5 30B | INT4 Q4_K + DFlash-2 | 1 | — | 64.0 | 96.6 (137.3 Speed) | [Four prompts, Dec 21](https://github.com/steveseguin/b70-optimization-lab/blob/4eb4c04265868897001059550d55691e0272e7ad/CURRENT.md#L1273-L1291) |
| Muse Glimmer 1.5 30B | INT4 Q4_K + DFlash-2 | 2 | — | 100.3 | 156.4 (212.5 Speed) | [Four prompts, Dec 21](https://github.com/steveseguin/b70-optimization-lab/blob/4eb4c04265868897001059550d55691e0272e7ad/CURRENT.md#L1273-L1291) |
| Muse Glimmer 1.5 30B | INT4 Q4_K + DFlash-2 | 4 | — | 129.3 | 200.0 (254.5 Speed) | [Four prompts, Dec 21](https://github.com/steveseguin/b70-optimization-lab/blob/4eb4c04265868897001059550d55691e0272e7ad/CURRENT.md#L1273-L1291) |
| Muse Glimmer 1.5 30B | INT4 Q4_K, no draft | 1 | 754 / 1,828 (8K) | 34.0 | 36.5 | [One 8K prompt, Dec 30](results/muse-593-realtask-tp1-tp2-tp4-turind8.md) |
| Muse Glimmer 1.5 30B | INT4 Q4_K, no draft | 2 | 1,147 / 2,629 (8K) | 55.4 | 57.7 | [One 8K prompt, Dec 30](results/muse-593-realtask-tp1-tp2-tp4-turind8.md) |
| Muse Glimmer 1.5 30B | INT4 Q4_K, no draft | 4 | 1,145 / 1,956 (8K) | 74.7 | 81.8 | [One 8K prompt, Dec 30](results/muse-593-realtask-tp1-tp2-tp4-turind8.md) |
| DeepSeek V4.1 Flash 1214 | UD-IQ2_XXS + DSpark | 6 | 645.8 / 3,485.0 (8K) | 69.0 | 103.4 | [Four prompts, Dec 26](results/deepseek41-wave33.md) |
| DeepSeek V4.1 Flash 1214 | UD-IQ2_XXS + DSpark | 4 | 332.5 / 1,453.1 (8K) | 47.6 | 68.4 | [Two prompts, Dec 30](results/deepseek41-ep4-dspark-multislot-turind8.md) |
| NemoChonk Nano 95B | UD-Q4_K_XL + MTP | 1 | 22 to 31 (short) | 56.0 | — | [Three short prompts, Dec 28](results/nemochonk-1x-wave7.md) |
| NemoChonk Nano 95B | UD-Q4_K_XL + MTP | 1 | 217.9 (1.1K) | 55.2 | — | [One 1.1K prompt, Dec 30](results/nemochonk-1x-wave10.md) |
| NemoChonk Nano 95B | UD-Q4_K_XL + MTP | 1 | 234.4 (517 tokens) | 96.5 | — | [One coding prompt, source build, Dec 31](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/nemochonk-2x-4x-vram-ep-steve-b70s.md) |
| NemoChonk Nano 95B | UD-Q4_K_XL + MTP | 2 | 353.5 (517 tokens) | 114.4 | — | [One coding prompt, source build, Dec 31](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/nemochonk-2x-4x-vram-ep-steve-b70s.md) |
| NemoChonk Nano 95B | UD-Q4_K_XL + MTP | 4 | 364.4 (517 tokens) | 120.7 | — | [One coding prompt, source build, Dec 31](https://github.com/steveseguin/b70-optimization-lab/blob/main/results/nemochonk-2x-4x-vram-ep-steve-b70s.md) |
| Inkling-2-Mini | UD-IQ4_XS + DFlash-2 | 1 | — | 157.3 | 171.9 | [One prompt, Dec 22](results/code-swarm-wave26b.md) |
| Inkling-2-Mini | UD-IQ4_XS + DFlash-2 | 4 | — | 249.6 | — | [One prompt, Dec 22](results/code-swarm-wave26b.md) |
| LFM2.5 24B-A2B | Q8_0 + DSpark | 1 | 706.7 / 706.6 (2K) | 165.5 | 152.3 | [Five prompts, Dec 29](results/lfm25-dspark-wave67.md) |
| LFM2.5 24B-A2B | Q8_0, no draft | 1 | 3,108.9 Balanced (2K) | — | 131.8 | [One prompt, Dec 30](results/lfm25-715-prefill-dpas-fix-steve-b70s.md) |
| MiniCPM-o 5.5 | Q4_K_M, text only, no draft | 1 | 2,893.7 / 3,815.9 (8K) | 135.2 | 137.6 | [Three short prompts, Dec 30](results/minicpmo55-stage3c-abba.md) |
| LFM2.5 2.6B | Q8_0, no draft | 1 | 3,413.2 / 3,864.7 (2K) | 128.7 | 131.9 | [One prompt, Dec 28](results/lfm25-1x-wave2.md) |
| LFM3 1.7B | NVFP4, no draft | 1 | 6,911.5 / 6,929.0 (1K) | 112.4 | 110.5 | One prompt, Dec 17 · [data (JSON)](docs/release-notes/arcane-v2.2p-lfm3-rope-reuse-214-qwen4-mtp-preflight-209-iq3-nogo-373-receipts.json) |
| LFM2-VL 1.6B | Q8_0, table picture | 1 | — | 218.5 | — | [One picture, Dec 20](notes/2026-12-20-multi-model-vision-benchmark.md) |
| Gemma 4 26B-A4B | UD-Q8_K_XL + MTP | 1 | — | 160.5 | — | Three prompts, Dec 14 · [data (JSON)](docs/release-notes/arcane-v2.0f-gemma4-softcap-argmax-240-receipts.json) |
| Gemma 4 26B-A4B | UD-Q8_K_XL + MTP | 2 | — | 220.5 | — | Three prompts, Dec 14 · [data (JSON)](docs/release-notes/arcane-v2.0f-gemma4-softcap-argmax-240-receipts.json) |
| Qwen3.8 27B | Q4_K_M + MTP | 1 | — | 50.5 | 67.9 | [One short prompt on v2.8](results/ikc-phase0c-wave71.md) |
| GLM-4.7-Flash 30B-A3B | UD-Q4_K_XL, no draft | 1 | — | 100.0 | 100.3 | [One short prompt on v2.8](results/ikc-phase0c-wave71.md) |
| MiniCPM5 2B | Q4_K_M, no draft | 1 | — | 179.0 | 173.2 | [One short prompt on v2.8](results/ikc-phase0c-wave71.md) |
| DeepSeek-Coder-V2-Lite | Q4_K_M, no draft | 1 | — | 146.5 | — | One code prompt, Dec 17 · [data (JSON)](docs/release-notes/arcane-v2.2f-deepseek41-1214-q8-dual-qkv-0ulp-q6k-wqb-mt16-receipts.json) |
| DeepSeek-Coder-V2-Lite | Q4_K_M, no draft | 2 | — | 166.9 | — | One code prompt, Dec 17 · [data (JSON)](docs/release-notes/arcane-v2.2f-deepseek41-1214-q8-dual-qkv-0ulp-q6k-wqb-mt16-receipts.json) |

\* Uses 8-bit KV with extra engine settings, listed in the test. We have no speed test of Ornith 1.5, Ternary-Bonsai 2.5 or
the Qwen3.5 models from a recent build.

</details>

<details>
<summary>Long prompts and pictures</summary>

**Long prompts.** Muse Glimmer 1.5 UD-Q5_K_XL on one card, no draft, with the whole prompt filled. Balanced uses 8-bit KV.
Tests: [all sizes](results/muse-glimmer-1x-3quant-scorecard.md), [131K Balanced decode](results/muse-glimmer-1x-wave2ao.md)

| Prompt | Lossless prefill | Lossless decode | Balanced prefill | Balanced decode |
| --- | ---: | ---: | ---: | ---: |
| 8K | 784.3 | 23.8 | 1,953.6 | 24.7 |
| 32K | 743.4 | 21.7 | 1,784.2 | 24.1 |
| 131K | 599.9 | 16.0 | 1,305.1 | 23.0 |
| 262K | 469.5 | 12.1 | 962.0 | 19.0 |

**Pictures.** Milliseconds until the first word about a new picture, in Lossless mode. [Test details](notes/2026-12-20-multi-model-vision-benchmark.md)

| Model | Cards | 512×512 text | 1080p screenshot |
| --- | ---: | ---: | ---: |
| Qwen4 XeBit4 | 2 | 144 | 872 |
| LFM2-VL 1.6B | 1 | 227 | 511 |
| Inkling-2-Mini | 1 | 277 | 1,314 |
| Qwen3.8 27B | 1 | 1,041 | 6,332 |

All four read the 512×512 text correctly. On the 1080p screenshot, only Qwen4 and Inkling found the button we asked for.

</details>

## Build and contribute

Start with [CPU-only tests](CONTRIBUTING.md#cpu-only-checks) on a machine with Python 3, Git and a C++20 compiler. For engine work, choose a build from the repository root with Intel oneAPI installed.

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build_dev.sh  # portable spir64 for quick iteration
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine  # B70 validation
```

The [nine translation units](arcane/ARCHITECTURE.md#dispatch-and-translation-units) let the B70 build reuse unchanged model code. Follow the [developer workflow](CONTRIBUTING.md#develop-arcane) to check kernels and [try your build with the CLI](arcane/README.md#use-your-build-with-b70).

<details>
<summary>Check individual features against development builds</summary>

These tests use their own prompts and builds. Read each receipt for the exact
workload before comparing it with another result.

| Feature | What the lab checked |
| --- | --- |
| Multi-card communication | [Qwen4 and Inkling (JSON)](docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) compare peer transfers and exactness. [Qwen3.8 and Ornith (JSON)](docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) compare push on and off. |
| Shared experts | [Qwen3.5 family (JSON)](docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json) checks stacked experts. [Inkling (JSON)](docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json) checks Lossless output across card counts. |
| Attention and drafting | [GLM-4.7-Flash (JSON)](docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) compares FlashMLA with the reference. [Bonsai (JSON)](docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) checks plain decoding against MTP. |
| Cache and worker state | [Mode switches and slot reuse (JSON)](docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json) · [Qwen4 prefix restoration (JSON)](docs/release-notes/arcane-v1.7a-7tu-gpumtp-k18-shortconv-receipts.json) |

[Experiment tracker](notes/2026-12-06-master-tracker-and-north-star.md) · [Evidence by feature](arcane/ARCHITECTURE.md#evidence-by-feature)

</details>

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
| [Images](arcane/include/kernels/dpas/xe2_vit_ops.hpp), [video (JSON)](docs/release-notes/arcane-v1.6q-video-receipts.json) and [speech (JSON)](docs/release-notes/arcane-v1.6r-preproc-audio-receipts.json) | Compatible graphs encode images and ordered frame pairs. A speech helper turns audio into text for the model. |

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
- **Qwen4 LocalMaxxing** · [4× XeBit4 (JSON)](data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json) · [4× UD-Q4_K_XL (JSON)](data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json)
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
