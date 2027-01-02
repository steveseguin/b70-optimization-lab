# Arcane on Intel Arc Pro B70

Arcane is a native Intel Xe2 inference engine. A single `b70_engine` worker
(also called `arcane`) loads one model graph. The Python server handles HTTP,
scheduling, diagnostics and streaming. The [b70 CLI](../cli/README.md) manages downloads,
launches and the browser **Oversight & Management Console** (`/ui` — for daily chat, use
[Arcane Desktop](https://github.com/steveseguin/arcane-desktop)).

> **New to Arcane? Start with the 6 illustrated beginner-to-pro guides:**
> [Windows 11 Quickstart](https://neural.download/learn/windows-quickstart-ui.html) ·
> [Ajax-9B Zero-Flag Setup](https://neural.download/learn/windows-ajax-9b-odysseus.html) ·
> [MiniCPM-o 5.5 Live Omni](https://neural.download/learn/minicpm-o-55-omni.html) ·
> [Connect Apps & Coding Agents](https://neural.download/learn/connect-agents-and-ssn.html) ·
> [Hybrid Two-Card & P2P Sharing](https://neural.download/learn/hybrid-multi-gpu-p2p.html) ·
> [B580 / B50 / B60 Testing](https://neural.download/learn/intel-b580-b50-b60-testing.html)

| I need… | Go to |
| --- | --- |
| A working example | [Quickstart](#60-second-quickstart) · [Troubleshooting](#troubleshooting) |
| A compatible build | [Intel GPU support matrix](../docs/intel-gpu-support-matrix.md) · [Windows validation plan](../docs/windows-port-and-validation-plan.md) · [Multiple GPUs](../cli/README.md#multiple-gpus) |
| Model requirements | [Models and slots](#supported-models) · [Weights](#weight-formats) · [Drafting](#drafting) · [Quality](#quality-modes) |
| An integration | [HTTP routes](#http-and-multimodal-inputs) · [Constrained JSON](#constrained-json) · [Media](#images-and-video) · [Worker pipe](ARCHITECTURE.md#worker-pipe-protocol) · [Prefix replay](#full-prompt-replay-and-incremental-input-on-qwen4) |
| Source and tests | [Engine layers](#how-a-request-reaches-the-gpu) · [Build](#from-this-checkout) · [Directory map](../DIRECTORY_MAP.md) |

## 60-second quickstart

**Quick hardware check:** Windows `Ctrl + Shift + Esc` → **Performance** → **GPU** (`b70 doctor` on Linux).
Only **Intel Arc Pro B70 (32 GB)** is verified today; **B580 / Pro B50 / Pro B60 / B65 Super** are
cross-compiled and **`N/A`** awaiting real silicon receipts.

On **Windows 11**, unzip **one unified zero-Python portable ZIP** built via
[`scripts/make_windows_release.ps1`](scripts/make_windows_release.ps1) `-EmbedPythonZip`
(includes `bin/`, `serve/` 10/10 modules, embedded `python/`, `cli/b70`, `b70-cli.cmd`,
`tools/contrib_kit.ps1`, and `tools/gguf_security_preflight.py`) and substitute `.\b70-cli.cmd`
for `b70` below.

On **Ubuntu 24.04 x86-64** (one B70, Level Zero driver, Python 3, `curl`), the
[installer](../scripts/install-b70.sh) puts `b70` in `~/.local/bin` and installs the
[v2.11-universal runtime](../docs/release-notes/arcane-v2.11-universal.md) with bundled Intel
libraries (no oneAPI install required; current `main` `9b5e26e999` prepares **v2.12** — [draft notes](../docs/release-notes/arcane-v2.12-universal.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 pull ajax-9b && b70 run ajax-9b
b70 serve ajax-9b --port 8001
```

`pull ajax-9b` downloads the base weights **and** auto-attaches `role="lora"`
(`ajax-adapter-f32.gguf:1.0`, commit `b38c7a37c8` — pass `--vision` for images or `--no-lora`
only for the unadapted base). For a smaller model, use `qwen3.5-4b --vision` or `lfm3-1.7b`.
`run` accepts `--prompt "..."` for one-shot replies or opens interactive chat (`/exit` to quit).
While `serve` runs, open [the `/ui` Oversight Console](http://127.0.0.1:8001/ui) or check
[worker health](http://127.0.0.1:8001/health). On `main` (`4ca12270d9`, preparing v2.12), run
`b70 connect` (`.\b70-cli.cmd connect` on the unified Windows 11 portable ZIP) to print or write
audited configs for your coding agent, Odysseus, or Social Stream Ninja — see
[Client config generator](#client-config-generator-b70-connect). Stop with **Ctrl+C**.

Try OpenAI, Ollama, or Anthropic chat requests in a second terminal against the current server.

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'

# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
```

Anthropic Messages, Ollama `/api/generate`, constrained JSON, native video, ASR, and local GPU TTS (`POST /v1/audio/speech`) are all included on the same port:

```bash
# Anthropic Messages
curl -fsS http://127.0.0.1:8001/v1/messages \
  --json '{"model":"qwen3.5-4b","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

## How a request reaches the GPU

![Current Arcane architecture from HTTP, b70 and the worker pipe through ModelGraph and Xe2 kernels to memory, peer transfers and media](../docs/assets/arcane-architecture-overview.svg)

| Layer | What it owns |
| --- | --- |
| [b70 daemon](../cli/b70_cli/daemon.py) | Serves `GET /ui`, selects the active model and forwards requests. |
| [Python server](serve/universal_server.py) | Adapts HTTP requests (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`), serves `GET /v1/doctor`, `/v1/fit` (host-mapped PLE/Engram aware), and [`connect_exporters.py`](serve/connect_exporters.py) (`GET /v1/connect/exporters`), schedules slots and drives each worker over its `--serve` pipe. |
| [Engine](src/engine.hpp) and [ModelGraph](src/models/model_graph.hpp) | Select a graph from checkpoint metadata. The **nine translation units** (8 model TUs incl. `nemochonk_tu.cpp` + `tools/b70_engine.cpp`, verified in [`scripts/build.sh`](scripts/build.sh)) link into one executable. |
| [Shared kernels](include/kernels/) | Implement operations such as attention, expert routing and sampling with SYCL, XMX matrix engines and explicit SIMD (ESIMD). |
| [Runtime](include/runtime/) | Coordinates cards and manages memory. [Level Zero peer transfers](include/runtime/tp_allreduce.hpp) can fall back to host staging. [Virtual KV memory](include/runtime/xe2_vmm_kv.hpp) maps pages of at least 2 MiB. [Prefix snapshots](include/runtime/xe2_host_cache.hpp) live in host RAM. |

On a compatible graph, the worker encodes pixels. The [audio helper](#audio-on-the-main-port)
transcribes speech before the language model sees it. Check the worker's advertised
capabilities for the model and version you actually loaded.

## Supported models

The [host CLI](tools/b70_engine.cpp) and [engine](src/engine.hpp) dispatch on
**20 GGUF architecture keys**. Only Qwen4 also loads a safetensors target directory.
This table describes the **current source** (`9b5e26e999`, Jan 2, 2027). See the
[v2.11 release notes](../docs/release-notes/arcane-v2.11-universal.md),
[v2.12 draft notes](../docs/release-notes/arcane-v2.12-universal.md),
[Gemma-4 multi-slot MTP receipt](../results/gemma4-wide-mtp-steve-b70s.md), and
[historical v2.0 sweep](../docs/release-notes/arcane-v2.0-sweep-receipts.json) for measurements. A model can have several weight variants and a key can cover
several models.

TP means tensor parallelism across cards. One slot holds one sequence. The limits
below are engine limits for compatible shapes with enough VRAM.

| Graph and GGUF keys | Checkpoint examples | Cards and slots | Drafting and native media |
| --- | --- | --- | --- |
| [Qwen4](src/models/qwen4_graph.hpp) · `qwen4exp` | 35B-A3B UD-Q4_K_XL/IQ3_S/XeBit4/BF16, **Agent-Venus-35BA3B** (`Q4_K_M` Win11 `165.6 tok/s` LL / `2,837` PF / `271.5` wide-4 / `20 ms` vision; `IQ2_XS` Linux `110.64 tok/s`), **Agnes-3.1-Flash** (`Q4_K_M` Win11 `R8D` `194.90`/`196.40` LL, `5,489.4` Bal `q8` PF, `263.07` wide-4, `20 ms` vision, repo receipt pending; `IQ2_S` Linux `150.97 tok/s`, `79.2%` MTP accept) | TP 1/2/4, up to 64 plain slots or 8 with drafts; mixed `gate`/`up` quants (e.g., Bartowski `Venus IQ2_S`) fail closed | Block 40 MTP or DFlash-2 / DBlaze-V4 with optional DDTree. Images and video (`20 ms` vision on Venus/Agnes). |
| [Inkling-2](src/models/inkling2_graph.hpp) · `inkling2`, `inkling2_loop` | Mini UD-IQ4_XS, GSQ-RCO-IQ2_S, mixed NVFP4 experts | TP 1/2/4 on one slot. [Wide](src/models/inkling2_wide.hpp) uses one card and up to 32 slots. | Single sequence supports DFlash-2, images and prefix files. Wide uses plain text decoding. |
| [Qwen3.5 family](src/models/qwen35_graph.hpp) · `qwen35`, `qwen35moe` | Qwen3.5/3.6/3.8, Ornith-1.5, **Ajax-9B** (auto-attached `role="lora"` `ajax-adapter-f32.gguf:1.0`, `61.17 tok/s` w/ LoRA / `84.08` base Linux), and **MiniCPM-o 5.5** (`Q4_K_M` omni: `5.12 FPS` Balanced / `2.72 FPS` Lossless fresh 1080p OCR, `19.50 FPS` enc opt-in slice cache, Stage 5 speech) | TP 1/2/4, one slot | Embedded `nextn` or external MTP, runtime `--lora`, images, video, and `/v1/realtime` omni. |
| [Ternary-Bonsai](src/models/ptq10_ops.hpp) · `qwen35` | 2.5-27B with Prism rotations and PTQ1_0 | One card, one slot | Embedded MTP. Reduced-precision [XMX prefill](src/models/xe2_ptq1.hpp) is limited to eligible lossy work. |
| [Gemma-4](src/models/gemma4_graph.hpp) · `gemma4` | 26B-A4B MoE (`UD-Q8_K_XL`, `UD-Q4_K_XL` w/ `Q5_1` fix), 12B dense, **E4B** (`Q4_K_M`/`UD-Q8_K_XL`) with per-layer embeddings | TP 1/2/4 for compatible 26B/12B. Circular SWA ring enables `12×4K` on 1× B70; multi-slot batched MTP (`B=64`, `3,256` GPU cases PASS) landed in `e9ae80187f`. | Assistant MTP (incl. circular SWA ring) and `gemma4uv` images. |
| [MLA MoE](src/models/mla_moe_graph.hpp) · `glm4moelite`, `deepseek2` | GLM-4.7-Flash UD-Q4_K_XL, DeepSeek-Coder-V2-Lite Q4_K_M | TP 1/2/4, one slot | Absorbed-latent FlashMLA and PromptLookup. |
| [DeepSeek-V4.1-Flash](src/models/deepseek41_graph.hpp) · `deepseek41` | 748B-A16B, including 1214 `UD-IQ2_XXS` (153.95 GiB) and `UD-Q3_K_XL` (262.92 GiB) with a separate 188.83 GiB MXFP8 Engram file. Also GSQ-RCO and AD-IQ1_M. | One slot and FP16 KV. Six B70s fit the IQ2 backbone (`--cards 0,1,2,3,4,5`). Results that stream experts are [held](../results/2026-12-19-glimmer-deepseek.md#checks) while an assisted fault is investigated. | CSA/HCA/SWA/Lightning attention, F=4 HyperConnection, NVMe Engram (`--ple`) and optional DSpark (`--spec 5`). |
| [Muse](src/models/muse_glimmer_graph.hpp) · `muse-glimmer` | [Muse Glimmer 1.5 30B INT4 Q4_K](../notes/2026-12-19-muse-glimmer-15-tp.md) | One, two or four B70s on one slot. One B70 can run 2–8 text slots without a draft. | Image input needs a matching projector and one slot. For text, choose [prompt lookup](../notes/2026-12-19-muse-glimmer-15-stage1.md) or [DFlash-2](../notes/2026-12-19-muse-glimmer-15-dflash.md). |
| [NemoChonk](src/models/nemochonk_graph.hpp) · `nemochonk` | **Mistral 5 Nano (NemoChonk 95B)** UD-Q4_K_XL ([1× NC7 `68.68 tok/s` `PREWARM=ram`](../results/nemochonk-1x-wave7.md), [EP2/EP4 `120.72 tok/s` 4× code](../results/nemochonk-2x-4x-vram-ep-steve-b70s.md)) | 1 card (host RAM experts) or 2/4 cards (100% VRAM-resident EP2/EP4), FP16 KV, host prefix cache (`76.6×–96.5×` 24K TTFT) | Optional matching block 40 MTP GGUF with `--spec` 1–3. |
| [LFM](src/models/lfm3_graph.hpp) · `lfm3`, `lfm2`, `lfm2moe` | LFM3 NVFP4, LFM2/2.5 dense or MoE, LFM2-VL Q8_0 or Q2_K | One card, one slot | PromptLookup. LFM2-VL uses an `lfm2` or `lfm2v` image projector. |
| [DenseGraph](src/models/dense_graph.hpp) · `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5` | Llama, Qwen2/3, Qwen3 MoE, Phi3 and MiniCPM5-2B Q4_K_M | TP 1/2/4, up to 64 slots | PromptLookup on one slot. |

[Arcane's FlashMLA implementation](src/models/xe2_mla_attn.hpp)
keeps 512 latent values and 64 rotary features per position and layer. The
[GLM-4.7-Flash checks](../docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json)
compare prefill and verified lookup with the reference path.

### Cards, replicas and slots

These are **`b70 serve` options**. The Python server starts replicas.
Each engine process runs one replica on its assigned card or group of cards.

| Goal | Option | What changes |
| --- | --- | --- |
| Split one model | `--cards 0,1` | Two cards share a compatible graph. Check the [physical PCI addresses](ARCHITECTURE.md#device-identity) in the load log. |
| Handle independent requests | `--replicas 2 --replica-cards '0;1'` | Two workers, each with its own weights and prefix state. |
| Batch within a worker | `--slots 2` | A wide graph advances two sequences. The CLI accepts up to 32 slots, subject to the model limits above. |

For native Inkling-2-Mini, add `--profile concurrent` for replicas or multiple
slots. The [CLI planner](../cli/b70_cli/planner.py) selects one card per
replica for `gemma4` and `qwen3moe`. Use the [direct server](#direct-http-server)
to split compatible models from those families. Verify `cards`, `tp` and
`replica_status` at `/health`.

<details>
<summary>See historical v2.0 text benchmark charts (superseded by v2.11 / current `main` tables in root README)</summary>

The [current benchmark tables](../README.md#intel-arc-pro-b70-benchmarks) and
[historical v2.0 per-prompt receipts](../docs/release-notes/arcane-v2.0-sweep-receipts.json)
cover single-user, short-prompt decode. The 8K label describes the configured
window. Each bar averages code, math and prose with a fresh process for each
prompt. Blue is Lossless. Both other presets can change the output.

![Qwen4 with DFlash-2, grouped by weight format and B70 count](../docs/assets/arcane-v2.0-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png)

![Inkling, Qwen3.8, Gemma-4, Bonsai and DeepSeek-V4.1 release decode across B70 card counts](../docs/assets/arcane-v2.0-b70-qwen4-chart-flagship-multi-model-stack.png)

</details>

### Weight formats

Pass the first GGUF shard with its siblings in the same directory. For Qwen4
safetensors pass the directory containing `config.json` and all required shards.
A checkpoint label such as `UD-Q8_K_XL` describes a mix of tensors. The
[loader](include/loaders/gguf.hpp) recognizes the following formats, and each
graph checks the type and dimensions of each tensor it uses.

| Family | Tensor formats or layout | Where to look |
| --- | --- | --- |
| Floating point and standard GGUF blocks | `F32`, `F16`, `BF16`, `Q2_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0` | [GGUF reader](include/loaders/gguf.hpp) |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | [Dense kernels](include/kernels/dpas/xe2_gemv.hpp) |
| I-quants | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` | [I-quant kernels](include/kernels/quant/xe2_iquant_gguf.hpp) |
| NVFP4 | 4-bit floating-point blocks in LFM3 and mixed Inkling experts | [Dense and MoE kernels](include/kernels/quant/xe2_nvfp4.hpp) |
| Prism | `PQ2_0` and ternary `PTQ1_0` on the dense Bonsai path | [Prism transforms](src/models/ptq10_ops.hpp) |
| Qwen4 safetensors | XeBit4 (`xebit_qwen4/1`) or full BF16 | [Shard loader](include/loaders/safetensors.hpp) |

**Qwen4 safetensors export compatibility.** Even if `config.json` declares
`Qwen4MoeForConditionalGeneration`, Arcane needs the native tensor names and
[grouped Gated DeltaNet layout](src/models/qwen4_graph.hpp#L3553-L3609).
When `quantization_config.format_version` is `"xebit_qwen4/1"`, the
[loader](include/loaders/safetensors.hpp#L736-L780) selects XeBit4. In each
Gated DeltaNet layer, `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z` and
`linear_attn.out_proj` each need packed `.q_pack`, `.u_pack` and `.d_row`
tensors. An unquantized BF16 export uses the corresponding `.weight` tensors.
If the loader reports a missing `.q_pack`, check that you have all shards of
a compatible XeBit4 export. Renaming a `.weight` tensor cannot convert it.
You can also use a compatible BF16 export or a supported Qwen4 GGUF checkpoint.

**Qwen4 XeBit4 checkpoint directories.** The engine requires the matching
n-gram PLE table at load time, even with drafting off. Put
`ngram_int8_row128.bin` (about 20 GB) or `ngram_bf16.gguf` (about 41 GB)
beside `config.json`, or pass `--ple <path>` to select the table explicitly.
If both files are present, the loader prefers BF16. A mismatched table can
silently degrade output quality and slow decoding by about 13%. The startup
warning for an explicit `--ple` can only catch conflicts visible in the headers
or model names. Check that the table belongs to your checkpoint.

For native Qwen4 tokenization with `b70_engine` or `arcane_tokenizer` (without
`--tokhelper`), keep `tiktoken.model` or a compatible `tokenizer.json` in the
model directory. Arcane tries the JSON first and falls back to
`tiktoken.model` if loading fails. `tokenizer_config.json` alone is insufficient.

**Qwen4 wide context.** With multiple slots, Qwen4 uses dense attention.
By default, the model's indexer top-k (usually 2,048 tokens) caps each slot.
To try 8K per slot on builds with the
[wide-context override](src/models/qwen4_graph.hpp#L3965-L3985), set
`B70_WIDE_SLOT_CTX=8192` in the server environment and request `--ctx 8192`
or higher. Check `slot_ctx` in the `[Qwen4Graph] Wide-batch` startup line.
The runtime limits the override to the smallest of the requested context,
the model's context limit and 131,072 tokens. More slots and longer contexts
use more memory. For long prompts, start with `--slots 1` so Qwen4 can use
its sparse indexer with compatible weights and context. Inkling's separate
wide graph has its own limits.

### Drafting

Choose one method per sequence. Lossless mode verifies the proposals with the
unchanged target. These are **engine flags**. For `b70 run` and `b70 serve`,
see the [CLI guide](../cli/README.md) and [argument parser](../cli/b70_cli/main.py).

| Method | Configuration and limits |
| --- | --- |
| [PromptLookup](include/runtime/prompt_lookup.hpp) | `--lookup 5` proposes up to five tokens from repeated n-grams with no draft weights. Use 1–7 on supported DenseGraph, LFM or MLA models; [DeepSeek-V4.1-Flash uses 1–5](#deepseek-v41-flash-prompt-lookup). Use 0 to disable. One slot; omit `--draft`, `--dflash` and positive `--mtp`. |
| Qwen4 multi-token prediction (MTP) | `--mtp 2` uses block 40. Use depth 1–7 on one slot with optional `--mtp-adaptive`, or 1–3 on 2–8 slots. For the **1207 MTP** head, `--mtp 2 --mtp-weights /path/to/1207` overrides only block 40. A compatible GGUF, safetensors file or drafter shard directory works with either target format. |
| [Qwen3.5-family MTP](src/models/qwen35_mtp.hpp) | `--mtp 2` uses an embedded `nextn` block. For an external head use `--draft head.gguf --spec 2`. Depth 1–4, one slot. |
| [Gemma-4 MTP](src/models/gemma4_mtp.hpp) | `--draft assistant.gguf --spec 2` requires a matching assistant. Depth 1–4, one slot. |
| [Qwen4 DFlash-2](src/models/qwen4_dflash2.hpp) | `--dflash DIR --dflash-spec 7` (`--spec 7` in `b70_engine`) takes a Qwen4 DFlash-2 drafter directory (depth `1–7`, `1–8` slots; omit `--mtp-weights` and positive `--mtp`). `b70` auto-discovers sibling DFlash-2 directories beside the checkpoint, preferring `nxtlvltech/DBlaze-FT-Qwen4-35B-A3B` (`+13.1%` 1× / `+24.4%` 4× on `XeBit4`, `+38.7–96.2%` on tool-calling/agent turns, `100%` `0-ULP` parity) for `XeBit4` safetensors and `RadixArk/Qwen4-35B-A3B-Dflash2` for non-agentic GGUFs; pass `--dflash DIR` explicitly to override or when targeting nested quant subfolders. |
| [Glimmer 1.5 DFlash-2](src/models/muse_glimmer_dflash.hpp) | Use `--draft` with the matching Q4_K GGUF and `--spec 3`. The B70 CLI accepts depths 1–15. Windows Xe-LPG supports depths 1–3 in single-request lossless mode with FP16 KV and lookup off. On two or four cards the draft model is [split across the cards](../notes/2026-12-19-muse-glimmer-15-draft-split.md); `B70_MUSE_DRAFT_SPLIT=0` keeps it on the first card. `B70_MUSE_DEPTH_ADAPT=LO,HI` [changes the depth step by step](../notes/2026-12-20-muse-glimmer-15-draft-depth.md); it is off by default because it did not shorten whole replies. Prompt lookup is a separate alternative. |
| [DeepSeek 1214 DSpark](src/models/deepseek41_dspark.hpp) | Use `--draft` with the matching DSpark GGUF and `--spec 5`. Depth 1–5. See the [tested files and launch settings](../results/2026-12-19-glimmer-deepseek.md#deepseek-v41-flash-1214). |
| [Inkling DFlash-2](src/models/inkling2_dflash2.hpp) | `--draft dflash2.gguf --spec 7` takes a matching GGUF. Depth 1–7, one slot. |

On eligible single-slot Qwen4 text requests with DC-GDN enabled, DFlash-2 uses
[DDTree](src/models/qwen4_dflash2_host.hpp) by default to check branching draft
paths. `B70_DDTREE=0` selects a single chain. Picture prompts use the chain.
Qwen4's `--ple <path>` selects the n-gram embedding table independently
of the drafter. HF-directory XeBit4 checkpoints require this table at load time.

#### DeepSeek 4.1 text prompts

The source build uses DeepSeek's own chat template for `--chat` and
`--tokenize-only --chat`. Text inside messages stays separate from the
template's control tokens. The text command defaults to high reasoning
effort (75). Use `--no-think` for direct answers, or pass
`--reasoning-effort` with an integer from 1 to 100. The named settings
`minimal` and `low` use 50, `medium`, `high` and `xhigh` use 75, and `max`
uses 100. The HTTP server continues to handle tools and reasoning history.

To inspect the IDs without loading weights onto a GPU, set `MODEL` to the
first GGUF shard and run the command from the repository root.

```bash
arcane/build/b70_engine --model "$MODEL" --tokenize-only --chat "What is 17 times 23?" --no-think
```

The [CPU check](tests/test_dsv41_text_chat_cpu.py) compares text and IDs
with independently formatted server segments. Older source measurements
used fallback chat markers. Include the compiled worker and local vocabulary
in the check with the following command.

```bash
B70_DSV41_CHAT_GGUF="$MODEL" B70_DSV41_CHAT_ENGINE=arcane/build/b70_engine \
  python3 -B arcane/tests/test_dsv41_text_chat_cpu.py
```

#### DeepSeek-V4.1-Flash prompt lookup

Use the **prebuilt [v2.11-universal bundle](../docs/release-notes/arcane-v2.11-universal.md)**
or a matching **Wave-21Y or newer source build** (set `B70_ENGINE_DIR` if pointing at
an unpacked bundle containing both `b70_engine` and `universal_server.py`).
The earlier `v2.1-universal` bundle (Wave-21N) did not support DeepSeek-V4.1
prompt lookup; `b70` fails closed when pointed at an older or mismatched engine/server pair.

On DeepSeek-V4.1, `--lookup 1` through `--lookup 5` is an **alternative to
DSpark**, not an add-on. Use one slot on six B70s with FP16 KV, and omit
`--draft`, `--spec`, `--dflash`, and positive `--mtp`. Pass `--lookup 0`
as a definite off switch (even when `B70_PROMPT_LOOKUP` is set in the
environment) while preserving default DSpark discovery when `--no-drafter` is
not passed. Launch via `b70` or the direct HTTP server after building from
source and setting `MODEL` and `PLE` to the local 1214 checkpoint and matching
Engram file:

```bash
B70_ENGINE_DIR=/path/to/wave21y-bundle \
b70 serve "$MODEL" --ple "$PLE" --cards 0,1,2,3,4,5 \
  --quality lossless --ctx 32768 --lookup 5 --host 127.0.0.1 --port 8001

# Direct universal_server.py invocation:
python3 -B arcane/serve/universal_server.py \
  --engine-bin arcane/build/b70_engine --model "$MODEL" --ple "$PLE" \
  --cards 0,1,2,3,4,5 --slots 1 --mode lossless --kv f16 --ctx 32768 \
  --lookup 5 --host 127.0.0.1 --port 8001
```

In the [six-B70 native-engine test](../docs/release-notes/arcane-v2.1x-deepseek41-1214-lossless-mla-lookup-dsml-474-receipts.json),
depth 5 took a copy-heavy prompt from 28.76 to 73.20 generated tokens/s
with identical output, while an ordinary code prompt slowed from 29.92 to
28.56. This was a no-drafter comparison against lookup disabled, not a
comparison against DSpark. Start with it off for mixed workloads, then compare
depth 0 and 5 with your own repeated inputs.

### Quality modes

Pass `--quality lossless` to `b70` or `--mode lossless` to the engine. Check
`mode`, `kv`, `spec` and `mtp` at `/health` or in `@@READY` after launch.

| Preset | KV cache | What changes |
| --- | --- | --- |
| **Lossless** (default) | FP16 | Strict arithmetic and target verification. Compare greedy token IDs with plain decoding at the same quantization. |
| **Balanced** (lossy) | Usually Q8_0 | May reduce cache memory and change tokens. Glimmer 1.5, DeepSeek 1214 and Inkling keep FP16 KV. Inkling can use FP16 NVFP4 arithmetic and partial sums across cards. |
| **Speed** (lossy) | As in Balanced | Qwen4 can relax draft acceptance or prune experts. With Qwen4 DFlash-2 all experts remain eligible by default. DeepSeek 1214 keeps FP16 KV and by default uses five of the six routed experts. |

The CLI falls back from Speed to Balanced on Glimmer 1.5. DeepSeek 1214
supports Speed on matching builds. Inkling negotiates its own modes.
Add `--strict-quality` to reject CLI fallback. Explicit `--mode lossless --kv q8_0`
warns that compressed KV is not lossless and falls back to `--mode balanced`
([`tools/b70_engine.cpp`](tools/b70_engine.cpp)). On Gemma-4, multi-slot batched MTP
(`e9ae80187f`: **`3,256`** GPU cases / **`61,872`** CPU checks PASS, `0` new
spills/faults) supports `slots > 1` up to `B=64` on linear and circular SWA KV rings
([Gemma-4 wide MTP receipt](../results/gemma4-wide-mtp-steve-b70s.md)).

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
| `POST /v1/audio/live/sessions` | Start [live audio input](#live-audio-input) with a helper configured for replaceable partials and cancellation. |
| `POST /v1/audio/speech`, `GET /v1/audio/voices` | [Synthesize speech](#speech-output) or list voices. Both paths also work without `/v1`. |
| `POST /v1/sessions/checkpoints` | [Inspect or manage disk checkpoints](#switching-sessions-over-http) on the primary worker. |
| `GET /ui` | The **Oversight / Management / Config Console** (`GPUs`/VRAM, active model/`--lora`/KV/mode, `/v1/fit`, `GET /v1/doctor`, Connect Apps via `GET /v1/connect/exporters`, and a compact hidden smoke-test drawer — for daily chat, use [Arcane Desktop](https://github.com/steveseguin/arcane-desktop)). |

### Client config generator (`b70 connect`)

On `main` (`4ca12270d9`, preparing v2.12; `v2.11` remains the latest published GitHub Release tag),
`b70 connect [app]` (`.\b70-cli.cmd connect [app]` on the unified Windows 11 portable ZIP) loads
[`serve/connect_exporters.py`](serve/connect_exporters.py) from `../serve`, `B70_ENGINE_DIR/serve`,
or a repository checkout to emit audited configs for all six active apps: **`claude_code`**,
**`codex`**, **`opencode`**, **`cline`**, **`odysseus`**, and **`ssn`** (omit `app` to export all
six). Wildcard `--host` binds (such as `0.0.0.0`) are rejected.

```bash
b70 connect
b70 connect claude_code --model ajax-9b --ctx 8k --json
b70 connect --write-dir ./arcane-connect-configs --model ajax-9b --ctx 8k
# Windows 11 unified portable ZIP:
.\b70-cli.cmd connect ssn --obs-lan-host 192.168.1.50
```

**Address rule:** keep **`/v1`**: `http://127.0.0.1:8001/v1` for `codex`, `opencode`, `cline`, and
`ssn`; Odysseus in Docker uses `http://host.docker.internal:8001/v1`. Use the root URL with **NO
`/v1`** (`http://127.0.0.1:8001`) for **`claude_code`** (appends `/v1/messages`) and **Ollama**
clients (append `/api/*`). Other useful flags: `--host`, `--port`, `--scheme`, `--max-output-tokens`
(default `16384`; set it below `--ctx`, especially for `cline`), `--api-key-env`, `--auth-required`,
`--include-vdoninja-mcp`, `--honor-think-false`, and `--docker-host-alias`. See the
[Connect Your Favorite Apps guide](https://neural.download/learn/connect-agents-and-ssn.html).

### Limit running and queued requests

Add `--max-in-flight N` to `b70 serve` or `universal_server.py`. The default
is `0` (unlimited). A positive limit counts each generation request once across
all replicas, from admission through the last response write. For example,
`b70 serve qwen3.5-4b --slots 1 --max-in-flight 3` allows one generation to
run while two wait. Health, model discovery, session management and standalone
audio endpoints remain available when the limit is full.

`b70d` applies the limit separately to each model server it launches. Later
loads inherit the daemon setting. Use `b70 load` or `b70 switch` with
`--max-in-flight N` to override it for one model, or `--max-in-flight 0` to
disable it. The corresponding `/admin/models/load` field is `max_in_flight`.
If the installed server lacks this option, `b70d` refuses the requested
limit before replacing a loaded model. Use a [current build](#use-your-build-with-b70).

When full, Arcane returns **HTTP 503** with `Retry-After: 1`,
`X-Arcane-Admission: rejected` and an `application/json` error, even for
`"stream": true`. The header confirms that generation never started. Clients
can retry after at least one second with bounded backoff. A 503 without that
header, a timeout or a broken stream leaves the outcome uncertain.
OpenAI clients receive `error.code: server_busy`, Anthropic clients receive
`error.type: overloaded_error` and Ollama clients receive a string in `error`.
The same capacity check applies to `POST /v1/responses`, which otherwise
returns 404 because this server does not implement the Responses API.

With the limit enabled, `GET /health` adds `max_in_flight` and
`in_flight_admitted`, also available as `admission.max_in_flight` and
`admission.in_flight` with `admission.enabled` set to `true`. The admitted
count includes requests preparing media before worker selection. The existing
`in_flight` counts replica reservations. These admission fields are absent
when the limit is disabled.

### Constrained JSON

Use the [current engine and server](#use-your-build-with-b70). Check
`capabilities.json_schema` at `GET /health` for `true` before sending a
constraint. The equivalent worker flag is `json_schema=1` in `@@CAP`.

| API | Request field | Accepted value |
| --- | --- | --- |
| OpenAI chat or completions | `response_format` | `{"type":"json_object"}` or a [named JSON schema](../docs/faq.md#constrained-json) |
| Ollama chat or generate | `format` | `"json"` or a schema object |
| Anthropic Messages | `output_config.format` | An object with `"type":"json_schema"` and a `schema` field |

Strict mode is required and defaults to true. Leave thinking off. The server
accepts a [subset of JSON Schema](serve/test_json_schema_serving.py) and
returns HTTP 400 for unsupported keywords. Check for truncation before
parsing the reply, especially with a low output token limit.

### Images and video

**Vision with a local projector.** For catalog weights, fetch the projector once
with `b70 pull qwen3.5-4b --vision`. For local GGUFs, the
[catalog](../cli/b70_cli/catalog.py) looks beside the model for a projector such as
`mmproj-BF16.gguf`. The [planner](../cli/b70_cli/planner.py) attaches the local file
for a compatible one-slot launch unless a vision helper was requested. Use
`--no-vision` to opt out or `--vision` to request it explicitly. Automatic attachment
doesn't download a missing file. Direct engine and Python server launches take
`--vision /path/to/mmproj.gguf`.

**Vision for a text-only model.** With the helper weights and projector
downloaded, add `--vision-helper qwen3.5-4b` to `b70 serve`. The helper uses
another free card by default and sends OCR results or descriptions as text.
You can also supply an OpenAI-compatible helper URL.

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

<details>
<summary>Read the image benchmarks and OCR checks</summary>

The [Wave 16S receipt](../docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json)
records image encoding and output checks. The chart also shows replicated HTTP
turns and an orange cached helper follow-up. Its footer describes an [earlier
run](../docs/release-notes/arcane-v1.6p-vision-receipts.json). See the
[chart guide](../docs/README.md#arcane-charts-and-receipts) for how to compare these.

![Image and multimodal measurements across input resolutions and model configurations](../docs/assets/arcane-v2.0-b70-vision-multimodal-chart.png)

</details>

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

### Live audio input

Prefix the audio helper spec with `live:` to opt in. For example, run
`b70 serve qwen3.5-4b --audio-helper live:asr:whisper-tiny.en` or pass
`--audio-helper live:http://127.0.0.1:9000/v1` to `universal_server.py`.
The direct server and `b70d` use the same routes. The daemon sends them to
its primary worker. Ask before sending anyone's microphone audio to a helper.

Check `GET /health` for `audio_live_input` and `audio_live_limits`.
`features.audio_live_input` mirrors the flag. Ordinary helpers still support
file uploads (`audio_transcription`) and return `501` for live input.
The direct server accepts `--max-live-audio-sessions N` (default 2, zero
disables live input). Live requests use their own capacity, separate from
chat and speech output.

1. `POST /v1/audio/live/sessions` with optional JSON such as `{"language":"en"}`.
   Keep the returned `session_id` and `turn_id`. Use
   `/v1/audio/live/sessions/{session_id}` as the base below.
2. `POST /frames` one frame at a time. Send raw mono 16 kHz signed little-endian
   PCM16 (`application/octet-stream`) with `X-Turn-Id` and optional
   `X-Audio-Language`, or use query parameters `turn_id` and `language`.
   JSON accepts `audio_b64`, `turn_id` and `language`. Each `partial` replaces
   the previous text, including after a pause. Ignore replies for old turns
   or with a `seq` you have already seen or passed.
3. `POST /commit` with the turn ID and optional trailing `audio_b64` returns
   one `final` and a fresh `next_turn_id`. Alternatively, `POST /cancel`
   interrupts the command or closes the upstream HTTP connection, clears
   buffered audio and returns a fresh `turn_id`. Both reset the new sequence
   to zero. A remote helper may finish computing after a disconnect.
4. `DELETE` the session when done. Idle sessions expire after 60 seconds.

Arcane re-transcribes the buffered turn on each update without using the
file cache. Frames can span up to 2 seconds (64,000 bytes), turns up to
30 seconds (960,000 bytes). A `413` means split the frame or finish the
turn. A `409` reports the current turn and sequence for a stale ID or empty
commit. On `503`, wait for `Retry-After` before retrying the same request.

This Python example cancels an initial silent frame, then transcribes a
16 kHz mono PCM16 `speech.wav` up to 30 seconds long.

```python
import json, wave
from urllib.request import Request, urlopen

root = "http://127.0.0.1:8001/v1/audio/live/sessions"

def send(url, data=None, method="POST", **headers):
    with urlopen(Request(url, data, headers, method=method)) as response:
        return json.load(response)

s = send(root)
base = root + "/" + s["session_id"]
try:
    pcm = {"Content-Type": "application/octet-stream"}
    print(send(base + "/frames?turn_id=" + s["turn_id"], bytes(3200), **pcm)["text"])
    turn = send(base + "/cancel?turn_id=" + s["turn_id"])["turn_id"]
    with wave.open("speech.wav", "rb") as src:
        assert src.getparams()[:3] == (1, 2, 16000)
        while frame := src.readframes(8000):
            partial = send(base + "/frames?turn_id=" + turn, frame, **pcm)
            print(partial["seq"], partial["text"])
    print(send(base + "/commit?turn_id=" + turn)["text"])
finally:
    send(base, method="DELETE")
```

### Speech output

Speech is off by default. With a bundle that includes `serve/tts_helper_server.py`,
use `--tts-helper tts` for automatic backend selection, `tts:kokoro@xpu:5` for Kokoro on XPU 5,
`tts:mms@cpu` for CPU or `tts:tone` for a test tone. Set `ARCANE_TTS_PYTHON` to
the Python interpreter with the chosen backend installed. The default idle TTL
of zero starts the child at launch and keeps it running. A positive TTL loads it
on the first speech or voices request and unloads it after that many idle seconds.

```bash
b70 serve qwen3.5-4b --tts-helper tts:kokoro@xpu:5 --tts-helper-idle-ttl 60 \
  --cors-origins http://localhost:3000,http://127.0.0.1:5173
```

Alternatively, use `--tts-helper http://127.0.0.1:9000/v1` for an existing
HTTP(S) service or `--tts-helper 'cmd:my-synth --text {text} --output {wav}'`
for a WAV-only program. Arcane passes arguments directly and reads the program's
output file. Both options work without the managed helper script.

```bash
base=http://127.0.0.1:8001
curl -fsS "$base/v1/audio/voices"
curl -fsS "$base/v1/audio/speech" -H 'Content-Type: application/json' \
  -d '{"input":"Hello from Arcane.","response_format":"wav"}' -o hello.wav
curl -fsS -N "$base/v1/audio/speech" -H 'Content-Type: application/json' \
  -d '{"input":"First sentence. Second sentence.","stream":true,"response_format":"pcm"}' -o hello.pcm
```

The JSON limit is 512 KiB. Check `/health` for `tts_helper` and the helper's
`tts` metadata. For PCM, read the audio headers before playback. Streaming
sends chunks as they arrive, so chat can continue while speech plays.
`--cors-origins` overrides `ARCANE_CORS_ORIGINS`. The default `*` allows every
browser origin. With a list, only an exact match receives CORS access.

<details>
<summary>Play mono signed 16-bit little-endian PCM with fetch and AudioWorklet</summary>

Serve this as `pcm.js` beside the page on localhost. The worklet outputs silence
while waiting for the next block and stops after the queue drains.

```js
class Player extends AudioWorkletProcessor {
  constructor() {
    super()
    this.queue = []
    this.offset = 0
    this.port.onmessage = ({data}) => {
      if (data === null) this.done = true
      else this.queue.push(data)
    }
  }
  process(inputs, outputs) {
    const out = outputs[0][0]
    for (let i = 0; i < out.length && this.queue.length; i++) {
      const block = this.queue[0]
      out[i] = block[this.offset++]
      if (this.offset === block.length) {
        this.queue.shift()
        this.offset = 0
      }
    }
    if (!this.done || this.queue.length) return true
    this.port.postMessage("ended")
    return false
  }
}
registerProcessor("pcm", Player)
```

Call `speak()` from a button click. This example uses a backend reporting
`s16le` and handles a sample split across two network reads.

```js
async function speak() {
  const r = await fetch("http://127.0.0.1:8001/v1/audio/speech", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({input: "Hello. Welcome back.", stream: true, response_format: "pcm"})
  })
  if (!r.ok) throw Error(await r.text())
  const header = key => r.headers.get("X-Arcane-Audio-" + key)
  if (header("Channels") !== "1" || header("Sample-Format") !== "s16le") {
    await r.body.cancel()
    throw Error("Expected mono s16le")
  }
  const ctx = new AudioContext({sampleRate: Number(header("Sample-Rate"))})
  try {
    await ctx.audioWorklet.addModule("./pcm.js")
    const node = new AudioWorkletNode(ctx, "pcm", {outputChannelCount: [1]})
    node.connect(ctx.destination)
    const ended = new Promise(resolve => { node.port.onmessage = resolve })
    let low
    for await (const bytes of r.body) {
      const samples = new Float32Array((bytes.length + Number(low !== undefined)) >> 1)
      let i = 0
      for (const b of bytes) {
        if (low === undefined) low = b
        else {
          samples[i++] = (low + ((b << 24) >> 16)) / 32768
          low = undefined
        }
      }
      if (i) node.port.postMessage(samples, [samples.buffer])
    }
    node.port.postMessage(null)
    await ended
  } finally {
    await ctx.close()
  }
}
```

</details>

## From this checkout

Work from the repository root in Bash. The **nine translation units**
([`scripts/build.sh`](scripts/build.sh); note `ARCHITECTURE.md` still lists 8 pending sync)
link into **one engine**. Eight model files cover Qwen4, Inkling, Qwen3.5, Glimmer,
LFM, MLA, NemoChonk (`nemochonk_tu.cpp`), and `other_models_tu.cpp` (Gemma and DenseGraph).
[`tools/b70_engine.cpp`](tools/b70_engine.cpp) owns the host CLI and worker loop.
The CPU tokenizer builds separately.

<details>
<summary>Locate the files before changing the engine</summary>

![Repository tree showing the distinction between root tools and the engine tools, server, kernels and model sources](../docs/assets/arcane-repo-layout.svg)

**Keep model support in the unified engine.** Extend an existing graph or
[register a new family](ARCHITECTURE.md#adding-a-model-family) in `src/models/`.
Use [shared kernels](include/kernels/) across graphs. See the
[directory map](../DIRECTORY_MAP.md) for tests, receipts and archived experiments.

</details>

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

### Choose a build

| Goal | Script | Output with the examples below |
| --- | --- | --- |
| Iterate on a kernel | [build_dev.sh](scripts/build_dev.sh) | `arcane/build/arcane_dev`, compiled for the device on first use |
| Validate a B70 build | [build.sh](scripts/build.sh) | `arcane/build/b70_engine` and its `arcane` alias, compiled ahead of time for G31 |

### Fast development build

With Intel oneAPI `icpx` and the Level Zero driver, use [build_dev.sh](scripts/build_dev.sh)
for quick iterations. It builds all nine units as portable `spir64`. The driver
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

Key optional server flags on `universal_server.py`: `--vision PATH` for an image projector
GGUF, repeatable `--lora PATH[:SCALE]` for runtime LoRA adapters (e.g.
`ajax-adapter-f32.gguf:1.0` on Ajax-9B), `--auth-token-file PATH` for bearer-token auth
when exposing beyond loopback, and `--model-name NAME` to set the advertised model ID.

With a host C++20 compiler (`CXX_HOST`, default `g++`), the build also produces
`arcane/build/arcane_tokenizer`. This CPU sidecar can encode prompts while the GPU
worker decodes. The CLI detects it beside the engine automatically. The server
checks its vocabulary against the worker's and falls back to the worker on failure.
An active sidecar appears as `"tokenizer": "native-cpu"` in `/health`.

## Diagnostics, security, hybrid preview & IKC v2

- **One unified Win11 portable ZIP:** [`scripts/make_windows_release.ps1`](scripts/make_windows_release.ps1) `-EmbedPythonZip` packages `bin/`, `serve/` (**10/10** Linux parity incl. [`connect_exporters.py`](serve/connect_exporters.py)), embedded `python/` with `._pth`, `cli/b70`, `b70-cli.cmd`, [`tools/contrib_kit.ps1`](../tools/contrib_kit.ps1), and [`tools/gguf_security_preflight.py`](../tools/gguf_security_preflight.py) in a single archive.
- **Safety & doctor:** `b70 doctor --json v2` (and `GET /v1/doctor`) checks drivers, PCIe/WHEA-17 health, and VRAM; `/v1/fit` excludes host-mapped PLE/Engram tables from VRAM; `gguf_security_preflight.py` checks GGUF bounds, EOF polyglots, NFKC spoofing, and Jinja SSTI before loading.
- **Hybrid `Intel B70 + AMD RX 9060 XT` (Win11 experimental preview):** `Qwen3-8B` **`39.88 tok/s`** vs `36.20` solo B70 (`1.102×`, `24/24` exact), `Qwen3-30B-A3B` MoE **`26.77 tok/s`** vs `25.84` (`1.036×`), and `M=64` batched MoE prefill **`1.68×`** (`2.22×` total GPU tracked, `32/32` exact). [Wave G receipt](../results/hybrid-win11-wave-g-split-and-moe-prefill.md)
- **IKC v2 (`1537421400`; current `ikc.pyz` Wave 14 I2 deltas, Apache-2.0 / MIT-0):** [`ikc.pyz` v2.0.0](https://neural.download/ikc/) (**`175,709 B` / `171.6 KiB`**, SHA-256 `5ee54e01ce7509fa3fbbfe7687967008da847ada84e2f6d1b12b56e09bbcabef`, `audit-pack` `XE2001–XE2006` / `IKC006–IKC007` / `NUM001–NUM006` + `apple-metal` + `init` / `--sarif` / `--badge`), zero-`malloc` C99 SDK (`89/89`) + numerics canary (`2,164/2,164`), **`subgroup-528`** canary (`101/101`), and pure C99 **`ikc_iq_lut_ref`** (`516,510/516,510` GCC/Clang, `129,060/129,060` bit-exact vs `llama.cpp e65d5a0c`; archive link pending `main` merge).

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

### Switching sessions over HTTP

For several conversations on a low-VRAM card, use one slot and keep inactive
prefixes on disk. Set `MODEL` to a compatible Dense GGUF as described below.
The same cache options work with `b70 serve` and the direct server.

```bash
python3 arcane/serve/universal_server.py --engine-bin arcane/build/b70_engine \
  --model "$MODEL" --slots 1 --mode lossless --kv f16 --mtp 0 --lookup 0 \
  --prefix-cache-dir "$HOME/.cache/arcane-pckpt" --prefix-cache-max-bytes 536870912
```

Check that `prefix_checkpoint.enabled` is true at `GET /health`. In a second
terminal, send a different ID for each conversation. Resume by sending the
**full history**, including prior assistant answers, with the same ID.

```bash
base=http://127.0.0.1:8001
curl -fsS -i "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -H 'X-Arcane-Session: project-1' \
  -d '{"messages":[{"role":"user","content":"What is a trie?"}],"max_tokens":64}'
```

You can put `"arcane_session":"project-1"` in the JSON body instead. IDs use
1–64 ASCII letters, digits, dots, underscores or hyphens, start with a letter
or digit and cannot end in `.lock`. The response echoes `X-Arcane-Session`.
`X-Arcane-Prefix-Restored` reports the number of rows actually reused, including
on SSE responses. A missing file or changed prefix gives a cold prefill.
The worker saves after successful generation and skips cancelled or failed
requests. Use unconstrained output. Workers without checkpoint support still
serve chat without saving to disk.

To bound the active history as well, add `--ctxkeeper` to `b70 serve` and
route chat through the daemon with a `+ctx` model suffix. Use the JSON
`arcane_session` field on this route because ctxkeeper rebuilds the upstream
request. Its own `X-Ctx-Session` selects conversation history. A rewritten
prompt may no longer match a saved prefix. Use the direct route to inspect
the worker's restore headers.

`POST /v1/sessions/checkpoints` operates on the primary worker. For example,
send `{"action":"delete","id":"project-1"}` to remove one file or
`{"action":"purge"}` to remove all checkpoints. `load` with an ID checks and
stages the file and reports a miss or its metadata. Each generation resets
the worker first, so keep supplying the session ID. `save` with an ID requires
a live sequence with at least two positions. Automatic sessions reset after
saving. Unsupported or unconfigured workers return HTTP 501. Keep the endpoint
and checkpoint directory private because files contain conversation tokens
and callers can delete shared state.

### Exact-prefix checkpoints on disk (Dense `--serve` workers)

The host cache disappears when a worker exits. To unload a worker and pick up a long
prompt later without reading it again
([Issue #416](https://github.com/steveseguin/b70-optimization-lab/issues/416)),
start the worker with a checkpoint directory:

```bash
arcane/build/b70_engine --model "$MODEL" --serve --prefix-cache-dir "$HOME/.cache/arcane-pckpt" \
  [--prefix-cache-max-bytes 536870912]
```

The feature is off unless `--prefix-cache-dir` is given. Without it the worker writes no files
and reports `prefix_ckpt=0`. `--prefix-cache-max-bytes` defaults to 536,870,912 bytes (512 MiB)
and needs `--prefix-cache-dir`. An empty directory, a path that exists but is not a directory, or a
byte budget of 0 or a value that is not an unsigned integer stops the worker with exit status 2.

`@@CAP ... prefix_ckpt=1` appears only when the worker can resume exactly. That requires a Dense
llama, qwen2, qwen3, phi3 or minicpm5 model with no experts, one card, `--slots 1`, `--mode
lossless`, FP16 KV, no image encoder and no drafting or prompt lookup. Any other launch, including
every Inkling worker, which has its own `--cache-save` / `--cache-load` files, reports `prefix_ckpt=0`
and logs the reason on stderr. On such a worker, `PC` answers `@@ERR no_prefix_ckpt`.

| Command | Reply | Effect |
| --- | --- | --- |
| `PC save <id>` | `@@PCOK save <id> positions=<n> bytes=<file> ms=<t> evicted=<k>` | Saves the live sequence minus its last position (`n = cur_pos - 1`, at least 2 positions needed). Replaces an older checkpoint with the same id. |
| `PC load <id>` | `@@PCOK load <id> positions=<n> bytes=<file> ms=<t>` or `@@PCMISS <reason> <t>` | Needs an empty sequence (`R` first). Reads and checks the file, then stages it for the next `F`. The KV cache is not touched and `cur_pos` stays 0. |
| `PC delete <id>` | `@@PCOK delete <id> removed=<0\|1>` | Removes one checkpoint. A later load reports `not_found`. |
| `PC purge` | `@@PCOK purge removed=<n>` | Removes every checkpoint file in the directory. Other files are left alone. |

After `PC load`, send the full prompt with `F <all IDs>`. If the prompt starts with the
saved tokens and has at least one more token, the worker copies the saved rows back to the card
and evaluates only the rest. In that case `@@FED <count> <next> <ms> restored=N eval=M restore_ms=T`
reports `restored` = saved positions and `eval` = count − restored. Any other prompt runs as a normal
cold prefill (`restored=0`). The staged file is used by that one `F` or dropped. `R`, `O`, `J` and a
failed `F` also drop it.

The two times measure different things. `ms` in `@@PCOK load` is reading the file from disk and
checking it. `restore_ms` in `@@FED` is the copy from host memory to the card.

A checkpoint stops one token short of the sequence on purpose. The resumed `F` always evaluates at
least the last prompt token, so the logits and the sampler state come from the model and not from
the file. Greedy and seeded (`S`) output therefore match a cold run of the same prompt.

`@@PCMISS` reasons:

| Reason | Meaning |
| --- | --- |
| `not_found` | No checkpoint with that id. |
| `corrupt` | Truncated file, bad header, checksum mismatch, or token ids outside the vocabulary. |
| `model_mismatch` | Different weights file (size and sampled SHA-256), architecture or hyperparameters. |
| `tokenizer_mismatch` | Different tokenizer or GGUF metadata. |
| `option_mismatch` | Different engine build, prefill path, KV layout, quality mode, RoPE factors, format version or byte order. |
| `ctx_too_small` | The checkpoint does not fit this worker's `--ctx`. |

A load checks everything before it changes any state, so a miss leaves the worker as it was. Ids are
1 to 64 characters from `A-Z a-z 0-9 . _ -` and cannot be `.` or `..`. Other ids, such as
`../x` or `a/b`, are refused with `@@ERR bad_request`. A save that would exceed
`--prefix-cache-max-bytes` by itself returns `@@ERR prefix_ckpt_too_large bytes=<n> max_bytes=<m>`
and leaves the directory unchanged. Otherwise the oldest checkpoints (by modification time; a
load refreshes it) are removed until the new one fits.

The directory is created with mode 0700 if it does not exist. Each checkpoint is one file,
`ckpt_<sha256(id) in hex>.arcpckp`, with mode 0600. It is written to a temporary file and then
renamed, so a crash never leaves a partial checkpoint under its real name. The format (`ARCPCKP1`,
version 1) is a little-endian header followed by the tokens, the FP16 K/V rows and a SHA-256 of the
whole file. The header holds the weights, tokenizer and runtime identities and its own SHA-256. The
tokens and K/V rows use the writer's byte order, which the header records. The engine build is part
of the identity, so rebuilding `b70_engine` turns existing checkpoints into `option_mismatch`. Size
the budget from the KV cost per position. The file stores `4 × n_layers × n_kv_heads × head_dim` bytes
per position, plus 4 bytes for its token id.

## Experimental Arc B580/B570/B50/B60/B65 developer build (Battlemage G21)

> **Honesty status:** Native **Arc B580 (12 GB), Pro B50 (16 GB), Pro B60 (24 GB), and B65 Super (32 GB)** speeds are strictly **`N/A`** until real community silicon receipts land. Run our zero-PII [`contrib_kit.ps1`](../tools/contrib_kit.ps1) helper ([5-minute testing guide](https://neural.download/learn/intel-b580-b50-b60-testing.html)) to contribute verified results.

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
