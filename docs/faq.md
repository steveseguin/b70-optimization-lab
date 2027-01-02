# Arcane and Intel Arc Pro B70 FAQ

Arcane is the lab's inference engine for Intel GPUs. The
[quickstart](../README.md#60-second-quickstart) runs Qwen3.5-4B on one
B70. Already have weights? The
[b70 guide](../cli/README.md#download-weights-or-use-a-local-file) explains
how to point the CLI at a local checkpoint.

[Setup](#setup) · [Multiple GPUs](#multiple-gpus) · [Vision](#vision) · [Constrained JSON](#constrained-json) · [Benchmarks](#benchmarks) · [Older recipes](#older-recipes)

## Setup

### What do I need to run Arcane?

The [prebuilt v2.11 bundle](release-notes/arcane-v2.11-universal.md) targets
Intel Arc Pro B70 on Ubuntu 24.04 x86-64. It includes the Intel runtime
libraries. Install the GPU driver with Level Zero, Python 3 and curl.
You only need the oneAPI compiler if you build the engine yourself.
For driver or GuC warnings, follow the [Linux checks](../cli/README.md#check-the-intel-driver-and-firmware).

After [installing the CLI](../cli/README.md#install), check the machine
and the model before loading any weights.

| Command | What to look for |
| --- | --- |
| `b70 doctor` | GPU indices, busy cards, driver, Level Zero and free disk space |
| `b70 list` | Model IDs and locally discovered weights |
| `b70 info qwen3.5-4b --ctx 8k` | Estimated memory per card and the path to any image projector |

A B70 has **32 GB of video memory**. Leave room for the context, any companion
weights and runtime workspace. Run `info` again after downloading the model
to use local file sizes. See [usable VRAM and ECC](b70-ecc-and-vram.md).

### Can I run Arcane on Windows?

Yes, as a **preview**. [Arcane Desktop](https://neural.download/windows/) lets you
chat with a local model and ask about your documents. It was tested on a
Core Ultra 7 265K's built-in graphics. A B70 on Windows 11
[ran Gemma 4](../results/win11-b70-vmm-smoke-and-envelope-ai5090.md) with a build from `main`,
but no release has a Windows engine bundle yet, and the v2.11 bundle above is for Linux only. To test or build the
port, follow the [Windows port and validation plan](windows-port-and-validation-plan.md).

### What about other Intel GPUs?

Check the [Intel GPU support matrix](intel-gpu-support-matrix.md) for your
exact card. The B70 build targets Battlemage G31. The B60, B50, B580 and
B570 use the [experimental G21 build](../arcane/README.md#experimental-arc-b580b570-developer-build-battlemage-g21).
Hardware detection alone doesn't establish that a model runs correctly.

### What does “9-TU” or “7-TU” mean?

A **translation unit** is a source file compiled with its included headers.
The current Arcane build links nine of them into **one engine**. Eight contain
model code. The ninth handles command-line arguments and the worker loop.
Older notes say 7-TU because the engine had fewer parts then.
The optional CPU tokenizer builds separately.

You can run any supported model with the same engine. For the file list and
how Arcane selects a model, see [dispatch and translation units](../arcane/ARCHITECTURE.md#dispatch-and-translation-units).

### Should I use `b70 run` or `b70 serve`?

Use `b70 run` for terminal chat. Type `/exit` to free the worker.
Use `b70 serve` for a browser or an API client. To try it, download
Qwen3.5-4B, then start the server in a terminal and leave it open.

```bash
b70 pull qwen3.5-4b
b70 serve qwen3.5-4b --port 8001
```

| On the same machine | What you'll find |
| --- | --- |
| [Dashboard](http://127.0.0.1:8001/ui) | Chat, model controls and a media test |
| [Health](http://127.0.0.1:8001/health) | Worker status, active settings and capabilities |
| [Models](http://127.0.0.1:8001/v1/models) | Model IDs for [API requests](../README.md#try-the-apis) |

The default address is local to your machine. If health says `idle`, the
daemon is running without an active model. Press **Ctrl+C** in the server
terminal to stop. Closing the browser leaves the server running.

## Multiple GPUs

### Do four B70s act like one 128 GB card?

Each GPU has its own 32 GB. **Tensor parallelism** splits a compatible model
across cards. **Replicas** load independent copies so several requests can
run at once. Each copy must fit on its assigned cards.

Choose one of these launches after checking the GPU indices with `b70 doctor`.

| Goal | Example |
| --- | --- |
| Split one model across two cards | `b70 serve qwen3.5-4b --cards 0,1` |
| Use host RAM for transfers between those cards | `b70 serve qwen3.5-4b --cards 0,1 --no-p2p` |
| Run one copy per card | `b70 serve qwen3.5-4b --replicas 2 --replica-cards '0;1'` |

Keep the quotes around `'0;1'`. Check `cards`, `tp` and `replica_status` at
`/health` to see what loaded. A **slot** holds one sequence within a worker.
Only some models can process several slots together. See the
[model limits](../arcane/README.md#supported-models) and
[multi-GPU CLI examples](../cli/README.md#multiple-gpus).

### Should I use one, two or four cards?

Start with one if the model and context fit. For a larger model, check
`b70 info qwen3.5-4b --cards 0,1 --ctx 8k` with your model ID and intended
context. For simultaneous users, compare replicas with batching on one card.

More cards also mean more heat, fan noise and communication between GPUs.
Check slot spacing, airflow and [PCIe topology](pcie-topology-and-llm-inference.md).
A faster link alone doesn't tell you how fast a single answer will arrive.

## Vision

### How do I give the model a screenshot?

A **projector** connects a vision encoder to the language model. Download
the matching file with the weights, then start a one-slot server. Stop any
previous server on port 8001 first.

```bash
b70 pull qwen3.5-4b --vision
b70 serve qwen3.5-4b --slots 1 --port 8001
```

With Pillow installed, drop a screenshot into **Multimodal Quick-Test** on
[the dashboard](http://127.0.0.1:8001/ui). Ask it to read a specific label.

### Why can I chat but get an error when I attach an image?

1. Run `b70 info qwen3.5-4b` and check **Vision mmproj**. For a local GGUF,
   put the matching `mmproj-*.gguf` beside the weights.
2. Check `capabilities.vision` at `/health` for native support. The top-level
   `vision` field names the loaded projector. The CLI automatically attaches
   a compatible local file for one slot unless you pass `--no-vision` or
   select a vision helper.
3. For a text-only model, a [vision helper](../arcane/README.md#images-and-video)
   can send recognized text or a description to the model. Check
   `vision_helper` at `/health`.

For clips and speech, use the [current engine and server](../arcane/README.md#use-your-build-with-b70).
Check `native_video` for video support and `audio_helper` for transcription.
See [media request examples](../arcane/README.md#http-and-multimodal-inputs).

## Constrained JSON

### Can I require specific fields in the answer?

Yes, with Arcane v2.0 or newer (or a [matching source build](../arcane/README.md#use-your-build-with-b70))
and a worker that reports **`capabilities.json_schema` as `true`** at `/health`.
The CLI's `--json` option formats
command output such as `b70 info qwen3.5-4b --json`.

For example, this OpenAI chat request requires a single string field named
`city`. The worker restricts which tokens it can generate as it writes the answer.

```bash
curl -fsS http://127.0.0.1:8001/v1/chat/completions --json @- <<'JSON'
{
  "model": "qwen3.5-4b",
  "messages": [{"role": "user", "content": "What is the capital of Canada?"}],
  "max_tokens": 64,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "capital",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }
  }
}
JSON
```

Check `choices[0].finish_reason` before parsing `choices[0].message.content`.
A value of `length` means the JSON may be incomplete. Allow more output tokens
or shorten the prompt if the context is full. A schema controls the shape of
the answer. You still need to check the facts.

### Why did the server reject my schema?

Arcane supports a subset of JSON Schema. Start with `type`, `properties` and
`required`. Leave thinking off. The server rejects `strict: false` and
unsupported keywords such as `pattern` and `$ref`. If any object will do, use
`"response_format": {"type": "json_object"}` in OpenAI chat.
See [formats for OpenAI, Ollama and Anthropic](../arcane/README.md#constrained-json).

## Benchmarks

### Which speed number matters for my use case?

| If you care about… | Compare |
| --- | --- |
| Waiting for an answer to start | Time to first token at the same prompt length |
| Reading a long document | Prefill rate in fresh prompt tokens per second |
| Watching one answer stream | Decode rate in generated tokens per second after the first token |
| Serving several users | Aggregate output rate and latency per user at the same concurrency |

Total throughput can include both prompt and output tokens. Compare the same
checkpoint, quantization, actual input length and cache state. An 8K window
can hold a short prompt. The [v2.0 sweep](../README.md#intel-arc-pro-b70-benchmarks)
used 48–113 input tokens. [Long-context and cached tests](README.md#arcane-charts-and-receipts)
measure different workloads.

### What is a quality gate?

It's a test the output must pass before a speed result counts. For an exact
comparison, use **Lossless**, the default. It keeps a 16-bit KV cache and
checks draft tokens with the target model. Compare token IDs against plain
decoding of the same weights. [Balanced and Speed](../arcane/README.md#quality-modes)
can change the output.

## Older recipes

### Why do some guides mention vLLM, four cards and 512 GB of disk?

The [historical MiniMax M2.7 INT4 deployment](b70-minimax-ubuntu24-deployment.md)
used the vLLM serving engine with four B70s. Its disk budget covered weights,
caches and a large native build. The [16 GB host](b70-minimax-ubuntu24-deployment.md#why-16-gb-ram-is-still-possible)
relied on SSD swap during compilation. The [Arcane quickstart](../README.md#60-second-quickstart)
uses a prebuilt runtime and one card.

### Why do I see both port 8000 and port 8001?

The [MiniMax service](minimax-production-c1-service.md) used port 8000.
For the Arcane examples above, point OpenAI clients at
`http://127.0.0.1:8001/v1` and Ollama clients at `http://127.0.0.1:8001`.
Each server implements its own [set of API routes](../arcane/README.md#http-and-multimodal-inputs).

### Why do the MiniMax notes show 83, 89 and 94 tokens per second?

The [512-input, 1,536-output comparison](b70-minimax-ubuntu24-deployment.md#throughput-interpretation)
recorded 83.17 and 89.314 output tokens per second on different systems.
The 94 figure came from a shorter structured-output test with different
accounting. The [PCIe measurements](pcie-topology-and-llm-inference.md)
explain why the cross-host comparison can't isolate the effect of the link.

## How can I help without a speed record?

Reproduce a result, test a different Intel GPU or report a failure. Include
the model and quantization, hardware, driver, runtime, commands, input and
output lengths, quality checks and logs. See [how to contribute](../CONTRIBUTING.md)
and [community reports](../community/README.md#field-report-index).
