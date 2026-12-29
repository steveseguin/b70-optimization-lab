# Arcane and B70 lab documentation

Start with the task you want to do. The [lab home](../README.md) has the short
version. The [directory map](../DIRECTORY_MAP.md) explains where code, evidence
and guides live.

## Start here

| I want to… | Read |
| --- | --- |
| Run my first local model | [b70 command guide](../cli/README.md) · [Quickstart](../README.md#60-second-quickstart) · [FAQ](faq.md) |
| Check hardware or operating systems | [Intel GPU support matrix](intel-gpu-support-matrix.md) · [Windows port and validation plan](windows-port-and-validation-plan.md) · [Multiple GPUs](../cli/README.md#multiple-gpus) |
| Connect a client | [Dashboard](../cli/README.md#serve-and-open-the-dashboard) · [Open WebUI](../README.md#connect-open-webui) · [HTTP routes](../arcane/README.md#http-and-multimodal-inputs) |
| Try images or structured replies | [Screenshot walkthrough](faq.md#vision) · [Video and audio](../README.md#multimodal-inputs) · [Constrained JSON example](faq.md#constrained-json) |
| Find a compatible checkpoint | [Arcane models and slots](../arcane/README.md#supported-models) · [Weight formats](../arcane/README.md#weight-formats) · [Model recipes](model-recipes.md) |
| Understand a benchmark | [Arcane charts](#arcane-charts-and-receipts) · [Quality modes](../arcane/README.md#quality-modes) · [Lab scoreboard](../results/scoreboard.md) |
| Build or extend the engine | [Build instructions](../arcane/README.md#from-this-checkout) · [Architecture](../arcane/ARCHITECTURE.md) · [Intel Xe kernel blueprint](intel-xe-kernel-blueprint.md) · [Contributing](../CONTRIBUTING.md) |
| Inspect IKC contracts (internal v0.9) | [IKC consensus plan](ikc-consensus-plan.md) · [Phase 3 Tier B / Q8P spec](ikc-phase3-tierb-q8p-spec.md) · [Wave-73E freeze receipt](../results/ikc-v0.9-internal-wave73e.md) |
| Resume lab work | [Current host state](../CURRENT.md) · [Working rules](../AGENTS.md) · [Model effort index](model-effort-index.md) |

![Arcane request flow from the CLI, HTTP APIs and worker pipe to the model graph, shared kernels and runtime features](assets/arcane-architecture-overview.svg)

The [daemon](../cli/b70_cli/daemon.py) owns the dashboard. The
[Python server](../arcane/serve/universal_server.py) schedules HTTP requests.
The [engine worker](../arcane/ARCHITECTURE.md#worker-pipe-protocol) runs the model.
The diagram describes the current checkout. See the [v2.7.1 release notes](release-notes/arcane-v2.7.1-universal.md)
for what ships in the prebuilt bundle.

## Arcane charts and receipts

A **receipt** is a saved record of a test. Use it to check the model, card
count, settings and input behind a chart. A larger configured context window
alone does not tell you how many tokens the model read.

| Question | Evidence | What to compare |
| --- | --- | --- |
| How fast did v2.0 generate text? | [Release table](../README.md#intel-arc-pro-b70-benchmarks) · [Per-prompt JSON](release-notes/arcane-v2.0-sweep-receipts.json) | One user, fresh process per prompt, three short inputs, 256-token output cap. Compare like weights and modes. |
| How fast is 6× B70 high-concurrency serving? | [Wave-27E report](../results/code-swarm-wave27e.md) · [Wave-27C](../results/code-swarm-wave27c.md) · [Wave-27A](../results/code-swarm-wave27a.md) · [Wave-26Z](../results/code-swarm-wave26z.md) · [Wave-25N](../results/code-swarm-wave25n.md) · [6× code-swarm chart](assets/arcane-six-b70-code-swarm-selected.svg) | Multi-slot / multi-replica `6×` B70 (`192 GiB`) aggregate output and uncached vs shared-repo LCP prompt processing across Waves 25A–27E. |
| What is new in prebuilt Arcane v2.7.1? | [v2.7.1 release notes](release-notes/arcane-v2.7.1-universal.md) · [v2.7.1 lab receipts](release-notes/arcane-v2.7.1-universal-release-receipts.json) · [Wave-62 duet](../results/minimax-h3-duet-wave62.md) · [Wave-63 `--vae-bf16` & `DBlaze-V4`](../results/wave63-minimax-vae-bf16-dblaze-v4.md) | Fixes `#731` tag provenance; ships Wave-62 `1.83×` MiniMax-H3 ping-pong duet (`170.87 s/clip` `6×`), Wave-63 opt-in `--vae-bf16` (`2.55×` `2×` / `2.15×` `6×`, `66.14 dB` PSNR, `-49.9%` weights, strict FP32 default, `56/56` `0/0/0`), LTX 2.5 (`4.95 s` `4×`), and opt-in `dblaze-v4` (`#700`). |
| What was in prebuilt Arcane v2.6? | [v2.6 release notes](release-notes/arcane-v2.6-universal.md) · [v2.6 lab receipts](release-notes/arcane-v2.6-universal-release-receipts.json) · [Wave-38 report](../results/deepseek41-wave38.md) · [Muse Wave-2Z](../results/muse-glimmer-1x-wave2z.md) | DeepSeek-V4.1-Flash-1214 `6×` B70 `s128` wide lossy FP4 KV `1,205–1,248.6 tok/s`, opt-in lossy `--kv fp4` at `256K`–`1M`, `BAL_ROW_CONE=1` default-ON (`P4K` `2,666` / `P8K` `2,976` tok/s in lossy Balanced mode, FP16 KV), and Muse `1×` Lossless `0-ULP` prefill/drafter gains. |
| How do decode and uncached prefill compare across models? | [Multi-model decode & prefill chart](assets/arcane-v2.5-b70-single-decode-prefill-chart.png) · [Benchmarks overview](../README.md#code-swarm-charts) | Single-stream decode (Lossless / Balanced / Speed) and single-request uncached prefill across Waves 20–28A (up to `13,103.9 tok/s` `1×` `P4096` `XeBit4`, `530.4 tok/s` `1×` `c=8` `XeBit4` FP16 / `518.6 tok/s` `UD-Q4_K_XL` wide DFlash-2, and `1,666.2 tok/s` `6×` DeepSeek `P8192`). |
| What happened with long inputs? | [128K filled-context JSON](release-notes/arcane-v1.7e-128k-mla338-win344-receipts.json) · [Filled-context chart](assets/arcane-v2.0-b70-long-context-128k-chart.png) | Wave-17E & Wave-17Q measured `8,192 / 32,768 / 65,536 / 128,000` C++ code tokens cold (`B70_HOST_CACHE=0`, `INK_SNAP=0`, `restored=0`, `--ctx 131072`) across `192` decode steps. |
| How did image processing work? | [Vision and OCR](release-notes/arcane-v1.6s-vit-gdn-receipts.json) · [Chart calculations](../scripts/render_arcane_vision_chart.py) | Match image size, encoder, number of replicas and cold or cached state. |
| What about video and speech? | [Frame-pair checks](release-notes/arcane-v1.6q-video-receipts.json) · [Preprocessing and ASR](release-notes/arcane-v1.6r-preproc-audio-receipts.json) · [Local TTS](release-notes/arcane-v1.9a-local-xpu-tts406-session-ckpt-receipts.json) | Video frame order, image preprocessing, speech transcription and GPU TTS have separate tests. |

<details>
<summary>6× B70 code-swarm and multi-model decode + prefill</summary>

Separate lab runs across Waves 20–38 measure high-concurrency `6×` B70 (`192 GiB` VRAM) multi-replica / `EP=6` aggregate throughput, `1×` uncached `P4096` prefill, wide `c=8` DFlash-2 decode, and single-user decode (`0` new GPU faults).

These six-card results span different workloads, modes, and concurrency; they are not a matched speedup comparison.

![6× B70 aggregate code-swarm decode and prompt-processing throughput](assets/arcane-six-b70-code-swarm-selected.svg)

![Single-user decode and uncached prompt-processing throughput across the B70 model stack](assets/arcane-v2.5-b70-single-decode-prefill-chart.png)

[Wave-27E report](../results/code-swarm-wave27e.md) · [Wave-27C](../results/code-swarm-wave27c.md) · [Wave-27A](../results/code-swarm-wave27a.md) · [Wave-26Z](../results/code-swarm-wave26z.md) · [Wave-25N](../results/code-swarm-wave25n.md) · [Wave-25A baseline](../results/code-swarm-baseline-wave25a.md)

</details>

<details>
<summary>Text decode by model and card count</summary>

8K is the available window and inputs were 48–113 tokens long. Blue denotes Lossless. Orange and green can change the output.

![Combined v2.0 chart across Qwen4-35B-A3B and the flagship multi-model stack](assets/arcane-v2.0-b70-qwen4-chart.png)

[Qwen4 panel](assets/arcane-v2.0-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png) · [Other models](assets/arcane-v2.0-b70-qwen4-chart-flagship-multi-model-stack.png) · [Sweep script](../scripts/bench_arcane_v16_chart_sweep.py)

</details>

<details>
<summary>Filled-context 8K → 128K tests</summary>

Wave-17E (Qwen4 / Inkling 2×/4×) and Wave-17Q (Inkling XMX P512..128K) measured cold input lengths (`8,192`, `32,768`, `65,536`, and `128,000` tokens, `B70_HOST_CACHE=0`, `INK_SNAP=0`, `restored=0`, `--ctx 131072`) with a 192-token pure decode cap in
[arcane-v1.7e-128k-mla338-win344-receipts.json](release-notes/arcane-v1.7e-128k-mla338-win344-receipts.json) and [arcane-v1.7q-inkling2-128k-full-attn-363-receipts.json](release-notes/arcane-v1.7q-inkling2-128k-full-attn-363-receipts.json).
The chart groups results by quality mode, with bar colors representing input length.

![Decode after processing 8,192, 32,768, 65,536 or 128,000 tokens of code](assets/arcane-v2.0-b70-long-context-128k-chart.png)

</details>

<details>
<summary>Vision, OCR and multimodal responses</summary>

- **Top panel.** Blue and gray measure image encoding. Green measures complete
  HTTP turns with two replicas. The units differ.
- **Bottom panel.** Native rows show decode rate and the sum of timed stages.
  The orange helper row derives a rate from a **cached follow-up** using 64
  tokens divided by the warm turn duration. Keep it separate from fresh requests.
- **Footer.** The text describes the [earlier Wave 16P test](release-notes/arcane-v1.6p-vision-receipts.json).
  Use the [Wave 16S records](release-notes/arcane-v1.6s-vit-gdn-receipts.json)
  for the newer image measurements in the bars.

![Vision chart showing encoding, replica throughput, native decode and cached helper timings](assets/arcane-v2.0-b70-vision-multimodal-chart.png)

</details>

## Repository layout

![The top-level repository and an expanded view of arcane, including its own tools and HTTP server](assets/arcane-repo-layout.svg)

Use the [full directory map](../DIRECTORY_MAP.md) to place a change. Extend
[Arcane's model graphs](../arcane/ARCHITECTURE.md#adding-a-model-family) for
new models. Keep model-specific experiments and results with their evidence.

<a id="deployable-baselines-and-current-frontiers"></a>
<a id="minimax-32k-deployable-endpoint"></a>
<a id="qwen36-35b-reference-packet"></a>
<a id="qwen36-27b-int4-autoround"></a>
<a id="qwen36-27b-q8_0-gguf"></a>
<a id="gemma-4-26b-short-decode-and-service-lanes"></a>

## Finding results and lessons

| Step | Where to look |
| --- | --- |
| Identify the exact model and build | [Family coverage](../families/README.md) · [Model effort index](model-effort-index.md) · [Reproducibility map](current-reproducibility-map.md) |
| Decide what you can run | [Package catalog](../packages/README.md) · [Reproduction guides](../repro/README.md) · [Certification levels](reproduction-guide-certification.md) · [Portability checks](portability-replay.md) |
| Verify a claim | [Result packets](../results/README.md) · [Structured data](../data/README.md) · [Patch records](../patches/README.md) · [Experiment notes](../notes/README.md) |
| Design a test | [Optimization guide](model-optimization-guide.md) · [Research workflow](research-workflow-playbook.md) · [Prompt fixtures](../prompts/README.md) · [Long-context research](long-horizon-context-program.md) |
| Find previous designs | [Xe runtime objective](own-xpu-runtime-objective.md) · [Intel Xe kernel blueprint](intel-xe-kernel-blueprint.md) · [Early inventory](../experiments/own-xpu-runtime/README.md) · [Qwen3.8 runtime](own-runtime.md) · [SC117 review](sc117-engine-review.md) |

The [lab navigator](../tools/lab_navigator.py) and [evidence reader](../tools/lab_evidence.py)
index passages at a specific revision. Follow their citations for caveats.
For retention decisions, use the [cleanup audit](../audits/repository-cleanup/README.md).

## Model lane entry points

These records cover multiple runtimes and dates. A historical runbook describes
how a system was operated. [CURRENT.md](../CURRENT.md) records current host state.

| Model | Results and methods | Replay and context |
| --- | --- | --- |
| Muse-Glimmer-30B | [Q8/WOQ result](../results/muse-glimmer-30b-q8-woq-b70/README.md) | [Standalone replay](../repro/muse-glimmer-30b-q8-woq-b70-100tps-20260813/README.md) |
| Laguna S 2.1 | [Handoff](../experiments/laguna-s-2.1-xpu-b70/RESUME.md) · [Qualified packet](../results/laguna-s-2.1-int4-b70/README.md) | [Standalone replay](../repro/laguna-s-2.1-int4-b70-125tps-20260731/README.md) · [Earlier replay](../repro/laguna-s-2.1-int4-b70-102tps-20260726/README.md) |
| Gemma 4 | [26B Q8 packet](../results/gemma4-26b-a4b-q8-b70/README.md) · [Handoff](../results/gemma4-26b-a4b-q8-b70/HANDOFF.md) | [Q8 runbook](gemma4-26b-q8-service-runbook.md) · [12B INT4 research](../experiments/gemma4-12b-int4-autoround-vllm/README.md) |
| Qwen3.6 | [Family map](qwen36-research-map.md) · [27B INT4 history](../results/qwen36-27b-autoround-int4-b70/README.md) · [35B Quark](../results/qwen36-35b-quark-int8-b70/README.md) | [27B historical replay](../repro/qwen36-27b-autoround-int4-b70/README.md) · [Independent validation](../experiments/qwen36-27b-autoround-int4-b70/validation-20260815/README.md) |
| Qwen3.8 | [27B INT4 research](../repro/qwen38-27b-autoround-int4-b70/README.md) · [Flash-Next closeout](../results/qwen38-flash-next-fp8-b70/CLOSEOUT-20260913.md) | [Exact-GDN recipe](../repro/qwen38-flash-next-fp8-tp4-mtp1-exactgdn-b70-47tps-20260913/README.md) · [Older experimental snapshot](../repro/qwen38-flash-next-fp8-tp4-mtp3-b70/EXPERIMENTAL-SNAPSHOT-20260831.md) |
| DeepSeek V4 Flash | [Investment plan](../plans/2026-07-13-deepseek-v4-flash-b70-investment-gated-plan.md) | [Paused K160 result](../results/deepseek-v4-flash-k160-b70/README.md) |
| MiniMax M2.7 | [Historical four-card deployment](b70-minimax-ubuntu24-deployment.md) | [Single-user runbook](minimax-production-c1-service.md) · [Model switching](model-slot-switching.md) |

<details>
<summary>Measurement corrections and negative results</summary>

- **Laguna** · [Timing window correction](../experiments/laguna-s-2.1-xpu-b70/notes/2026-07-26-throughput-window-accounting-correction.md) · [KV precision decision](../experiments/laguna-s-2.1-xpu-b70/notes/2026-07-26-kv-cache-precision-decision.md) · [Lessons from the campaign](../experiments/laguna-s-2.1-xpu-b70/notes/2026-07-26-campaign-transfer-ledger.md)
- **Qwen3.6 27B INT4** · [Dependency closeout](../notes/2026-08-17-qwen36-int4-input-dependency-closeout.md) · [RMSNorm investigation](../notes/2026-08-17-qwen36-int4-batch-invariant-rmsnorm-closeout.md) · [Determinism and suite correction](../notes/2026-08-18-qwen36-int4-determinism-speed-tradeoff.md)

</details>

## Hardware coverage

The lab's six-card host previously had two B70s. Its other host has four.
Use the card count, topology and host memory recorded **with each run**.
See [host facts](../AGENTS.md#host-facts), [ECC and usable VRAM](b70-ecc-and-vram.md),
[PCIe topology](pcie-topology-and-llm-inference.md) and the [GPU comparison](gpu-comparison-local-ai.md).

## Community and operations

| Topic | References |
| --- | --- |
| Getting involved | [Contribution guide](../CONTRIBUTING.md) · [Verification](contribution-verification.md) · [Community submissions](../community/README.md) · [Review process](../MANAGER.md) |
| Research leads | [Model intake](../model-intake/README.md) · [External projects](../suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory) · [Intel feedback](feedback-for-intel.md) |
| Lab machines | [Storage paths](reference-lab-storage.md) · [Host stability](host-stability-and-fault-diagnosis.md) · [Local operations](local-ops.md) |
| Reporting results | [LocalMaxxing submissions](localmaxxing.md) · [Publication standard](recipe-publication-standard.md) · [Distribution roadmap](model-distribution-and-packaging-roadmap.md) · [Disclaimer](../DISCLAIMER.md) |

### Build photos

The [community gallery](community-results.md#build-photos) shows how to document
slot order, risers, airflow and cooling alongside a run.

### Community links

[Maintainer](https://steveseguin.com) · [Build notes](https://x.com/xyster) · [LocalMaxxing profile](https://localmaxxing.com/user/steveseguin)

## How to help

Reproduce a recipe on a different system, add a quality check or document a
failure. Include exact commands, the model and quantization, driver and runtime,
card count, inputs, output limits, cache settings and logs.

## Writing future docs

Name the audience and the status of the work. Link the exact result and receipt
for every performance claim. Keep procedures with the relevant recipe, dated
observations in [notes](../notes/) and cross-model lessons in the
[research playbook](research-workflow-playbook.md).
