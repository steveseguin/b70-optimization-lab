# Directory map

- **Run a model** with the [b70 guide](cli/README.md) and [FAQ](docs/faq.md).
- **Change inference** in [arcane/](arcane/README.md).
- **Check a number** in the [release receipts](docs/release-notes/) or the [result index](results/README.md).

![Repository tree with the Arcane engine expanded. The CLI lives at the root, while the HTTP server lives under arcane.](docs/assets/arcane-repo-layout.svg)

[Engine and CLI](#engine-and-cli) · [Experiments](#experiments-and-evidence) · [Guides](#guides-and-distribution) · [Lab tools](#lab-tools-and-operations) · [History](#history-and-compatibility) · [Full inventory](#list-every-tracked-directory)

## Engine and CLI

> **Extend the shared engine.** Start with the closest graph in
> [arcane/src/models/](arcane/src/models/). Keep one engine, one worker protocol
> and one HTTP server. Share loaders, GPU kernels and runtime code across models.

For a new family, implement the [ModelGraph interface](arcane/src/models/model_graph.hpp),
register its [factory](arcane/src/models/model_factories.hpp) and connect dispatch.
If you add a [translation unit](arcane/ARCHITECTURE.md#dispatch-and-translation-units),
keep the source lists in [build.sh](arcane/scripts/build.sh),
[build_dev.sh](arcane/scripts/build_dev.sh), [CMake](arcane/CMakeLists.txt)
and the [Windows build script](arcane/scripts/build_windows.ps1) in sync.
Follow the [model checklist](arcane/ARCHITECTURE.md#adding-a-model-family)
for tokenizer, chat, capabilities and token checks. A model-specific **result folder**
is a good place for evidence. A second inference tree there would split maintenance.

| If you need to change… | Work here |
| --- | --- |
| The command you type | [cli/](cli/) contains the executable and CLI tests. [cli/b70_cli/](cli/b70_cli/) handles arguments, model discovery, hardware checks, downloads and launch plans. |
| The browser dashboard or model switching | [daemon.py](cli/b70_cli/daemon.py) owns the public port and [dashboard.py](cli/b70_cli/dashboard.py) supplies `GET /ui`. |
| HTTP requests, streaming or batching | [arcane/serve/](arcane/serve/) contains the Python server, speech helper and HTTP tests. [legacy_inkling2/](arcane/serve/legacy_inkling2/) preserves the older adapter. There is no top-level `serve/`. |
| The engine command or worker pipe | [arcane/tools/](arcane/tools/) contains the C++ entry point, argument parser, tokenizer executable and replay tools. Root [tools/](tools/) serves the whole lab. |
| Model execution | [arcane/src/](arcane/src/) dispatches checkpoints. [src/models/](arcane/src/models/) contains graph implementations, factories, drafters and model-specific encoders. |
| Shared code | [arcane/include/](arcane/include/README.md) documents the header library. [loaders/](arcane/include/loaders/) reads weights and tokenizers. [runtime/](arcane/include/runtime/) manages devices, memory, peer transfers and prefix snapshots. |
| GPU operations | [arcane/include/kernels/](arcane/include/kernels/) groups reusable kernels by operation. See the table below and the [Intel Xe kernel blueprint](docs/intel-xe-kernel-blueprint.md) for the cross-engine kernel contract and graduation gates. |
| Building and bundling | [arcane/scripts/](arcane/scripts/) builds, packages and lints the engine. [arcane/share/](arcane/share/) holds runtime data. `arcane/build/` is local output. |
| Correctness and timing | [arcane/tests/](arcane/tests/) contains CPU and GPU checks. [arcane/benchmarks/](arcane/benchmarks/) measures vision and video. |

### Shared kernels

All paths below start at `arcane/include/kernels/`. Put model-specific sequencing in the graph.

| Folder | Operations |
| --- | --- |
| [attention/](arcane/include/kernels/attention/) | Attention, including multi-head latent attention |
| [dpas/](arcane/include/kernels/dpas/) | Matrix and vector products, vision preprocessing and transformer operations |
| [moe/](arcane/include/kernels/moe/) | Mixture-of-experts routing and expert computations |
| [norm_hc/](arcane/include/kernels/norm_hc/) | Normalization and hyper-connections |
| [quant/](arcane/include/kernels/quant/) | Quantized weight formats and arithmetic |
| [sampling/](arcane/include/kernels/sampling/) | Token selection, sampling and [JSON constraints](arcane/README.md#constrained-json) |
| [ssm/](arcane/include/kernels/ssm/) | Recurrent operations including Gated DeltaNet |

## Experiments and evidence

For a run, write down **what changed** in a note, keep **what happened** in the data,
and link the two. Preserve the checkpoint, quantization, build, cards, prompt and
output lengths, cache policy and quality check with the measurement.

| Directory | What belongs here |
| --- | --- |
| [model-intake/](model-intake/) | Candidate checkpoints, pinned revisions and download plans. Weights stay outside Git. |
| [suggestions/](suggestions/) | Leads and proposals. [findings/](suggestions/findings/) indexes outside sources. |
| [plans/](plans/) | Proposed experiments and criteria for deciding what to try next. |
| [experiments/](experiments/) | Research by lane. A lane can have its own `scripts/`, `data/`, `notes/`, patches, handoff and negative-result ledger. See the [closeout template](experiments/CLOSEOUT-TEMPLATE.md). |
| [benchmarks/](benchmarks/) | Standalone lab probes, including MiniMax operator comparisons. |
| [prompts/](prompts/) | Reusable prompt fixtures and quality checks. |
| [notes/](notes/) | Dated lab journal, decisions, failures and the [Arcane tracker](notes/2026-12-06-master-tracker-and-north-star.md). |
| [data/](data/) | Structured measurements, payloads, logs and submission responses. Each run directory keeps its inputs and outputs together. See [ideal inference profiles](data/ideal-profiles/) for modeled budgets. |
| [patches/](patches/) | Source deltas and snapshots needed to replay a particular result. |
| [results/](results/) | Reviewed model packets, scoreboards and closeouts. Check each packet's scope and status. |
| [community/](community/) | Outside contributions and [field reports](community/field-reports/). Keep original attribution and distinguish lab reruns. |
| [claims/](claims/) | One record per performance claim, with identity and verification outcome. |
| [audits/](audits/) | [Efficiency](audits/efficiency/), [publication completeness](audits/public-closure/) and [repository retention](audits/repository-cleanup/) reviews. |

## Guides and distribution

| Directory | What belongs here |
| --- | --- |
| [docs/](docs/README.md) | Guides, FAQ and operating notes. [assets/](docs/assets/) includes charts, diagrams and [build photos](docs/assets/build-photos/). [release-notes/](docs/release-notes/) pairs releases with receipts. [requests/](docs/requests/) tracks follow-ups. |
| [repro/](repro/) | Replay steps, manifests and scripts per configuration. Check the [certification level](docs/reproduction-guide-certification.md) before starting. |
| [packages/](packages/) | Per-package manifests that connect user instructions to evidence, plus the catalog. |
| [families/](families/) | Model lineage, quantizations and coverage across configurations. |
| [models/](models/) | Generated model pages and [card images](models/cards/). Downloaded model weights live elsewhere. |
| [learn/](learn/) | Educational pages and their [illustrations](learn/assets/). |
| [drafts/](drafts/) | Issue and release text under preparation. |
| [downloads/](downloads/) | Retained [developer source bundles](downloads/own-engine/) and their verification files. |

## Lab tools and operations

| Directory | What belongs here |
| --- | --- |
| [scripts/](scripts/) | Installer, shared test harnesses, chart renderers and submission helpers. [tests/](scripts/tests/) checks scripts. [disk-archive-20260919/](scripts/disk-archive-20260919/) records an earlier storage migration. |
| [tools/](tools/) | Repository validators, page builders, evidence search and [tests](tools/tests/). [container-packet/](tools/container-packet/), [ctxkeeper/](tools/ctxkeeper/), [agentbench/](tools/agentbench/) and [freeagent/](tools/freeagent/) have their own tooling. |
| [tests/](tests/) | Cross-tree regression checks, including Gemma KV behavior. Put Arcane-specific tests in [arcane/tests/](arcane/tests/). |
| [configs/](configs/) | [Model slots](configs/model-slots/), [MoE tuning](configs/moe/) and [vLLM settings](configs/vllm/). |
| [deploy/](deploy/) | Historical [systemd service definitions](deploy/systemd/) and per-host overrides. |
| [systemd/](systemd/) | Host-level units and device rules preserved with lab records. |
| [worker/](worker/) | Separate coding assistant experiment with [tasks](worker/tasks/), [profiles](worker/profiles/) and [acceptance checks](worker/acceptance/). Arcane's inference worker lives in [arcane/tools/](arcane/tools/). |
| [.agents/](.agents/) | Repository [skills](.agents/skills/) for review and publication. |
| [.github/](.github/) | [Issue templates](.github/ISSUE_TEMPLATE/) and [CI workflows](.github/workflows/). |

## History and compatibility

| Directory | Why it is here |
| --- | --- |
| [archive/](archive/) | The [legacy Xe runtime](archive/own-xpu-runtime-legacy/ARCHIVED.md) keeps earlier implementations, experiments and ledgers for replay. |
| [option4-decoder/](option4-decoder/) | Earlier command-graph and Level Zero decoder experiments with their own source, tools and tests. |
| [prototypes/](prototypes/) | Isolated proof-of-concept code such as the [Q4_0 ESIMD probe](prototypes/q4_0_esimd_probe/). |

Old links under [experiments/own-xpu-runtime/](experiments/own-xpu-runtime/) still resolve.
`b70-engine` points to [arcane/](arcane/), `shared/` links to current headers,
and the older model trees point into the archive. Use the canonical paths above for new work.

[CURRENT.md](CURRENT.md) records host state. Read [AGENTS.md](AGENTS.md) and
[CONTRIBUTING.md](CONTRIBUTING.md) before operating lab hardware.

## List every tracked directory

The tables cover every top-level directory and group repeated run, package and
archive subtrees by purpose. To list every nested path in **your checkout**, run
this read-only command from the repository root. It excludes local caches, build
output and Git internals, and lists symlinks only through their tracked targets.

```bash
git ls-files -z | python3 -B -c '
import os, sys
from pathlib import PurePosixPath
files = (os.fsdecode(p) for p in sys.stdin.buffer.read().split(b"\0") if p)
dirs = {str(d) for path in files for d in PurePosixPath(path).parents if d.parts}
print("\n".join(sorted(dirs)))
'
```
