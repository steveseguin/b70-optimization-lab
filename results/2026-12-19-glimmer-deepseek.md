# Glimmer 1.5 and DeepSeek Flash 1214 on Intel Arc Pro B70

**19 December 2026 UTC · Arcane source build · one chat at a time**

**Update, 20 December:** after five more exact changes, Glimmer replies at **63.19 tokens/s on one B70, 100.28 on two and 131.92 on four**, with every output token unchanged. See [Glimmer measured again](#glimmer-measured-again-on-20-december). The rest of this summary describes the 19 December run.

Muse Glimmer 1.5 30B with its DFlash-2 draft replied at **55.34 tokens/s on one B70, 69.24 on two and 87.95 on four**. The target model alone ran at 29.41, 42.22 and 53.93, so the draft made replies 88%, 64% and 63% faster. DeepSeek V4.1 Flash 1214 in UD-IQ2_XXS on six B70s, with every expert on the cards, went from 32.26 to **48.55 tokens/s** with its DSpark draft (+50.5%).

All of these are Lossless results with an uncompressed FP16 KV cache. In every layout, both assisted workers and a second target-only worker matched the first target-only worker on every output token. The 72,009 comparisons include 48,006 IDs from the two assisted runs and 24,003 from the repeat target-only run. These counts include stop IDs.

We hold the DeepSeek layouts that stream experts from host memory or NVMe: IQ2 on one, two and four cards, and Q3 on four and six. Assisted runs on two of those layouts diverged from target-only output. [Checks](#checks) explains what we found and fixed, and what remains.

## Glimmer measured again on 20 December

After this page's first measurement, five exact changes made Glimmer faster: [shared launches](../notes/2026-12-19-muse-glimmer-15-shared-launches.md), [fewer launches per layer](../notes/2026-12-19-muse-glimmer-15-fused-launches.md), the [output head split](../notes/2026-12-19-muse-glimmer-15-head-split.md), the [split draft model](../notes/2026-12-19-muse-glimmer-15-draft-split.md) and [verification tiles sized to one wave](../notes/2026-12-19-muse-glimmer-15-row-tiles.md). We ran the same twelve tasks and checks again on 20 December, with the same protocol, weights and worker order. Every output token, stop and draft counter matched the 19 December run on one, two and four cards. The README and site tables now show these Glimmer rows. The DeepSeek row is unchanged. Later that day we ran the suite again with an [adaptive draft depth](../notes/2026-12-20-muse-glimmer-15-draft-depth.md), with the same tokens. It raised the first-100-token rate by 1.1% to 5.8% but did not make whole replies faster, so the default and these rows stay at depth 3.

| Model and cards | Target alone, Dec 19 → Dec 20 | Change | With draft, Dec 19 → Dec 20 | Change | 12 tasks with draft, seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer Q4_K × 1 | 29.41 → 31.54 | +7.2% | 55.34 → 63.19 | +14.2% | 145.93 → 128.92 |
| Glimmer Q4_K × 2 | 42.22 → 48.45 | +14.8% | 69.24 → 100.28 | +44.8% | 115.74 → 81.74 |
| Glimmer Q4_K × 4 | 53.93 → 66.36 | +23.0% | 87.95 → 131.92 | +50.0% | 90.91 → 61.51 |

The draft accepted the same 43.9% of its proposals as before. The speedup comes from shorter steps, not better guesses. Prompt reading changed by −0.8% to +0.4%.

The engine was built from [`f67031eb22`](https://github.com/steveseguin/b70-optimization-lab/tree/f67031eb2216a5db2ed1c6193bb763b5a852d140). The reports record `22accceb10` as the checkout, which changed only notes. The engine SHA-256 was `cdd549ddedca15f26792b83dc3d480d62a59fe8fdce1e4153ae6ce4118f46941`. The [identity record](../data/2026-12-20-glimmer-lossless/identity.json) pins the weights, scripts and report hashes. The four-card HTTP check passed on the same engine ([record](../data/2026-12-20-glimmer-lossless/muse_4_http.json)).

| Model and cards | Target runs | Draft runs | Mean target → draft | Gain |
| --- | ---: | ---: | ---: | ---: |
| [Glimmer Q4_K × 1](../data/2026-12-20-glimmer-lossless/muse_1_suite.json) | 31.53 / 31.54 | 63.21 / 63.17 | 31.54 → 63.19 | +100.4% |
| [Glimmer Q4_K × 2](../data/2026-12-20-glimmer-lossless/muse_2_suite.json) | 48.45 / 48.46 | 100.29 / 100.26 | 48.45 → 100.28 | +107.0% |
| [Glimmer Q4_K × 4](../data/2026-12-20-glimmer-lossless/muse_4_suite.json) | 66.45 / 66.26 | 131.68 / 132.15 | 66.36 → 131.92 | +98.8% |

| Model and cards | Target tokens/s | Draft tokens/s | Target first token | Draft first token |
| --- | ---: | ---: | ---: | ---: |
| [Glimmer Q4_K × 1](../data/2026-12-20-glimmer-lossless/muse_1_quality.json) | 506.9 | 488.1 | 1,010 ms | 1,049 ms |
| [Glimmer Q4_K × 2](../data/2026-12-20-glimmer-lossless/muse_2_quality.json) | 743.8 | 719.0 | 689 ms | 712 ms |
| [Glimmer Q4_K × 4](../data/2026-12-20-glimmer-lossless/muse_4_quality.json) | 949.4 | 901.7 | 540 ms | 568 ms |

| Model and cards | Output tokens | Stops | 12 tasks, seconds (target / draft) | Load, s | Per card, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer Q4_K × 1 | 6,012 | 1 | 195.07 / 128.92 | 7.7 | 17.2–17.2 |
| Glimmer Q4_K × 2 | 6,012 | 1 | 127.11 / 81.74 | 9.6 | 9.2–9.8 |
| Glimmer Q4_K × 4 | 6,012 | 1 | 92.86 / 61.51 | 11.5 | 5.4–6.3 |

| Model and cards | IDs compared | Quality IDs observed | Draft tokens accepted | Answer checks |
| --- | ---: | ---: | ---: | ---: |
| Glimmer Q4_K × 1 | 18,039 | 1,568 | 43.9% | Pass |
| Glimmer Q4_K × 2 | 18,039 | 1,568 | 43.9% | Pass |
| Glimmer Q4_K × 4 | 18,039 | 1,568 | 43.9% | Pass |

The sections below describe the 19 December measurement.

## What the speeds measure

We ran the [same twelve tasks](../repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json) in their published order, including code review, analysis and long-form writing. For every layout we started four separate workers in target-only, assisted, assisted, target-only order. All used greedy Lossless mode, uncompressed FP16 KV, an empty prompt cache and one slot. Every request started with a reset. Each worker evaluated every prompt token. Glimmer ran at low reasoning effort. DeepSeek ran in chat mode with thinking disabled. We checked the input against the server's chat format before timing.

A draft model proposes tokens. The target checks them and replaces the first wrong proposal. We compared each output ID and any stop ID with the first target-only worker. The [measurement index](../data/2026-12-19-arcane-lossless/identity.json) records the exact weights, compiler output digest, test sources, task categories and revision. These results belong to that build. The packaged Arcane v2.3 release predates the Glimmer 1.5 implementation.

### Reply speed

The paired columns show both worker runs in tokens/s. We divided 99 by the seconds between arrivals of output tokens 1 and 100 at the worker pipe. Tokens that arrived in the same burst share a timestamp. The count includes generated reasoning and control tokens. We took the median within each of six task categories and the median of those six values. This gives equal weight to categories with one, two or three tasks. Gain compares the arithmetic means of two workers in each condition.

| Model and cards | Target runs | Draft runs | Mean target → draft | Gain |
| --- | ---: | ---: | ---: | ---: |
| [Glimmer Q4_K × 1](../data/2026-12-19-arcane-lossless/muse_1_suite.json) | 29.41 / 29.41 | 55.27 / 55.41 | 29.41 → 55.34 | +88.2% |
| [Glimmer Q4_K × 2](../data/2026-12-19-arcane-lossless/muse_2_suite.json) | 42.13 / 42.31 | 69.32 / 69.17 | 42.22 → 69.24 | +64.0% |
| [Glimmer Q4_K × 4](../data/2026-12-19-arcane-lossless/muse_4_suite.json) | 53.71 / 54.15 | 87.97 / 87.94 | 53.93 → 87.95 | +63.1% |
| [DeepSeek IQ2 × 6](../data/2026-12-19-arcane-lossless/iq2_6_suite.json) | 32.28 / 32.24 | 48.61 / 48.49 | 32.26 → 48.55 | +50.5% |

We let the model stop naturally or generate up to 512 tokens, including a stop ID if present. Every task ran past 100 tokens. In each layout one task ended with a stop ID and the other eleven reached the limit. The full records include per-task timing, token IDs and every comparison. Loading, chat formatting, tokenization, HTTP transfer and client rendering are outside the reply timer. Effort, vocabulary and token count vary across models. Compare a draft and its target within a row.

### Reading and first response

Each of four additional fresh workers read a 512-token chat as its first generation request. We used a varied excerpt from the lab documents, trimmed to fit each tokenizer. Reading time covers prompt evaluation including the first prediction. We timed first response from submitting the pretokenized input through receipt of the first generated token. Each number below averages two workers.

| Model and cards | Target tokens/s | Draft tokens/s | Target first token | Draft first token |
| --- | ---: | ---: | ---: | ---: |
| [Glimmer Q4_K × 1](../data/2026-12-19-arcane-lossless/muse_1_quality.json) | 511.2 | 486.0 | 1,002 ms | 1,054 ms |
| [Glimmer Q4_K × 2](../data/2026-12-19-arcane-lossless/muse_2_quality.json) | 748.6 | 723.6 | 684 ms | 708 ms |
| [Glimmer Q4_K × 4](../data/2026-12-19-arcane-lossless/muse_4_quality.json) | 956.0 | 906.5 | 536 ms | 565 ms |
| [DeepSeek IQ2 × 6](../data/2026-12-19-arcane-lossless/iq2_6_quality.json) | 233.5 | 234.9 | 2,193 ms | 2,180 ms |

### Resource costs and natural stops

Output tokens and stops come from the first target-only worker. The other three workers produced the same IDs. The twelve-task times add the time from submitting each request to its last token and average two workers for each mode. Load time is from starting an assisted worker until it was ready, including the draft. Card memory is the range across the cards used by both assisted workers, read from the Linux xe driver after the last request.

Every layout in this table keeps its experts on the cards, so none reads experts from disk.

| Model and cards | Output tokens | Stops | 12 tasks, seconds (target / draft) | Load, s | Per card, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer Q4_K × 1 | 6,012 | 1 | 208.83 / 145.93 | 7.6 | 17.2–17.2 |
| Glimmer Q4_K × 2 | 6,012 | 1 | 145.42 / 115.74 | 8.9 | 7.7–10.3 |
| Glimmer Q4_K × 4 | 6,012 | 1 | 113.61 / 90.91 | 10.7 | 4.5–7.1 |
| DeepSeek IQ2 × 6 | 5,963 | 1 | 202.03 / 133.45 | 44.0 | 27.4–28.6 |

### Checks

We hold every DeepSeek layout that streams experts from host memory or NVMe, and report two one-time events from this work.

- **DeepSeek with streamed experts is held.** In the first final six-card Q3 run, the first target-only worker chose a different token at output 208 of one task. Score traces showed why: streamed experts were sometimes read before the copy engine's write was visible to the compute side. Without a fix, 5 of 9 fresh target-only workers wrote traces that differed from the others. With the [fix](../notes/2026-12-19-dsv41-offload-stage-visibility.md), 16 of 16 were identical, 4 of them on the engine measured here. On the final engine the first assisted differences appeared at output 328 of the sixth task on six-card Q3 and output 35 of the third task on two-card IQ2. The suite stopped on each failing task. The [recorded examples](../data/2026-12-19-dsv41-offload-stage-visibility.json) each show two adjacent IDs that differ. Four-card IQ2 matched, but it uses the same path. A second cause remains, so this page has no rows that stream experts until it is found. Six-card IQ2 keeps every expert on the cards, so it never uses the staging buffer.
- **Glimmer two cards, an earlier pass.** One assisted task inserted a different token at output 419 and then continued identically. 182 fresh task runs and 9,000 repeated target passes did not reproduce it, and every later two-card suite run matched. The cause is unknown; see [the step-budget note](../notes/2026-12-19-muse-glimmer-15-step-budget.md#a-one-time-mismatch-on-two-cards).

| Model and cards | IDs compared | Quality IDs observed | Draft tokens accepted | Answer checks |
| --- | ---: | ---: | ---: | ---: |
| Glimmer Q4_K × 1 | 18,039 | 1,568 | 43.9% | Pass |
| Glimmer Q4_K × 2 | 18,039 | 1,568 | 43.9% | Pass |
| Glimmer Q4_K × 4 | 18,039 | 1,568 | 43.9% | Pass |
| DeepSeek IQ2 × 6 | 17,892 | 1,204 | 61.8% | Pass |

## What the optimizations changed

The twelve-task results above compare two ways of running the same build. The following experiments changed one part of the runtime at a time. Each used its own fixed prompts, two runs per setting and matching Lossless outputs. The percentages apply to the stated operation and test. They do not add up to an overall speedup. The DeepSeek offload trials ran before the staging fault described under [Checks](#checks) was found.

| Change | Measured effect | Where it helps |
| --- | --- | --- |
| [Glimmer prompt processing](../notes/2026-12-19-muse-glimmer-15-tp.md) | With DFlash-2, reading improved 17.51%, 15.60% and 11.62% on one, two and four cards. | The worker checks the Q4_K block headers before using the faster path. It can reuse the same input for four projections. |
| [Glimmer tensor parallelism](../notes/2026-12-19-muse-glimmer-15-tp.md) | On three 256-token tasks the target alone rose from 29.52 to 42.20 tokens/s going from one to two cards. In a separate pair it rose from 42.18 to 54.15 going from two to four. | Each card computes complete output channels. The cards exchange FP32 values without changing the order of the sums. |
| [DeepSeek cold expert placement](../notes/2026-12-19-dsv41-cold-cache.md) | Average generation rose 7.47% for four-card IQ2, 21.38% for two-card IQ2 and 12.24% for four-card Q3. | The worker uses spare GPU memory to keep recently used experts. The test started without a saved usage profile. |
| [DeepSeek attention on streamed weights](../notes/2026-12-19-dsv41-offload-row-cone.md) | The five-request workload ran 12.16–22.34% faster on the same three layouts. | The worker skips earlier rows that cannot affect the result. These two older DeepSeek experiments used the previous standalone chat format. |
| [DeepSeek single missing expert](../notes/2026-12-19-dsv41-single-miss.md) | Four-card Q3 generation rose from 15.16 to 16.08 tokens/s. Both IQ2 gains were smaller than 5%. | Splitting large reads is optional. The main suite leaves it off. This test used the corrected chat format with high reasoning effort. |
| [DeepSeek 1,024-row prompt batches](../notes/2026-12-19-dsv41-offload-wide.md) | Four-card IQ2 read prompts 0.79% faster and generated 4.9% slower. Outputs matched. | Not adopted. The larger buffers leave room for fewer cached experts. It stays behind `B70_DSV41_OFFLOAD_WIDE=1`. Q3 was not compared. |

Two Glimmer kernel studies left the defaults unchanged. [Other verification schedules](../notes/2026-12-19-muse-glimmer-15-verify.md) changed two-card generation by −0.32%. A [step budget](../notes/2026-12-19-muse-glimmer-15-step-budget.md) found that checking four rows takes 50.4 of the 57.1 ms in a one-card step at depth three, 41.6 ms of it in Q4_K projections. Seven exact variants of the projection kernel did not make four rows faster. After these measurements, [fewer launches per layer](../notes/2026-12-19-muse-glimmer-15-fused-launches.md) became the Glimmer default. On three short prompts it made assisted generation 11.6%, 18.4% and 23.8% faster on one, two and four cards, with every output ID and draft counter unchanged. [Shared launches](../notes/2026-12-19-muse-glimmer-15-shared-launches.md), the [output head split](../notes/2026-12-19-muse-glimmer-15-head-split.md), the [split draft model](../notes/2026-12-19-muse-glimmer-15-draft-split.md) and [verification tiles sized to one wave](../notes/2026-12-19-muse-glimmer-15-row-tiles.md) followed, each with identical output IDs and draft counters. On the same short prompts, four-card assisted generation reached 123.95 tokens/s and two-card 94.65. The twelve-task tables above still use the earlier engine.

## Run a model

Use the [source build instructions](../arcane/README.md#from-this-checkout) and the CLI in the same checkout. Run these commands from the repository root in Bash. Skip downloads for files you already have. You can supply paths to existing GGUFs directly. The examples use the CLI's default model directories.

Run `./cli/b70 doctor` to inspect the host. Check the free space on the model volume before pulling weights. The one-shot prompts below exit after the response. For a daemon, use `./cli/b70 serve` with the model and launch settings, omitting `--spec`, `--prompt` and `--reasoning-effort`. It uses the default draft depth. Send the prompt and reasoning effort in the HTTP request. Before benchmarking, let it finish any active request, stop it and verify that the cards are idle. For a GPU fault, save the kernel log and follow the [host recovery checks](../docs/local-ops.md).

### Muse Glimmer 1.5 30B

The [publisher's pinned GGUF files](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) occupy 14.61 GiB for the text model and 1.75 GiB for the draft. The vision projector is outside this path.

```bash
engine="$PWD/arcane/build/b70_engine"
models="${B70_HOME:-$HOME/.local/share/b70}/models"
muse="$models/meta-models--Muse-Glimmer-1.5-30B-GGUF"
target="$muse/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
draft="$muse/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
./cli/b70 pull muse15 --no-engine
./cli/b70 run "$target" --engine "$engine" --cards 0 --ctx 12288 \
  --quality lossless --lookup 0 --draft "$draft" --spec 3 --reasoning-effort low --prompt "Why are sunsets red?"
```

Use `--cards 0,1` or `--cards 0,1,2,3` to split the projections within each layer across more cards. Omit both `--draft` and `--spec` to use just the target. Add `--no-drafter` to the pull command if you only want the main checkpoint.

### DeepSeek V4.1 Flash 1214

We used the [Unsloth release](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f). Allow 153.95 GiB for the IQ2 backbone or 262.92 GiB for Q3, plus 188.83 GiB for MXFP8 Engram and 7.43 GiB for DSpark. Both layouts share the latter two files. Use fast local NVMe storage. Point the worker at the first shard. It discovers the backbone shards, 1–5 for IQ2 or 1–7 for Q3. The separate MXFP8 file takes the place of shard 6 or 8. The IQ2 pull already includes that file. For Q3, pass the same path at download and launch.

```bash
engine="$PWD/arcane/build/b70_engine"
models="${B70_HOME:-$HOME/.local/share/b70}/models"
ds="$models/unsloth--DeepSeek-V4.1-Flash-1214-GGUF"
ple="$ds/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
spark="$ds/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
iq2="$ds/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
q3="$ds/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00001-of-00008.gguf"
./cli/b70 pull dsv41-1214 --no-engine
opts=(--engine "$engine" --ple "$ple" --lookup 0 --xeh off
      --ctx 8192 --quality lossless --reasoning-effort none --prompt "How does a heat pump work?")
./cli/b70 run "$iq2" --cards 0,1,2,3,4,5 --draft "$spark" --spec 5 "${opts[@]}"
```

Use the six-card IQ2 command only when all experts fit on the cards. **For streamed experts, use target-only generation (`--spec 0`).** DSpark produced [different tokens](#checks) in this configuration. We are holding all streamed results. The examples below use host embeddings and an automatic host memory allowance.

```bash
./cli/b70 run "$iq2" --cards 0,1 --spec 0 --embed-host --moe-host-gb auto "${opts[@]}"
./cli/b70 pull dsv41-1214-q3kxl --ple "$ple" --no-engine
./cli/b70 run "$q3" --cards 0,1,2,3 --spec 0 --embed-host --moe-host-gb auto "${opts[@]}"
```

For target-only generation on six-card IQ2, omit `--draft "$spark"` and replace `--spec 5` with `--spec 0`. In the measurements, `--xeh off` disables loading and saving an expert popularity profile. Expert residency can evolve within a worker as it sees new requests.

## Reproduce the measurements

We used a Linux EPYC host with 15.5 GiB of system RAM and six 32 GiB Intel Arc Pro B70s in PCI order. The build used oneAPI 2026.1, ocloc 26.44.40734.8 and IGC 2.43.9 targeting BMG-G31. The measured [source revision](https://github.com/steveseguin/b70-optimization-lab/tree/f3bfd3197dee8c7f7747c24952c52cf449065825) was `f3bfd3197dee`. The engine SHA-256 was `c6b89c1f8319c1ec337f216aa0c55a53e122436eb2ac0e897aa70642c3c90dc9`.

Use Python 3.11 or later and a clone with full history. The quality prompts use excerpts from commit `1ce62400d979126911583f37f19c3193d5d77438`.

The [suite driver](../arcane/tests/verify_arcane_lossless_suite.py) checks tokenization, memory, output IDs and worker timings. The [quality driver](../arcane/tests/verify_arcane_lossless_quality.py) runs separate workers. Both need an idle GPU host, access to its kernel journal, the normal oneAPI and Level Zero runtime environment and the source revisions used to form the input documents. Use the launch variables from the preceding examples. Run the tests sequentially and store the digest cache in a new private directory. It avoids hashing large weights between trials. On systems with more RAM the automatic allowance may keep all offloaded experts in host memory. The NVMe benchmark requires actual direct reads on each streamed layout. A run served entirely from memory is a separate configuration.

```bash
set -euo pipefail
out=$(mktemp -d)
run_pair() {
  local id="$1" cards="$2"
  shift 2
  local args=(--engine "$engine" --cards "$cards" --identity-cache "$out/weights.json" "$@")
  python3 -B arcane/tests/verify_arcane_lossless_suite.py "${args[@]}" --hash-only
  if ! python3 -B arcane/tests/verify_arcane_lossless_quality.py "${args[@]}" --output "$out/$id-quality"; then
    # A complete QUALITY_HOLD record permits a diagnostic run. Incomplete records stop here.
    python3 -B arcane/tests/verify_arcane_lossless_quality.py --check-only "$out/$id-quality/report.json" | grep -x QUALITY_HOLD
  fi
  python3 -B arcane/tests/verify_arcane_lossless_suite.py "${args[@]}" --output "$out/$id-suite"
}
glimmer=(--arch muse-glimmer --model "$target" --draft "$draft")
deepseek=(--arch deepseek41 --draft "$spark" --ple "$ple")
run_pair muse_1 0 "${glimmer[@]}"
run_pair muse_2 0,1 "${glimmer[@]}"
run_pair muse_4 0,1,2,3 "${glimmer[@]}"
run_pair iq2_6 0,1,2,3,4,5 "${deepseek[@]}" --model "$iq2"
```

To check the local HTTP path separately, keep the same shell variables. The [HTTP test](../arcane/tests/verify_arcane_lossless_http.py) starts a loopback server, checks `/health`, verifies the visible answer in streaming and non-streaming requests, checks health again and stops the server. These requests are outside the timing table. The test needs the native CPU tokenizer beside the engine. If the build skipped that helper, rebuild with a working C++20 host compiler, for example `CXX_HOST=g++`.

```bash
test -x "$(dirname "$engine")/arcane_tokenizer"
web=(--engine "$engine" --identity-cache "$out/weights.json")
python3 -B arcane/tests/verify_arcane_lossless_http.py "${web[@]}" --cards 0,1,2,3 "${glimmer[@]}" --output "$out/muse_4-http"
python3 -B arcane/tests/verify_arcane_lossless_http.py "${web[@]}" --cards 0,1,2,3,4,5 "${deepseek[@]}" \
  --model "$iq2" --output "$out/iq2_6-http"
```

### Verify saved records without a GPU

Use the original driver revisions with the JSON files from a checkout containing the published records. The example below reads those drivers from Git into a fresh temporary folder. It leaves your checkout unchanged. The checks validate internal consistency and measured script versions. They cannot regenerate output from hashes. A consistent record can still print `SHORT_OUTPUT_HOLD` or `QUALITY_HOLD`. Both statuses withhold reply rates. The [homepage generator](../tools/arcane_source_results.py) also compares identities to the recorded catalog pins and recalculates the prompt, latency and generation cells.

```bash
set -euo pipefail
records="$PWD/data/2026-12-19-arcane-lossless"
rev=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_head"])' "$records/identity.json")
saved=$(mktemp -d)
git archive "$rev" arcane/tests arcane/serve scripts repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json | tar -x -C "$saved"
for kind in suite quality; do
  for id in muse_1 muse_2 muse_4 iq2_6; do
    python3 -B "$saved/arcane/tests/verify_arcane_lossless_$kind.py" --check-only "$records/${id}_$kind.json"
  done
done
for id in muse_4 iq2_6; do
  python3 -B "$saved/arcane/tests/verify_arcane_lossless_http.py" --check-only "$records/${id}_http.json"
done
```

## How the engine changed

The packaged v2.3 release came out on 18 December. Later that day, Waves 23C–23K changed DeepSeek offload, DSpark selection and expert caching. Their [release records](../docs/release-notes/arcane-v2.3k-deepseek41-1214-prob64-ddtree-receipts.json) use their own prompts. The commits below led to the measured build. Each one passed its own Lossless comparison before the next began.

| Commit | Model | Change | Default |
| --- | --- | --- | --- |
| `1ce62400d9` | Glimmer | [First Arcane run](../notes/2026-12-19-muse-glimmer-15-stage1.md) of the Q4_K text model on one B70, with FP16 KV | On |
| `e12bca9d14` | Glimmer | [Faster Q4_K decoding](../notes/2026-12-19-muse-glimmer-15-q4k.md) after the worker checks the block headers, compared against an independent CPU pass | On |
| `2e6acae85d` | DeepSeek | [Actual expert sizes and a larger cold cache](../notes/2026-12-19-dsv41-cold-cache.md) for NVMe offload | On |
| `90b8112e98` | DeepSeek | [Resident prompt reading skips rows](../notes/2026-12-19-dsv41-row-cone.md) that cannot affect the result | On |
| `17ec13b83d` | Glimmer | [DFlash-2 assistant](../notes/2026-12-19-muse-glimmer-15-dflash.md) with exact target verification | With `--draft` |
| `519c2803e4` | DeepSeek | [Fewer repeated expert reads](../notes/2026-12-19-dsv41-offload-row-cone.md) on cold offloaded prompts | On |
| `8de81953de` | DeepSeek | Standalone chat format matches the server | On |
| `a9c7400d7d` | Glimmer | [Two and four cards and a faster prompt kernel](../notes/2026-12-19-muse-glimmer-15-tp.md) | With `--cards` |
| `8c2f8e8c4e` | DeepSeek | [Split reads for a single missing expert](../notes/2026-12-19-dsv41-single-miss.md) | Opt-in |
| `d3b6a9085d` | Glimmer | [Other verification schedules](../notes/2026-12-19-muse-glimmer-15-verify.md) measured; the existing one stays | No change |
| `7a8b2259bc` | DeepSeek | [1,024-row prompt batches](../notes/2026-12-19-dsv41-offload-wide.md) with streamed experts; no gain | Opt-in |
| `5a26fee08e` | Glimmer | [Card exchanges copy typed FP32 values](../notes/2026-12-19-muse-glimmer-15-tp.md#follow-up-on-the-fp32-copies) | On |
| `5a60566218` | Both | The quality check can fit exact-length DeepSeek prompts | Test only |
| `8631b434cd` | DeepSeek | [Streamed experts wait for the copy engine](../notes/2026-12-19-dsv41-offload-stage-visibility.md) before the compute side reads them. This is the measured engine. | On |
| `cada8ed435` | Glimmer | [Fewer launches per layer](../notes/2026-12-19-muse-glimmer-15-fused-launches.md) and one attention launch for all checked rows, after this page was measured | On |
| `66f2606ee1` | Glimmer | [Shared launches](../notes/2026-12-19-muse-glimmer-15-shared-launches.md) for Q, K, V and the attention gate, and for gate, up and SwiGLU, after this page was measured | On |
| `8459e4777c` | Glimmer | [Output head split across cards](../notes/2026-12-19-muse-glimmer-15-head-split.md) for greedy decoding, after this page was measured | On with `--cards` |
| `a38b865134` | Glimmer | [DFlash-2 draft model split across cards](../notes/2026-12-19-muse-glimmer-15-draft-split.md), after this page was measured | On with `--cards` and `--draft` |
| `dc8178e2b2` | Glimmer | [Verification row tiles sized to one wave](../notes/2026-12-19-muse-glimmer-15-row-tiles.md), after this page was measured | On |
