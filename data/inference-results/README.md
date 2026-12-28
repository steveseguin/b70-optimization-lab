# Find and verify inference bottlenecks

Open the [interactive DeepSeek 1214 report](ep6/f72e2201115fce7e/index.html) locally or [read all 22 stage comparisons on GitHub](ep6/f72e2201115fce7e/stages.csv). Select a stage for the kernel experiment. Move the slider to see how much time a partial improvement could save. Each scenario changes one cost at a time. Confirm savings with the profiler off.

## Compare later runs

The report below is the reference build. [EP6 replay catalog](ep6/catalog.json) pairs balanced and lossless results from the reference and Waves 43, 44, 46, 47, 48 and 49. Run `python -B data/inference-results/export_replays.py --check` from the lab root to validate the original records, schedules and generated catalog. Omit `--check` to rebuild it. The [checkpoint explorer](https://mlbottleneck.com/checkpoints.html#lab) uses a copy of this compact export.

At 2,048 input and 32 output tokens, balanced median first-token time moved from 929.16 to 794.69 ms by [Wave 49](ep6/57c29c6a81083f53/). Lossless moved from 5,170.06 to 4,292.16 ms. Each timing is the median of three unprofiled runs. Divide 31,000 by `decodeMs` for tokens per second. Builds and settings differ. The replay budgets use the observed schedule, so keep them separate from held-out forecasts.

For kernel selection across other models, see the [projection shape inventory](kernel-coverage/).

## Where to start on six B70s

| Mode | Stage | Profiled ms | Budget ms | Gap ms | If 25% closes | First check |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Balanced | Stream mixing and normalization | 104.1 | 8.3 | 95.8 | 24.0 ms | Split elementwise work from queue waits. The model omits some arithmetic. |
| Balanced | Attention | 160.8 | 73.8 | 87.0 | 21.7 ms | Count repeated KV reads across head groups. |
| Balanced | Routed experts | 518.8 | 440.4 | 78.4 | 19.6 ms | Identify the last rank to finish and its dispatch delay. |
| Lossless | Attention output projections | 1,246.4 | 538.3 | 708.1 | 177.0 ms | Separate wo_a and wo_b by quantization and row count. |
| Lossless | Routed experts | 1,470.0 | 826.3 | 643.7 | 160.9 ms | Separate unpack, dispatch, computation and exposed waits. |
| Lossless | Attention | 883.9 | 254.9 | 629.0 | 157.2 ms | Compare sliding and compressed KV reads. |

The 11 target timers per mode cover prefill **and** decode together in one warmed diagnostic interval. Profiling changes queue overlap. A positive gap can include unmodeled work. A negative gap is a reason to check the model and timing boundaries. Neither proves a speedup. The nested expert and cache counters in [source.json](ep6/f72e2201115fce7e/source.json) include the warmup. Never add them to the stage totals. The six preflight rows give weights, runtime and total planned GiB including reserve, in rank order.

| Unprofiled median, three runs | First token | First budget | Next 31 tokens | Decode budget | Measured tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Balanced](7656a80d39ed2c100e18d244658f4f6065511b363f6f4a5c55b651b3bb9c9eaa.json) | 929.16 ms | 839.31 ms | 213.82 ms | 128.00 ms | 144.98 |
| [Lossless](fab5cb6fddce29e1ba3a65e43aa47a57a415f156fd1b0f9d7ee0139fce91a5c0.json) | 5,170.06 ms | 2,443.89 ms | 404.45 ms | 135.73 ms | 76.65 |

## Inspect a layer, device or transfer

Open [Balanced](ep6/f72e2201115fce7e/balanced/sequence.json) or [Lossless](ep6/f72e2201115fce7e/lossless/sequence.json). Join these **modeled** tables by zero-based call number. Calls 0 through 3 process 512 input tokens each over 28, 32, 36 and 40 layers. Calls 4 through 8 verify six rows each. Call 9 generates one final token. Layer -1 denotes work outside a numbered block.

| What to filter | Balanced | Lossless |
| --- | --- | --- |
| Stage, layer, group and allocated microseconds | [layers](ep6/f72e2201115fce7e/balanced/layers.csv) | [layers](ep6/f72e2201115fce7e/lossless/layers.csv) |
| Rank, bytes, FLOPs, compute path and local time | [operations](ep6/f72e2201115fce7e/balanced/operations.csv) | [operations](ep6/f72e2201115fce7e/lossless/operations.csv) |
| Direction, payload, route and isolated transfer time | [links](ep6/f72e2201115fce7e/balanced/links.csv) | [links](ep6/f72e2201115fce7e/lossless/links.csv) |
| Per-rank totals | [usage](ep6/f72e2201115fce7e/balanced/usage.csv) | [usage](ep6/f72e2201115fce7e/lossless/usage.csv) |
| Resource time by call | [resources](ep6/f72e2201115fce7e/balanced/resources.csv) | [resources](ep6/f72e2201115fce7e/lossless/resources.csv) |

For example, filter Lossless layers for `wo_ab`, then join on call, layer and group to find the owner and its work. The group can include several stages. Parallel ranks and simultaneous transfers share time. Sum only the allocated `modeledUs` column for a stage budget. To test a different link or cache rate, edit a scratch copy of [rates.json](ep6/f72e2201115fce7e/rates.json) and run `detail` again.

## How the reference was generated

Arcane build `371a5ba688` ran the [pinned DeepSeek V4.1 Flash 1214 graph](../ideal-profiles/profiles/b70-ep6/6gpu/arcane/deepseek-v4-1-flash-1214/ud-iq2-xxs-mxfp8/PROFILE.md) with UD-IQ2_XXS, MXFP8 Engram, FP16 KV, DSpark Q8_0 spec 5, one slot and fresh greedy requests. Two ASRock 275 W and four Intel 230 W cards shared the host. The [84 probes](fd929bcc426d7982695b6cc16a1d4871bd8e7fe5c8be5dfe4844d42ff5bbbbb9.json) include every directed link, the shared fabric and NVMe. The [single-card sweep](hardware/intel-b70-230w-20261227/README.md) is independent.

The engine loaded serially with its host prefix cache off. The original host used a 256 MiB minimum available memory guard. The runner leaves the installed guard in place. All seven weight files were verified. Each mode used a separate plain greedy baseline, one excluded warmup, three timed requests, exact output hashes, zero faults and a separate diagnostic pass. The source archive SHA-256 is `f2b92cae5ec1f68991b8f38b41625d2ea6146d7e68258afa1bf408ac02857758`.

The structured prompt has only 174 unique IDs across 2,048 positions. Every proposal was accepted. This replay uses that schedule, ideal expert spread and cold storage service. The diagnostic cache hit rate was about 73%. This is a verification stress case. Measure representative code, prose and math separately before choosing defaults.

## Rebuild without GPUs or weights

From `data/ideal-profiles`, use Python 3.9+ and Node 22+. Output directories must be new.

```sh
python3 -B reference.py verify
node ep6.mjs check
python3 -B feedback.py check ../inference-results
work=$(mktemp -d)
python3 -B feedback.py review ../inference-results "$work/review"
p=../inference-results/ep6/f72e2201115fce7e
node ep6.mjs detail "$p/rates.json" "$p/lossless.request.json" "$work/detail"
```

`review` recalculates rates, budgets, ranked gaps, HTML, CSV and the grouped `summary.json`. `check` compares the regenerated files byte for byte. To replay a prior lab workspace containing `submissions/`, `receipts/` and `diag_prof/`, run `python3 -B feedback.py capture "$OLD_WORK" "$work/share"`. Capture checks the private receipts and exports selected fields without copying logs or token IDs.

## Run after an optimization wave

On the idle Linux EP6 machine, verify the rank order, power limits, driver and routes. Keep a local [hardware record and its original receipt](../ideal-profiles/MEASURE.md). Repeat probes after hardware or runtime changes. Use a clean environment and an existing Arcane binary, NEO wrapper, model directory and private JSON prompt with a `tokens` array. Supply the actual binary build and runtime. Run once without `--run` to check inputs and headers.

```sh
python3 -B measure_ep6.py --work "$NEW_WORK" --engine "$ENGINE" \
  --wrapper ../../arcane/scripts/run_neo2644.sh --model-root "$MODEL_ROOT" \
  --hardware "$PROBES" --hardware-receipt "$PROBE_RECEIPT" --prompt "$PROMPT" \
  --build "$BUILD" --runtime "$RUNTIME" --run
```

This command reads the full local files, then runs plain, timed and diagnostic jobs sequentially in both modes. It requires read access to the kernel journal. It never downloads weights, clears caches, lowers the memory guard or publishes results. Only `share/` is intended for review. Keep the work directory private. The lab's **Inference profiles** workflow checks new contributions and rebuilds the report on CPU.

The automatic EP6 table requires the same linear, full-acceptance schedule. For other prompts, preserve the actual step trace. Use [sequence and gaps](../ideal-profiles/profiles/b70-ep6/6gpu/arcane/deepseek-v4-1-flash-1214/ud-iq2-xxs-mxfp8/PROFILE.md) with matching widths and commit counts. Do not force a branching trace into a linear budget. The packed unprofiled measurements remain usable independently. For other models and hardware, [pack the measurements](../ideal-profiles/MEASURE.md) and run `python3 -B feedback.py review "$SUBMISSIONS" "$NEW_REVIEW"`. No Arcane trace is needed.

## Improve the method and contribute

1. Pick one stage and one change. Alternate baseline and candidate. Record first-token and decode medians, per-run spread, acceptance, memory, exact parity and faults. For diagnostics, separate prefill, verify and tail, mark waits and capture the slowest rank. If a gap persists, report what prevents closing it.
2. Attach the record digest, calculator hash, build, schedule, measured time, modeled time, units, relevant counter and a reproduction command to a lab issue or change. State whether the change affects the kernel, timer mapping, traffic count or cost model. Keep private inputs out.
3. Change the corresponding producer in [ep6.mjs](../ideal-profiles/ep6.mjs) or [feedback.py](../ideal-profiles/feedback.py). Rerun the same evidence before and after. Compare signed errors for both modes and a fresh workload. Keep source records immutable. Regenerate derived files and the catalog checksums with `node scripts/ideal-profiles.mjs build` in [ml-bottleneck](https://github.com/steveseguin/ml-bottleneck), then sync the catalog and reviewed reports.
4. After privacy review and publication approval, add packed digest files and any new `ep6/<id>/` directory here. Reuse identical hardware records. Never include raw logs, prompts, token IDs, host paths or weights. Keep traces separate from timed samples.
5. For transfer tests, freeze an independent prediction before running. After packing, add `forecasts/<record>.json` with exactly `schema` (`mlbottleneck.forecast.v1`), `record` (canonical digest), `methodSha256` (versioned estimator digest), `firstMs` and `decodeMs` (remaining tokens). Include the prior prediction and method revision in the review. Never submit a replay fitted to the measured schedule as a forecast.

The weekly **Forecast review** in ml-bottleneck imports public lab records into a review artifact. It removes identical records and rejects conflicting IDs. It reports observed minus modeled times separately from forecast tests. For a compatible workload and estimator it tests a median time correction from at least two other machines, holding out the target machine and either its device family or its model. Inspect both baseline and adjusted errors in `learning.json`. Adopt a correction only after independent improvements repeat. No forecast or SDK constant is changed automatically.

To review locally from the ml-bottleneck root, run `python3 -B scripts/review-inference.py "$NEW_REVIEW" --lab ../b70-optimization-lab/data/inference-results`.
