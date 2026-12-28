# Measure Muse Glimmer 1.5 on one Intel B70

Use the [plain profile](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl/PROFILE.md) as the control for [DFlash-2](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl-dflash2/PROFILE.md). The catalog includes both GGUF tensor directories. Offline review needs Python 3.9+ and no weights.

```sh
python3 reference.py verify
python3 reference.py stage muse 16 target/0/feedforward
python3 reference.py stage muse-dflash 16 draft/0/feedforward
```

## Run on the GPU host

Use an idle card and an existing Arcane build. From this directory, point the following variables to the local executable, its source revision and the [pinned GGUF files](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a). The runner reads the local files to verify their SHA-256 hashes. It does not download anything.

```bash
ENGINE=/path/to/b70_engine
BUILD=source-commit-of-this-binary
MODEL=/path/to/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf
DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
ARGS=(--engine "$ENGINE" --build "$BUILD" --model "$MODEL" --draft "$DRAFT")
python3 measure_muse.py check "${ARGS[@]}"
python3 measure_muse.py run "${ARGS[@]}" "$HOME/muse-run-01"
python3 measure_muse.py replay "$HOME/muse-run-01"
```

The check reads the engine, both GGUFs and Linux sysfs. It requires the calibrated PCI slot, Intel subsystem and 230 W cap. Use a new output directory. The default diagnostic input repeats a block of 64 token IDs. For a representative workload add `--tokens /path/to/ids.json` to the arguments with an array of 4,096 token IDs. The run directory includes the full prompt and output IDs. Use shareable inputs.

Each arm gets one warmup. Four timed requests follow in plain, draft, draft, plain order. Each request starts a fresh process. The runner uses Arcane's reported prefill and decode intervals, excluding loading. It checks 128 emitted IDs against the plain control and counts 127 decode tokens. The two arms use Lossless, FP16 KV, one slot, context 8,192 and greedy sampling. DFlash uses a 15-token chain with tree search off and prompt-window skipping on.

## Interpret the result

Keep `run.json`, `complete.json`, all six pairs of stdout and stderr files and `comparison.json` together privately. Replay reads the logs without using a GPU. Inspect raw logs if the engine exits early, generates fewer than 128 tokens, changes output or prints an unexpected configuration.

The first report is diagnostic. It records each sample, within-arm repeatability, agreement with plain and the raw timed medians. To qualify the plain result, provide two private JSON receipts on replay. Prepare the reference independently before testing. Use an authorized probe that covers the entire session. Replay takes no privileged action.

* The reference has `schema` set to `mlbottleneck.muse-reference.v1`, `source` identifying the independent trusted Lossless build, `profileId` from the plain profile, `promptSha256` and `expectedSha256`. Hash the prompt and 128 expected IDs separately as compact JSON arrays of slot arrays, following [the measurement rules](MEASURE.md#measure-inference). Never derive expectations from a measured sample.
* The probe receipt has `schema` set to `mlbottleneck.muse-faults.v1`, `session` and `logsSha256` from this comparison, `pci` from the observed board, `scope` set to `all-six-runs`, `available` set to true, the `probe` name, integer `faults` and actual probe boundaries `fromUnixNs` and `toUnixNs`. These UTC nanosecond timestamps must enclose the run's `startUnixNs` and `endUnixNs`. The log digest covers the sorted compact JSON map of all twelve filenames to their SHA-256 hashes. Retain the underlying probe evidence for review. If unavailable, use false and null for availability and count, or omit the receipt.

```bash
python3 -B measure_muse.py replay "$HOME/muse-run-01" \
  --reference reference.json --faults probe.json > qualified.json
python3 -B test_measure_muse.py
```

Missing evidence, an unavailable probe or old logs without session bounds cannot establish a match. Output mismatches, stderr fault markers or a positive probe count produce a failed report and a nonzero exit. Replay checks receipt identity and consistency. The operator must verify the reference and probe evidence.

For a matched plain run, positive `errorPct` means the model predicted higher throughput than observed. Check driver, clock and memory conditions against the [calibration](hardware/intel-b70-230w/README.md) before recording a result. Follow the [measurement rules](README.md#record-inference-measurements) and link the receipts. The runner never modifies the catalog.

DFlash records measured throughput and aggregate acceptance as `unmatched`. To compare it against a specific chain, capture the proposed and accepted lengths at each step in a separate diagnostic run with identical outputs. Replay those arrays as `workload.proposed` and `workload.accepted` in the offline profiler. Keep inference timing from an unprofiled run. Use [trace comparison](README.md#compare-a-trace) to distinguish kernel time from idle gaps.

## Assumptions

The loader and scheduling assumptions follow [Arcane's Muse graph](https://github.com/steveseguin/b70-optimization-lab/blob/79821b203d3827a050ae67029de819bcc25e1832/arcane/src/models/muse_glimmer_graph.hpp) and [DFlash implementation](https://github.com/steveseguin/b70-optimization-lab/blob/79821b203d3827a050ae67029de819bcc25e1832/arcane/src/models/muse_glimmer_dflash.hpp). The model counts packed tensor bytes, reserves FP16 KV rings and uses one vector operation per unpacked value as a proxy. Actual dequantization instructions, repacking, scratch allocation, fusion, clocks and launch delays need runtime measurements. The 32K and 64K prompt scenarios also use Lossless and FP16 KV. Compare Speed or hybrid Q8 results separately.
