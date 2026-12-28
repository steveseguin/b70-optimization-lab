# DeepSeek V4.1 Flash 1214 on six B70s

For a measured 2,048-token run, see the [stage gaps and optimization guide](../../../../../../../inference-results/README.md). The generic examples below use different chunk sizes and acceptance assumptions.

Use [rank memory](ranks.csv) to check placement, [operations](operations.csv) to find expensive stages and [directed transfers](links.csv) to identify traffic to measure. Run these commands in `data/ideal-profiles` with Python 3.9+ and Node 22+. They work offline without weights.

```sh
python3 reference.py verify
node ep6.mjs check
```

## What each card holds

Arcane gives each target layer one owner and divides its 384 routed experts evenly across six cards. Six experts fire per target row. [The placement](../../../../../../hardware/b70-ep6/layout.json) follows the [target graph](https://github.com/steveseguin/b70-optimization-lab/blob/2015d1891a62adf9ce5f84fc40775c9abc1aa93e/arcane/src/models/deepseek41_graph.hpp) and [DSpark](https://github.com/steveseguin/b70-optimization-lab/blob/2015d1891a62adf9ce5f84fc40775c9abc1aa93e/arcane/src/models/deepseek41_dspark.hpp). All sizes below are packed tensor bytes, in decimal GB. Reserve separate space for expanded weights, scratch, KV and runtime allocations.

| Rank | Target layers | Target GB | With DSpark and split head GB | Special role |
| ---: | --- | ---: | ---: | --- |
| 0 | 0-7 | 27.77 | 29.11 | Engram before layer 1 |
| 1 | 8-13 | 27.27 | 28.61 | KV source 8 |
| 2 | 14-19 | 27.40 | 28.69 | Engram before layer 14 |
| 3 | 20-27 | 27.60 | 28.89 | Sends source 20 to 4 and 5 |
| 4 | 28-31 | 27.42 | 28.71 | Embeddings for target and draft |
| 5 | 32-39 | 27.83 | 29.77 | Target head, draft attention and taps |

The [pinned GGUF directory](../../../../../../models/deepseek-v4-1-flash-1214/metadata.json) uses the [1214 text config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) and [Unsloth files](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f). [All 1,121 tensors](tensors.csv) have file offsets, types and shapes in outer-to-inner order. File indices start at zero.

- UD-IQ2_XXS uses shards 1 through 5. The first carries metadata only. The MXFP8 file supplied with `--ple` replaces shard 6. Do not add the Q5_K table or mix in the 1017 preset.
- The 202.76 GB Engram table stays on storage. Each target row uses two modules of 24 lookups, 264 bytes each. Uniform cold misses without merging average 48 requests and 51 pages (208,896 bytes) for 12,672 useful bytes. The [direct reader](https://github.com/steveseguin/b70-optimization-lab/blob/2015d1891a62adf9ce5f84fc40775c9abc1aa93e/arcane/src/models/deepseek41_engram.hpp) requests 8 KiB when a row crosses a 4 KiB boundary. Measure actual cache hits, deduplication and queue depth.
- The Q8_0 DSpark file mixes formats. Each of three layers activates three of 128 MXFP4 experts. Ranks 0 and 1 hold 22 each, the others 21. For the split draft head, peers each copy 21,504 rows of the target head and Markov W2. Rank 5 uses its existing weights. Remove the copy column when using the rank-5 fallback.

## Read the budgets

**Unmeasured scenarios in tokens/s.** [Rates](rates.json) reuse [one B70's read and vector rates](../../../../../../hardware/intel-b70-230w/README.md) and a theoretical matrix rate. Links and storage are assumptions. These numbers compare schedules within a scenario. Use a matched run to set a performance target.

| Work at one slot, FP16 KV | Serial stages | Hide lookup and upload | Ideal resource overlap |
| --- | ---: | ---: | ---: |
| Plain decode, both modes | 64.43 | 65.53 | 273.56 |
| DSpark decode, both modes | 156.76 | 166.30 | 457.75 |
| Lossless prefill slice | 525.52 | 601.71 | 2,567.48 |
| Balanced prefill slice | 719.03 | 869.71 | 2,567.48 |

Decode starts after 2,048 tokens. The full-width DSpark case proposes five, verifies six target rows and commits four. [Sensitivity](sensitivity.csv) varies acceptance, prefix length, routing, staging, link speed, storage and host unpacking. Adaptive widths, trees and early exits require a trace. Prefill represents a final 128-row slice with a 1,920-token prefix. Do not multiply it into an end-to-end prompt time.

[Per-rank work](usage.csv) counts each touched packed weight once per group, distinct experts up to shard capacity, FP16 KV reads and approximate matrix FLOPs. The spread case cycles assignments across ranks. The skew test sends all hits in a layer to one remote peer. The model budgets a pull per active peer row and one FP32 return per remote hit. Streams follow layer owners. Mirror and head traffic are payload estimates. Check actual coalescing, candidate counts, partial reductions and transfer precision against a trace.

The [calculator](../../../../../../ep6.mjs) takes the slower of compute and read time per rank, the slowest rank per parallel group, then adds dependent groups. Balanced prefill allows matrix throughput. Decode and verification use the same vector proxy in both modes. The serial column adds link, host and random-read time. The next column overlaps lookup and upload with the rest. [Resource overlap](resources.csv) takes the largest resource total without layer dependencies. All three use the same traffic assumptions. They omit kernel gaps, dequantization, most elementwise work, contention outside the modeled fabric and runtime overhead.

## Compare a complete request

Run `node ep6.mjs sequence rates.local.json request.json result.json` with a fresh output path. This example models one slot with a fresh prompt, four fixed-width prefill chunks and full DSpark acceptance.

```json
{
  "mode": "balanced",
  "inputTokens": 2048,
  "outputTokens": 32,
  "prefillChunk": 512,
  "rowCone": true,
  "steps": [[6,6], [6,6], [6,6], [6,6], [6,6], [1,1]]
}
```

Set `steps` to null for plain decode. For linear DSpark, provide each pair as [target rows verified including the anchor, tokens committed]. Prefill produces the first output. Five complete steps emit 30 more tokens. The final single row emits the 32nd token without drafting. Replace the example with actual widths and commits before comparing times. Use `rowCone: false` for full depth. Variable chunk ramps, empty drafts and branching trees need separate traces.

The sequence model assumes resident weights, FP16 KV and standard Arcane mode settings. Balanced allows matrix execution during verification, FP16 expert pulls and FP16 returns except the first layer's FP32 return. Lossless and draft expert traffic use FP32. These mode assumptions replace the slice's pull-width setting. Each Markov column budgets another W2 read. Compute peaks and serialized transfers still give a scenario estimate.

Compare `prefill.serialUs` to first-token time and `decode.serialUs` to the remaining generation time after converting units. For Arcane's cumulative log counters, sum both phases across all requests including warmups. `expertOutputBytes` matches the definition of `ep exchange`, which includes local outputs and excludes pulls. `remoteExpertBytes` estimates remote pulls and returns under even routing. Use a transfer trace for actual link utilization.

## Rank stage gaps

For a separate diagnostic run with `B70_DSV41_BLOCK_PROFILE=1`, keep the harness JSON beside its matching `.stderr.log`. Run `node ep6-gaps-v2.mjs gaps rates.local.json request.json diag.json gaps.json`. Use the same fresh prompt and step schedule for warmup and every timed repetition. Check the actual step order against the request. The tool checks aggregate counters and compares the median warmed stage times with the modeled target work.

Capture and replay validate every block row, including warmups. Each count and timer must occur once. Counts must be positive integers and identical across repetitions. Extra fields must be unique finite unsigned decimals and are ignored for ranking. Use the v2 entry point for new inputs. It keeps the original log bytes and passes only validated rows to the frozen `ep6.mjs` calculator, whose digest is part of historical receipts.

Start with the largest positive `gapMs`. The stage timers combine prefill, verification and ordinary decode. Only the model splits those phases. Shared kernel costs are divided by bytes or FLOPs according to the limiting resource. Draft execution, tap injection and asynchronous disk service have separate budgets. Profiling adds waits and can disable overlap. Confirm a candidate improvement with unprofiled runs and exact output checks.

## Check on the host

1. Match local files with `node ep6.mjs verify-files MODEL_ROOT`. Use the repository's relative file layout. Add `--plain` to omit the draft. This reads headers and checks lengths. Add `--full` only during an idle window to verify payloads and print the file-set digest. A trusted matching local hash manifest also works.
2. Use the [measurement guide](../../../../../../MEASURE.md) with `python3 benchmark.py init run.json --ep6 balanced`. Repeat with `--plain` and with `--ep6 lossless`. Keep one slot, context 16,384, 2,048 fresh prompt tokens, 32 outputs and fixed greedy input IDs. Record the actual placement, draft head path and cache policy. Use stable public prompts and an independent expected output for each mode.
3. Check free RAM, per-rank VRAM and host activity before scheduling runs. Keep expert offload, alternate KV formats, multi-slot runs and other layouts in separate records. For DSpark, retain proposed, verified and committed row histograms, routing by rank, phase times, host reads and wait times in the local receipt. Collect traces separately from timed runs.
4. For [custom rates](rates.json), run `node ep6.mjs project rates.local.json NEW_DIRECTORY`. Use a copy of the rates file or export a six-rank probe record. Override both directions independently. Each link uses `src`, `dst`, `route`, `GBs` and `us`. Measured rates cover the full path. Staging charges the shared fabric twice. A staged edge selects the conservative single-owner draft head. Match the global fabric cap to the busiest shared uplink. Use the projected directory's own profile and CSV files.

## Historical comparison

[Wave 30C](https://github.com/steveseguin/b70-optimization-lab/blob/2015d1891a62adf9ce5f84fc40775c9abc1aa93e/results/deepseek41-wave30c.md) recorded 94.19 Balanced and 57.10 Lossless generation tokens/s at P2048 with the draft head split. [Wave 38](https://github.com/steveseguin/b70-optimization-lab/blob/2015d1891a62adf9ce5f84fc40775c9abc1aa93e/results/deepseek41-wave38.md) recorded 2,665.85 Balanced prefill tokens/s at P4096 with context 32,768 and eight outputs. Those runs use their own timing boundaries, routing and builds. Compare like phases, lengths and revisions before computing any speedup. The [profile](profile.json) keeps its validation status separate from those receipts.
