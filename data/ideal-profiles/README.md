# Ideal inference profiles

Choose the exact board, GPU count, implementation and checkpoint before comparing a run. The [Intel Arc Pro B70 at 230 W](hardware/intel-b70-230w/README.md) has measured hardware rates. The times below come from the model. See each profile's `validation.json` for matching inference runs.

| 1 GPU | Implementation | Case | First token | Modeled decode |
| --- | --- | --- | ---: | ---: |
| [Qwen4 35B A3B XeBit4](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4/PROFILE.md) | Arcane qwen4exp | `qwen` | 238.91 ms | 214.95 tok/s |
| [Qwen4 XeBit4 + DFlash-2](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4-dflash2/PROFILE.md) | Arcane qwen4exp | `three` | 240.20 ms | 439.46 tok/s |
| [Llama 3 8B FP16](profiles/intel-b70-230w/1gpu/dense/llama3-8b/fp16/PROFILE.md) | Dense logical control | `llama` | 345.84 ms | 36.74 tok/s |

All three use 4,096 fresh prompt tokens, 128 outputs, batch 1, FP16 KV and greedy sampling. Decode starts after the first output and counts 127 committed tokens. The schedule excludes loading and tokenization. Real kernel fusion, launch gaps, host processing, cache effects and available memory can change the result.

The DFlash-2 case assumes three accepted drafts per seven proposals. With eight routed experts per token, the `half` scenario adds four distinct experts per extra row until the layer is full. Check [acceptance and routing](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4-dflash2/acceptance.csv) against the actual trace. A shorter final step can use fewer experts.

## Inspect a kernel

From this folder, use Python 3.9+ with the standard library. The first two prefill steps occupy indices 0 and 1. Step 2 starts decode at position 4,096.

```sh
python reference.py verify
python reference.py stage qwen 2 target/0/experts
python reference.py stage three 2 target/0/experts
python reference.py gemm fp16 1 4096 14336
```

Use `groups.csv` to pick a stage, then `operations.csv` for its shape, logical bytes, work and duration. Step ranges are inclusive and separated by `|`. The event number orders stages within a step. Join `tensor_inventory` and `tensor_group` with `tensors.csv` for the storage layout. The [Arcane map](models/qwen4-35b-a3b/arcane-map.csv) links groups to code at a pinned revision. Check the actual launch boundaries in your build.

For each stage the scheduler adds the fixed delay to the largest resource time. Read and write counts are logical bytes. Measure physical DRAM traffic separately. The GEMM lookup uses exact dtype and M, K, N on the Intel board. Check layout and packing before comparing a dense probe with a quantized kernel.

## Compare a trace

Write files outside the catalog. To inspect every event or prepare a comparison, run the following commands from this folder.

```sh
python reference.py expand three ../three-events.csv
python reference.py template three 2 target/0/experts > ../trace.json
```

Fill in the run and build IDs, device, evidence, observed step settings, expert counts and kernel timestamps in microseconds. Use a common clock. For a fused kernel, pass all adjacent operation names to `template` and include every launch exactly once. Confirm matching workload, complete mapping and output parity. Run `python reference.py compare ../trace.json`.

The result separates time with at least one active launch from the span including gaps. Ratios require matching observations and explicit operator checks. A stage gap cannot establish a request speedup. Use unprofiled, repeated runs for end-to-end comparisons. Keep their evidence in the lab and link only matched real runs by profile ID in `validation.json`. Keep older [measurements](historical/qwen4-single-card.csv) separate.

## Record inference measurements

After verifying a matched run with the [B70 validation harness](https://github.com/steveseguin/ml-bottleneck/blob/main/docs/b70-validation.md), append one record to the matching `validation.json` and set the file's status to `measured`. Keep raw receipts with the lab run.

| Record fields | Source |
| --- | --- |
| `profileId`, `board`, `build`, `session` | Exact reference ID, board key, runtime revision and session ID |
| `kind`, `status`, `timing`, `outputParity` | Require `measured`, `matched`, `unprofiled` and `pass` respectively |
| `count`, `prefillTokS`, `decodeTokS` | At least two timed runs and their median rates, excluding warmups |
| `evidence` | Link to the run, receipts and parity check |

## Replay or extend

[The index](index.json) records workloads, checkpoint headers, board identity and [topology](topology/single-gpu.json). Use an independent calibration for ASRock boards. For two GPUs, record each board, placement, directional peer rates, host staging and collectives before modeling a distributed schedule. The current catalog replays single-GPU entries only.

In [ml-bottleneck](https://github.com/steveseguin/ml-bottleneck), choose **Replay a reference** in the offline profiler. To rebuild from headers with Node 22+, run these commands from that repository's root.

```sh
npm run build:sdk
node scripts/ideal-profiles.mjs check
node scripts/ideal-profiles.mjs export ../reports
```

Use a new export directory. After updating inputs or validation records, run `node scripts/ideal-profiles.mjs build` to regenerate the tables and checksums. Preserve existing validation records with the profile they measured. Sync the complete `data/ideal-profiles/` directory between repositories and run `python reference.py verify` in each copy.
