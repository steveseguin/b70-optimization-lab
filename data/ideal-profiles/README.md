# Ideal inference profiles

Start with the [measured six-card gaps and per-layer budgets](../inference-results/README.md) to choose an optimization, rerun the benchmark or contribute a new result. See the [single-card hardware sweep](../inference-results/hardware/intel-b70-230w-20261227/README.md) for a separate bandwidth and launch cross-check.

For **six B70s**, open [DeepSeek V4.1 Flash 1214](profiles/b70-ep6/6gpu/arcane/deepseek-v4-1-flash-1214/ud-iq2-xxs-mxfp8/PROFILE.md) for per-rank weights, expert traffic, NVMe reads and DSpark scenarios. To [measure a system or contribute results](MEASURE.md), use the same record format on any inference hardware.

Choose a profile for the [Intel Arc Pro B70 at 230 W](hardware/intel-b70-230w/README.md). The board rates are measured. The table gives **modeled decode in tokens/s** and first-token latency. The last two columns add delay per logical stage to test sensitivity. Real kernels can fuse or split stages, so the empty-queue gap cannot be applied directly to a model.

<!-- profiles -->
| Single Intel B70 | Mode and precision | Validation | First token | Decode | +5 us | +19 us |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen4 XeBit4](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4/PROFILE.md) | Arcane Lossless, FP16 KV | [unmeasured](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4/validation.json) | 238.91 ms | 214.95 | 138.99 | 69.87 |
| [Qwen4 XeBit4 + DFlash-2](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4-dflash2/PROFILE.md) | Arcane Lossless, FP16 KV | [unmeasured](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4-dflash2/validation.json) | 240.20 ms | 439.46 | 328.68 | 192.68 |
| [Llama 3 8B FP16](profiles/intel-b70-230w/1gpu/dense/llama3-8b/fp16/PROFILE.md) | Dense FP16, FP16 KV | [unmeasured](profiles/intel-b70-230w/1gpu/dense/llama3-8b/fp16/validation.json) | 345.84 ms | 36.74 | 35.06 | 31.09 |
| [Muse Glimmer 1.5 30B plain](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl/PROFILE.md) | Arcane Lossless, FP16 KV | [unmeasured](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl/validation.json) | 1201.09 ms | 27.87 | 26.38 | 22.93 |
| [Muse Glimmer 1.5 30B DFlash-2](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl-dflash2/PROFILE.md) | Arcane Lossless, FP16 KV | [unmeasured](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl-dflash2/validation.json) | 1207.58 ms | 96.74 | 91.48 | 79.39 |
<!-- end profiles -->

All cases use 4,096 fresh tokens, 128 outputs, batch 1 and greedy sampling. Prefill produces the first token. Decode covers 127 committed tokens. Loading and tokenization are excluded.

For **Muse Glimmer 1.5**, use the [measurement guide](MUSE.md) for the UD-Q5_K_XL target and Q4_K_M draft. Compare the [plain](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl/contexts.csv) and [DFlash](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl-dflash2/contexts.csv) estimates at 4K, 32K and 64K.

## How much does acceptance matter?

| Drafts accepted per full step | [Qwen4, 7 proposals](profiles/intel-b70-230w/1gpu/arcane/qwen4-35b-a3b/xebit4-dflash2/acceptance.csv) | [Muse, 15 proposals](profiles/intel-b70-230w/1gpu/arcane/muse-glimmer-1-5-30b/ud-q5-k-xl-dflash2/acceptance.csv) |
| ---: | ---: | ---: |
| 1 | 220.75 tok/s | 48.45 tok/s |
| 3 | 439.46 tok/s | 96.74 tok/s |
| 5 | 647.72 tok/s | 141.46 tok/s |

Both profiles assume three accepted drafts per full step. The last step can be shorter. Qwen4 uses eight routed experts per token. The `half` scenario adds four distinct experts per extra row until the layer is full.

## Read the limits

Each profile includes `bounds.json`. Its resource ceiling assumes perfect overlap between resources for the selected workload. Scheduled performance includes operation order, packing, modeled traffic, fusion and a 0.521 us stage delay. The FP32 stress test shares the vector rate between matrix and vector work. Check real dispatch and arithmetic before choosing a target.

Expected throughput stays empty until at least two matched sessions exist on the same build. It uses the median of those session medians. Evaluate it against a separate run. The 19.479 us empty-queue gap and the 0.521 us event duration measure different intervals. See the [hardware probes](hardware/intel-b70-230w/README.md).

## Inspect a kernel

From this folder, use Python 3.9+ with the standard library. The first decode step is 2 for Qwen4 and Llama and 16 for Muse. All start at position 4,096.

```sh
python3 reference.py verify
python3 reference.py stage qwen 2 target/0/experts
python3 reference.py stage three 2 target/0/experts
python3 reference.py stage muse 16 target/0/feedforward
python3 reference.py gemm fp16 1 4096 14336
```

Use `groups.csv` to pick a stage, then `operations.csv` for its shape, logical bytes, work and duration. Step ranges are inclusive and separated by `|`. The event number orders stages within a step. Join `tensor_inventory` and `tensor_group` with `tensors.csv` for the storage layout. The [Arcane map](models/qwen4-35b-a3b/arcane-map.csv) links groups to code at a pinned revision. Check the actual launch boundaries in your build.

For each stage the scheduler adds the fixed delay to the largest resource time. Read and write counts are logical bytes. Measure physical DRAM traffic separately. The GEMM lookup uses exact dtype and M, K, N on the Intel board. Check layout and packing before comparing a dense probe with a quantized kernel.

## Compare a trace

Write files outside the catalog. To inspect every event or prepare a comparison, run the following commands from this folder.

```sh
python3 reference.py expand three ../three-events.csv
python3 reference.py template three 2 target/0/experts > ../trace.json
```

Fill in the run and build IDs, device, evidence, observed step settings, expert counts and kernel timestamps in microseconds. Use a common clock. For a fused kernel, pass all adjacent operation names to `template` and include every launch exactly once. Confirm matching workload, complete mapping and output parity. Run `python3 reference.py compare ../trace.json`.

Use `python3 reference.py rank ../range1.json ../range2.json` to sort mapped ranges from one trace by excess time. Each launch and logical stage can appear only once.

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

[The index](index.json) separates browser profiles from multi-device systems. Use an independent calibration for each board and power limit. Record each rank, placement, directed paths and shared links before comparing distributed runs.

In [ml-bottleneck](https://github.com/steveseguin/ml-bottleneck), choose **Replay a reference** in the offline profiler. To rebuild from headers with Node 22+, run these commands from that repository's root.

```sh
npm run build:sdk
node scripts/ideal-profiles.mjs check
node scripts/ideal-profiles.mjs export ../reports
```

Use a new export directory. After updating inputs or validation records, run `node scripts/ideal-profiles.mjs build` to regenerate the tables and checksums. Preserve existing validation records with the profile they measured. Sync the complete `data/ideal-profiles/` directory between repositories and run `python3 reference.py verify` in each copy.
