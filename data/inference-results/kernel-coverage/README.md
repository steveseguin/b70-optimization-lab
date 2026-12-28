# Projection coverage for kernel tests

[Projection counts](projections.csv) · [Individual GGUF formats](gguf.csv) · [Scope and catalog digest](summary.json) · [Checkpoint explorer](https://mlbottleneck.com/checkpoints.html)

Use these tables to choose inputs for standalone performance and correctness tests. They count stored matrices. Timings, activation probabilities, routing balance and bytes moved per generated token require separate measurements.

## December 28, 2026 UTC census

The [pinned input catalog](https://github.com/steveseguin/ml-bottleneck/blob/39060b03ec067731b60adc18ca1ae2a55a6034f7/data/checkpoints/catalog.json) lists source revisions and verified files. The scan matched 2,459,023 projection entries in 1,814 groups. It recognized projections in 658 of 784 distinct Safetensors inventories and all 102 GGUF variants across 25 targets. The GGUF table lists zero-based block IDs for each group. For Qwen4 UD-Q4_K_XL, the 40 gate and up blocks each split into 24 Q4_K and 16 Q5_K tensors. The down path contains 24 Q6_K and 16 Q5_K tensors. Muse INT4 uses Q4_K for all 52 blocks of each listed projection.

The Qwen3.8 Flash Next UD-Q4 and UD-Q5 headers did not reconcile with the declared file lengths. They remain excluded. Q8_0 passed. The [Xe1 receipt](../../../arcane/tests/xe_lpg_265k/README.md) uses the Qwen4 shape mix to select separate prefill schedules. Xe2 still needs measured, target-specific passes before changing its dispatcher.

## Where to start

| Workload | Outer × inner | First comparison |
| --- | --- | --- |
| Qwen4-35B-A3B and Qwen3-Coder-Next routed experts | 512 × 2,048 gate/up and 2,048 × 512 down | Test each actual tensor type in the [per-format table](gguf.csv). Compare selected expert IDs, weighted reductions and total layer time before varying batching. |
| Muse Glimmer 1.5 30B INT4 | 19,968 × 6,656 gate/up and 6,656 × 19,968 down | Benchmark Q4_K single-token reads separately from short prefill tiles. Include uneven batches and compare greedy IDs. |
| Muse attention | 4,096 × 6,656 query and gate, 256 × 6,656 key and value | Check whether reuse across heads changes bandwidth or latency under realistic KV lengths. |

Do not assume the precision in a filename applies to every projection. For example, the same nominal GGUF family may use Q4_K in gate/up and Q6_K in down. Compare each candidate with its own device baseline and the same checkpoint. The census changes no device kernels or launch defaults.

## Counting rules

- Shapes are the last two stored axes in row-major order after the GGUF reader reverses its dimension list. Leading singleton axes are padding in some Muse exports. For stacked experts these axes describe one expert matrix.
- A tensor directory entry counts once. A stack of 256 experts counts once, while 256 individual matrices count 256 times. Use `distinct_models` to prioritize cross-model coverage. A target is counted once per group even when several GGUF variants contain that shape. Different repositories may still be fine-tunes of the same architecture.
- The reader recognizes named decoder projections and omits embeddings, the output vocabulary matrix, norms, vision, audio and unknown naming schemes. Separate extra prediction blocks are excluded when GGUF declares them. A fused projection stays fused. Packed Safetensors may use a storage shape different from the logical matrix. Do not treat the storage type as the arithmetic precision.
- `inventories` counts distinct canonical Safetensors revisions and selected GGUF variants. `matched` counts those with at least one recognized projection. A missing group means no match in this sample.

## Rebuild

Run the [ML Bottleneck scanner](https://github.com/steveseguin/ml-bottleneck/tree/main/data/checkpoints) through the catalog build. Keep the cache outside both checkouts. From the lab root, use the same cache and the generated catalog.

```sh
python -B data/inference-results/kernel-coverage/summarize.py "$cache" ../ml-bottleneck/data/checkpoints/catalog.json
```

The script checks that the cached inventories match the indicated revisions, tensor counts and payload lengths. It checks GGUF identities against the catalog, then writes the CSV files and the input catalog's SHA-256 to this folder. To reproduce a historical census, use the matching pinned catalog and metadata cache. A new discovery run follows current model revisions and trending lists.
