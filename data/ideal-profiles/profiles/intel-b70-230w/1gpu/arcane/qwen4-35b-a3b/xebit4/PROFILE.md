# Qwen4 XeBit4

[Intel Arc Pro B70 230 W](../../../../../../hardware/intel-b70-230w/README.md) / 1 GPU / qwen4exp / arcane

Modeled with Arcane Lossless, FP16 KV. Inference validation is [unmeasured](validation.json).

| Modeled metric | Value |
| --- | ---: |
| Prefill | 17144.65 tok/s |
| First token | 238.91 ms |
| Decode | 214.95 tok/s |
| Decode per committed token | 4.652 ms |
| End to end | 829.75 ms |
| Peak per GPU | 19.825 GiB |
| Peak host allocation | 19.388 GiB |

4096 fresh tokens, 128 output tokens, batch 1, 8192 context slots, FP16 KV, greedy sampling. Prefill includes the first output. Decode covers the remaining 127 tokens. Loading and tokenization are excluded.

Arcane uses XeBit4 weights, a Q8 head and a host INT8 lookup table. Routing assumption is `half`. See [projection bytes](expert-weights.csv) and the [Arcane trace map](../../../../../../models/qwen4-35b-a3b/arcane-map.csv).

## Throughput assumptions

| Scenario | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Resource ceiling | 25101.12 | 229.33 |
| Scheduled stages | 17144.65 | 214.95 |
| FP32 stress test | 3600.09 | 214.95 |

The resource ceiling assumes perfect overlap between resources for the same work. The stress test moves matrix work to the FP32 vector units. See [per-resource times](bounds.json) and [delay sensitivity](sensitivity.csv).

## Largest stage groups

| Phase | Stack | Group | Time (ms) | Phase share |
| --- | --- | --- | ---: | ---: |
| prefill | target | experts | 64.74 | 27.10% |
| prefill | target | attention projections | 42.35 | 17.73% |
| prefill | target | gather and reduce | 21.09 | 8.83% |
| prefill | target | DeltaNet recurrence | 19.81 | 8.29% |
| prefill | target | select and dispatch | 19.04 | 7.97% |
| decode | target | experts | 121.90 | 20.63% |
| decode | target | head | 119.75 | 20.27% |
| decode | target | attention projections | 114.98 | 19.46% |
| decode | target | attention input | 42.80 | 7.24% |
| decode | target | feedforward input | 42.80 | 7.24% |

[All groups](groups.csv) / [Operations](operations.csv) / [Tensors](tensors.csv) / [Memory](memory.json) / [Sensitivity](sensitivity.csv)

Use [profile.json](profile.json) for the step sequence, policies and assumptions. Check [manifest.json](manifest.json) for checkpoint revisions and hashes. See the [catalog guide](../../../../../../README.md) for trace comparison.
