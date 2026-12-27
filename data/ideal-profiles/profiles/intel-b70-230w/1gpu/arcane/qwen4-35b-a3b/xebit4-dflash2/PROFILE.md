# Qwen4 XeBit4 + DFlash-2

[Intel Arc Pro B70 230 W](../../../../../../hardware/intel-b70-230w/README.md) / 1 GPU / qwen4exp / arcane

Modeled with Arcane Lossless, FP16 KV. Inference validation is [unmeasured](validation.json).

| Modeled metric | Value |
| --- | ---: |
| Prefill | 17052.54 tok/s |
| First token | 240.20 ms |
| Decode | 439.46 tok/s |
| Decode per committed token | 2.276 ms |
| End to end | 529.19 ms |
| Peak per GPU | 20.406 GiB |
| Peak host allocation | 19.513 GiB |

4096 fresh tokens, 128 output tokens, batch 1, 8192 context slots, FP16 KV, greedy sampling. Prefill includes the first output. Decode covers the remaining 127 tokens. Loading and tokenization are excluded.

Arcane uses XeBit4 weights, a Q8 head and a host INT8 lookup table. Routing assumption is `half`. See [projection bytes](expert-weights.csv) and the [Arcane trace map](../../../../../../models/qwen4-35b-a3b/arcane-map.csv).

Each full verification assumes 3 accepted drafts out of 7 proposals with a Q4_0 draft and shortlist head. [Vary acceptance](acceptance.csv) before comparing a different yield.

## Throughput assumptions

| Scenario | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Resource ceiling | 24982.31 | 457.05 |
| Scheduled stages | 17052.54 | 439.46 |
| FP32 stress test | 3570.61 | 439.46 |

The resource ceiling assumes perfect overlap between resources for the same work. The stress test moves matrix work to the FP32 vector units. See [per-resource times](bounds.json) and [delay sensitivity](sensitivity.csv).

## Largest stage groups

| Phase | Stack | Group | Time (ms) | Phase share |
| --- | --- | --- | ---: | ---: |
| prefill | target | experts | 64.74 | 26.95% |
| prefill | target | attention projections | 42.35 | 17.63% |
| prefill | target | gather and reduce | 21.09 | 8.78% |
| prefill | target | DeltaNet recurrence | 19.81 | 8.25% |
| prefill | target | select and dispatch | 19.04 | 7.93% |
| decode | target | experts | 133.19 | 46.09% |
| decode | target | head | 30.55 | 10.57% |
| decode | target | attention projections | 29.22 | 10.11% |
| decode | target | attention input | 11.03 | 3.82% |
| decode | target | feedforward input | 11.03 | 3.82% |

[All groups](groups.csv) / [Operations](operations.csv) / [Tensors](tensors.csv) / [Memory](memory.json) / [Sensitivity](sensitivity.csv)

Use [profile.json](profile.json) for the step sequence, policies and assumptions. Check [manifest.json](manifest.json) for checkpoint revisions and hashes. See the [catalog guide](../../../../../../README.md) for trace comparison.
