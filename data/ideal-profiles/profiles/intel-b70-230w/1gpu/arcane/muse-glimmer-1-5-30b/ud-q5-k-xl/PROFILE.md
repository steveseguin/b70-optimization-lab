# Muse Glimmer 1.5 30B plain

[Intel Arc Pro B70 230 W](../../../../../../hardware/intel-b70-230w/README.md) / 1 GPU / muse-glimmer / arcane

Modeled with Arcane Lossless, FP16 KV. Inference validation is [unmeasured](validation.json).

| Modeled metric | Value |
| --- | ---: |
| Prefill | 3410.23 tok/s |
| First token | 1201.09 ms |
| Decode | 27.87 tok/s |
| Decode per committed token | 35.880 ms |
| End to end | 5757.79 ms |
| Peak per GPU | 20.726 GiB |
| Peak host allocation | 0.000 GiB |

4096 fresh tokens, 128 output tokens, batch 1, 8192 context slots, FP16 KV, greedy sampling. Prefill includes the first output. Decode covers the remaining 127 tokens. Loading and tokenization are excluded.

The UD-Q5_K_XL GGUF mixes Q5_K, Q6_K and Q8_0 projections. The 52 layers use 39 sliding windows and 13 full attention layers. The schedule uses 256-token chunks and GPU embeddings. [Compare longer prompts](contexts.csv).

## Throughput assumptions

| Scenario | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Resource ceiling | 3546.16 | 28.04 |
| Scheduled stages | 3410.23 | 27.87 |
| FP32 stress test | 439.05 | 27.87 |

The resource ceiling assumes perfect overlap between resources for the same work. The stress test moves matrix work to the FP32 vector units. See [per-resource times](bounds.json) and [delay sensitivity](sensitivity.csv).

## Largest stage groups

| Phase | Stack | Group | Time (ms) | Phase share |
| --- | --- | --- | ---: | ---: |
| prefill | target | feedforward | 926.04 | 77.10% |
| prefill | target | attention projections | 134.92 | 11.23% |
| prefill | target | attention output | 63.72 | 5.31% |
| prefill | target | sliding attention | 22.24 | 1.85% |
| prefill | target | attention input | 20.22 | 1.68% |
| decode | target | feedforward | 3434.13 | 75.36% |
| decode | target | attention projections | 598.99 | 13.15% |
| decode | target | attention output | 269.95 | 5.92% |
| decode | target | head | 204.67 | 4.49% |
| decode | target | sliding attention | 20.67 | 0.45% |

[All groups](groups.csv) / [Operations](operations.csv) / [Tensors](tensors.csv) / [Memory](memory.json) / [Sensitivity](sensitivity.csv)

Use [profile.json](profile.json) for the step sequence, policies and assumptions. Check [manifest.json](manifest.json) for checkpoint revisions and hashes. See the [catalog guide](../../../../../../README.md) for trace comparison.
