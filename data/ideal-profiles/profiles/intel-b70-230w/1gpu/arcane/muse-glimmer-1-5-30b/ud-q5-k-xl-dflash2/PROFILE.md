# Muse Glimmer 1.5 30B DFlash-2

[Intel Arc Pro B70 230 W](../../../../../../hardware/intel-b70-230w/README.md) / 1 GPU / muse-glimmer / arcane

Modeled with Arcane Lossless, FP16 KV. Inference validation is [unmeasured](validation.json).

| Modeled metric | Value |
| --- | ---: |
| Prefill | 3391.90 tok/s |
| First token | 1207.58 ms |
| Decode | 96.74 tok/s |
| Decode per committed token | 10.337 ms |
| End to end | 2520.35 ms |
| Peak per GPU | 22.610 GiB |
| Peak host allocation | 0.000 GiB |

4096 fresh tokens, 128 output tokens, batch 1, 8192 context slots, FP16 KV, greedy sampling. Prefill includes the first output. Decode covers the remaining 127 tokens. Loading and tokenization are excluded.

The UD-Q5_K_XL GGUF mixes Q5_K, Q6_K and Q8_0 projections. The 52 layers use 39 sliding windows and 13 full attention layers. The schedule uses 256-token chunks and GPU embeddings. [Compare longer prompts](contexts.csv).

Each full verification assumes 3 accepted drafts out of 15 proposals with a Q4_K_M draft and full head. [Vary acceptance](acceptance.csv) before comparing a different yield.

## Throughput assumptions

| Scenario | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Resource ceiling | 3526.42 | 97.34 |
| Scheduled stages | 3391.90 | 96.74 |
| FP32 stress test | 436.61 | 85.76 |

The resource ceiling assumes perfect overlap between resources for the same work. The stress test moves matrix work to the FP32 vector units. See [per-resource times](bounds.json) and [delay sensitivity](sensitivity.csv).

## Largest stage groups

| Phase | Stack | Group | Time (ms) | Phase share |
| --- | --- | --- | ---: | ---: |
| prefill | target | feedforward | 926.04 | 76.69% |
| prefill | target | attention projections | 134.92 | 11.17% |
| prefill | target | attention output | 63.72 | 5.28% |
| prefill | target | sliding attention | 22.24 | 1.84% |
| prefill | target | attention input | 20.22 | 1.67% |
| decode | target | feedforward | 867.47 | 66.08% |
| decode | target | attention projections | 153.11 | 11.66% |
| decode | target | attention output | 70.20 | 5.35% |
| decode | draft | feedforward | 62.78 | 4.78% |
| decode | target | head | 52.23 | 3.98% |

[All groups](groups.csv) / [Operations](operations.csv) / [Tensors](tensors.csv) / [Memory](memory.json) / [Sensitivity](sensitivity.csv)

Use [profile.json](profile.json) for the step sequence, policies and assumptions. Check [manifest.json](manifest.json) for checkpoint revisions and hashes. See the [catalog guide](../../../../../../README.md) for trace comparison.
