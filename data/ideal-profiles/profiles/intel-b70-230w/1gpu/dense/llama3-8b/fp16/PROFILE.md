# Llama 3 8B FP16

[Intel Arc Pro B70 230 W](../../../../../../hardware/intel-b70-230w/README.md) / 1 GPU / llama / dense

These are conditional estimates. Check [validation.json](validation.json) for measured inference runs.

| Modeled metric | Value |
| --- | ---: |
| Prefill | 11843.65 tok/s |
| First token | 345.84 ms |
| Decode | 36.74 tok/s |
| Decode per committed token | 27.221 ms |
| End to end | 3802.93 ms |
| Peak per GPU | 15.629 GiB |
| Peak host allocation | 0.000 GiB |

4096 fresh tokens, 128 output tokens, batch 1, 8192 context slots, FP16 KV, greedy sampling. Prefill includes the first output. Decode covers the remaining 127 tokens. Loading and tokenization are excluded.

## Largest stage groups

| Phase | Stack | Group | Time (ms) | Phase share |
| --- | --- | --- | ---: | ---: |
| prefill | target | feedforward | 251.69 | 72.78% |
| prefill | target | attention projections | 35.98 | 10.41% |
| prefill | target | dense attention | 24.01 | 6.94% |
| prefill | target | attention output | 24.00 | 6.94% |
| prefill | target | attention input | 3.77 | 1.09% |
| decode | target | feedforward | 2494.91 | 72.17% |
| decode | target | attention projections | 358.33 | 10.37% |
| decode | target | attention output | 239.63 | 6.93% |
| decode | target | head | 232.42 | 6.72% |
| decode | target | dense attention | 122.70 | 3.55% |

[All groups](groups.csv) / [Operations](operations.csv) / [Tensors](tensors.csv) / [Memory](memory.json) / [Sensitivity](sensitivity.csv)

Use [profile.json](profile.json) for the step sequence, policies and assumptions. Check [manifest.json](manifest.json) for checkpoint revisions and hashes. See the [catalog guide](../../../../../../README.md) for trace comparison.
