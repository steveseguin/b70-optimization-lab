# DeepSeek 1214 prompt reading with experts on NVMe

<!-- campaign-closeout -->

## Question and identity

Does the [six-card dependency bound](2026-12-19-dsv41-row-cone.md) also help when every extra visit to a layer may read expert weights from disk? Wave-23N paired that bound with 512-token chunks for cold offload on two or four 32 GiB B70s. We ran Unsloth DeepSeek-V4.1-Flash-1214 with MXFP8 Engram, Q8_0 DSpark at depth 5, FP16 KV, Lossless mode and an 8,192-token context. Input embeddings ran on the host. The engine chose the host expert budget automatically.

These are controlled schedule comparisons on fixed technical excerpts. The standalone chat command used the old fallback template. All arms saw the same recorded inputs, including the same input IDs as the six-card run. Use the newer native chat measurements for conversational workloads.

## Outcome

Each speed column shows the prior schedule and the new schedule in tokens/s. The last two columns compare total disk reads and total throughput on the same five requests. Each policy ran twice in fresh processes, in A, B, B, A order.

| B70s and weights | Read 2,048 | Read 4,096 | Generate, five-prompt mean | Direct reads | Whole workload |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × IQ2_XXS | 126.26 → 137.23 (+8.69%) | 221.21 → 285.23 (+28.94%) | 31.32 → 31.13 (−0.60%) | −12.13% | +12.16% |
| 4 × Q3_K_XL | 44.65 → 49.32 (+10.46%) | 56.85 → 75.67 (+33.09%) | 13.01 → 12.86 (−1.11%) | −18.33% | +17.03% |
| 2 × IQ2_XXS | 72.54 → 82.51 (+13.75%) | 86.59 → 128.29 (+48.15%) | 14.27 → 14.45 (+1.24%) | −21.45% | +22.34% |

Prompt processing plus generation took 75.1 → 67.0 s, 249.1 → 212.9 s, 172.6 → 141.1 s respectively. These times exclude model loading. Each worker read 2,048, 4,096, 639, 640 and 3,053 tokens in that order. Each generated 128 greedy tokens on the first four prompts and 64 seeded tokens on the last. Every request started with an empty prompt cache. Already loaded experts remained available across requests within one worker.

All three layouts met the advance criteria of at least 5% higher throughput and at least 5% faster reading at both long lengths, with no more than 3% slower generation on average. The new schedule is the default for cold two- and four-card offload in row-independent Lossless mode. The checks exclude workers loading or collecting an expert profile. Use `--xeh off` to select the measured cold setup.

## What worked

The previous schedule processed the end of a long prompt in smaller chunks. That saved some layer work at the cost of more visits to each layer. Grouping those rows together amortized each streamed read. Applying the 127-position dependency bound within that schedule increased skipped token-layer evaluations from 39,936 to 90,624 across the five prompts. The measured disk traffic fell 12.1–21.4%. The fully resident path keeps its own schedule.

For each layout, two serial schedules and four assisted workers matched the all-40-layer serial reference for all 576 generated IDs, for 10,368 comparisons overall. Both IQ2 layouts also matched the earlier six-card reference. Each layout passed a separate 641-token prefix restore followed by 1,407 more prompt tokens and 128 matching output IDs. The assisted workers both accepted and rejected proposals. All reads used direct I/O. The journal showed no new GPU faults during these comparisons.

## What failed or remains uncertain

The throughput benefit came from reading the prompt. The experts left in memory can change following generation. On four-card Q3 the seeded 3,053-token request generated 7.28% more slowly, even though the prompt processed 32.42% faster. The 639-token input gains no extra skipped work. The 640-token input is the first one that can drop a layer on its initial chunk. Other quantizations, devices and profile-guided launches have no speed claim here.

## Evidence and patches

- The [structured record](../data/2026-12-19-dsv41-offload-row-cone.json) includes worker and prompt hashes, outputs, cache placement, per-rank totals, timings and the separate restore checks. The [corrected compiler audit](../data/2026-12-19-arcane-compiler-baseline.json) flags the same 19 of 4,411 kernels as before.
- The [runner](../arcane/tests/verify_dsv41_offload_row_cone.py) uses the command recorded there. Set `CONFIG` to `iq2_4`, `q3_4` or `iq2_2`. Use a fresh output directory for each. For the original inputs, use the checkout that first added this record, before the standalone chat template correction.
- The [graph](../arcane/src/models/deepseek41_graph.hpp) and [chunk planner](../arcane/include/runtime/deepseek41_speed_cone.hpp) expose `B70_DSV41_OFFLOAD_ROW_CONE=0` for the old policy. `B70_DSV41_CONE_RAMP256=1` explicitly enables the smaller tail. [CPU tests](../arcane/tests/test_dsv41_w21s_causal_cone_cpu.py) exercise profile loading, recording, rank count, explicit overrides, mode and row independence.

## When to revisit

Remeasure the chunk width if the available workspace increases, the expert cache changes or the cost of loading a layer falls. Keep profile-guided scheduling separate until profile contents and timing have been compared.
