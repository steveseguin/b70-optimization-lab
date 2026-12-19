# Glimmer 1.5: fewer launches per layer

<!-- campaign-closeout -->

## Question and identity

The [step budget](2026-12-19-muse-glimmer-15-step-budget.md) found 8.8 ms of a 57.1 ms assisted step outside the Q4_K projections, mostly small kernels and one attention launch per checked row. Can those launches be merged without changing a single output bit?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) on 32 GiB Arc Pro B70s with FP16 KV, Lossless mode and greedy decoding. The control was the engine measured on the [results page](../results/2026-12-19-glimmer-deepseek.md) (`c6b89c1f8319`).

## Outcome

Adopted as the default. Assisted generation rose 11.6% on one card, 18.4% on two and 23.8% on four. Every output ID, stop and draft counter matched the control engine.

| Cards | Draft depth | Control, tokens/s | Fused, tokens/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | none | 29.52 | 30.27 | +2.5% |
| 1 | 3 | 52.56 | 58.65 | +11.6% |
| 2 | 3 | 66.03 | 78.20 | +18.4% |
| 4 | 3 | 82.93 | 102.66 | +23.8% |

Each row is an A, B, B, A comparison with a fresh worker per run, three prompts and 256 output tokens. Prompt reading did not change (−0.2% to +0.25%). `B70_MUSE_FUSED=0` restores the separate launches.

## What worked

Three changes, each repeating the arithmetic and reduction order of the kernels it replaces:

- **Query and key preparation in one kernel.** Per-head RMSNorm of queries and keys, rotary positions on sliding-window layers, the FP16 KV write and the ring copy now run in one launch instead of up to six.
- **Residual addition and the next norm together.** Each post-norm residual addition also writes the following RMSNorm, including the next layer's attention norm. That removes one launch after attention and one per layer boundary.
- **One attention launch for all checked rows.** Split-K attention takes each row's split count and boundaries from that row's own history length. When every checked row sees at least 128 keys, all rows can share one launch and still reproduce the one-row result. Rows with shorter histories keep the old per-row path.

On one card, the [step probe](muse-glimmer-15/probes/steps.cpp) timed a target check of four rows at 45.6 ms instead of 50.4 ms. The time outside the projections fell from 8.8 to 4.0 ms. A whole step at depth three fell from 57.1 to 51.8 ms. These are diagnostic timings, not headline speeds. The gain grows with more cards, likely because each card still launches the full set of small kernels while its share of the projections shrinks.

## What failed or remains uncertain

The A/B prompts are short. At the [suite's](../results/2026-12-19-glimmer-deepseek.md) longer contexts the batched attention should save more: in the probe, four rows over 3,000 keys took 4.15 ms in one launch against 9.54 ms row by row. The suite has not been rerun on this engine, so the published speeds remain those of the control engine.

The second norm kernel first compiled for 32-lane subgroups. The lab's kernel audit requires 16. Its reductions run through shared memory in a fixed order, so the width cannot change results. The build now pins 16 lanes, and the probe passed again afterwards.

## Evidence and patches

The [exactness probe](muse-glimmer-15/probes/fused.cpp) runs the old kernel sequence and the fused kernels on identical random inputs at the Glimmer shapes. It covers the per-card shapes of one, two and four cards, ring and global layers, aliased buffers and 1 to 256 rows. All 416 fused cases and 630 batched-attention cases matched byte for byte, including the caches. The [kernels](../arcane/src/models/muse_glimmer_fused.hpp) and their use in [the Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp) are in the tree. The [record](../data/2026-12-19-muse-glimmer-15-fused-launches.json) holds every A/B run with output digests and rates, plus the probe and step-probe lines.

## When to revisit

Rerun the twelve-task suite on this engine before quoting new headline speeds. Revisit if the attention kernel's split rule changes, since the shared launch relies on splits that depend only on each row's history. The next lever in the step budget is fewer activation loads when the target checks four rows.
