# Glimmer 1.5: rows per subgroup chosen to fit one wave

<!-- campaign-closeout -->

## Question and identity

Glimmer's verification kernel lets each subgroup compute one, two or four output rows. Every choice gives the same bits: each output keeps the same lane mapping, 4-term dot products, accumulator order and subgroup sum. Only which rows share a subgroup changes. The old rule used two rows for matrices of at least 4,096 rows when checking up to four rows, and one row otherwise. An [earlier screen](2026-12-19-muse-glimmer-15-step-budget.md) closed four rows per subgroup on the widest one-card matrices (+5.2% to +46.4%).

A step-time probe showed that on two and four cards each card's matrices are much narrower: 1,024 to 9,984 rows. Does the best choice depend on how many subgroups a launch makes?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), FP16 KV, Lossless mode and greedy decoding. The control was the [split-draft engine](2026-12-19-muse-glimmer-15-draft-split.md), `b96e0ddb96db`; the candidate engine was `0ae251a9fff1`.

## Outcome

Adopted as the default. Every output ID, stop and draft counter matched the control engine.

| Cards | Draft depth | Control, tokens/s | Row tiles, tokens/s | Change | Prompt reading |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | none | 31.53 | 31.69 | +0.5% | 0.0% |
| 1 | 3 | 59.62 | 60.08 | +0.8% | 0.0% |
| 1 | 4 | 51.39 | 60.65 | +18.0% | −0.5% |
| 2 | none | 47.17 | 48.63 | +3.1% | −0.1% |
| 2 | 3 | 87.45 | 94.65 | +8.2% | +0.8% |
| 2 | 4 | 83.36 | 97.02 | +16.4% | +0.5% |
| 4 | 3 | 123.45 | 123.95 | +0.4% | +0.3% |

Each row is an A, B, B, A comparison with a fresh worker per run, three prompts and 256 output tokens. The two-card gain at depth three (+8.2%) is larger than the screen's projection savings predict: about 1.1 ms of a step near 33 ms. We have not broken down the difference. Depth four gains the most, because its five-row checks previously used one row per subgroup. In these runs depth four (60.65 and 97.02 tokens/s) was faster than depth three (60.08 and 94.65) on one and two cards. The default depth stays three until a same-session depth comparison settles it.

## What worked

A B70 runs 2,048 subgroups at once at 128 registers per thread: 32 Xe-cores, 8 vector engines each, 8 threads each. The [kernel screen](muse-glimmer-15/probes/tile_screen.cpp) timed each per-layer launch on card 5 with real layer-0 weights at every row count from one to eight. It rotated through weight copies so that no timing read from cache, and it required every tile to match one row per subgroup bit for bit.

The fastest tile was usually the fewest rows per subgroup that kept a launch within one wave:

| Launch (rows on rank 0) | Cards | Old tile | Best at four rows | Change |
| --- | ---: | --- | --- | ---: |
| Q, K, V and gate in one launch (4,352) | 2 | 2 | 4 | −13.8% |
| Attention output (3,328) | 2 | 1 | 2 | −21.8% |
| Feed-forward down (3,328) | 2 | 1 | 2 | −8.0% |
| Attention output (6,656) | 1 | 2 | 4 | −11.2% |
| Q, K, V and gate (2,304) | 4 | 2 | 2 | none |
| Attention output and down (1,664) | 4 | 1 | 1 | none |

The new rule takes one row if the launch already fits a wave, then two rows if that fits. It takes four rows only if that fits a wave and rows × input width is at most 40,000. Otherwise it takes two rows, now at every row count. The last limit keeps the one-card down projection, with its 19,968-column input, at two rows from three rows up. It also keeps the two-card shared launch at two rows from seven rows up. The screen measured 96 cases: four launch kinds, three card counts, one to eight rows. The rule picked the fastest tile in 86. In seven of the other ten it took the old rule's tile or one as fast. In three it was slower than the old rule: the one-card attention output at one and two rows (+2.0%, +1.3%) and the two-card shared launch at eight rows (+1.1%).

Summed over a full pass of those launches (52 layers, gate/up excluded) and the output head, the new rule changes projection time by:

| Cards | One row | Three rows | Four rows | Five rows |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −1.3% | −0.6% | −1.1% | −21.6% |
| 2 | −7.8% | −14.8% | −10.4% | −23.8% |
| 4 | 0 | 0 | 0 | −14.8% |

The fused gate/up/SwiGLU launch is not covered by the rule. Two or four outputs per subgroup made it 4.7% to 166% slower at every card count and row count ([gate/up screen](muse-glimmer-15/probes/gate_up_screen.cpp)). It keeps one output per subgroup.

## What failed or remains uncertain

Four cards gain nothing at the default depth: their per-card launches already fit one wave with the old tiles. The 40,000 limit is a measured boundary, not a derived one.

## Evidence and patches

The rule is `tile_rows` in [the uniform Q4_K kernel](../arcane/include/kernels/dpas/xe2_q4k_uniform.hpp). The [record](../data/2026-12-19-muse-glimmer-15-row-tiles.json) holds the kernel screens and every A/B run with output digests and draft counters.

## When to revisit

Re-measure on a different card or register mode: the wave size is part of the rule.
