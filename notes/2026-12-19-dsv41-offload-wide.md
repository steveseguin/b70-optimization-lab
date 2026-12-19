# DeepSeek Flash 1214 prompt batches of 1,024 rows with streamed experts

<!-- campaign-closeout -->

## Question and identity

When experts stream from NVMe, does reading a prompt 1,024 rows at a time instead of 512 cut the time to the first token? A larger batch lets more prompt tokens use an expert before the worker has to load it again.

We used the [Unsloth 1214 release](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) with separate MXFP8 Engram weights and the Q8_0 DSpark assistant at depth five, on four 32 GiB Arc Pro B70s. Each comparison started four new Lossless workers in narrow, wide, wide, narrow order, with FP16 KV, an 8,192-token context, `--xeh off` and no prompt reuse. Each worker read five prompts of 639 to 4,096 tokens and answered each one. The change is in commit `7a8b2259bc` behind `B70_DSV41_OFFLOAD_WIDE=1`.

## Outcome

It did not help. On four-card IQ2 the wider batches read prompts **0.79% faster** on average and generated **4.9% slower**. The five requests took 1.6% longer in total. The default stays at 512 rows, and the 1,024-row path stays opt-in.

| Prompt tokens | Reading, tokens/s (512 → 1,024 rows) | Generation, tokens/s |
| ---: | ---: | ---: |
| 639 | 153.30 → 163.23 (+6.48%) | 35.65 → 35.88 (+0.64%) |
| 640 | 181.99 → 181.07 (−0.51%) | 36.35 → 33.88 (−6.80%) |
| 2,048 | 135.35 → 132.93 (−1.79%) | 27.95 → 24.68 (−11.68%) |
| 3,053 | 251.71 → 252.34 (+0.25%) | 26.86 → 26.70 (−0.57%) |
| 4,096 | 285.16 → 285.89 (+0.26%) | 33.66 → 31.46 (−6.52%) |
| Mean | 201.50 → 203.09 (+0.79%) | 32.09 → 30.52 (−4.90%) |

Each value averages two workers. The bar was at least 15% faster reading at both 2,048 and 4,096 tokens, 10% more work per second and no more than 3% lower generation. All output IDs and draft counts matched, and no GPU faults were logged.

The wider buffers leave less card memory for cached experts. The wide workers promoted 21% fewer experts into card memory (22,949 against 29,178) and read 1.8% more data from NVMe. Fewer cached experts fit the slower generation. Reading did not speed up either, and total NVMe reads did not fall.

## What worked

Before the live runs, single-card checks compared the 512-row and 1,024-row operators in the same executable. Dense projections, Engram, attention, the compressed cache, expert banks and the card exchange all matched every value, including 513, 1,023 and 1,024 rows with irregular routing. The full IQ2 worker matched a resident six-card reference in every committed source value and every score.

## What failed or remains uncertain

On four-card Q3, the first wide serial check stopped before any timing. One worker differed from the 512-row reference in 21 consecutive score rows during the answer to the 4,096-token prompt. The largest change was 0.398 in the first row, falling to below 0.003. The chosen IDs and the committed source values stayed identical. Four fresh repeats did not show it: the same prompt alone, all seven prompts in their original order, and two runs of a diagnostic build that recorded routes, expert weights and activations at that position. The 512-row worker matched at the same step. We kept the Q3 wide path held, and did not run its timed comparison or the two-card IQ2 comparison. Later that day the same kind of one-time change was traced to streamed experts read before the copy engine's writes were visible, and fixed: see [the staging fix](2026-12-19-dsv41-offload-stage-visibility.md).

## Evidence and patches

The [record](../data/2026-12-19-dsv41-offload-wide.json) holds both four-card records with per-worker rates, model and build identities, input and output digests, state digests, NVMe reads and expert placement, plus every changed Q3 score row and the four repeats. The [operator driver](../arcane/tests/verify_dsv41_wide_operators.py), [offload driver](../arcane/tests/verify_dsv41_offload_wide.py), [resident baseline](../arcane/tests/verify_dsv41_row_cone.py) and [negative tests](../arcane/tests/test_dsv41_offload_wide_cpu.py) are in the tree.

## When to revisit

Revisit if expert caching no longer competes with prompt buffers for card memory, for example with a smaller wide reserve or a separate staging area. Repeat the Q3 serial check first and keep any failing worker's raw traces.
