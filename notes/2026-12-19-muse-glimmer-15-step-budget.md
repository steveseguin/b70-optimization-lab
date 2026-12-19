# Where a Glimmer 1.5 assisted step spends its time

<!-- campaign-closeout -->

## Question and identity

Muse Glimmer 1.5 30B Q4_K with DFlash-2 at depth three generates 55.34 tokens/s on one Arc Pro B70 in the [final suite](../results/2026-12-19-glimmer-deepseek.md). Which parts of a step are worth optimizing next, and which ideas can we rule out?

The model is the INT4 Q4_K Glimmer 1.5 GGUF with its DFlash-2 companion, on 32 GiB Arc Pro B70s with FP16 KV.

## Outcome

A step at depth three takes 57.1 ms. The target model checking four rows takes 50.4 ms of that, and its Q4_K projections take 41.6 ms. Seven kernel variants kept every bit, but none made the four-row check more than 0.8% faster. Two output rows per subgroup speeds up five to eight rows by 3.0–16.5%, which matters only if a deeper draft becomes the default. The next lever is fewer kernel launches per layer. One two-card assisted task changed one token in the first suite pass and never again in 182 task runs and 9,000 repeat passes.

## What worked

### Step budget on one card

A [diagnostic probe](muse-glimmer-15/probes/steps.cpp) timed each part of an assisted step on one card, at the real layer shapes, after a 200-token synthetic prompt. These are diagnostic timings, not headline speeds.

| Part | Milliseconds |
| --- | ---: |
| Drafter proposes 3 tokens | 5.65 |
| Target checks 4 rows (all 52 layers and the output head) | 50.4 |
| of which Q4_K projections | 41.6 |
| of which everything else (norms, rotary positions, attention, small kernels) | 8.8 |
| Commit and host work | about 1.1 |
| **Whole step at depth three** | **57.1** |

Projections take 28.0 ms for one row, 33.5 ms for three and 41.6 ms for four. One row reads the weights at about 532 GB/s, close to the card's memory limit. At four rows the kernel is limited by loading FP32 activations: each lane loads 1 KB of activations per row for every 144-byte Q4_K block. The rest is mostly small kernels: norms, rotary positions, cache writes, residual additions and one attention launch for each checked row.

## What failed or remains uncertain

### Kernel ideas tested

A [bit-exact screen](muse-glimmer-15/probes/verify_screen.cpp) compared seven variants of the verification kernel with the production kernel on the real layer-0 and output-head weights, for one to eight rows. Every variant matched every output bit. None of the 120 kernels needed private or scratch memory.

| Variant | Change in summed projection time, one to eight rows |
| --- | --- |
| Load the next Q4_K block one block early | −0.8% at four rows; +10.0% at three; +4.9% to +7.0% at five to eight |
| Load two blocks early (with byte unpacking) | +1.6% to +19.3% |
| Unpack each weight word once per output row | Within 0.3% of the same kernel without it |
| Unpack nibbles through byte vectors | +1.8% to +4.5% |
| Two output rows per subgroup at every row count (today: up to four rows) | **−3.0% to −16.5%** at five to eight rows; +2.8% to +7.5% at one to four, from the slower load body it was built on |
| Four output rows per subgroup on the wide matrices | +5.2% to +46.4% |

Memory-level parallelism is not the limit, so loading early does not help. Two rows per subgroup at five or more rows would speed up depths four and above. The depth-three default checks four rows and already uses two rows per subgroup.

### A one-time mismatch on two cards

In the first final-suite pass, one of ten assisted tasks on two cards (risk-register) differed from the target-only output at one token (output index 419). The assisted worker inserted token 26 before the expected token 30 and then continued identically. The target-only workers on one and two cards matched each other on all twelve tasks. The first token choice breaks exact ties by the lower ID, so the two-card check computed very slightly different logits at that step. Glimmer's logit soft cap brings large logits close together, which makes near-ties more likely.

We could not reproduce it:

- 182 fresh task runs on all three card pairs, one pair at a time and three pairs at once, matched every token. They included the same task on the same two cards and all twelve tasks in suite order.
- A [repeatability probe](muse-glimmer-15/probes/determinism.cpp) ran 1,500 one-row and four-row target passes on each card pair, 9,000 in all, with a drafter proposal between them. It compared every logit bit with the first pass. None differed.
- No kernel, PCIe or GPU fault messages were logged.

The two-card code waits for every card at the end of each pass, alternates exported buffers behind a system-scope GPU mailbox, and keeps the drafter on card 0's in-order queue. The cause is unknown: a race too rare for these repeats, or a transient hardware error. Both later two-card suite runs, on two revisions, matched the target-only output on every task. We report this event with the multi-card results.

## Next levers

1. **Fewer launches** ([done](2026-12-19-muse-glimmer-15-fused-launches.md): +11.6% to +23.8% assisted). Each layer's Q and K head norms, rotary positions, FP16 KV write and ring copy can run as one kernel. Each post-norm residual addition can run with the RMSNorm that follows it. One split-K attention launch can cover all checked rows, because its split boundaries depend only on each row's own history length. All three keep every arithmetic expression and reduction order.
2. **Fewer launches for the input projections** ([done](2026-12-19-muse-glimmer-15-shared-launches.md): +1.0% to +8.5% assisted).
3. **Fewer activation loads at four rows.** Sharing activations across more output rows without losing occupancy.

## Evidence and patches

The [record](../data/2026-12-19-muse-glimmer-15-step-budget.json) holds every timing above, each screen shape and row count with its median in microseconds, and the two-card repeat counts. The [step probe](muse-glimmer-15/probes/steps.cpp) and the [repeatability probe](muse-glimmer-15/probes/determinism.cpp) build against the Glimmer graph like the other probes in that folder. The [screen](muse-glimmer-15/probes/verify_screen.cpp) uses the [trial kernels](muse-glimmer-15/probes/verify_screen.hpp). The steps and screen used source `e815022b64`, and the repeats used the suite engine from `5a26fee08e`. All ran on one idle card while other cards ran untimed checks.

## When to revisit

Revisit loading early and byte unpacking with a new compiler or a new Q4_K layout. Use two rows per subgroup at five or more rows if a deeper draft becomes the default. Repeat the two-card task runs if a mismatch ever appears again, and keep the failed worker's full record.
