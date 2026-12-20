# Glimmer 1.5: the draft model split across cards

<!-- campaign-closeout -->

## Question and identity

On two or four cards, the DFlash-2 draft model ran entirely on card 0 while the other cards waited. A [multi-card step probe](muse-glimmer-15/probes/steps_tp.cpp) timed its proposal at 5.3 to 5.5 ms of each assisted step. Its five layers hold about 1.3 GB of 4-bit weights, and its scoring step reads the full 202,048-row output table. Can every card take a share and still propose exactly the same tokens?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), FP16 KV, Lossless mode and greedy decoding. The control was the [output-head split engine](2026-12-19-muse-glimmer-15-head-split.md), `29105040bf63`; the candidate engine was `b96e0ddb96db`.

## Outcome

Adopted as the default on two and four cards. Every output ID, stop and draft counter matched the control engine. The counters do not identify rejected proposals, so we cannot tell whether those were identical.

| Cards | Draft depth | Control, tokens/s | Split draft, tokens/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 82.89 | 87.12 | +5.1% |
| 4 | 3 | 113.83 | 123.41 | +8.4% |
| 1 | 3 | 59.37 | 59.34 | −0.05% (one card is unchanged) |

Each row is an A, B, B, A comparison with a fresh worker per run, three prompts and 256 output tokens. `B70_MUSE_DRAFT_SPLIT=0` keeps the draft model on card 0.

Prompt reading slowed on two cards. Against the control engine it read prompts 3.87% slower on two cards (2.06% to 5.16% per prompt), 0.95% slower on four and at the same speed on one. With the same engine and the split turned off and on, two cards read the second and third prompts 4.09% and 4.83% slower. Four cards were 0.70% slower.

The evidence points to card 1's power limit, not to the prompt step itself. A [timing probe](muse-glimmer-15/probes/prefill_tp.cpp) found the same prompt and commit times with the split on and off. Card 1 now runs part of the draft model during generation. A [clock probe](muse-glimmer-15/probes/prompt_clock.py) on cards 0 and 1 sampled each card's clock during prompts that followed a 256-token reply. With the split, card 1 ran at 2,555 to 2,575 MHz; without it, at 2,691 to 2,717 MHz. Card 0 stayed at 2,773 to 2,798 MHz either way, and both cards reported their short-term power limit as the reason. Those prompts took 310.4 to 311.4 ms instead of 297.7 to 298.3 ms (math) and 282.6 to 283.5 ms instead of 269.4 to 270.9 ms (prose). The first prompt after loading, which follows no reply, took 336.6 to 341.6 ms either way. On cards 2 and 3, a 0.3 s pause before a prompt made it 5.6 to 13.4 ms faster with or without the split. The same replay on cards 2 and 3, run while a DeepSeek check used cards 0 and 1, read every prompt at the same speed with the split on and off, so the cost depends on the card. Power settings stay unchanged, so the default accepts this cost for the faster replies.

## What worked

Each card holds its share of the rows of the draft's query, attention-output, feed-forward and output-table weights. The key and value projections, their cache and the small mixing projections are repeated on every card. Every card computes the same full rows for those and keeps the whole cache, so committing accepted tokens needs no exchange.

Per layer, four exact gathers assemble each split result in column order on every card, as the main model already does: attention output, attention projection, feed-forward activation and feed-forward output. The split projections always run through the row-independent verification kernel, so each output value is the one card 0 would compute.

For scoring, each card scores its slice of the output table and takes its top 16 candidates by score, then lower global token ID. One more gather brings the lists to card 0, which merges them by the same order. Any global top-16 entry is in its own card's top 16, and token IDs are unique, so the merged list and its order equal the single-card list. The selector then runs on card 0 as before.

A two-card diagnostic probe timed the proposal at 3.63 to 3.66 ms with the split and 5.27 to 5.37 ms without it. A generation step fell from 34.0–34.2 ms to 32.0–32.2 ms.

## What failed or remains uncertain

Two-card prompts read 1% to 5% slower after a reply, as above. The draft's prompt commit still reads its full 125 MB input projection on every card. That costs no wall time, because the cards work in parallel, but it is repeated work.

## Evidence and patches

The split lives in [the DFlash-2 assistant](../arcane/src/models/muse_glimmer_dflash.hpp) and its setup in [the Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp). The [record](../data/2026-12-19-muse-glimmer-15-draft-split.json) holds every A/B run with output digests and draft counters, and the probe timings. The probes are [prefill_tp.cpp](muse-glimmer-15/probes/prefill_tp.cpp) and [prompt_clock.py](muse-glimmer-15/probes/prompt_clock.py).

## When to revisit

Rerun the twelve-task suite on the current engine before quoting new headline speeds.
