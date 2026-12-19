# Glimmer 1.5: output head split across cards

<!-- campaign-closeout -->

## Question and identity

On two or four cards, the 202,048-row output head ran on card 0 alone while the other cards waited. In the [multi-card step breakdown](2026-12-19-muse-glimmer-15-shared-launches.md) it took 1.5 ms of a 28.8 ms four-card step. Can every card score its share of the vocabulary and still return the exact single-card pick?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), FP16 KV, Lossless mode and greedy decoding. The control was the [shared-launch engine](2026-12-19-muse-glimmer-15-shared-launches.md), `4fb611f79f5c`.

## Outcome

Adopted as the default for greedy decoding on two and four cards. Every output ID, stop and draft counter matched the control engine.

| Cards | Draft depth | Control, tokens/s | Split head, tokens/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 81.80 | 82.99 | +1.5% |
| 4 | 3 | 111.27 | 113.72 | +2.2% |
| 2 | none | 45.90 | 47.18 | +2.8% |
| 4 | none | 62.33 | 66.33 | +6.4% |
| 1 | 3 | 59.31 | 59.28 | −0.05% (one card is unchanged) |

Each row is an A, B, B, A comparison with a fresh worker per run, three prompts and 256 output tokens. `B70_MUSE_HEAD_SPLIT=0` restores the single-card head.

## What worked

Each card holds its slice of the output matrix, so card 0's slice is a prefix of the full head it keeps for the drafter. At the end of a pass, each card normalizes its own copy of the final rows, projects its slice and runs the first stage of the softcap argmax. The host then folds the 64 partial maxima per card and row with the kernel's rule: the larger value, and on equal values the lower token ID. Each score is still computed whole by one card with the same kernel, so the fold returns the single-card pick.

The split applies only when every card's head projection takes the uniform verification kernel and decoding is greedy. Sampling, prompt chunks and one card keep the old path.

## What failed or remains uncertain

With the draft on, the gain is smaller: the draft still scores its own proposals with the full head on card 0, and this change does not split that.

Four other ideas were tested and not adopted:

- **Shared launches in the DFlash-2 drafter.** Its Q, K and V projections, its gate/up/SwiGLU and its K and V cache projections were each put in one launch. Every output and draft counter matched, but generation changed by −0.06%, +0.01% and +0.08% on one, two and four cards. The code was removed.
- **Activations staged once per work-group in shared local memory** in the verification kernel. Every output matched, but the summed projections slowed by 17% to 60% across one and four cards and one to eight rows. The barrier per block costs more than the cache reads it saves.
- **256 registers per thread** for the verification kernel: every output matched, but summed projection time rose 4% to 20% on one and four cards.
- **Precomputed 4-term activation sums**, written by the producer and read as one pair per lane: every output matched, but the time changed by −0.3% at four rows on one card and rose by up to 25% elsewhere.

## Evidence and patches

The head slices are loaded and used in [the Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp), with a first-stage-only launcher in [the softcap argmax header](../arcane/src/models/gemma4_softcap_argmax.hpp). The [record](../data/2026-12-19-muse-glimmer-15-head-split.json) holds every A/B run with output digests, the drafter runs and the shared-memory screen totals.

## When to revisit

Rerun the twelve-task suite on the current engine before quoting new headline speeds. Revisit the drafter's head if the draft moves off card 0 or gets a smaller output layer.
