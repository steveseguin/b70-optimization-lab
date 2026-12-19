# Glimmer 1.5: shared launches for the layer's input projections

<!-- campaign-closeout -->

## Question and identity

After the [first launch fusion](2026-12-19-muse-glimmer-15-fused-launches.md), a [multi-card step probe](muse-glimmer-15/probes/steps_tp.cpp) timed one four-card assisted step at 28.8 ms, measured from card 0. The draft took 5.5 ms on card 0 alone. The output head took 1.5 ms on card 0 alone. Card 0's share of the layer projections took 12.9 ms. The remaining 8.5 ms went to small launches and exchanges between cards.

On four cards the K and V projections are only 64 rows per card. Each layer still launched seven projection kernels plus SwiGLU. Can fewer launches cover the same rows and keep every bit?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), FP16 KV, Lossless mode and greedy decoding. The control was the [fused-launch engine](2026-12-19-muse-glimmer-15-fused-launches.md), `d8c2b0688a86`.

## Outcome

Adopted as the default. Every output ID, stop and draft counter matched the control engine.

| Cards | Draft depth | Control, tokens/s | Shared launches, tokens/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | none | 30.26 | 31.53 | +4.2% |
| 1 | 3 | 58.73 | 59.33 | +1.0% |
| 2 | 3 | 78.18 | 81.71 | +4.5% |
| 4 | 3 | 102.52 | 111.19 | +8.5% |
| 4 | none | 56.37 | 62.10 | +10.2% |

Each row is an A, B, B, A comparison with a fresh worker per run, three prompts and 256 output tokens. Prompt reading did not change (−0.4% to −0.04%). `B70_MUSE_FUSED=0` turns this off together with the earlier fusion.

## What worked

During verification, which also covers single-row decoding in Lossless mode:

- **One launch for Q, K, V and the attention gate.** These four matrices read the same normalized input. Work-groups pick their matrix by index.
- **One launch for the feed-forward gate, up and SwiGLU.** Each subgroup computes gate row *j* and up row *j*. Lane 0 then writes SwiGLU with the same expression as the separate kernel. This also removes the round trip through the up buffer.

Both kernels call one shared dot-product routine. It has the production kernel's lane mapping, 4-term products, accumulator order, subgroup reduction and `+ 0.f` store, so each row's arithmetic does not depend on which rows share its launch.

## What failed or remains uncertain

The [exactness probe](muse-glimmer-15/probes/multi.cpp) predicted larger savings than the end-to-end runs show on one card. Over 52 layers at four rows it saved 1.8 ms per pass, about 3.5% of a one-card step, yet the A/B gain with the draft was 1.0%. Without the draft, the prediction (3.9%) and the A/B result (4.2%) agree. We have not found why the four-row case gains less inside the full pass.

Prompt reading above eight rows and sampling are unchanged and still use the separate launches.

## Evidence and patches

The probe compared the shared launches with the production launches on the real first and last layers. It used the per-card shapes of one, two and four cards and 1 to 8 rows. All 3,612,672 outputs matched byte for byte. The SwiGLU expression in a 16-lane kernel also matched the production kernel on all 16,777,216 test pairs. None of the 24 new kernel variants uses spill, private or scratch memory.

The kernels are in [the Q4_K verification header](../arcane/include/kernels/dpas/xe2_q4k_uniform.hpp) and are used in [the Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp). The [record](../data/2026-12-19-muse-glimmer-15-shared-launches.json) holds the probe lines, the multi-card step breakdown and every A/B run with digests.

## When to revisit

Rerun the twelve-task suite on the current engine before quoting new headline speeds. The next levers in the four-card breakdown:

- Split the output head across cards. Each card would score its share of the vocabulary, and the host would combine the per-card maxima under the existing tie rule.
- Merge the exchanges between cards with the kernels that consume them.
- Shorten the draft, which still runs on card 0 alone.
