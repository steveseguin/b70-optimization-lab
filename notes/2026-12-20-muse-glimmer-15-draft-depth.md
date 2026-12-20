# Glimmer 1.5: draft depth, fixed and adaptive

<!-- campaign-closeout -->

## Question and identity

Glimmer's DFlash-2 draft model proposes a block of tokens in one pass, and the target checks the anchor plus every proposal in one verification pass. The engine defaults to three proposals per step. Every depth gives the same output IDs, because the target keeps only proposals that match its own greedy choice. Depth changes only speed.

After the [one-wave verification tiles](2026-12-19-muse-glimmer-15-row-tiles.md), checks of five and six rows became much cheaper, and depth four was faster than depth three in an A/B run. Two questions follow. Which fixed depth is fastest now? Does choosing the depth step by step do better?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), FP16 KV, Lossless mode and greedy decoding. Each comparison used one engine and the same three short prompts (code, math, prose) with 256 output tokens. Arms ran in order and then in reverse, with a fresh worker for every arm. The fixed sweep used the [20 December suite engine](../results/2026-12-19-glimmer-deepseek.md#glimmer-measured-again-on-20-december), `cdd549ddedca`. The adaptive comparison used `c4ca2b5132ed`, which is the same source plus the adaptive rule.

## Outcome

Adapting the depth was fastest on every card count, with identical output IDs in every arm. It is now the default. Without `--spec`, each request starts at four proposals and adapts between three and six. `--spec D` starts at D and adapts between D−1 and D+2. `B70_MUSE_DEPTH_ADAPT=LO,HI` sets the range, and `B70_MUSE_DEPTH_ADAPT=0` keeps the depth fixed. The CLI planner and the twelve-task suite use the default, which they pass as `--spec 4`.

| Cards | Fixed 3 (default) | Fixed 4 | Adaptive, start 3, 2–5 | Adaptive, start 4, 3–6 | Best change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 59.88 | 60.65 | 61.65 | 61.65 | +3.0% |
| 2 | 94.25 | 97.09 | 97.71 | 98.73 | +4.7% |
| 4 | 123.88 | 126.41 | 128.93 | 132.16 | +6.7% |

Rates are tokens/s, averaged over the three prompts and two runs per arm. The separate fixed sweep found depth five slower than depth four on every card count: 57.38, 92.95 and 125.85 tokens/s.

The prompts explain the pattern. Math accepts long runs of proposals, and prose rejects them early. On four cards, a fixed depth of four made math 10.7% faster but prose 10.8% slower than depth three. The adaptive rule kept most of the math gain (170.77 tokens/s against 146.99) and lost 1.9% on prose (98.19 against 100.09).

| Rule | Steps | Proposals per step | Kept per step | Kept share |
| --- | ---: | ---: | ---: | ---: |
| Fixed 3 | 276 | 2.99 | 1.77 | 59.3% |
| Fixed 4 | 254 | 3.99 | 2.01 | 50.4% |
| Adaptive, start 3, 2–5 | 265 | 3.16 | 1.89 | 59.7% |
| Adaptive, start 4, 3–6 | 242 | 3.88 | 2.16 | 55.7% |

These counts are for the three prompts in one run. They are the same on one, two and four cards, because the draft model's proposals do not depend on the card count.

## What worked

The rule adapts after each step. Each request starts at `--spec` proposals. A step that keeps every proposal makes the next step one deeper, up to the upper limit. A step that loses two or more proposals makes the next step one shallower, down to the lower limit. Steps cut short by the token limit or the context size do not change the depth. The code is in [the Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp). The suite checks now allow up to six proposals per step when a report starts at four. Earlier reports, which start at three with no range, are still checked as fixed depth three.

## What failed or remains uncertain

These are three short prompts; the twelve-task suite measures the default separately. Other ranges and growth steps were not tried. One card gains least, because each extra checked row costs more there.

## Evidence and patches

The [record](../data/2026-12-20-muse-glimmer-15-draft-depth.json) holds every run of both comparisons: output digests, prompt reading, speeds and draft counters per prompt.

## When to revisit

Re-check the range after any change to the cost of five- to seven-row checks or to the draft model.
