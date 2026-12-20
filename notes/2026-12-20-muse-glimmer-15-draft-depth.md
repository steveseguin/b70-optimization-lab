# Glimmer 1.5: draft depth, fixed and adaptive

<!-- campaign-closeout -->

## Question and identity

Glimmer's DFlash-2 draft model proposes a block of tokens in one pass, and the target checks the anchor plus every proposal in one verification pass. The engine defaults to three proposals per step. Every depth gives the same output IDs, because the target keeps only proposals that match its own greedy choice. Depth changes only speed.

After the [one-wave verification tiles](2026-12-19-muse-glimmer-15-row-tiles.md), checks of five and six rows became much cheaper, and depth four was faster than depth three in an A/B run. Two questions follow. Which fixed depth is fastest now? Does choosing the depth step by step do better?

We used the [publisher's Q4_K GGUF and its DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), FP16 KV, Lossless mode and greedy decoding. Each comparison used one engine and the same three short prompts (code, math, prose) with 256 output tokens. Arms ran in order and then in reverse, with a fresh worker for every arm. The fixed sweep used the [20 December suite engine](../results/2026-12-19-glimmer-deepseek.md#glimmer-measured-again-on-20-december), `cdd549ddedca`. The adaptive comparison used `c4ca2b5132ed`, which is the same source plus the adaptive rule.

## Outcome

The default stays at a fixed depth of three. On three short prompts, adapting the depth was fastest on every card count, with identical output IDs in every arm. On the twelve-task suite it made the first 100 tokens of each reply faster but the rest of the reply slower, and whole replies took as long or slightly longer. It remains an option (`B70_MUSE_DEPTH_ADAPT=3,6` with `--spec 4`).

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

### The twelve-task suite

We then made the adaptive rule the default in a test build: start at four, adapt between three and six. We ran the [twelve-task suite](../results/2026-12-19-glimmer-deepseek.md#glimmer-measured-again-on-20-december) on it with the same protocol, weights and worker order as the fixed-depth run earlier the same day. The engine was `d76b19c6ea23`, built from `ba4f10430d`. Every output token and stop matched the fixed-depth run on one, two and four cards. The answer checks and the four-card HTTP check passed, with 0 GPU faults.

The site's rate is the median rate over the first 100 output tokens. By that measure, adaptive depth was faster:

| Cards | Fixed 3 | Adaptive, start 4, 3–6 | Change |
| ---: | ---: | ---: | ---: |
| 1 | 63.19 | 63.89 | +1.1% |
| 2 | 100.28 | 103.10 | +2.8% |
| 4 | 131.92 | 139.54 | +5.8% |

Whole replies were not faster. The twelve tasks with the draft took 128.92 → 130.62 seconds on one card, 81.74 → 82.34 on two and 61.51 → 61.57 on four. Split by position in the reply, the first 100 tokens were 1–14% faster in almost every task, and tokens 101 to 512 were 0–4% slower.

| Cards | Rule | First token, s | First 100 tokens, s | Later tokens, s | Later tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Fixed 3 | 5.23 | 18.73 | 104.97 | 45.84 |
| 1 | Adaptive | 5.25 | 18.22 | 107.14 | 44.91 |
| 2 | Fixed 3 | 3.71 | 11.86 | 66.17 | 72.72 |
| 2 | Adaptive | 3.73 | 11.35 | 67.27 | 71.53 |
| 4 | Fixed 3 | 2.65 | 9.05 | 49.81 | 96.61 |
| 4 | Adaptive | 2.64 | 8.44 | 50.49 | 95.30 |

Times are the mean of the two assisted runs, summed over the twelve tasks.

The draft counters show why. Over the whole suite the adaptive rule averaged 3.39 proposals per step and took 4.0% fewer steps (2,492 against 2,595). Each step kept 2.41 tokens instead of 2.31 (+4.1%). But each step cost 4.1–5.5% more: 47.64 → 50.28 ms on one card, 30.07 → 31.53 on two and 22.70 → 23.64 on four. A fifth or sixth checked row is expensive, most of all on one card. In the long prose that makes up most of these replies, proposals after the third are rarely kept. The short-prompt test overstated the gain because 256-token replies weight the predictable openings more heavily.

## What worked

The rule adapts after each step. Each request starts at `--spec` proposals. A step that keeps every proposal makes the next step one deeper, up to the upper limit. A step that loses two or more proposals makes the next step one shallower, down to the lower limit. Steps cut short by the token limit or the context size do not change the depth. The code is in [the Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp). With the variable unset, the depth stays at `--spec` and the engine runs exactly as before.

## What failed or remains uncertain

The rule's ranges and growth steps were not tuned beyond the two tried. Any rule that checks more rows per step needs the fifth to seventh rows to cost less than they keep. That was not true for long prose on these kernels, so a better rule alone is unlikely to change the outcome. The share of first proposals kept also fell slightly with the adaptive rule (65.8% → 64.5%). Steps start at different positions under the two rules, so this does not show that longer blocks make the first proposals worse.

## Evidence and patches

The [record](../data/2026-12-20-muse-glimmer-15-draft-depth.json) holds every run of both short-prompt comparisons: output digests, prompt reading, speeds and draft counters per prompt. The [suite folder](../data/2026-12-20-glimmer-adaptive-depth/identity.json) pins the adaptive suite's engine, weights, scripts and reports, including per-task token arrival times and draft counters. The fixed-depth suite it is compared with is in [the 20 December folder](../data/2026-12-20-glimmer-lossless/identity.json).

## When to revisit

Re-check when checks of five to seven rows get cheaper relative to four, or when the draft model changes. Judge any depth rule by whole-reply time on the twelve-task suite, not only by the first-100-token rate or short prompts.
