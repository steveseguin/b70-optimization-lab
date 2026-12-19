# Glimmer 1.5 draft verification on two cards

<!-- campaign-closeout -->

## Question and identity

Can a different way of dividing each matrix among GPU threads help Glimmer check proposed tokens faster? The target checks the previous token and the proposals together. The usual three proposals make four input rows. Two proposals make three. We tested both on the [same Q4_K model and DFlash-2 assistant](2026-12-19-muse-glimmer-15-dflash.md) as the [card scaling study](2026-12-19-muse-glimmer-15-tp.md). The target still checks every token, in the original order, with FP16 KV.

## Outcome

Checking two proposals at a time on two B70s changed average generation from **64.68 to 64.48 tokens/s** (-0.32%). Prompt processing changed by +0.19%. The complete requests missed the promotion threshold, so the runtime keeps the original schedule.

| Task | Standard, tokens/s | Candidate, tokens/s | Generation change | Prompt change |
| --- | ---: | ---: | ---: | ---: |
| Code | 66.55 | 66.32 | -0.35% | +0.72% |
| Math | 74.53 | 74.30 | -0.31% | -0.11% |
| Prose | 52.97 | 52.81 | -0.30% | +0.07% |
| Mean | 64.68 | 64.48 | -0.32% | +0.19% |

The three tasks use low reasoning effort, a 12,288-token context and a 256-token cap. We started a fresh Lossless worker for each arm, in original, candidate, candidate, original order. Both used cards 0 and 1 with direct peer transfers and **two** proposals. Each worker processed code, math and prose in that order, resetting between prompts. This diagnostic uses the worker's generation counter which includes the prediction made during prompt processing. The means give equal weight to all three tasks.

## What worked

We compared 16 variants to the existing kernel on one B70. Each used the actual matrix widths for one, two and four cards. The screen included layer-zero weights, the output head and synthetic activations. Every candidate matched every FP32 output at every distinct shard offset, for 35,245,056 comparisons per run. None of the 48 kernels under test needed private or scratch memory.

We picked a schedule at each shape using eight alternating rounds. A change had to save at least 3% of the original time. We preferred schedules that kept the input layout and work partition simple if they came within 2% of the best. We then tested those choices in ten new rounds. The table shows the reduction in summed projection times for the second run. It weights matrix operations by their count across 52 layers, uses the slower of the two uneven feed-forward shapes on four cards and counts the shared output head once.

| Target rows | One-card shapes | Two-card shapes | Four-card shapes |
| --- | ---: | ---: | ---: |
| 4 | 0.54% | 6.48% | 7.20% |
| 3 | 0.28% | **8.02%** | 4.71% |

Only the three-row case on two cards cleared the 8% threshold. The candidate assigns one output channel per subgroup for the 9,984-row gate and up projections and two for the 3,328-row output and down projections. For the 128-row key and value projections it assigns three subgroups to the same output channel, one for each independent token. It preserves the order of the terms in each dot product.

A second check used actual token inputs in the full target. We compared the embedding, 52 residual states and vocabulary logits against the one-card reference with both direct and host-staged transfers. Every one of the 1,654,694,080 FP32 values matched byte for byte, including widths one through eight, uneven prompt tails, a rejected tail and prompts that cross the sliding-window boundary. The reference digest also matched the earlier scaling study. The standalone build retained 2 existing spills in other kernels. The full engine had 4,415 kernels and the same 19 spills as the [baseline](../data/2026-12-19-arcane-compiler-baseline.json). Each of its 13 uniform Q4_K kernels used zero private, scratch and spill bytes.

In the generation comparison all 3,072 output IDs matched the target-only answers. All arms used the same draft counts, acceptances and accepted prefix lengths. No prompt stopped early and we saw no new GPU faults.

## What failed or remains uncertain

Projection costs leave out attention, normalization, exchanges between devices, the draft model and interactions between launches. Only the end-to-end comparison can decide whether the scheduling change helped. The promotion threshold was over 5% faster generation on average with no individual task slower and no more than 3% lower average prompt throughput. The usual depth of three uses four input rows for most steps, and none of its schedules reached the operator threshold.

## Evidence and patches

The [record](../data/2026-12-19-muse-glimmer-15-verify.json) includes both rounds of timings in microseconds, schedule choices, compiler checks, the standalone comparison, the reference token digests and all four endpoint runs. The [screen](muse-glimmer-15/probes/screen.cpp) uses the [trial kernels](muse-glimmer-15/probes/trial.hpp). The [scorer](muse-glimmer-15/probes/score.py) makes its choices using only the first result.

Run the screen against the Glimmer sources in `a9c7400d7d`. Use the compiler flags, include directories, model paths and forced rows from the [scaling study](2026-12-19-muse-glimmer-15-tp.md#evidence-and-patches). Set `OUT` to a fresh directory. Use absolute paths for `OUT`, `MODEL`, `DRAFT` and `ROWS`. Run in a monitored unit on idle cards.

```bash
set -euo pipefail
src="$PWD/notes/muse-glimmer-15/probes"
mkdir "$OUT/exp"
git archive a9c7400d7d arcane | tar -x -C "$OUT/exp"
(
  cd "$OUT/exp"
  icpx "${flags[@]}" "${inc[@]}" "$src/screen.cpp" -o "$OUT/screen"
)
for rounds in 8 10; do
  "$OUT/screen" "$MODEL" 5 "$rounds" >"$OUT/$rounds.txt"
done
python3 -B "$src/score.py" "$OUT/8.txt" "$OUT/10.txt" --output "$OUT/score.json"
```

In a disposable source directory apply the [candidate](muse-glimmer-15/probes/verify3.patch) and the [matched experiment](muse-glimmer-15/probes/endpoint.patch). The endpoint test changes only the verifier schedule between arms. The graph prints the active selection at load. Build the Glimmer probe again after applying the patch.

```bash
set -euo pipefail
patch -d "$OUT/exp" -p1 <"$src/verify3.patch"
patch -d "$OUT/exp" -p1 <"$src/endpoint.patch"
(
  cd "$OUT/exp"
  icpx "${flags[@]}" "${inc[@]}" arcane/tests/muse_glimmer_tp.cpp -o "$OUT/candidate"
  python3 -B arcane/tests/verify_muse_glimmer_tp_probe.py --model "$MODEL" \
    --probe "$OUT/candidate" --rows "$ROWS" --output "$OUT/check"
  bash arcane/scripts/build.sh "$OUT/b70_engine"
  python3 -B arcane/tests/verify_muse_glimmer_dflash.py --engine "$OUT/b70_engine" \
    --model "$MODEL" --draft "$DRAFT" --control-tp 2 --tp 2 --control-depth 2 \
    --spec 2 --output "$OUT/endpoint"
)
```

The experiment build also included the DeepSeek trials. The replay from the earlier tree isolates the Glimmer changes and does not reproduce unrelated kernels in the same executable.

## When to revisit

Revisit when the draft model or target shapes change, or when a measured bottleneck outside these projections is removed. Repeat the full responses at matched depth before changing the schedule.
