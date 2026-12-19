# Muse Glimmer 1.5 on Arcane

| Idea | Result | Evidence | Re-open when |
| --- | --- | --- | --- |
| Use depth 4 prompt lookup by default on one B70 | Generated IDs matched. Mean decode improved 4.58% but prose lost 5.54% over 128 tokens. Depth 2 improved all three prompts. | [Stage 1 measurements](../../data/2026-12-19-muse-glimmer-15-stage1.json) | Multi-row verification gets cheaper or the proposal method can avoid low-acceptance stretches. |
| Use the standalone SYCL llama.cpp reference on this host | The reference process crashed before comparing tokens. The bounded XPU check passed and the CPU reference produced a comparison. | [Reference setup and limitations](../2026-12-19-muse-glimmer-15-stage1.md) | The SYCL build or crash diagnosis changes. |
| Diagnose the five Q4_K CPU reference differences by changing Glimmer attention alone | Both attention settings disagreed at five positions. FP32 projections in the CPU reference gave 256/256 matches with either setting. Activation rounding accounted for only part of the difference. | [Projection diagnostics](../2026-12-19-muse-glimmer-15-q4k.md) | A new checkpoint or a disagreement also appears with FP32 projections. |
| Assume Q4_K always has a single scale code and eight identical minima | All 108,802,304 blocks of the published target qualified. A bit change in a single block must switch the graph back to generic decoding. | [Weight and logit checks](../2026-12-19-muse-glimmer-15-q4k.md) | A new layout can prove its own conditions and pass the same-image checks. |
