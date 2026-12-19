# Muse Glimmer 1.5 on Arcane

| Idea | Result | Evidence | Re-open when |
| --- | --- | --- | --- |
| Use depth 4 prompt lookup by default on one B70 | Generated IDs matched. Mean decode improved 4.58% but prose lost 5.54% over 128 tokens. Depth 2 improved all three prompts. | [Stage 1 measurements](../../data/2026-12-19-muse-glimmer-15-stage1.json) | Multi-row verification gets cheaper or the proposal method can avoid low-acceptance stretches. |
| Use the standalone SYCL llama.cpp reference on this host | The reference process crashed before comparing tokens. The bounded XPU check passed and the CPU reference produced a comparison. | [Reference setup and limitations](../2026-12-19-muse-glimmer-15-stage1.md) | The SYCL build or crash diagnosis changes. |
