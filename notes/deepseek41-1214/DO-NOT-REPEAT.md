# DeepSeek V4.1 Flash 1214 on Arcane

| Idea | Result | Evidence | Re-open when |
| --- | --- | --- | --- |
| Keep the largest-expert reservation for every layer after a cold NVMe plan has placed permanent experts | It left usable VRAM idle. With actual layer sizes, four-card IQ2 held 49–52 recent experts per layer and improved mean Lossless generation by 7.47%. | [Cold placement](../2026-12-19-dsv41-cold-cache.md) | Expert sizes vary within a layer or the bank allocation changes. |
| Reserve a quarter of the expert budget for fixed placement even when less than half the experts fit and there is no profile | It helped the first code prefill on the two tight splits. Giving recent experts priority improved startup plus that prefill, and raised average generation by 12–21%. | [ABBA results](../../data/2026-12-19-dsv41-cold-cache.json) | New first-request measurements with longer prompts or an informed placement order change the tradeoff. |
