# Windows Xe-LPG experiments

| Idea | Result | Evidence | Re-open when |
| --- | --- | --- | --- |
| Enable Qwen4-35B by adding its translation unit to the SIMD worker | The device image still contained cooperative matrix operations. Two grouped expert kernels compiled for B70 but failed with IGC error -11 on the 265K target. | [Offline comparison](2026-12-27-closeout.md#what-failed-or-remains-uncertain) | An XMX-free expert and projection path can be tested separately. |
| Use a 24-token generation as a Muse Glimmer low-effort arithmetic test | The worker reached the budget inside its hidden response. A 192-token allowance let it return the visible answer after 33 generated IDs. | [INT4 runs](../../data/2026-12-27-windows-xe-lpg.json) | Retest with a different template or a budget that covers the final answer. |
| Change projection width alone to fix cold image startup | A per-source build still spent minutes in the driver before returning the first picture IDs. Splitting the kernels on Windows removed the delay. | [Image startup](2026-12-27-closeout.md#what-failed-or-remains-uncertain) | A different compiler or grouping isolates the image projector. |
