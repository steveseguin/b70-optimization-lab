# Multi-Model Vision Benchmark on Intel Arc Pro B70 (Arcane Wave-24M, 2026-12-20)

Measured end-to-end via `arcane/benchmarks/bench_vision.py --mode pipe --seq-burst 4 --max-tokens 128` on solo GPUs with unified **Arcane** binary `653f153a6e4e6d5ceec929289f9b640c573bbaae702b08b5859d4ec4cdde319c` (`NEO 26.44 / IGC 2.43.9`, `TOTAL_NEW_GPU_FAULTS=0`).

## Resolutions & Tasks
- **`ocr_512` (`512×512`):** Invoice + monospace code receipt OCR accuracy (`%` expected ground-truth tokens found).
- **`table_1024` (`1024×1024`):** 4-column benchmark table + architecture block diagram QA.
- **`browser_1080p` (`1920×1080`):** Realistic Chromium browser UI with omnibox, modal, toast, and 6 labeled buttons (`UI Hit` checks `"Deploy Model"` click target).

## Full Results Matrix

| Model | Mode / Cards | Res | Cold ViT (ms) | Warm ViT (ms) | img/s | Post-Image TTFT (ms) | Cold Image → 1st Tok (ms) | Decode (tok/s) | Seq4 (img/s) | OCR / QA | UI Hit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1× Muse Glimmer 1.5 30B Q4_K + DFlash-2** | Balanced, `0` | `ocr_512` | 279.0 | 0.0 | 3.6 | 756.3 | 1038.2 | 107.1 | 3.8 | **100%** | — |
| **1× Muse Glimmer 1.5 30B Q4_K + DFlash-2** | Balanced, `0` | `table_1024` | 1286.0 | 0.0 | 0.8 | 2398.8 | 3721.3 | 121.1 | 0.8 | 50% | — |
| **1× Muse Glimmer 1.5 30B Q4_K + DFlash-2** | Balanced, `0` | `browser_1080p` | 3368.0 | 0.0 | 0.3 | 4813.4 | 8249.3 | 94.1 | 0.3 | 50% | **100%** |
| **4× Muse Glimmer 1.5 30B Q4_K + DFlash-2** | Balanced, `0..3` | `ocr_512` | 283.0 | 0.0 | 3.5 | 565.3 | 850.8 | 145.3 | 3.8 | **100%** | — |
| **4× Muse Glimmer 1.5 30B Q4_K + DFlash-2** | Balanced, `0..3` | `table_1024` | 1288.0 | 0.0 | 0.8 | 1492.3 | 2838.7 | **259.1** | 0.8 | 50% | — |
| **4× Muse Glimmer 1.5 30B Q4_K + DFlash-2** | Balanced, `0..3` | `browser_1080p` | 3365.0 | 0.0 | 0.3 | 2906.2 | 6385.8 | **207.7** | 0.3 | 50% | **100%** |
| **2× Qwen4-35B-A3B XeBit4 + DFlash-2** | Lossless, `0,1` | `ocr_512` | **46.0** | 0.0 | **21.7** | **94.8** | **144.3** | **460.8** | **29.6** | **100%** | — |
| **2× Qwen4-35B-A3B XeBit4 + DFlash-2** | Lossless, `0,1` | `table_1024` | 166.0 | 0.0 | 6.0 | **239.4** | **414.8** | **519.7** | 6.1 | 75% | — |
| **2× Qwen4-35B-A3B XeBit4 + DFlash-2** | Lossless, `0,1` | `browser_1080p` | 531.0 | 0.0 | 1.9 | **324.3** | **872.0** | **403.9** | 1.9 | 50% | **100%** |
| **1× Inkling-2-Mini + DFlash-2** | Lossless, `4` | `ocr_512` | **38.0** | 0.0 | **26.3** | 238.4 | 277.2 | 137.8 | **66.7** | **100%** | — |
| **1× Inkling-2-Mini + DFlash-2** | Lossless, `4` | `table_1024` | **70.0** | 0.0 | **14.3** | 650.2 | 723.1 | 264.9 | **14.5** | 75% | — |
| **1× Inkling-2-Mini + DFlash-2** | Lossless, `4` | `browser_1080p` | **173.0** | 0.0 | **5.8** | 1132.4 | 1314.4 | 120.9 | **5.8** | 50% | **100%** |
| **1× Qwen3.8-27B Q4_K_M + MTP** | Lossless, `4` | `ocr_512` | 73.0 | 0.0 | 13.7 | 964.5 | 1040.5 | 49.2 | 26.0 | **100%** | — |
| **1× Qwen3.8-27B Q4_K_M + MTP** | Lossless, `4` | `table_1024` | 182.0 | 0.0 | 5.5 | 3058.0 | 3253.4 | 56.9 | 5.4 | **100%** | — |
| **1× Qwen3.8-27B Q4_K_M + MTP** | Lossless, `4` | `browser_1080p` | 562.0 | 0.0 | 1.8 | 5743.6 | 6332.3 | 56.3 | 1.8 | 50% | 0% |
| **1× LFM2-VL-1.6B (Q8_0)** | Lossless, `4` | `ocr_512` | 108.0 | 0.0 | 9.3 | 116.7 | 226.9 | 292.7 | 23.9 | **100%** | — |
| **1× LFM2-VL-1.6B (Q8_0)** | Lossless, `4` | `table_1024` | 179.0 | 0.0 | 5.6 | 321.2 | 509.9 | 218.5 | 5.5 | **100%** | — |
| **1× LFM2-VL-1.6B (Q8_0)** | Lossless, `4` | `browser_1080p` | 180.0 | 0.0 | 5.6 | 311.6 | 510.8 | 222.8 | 5.5 | 0% | 0% |

## Key Takeaways
1. **Best overall multimodal latency + UI accuracy:** **2× Qwen4-35B-A3B XeBit4** (`144 ms` cold `512²` TTFT, `872 ms` cold `1080p` TTFT, `404–520 tok/s` decode, `100%` OCR & UI Hit).
2. **Fastest vision encoder & sequential burst:** **1× Inkling-2-Mini** (`38 ms` `512²` / `66.7 img/s` seq4, `70 ms` `1024²`, `173 ms` `1080p`, `100%` OCR & UI Hit).
3. **Best 1-card dense OCR/table helper:** **1× LFM2-VL-1.6B (Q8_0)** hits `100%` OCR & `100%` table at `227 ms` (`512²`) / `510 ms` (`1024²`) and `219–293 tok/s` decode (not suited for fine `1080p` button grounding where it downscales).
4. **Muse Glimmer 1.5 (`1×` & `4×`):** Accurate (`100%` OCR, `100%` `1080p` UI Hit) with strong post-prefill decode (`107–121 tok/s` `1×`, **`208–259 tok/s` `4×`**). Its large 50-block ViT-G/14 emits `~2,690` tokens at native `1080p` (a 4-frame burst needed `--ctx 16384`), making `1,286 / 3,368 ms` ViT encode and `1080p` prefill the clearest future optimization target (resolution cap / `B70_MUSE_VISION_MAX_TOKENS` default tuning). Multi-turn repeat screenshots are essentially instant via Wave-24M's cached ViT + compact ring `HostPrefixCache` (`1,370 + 1,936 ms → 0.0 + 23.1 ms` on `896×896`, **`143×`** Turn-2 TTFT speedup).
5. **Reproduce:** `python3 -B arcane/benchmarks/bench_vision.py --mode pipe --seq-burst 4 --max-tokens 128 --preset <name>`.
