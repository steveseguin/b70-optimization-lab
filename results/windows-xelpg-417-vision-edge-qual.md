# Windows 11 Accelerated Xe-LPG Vision Edge-Case Qualification (#417)

Hardware-exclusive live qualification of the accelerated Windows 11 Xe-LPG multimodal vision path (`LFM2-VL-1.6B-Q8_0.gguf` + `mmproj-LFM2-VL-1.6B-F16.gguf`) through both direct `arcane.exe --serve` and native Windows HTTP serving (`arcane/serve/universal_server.py`).

Raw machine-readable evidence: [`windows-xelpg-417-vision-edge-qual.json`](windows-xelpg-417-vision-edge-qual.json).

## Hardware, Driver, and Staged Artifacts

| Field | Value |
| --- | --- |
| Host | `AI-5090` (`Intel Core Ultra 7 265K`) |
| OS | Windows 11 Pro 25H2 (`10.0.26200`) |
| GPU | `Intel(R) Graphics` Xe-LPG (`8086:7d67`, 64 CUs, `pci_bdf=0000:00:02.0`, 36,039,991,296 B global mem) |
| Driver | `32.0.101.9261` (`ONEAPI_DEVICE_SELECTOR=level_zero:0`) |
| Window (UTC) | `2026-12-30T11:18:23Z` to `2026-12-30T11:18:47Z` |

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `arcane/build/windows-xe-lpg/arcane.exe` | 23,171,072 | `ca59393fd850b8033c2329f5d319553a4554e49e2ba132014257026c18e6d3dc` |
| `LFM2-VL-1.6B-Q8_0.gguf` | 1,246,252,448 | `4c3b66c0a6bf25d5ef876edf118a96deebc15de04d58f4e280cdcfda708b7932` |
| `mmproj-LFM2-VL-1.6B-F16.gguf` (matching projector) | 830,339,008 | `b637bfa6060be2bc7503ec23ba48b407843d08c2ca83f52be206ea8563ccbae2` |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (wrong-model projector) | 1,664,293,760 | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

Synthetic PNG fixtures (256x192 solid color cards generated in-process and deleted on teardown):
- `red_256x192` (`RGB(220,20,20)`, 592 B): `1871458a84f7f3db14cc891f40c045e67b181ce30dcb4f8abf95af66ee256d3e`
- `blue_256x192` (`RGB(20,64,230)`, 594 B): `17061bed56c0cc993bfd9f2ce59e783b377f7b6b5eca9b87c8b4762e0e926063`
- `green_256x192` (`RGB(20,185,40)`, 594 B): `533ec18e27887497264fe13ac18c02b1bd667ca1d222aa53131d91cc2a6554a1`

## Edge Case (a): Projector Mismatch Refusal (Fail-Closed)

All three failure modes (missing file, corrupt GGUF, and real wrong-model Muse projector) exited cleanly with non-zero status, zero Windows crash codes, and zero orphan `arcane.exe` processes under both direct `arcane.exe --serve` and `universal_server.py`.

| Case | Entry Point | Projector Input | Exit Code | Elapsed (ms) | Orphan `arcane.exe` | Diagnostic Summary | Result |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Missing projector | `arcane.exe --serve` | `does_not_exist_mmproj_417.gguf` | `2` | 63.0 | 0 | `ERROR: --vision ... must be a readable, non-empty regular file` | PASS |
| Corrupt GGUF | `arcane.exe --serve` | `corrupt_mmproj_417.gguf` | `1` | 1,344.0 | 0 | `[b70_engine] FATAL: Not a valid GGUF file` | PASS |
| Wrong-model projector | `arcane.exe --serve` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `1` | 1,157.0 | 0 | `[b70_engine] FATAL: Unsupported GGML tensor type: 3` | PASS |
| Wrong-model projector (HTTP) | `universal_server.py` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `1` | 1,375.0 | 0 | Worker failed closed (`Unsupported GGML tensor type: 3`); server exited cleanly | PASS |

## Edge Cases (b), (c), (d): Text-Only Turns, Session Reset & Stale-Image Isolation, and Lossless vs Balanced Parity

Each mode ran a dedicated native Windows HTTP server (`arcane/serve/universal_server.py --vision mmproj-LFM2-VL-1.6B-F16.gguf --slots 1 --kv f16 --ctx 4096 --mode <lossless|balanced>`), verifying `/health` (`status=ready`, `vision=true`, `worker_resets=0`, `worker_restarts=0`) before executing 6 sequential independent requests (`temperature=0`, greedy):

1. `text_only_math`: pure text turn with multimodal worker loaded (verifies 0 vision-token leakage).
2. `text_only_capital`: second pure text turn with multimodal worker loaded.
3. `vision_red_card`: synthetic bright RED PNG card -> expects `"Red"`.
4. `vision_blue_card_after_reset`: new session with bright BLUE PNG card -> expects `"Blue"` and 0 stale `"Red"` bleed.
5. `text_only_after_vision_reset`: pure text turn after vision turns -> expects `"42"` and 0 ghost image bleed.
6. `vision_green_card_after_reset`: new session with bright GREEN PNG card -> expects `"Green"` and 0 stale `"Blue"`/`"Red"` bleed.

| Turn | Prompt Tokens | Lossless (`TiledGemm` exact) Output | Lossless Latency (ms) | Balanced (`TiledGemm` + `TiledAttention`) Output | Balanced Latency (ms) | Exact Parity |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `text_only_math` | 23 | `42` | 390.0 | `42` | 297.0 | MATCH |
| `text_only_capital` | 18 | `Paris.` | 266.0 | `Paris.` | 266.0 | MATCH |
| `vision_red_card` | 94 | `Red` | 1,719.0 | `Red` | 1,344.0 | MATCH |
| `vision_blue_card_after_reset` | 94 | `Blue` | 1,687.0 | `Blue` | 1,343.0 | MATCH |
| `text_only_after_vision_reset` | 23 | `42` | 297.0 | `42` | 297.0 | MATCH |
| `vision_green_card_after_reset` | 94 | `Green` | 1,672.0 | `Green` | 1,328.0 | MATCH |

- **Ready latency:** Lossless `2,328.0 ms` (`worker_pid=26504`, `0` restarts); Balanced `2,047.0 ms` (`worker_pid=32880`, `0` restarts).
- **Exact text parity:** `6/6` identical outputs (matching SHA-256 on every turn) between `--mode lossless` and `--mode balanced`.
- **Vision speedup (`balanced` vs `lossless`):** mean vision turn latency dropped from `1,692.7 ms` (Lossless) to `1,338.3 ms` (Balanced), a `1.26x` (`20.9%`) speedup with exact output parity.

## Hygiene and System Event Verification

| Hygiene Check | Observed Result |
| --- | --- |
| Leftover temporary fixtures / directories | `0` (`temp_dir_cleaned=true`) |
| Orphan `arcane.exe` processes after teardown | `0` (`orphan_arcane_pids=[]`) |
| Windows System log GPU/Display/WHEA events during window | `0` (`system_gpu_whea_count=0`) |
| Windows Application log `arcane.exe` crash events during window | `0` (`app_arcane_crash_count=0`) |
| Overall qualification gate | **PASS** (`passed=true`) |
