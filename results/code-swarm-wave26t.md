# Wave-26T: `Q5_K` DPAS-Tile Prefill (`6.22×` `mtp_eh`, **`-45.8%` launches**, **`10,261 tok/s` `1×` `UD-Q4_K_XL` ATH!**) & Honest Inkling Wide `kv=q4` Reporting (`#612`)

- **Base commit:** `4cde3e7cdb` (Wave-26S)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `6d082dc32bd0ef434d6421beac679b539a60c7e6ed44e683f5081ea6310c5d1d` (`217 MiB`, `1736 s`, `INCLUDE_DIFF=0`, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26S (`02f2dc08...`):** `images=61 (+0)`, **`kernels=5144 (+4 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 09:05:30"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — `Q5_K` DPAS-Tile Prefill (`qwen4_q5k_prefill_fast.hpp`)
- **Author:** Claude Opus 5.6 `high` (**30-for-30**, `12m58s`, Card 4 `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`facf2241`) — **`GO`** (`0` P0, `0` P1, 1 non-blocking P2 doc note + `#include <algorithm>` applied)
- **Files:** `arcane/src/models/qwen4_q5k_prefill_fast.hpp` (new, `195` lines), `arcane/src/models/qwen4_graph.hpp` (`+55/-5`, `INCLUDE_DIFF=0`).
- **Key discovery:** In `UD-Q4_K_XL` Balanced/Speed, `set_weight_quality_layout()` turns every `blk.40.*` (MTP layer) `GGML_Q5_K` matrix into 16-column DPAS tiles (`dense_dpas_repacked`, still typed `GGML_Q5_K`, **not** `Q5_K_P`). The legacy launcher handled those shapes 8 rows at a time (`1,270.5` launches/step = 53% of ALL `2,408` launches!). `qwen4_q5k::Kernel` decodes those tiles into SLM with FP16 XMX DPAS + FP32 accumulation (`B70_QWEN4_Q5K_PREFILL_FAST=1` default, `=0` fallback, `0` extra permanent VRAM, covers `eh_proj`, `attn_q/k/v/output`, `shexp` gate+up/down, and `hc_*_up`).
- **Card-4 (`0000:a3:00.0`) standalone vs legacy (real GGUF tensors, cold cache, FP64 ref):**
  - `eh_proj` `M=1024`: `1,653 → 180 µs` (**`9.2×`**, `128 → 2` launches)
  - `attn_q` `M=256`: `1,501 → 110 µs` (**`13.6×`**, `32 → 2` launches)
  - `attn_output` `M=256`: `401 → 66 µs` (**`6.1×`**, `32 → 2` launches)
  - `shexp down` `M=256`: `243 → 13 µs` (**`19.1×`**, `32 → 2` launches)
  - `hc_up` `M=256`: `256 → 19 µs` (**`13.7×`**, `32 → 2` launches)
  - `rel-L2` improved `5.7e-4 → 2.9e-4`, `20/20` bit-identical determinism, `5/5` kernels `grf=128, spill=0, priv=0, tb=0`.

## 2. Track B — Honest Inkling Wide Effective KV Reporting (`kv=q4` / `q8_0` / `f16`, Fixes `#612`)
- **Author:** Kimi K3.2 Flash `high` (`4m51s`) + Carbon Pro Auditor B (`0d6b895f`, **`GO-WITH-FIXES`**, `0` P0 / `0` P1; both P2s applied).
- **Zero-ABI-break refactor:** Reverted `model_factories.hpp` untouched and routed `engine_kv_name()` through the existing 2-TU `arcane/src/models/inkling2_wide_cache_api.hpp` (`inkling2_tu.o` + `b70_engine_main.o`), keeping `NativeInklingEngine` ABI intact and `INCLUDE_DIFF=0`.
- **Files:** `inkling2_wide.hpp`, `inkling2_wide_cache_api.hpp`, `inkling2_tu.cpp`, `b70_engine.cpp`, `universal_server.py` (adds `"effective_kv"` next to `"kv"` in `/health`), plus 3 tests (`test_w25z_inkling_q4_kv_cpu.cpp`, `test_b70_engine_cli_flags.py`, `test_inkling_serve.py`).
- **Live Card-0 Inkling smoke (`Inkling-2-Mini-UD-IQ4_XS.gguf`, `--slots 4`, `INKLING_612_LIVE_SMOKE=PASS bad=0`):**
  - `balanced --kv q8_0` (`Q4=0`): `--print-dispatch`, `@@READY`, and `Loaded` all report **`kv=q8_0`** (`18.28 GiB`)
  - `balanced --kv q8_0` (`Q4=1`): all 3 report **`kv=q4`** (`18.02 GiB`)
  - `lossless` (`Q4=1`): all 3 report **`kv=f16`** (`20.04 GiB`)
  - `balanced --kv f16` (`Q4=1`): all 3 report **`kv=f16`** (`18.86 GiB`)
- **Unit tests:** C++ `test_w25z_inkling_q4_kv_cpu.cpp` (`-Werror` → `W25Z_INKLING_Q4_WR_OK`) + **`315/315` Python tests OK** (`285 + 30`).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`, `OVERALL_GATE=PASS`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat 48/48`, `xeb_flat 26/26`, `q4g_wide_s16 48/48`).
- **Paired Strict `#619` Quality Gate (`25` rows: `15` JSON + `10` code/math@384):** **`25/25 True→True AND same=True`** (`15/15` exact JSON hash + `10/10` exact code/math, `0 new_only_fail`, `0 coherence_bad`).

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_Q5K_PREFILL_FAST`)
| Cell | `L` | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`q4g_p4k_bal_q8`** | `3,672` | `406.35` (`9,036.5`) | **`383.24` (`9,581.6` ATH!)** | **`1.0603×`** | `24.43 GiB` |
| **`q4g_p4k_spd_q8`** | `3,672` | `381.64` (`9,621.5`) | **`357.85` (`10,261.4` ATH!)** | **`1.0665×`** | `24.43 GiB` |
| **`q4g_p4k_bal_f16`** | `3,672` | `419.97` (`8,743.5`) | **`395.90` (`9,275.1` ATH!)** | **`1.0608×`** | `24.33 GiB` |
| `q4g_wc8k_bal_q8` (`wide=true` skip) | `7,343` | `850.81` (`8,630.6`) | `852.09` (`8,617.7`) | `0.9985×` | `25.08 GiB` |
| `q4g_wc8k_spd_q8` (`wide=true` skip) | `7,343` | `790.67` (`9,287.1`) | `792.06` (`9,270.8`) | `0.9982×` | `25.08 GiB` |
| `xeb_p4k_bal_q8` (untouched) | `3,672` | `312.45` (`11,752.3`) | `313.15` (`11,726.0`) | `0.9978×` | `20.49 GiB` |

### 3.2 Full EOF `B70_PROF=1` (`q4g_p4k_bal_q8`, `Q5K_PREFILL_FAST=0 → 1`)
- **`mtp_eh`:** `10.889 ms/step (942.5 lnch)` → **`1.752 ms/step (39.5 lnch)` (`6.22×`, `-95.8%` launches!)**
- **`mtp_layer`:** `3.962 ms/step (328.0 lnch)` → **`1.669 ms/step (127.5 lnch)` (`2.37×`, `-200.5` launches!)**
- **Total launches/step:** `2,408.0 → 1,304.5` (**`-1,103.5` = `-45.8%`**, now fewer than `XeBit4`'s `1,308.5`!)
- **Wall:** `202.794 → 189.726 ms/step` (**`-13.068 ms/step`**), `gpu_busy 98.8% → 99.3%`, `idle_gaps 2.47 → 1.32 ms`, `host_outside_gpu 0.267 → 0.140 ms/step`.

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`qwen4-q4kxl`, `--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Wave-26S Baseline | **Wave-26T** | Delta |
|---|---|---|---|
| **`q4g_6x1_shared C=96`** | `1,761.2` out / `90,789.0` PF / `4,871/6,444` TTFT / `25.1/98.0` ITL | **`1,787.5` out (ATH!) / `92,685.6` PF (ATH!) / `5,003/6,422` TTFT / `25.1/79.8` ITL** | **`+1.5%` out, `+2.1%` PF, `-18.2 ms` ITL p95** |
| **`q4g_6x1_indep C=48`** | `725.0` out / `30,953.2` PF / `10,119/11,033` TTFT / `21.2/24.1` ITL | `724.1` out / **`30,953.6` PF (ATH!) / `9,954/11,360` TTFT (p50 <10s!)** / `21.4/24.6` ITL | **`-165 ms` TTFT p50** |

---

## 5. Next Wave (Wave-26U) Profile-Guided Targets
1. **`UD-Q4_K_XL` `moe_gate_up` (`36.54 ms/step`, `360.0 GB/s`) + `moe_down` (`25.68 ms/step`, `320.8 GB/s`) = `62.22 ms/step` (`32.8%` of ALL prefill wall!)** in `qwen4_kq_prefill_fast.hpp` — nearly `~200 GB/s` below B70's `560–570 GB/s` roofline, accelerates **BOTH** flat AND `WC` `6×1` HTTP!
2. **`UD-Q4_K_XL` `gdn_qkv_gate` (`19.07 ms`) + `gdn_out` (`7.76 ms`, `60` lnch vs `30` on `XeBit4`)** (`qwen4_q8p_prefill_fast.hpp`).
3. **`qwen4_q5k_prefill_fast` on `WC` wide MTP** (currently skipped because `wide=true` on `WC`).
