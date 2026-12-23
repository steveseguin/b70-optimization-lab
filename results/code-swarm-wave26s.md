# Wave-26S: In-Place FP16 Hyper-Connection Residual (`1.685×` `hc_combine`, **`12,260 tok/s` `1×`**, **`1,982.9` out / `107.6K` PF `6×1` ATH!**) & Dynamic Muse `--print-dispatch` Check (`#614`)

- **Base commit:** `2614a13dc4` (Wave-26R)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `02f2dc08cfc0c9dcd647f664f44ffe7bc8aff93ed1f20ed78150f060bfef310a` (`217 MiB`, `842 s`, `6/8` TUs reused — `qwen4_tu.o` + `b70_engine_main.o` only, `INCLUDE_DIFF=0`, `COLON_PATHS_COUNT=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26R (`c6295950...`):** `images=61 (+0)`, **`kernels=5140 (+4 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 07:53:49"`):** `0` real GPU faults across parity, 35 quality rows, 9 ABBA cells, 4 `B70_PROF=1` runs, and all 4 live `6×1` HTTP cells (`faults=0` on every `bench_code_swarm` cell). *(One `Engine reset` line at `08:08:49` coincided to the second with `timeout 900` SIGTERM ending the initial Card-0 script during the final `B70_PROF=1` cell.)*

---

## 1. Track A — In-Place FP16+Scale Hyper-Connection Residual (`qwen4_hc_res_fp16.hpp`)
- **Author:** Claude Opus 5.6 `high` (**29-for-29**, Card 4 `0000:a3:00.0`, `10m42s`)
- **Auditor:** Gemini 4 Carbon Pro (`5658d42d`) — **`GO-WITH-FIXES`** (`0` P0, `1` narrow P1 + `5` P2s)
  - **P1-1 (Applied & Card-4 verified):** Clamped `v[s] * down` to `[-32752.0f, 32752.0f]` when `e == 240u` so finite rows in `[3.4019929e38, FLT_MAX]` never round to `±32768.0h → ±Inf → NaN` on the next combine (`e == 241u` `Inf`/`NaN` → `NaN` propagation untouched).
  - **P2-1 (Applied):** Case-insensitive `enabled()` check for `0`, `false`, `off`, `no` (zero extra `#include`s).
- **Files:** `arcane/src/models/qwen4_hc_res_fp16.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (`INCLUDE_DIFF=0`).
- **Design:** Between two `int8` mixes in flat prefill (`B70_QWEN4_HC_RES_FP16=1` default, `=0` restores Wave-26O FP32 `res_hc`), each residual row stays in its own `32 KiB` slot (`8192` FP16 halves `[0, 16384)` + FP32 row scale at `+16384`), so pack and unpack are **100% in-place** with zero scratch buffer and zero extra VRAM. All 4 kernels (`CombineNormPackedKernel<true/false>`, `CombineUnpackKernel<true/false>`) compile at `grf=128, simd=1, spill=0, priv=0, slm=1024, barrier=1`.
- **Card-4 (`0000:a3:00.0`) post-fix verification:**
  - Edge-case `t_p1`: `row 0` (`+FLT_MAX`/`-FLT_MAX`) `bad=0`, `row 1` (`-FLT_MAX`) `bad=0`, `row 2/3` (`±0x7f7ff000`) `bad=0`, `row 4/5` (`+Inf`/`NaN`) `8192/8192` `NaN`, `row 6` (`0.0f`) `nz=0`, `enabled()` default `1` / `OFF` `0` / `False` `0` / `NO` `0`.
  - Full `t` suite: **`GO, 0 failures`**; cold DRAM `combine`: `M=192` `34.5→23.8 µs (1.45×)`, `M=512` `87.8→57.2 µs (1.54×)`, `M=1024` `167.5→110.7 µs (1.51×)`, `M=1839` `293.4→189.4 µs (1.55×)`, `M=2048` `326.4→210.0 µs (1.55×)`; `cycle`: `1.14×–1.30×`.

## 2. Track B — Dynamic Muse `--print-dispatch` DFlash-2 Validation (Fixes `#614`)
- **Author:** Kimi K3.2 Flash `high` (`4m50s`) + Carbon Pro Auditor B (`d7e8e98d`, **`GO`**, `0` P0 / `0` P1).
- **Files:** `arcane/tools/b70_engine.cpp`, `arcane/tests/test_b70_engine_cli_flags.py`.
- **Fix:** Static and dynamic (`ARCANE_DYNAMIC_PACKS`) `--print-dispatch` both run pure-CPU `b70::GGUFFile(draft_path, SingleFileOnly{})` + `b70::muse::df2::validate(...)` with zero `.so` load and zero SYCL headers.
- **Unit tests:** **`252/252` OK** (`10` `test_b70_engine_cli_flags.py`, `196` `test_universal_server.py`, `22` `test_prefill_quality_gate.py`, `12` `test_wide_telemetry.py`, `12` `tools/test_audit_windows_long_paths.py`).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat 48/48`, `xeb_flat 26/26`, `q4g_wide_s16 48/48`).
- **Paired Strict `#619` Quality Gate (`35` rows: `21` JSON + `14` code/math at `max_gen=384`):** **`new_only_fail=0`**, **`coherence_bad=0`**, **`legacy_only_fail=1`** (`xeb_flat_spd_q8/json_8k` flipped `False→True`), **`exact_hash=19/21`**. All 6 non-`xeb_flat_spd_q8` cells (`xeb_flat_bal_q8`, `q4g_flat_bal_q8`, `q4g_flat_spd_q8`, `xeb_flat_bal_f16`, `xeb_wc_bal_q8`, `q4g_wc_bal_q8`) passed **100% `True→True`** on JSON and code/math. *(Pre-existing `xeb_flat_spd_q8` `arm0` `json_parse` failures on `json_4k` and `needle_8k_late` stayed `False→False`.)*

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_HC_RES_FP16`, **9/9 ATH Wins!**)
| Cell | `L` | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`xeb_p4k_bal_q8`** | `3,672` | `332.01` (`11,060.1`) | **`312.38` (`11,754.9` ATH!)** | **`1.0628×`** | `20.49 GiB` |
| **`xeb_p4k_spd_q8`** | `3,672` | `317.28` (`11,573.3`) | **`299.51` (`12,260.2` ATH!)** | **`1.0593×`** | `20.49 GiB` |
| **`q4g_p4k_bal_q8`** | `3,672` | `423.33` (`8,674.1`) | **`406.44` (`9,034.5` ATH!)** | **`1.0416×`** | `24.43 GiB` |
| **`q4g_p4k_spd_q8`** | `3,672` | `399.29` (`9,196.3`) | **`381.34` (`9,629.3` ATH!)** | **`1.0471×`** | `24.43 GiB` |
| **`xeb_wc8k_bal_q8`** | `7,343` | `736.52` (`9,969.8`) | **`701.58` (`10,466.3` ATH!)** | **`1.0498×`** | `21.32 GiB` |
| **`xeb_wc8k_spd_q8`** | `7,343` | `703.23` (`10,441.9`) | **`666.91` (`11,010.5` ATH!)** | **`1.0545×`** | `21.32 GiB` |
| **`q4g_wc8k_bal_q8`** | `7,343` | `883.44` (`8,311.9`) | **`851.64` (`8,622.2` ATH!)** | **`1.0373×`** | `25.08 GiB` |
| **`q4g_wc8k_spd_q8`** | `7,343` | `824.28` (`8,908.4`) | **`791.55` (`9,276.7` ATH!)** | **`1.0413×`** | `25.08 GiB` |
| **`xeb_p4k_bal_f16`** | `3,672` | `345.13` (`10,639.4`) | **`326.54` (`11,245.2` ATH!)** | **`1.0569×`** | `20.40 GiB` |

### 3.2 Full EOF `B70_PROF=1` (`HC_RES_FP16=0 → 1`)
- **`xeb_p4k_bal_q8`:** **`hc_combine 21.783 → 12.928 ms/step (1.685×, -8.855 ms, 551.0→565.4 GB/s)`**, `hc_down_inject 8.959 → 8.097 ms (-0.862 ms, 154.6→171.1 GB/s)`, **`wall 166.434 → 157.041 ms/step (-9.393 ms)`**, launches `1308.5/step`.
- **`q4g_p4k_bal_q8`:** **`hc_combine 21.541 → 12.992 ms/step (1.658×, -8.549 ms, 557.2→562.6 GB/s)`**, `hc_down_inject 8.944 → 7.992 ms (-0.952 ms, 154.9→173.3 GB/s)`, **`wall 212.238 → 202.713 ms/step (-9.525 ms)`**, launches `2408.0/step`.

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Wave-26R Baseline | **Wave-26S** | Delta |
|---|---|---|---|
| **`xeb_6x1_shared C=96`** | `1,838.5` out / `99,647.1` PF / `4,403/5,846` TTFT / `23.5/90.6` ITL | **`1,982.9` out (ATH!) / `107,616.3` PF (ATH!) / `4,775/6,036` TTFT / `23.5/67.0` ITL (ATH!)** | **`+7.9%` out, `+8.0%` PF, `-23.6 ms` ITL p95** |
| **`xeb_6x1_indep C=48`** | `810.8` out / `35,983.0` PF / `8,837/9,826` TTFT / `20.8/23.7` ITL | `788.6` out / `34,525.0` PF / `9,084/10,089` TTFT / `20.8/23.7` ITL | `-2.7%` (within 6-replica draw variance) |
| **`q4g_6x1_shared C=96`** | `1,756.6` out / `90,457.6` PF / `4,884/6,482` TTFT / `25.1/86.5` ITL | **`1,761.2` out (ATH!) / `90,789.0` PF (ATH!) / `4,871/6,444` TTFT (ATH!) / `25.1/98.0` ITL** | **`+0.3%` out, `+0.4%` PF, `-13 ms` TTFT** |
| **`q4g_6x1_indep C=48`** | `721.2` out / `30,728.8` PF / `10,259/11,379` TTFT / `21.2/24.5` ITL | **`725.0` out (ATH!) / `30,953.2` PF (ATH!) / `10,119/11,033` TTFT (ATH!) / `21.2/24.1` ITL** | **`+0.5%` out, `+0.7%` PF, `-140/-346 ms` TTFT** |

---

## 5. Next Wave (Wave-26T) Top Discoveries
1. **`UD-Q4_K_XL` `blk.40.*` (`Q5_K`/`Q5_K_P`) MTP prefill cliff:** **`mtp_eh` (`10.656 ms/step`, `942.5` lnch!) + `mtp_layer` (`3.872 ms/step`, `328.0` lnch!) = `14.528 ms/step` (`7.17%` of ALL `UD-Q4_K_XL` prefill wall, `1,270.5` launches/step = 53% of total `2,408` launches!)** vs `2.868 ms` (`227` lnch) on `XeBit4`. Every `blk.40.*` weight matrix is `type=13` (`Q5_K`) with no fast XMX prefill path (`nextn.eh_proj` is `4096×2048` = `5.8 MiB`!).
2. **`UD-Q4_K_XL` `gdn_out` (`7.801 ms`, `60` lnch vs `3.973 ms`, `30` lnch on `XeBit4`)** and `moe_gate_up` (`36.68 ms`) / `moe_down` (`25.87 ms`).
3. **`XeBit4` remaining top prefill buckets:** `moe_gate_up 21.94`, `moe_down 19.43`, `gdn_qkv_gate 14.28`, `hc_combine 12.93`, `qsa_attn 12.41`, `hc_up 10.15`.
4. **Bug backlog:** `#611` (DeepSeek V4.1 MXFP4 down stripe), `#612` (Inkling wide Q8 vs Q4 KV handshake).
