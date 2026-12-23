# Wave-26V: Fused `Q8_0_P` Norm/Gate-to-INT8 (`B70_QWEN4_Q8P_FUSED_OUT`, **`10,311 tok/s` Flat / `748.4` out & `32,645.7` PF `6×1` Indep ATHs!**) & DeepSeek V4.1 Mixed `MXFP4` Striping Fix (`Fixes #611`)

- **Base commit:** `c1f3a6c324` (Wave-26U)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `c6a54b312711d57d2c8d86235a23f3ddddcba797cde13dbc1400e396195727a3` (`217 MiB`, `1,089 s`, **2-TU rebuild: `qwen4_tu.o` + `mla_moe_tu.o`**, `6/8` TUs reused, `INCLUDE_DIFF=0`, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26U (`b28ec53e...`):** `images=61 (+0)`, **`kernels=5149 (+2 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 11:03:05"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Fused `Q8_0_P` GDN Norm+Quant & QSA Gate+Quant (`B70_QWEN4_Q8P_FUSED_OUT=1`)
- **Author:** Claude Opus 5.6 `high` (**32-for-32**, `10m02s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`abdb5c9a`) — **`GO`** (`0` P0, `0` P1, `5` non-blocking P2 notes)
- **Files:** `arcane/src/models/qwen4_graph.hpp`, `arcane/src/models/qwen4_q8p_prefill_fast.hpp`, `arcane/src/models/qwen4_xb_prefill_fast.hpp` (`INCLUDE_DIFF=0`).
- **Root cause & fix:** On `UD-Q4_K_XL`, `gdn_out` and `qsa_gate_out` wrote `33 MB` FP32 intermediates and immediately launched a separate quantizer to read them back (`60` vs `30` launches on `XeBit4`). `B70_QWEN4_Q8P_FUSED_OUT=1` (default `=1`, `=0` fallback, strictly excluded from `Lossless` and `verify_mode_on()`, `0` extra VRAM) fuses both into direct INT8 writes. Also folded in the `xb_rotation_ok` guard on the non-rotated `GGML_XEBIT4` `pf_shexp_down` branch (`qwen4_graph.hpp:10026`, noted by Wave-26U Auditor B).
- **Card-4 (`0000:a3:00.0`) standalone cold ABBA:**
  - `GDN norm+quant`: `1.79×` (`266→149 µs` @ `M=2048`), `1.85×` @ `M=1839`; with `gdn_out`: **`1.35×`**.
  - `QSA gate+quant`: `1.96×` (`253→129 µs` @ `M=2048`), `1.90×` @ `M=1839`; with `qsa_gate_out`: **`1.39×`**.
  - 100% bit-identical to baseline across all 6 sizes & edge cases, `20/20` determinism, `grf=128, spill=0, priv=0, tb=0`.

## 2. Track B — DeepSeek V4.1 Mixed `MXFP4` Striping Fix (`Fixes #611`)
- **Author:** Kimi K3.2 Flash `high` (`4m03s`) + Carbon Pro Auditor B (`aa42434f`, **`GO-WITH-FIXES`**, `0` P0, `2` P1, `3` P2 — all P1/P2 fixes applied and re-verified).
- **Files:** `arcane/src/models/deepseek41_graph.hpp` (`INCLUDE_DIFF=0`, removed `#include "gguf.hpp"` so standalone `-Iarcane/include/runtime` host tests build cleanly; placed `dsv41_mxfp4_bank_striped` outside `W22W-BF16-DENSE-BEGIN/END`), `arcane/tests/test_dsv41_mxfp4_mixed_stripe_cpu.cpp`.
- **Fix:** `dsv41_mxfp4_bank_striped` now matches `deepseek41_graph.hpp:5790,5830` exactly: stripes **all-`MXFP4`** banks AND **symmetric DPAS `IQ*` gate/up + `MXFP4` down** banks (preserving Wave-25R's `+8.3%` `UD-Q3_K_XL` `IQ3_XXS`/`IQ2_S` + `MXFP4` striping!), while keeping non-DPAS (`Q4_K`/`Q3_K` + `MXFP4`) and asymmetric banks raw so they never hit `striped MXFP4 bank on the scalar kernels`. Compile-time `static_assert` binds raw type IDs to `gguf.hpp`.
- **Tests:** `test_dsv41_mxfp4_mixed_stripe_cpu.cpp`: **`checks=5956 failures=0`** (`-Werror` AND `-O2 -fsanitize=address,undefined`); `test_dsv41_w24c_engram_safehighk_cpu.cpp` & `test_w25d_dsv41_wide_cpu.cpp` pass standalone `-Iarcane/include/runtime` `-fsyntax-only`; `test_w26i_prefill_fusion_guards.py` **`33/33 OK`**.

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat`, `xeb_flat`, `q4g_wide_s16`).
- **Paired Strict `#619` Quality Gate (`25` rows: `15` chat-JSON + `10` code/math@384, `0` vs `1`):** **`json strict 14->14/15, new_only_fail=0, exact_hash=15/15 | text same=10/10, coh_bad=0 | all_same=True`** (the 1 baseline `schema` diff was identical `"17"` string in both `0` and `1`).

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_Q8P_FUSED_OUT`, `--spec 0`)
| Cell | `L` | `OFF` ms (`tok/s`) | **`ON` ms (`tok/s`)** | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`q4g_p4k_bal_q8`** | `3,676` | `390.85` (`9,405.3`) | **`383.38` (`9,588.5` ATH!)** | **`1.0195×`** | `24.43 GiB` |
| **`q4g_p4k_spd_q8`** | `3,676` | `363.63` (`10,109.2`) | **`356.51` (`10,311.0` ATH!)** | **`1.0200×`** | `24.43 GiB` |
| **`q4g_p4k_bal_f16`** | `3,676` | `401.19` (`9,162.9`) | **`394.33` (`9,322.1` ATH!)** | **`1.0174×`** | `24.33 GiB` |
| **`q4g_wc8k_bal_q8`** | `7,352` | `869.88` (`8,451.8`) | **`860.58` (`8,543.1` ATH!)** | **`1.0108×`** | `25.08 GiB` |
| **`q4g_wc8k_spd_q8`** | `7,352` | `811.68` (`9,057.8`) | **`801.48` (`9,173.1` ATH!)** | **`1.0127×`** | `25.08 GiB` |
| `xeb_p4k_bal_q8` (neutral) | `3,676` | `316.32` (`11,621.1`) | `316.17` (`11,626.6`) | `1.0005×` | `20.49 GiB` |

### 3.2 Full EOF `B70_PROF=1` (`q4g_p4k_bal_q8`, `3,676` tok, `steps=2`, `33` lines each)
| Bucket | `OFF` ms/step (`lnch`) | **`ON` ms/step (`lnch`)** | Speedup / Delta |
|---|---:|---:|---:|
| **`gdn_out`** | `7.774` (`60`) | **`5.454` (`30`)** | **`1.425×` (`-2.320 ms`)** |
| **`gdn_norm_sig`** | `5.292` (`30`) | **`4.571` (`30`)** | **`1.158×` (`-0.721 ms`)** |
| **`qsa_gate_out`** | `4.194` (`30`) | **`3.259` (`20`)** | **`1.287×` (`-0.935 ms`)** |
| `gdn_qkv_gate` | `19.172` (`60`) | `19.186` (`60`) | next Wave-26W target |
| **Total Launches / Wall** | `1,304.5` / `191.449 ms` | **`1,264.5` / `187.851 ms`** | **`-40` lnch / `-3.598 ms/step`** |

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`qwen4-q4kxl`, `--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Wave-26U `V2=1` (default) | **Wave-26V (default)** | Delta |
|---|---|---|---|
| **`q4g_6x1_indep C=48`** | `717.1` out / `30,551.7` PF / `10,345/11,623` TTFT | **`748.4` out (ATH!) / `32,645.7` PF (ATH!) / `10,105/10,870` TTFT / `21.3/24.1` ITL** | **`+4.4%` out, `+6.9%` PF, `-753 ms` TTFT p95!** |
| `q4g_6x1_shared C=96` | `1,757.0` out / `90,940.3` PF (`hit=77.1%`) | `1,742.2` out / `89,005.7` PF (`hit=74.4%`) / `5,104/6,575` TTFT | variance from lower hit % |

---

## 5. Next Wave (Wave-26W) Profile-Guided Target
- **`gdn_qkv_gate` FP16 output (`19.19 ms` Q4G / `14.28 ms` XeBit4, `100 MB → 50 MB`/layer = `1.5 GB` less DRAM write per 2K chunk!)** + FP16-reading `conv1d`/`gdn_norm_sig` — accelerates **BOTH `XeBit4` AND `UD-Q4_K_XL`** (flat + `WC` `6×1` HTTP!).
