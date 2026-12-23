# Wave-26Q: 0-Spill ESIMD FP16-DPAS Dense `Q8_0`-KV FlashAttention-2 (`35K` `XeBit4` / `30.5K` `Q4G` `6×1` Indep!) + `#604` Phase 1

- **Base commit:** `769bcbaa6d` (Wave-26P)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `731a789cc6d9471774d654e5e4fd06e6a29c2b0c506e41112ba83dcf41b312b5` (`216 MiB`, `815 s`, `7/8` TUs reused — `qwen4_tu.o` only, `INCLUDE_DIFF=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26P:** `images=61 (+0)`, `kernels=5135 (+2 exact)`, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **New kernels:** `qwen4_qsa_dense_int8::Kernel<2>` (`grf=128, slm=108544, spill=0, priv=0, tb=False`), `Kernel<1>` (`grf=128, slm=70656, spill=0, priv=0, tb=False`)
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 05:24:18"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — 0-Spill ESIMD FP16-DPAS Dense `Q8_0`-KV FlashAttention-2 (`qwen4_qsa_dense_int8.hpp`)
> **Architecture note:** Despite `int8` in the filename (referring to the `Q8_0` KV cache format), this kernel reads raw `int8_t` KV tiles into SLM, unpacks each tile once, and executes **FP16 DPAS** — NOT `s8×s8` INT8 XMX DPAS.

- **Author:** Claude Opus 5.6 `high` (`18m01s`, Card 4 `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`7955967c`) — **`GO-WITH-FIXES`** (`0` P0, `1` P1 + `2` clean P2s applied; zero SLM/barrier races verified)
  - P1-1: Added device `local_mem_size` guard in `applicable()` (`>= 108,544 B` for `Kernel<2>`, `>= 70,656 B` for `Kernel<1>`).
  - P2-2: Changed `mag > 512.0f` → `mag >= 512.0f` in `stage_v`.
  - P2-5: Added explicit `#include <sycl/ext/intel/esimd/xmx/dpas.hpp>`.
- **Baseline catch:** The live pre-Wave-26Q kernel on aligned buffers was **`EsimdFa2Attn256Kernel<true,8,128>`** (`0` spill), NOT `GqaFlashAttn256Fa2Kernel<true>` (fallback only). The new kernel beats the **live** kernel by **`1.40×–2.85×`** (and the spilling fallback by `16.1×–20.4×`) AND fixes 3 `non-finite` bugs in the old live ESIMD kernel (`v_sc >= 1e3`, `Inf`/`NaN` future scales, `NaN`/`Inf` queries).
- **Files:** `arcane/src/models/qwen4_qsa_dense_int8.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (+6 lines; `arcane/include/` and sparse headers untouched).
- **Runtime switch:** `B70_QSA_DENSE_Q8_INT8` (default `1`; `=0` restores exact `launch_gqa_attn_impl<true>`).

### 1.1 Card-4 Standalone (`0000:a3:00.0`, median of 20 runs)
| `M` | `pos0` | KV heads | Spilling fallback ms | Live ESIMD ms | New ms | vs fallback | **vs live** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `0` | `2` | `10.74` | `0.932` | **`0.666`** | `16.1×` | **`1.40×`** |
| `2048` | `2048` | `2` | `29.26` | `2.630` | **`1.762`** | `16.6×` | **`1.49×`** |
| `2048` | `4096` | `2` | `46.31` | `4.244` | **`2.778`** | `16.7×` | **`1.53×`** |
| `1057` | `6144` | `2` | `36.08` | `3.782` | **`2.212`** | `16.3×` | **`1.71×`** |
| `2048` | `6144` | `2` | `63.38` | `5.936` | **`3.828`** | `16.6×` | **`1.55×`** |
| `64` | `4096` | `2` | `4.48` | `0.629` | **`0.221`** | `20.3×` | **`2.85×`** |
| `512` | `4096` | `2` | `10.23` | `0.978` | **`0.589`** | `17.4×` | **`1.66×`** |

### 1.2 Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** `q4g_flat` `EXACT=True`, `xeb_flat` `EXACT=True`, `q4g_wide_s16` `EXACT=True` (**`3/3`**).
- **Paired Quality (`WC --slots 32` + flat `--slots 1`, strict `#619` JSON gate):** **`20/20 PASS`**, `17/20 same=True`, **`8/8` strict raw JSON `same=True, err=(None,None)`**, `new_only_fail=0`, `coherence_bad=0`.
- **Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0`):**

| Cell | Prompt `L` | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | Key chunk (`pos0=6144, M=1199`) |
|---|---:|---:|---:|---:|---:|
| **`xeb_wide_8k_bal_q8`** (`WC`) | `7,343` | `868.87` (`8,451.2`) | **`812.06` (`9,042.5`)** | **`1.0700×`** | `247.49 → 220.44` (**`1.1227×`**) |
| **`xeb_wide_8k_spd_q8`** (`WC`) | `7,343` | `839.10` (`8,751.1`) | **`779.85` (`9,415.9`)** | **`1.0760×`** | `237.98 → 210.32` (**`1.1315×`**) |
| **`q4g_wide_8k_bal_q8`** (`WC`) | `7,343` | `1,012.01` (`7,255.8`) | **`955.09` (`7,688.3`)** | **`1.0596×`** | `283.02 → 255.56` (**`1.1074×`**) |
| `q4g_wide_8k_spd_q8` (`WC`) | `7,343` | `1,404.66` (`5,227.6`) | `1,351.24` (`5,434.2`) | `1.0395×` | `364.60 → 337.96` (`1.0788×`) |
| **`xeb_p2048_bal_q8`** (flat) | `1,839` | `163.47` (`11,249.8`) | **`161.33` (`11,399.0`)** | **`1.0133×`** | Chunk 0 only (`ATH!`) |
| **`xeb_p4096_bal_q8`** (flat) | `3,672` | `338.68` (`10,842.1`) | **`335.93` (`10,930.8`)** | **`1.0082×`** | Chunk 0 only (`ATH!`) |
| **`q4g_p2048_bal_q8`** (flat) | `1,839` | `207.97` (`8,842.6`) | **`206.06` (`8,924.4`)** | **`1.0092×`** | Chunk 0 only |
| **`q4g_p4096_bal_q8`** (flat) | `3,672` | `431.27` (`8,514.4`) | **`427.78` (`8,583.9`)** | **`1.0082×`** | Chunk 0 only (`ATH!`) |
| `xeb_p4096_bal_f16` (control) | `3,672` | `347.12` (`10,578.3`) | `346.75` (`10,589.8`) | `1.0011×` | Neutral control |

*(Separate observation for Wave-26R: `q4g_wide_8k_spd_q8` runs `1,351 ms` vs `955 ms` in Balanced mode — likely an older Speed-mode `WC` path regression.)*

- **Full EOF `B70_PROF=1` (Chunk 0):** On `xeb_p2048_bal_q8`, `wall 163.261 → 160.855 ms/step`, **`qsa_attn` dropped out of the top-8 list (`8.539 ms → < 7.017 ms`)**. On `q4g_p2048_bal_q8`, `wall 207.454 → 204.573 ms/step`.

---

## 2. Track B — Issue `#604` Phase 1 (Windows Long-Path Audit & Shallow Archive Proposal)
- **Author:** Kimi K3.2 Flash `high` (`4m37s`, zero C++ or `archive/` edits)
- **Auditor:** Gemini 4 Carbon Pro (`9a1d4843`) — **`GO-WITH-FIXES`** (`0` P0, `1` P1 + `4` P2 applied)
  - Captured git `mode` (`100644` vs `120000`) and documented the **834 symlinks** (`586` absolute + **`248` relative**) inside the `6,682` move set.
  - Fixed multi-dot reserved stem check, trailing-dot/space extension trimming, fallback loop budget guard, `ARCHIVE_TOKEN_RE` `:`/`archive` boundary, forward-slash root normalization, wording, and added unit tests.
- **Inventory on `769bcbaa6d`:** `total_tracked=264,858`, `colon_paths=0`, `absolute_260_plus=6,682` (**`live_build_input=0`**, `historical_archive=6,682`, `symlink_count=834`), `archive_refs=0`, dry-run shallow layout max length **`180` chars** (`0` exact & `0` case-insensitive collisions).
- **Files:** `tools/audit_windows_long_paths.py`, `tools/test_audit_windows_long_paths.py`, `docs/windows-long-path-archive-plan.md`, `.github/workflows/repository-hygiene.yml`.
- **Verification:** **`12/12`** unit tests OK + `LIVE_CHECK: PASS`. (`#604` stays open pending Phase 2 migration review.)

---

## 3. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Out tok/s | Prefill tok/s | Uncached PF tok/s | Hit % | TTFT p50 / p95 ms | ITL p50 / p95 ms | Err | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `xeb_6x1_shared` `C=96` | `1,896.4` | `96,498.8` | `23,867.0` | `75.3%` | `5,030 / 6,272` | `23.5 /` **`67.5` (ATH!)** | `0` | `0` |
| **`xeb_6x1_indep` `C=48`** | **`794.0` (ATH! `+10.5%`)** | **`34,992.8` (ATH! `+15.7%`)** | **`34,992.8`** | `0.0%` | **`9,240 / 10,246` (ATH!)** | `20.8 / 23.8` | `0` | `0` |
| `q4g_6x1_shared` `C=96` | `1,718.7` | `86,919.2` | `22,276.3` | `74.4%` | `5,093 / 6,658` | `25.1 / 87.5` | `0` | `0` |
| **`q4g_6x1_indep` `C=48`** | **`713.3` (ATH! `+3.6%`)** | **`30,477.4` (ATH! `+5.6%`)** | **`30,477.4`** | `0.0%` | **`10,400 / 11,514` (ATH!)** | `21.4 / 23.5` | `0` | `0` |

---

## 4. Next Wave (Wave-26R) Leads
1. **Diagnose `q4g_wide_8k_spd_q8` (`1,351 ms` vs `955 ms` Balanced!)** — huge `41%` Speed-mode `WC` regression!
2. **`UD-Q4_K_XL` `mtp_eh` (`10.7 ms/step`, `946` launches!) + `mtp_layer` (`~4.3 ms/step`, `360` launches)** — `~54%` of all `Q4G` launches!
3. **`hc_combine` (`21.6–21.8 ms/step`, `555 GB/s`, `#1` bucket on `XeBit4` prefill!)** & **`gdn_step` (`11.6 ms/step`)**.
4. **C++ bug backlog:** `#611` (DeepSeek V4.1 MXFP4 down stripe), `#612` (Inkling wide Q8 vs Q4 KV handshake), `#614` (Dynamic Muse `--print-dispatch` DFlash-2 draft check).
