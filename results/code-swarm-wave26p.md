# Wave-26P: INT8 XMX Sparse QSA Prefill (`2.34×` Kernel, `10.6K` 8K `XeBit4` / `8.3K` 8K `Q4G`) + `#619` Strict JSON Gate + Close `#608`

- **Base commit:** `844ceca431` (Wave-26O)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `a4afa9599e199badd52fd6fbc3900fa5882e294d64102b3d0f6c06a41888aa0d` (`216 MiB`, `820 s`, `7/8` TUs reused — `qwen4_tu.o` only, `INCLUDE_DIFF=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26O:** `images=61 (+0)`, `kernels=5133 (+1 exact)`, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **New kernel:** `_ZTSN3b7014qwen4_qsa_int86KernelE` — `grf=128, slm=4096, spill_bytes=0, private_bytes=0, scratch_bytes=0, thread_buffer=False`
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 04:16:32"`):** **`TOTAL_NEW_GPU_FAULTS=0`**
- **Issues:** Closed **`#608`** (re-verified `LEAKED=False` on `844ceca431`); fixed **`#619`** (CPU strict JSON validator + CI step + paired live `B70_QWEN4_KQ_INT8_PREFILL=0/1` strict JSON verification).

---

## 1. Track A — INT8 XMX Sparse QSA Prefill (`qwen4_qsa_sparse_int8.hpp`)
- **Author:** Claude Opus 5.6 `high` (**26-for-26**, `11m09s`, Card 4 `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`70bb825d`) — **`GO-WITH-FIXES`** (`0` P0, `2` P1 applied, `5` P2)
  - P1-1: Masked `v_sc` `smax` by `t.valid` & finiteness (`<= 65504.0f`) so masked/future/`Inf`/`NaN` scales cannot poison live heads.
  - P1-2: Guarded output write on `sum[h] > 0.0f` so `NaN`/`Inf` queries always emit clean `0.0f`.
- **Files:** `arcane/src/models/qwen4_qsa_sparse_int8.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (+6 lines; `qwen4_qsa_sparse_q8.hpp` untouched, `0` edits under `arcane/include/`).
- **Runtime switch:** `B70_QSA_SPARSE_Q8_INT8` (default `1`; `=0` restores exact Wave-26E FP16 `qwen4_qsa_q8::try_launch<true>`). Strictly flat, non-Lossless, `Q8_KV` only, `!tree`, `!wide`, `#ifndef B70_XE_LPG`.
- **Design:** 16-bit hi/lo `Q` codes across DPAS lanes `0–7` / `8–15` against raw `int8_t` `K`; 16-bit weight×`v_sc` as chained `s8`/`u8` INT8 DPAS (negative `v_sc` exact); hardware `lsc_load_2d` VNNI4 `V` load; 2 barriers/chunk, single `top_blocks` gather, `4 KiB` SLM (down from `6 KiB`).

### 1.1 Card-4 Standalone (Post-P1 Fixes, `0000:a3:00.0`)
| Shape (`n_top_pool=512`, `H=16/2`) | Wave-26E µs | INT8 µs | Speedup |
|---|---:|---:|---:|
| `M=2048, pos0=2048`, clustered | `4,682.6` | **`2,003.3`** | **`2.34×`** |
| `M=2048, pos0=2048`, random | `4,671.6` | **`2,014.9`** | **`2.32×`** |
| `M=2048, pos0=6144`, clustered | `4,728.6` | **`2,044.4`** | **`2.31×`** |
| `M=2048, pos0=6144`, random | `4,761.4` | **`2,062.6`** | **`2.31×`** |
| `M=512, pos0=2048`, clustered | `1,137.9` | **`460.6`** | **`2.47×`** |
| `M=64, pos0=2048`, clustered | `450.2` | **`227.1`** | **`1.98×`** |
| `M=16, pos0=2048`, clustered | `438.6` | **`257.8`** | **`1.70×`** |

- **Accuracy vs FP64:** normal `M=2048` `0.0177%` (`0.048%` worst head, vs W26E `0.0205%`/`0.027%`), lognormal `0.0850%`/`0.203%`, 40× outliers `0.0551%`/`0.888%`, `20/20` bit-identical repeats.

### 1.2 Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** `q4g_flat` `EXACT=True`, `xeb_flat` `EXACT=True`, `q4g_wide_s16` `EXACT=True` (**`3/3`**).
- **Paired `4K`/`8K` Quality + Strict `#619` JSON Gate:**
  - `B70_QSA_SPARSE_Q8_INT8=0/1` (`q8_0`): `xeb` **`5/5 PASS (5/5 same=True)`**, `q4g` **`5/5 PASS (4/5 same=True)`**, `new_only_fail=0`, `coherence_bad=0`.
  - `#619` follow-up `B70_QWEN4_KQ_INT8_PREFILL=0/1` (`UD-Q4_K_XL`, `f16` & `q8_0`): **`4/4 STRICT JSON PASS (4/4 same=True, err=(None,None))`**.
  - All **`8/8`** JSON outputs across both toggles were byte-identical, strictly parseable raw JSON (no fences, exact schema/values).
- **Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0`, wall `dt_ms` across `F → @@FED`, `restored=0`):**

| Cell | Prompt `L` | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | Runs |
|---|---:|---:|---:|---:|---|
| **`xeb_p4096_bal_q8`** | `3,672` | `352.31` (`10,422.6`) | **`337.53` (`10,878.9`)** | **`1.0438×`** | `[[0, 352.12], [1, 337.56], [1, 337.51], [0, 352.5]]` |
| **`xeb_p4096_spd_q8`** | `3,672` | `339.54` (`10,814.6`) | **`325.44` (`11,283.4`)** | **`1.0433×`** | `[[0, 339.88], [1, 325.54], [1, 325.33], [0, 339.2]]` |
| **`xeb_p8192_bal_q8`** | `7,343` | `730.50` (`10,052.0`) | **`689.80` (`10,645.1`)** | **`1.0590×`** | `[[0, 730.97], [1, 688.05], [1, 691.55], [0, 730.03]]` |
| **`q4g_p4096_bal_q8`** | `3,672` | `446.53` (`8,223.3`) | **`430.62` (`8,527.2`)** | **`1.0370×`** | `[[0, 446.5], [1, 430.16], [1, 431.08], [0, 446.57]]` |
| **`q4g_p4096_spd_q8`** | `3,672` | `420.05` (`8,741.7`) | **`406.11` (`9,042.0`)** | **`1.0344×`** | `[[0, 420.27], [1, 405.98], [1, 406.23], [0, 419.84]]` |
| **`q4g_p8192_bal_q8`** | `7,343` | `930.65` (`7,890.2`) | **`887.79` (`8,271.1`)** | **`1.0483×`** | `[[0, 930.55], [1, 888.12], [1, 887.45], [0, 930.75]]` |
| `xeb_p4096_bal_f16` (control) | `3,672` | `347.70` (`10,561.0`) | `346.62` (`10,593.7`) | `1.0031×` | `[[0, 347.72], [1, 346.01], [1, 347.23], [0, 347.67]]` |

*(Prompt token lengths `L=3,672` and `L=7,343` are shown explicitly; `@@FED` internal timer matched `wall_ms` within `1.0 ms`.)*

- **Full EOF `B70_PROF=1` (`Bal q8_0`):**
  - **`xeb_p4096_bal_q8`:** `wall 175.915 → 168.984 ms/step (-6.93 ms/step, 99.9% busy)`; **`qsa_attn 21.324 → 14.122 ms/step (1.510×, 2,092.0 GB/s)`** (`#2 → #5` bucket!).
  - **`xeb_p8192_bal_q8`:** `wall 182.902 → 173.116 ms/step (-9.79 ms/step, 99.6% busy)`; **`qsa_attn 27.143 → 17.062 ms/step (1.591×, 2,066.7 GB/s)`** (`#1 → #4` bucket!).
  - **`q4g_p4096_bal_q8`:** `wall 221.014 → 214.179 ms/step (-6.84 ms/step, 99.1% busy)`; **`qsa_attn 20.942 → 13.902 ms/step (1.506×, 2,125.0 GB/s)`**.
  - **`q4g_p8192_bal_q8`:** `wall 227.951 → 217.432 ms/step (-10.52 ms/step, 99.0% busy)`; **`qsa_attn 27.018 → 16.870 ms/step (1.602×, 2,090.1 GB/s)`**.

---

## 2. Track B — Strict Prefill JSON Quality Gate (`#619`)
- **Author:** Kimi K3.2 Flash `high` (`~3 min`, zero C++ edits)
- **Auditor:** Gemini 4 Carbon Pro (`432ae0f0`) — **`GO-WITH-FIXES`** (`0` P0, `2` P1 applied, `6` P2)
  - Applied nested `<think>` depth tracking, trailing unclosed-`<think>` check only on JSON parse failure (valid JSON strings containing `"<think>"` pass), raw JSON with ```` ``` ```` allowed when `allow_single_fence=True`, `TypeError` guards on `text`/`retrieval_needles`, `surrogatepass` SHA-256 hashing, verbatim post-`</think>` whitespace, package-import and empty-summary tests.
- **Files:** `arcane/benchmarks/prefill_quality_gate.py`, `arcane/benchmarks/test_prefill_quality_gate.py`, `.github/workflows/repository-hygiene.yml`.
- **Verification:** **`66/66`** tests OK in `arcane/benchmarks` (`22` new + `44` `test_qualify_wide_tasks`); **`22/22`** repo-root import OK.

---

## 3. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
*(Note: `--slots 32` wide mode uses `launch_qsa_attn_wide`, not flat `qwen4_qsa_int8` — bringing INT8 XMX attention to wide mode is a Wave-26Q lead.)*

| Cell | Out tok/s | Prefill tok/s | Uncached PF tok/s | Hit % | TTFT p50 / p95 ms | ITL p50 / p95 ms | Err | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `xeb_6x1_shared` `C=96` | `1,880.4` | `96,137.0` | `22,917.9` | `76.2%` | `5,317 / 6,524` | `23.5 / 91.5` | `0` | `0` |
| `xeb_6x1_indep` `C=48` | `718.6` | `30,244.8` | `30,244.8` | `0.0%` | `9,729 / 11,199` | `20.8 / 23.2` | `0` | `0` |
| `q4g_6x1_shared` `C=96` | `1,836.2` | `97,433.0` | `21,482.4` | **`78.0%`** | `5,081 / 5,814` | `25.1 /` **`78.0` (ATH!)** | `0` | `0` |
| **`q4g_6x1_indep` `C=48`** | **`688.3` (ATH!)** | **`28,865.7` (ATH!)** | **`28,865.7`** | `0.0%` | **`10,972` (ATH!)** `/ 12,015` | `21.5 / 26.2` | `0` | `0` |

---

## 4. Next Wave (Wave-26Q) Leads
1. **`UD-Q4_K_XL` `mtp_eh` (`10.6–11.2 ms/step`, `942` launches!) + `mtp_layer` (`~4.3 ms/step`, `360` launches):** Still `~53%` of all `UD-Q4_K_XL` launches (`blk.40` `Q5_K` `eh_proj` falling through `select_cfg` to `M=8`).
2. **Wide `--slots 32` `qsa_attn` INT8:** Extend Wave-26P's `2.34×` INT8 XMX sparse/dense QSA approach to `wide` prefill/decode so `6×1` HTTP swarms pick up the same win.
3. **`hc_combine` (`21.6–21.8 ms/step`, `555 GB/s`, now `#1` bucket on `XeBit4` prefill!)** & **`gdn_step` (`11.6 ms/step`)**.
4. **C++ bug backlog:** `#611` (DeepSeek V4.1 MXFP4 down stripe), `#612` (Inkling wide Q8 vs Q4 KV handshake), `#614` (Dynamic Muse `--print-dispatch` DFlash-2 draft check).
