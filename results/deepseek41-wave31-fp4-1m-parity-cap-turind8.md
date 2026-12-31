# DeepSeek-V4.1-Flash `#668` Final Proof — Paired `1M` `f16` vs `fp4`, Capacity Crossover & `64K G128` (`6x B70 EP6`)

- **Verdict:** **`PASS_BIT_EXACT_1M_AND_64K_G128_KEEP_F16_DEFAULT`** (`--kv f16` remains default & mandatory in Lossless; `--kv fp4` opt-in for Balanced/Speed)
- **Host / GPU:** `steve-TURIND8-2L2T` — `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03/23/43/83/a3/e3:00.0`)
- **Timestamp (UTC):** `2026-12-30T19:12:53Z`
- **Repo HEAD:** `8d59cdc667d2b049a2fa8ebc87810666ccde3aca` (zero engine/server edits, zero C++ compiles)
- **Pinned Assets:**
  - Engine: `b70_engine (post-W75M5F dfe0b2a829)` — `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
  - DSpark Draft: `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` — `adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887`
  - Model Shard 1 (1 MiB prefix): `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` — `9200f0abe68dcf16222842c00d8a2b663f523801eb27f3abf2a2cb051212788d`
  - Engram (1 MiB prefix): `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` — `f6f573a53d29344808e226f89ed14dcca3fc1f7bd34f3b74fe4255ab63c0fd9b`

## 1. Paired `1,000,000`-Token Control (`--ctx 1048576 --spec 0 --mode balanced`)

Identical prompt (`needle_1m`, `1,000,000` tokens, `prompt_ids_sha256=06b6a254d9a59429...`, needle **`POLARIS-8841-Z5`** @ `0.5000` depth, decoys ignored):

| KV | Loaded (GiB) | `min_free` (GiB) | Prefill (ms / t/s) | Decode (ms / t/s) | Answer | EOS | `gen_sha256` | Exact vs Partner |
|---|---:|---:|---:|---:|---|---|---|---|
| **`f16` (control)** | 164.29 | 3.809 | 433,969.67 / 2,304.31 | 544.53 / 14.69 | `POLARIS-8841-Z5` | `True` | `5c9e36d53bf9` | **`True` (`first_diff=None`)** |
| **`fp4` (`8d59cdc6`)** | **160.23** | **4.711** | 449,660.13 / 2,223.90 (`-3.49%`) | **484.42 / 16.51** (**`+12.39%`**) | `POLARIS-8841-Z5` | `True` | `5c9e36d53bf9` | **`True` (`first_diff=None`)** |

- **Bit-exact 1,000,000-token parity:** `f16 == fp4` on all `8/8` tokens `[87127, 2271, 2907, 15, 20398, 19, 22765, 23]` (`sha=5c9e36d53bf90999e1c8938ea9b9f647d2f5b802d3047448da5beb8f4f89cf4b`).
- **`fdinfo` populated post-prefill (GiB):**
  - `f16`: `r0=27.455, r1=26.912, r2=27.093, r3=27.874, r4=27.664, r5=28.089`
  - `fp4`: `r0=27.004, r1=26.461, r2=26.642, r3=26.972, r4=26.762, r5=27.187`
- **Delta:** `fp4` saves **`4.06 GiB`** total (**`+0.902 GiB`** on `r5`), runs **`-3.49%`** prefill, and **`+12.39%`** faster `1M` decode.

## 2. Exact Usable Capacity Crossover (`8` Ready-Only Probes, `--mode balanced`)

| Probe | `--spec` | Requested `ctx` | Actual `ctx` | Clamped? | Loaded (GiB) | `min_free` (GiB) |
|---|---:|---:|---:|---|---:|---:|
| `s5_512k_f16` | 5 | 524,288 | 524,288 | False | 169.41 | 2.587 |
| `s5_512k_fp4` | 5 | 524,288 | 524,288 | False | 167.38 | 3.038 |
| `s5_1m_f16` | 5 | 1,048,576 | 1,048,576 | False | 172.22 | 1.962 |
| `s5_1m_fp4` | 5 | 1,048,576 | 1,048,576 | False | 168.16 | 2.864 |
| `s0_1p5m_f16` | 0 | 1,572,864 | 1,048,576 | True | 164.29 | 3.809 |
| `s0_1p5m_fp4` | 0 | 1,572,864 | 1,048,576 | True | 160.23 | 4.711 |
| `s0_2m_f16` | 0 | 2,097,152 | 1,048,576 | True | 164.29 | 3.809 |
| `s0_2m_fp4` | 0 | 2,097,152 | 1,048,576 | True | 160.23 | 4.711 |

- **Honest hardware conclusion:** `cfg.max_ctx_train` hard-clamps `1.5M` (`1,572,864`) and `2M` (`2,097,152`) to `actual_ctx=1,048,576`. On `6x B70 EP6` at `slots=1`, **both `f16` and `fp4` natively admit the full `1M` trained context even with DSpark `--spec 5`** (`f16` `min_free=1.962 GiB` vs `fp4` `2.864 GiB`). `fp4`'s real advantage is **multi-slot KV capacity (`-4.06 GiB` total / `+0.902 GiB` on `r5` per `1M` KV tokens)**, **`+12.39%` faster `1M` decode**, and **`3.37x` faster host-cache restore** (see v1 receipt).

## 3. Long-Output Structured Summary Check (`64K`, `G128`, `--spec 5`, `--mode balanced`)

- Prompt: `summary_64k_g128` (`64,000` tokens, `prompt_ids_sha256=3a8dac6fc3241a38...`, 3 `[ACTIVE]` incidents + 1 `[FALSE_ALARM]` decoy + mitigation note).
- **Parity:** **`128/128` tokens 100% bit-exact (`f16 == fp4`, `first_diff_idx=None`, `sha=46d4b07bd04e...`)**!
- **Metrics:**
  - `f16`: PF `3622.60 t/s`, dec `107.07 t/s` (`1195.44 ms`), DSpark **`72.3%`** (`99/137`, `4.54 tok/step`, `rej=0`), rubric **`13/17`** (`G128` length-capped before bullets 4–5, decoy ignored).
  - `fp4`: PF `3524.49 t/s` (`-2.71%`), dec **`109.59 t/s`** (`+2.35%`, `1167.99 ms`), DSpark **`73.3%`** (`99/135`, `4.54 tok/step`, `rej=0`), rubric **`13/17`** (identical output).
- Full 128-ID arrays and decoded Markdown incident report text are stored verbatim in the companion JSON.

## Hygiene

- **RAM guardrail (`>= 3500 MiB` pre-launch):** `ctrl_1m_f16` before/min/after = **`7729.9 / 2633.3 / 7798.6 MiB`** (`21.9 GiB` swap free).
- **Kernel GPU faults (`journalctl -k --after-cursor`, broad case-insensitive regex):** `14 -> 14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (restricted: Operation not permitted).
- **Orphans:** `0` engine/server processes remaining.
- **Source repo:** clean and untouched (`0` modifications, `0` C++ compiles).
- **Forbidden host path leaks:** `0`.
