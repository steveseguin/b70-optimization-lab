# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2T Receipt

models: opus=fa2-q8-s8-v2 kimi=k3.1-pro(exact-team-w-hoist-reverted)+k3.2-flash(o200k-recall+runner+receipts) astra=xhigh-cumul-2r-2t carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31)
- **Title:** `FA2-128` `Q8 S8 V2` Inner-Loop Optimization (`B70_MUSE_FA2_Q8_S8_V2=1` default / `0` = Wave-2P rollback) + Folded 2R–2T Audit Fixes (`muse_tu.o` ONLY); Track B1 `ExactTeam` `w`-hoist Reverted Cleanly
- **Base HEAD:** `60df87dcea` (Wave-2S) (full `60df87dceadcb856c1b73fffb872bb4651a36b24`)
- **Final binary:** `44e60cae70b412e1244480432070322b0d359e619aae4b08c2da399c19c52b70` (`246M`, exact `257107160` bytes, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical)
- **Scope (`muse_tu.o` ONLY for `b70_engine`):** strictly 2 files, both modified in `git diff --stat` (`2 files changed, 609 insertions(+), 17 deletions(-)`): `arcane/src/models/muse_glimmer_fa2_128.hpp` (`398` lines changed) and `arcane/tests/test_muse_2p_q8_kv_s8_dpas_gpu.cpp` (`228` lines changed). Zero edits to `arcane/include/**` or `deepseek41_*.hpp`. Contracts preserved: `--kv f16` default, `--mode lossless` 100% `0-ULP`, Q4_K Meta untouched, `MuseLayerKvDesc` 7-field ABI untouched, `B70_MUSE_WIDE_TREE=0` default unchanged (`0 B` extra default VRAM). Track B1 `ExactTeam` `w`-hoist left zero files in the final diff.
- **Structured receipt:** [muse-glimmer-1x-wave2t.json](muse-glimmer-1x-wave2t.json) (prior wave: [muse-glimmer-1x-wave2s.md](muse-glimmer-1x-wave2s.md) / [muse-glimmer-1x-wave2s.json](muse-glimmer-1x-wave2s.json)).

## Track A — `FA2-128` `Q8 S8 V2` Inner-Loop Optimization (Opus 5.6)

- **File:** `arcane/src/models/muse_glimmer_fa2_128.hpp`; runtime switch `B70_MUSE_FA2_Q8_S8_V2=1` default (`=0` rolls back to Wave-2P).
- **Changes:**
  1. **1 vector div replacing 8 scalar divs** in P quantization (`14.2 → 12.6 ms` alone at `65536`).
  2. **Q SLM reads `16 → 8`** (`g`-outer).
  3. **Overlapped `b[0]`/`b[1]` V loads** (`~8%`).
  4. **16-byte-row scale fast path + `Ksc`/`Vsc` byte-offset prefetch** (`~4–6%`).
  5. **Single whole-tile mask branch.**
- **Honestly rejected:**
  - `H_WG=16` (no gain / `-3%` at `65536`).
  - Per-row `q_step` (worse on outliers + `5%` slower at `65536`).
  - `g`-unroll (thread buffer).
  - Cache hints / pipelined K loads (no gain).
- **Correctness / codegen invariants:** **bit-identical to `V2=0`**, `128 GRFs`, `0/0/0` spills (`spills/private/thread_buffer = 0/0/0`).

### Pre-Audit Standalone Card-0 ABBA (`{32,2}`, `M=512`, 15 rounds)

| Position | `V2=0` (ms) | `V2=1` (ms) | FP16 (ms) | Speedup vs `V2=0` | Speedup vs FP16 |
|---|---:|---:|---:|---:|---:|
| `pos=16384` | `4.014` | `2.853` | `3.466` | `1.407x` | `1.215x` faster than FP16 |
| `pos=65536` | `15.733` | `11.483` | `13.299` | `1.370x` | `1.158x` faster than FP16 |

### Post-Audit Standalone (`-DB70_MUSE_2T_FA2_ONLY`)

- **Zeinfo & gates:** `images=2 kernels=7 spills=0 private=0 tb=0`; `--only gqa` rejected; `refuse` **PASS**; `fa2` **64/64**, `fa2v2` **151/151**, `poison` **429/429**; `SKIPS=0`, `failures=0`.
- **5-round `bench_muse` cold-DRAM timings (`us`):**

| Position | `V2=0` (us) | `V2=1` (us) | FP16 (us) | Ratio vs `V2=0` | Ratio vs FP16 |
|---|---:|---:|---:|---:|---:|
| `pos=16384` | `3981.51` | `2833.15` | `3447.09` | `1.405x` | `1.217x` |
| `pos=65536` | `15653.88` | `11507.49` | `13190.18` | `1.360x` | `1.146x` |

## Track B1 — `ExactTeam` `w`-Hoist / `x`-Reuse (Kimi `k3.1-pro`, `kimi-code-global/k3.1-pro`) — **REVERTED CLEANLY**

- **Verdict:** Reverted cleanly after failing the honest **`>= +3%` `M=256` ROI gate**. Pre-revert verification passed (`2074/2074 memcmp==0`, `0/0/0` spills, LPG OK); **post-revert baseline `1073/1073`** restored, leaving `0` files in the final Wave-2T diff.
- **Hoist-only `M=256` timings:**

| Kernel | Baseline (us) | Hoist-only (us) | Delta |
|---|---:|---:|---:|
| `gate_up` | `1312.10` | `1314.35` | `-0.17%` |
| `gate_up2` | `2554.25` | `2467.43` | `+3.52%` |
| `down_q5k` | `1570.33` | `1584.52` | `-0.90%` |
| `down_q6k` | `1521.76` | `1501.31` | `+1.36%` |
| `qkv_gate` | `425.94` | `424.16` | `+0.42%` |
| `wo_q6k` | `308.02` | `309.56` | `-0.50%` |
| `wo_q8p` | `297.12` | `299.37` | `-0.75%` |

- **Hoist + `x`-reuse:** `down_q6k -24.59%`, `wo_q6k -5.71%`, `gate_up -0.44%`, `gate_up2 -1.43%` — fails the ROI gate, so the prototype was dropped rather than shipped on a single-kernel outlier.

## Track B2 — Offline Exact Byte-Level BPE `o200k` Recall Gate (Kimi K3.2 Flash Sidecar)

- **Source:** `/tmp/w2t_o200k_recall.json` (`Wave-2T Track B2 offline Muse o200k-style BPE shortlist recall check`, `runtime_s=28.546`).
- **Methodology:** Exact byte-level BPE (`model='gpt2'`, `pre='inkling2'` = GPT-4o collapsed regex mirrored 1:1 from `arcane/include/loaders/tokenizer.hpp`; `tokens`/`token_type`/`merges` from GGUF header metadata only — header stopped at `13,080,341` bytes into a `21.78 GB` file; **no tensor info/data or GPU touched**; heldout streams verified **byte-exact roundtrip**). Frequency ranks computed on a balanced disjoint train pool (`519,912` tokens/domain); heldout uses disjoint files (code/prose) and disjoint RNG seeds (`20261226` vs `20261227`). Band model `16` tokens/band (`tok/16`), `max_extra_bands=512` (`200000`/`200016` preloaded → at most `510` extra context bands per reset window), `ctx` windows `4096`/`16384`, target `512` tokens.
- **At `K=30,720` (`1,920` bands), domain order `code` / `math_numeric` / `prose`:**

| Ranking method | No-context token recall | `ctx16384` union token recall |
|---|---|---|
| **Token-row permutation** (`freq_token_topk`, `o200k` corpus freq) | **`98.24% / 99.99% / 99.11%`** (exact `98.2448 / 99.9874 / 99.1131`) | **`99.27% / 99.99% / 99.22%`** (exact `99.2719 / 99.9874 / 99.2176`) |
| Contiguous prefix (`[0..K)`, identical to `bpe_merge_order`) | `89.48% / 87.80% / 83.24%` | `96.26% / 99.08% / 90.75%` |
| 16-ID band-only permutation (`freq_band_topkbands`) | `92.74% / 97.63% / 88.96%` | `96.71% / 99.50% / 92.20%` |
| Inkling-2 `dsp-vocab-freq.txt` cross-vocab control | `56.43% / 61.72% / 45.73%` (range **`45.7–61.7%`** across domains) | `86.62% / 94.70% / 74.36%` |

- **Why `bpe_merge_order` == contiguous prefix:** IDs `0..255` are the 256 single-byte tokens and IDs `256..199999` are emitted in exact merge-rank order — Muse's `o200k` token-ID order is already tokenizer-training BPE merge-frequency order. The `+8.8` to `+15.9` pp no-context gain of token-row permutation comes from **corpus token-count frequency reordering**, not merge-rank reordering. Permuting whole 16-ID bands (`freq_band_topkbands`) recovers much less (`92.74%/97.63%/88.96%`) because low-frequency neighbors dilute high-frequency tokens.
- **Caveats recorded honestly:**
  - `arcane/share/dsp-vocab-freq.txt` is **Inkling-2**, NOT Muse `o200k` (`199,989` of the first `200k` IDs differ; `notes/2026-12-18-muse-glimmer-15-integration-design.md`) — used strictly as a cross-vocabulary negative control.
  - Realizing token-granular `freq_token_topk` in `df2_head_topk` requires permuting head rows by frequency and mapping context tokens through an inverse permutation table on host before banding (see Wave-2U Rank #1 below).
  - Context extra-band union is modeled with FIFO first-seen admission (`record_df2_token` never evicts until reset, `<=512` total extra bands); a larger context window (`16384` vs `4096`) can slightly *lower* context-union recall (e.g., contiguous prose `91.80% → 90.75%`) once early context bands fill the `512`-band budget before recent local bands are seen. Live context also includes draft/anchor tokens, so live context recall may differ slightly.

## Env Knobs & Defaults

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_FA2_Q8_S8_V2` | `1` (`FA2-128` `Q8 S8 V2` inner-loop improvements ON) | `=0` rolls back to Wave-2P `V2` path; `V2=1` output is bit-identical to `V2=0` |
| `B70_MUSE_WIDE_TREE` | `0` (unchanged) | `wide_rows_ = 0` by default → `0 B` extra VRAM |
| `--kv` / `--mode` | `f16` / lossless 100% `0-ULP` | Unchanged; Q4_K Meta and 7-field `MuseLayerKvDesc` ABI untouched |

## Spill & Binary Gates (`arcane_zeinfo.py --baseline Wave-2S Wave-2T`)

- **Dual-installed binary** (`44e60cae…`, `246M` at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`):
  - `images=62`, `kernels=5825` (`+2` vs Wave-2S `5823`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)`
  - `new_or_changed=[]`

## Standalone GPU Verification & Syntax

- **Post-audit FA2-only standalone (`-DB70_MUSE_2T_FA2_ONLY`):** `zeinfo images=2 kernels=7 spills=0 private=0 tb=0`; `--only gqa` rejected; `refuse` PASS, `fa2` `64/64`, `fa2v2` `151/151`, `poison` `429/429`, `SKIPS=0`, `failures=0`.
- **Track B1 gates before clean revert:** `2074/2074 memcmp==0`, `0/0/0` spills, LPG OK.
- **Post-revert baseline:** `1073/1073` (`ExactTeam` baseline restored byte-exact).
- **Syntax:** `SYN_EXPLICIT_LPG_OK`.

## Dual Read-Only Audits (`0` `icpx`/`ocloc` running during audits)

- **Carbon Pro (`1660a9dc`):** `PASS` (`0 P0 / 0 P1 / 5 P2 / 4 info`).
- **Codex Astra 6.3 `xhigh` cumulative `2R–2T` sweep:** `FIX-FIRST` (`0 P0 / 1 P1 / 6 P2 / 3 info`) — re-run clean after false-positive filter on first attempt.
- **Folded in Wave-2T (strictly 2 files):**
  1. **Astra P1 #1:** `ROW==16 n_kv_heads==2` throw guard in `submit_fa2_128_q8_s8_v2`.
  2. **Astra P2 #1:** `denom.merge(1.0f, !live)` before `255.0f/denom`.
  3. **Astra P2 #2 + Carbon P2 #4:** `strcmp(v,'0')!=0` env comparison.
  4. **Astra info #2:** `OPT==0` `static_assert`.
  5. **Astra info #3:** `kGuardFloats * sizeof(float)` byte-size expression.
  6. **Carbon P2 #1:** `{32,2}` `fcases`.
  7. **Astra P2 #5 + Carbon P2 #2:** key `203` + separated K/V + `-Inf`/`-0.5`/`-0.0`/subnorm + victim checks + env default check.
  8. **Astra P2 #6 + Carbon P2 #3:** `--only` group validation.
- **Deferred to Wave-2U:**
  - **Astra P2 #3:** `graph.hpp` `B70_MUSE_UNIFORM_Q4K=0` theoretical Q4_K V2 eligibility.
  - **Astra P2 #4 / Carbon P2 #5:** `gqa16_decode.hpp` `WIDE=false` narrow Wave-2K fallback NaN propagation.

## Live Card-0 Verification (`/tmp/wave2t_live.json`, log `/tmp/w2t_live.log`)

- **Verdict:** `WAVE2T_LIVE_ALL_PASS` — `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Correctness & hygiene:** **13/13 cases ran with `error=null`, `0` total `sha_mismatches`, `0` `new_gpu_faults`**; `load_s` across all 13 cases was **`7.26–8.26 s`** (`plain_ll` `7.26 s`).
- **Sections:** `all_q8_8k`, `hyb_64k_p16k`, `regression`, `safety` (`effort=low`, `B70_PROF=1`).

### Hybrid 64K (`hyb_64k_p16k`, `ctx=65536`, `mode=speed`, `HYBRID_KV=1`, `Q8_KV_S8_DPAS=1`, `V2` ABBA `0 → 1 → 1 → 0` vs `f16` ref)

| Job (`n`) | Arm | `P` (`tok/s`) | Prefill ms | Prefill attn ms | `D` (`tok/s`) | Decode attn ms | Wall ms | `tok/step` | SHA12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P16384` (`n=64`) | `V2=0` | `1840.3215` | `8903.055` | `44.753` | `78.375` | `3.465` | `50.6285` | `4.2` | `da6ccdc960d7` |
| `P16384` | `V2=1` | **`1878.5275`** | `8721.76` | **`37.049`** | `78.18` | `3.499` | `50.751` | `4.2` | **`da6ccdc960d7`** |
| `P16384` | `f16_ref` | `1862.093` | `8798.7` | `40.538` | `86.074` | `3.063` | `49.341` | `4.5` | `bb105f9acf2e` |
| `P32768` (`n=32`) | `V2=0` | `1696.147` | `19319.31` | `72.4715` | `114.856` | `5.028` | `51.9335` | `6.2` | `8c99cc66fba5` |
| `P32768` | `V2=1` | **`1755.667`** | `18664.135` | **`58.1935`** | `114.3305` | `5.156` | `52.18` | `6.2` | **`8c99cc66fba5`** |
| `P32768` | `f16_ref` | `1741.82` | `18812.51` | `64.28` | `153.008` | `3.141` | `48.394` | `7.75` | `4a676f9dce4c` |

- **Overall 2-job means:** `V2=0` mean P `1768.2342` / mean D `96.6155` → `V2=1` mean P **`1817.0972`** / mean D `96.2553`; `f16_ref` mean P `1801.9565` / mean D `119.541`.
- **ABBA `V2=1 / V2=0` summary:**
  - Prefill `tok/s` ratio: `P16384 1.0208` (`+2.08%`), `P32768 1.0351` (`+3.51%`).
  - Prefill ms delta (`1 − 0`): `P16384 -181.3 ms` (`8903.055 → 8721.76`), `P32768 -655.18 ms` (`19319.31 → 18664.135`).
  - Prefill attention ms (`job_means`): `P16384 44.753 → 37.049 ms`, `P32768 72.4715 → 58.1935 ms` — both **below FP16 KV** (`40.538` and `64.28 ms`).
  - Decode `tok/s` ratio: `P16384 0.9975`, `P32768 0.9954` — decode is neutral (`±0.5%` noise, `n=64/32` short decode windows; speculative draft trajectory `tok/step` differs slightly from FP16, `4.2` vs `4.5` and `6.2` vs `7.75`, which is why `f16_ref` mean D is higher on this greedy `spec=0` speed run — FP16 `SHA12`s `bb105f9acf2e`/`4a676f9dce4c` are KV-dtype-dependent, **not** a lossless contract).
- **`V2=1` BEATS FP16 KV prefill at both positions with bit-identical SHAs to `V2=0`:**
  - `P16384`: **`1878.5275` vs FP16 `1862.093 tok/s`** (`ratio = 1.0088`, `+0.88%`) — SHA12 `da6ccdc960d7` == `V2=0`.
  - `P32768`: **`1755.667` vs FP16 `1741.82 tok/s`** (`ratio = 1.0079`, `+0.79%`) — SHA12 `8c99cc66fba5` == `V2=0`.
  - This closes the Wave-2P `pos=65536` prefill gap noted in Wave-2S (`17.29 ms` Q8 S8 vs `13.28 ms` FP16 standalone → now `11.48 ms` vs `13.30 ms` standalone, and E2E prefill above FP16).
- **FP16 preflight:** `fits_comfortably=true`, `historical_fit_evidence_ok=true`, `ran=true` (`f16_global_kv_mib=832.0` vs `q8_global_kv_mib=442.0`, `extra_kv_mib_vs_hybrid_q8=390.0`); engine enforces live free-memory + reserve checks (`opt_out_env=W2T_F16_REF=0`).

### All-Q8 8K (`all_q8_8k`, `ctx=8192`, `kv=q8_0`, `HYBRID_KV=0`, `Q8_KV_S8_DPAS=1`)

| Job (`n`) | `V2=0` P (`tok/s`) | `V2=1` P (`tok/s`) | P ratio `1/0` | Prefill ms delta (`1−0`) | Prefill attn ms `0→1` | `V2=0` D | `V2=1` D | SHA12 (identical `0==1`) |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `P2048_prose` (`64`) | `1942.4765` | `1959.474` | `1.0088` | `-9.09` | `17.4135 → 13.0025` | `67.303` | `67.2935` | `bc6fd291494c` |
| `code` (`256`) | `1562.949` | `1570.797` | `1.005` | `-0.61` | `2.3765 → 1.874` | `93.516` | `93.4815` | `7d2bb08af427` |
| `math` (`256`) | `1660.3595` | `1670.285` | `1.006` | `-0.73` | `2.707 → 2.1035` | `170.21` | `169.997` | `137ea453dd44` |
| `prose` (`256`) | `1512.674` | `1517.579` | `1.0032` | `-0.39` | `2.3725 → 1.84` | `62.894` | `62.897` | `45696c80816d` |

- **Overall means:** mean P `1669.6147 → 1679.5338 tok/s`, mean D `98.4808 → 98.4172 tok/s` (decode ratios `0.9999 / 0.9996 / 0.9987 / 1.0` — flat). Every prompt's `SHA12` is identical between `V2=0` and `V2=1` (`sha_mismatches=[]`). Prefill attention drops most on the `P2048` attention-dominated chunk (`17.4135 → 13.0025 ms`).

### Regression Cases (`plain_ll` 5/5 exact, `df2_ll_s3` 3/3 exact, speed & balanced)

- **`plain_ll` (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.26 s`, mean D `22.421`): `5/5` SHA12s exact** (identical to Wave-2R/Wave-2S golden lossless hashes):

| Job | `P` (`tok/s`) | `D` (`tok/s`) | `n` | `wall` (ms) | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `553.804` | `22.418` | `256` | `40.216` | `dfddca5525e4` |
| `math` | `683.852` | `22.426` | `256` | `40.184` | `6b8fa94bc693` |
| `prose` | `631.623` | `22.419` | `256` | `40.188` | `2876ef1b54c0` |
| `P2048_prose` | `797.918` | `28.427` | `4` | `42.047` | `72bbf20b2ce6` |
| `P4096_prose` | `782.106` | `21.07` | `1` (`eos=true`) | `42.774` | `e3e04cea2f5e` |

- **`df2_ll_s3` (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=True`, `spec=3`, `load_s=8.2 s`): `3/3` SHA12s exact `0-ULP`**, mean D **`51.177`**:

| Job | `P` (`tok/s`) | `D` (`tok/s`) | `wall` (ms) | SHA12 |
|---|---:|---:|---:|---|
| `code` | `551.627` | `51.675` | `51.599` | `dfddca5525e4` |
| `math` | `656.666` | `61.334` | `51.69` | `6b8fa94bc693` |
| `prose` | `601.303` | `40.522` | `51.703` | `2876ef1b54c0` |

| Case | Mode & env | `load_s` | `code` D (`P`) | `math` D (`P`) | `prose` D (`P`) | Mean D | SHA12 (`code / math / prose`) |
|---|---|---:|---|---|---|---:|---|
| `df2_spd_wide_adapt_112` | `speed` (`WIDE_TREE=1, WIDE_ADAPT=1, RATIO=1.12`) | `8.17` | `113.272` (`1100.187`) | `177.487` (`1690.561`) | `62.605` (`1509.814`) | `117.788` (`wall 51.5083 ms`) | `623da30ffc15 / 6e2c398b7abd / b463b681a54c` (== Wave-2S `df2_spd_wide_adapt_112`) |
| `df2_bal_m16` | `balanced` (`WIDE_TREE=0`) | `8.16` | `97.8` (`1165.386`) | `185.393` (`1665.85`) | `59.692` (`1532.176`) | `114.295` (`wall 47.536 ms`) | `449dd4dd1a13 / 6b8fa94bc693 / 8f11167316bf` (== Wave-2S `df2_bal_m16`) |

### Safety

- **`O mode` sequence `0/1/0/2/0` ×5 all `14e42e803951`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`), `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `safety.ok=true`, `safety.new_gpu_faults=0`, `TOTAL_NEW_GPU_FAULTS=0`.

## Next (Wave-2U Design Scout Preview — Carbon Pro `a04480bd`)

1. **Rank #1 — `df2_head_topk` token-row permutation shortlist (Option B):** `-1.45 to -1.50 ms/step` = **`+2.9–3.3%` E2E incl. `0-ULP` `df2_ll`**, `0 B` default VRAM — directly enabled by Track B2's `o200k` recall gate (`98.24%/99.99%/99.11%` at `K=30,720` vs contiguous `89.48%/87.80%/83.24%`).
2. **Rank #2 — GQA16 Q8 S8 V2:** reuse `q8s8v2::tile<16,0>` — **`+2.0%` @ 32K**, **`+3.8–4.0%` @ 64K**, **`+11–13%` @ 256K**, `0 B` extra VRAM.
3. **Rank #3 — `muse_glimmer_sample.hpp` 1-wait fused sampler:** **`+1.6–2.2%`** sampled chat.
4. **Debunked (do not spend Wave-2U time on):** `df2_ffn` (`92–94%` DRAM floor already), `df2_conv_proj`, DDTree CPU overhead, and the `22 ms` prefill gap (**Run-1 cold JIT only**).
