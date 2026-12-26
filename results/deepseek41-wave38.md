models: opus=W38 kimi=W38 astra=W38 carbon=W38

# DeepSeek-V4.1 Wave-38 Live Gate Receipts (`6x B70 EP=6`)

- **Overall receipt gate:** **PASS** (`ok=True`; live gate reported `ok=True`)
- **Stamp:** `models: opus=W38 kimi=W38 astra=W38 carbon=W38`
- **Campaign start / elapsed:** `2026-12-26 17:22:31` / 1150.19 s
- **New binary:** `/home/steve/b70-optimization-lab/arcane/build/b70_engine` sha256 `4aea605a409086bfa7fb0c0f867f9652490e7d8d6361bc606fcd7f2537f8b817`
- **Baseline binary (W37):** `/tmp/w37_b70_engine.bak` sha256 `5103f44945d121f28265ab8d6209f8201da92a8e20a513017127fdd7c0fb07b0` (W37 baseline binary (/tmp/w37_b70_engine.bak))
- **New `HostCacheKey` bits vs `96039ba09e`:** `0` (required `0`)
- **Host RAM / cache policy:** `B70_MIN_MEM_GB=3`, `B70_HOST_CACHE_MB=0` on every stage; `MEM_TIGHT_NOTE` when `mem_avail_min_gb < 0.50` GiB; `safety_ok=False` when `< 0.15` GiB.
- **Missing data policy:** stages/metrics absent from `gate_all.json` render `n/a` / `Not run / not present` with **no rows fabricated**, and `overall ok=False`.

## Stage sub-gates and safety

| Stage | Present | Live `ok` | Receipt sub-gate |
| --- | --- | --- | --- |
| `bal_ramp256_abba` | PASS | PASS | PASS |
| `bal_row_cone_quality_gate` | PASS | PASS | PASS |
| `slots1_longctx_fp4_regime` | PASS | PASS | PASS |
| `s128_indep_fp4_control` | PASS | PASS | PASS |
| `ll_prefill_parity` | PASS | PASS | PASS |
| `slots1_parity` | PASS | PASS | PASS |

- All server/probe arms `safety_ok`: **PASS** (flags all true: `True`)
- `TOTAL_NEW_GPU_FAULTS=0`, `dmesg_fault_delta=n/a`, `fault_sig_count` sum=`0`, `WARN` total=`0`, unexpected `WARN` sum=`0`
- Skipped arms/stages recorded: `0`; `stage_errors`: `{}`; `fatal_error`: `None`

## `MEM_TIGHT_NOTE` lines (`mem_avail_min_gb < 0.50` GiB)

- `MEM_TIGHT_NOTE: mem_avail_min_gb=0.248 GiB < 0.50 GiB arm=bal_ramp256_abba_ramp1_a1 (transient host MemAvailable dip above 0.15 GiB OOM-danger floor; informational only, safety_ok not reduced by this dip when faults/WARNs are clean)`
- `MEM_TIGHT_NOTE: mem_avail_min_gb=0.227 GiB < 0.50 GiB arm=bal_row_cone_quality_gate_default (transient host MemAvailable dip above 0.15 GiB OOM-danger floor; informational only, safety_ok not reduced by this dip when faults/WARNs are clean)`

## 1. `bal_ramp256_abba` — Balanced `CONE_RAMP256` ABBA `1 -> 0 -> 0 -> 1` (f16 KV, row-cone default ON)

- Config: `slots=1 --ctx 32768 --kv f16 --mode balanced --spec 5`, `B70_HOST_CACHE_MB=0`, `BAL_ROW_CONE` unset (default ON); 256-token ring-dirtying warm-up + per-prompt `R` reset; `gen=8`.
- Speedup `0/1` convention: speedup 0/1 = (mean fed_ms at CONE_RAMP256=1) / (mean fed_ms at CONE_RAMP256=0) and tps speedup = (pf_tps at =0) / (pf_tps at =1); plain ms(0)/ms(1) also recorded.
- Mean `pf_tps` `ramp1=2950.77` vs `ramp0=2990.10` tok/s; mean speedup `0/1` tps=`1.0141`, ms=`1.0141`; `all_4_arms_ok=True`, `banner_matches_env_all=True`

| Length | fed ms ramp=1 | fed ms ramp=0 | pf tok/s ramp=1 | pf tok/s ramp=0 | speedup 0/1 (tps) | token exact vs ramp1_a1 | first divergence | ramp1 sha | ramp0 sha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P4096` | 1580.12 ms | 1536.47 ms | 2592.21 | 2665.85 | 1.0284 | PASS | none | `ff618dbf92cd` | `ff618dbf92cd` |
| `P8192` | 2795.47 ms | 2752.89 ms | 2930.46 | 2975.77 | 1.0155 | PASS | none | `908ba740b0dc` | `908ba740b0dc` |
| `P16384` | 5283.67 ms | 5246.61 ms | 3097.84 | 3119.73 | 1.0071 | PASS | none | `f1f6c64d4a07` | `f1f6c64d4a07` |
| `P32768` | 10291.07 ms | 10238.07 ms | 3182.57 | 3199.04 | 1.0052 | PASS | none | `712a56d75be5` | `712a56d75be5` |

- Token parity all exact: `True`, min token-match fraction: `1.0`.

## 2. `bal_row_cone_quality_gate` — 64K Needle `BLUE-COMET-7419` + Canonical Sanity (f16 KV)

- `default` arm `bal_row_cone` banner=`1` (`safety_ok=True`), `off` arm (`B70_DSV41_BAL_ROW_CONE=0`) banner=`0` (`safety_ok=True`). Exact substring `BLUE-COMET-7419` required in decoded output text.

### 64K needle (`~60K` filler tokens, depths ~15% / ~50% / ~85%)

| Depth label | default exact substring | off (`=0`) exact substring | default pf tok/s | off pf tok/s | default output text | off output text |
| --- | --- | --- | --- | --- | --- | --- |
| `needle_p15` (~15%) | PASS | PASS | 3189.20 | 3098.91 | `BLUE-COMET-7419` (exact match) | `BLUE-COMET-7419` (exact match) |
| `needle_p50` (~50%) | PASS | PASS | 3190.29 | 3095.51 | `BLUE-COMET-7419` (exact match) | `BLUE-COMET-7419` (exact match) |
| `needle_p85` (~85%) | PASS | PASS | 3191.04 | 3097.29 | `BLUE-COMET-7419` (exact match) | `BLUE-COMET-7419.` (exact match) |

- Needle exact counts: default `3/3`, off `3/3`.

### Canonical `code/math/prose` (`gen=192`) sanity

| Prompt | default gen tok/s | off gen tok/s | default output sha | off output sha | exact token match | token-match fraction | first divergence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `code` | 95.83 | 95.72 | `279925054f23a8a4` | `279925054f23a8a4` | PASS | 1.0000 | none/n/a |
| `math` | 139.64 | 139.66 | `7cab564b5ad49381` | `7cab564b5ad49381` | PASS | 1.0000 | none/n/a |
| `prose` | 86.89 | 86.92 | `032e79b59487a47b` | `032e79b59487a47b` | PASS | 1.0000 | none/n/a |

- Canonical min token-match fraction: `1.0`, completed default/off: `3`/`3`.

## 3. `slots1_longctx_fp4_regime` — Extreme Context Probe (**lossy FP4 KV — never presented as lossless**)

- **Precision label:** all rows below use `--kv fp4` (**lossy FP4 KV**). Decode/prefill tok/s and FP4 needle hits are reported verbatim and never claimed to be lossless or `0-ULP`. Clean VRAM/context refusals at 512K/1M are recorded with exact `rc` and `error` and do not by themselves fail the stage.

| Ctx | `ctx` | KV | boot ok | probe ok | clean refusal | `rc` | prompt tokens fed | decode tok/s | needle exact | `r0_free..r5_free` (GiB) | `min_free` (GiB) | `MemAvail_min` (GiB) | faults/WARNs (sig/unexp/total) | `safety_ok` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256K | 262144 | lossy FP4 KV | PASS | PASS | FAIL | `0` | 65584 (target filler 65536) | 29.19 | PASS | 4.95/5.57/5.39/5.18/5.39/4.97 | 4.95 | 0.640 | 0/0/0 | PASS |
| 512K | 524288 | lossy FP4 KV | PASS | PASS | FAIL | `0` | 32816 (target filler 32768) | 25.98 | PASS | 4.91/5.53/5.34/5.09/5.30/4.88 | 4.88 | 0.627 | 0/0/0 | PASS |
| 1M | 1048576 | lossy FP4 KV | PASS | PASS | FAIL | `0` | 16432 (target filler 16384) | 30.02 | PASS | 4.82/5.44/5.26/4.92/5.13/4.71 | 4.71 | 0.603 | 0/0/0 | PASS |

- `256K` (262144): `probe_ok=True`, `error=n/a`
- `512K` (524288): `probe_ok=True`, `error=n/a`
- `1M` (1048576): `probe_ok=True`, `error=n/a`
- Stage 3 summary: `ok=True`, `ctxs_not_completed=[]`. Lossy FP4 KV label applies to every probe above. *(Re-ran `--stages slots1_longctx_fp4_regime` after removing harmless `--spec 0` CLI flag at `/tmp/w38_live_gate.py:618`; initial run exited `rc=2` before boot: `--spec needs --draft <dspark.gguf>`.)*

## 4. `s128_indep_fp4_control` — 128 Independent Prompts (**lossy FP4 KV**), `EP_EARLY_SHEXP_MAX_M` unset

- **Precision:** **lossy FP4 KV** (`slots=128 --ctx 4096 --kv fp4 --mode balanced`, `B70_HOST_CACHE_MB=0`; never presented as lossless).
- `EP_EARLY_SHEXP_MAX_M` env=`<unset>` (unset so default `128` is exercised), startup banner `ep_early_sh_max=128`; distinct prompts `128`; completed `128/128`.
- `W128_med` = **102.52 ms**; decode `tok/s` = **1248.56** vs W37 reference **1248.78 tok/s** -> ratio **0.9998× (-0.02%)**.
- `MemAvail_min` = 3.306 GiB; `safety_ok` = `PASS`.

## 5. `ll_prefill_parity` — Lossless NEW vs W37 Baseline Strict `0-ULP` `4/4` (f16 KV)

- Config: `slots=1 --ctx 32768 --kv f16 --mode lossless --spec 5`, `B70_HOST_CACHE_MB=0`, `gen=8`; NEW vs W37 baseline `/tmp/w37_b70_engine.bak`: `0-ULP` `4/4` exact = **PASS** (`exact_count=4/4`, `arms_safe=True`, mean tps ratio `1.001`).

| Length | exact (`0-ULP` parity key) | sha equal | W37 base ms | NEW ms | W37 pf tok/s | NEW pf tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| `P4096` | PASS | PASS | 8358.14 | 8292.37 | 490.06 | 493.95 |
| `P8192` | PASS | PASS | 14843.33 | 14884.47 | 551.90 | 550.37 |
| `P16384` | PASS | PASS | 28370.61 | 28364.46 | 576.94 | 577.06 |
| `P32768` | PASS | PASS | 55577.49 | 55651.55 | 589.30 | 588.52 |

## 6. `slots1_parity` — Balanced Rollback / Default Banner + Lossless (f16 KV, `--spec 5`)

- Balanced rollback (`B70_DSV41_BAL_ROW_CONE=0` NEW vs W37 default-0): `0-ULP` `4/4` exact = **PASS** (`exact_count=4/4`, NEW `bal_row_cone` banner=`0`).
- Balanced default (`BAL_ROW_CONE` unset on NEW): banner `bal_row_cone`=`1` (`banner_ok=True`), 4 canonical runs completed: `True`.
- Lossless NEW vs W37: `0-ULP` `4/4` exact = **PASS** (`exact_count=4/4`, NEW `bal_row_cone` banner=`0`).

| Workload | rollback `0-ULP` exact | rollback NEW gen tok/s | W37 base gen tok/s | default NEW gen tok/s | default vs W37 token-match frac | lossless `0-ULP` exact | lossless NEW gen tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `code` | PASS | 93.84 | 93.85 | 93.80 | 1.0000 | PASS | 63.19 |
| `math` | PASS | 139.65 | 139.60 | 139.71 | 1.0000 | PASS | 89.76 |
| `prose` | PASS | 86.94 | 86.98 | 86.99 | 1.0000 | PASS | 56.07 |
| `P2048` | PASS | 92.54 | 92.53 | 92.64 | 1.0000 | PASS | 66.93 |

## Optional kernel `zeinfo`

- `zeinfo` sha256 `4aea605a409086bfa7fb0c0f867f9652490e7d8d6361bc606fcd7f2537f8b817`, images `64`, kernels `5957`, spills `6`, `private_kernels=21`, `thread_buffer_kernels=33` (reported verbatim from `/tmp/w38_zeinfo.json`).

