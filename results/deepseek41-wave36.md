models: opus=W36 kimi=W36 astra=W36 carbon=W36

# DeepSeek-V4.1 Wave-36 live `6× B70 EP=6` gate: `#641` wide causal-cone & `WG=32` ESIMD Lossless MLA

- models: `models: opus=W36 kimi=W36 astra=W36 carbon=W36`
- Overall gate: **NOT PASSING / INCOMPLETE** (live runner `ok=False`, elapsed `412.4 s`).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=275797e116c1c0a59d4b33159df78b2b7c21db39946ae02c3110fd3ce7a8009a`).
- Baseline binary (W35): `/tmp/w35_b70_engine.bak` (`sha256=540f8f39778a093afcc91d722aff2f69f1c41002967aab37026e5862a687ecd6`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). `HostCacheKey` bits added: `0`. Lossless prefill, cone Lossless ABBA and `slots=1` parity use full 16-bit KV (`--kv f16`). Every `--kv fp4` arm (`s128_block_profile`, `s64_wr_wc_cache`, `s64_control` fp4, `s128_indep_fp4`) uses **lossy FP4 KV** and is **never presented as lossless** or `0-ULP`. No context points are extrapolated or interpolated.
- Per-stage sub-gates: `{'wide_cone_cold_ll_abba': True, 'wide_cone_cold_bal_abba': False, 'll_prefill_abba': True, 's128_block_profile': True, 's64_wr_wc_cache': True, 's64_control': True, 's128_indep_fp4': True, 'slots1_parity': True}`.
- `--skip-b1-rollback` active: `B70_DSV41_LOSSLESS_MLA_ESIMD=0` P8192 rollback is intentionally **SKIPPED** (N/A; rollback parity/timing fields stay `null`/`n/a` and are never fabricated).

## (a) `wide_cone_cold_ll_abba`: cold 4-slot multi-chunk `WC` `P4096`/`P8192`/`P16384` `WIDE_CONE` `0→1→1→0` ABBA (`--mode lossless --kv f16`)

- Both ABBA arms run on the NEW binary comparing `B70_DSV41_WIDE_CONE=0` vs `=1`; `--ctx 16384` `--slots 4`, `B70_HOST_CACHE_MB=0`, prompts distinct per slot (cold). Prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16352}` (explicit token counts; never extrapolated).
- `@@CAP wide_cone=1` advertised on `WIDE_CONE=1` arms (`WIDE_CONE=0` rollback arms advertise `wide_cone=0` and use 5-field compat `WC`): `True`; 6-field `WC` with `future_tokens` used on all `WIDE_CONE=1` arms: `True`, all slots `4/4`: `True`.

| Label | `WIDE_CONE=0` WC wall s | `WIDE_CONE=1` WC wall s | `WC` speedup (`0`/`1`) |
|---|---:|---:|---:|
| `P4096` | 50.819 | 34.835 | 1.4588× (+45.88%) |
| `P8192` | 101.672 | 60.641 | 1.6766× (+67.66%) |
| `P16384` | 206.198 | 114.685 | 1.7980× (+79.80%) |

- Mean across 3 lengths per arm: `WIDE_CONE=0` `358.690 s`, `WIDE_CONE=1` `210.161 s` → **overall `WC` speedup `1.7067× (+70.67%)`** (aggregate prefill tok/s `319.38` → `545.11`).
- Strict `0-ULP` token parity (`WC` `next_tok` + all `W` decode tokens, all 4 slots × 3 lengths): 1-vs-0 exact `True`, all 4 arms exact vs `wc0_a1` `True`, per-arm `{'wc0_a1': True, 'wc1_b1': True, 'wc1_b2': True, 'wc0_a2': True}`, `wc0` deterministic `True`, `wc1` deterministic `True`.
- Stage gate: **PASS**.

## (b) `wide_cone_cold_bal_abba`: cold 4-slot multi-chunk `WC` `P4096`/`P8192`/`P16384` `WIDE_CONE` `0→1→1→0` ABBA (`--mode balanced --kv f16`)

- Both ABBA arms run on the NEW binary comparing `B70_DSV41_WIDE_CONE=0` vs `=1`; `--ctx 16384` `--slots 4`, `B70_HOST_CACHE_MB=0`, prompts distinct per slot (cold). Prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16352}` (explicit token counts; never extrapolated).
- `@@CAP wide_cone=1` advertised on `WIDE_CONE=1` arms (`WIDE_CONE=0` rollback arms advertise `wide_cone=0` and use 5-field compat `WC`): `False`; 6-field `WC` with `future_tokens` used on all `WIDE_CONE=1` arms: `False`, all slots `4/4`: `False`.

| Label | `WIDE_CONE=0` WC wall s | `WIDE_CONE=1` WC wall s | `WC` speedup (`0`/`1`) |
|---|---:|---:|---:|
| `P4096` | 9.355 | 8.864 | 1.0553× (+5.53%) |
| `P8192` | 17.700 | 14.988 | 1.1809× (+18.09%) |
| `P16384` | 35.645 | 25.501 | 1.3978× (+39.78%) |

- Mean across 3 lengths per arm: `WIDE_CONE=0` `62.700 s`, `WIDE_CONE=1` `49.353 s` → **overall `WC` speedup `1.2704× (+27.04%)`** (aggregate prefill tok/s `1827.12` → `2321.28`).
- Balanced exact/near parity: exact 1-vs-0 `True`, token match fraction `1.0000`, parity acceptable `True`, per-arm exact flags `{'wc0_a1': True, 'wc1_b1': True, 'wc1_b2': True, 'wc0_a2': True}`.
- Stage gate: **FAIL**.

## (c) `ll_prefill_abba`: Lossless `P4096`/`P8192`/`P16384`/`P32768` NEW vs W35 BASE (`--slots 1 --ctx 32768 --kv f16 --spec 5`, strict `0-ULP`)

- Context `--ctx 32768 --kv f16`, prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16368, 'P32768': 32752}` (identical prompt token counts for W35 `old` and NEW `new`, `gen=8` so `prompt + gen <= 32768`; no context points extrapolated).

| Label | Prompt tokens (old/new) | W35 BASE fed ms | NEW fed ms | W35 tok/s | NEW tok/s | Speedup (NEW/BASE tok/s) | `0-ULP` exact | SHA equal |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `P4096` | 4096/4096 | 8355.6 | 8344.7 | 490.21 | 490.85 | 1.0013× (+0.13%) | PASS | PASS |
| `P8192` | 8192/8192 | 14909.5 | 14911.9 | 549.45 | 549.36 | 0.9998× (-0.02%) | PASS | PASS |
| `P16384` | 16368/16368 | 28424.8 | 28442.2 | 575.83 | 575.48 | 0.9994× (-0.06%) | PASS | PASS |
| `P32768` | 32752/32752 | 55686.1 | 55697.7 | 588.15 | 588.03 | 0.9998× (-0.02%) | PASS | PASS |

- Strict `0-ULP` token parity NEW vs W35 `old`: **4/4** (`all_exact=True`, `sha_all_equal=True`), mean prefill tok/s ratio `1.0001`.

### Rollback `B70_DSV41_LOSSLESS_MLA_ESIMD=0` on `P8192`

- **SKIPPED (cleanly skipped via `--skip-b1-rollback` / recorded skip):** operator passed --skip-b1-rollback (Track B1 rollback skipped)
- Rollback measured parity/tps: `n/a` (intentionally not run — values left `None`/`n/a`, never fabricated). Rollback sub-gate treated as N/A PASS for stage completeness.

- `ll_prefill_abba` stage gate: **PASS**.

## (d) `s128_block_profile`: `--slots 128 --ctx 4096 --kv fp4 --mode balanced` `B70_BLOCK_PROFILE` buckets — DIAGNOSTIC ONLY, never a speed headline

**Diagnostic only — never a speed headline.** Runs with `B70_HOST_CACHE_MB=0 B70_DSV41_BLOCK_PROFILE=1` on **lossy FP4 KV** (`--kv fp4`, never presented as lossless). Profiling serialization perturbs timings; any `W128_med` or `tok/s` shown below is diagnostic context only, never a benchmark headline.

- `block_profile` lines captured: `1`, slots OK: `128/128`, `MemAvail_min` `1.689` GiB, `safety_ok=True`.

| `block_profile` bucket | Seconds (selected profile) |
|---|---:|
| `ep_moe_s` | 21.462780 |
| `mla_attn_s` | 6.238348 |
| `wo_ab_s` | 5.620904 |
| `qkv_proj_s` | 3.729695 |
| `shexp_s` | 3.545931 |
| `select_topk_s` | 0.419492 |
| `router_top6_s` | 0.833454 |
| `handoff_engram_s` | 2.815424 |
| `hc_norm_s` | 4.019890 |
| `commit_src_s` | 0.208986 |
| `head_s` | 0.886956 |

- Diagnostic-only `W128_med` `108.719 ms` and diagnostic-only `tok/s` `1177.35` (**not speed headline numbers**). Clean-run/profile-capture gate: **PASS**.

## (e) `s64_wr_wc_cache`: real `WC populate → WR restore → suffix WC` (`--slots 64 --ctx 4096 --kv fp4`, `B70_HOST_CACHE_MB=2048` vs `0`)

**Lossy FP4 KV**: `--kv fp4` smoke/cache-flow measurement, never presented as lossless or `0-ULP`. Fixes W34's raw-`WC` harness bug: a 2048-token shared prefix is first populated via uniform `WC` (snapshot save), then each slot is restored via `WR <slot> <lcp_hint> <toks>` (`@@WROK restored lcp_target ms`) before a short suffix `WC`.

- `WR` restored tokens (out of `2048` shared prefix) across 64 slots: mean `2048.0`, min `2048`, max `2048`, fraction of 2048 `1.0000` (vs `hc=0` restored mean `0.0`). `@@CAP wide_cache=1`: `1`.

| Metric | `B70_HOST_CACHE_MB=0` (cold `WC`) | `B70_HOST_CACHE_MB=2048` (`WR→WC`) |
|---|---:|---:|
| Restore (`WR`) engine ms sum | n/a (no `WR`) | 84.5 |
| Suffix `WC` engine ms sum (`wc_time_ms`) | 76253.7 | 4191.6 |
| Phase-2 restore+`WC` wall s | 76.381 | 4.387 |
| `W64_med` step ms | 67.874 | 67.651 |
| Decode aggregate `tok/s` | 942.92 | 946.04 |
| Host `rss_hwm` MB (max peak/HWM) | 2640.9 | 3219.0 |
| `MemAvail_min` GiB | 0.908 | 1.759 |

- One-time `WC` cache-populate wall (excluded from per-request Phase-2 above): `1.669 s`. Phase-2 wall ratio `hc0`/`hc2048` `17.4124× (+1641.24%)`; cross-arm 64/64 trace equality (informational only on FP4 KV): `True`.
- `s64_wr_wc_cache` gate (clean + `wide_cache=1` + real non-trivial `restored`): **PASS**.

## (f) `s64_control`: `--slots 64 --ctx 4096` `--kv f16` and `--kv fp4` (`64/64` exact vs W35 BASE)

| KV | KV quality | Slots exact vs W35 BASE | `64/64` exact | W64 med step ms (W35 → NEW) | Decode tok/s ratio NEW/BASE | Pair OK |
|---|---|---:|:---:|---|---:|:---:|
| `f16` | 16-bit KV | 64/64 | PASS | 65.869 → 65.826 | 1.0007× (+0.07%) | PASS |
| `fp4` | lossy FP4 KV (not lossless) | 64/64 | PASS | 66.183 → 65.751 | 1.0066× (+0.66%) | PASS |

- `s64_control` stage gate: **PASS**.

## (g) `s128_indep_fp4`: 128 distinct independent prompts `--slots 128 --ctx 4096 --kv fp4` — lossy FP4 KV

**Lossy FP4 KV**: never presented as lossless.

- Slots OK: `128/128` (target `128/128`), `distinct_prompt_count` `128` (gate requires `128`).
- `W128_med` `102.781 ms`, aggregate `tok/s` `1245.36`, `MemAvail_min` `3.826` GiB, `vram_gib` `160.22`, `min_free` `4.671` GiB, host RSS peak `2422.4` MB, `safety_ok=True`.
- Stage gate: **PASS**.

## (h) `slots1_parity`: `slots=1 --spec 5 --kv f16` Balanced & Lossless `4/4` `0-ULP` exact vs W35 BASE

- Balanced: **ALL 4/4 EXACT 0-ULP**; Lossless: **ALL 4/4 EXACT 0-ULP** (workloads `code`/`math`/`prose` `gen=192` + `P2048` `gen=32`, full 16-bit KV).

| Mode | code | math | prose | P2048 |
|---|---|---|---|---|
| Balanced | PASS | PASS | PASS | PASS |
| Lossless | PASS | PASS | PASS | PASS |

| Mode | W35 BASE mean decode tok/s | NEW mean decode tok/s | Mean ratio NEW/BASE |
|---|---:|---:|---:|
| Balanced | 103.20 | 104.06 | 1.0084× (+0.84%) |
| Lossless | 68.98 | 68.92 | 0.9992× (-0.08%) |

- `slots1_parity` stage gate: **PASS**.

## Optional kernel `zeinfo` / Card-4 logs & safety / faults

- Track B1 (`WG=32` `0-ULP` Lossless MLA ESIMD) log `/tmp/w36b1_card4.log` (`sha256=ac71e4e8a0b2acf4b9922473f4b6ace8b5ad87b0df8994a3df7fd8a7d9fc8528`): observed PASS lines `0`, FAIL lines `23`, `failures=` fields `[22]`, observed pass **FAIL**.
- Track A log: not present at `/tmp/w36a_card4.log` (no rows fabricated).
- `zeinfo` sha256 `275797e116c1c0a59d4b33159df78b2b7c21db39946ae02c3110fd3ce7a8009a`, images `64`, kernels `5928`, `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33` (reported from file, not fabricated).

- `WARN` lines total across `22` recorded servers: `0` (unexpected: `0`, gate requires `0` unexpected).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` restricts unprivileged `dmesg`).
- Stderr GPU fault signature count across recorded servers: `0` (gate requires `0`).
