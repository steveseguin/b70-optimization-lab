models: opus=W35 kimi=W35 astra=W35 carbon=W35

# DeepSeek-V4.1 Wave-35 live `6× B70 EP=6` gate: `s128` wide slots & `0-ULP` Lossless MLA ESIMD

- models: `models: opus=W35 kimi=W35 astra=W35 carbon=W35`
- Overall gate: **PASS** (live runner `ok=True`, elapsed `1153.7 s`).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=540f8f39778a093afcc91d722aff2f69f1c41002967aab37026e5862a687ecd6`).
- Baseline binary (W34): `/tmp/w34_b70_engine.bak` (`sha256=85df0716b092a80229c3c067d7a37714cfda359f26def17676317759a00cda3d`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). `HostCacheKey` bits added: `0`. Lossless prefill, rollback and `slots=1` parity use full 16-bit KV (`--kv f16`). All `s128`/`s64` `--kv fp4` arms use **lossy FP4 KV** and are **never presented as lossless** or `0-ULP`; no context points are extrapolated or interpolated.
- Per-stage sub-gates: `{'wide128_reject': True, 's128_fp4_ctx4096': True, 's128_fp4_ctx16384': True, 's128_indep_fp4': True, 's64_control': True, 'll_prefill_abba': True, 'll_p8192_ep_diag': True, 'slots1_parity': True}`.

## (a) `wide128_reject`: `B70_DSV41_WIDE128=0 --slots 128` clean early rejection

- Exit code: `2` (expected `2`), wall `0.16 s`, clear error message `True`, fault signature lines `0`, stage gate **PASS**.
- Error tail: `ERROR: deepseek41 supports --slots 1..64 (got 128; B70_DSV41_WIDE128=0)`

## (b) `s128_fp4_ctx4096`: `--slots 128 --ctx 4096 --kv fp4` shared-prefix — lossy FP4 KV

FP4 KV is lossy: these arms are **never presented as lossless**.

- Slots OK: `128/128` (target `128/128`), `W128_med` `106.194 ms`, aggregate `tok/s` `1205.35`.
- VRAM `160.22` GiB, `min_free` `4.671` GiB, host RSS peak `2551.1` MB, server `VmHWM` before close `2551.9` MB, `safety_ok=True`.
- Context capacity (`slots × ctx`): `524288` tokens.
- Stage gate: **PASS**.

## (c) `s128_fp4_ctx16384`: `--slots 128 --ctx 16384 --kv fp4` (`128×16K = 2M` context capacity) — lossy FP4 KV

FP4 KV is lossy: these arms are **never presented as lossless**.

- Slots OK: `128/128` (target `128/128`), `W128_med` `106.064 ms`, aggregate `tok/s` `1206.82`.
- VRAM `162.57` GiB, `min_free` `4.163` GiB, host RSS peak `2675.6` MB, server `VmHWM` before close `2675.6` MB, `safety_ok=True`.
- Context capacity (`slots × ctx`): `2097152` tokens (`128×16K = 2,097,152` = `2M` resident context capacity).
- Stage gate: **PASS**.

## (d) `s128_indep_fp4`: 128 distinct independent prompts `--slots 128 --ctx 4096 --kv fp4` — lossy FP4 KV

FP4 KV is lossy: these arms are **never presented as lossless**.

- Slots OK: `128/128` (target `128/128`), `W128_med` `102.719 ms`, aggregate `tok/s` `1246.12`.
- VRAM `160.22` GiB, `min_free` `4.671` GiB, host RSS peak `2381.9` MB, server `VmHWM` before close `2381.9` MB, `safety_ok=True`.
- Context capacity (`slots × ctx`): `n/a` tokens.
- `distinct_prompt_count`: `128` (gate requires `128`).
- Stage gate: **PASS**.

## (e) `s64_control`: `--slots 64 --ctx 4096` `--kv f16` and `--kv fp4` (`64/64` exact vs W34 binary)

| KV | Slots exact vs W34 | `64/64` exact | W64 med step ms (old → new) | Decode tok/s ratio new/old | Pair OK |
|---|---:|:---:|---|---:|:---:|
| `f16` | 64/64 | PASS | 65.799 → 65.760 | 1.0006× (+0.06%) | PASS |
| `fp4` | 64/64 | PASS | 65.808 → 65.790 | 1.0003× (+0.03%) | PASS |

- `s64_control` overall (`f16` uses 16-bit KV; `fp4` is lossy FP4 KV smoke, never presented as lossless): **PASS**.

## (f) `ll_prefill_abba`: Lossless `P4096`/`P8192`/`P16384`/`P32768` NEW vs W34 BASE (`--kv f16 --spec 5`, strict `0-ULP`)

- Context `--ctx 32768 --kv f16`, prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16368, 'P32768': 32752}` (identical prompt token counts for `old` (W34) and `new`, `gen=8` so `prompt + gen <= 32768`; no context points extrapolated).

| Label | Prompt tokens (old/new) | old fed ms | new fed ms | old tok/s | new tok/s | Speedup (new/old tok/s) | `0-ULP` exact | SHA equal |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `P4096` | 4096/4096 | 8347.6 | 8391.9 | 490.68 | 488.09 | 0.9947× (-0.53%) | PASS | PASS |
| `P8192` | 8192/8192 | 14899.4 | 14958.4 | 549.82 | 547.65 | 0.9961× (-0.39%) | PASS | PASS |
| `P16384` | 16368/16368 | 28397.3 | 28458.1 | 576.39 | 575.16 | 0.9979× (-0.21%) | PASS | PASS |
| `P32768` | 32752/32752 | 55647.5 | 55583.6 | 588.56 | 589.24 | 1.0012× (+0.12%) | PASS | PASS |

- Strict `0-ULP` token parity new vs W34 `old`: **4/4** (`all_exact=True`, `sha_all_equal=True`), mean prefill tok/s ratio `0.9975`.

### Rollback `B70_DSV41_LOSSLESS_MLA_ESIMD=0` on `P8192`

- **SKIPPED (Track B1 dropped zero-sunk-cost):** Track B1 (WG=128 ESIMD Lossless MLA) dropped zero-sunk-cost after hitting B70 ESIMD WG<=64 ceiling
- Rollback gate: **PASS (N/A — Track B1 reverted before Wave-35 build)**.

- `ll_prefill_abba` stage gate (4/4 `0-ULP` + rollback skipped because Track B1 dropped): **PASS**.

## (g) `ll_p8192_ep_diag`: Lossless `P8192` EP / block / hits breakdown (diagnostic only)

Environment: `B70_DSV41_BLOCK_PROFILE=1 B70_DSV41_EP_PROFILE=1 B70_DSV41_HITS_HIST=1` on `new` binary. `HITS_HIST=1` drains queues around expert launches, so these numbers are **diagnostic only and never a speed headline**. Missing fields are reported as `n/a` — never fabricated.

| Breakdown field | Observed value | Source / detail |
|---|---:|---|
| `ep_moe_s` | 17.047507 s | `block_profile` selected |
| `mla_attn_s` | 2.235392 s | `block_profile` selected |
| router D2H (`router_d2h_s`) | 0.198000 s | `ep_profile` |
| `build_plan` | n/a | literal `build_plan` field if emitted; 0 raw line(s) |
| straggler (`crit_padded_time_pct`) | 10.11% | `crit_padded_us`=348132.0 us; literal straggler=n/a |
| `blk.0` `Q2_K` (`launches_q2k`) | 0 | `launches_dn`=4789 from `hits_hist phase=prefill` |
| `scale_rows` (`launches_scale` / literal) | n/a | `hits_hist` / stderr scale_rows lines |

- `ep_profile` last: calls `793`, `router_d2h=0.198` s, `pre_wait=0.002` s, `dispatch_enq=17.344` s, `experts_wait=0.002` s, `combine=0.005` s.
- `block_profile` selected buckets (s): `ep_moe_s=17.0475`, `mla_attn_s=2.2354`, `wo_ab_s=3.1656`, `qkv_proj_s=2.3217`, `shexp_s=1.7055`, `select_topk_s=0.3502`, `router_top6_s=0.1775`, `handoff_engram_s=0.8043`, `hc_norm_s=0.3005`, `commit_src_s=0.0694`, `head_s=0.0042`.
- Full stderr captured in `gate_all.json` (`stderr_full` / `stderr_profile_lines`) and at `/tmp/w35_live/ll_p8192_ep_diag_new.stderr.log` (`72` total stderr lines).
- Diagnostic stage gate (ran cleanly + `block_profile` present): **PASS**.

## (h) `slots1_parity`: `slots=1 --spec 5 --kv f16` Balanced & Lossless 4/4 `0-ULP` exact vs W34

- Balanced: **ALL 4/4 EXACT 0-ULP**; Lossless: **ALL 4/4 EXACT 0-ULP** (workloads `code`/`math`/`prose` `gen=192` + `P2048` `gen=32`, full 16-bit KV).

| Mode | code | math | prose | P2048 |
|---|---|---|---|---|
| Balanced | PASS | PASS | PASS | PASS |
| Lossless | PASS | PASS | PASS | PASS |

| Mode | old mean decode tok/s | new mean decode tok/s | Mean ratio new/old |
|---|---:|---:|---:|
| Balanced | 103.22 | 103.30 | 1.0008× (+0.08%) |
| Lossless | 68.88 | 68.92 | 1.0005× (+0.05%) |

- `slots1_parity` stage gate: **PASS**.

## Card-4 standalone GPU tests, `zeinfo` & safety / faults

- Track A (`s128` wide slots) Card-4 log `/tmp/w35a_card4.log` (`sha256=a84c1c46ba9efc4ef72ef7884521d1f664342b9a4181d15e53f5a89c09fab333`, `1049` bytes): observed PASS lines = `1`, FAIL lines = `0`, `failures=` fields = `[0, 0, 0, 0, 0]`, observed pass **PASS**.
  - `W35_S128_GPU PASS checks=1735 failures=0`
- Track B1 (`0-ULP` Lossless MLA ESIMD) Card-4 log `/tmp/w35b1_card4.log` (`sha256=de9e8deaa2a7b3507f6484518b468c8330a57cef568c1bcc5318980c61f3b52c`, `2252` bytes): observed PASS lines = `0`, FAIL lines = `4`, `failures=` fields = `[]`, observed pass **FAIL**.

- `zeinfo` sha256 `540f8f39778a093afcc91d722aff2f69f1c41002967aab37026e5862a687ecd6`, images `64`, kernels `5902`, `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33`, `new_or_changed` count `0` (reported from file, not fabricated).

- `WARN` lines total across `14` recorded servers: `0` (unexpected: `0`, gate requires `0` unexpected).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` restricts unprivileged `dmesg`).
- Stderr GPU fault signature count across recorded servers (incl. reject arm): `0` (gate requires `0`).
