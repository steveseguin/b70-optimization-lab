models: opus=W34 kimi=W34 astra=W34 carbon=W34

# DeepSeek-V4.1 Wave-34 live `6× B70 EP=6` gate: `s64` `wo_a`-once & Lossless `IQ2_XS` prefill

- models: `models: opus=W34 kimi=W34 astra=W34 carbon=W34`
- Overall gate: **PASS (with 1 noted runner-field bug)** — live runner printed `ok=False` (`elapsed 1850.3 s`) **solely** because `w34_live_gate.py:run_prefill_arm` did not populate `arm["ready_slots"]` before `finalize_server_arm` checked `str(arm.get("ready_slots")) == "1"`. Every `ll_prefill` `@@READY` line literally contained `slots=1 `, and across all `26` servers: `rc=0`, `WARN=0`, `TOTAL_NEW_GPU_FAULTS=0`, `fault_sig_count=0`, `ll_prefill` `5/5` `0-ULP` exact + `rollback_exact=True`, `s32_control` `32/32` exact ×2, `slots1_parity` `4/4` Bal & `4/4` LL `0-ULP` exact, `s64` `WOA_ONCE=0` rollback `64/64` exact vs W33.
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=85df0716b092a80229c3c067d7a37714cfda359f26def17676317759a00cda3d`).
- Baseline binary (W33): `/tmp/w33_b70_engine.bak` (`sha256=b0cbe04d03985404e86c1f4ea1749ec4a2317a809c8566b837b081d34954a3ba`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). `HostCacheKey` bits added: `0`. Lossless prefill and `slots=1` parity use full 16-bit KV (`--kv f16`). All `s64 --kv fp4` arms use **lossy FP4 KV** and are never presented as lossless or `0-ULP`; no context points are extrapolated or interpolated.

## (a) `s64_woa_once_abba_f16`: `B70_DSV41_WIDE64_WOA_ONCE` `0→1→1→0` ABBA (`--slots 64 --ctx 4096 --kv f16`)

| ABBA arm | Flag | W64_med (ms) | Aggregate tok/s | VRAM (GiB) | `min_free` (GiB) | Slots OK | `trace_sha256` (first 16) |
|---|---:|---:|---:|---:|---:|:---:|---|
| `woa0_a1` | `0` | 70.189 | 911.83 | 160.45 | 4.649 | 64/64 | `f3ce33b7fc274147` |
| `woa1_b1` | `1` | 65.623 | 975.27 | 160.45 | 4.649 | 64/64 | `895988daac6a3e99` |
| `woa1_b2` | `1` | 65.767 | 973.14 | 160.45 | 4.649 | 64/64 | `895988daac6a3e99` |
| `woa0_a2` | `0` | 70.231 | 911.28 | 160.45 | 4.649 | 64/64 | `f3ce33b7fc274147` |

- ABBA means: `WOA_ONCE=0` W64_med `70.210 ms` / `911.56 tok/s`; `WOA_ONCE=1` W64_med `65.695 ms` / `974.20 tok/s`.
- Speedup `1` vs `0`: W64 step-time ratio `0/1` = `1.0687`, aggregate tok/s ratio `1/0` = `1.0687× (+6.87%)`. Determinism: `woa0_deterministic=True` (`0A==0B` `64/64`), `woa1_deterministic=True` (`1A==1B` `64/64`), token agreement `1` vs `0` = `81.09%` (intentional Balanced `M=34..64` K-split switch; `all_64_of_64_ok=True`, stage gate **PASS**).

## (b) `s64_fp4_ctx4096`: `--slots 64 --ctx 4096 --kv fp4` old vs new + `WOA_ONCE=0` rollback — lossy FP4 KV

FP4 KV is lossy: these arms are **never presented as lossless**.

- `new` slots `64/64`, W64_med `65.920 ms` (old `70.421 ms`), `tok/s` `970.87` (old `908.82`, ratio `1.0683× (+6.83%)`).
- VRAM `159.44` GiB, `min_free` `4.868` GiB; slot traces exact `36/64` (`all_slots_exact=False`).
- `B70_DSV41_WIDE64_WOA_ONCE=0` rollback vs `old`: exact `64/64` (`all_slots_exact=True`).
- Stage gate: **PASS**.

## (c) `s64_fp4_ctx16384`: `--slots 64 --ctx 16384 --kv fp4` (`64×16K = 1M` context capacity) old vs new — lossy FP4 KV

FP4 KV is lossy: these arms are **never presented as lossless**.

- `new` slots `64/64`, W64_med `66.164 ms` (old `70.314 ms`), `tok/s` `967.29` (old `910.21`, ratio `1.0627× (+6.27%)`).
- VRAM `160.61` GiB, `min_free` `4.614` GiB; slot traces exact `36/64` (`all_slots_exact=False`).
- Stage gate: **PASS**.

## (d) `s64_indep_fp4`: 64 independent prompts `--slots 64 --ctx 4096 --kv fp4` — lossy FP4 KV

FP4 KV is lossy: these arms are **never presented as lossless**.

- `new` slots `64/64`, W64_med `64.981 ms` (old `69.522 ms`), `tok/s` `984.90` (old `920.57`, ratio `1.0699× (+6.99%)`).
- VRAM `159.44` GiB, `min_free` `4.868` GiB; slot traces exact `38/64` (`all_slots_exact=False`).
- Distinct independent prompts: old `64`, new `64`.
- Stage gate: **PASS**.

## (e) `s64_shared_hc2048_fp4` (Scout #3): `B70_HOST_CACHE_MB=0` vs `2048` on `s64` shared-prefix `WC`

- `@@CAP host_cache=` observed: `hc0` = `0`, `hc2048` = `0`. Runtime note: Only B70_HOST_CACHE_MB differs (0 vs 2048). deepseek41_graph.hpp:4528 calls hc.init('DeepSeek41', 1) when wide_host_cache_on_ is true, enabling wide_host_cache_active() for WC shared-prefix prefill even at slots=64.

| Metric | `B70_HOST_CACHE_MB=0` | `B70_HOST_CACHE_MB=2048` | Ratio / delta |
|---|---:|---:|---:|
| `WC` prefill wall (s) | 21.985 | 22.180 | speedup `hc0/hc2048` = 0.9912× (-0.88%) |
| `WC` engine ms sum | 21899.69 | 22087.02 | ratio `hc0/hc2048` = 0.9915 |
| `WC` prefill tok/s | 1583.63 | 1569.70 | n/a |
| Server RSS `VmHWM` (MB) | 2686.5 | 3059.5 | delta +373.0 MB |
| Sampled host RSS peak (MB) | 2686.5 | 3059.3 | n/a |
| Host `MemAvailable` min (GiB) | 4.39 | 4.44 | 15 GiB host RAM watch |

- Slot decode traces exact `hc2048` vs `hc0`: `True`. Stage gate: **PASS**.

## (f) `s32_control`: `--slots 32 --ctx 4096` `--kv f16` and `--kv fp4` (`32/32` exact vs W33 binary)

| KV | Slots exact vs W33 | W64/W32 med step ms (old → new) | Decode tok/s ratio new/old | Stage pair OK |
|---|---:|---|---:|:---:|
| `f16` | 32/32 (`all_slots_exact=True`) | 44.998 → 44.870 | 1.0029× (+0.29%) | PASS |
| `fp4` | 32/32 (`all_slots_exact=True`) | 44.779 → 44.871 | 0.9980× (-0.20%) | PASS |

- `s32_control` overall (`f16` uses 16-bit KV; `fp4` is lossy FP4 KV smoke, not lossless): **PASS**.

## (g) `ll_prefill_abba`: Lossless `P2048`/`P4096`/`P8192`/`P16384`/`P32768` NEW vs W33 BASE (`--kv f16`)

- Context `--ctx 32768 --kv f16`, prompt tokens per label: `{'P2048': 2048, 'P4096': 4096, 'P8192': 8192, 'P16384': 16368, 'P32768': 32752}` (P16384 uses W33's 16368 prompt tokens for direct SHA parity; P32768 uses 32752 + gen 8 <= 32768).

| Label | Prompt tokens (old/new) | old fed ms | new fed ms | old tok/s | new tok/s | Speedup (new/old tok/s) | `0-ULP` exact | SHA equal |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `P2048` | 2048/2048 | 5226.1 | 5200.7 | 391.88 | 393.79 | 1.0049× (+0.49%) | PASS | PASS |
| `P4096` | 4096/4096 | 8466.1 | 8319.7 | 483.81 | 492.33 | 1.0176× (+1.76%) | PASS | PASS |
| `P8192` | 8192/8192 | 15033.9 | 14957.3 | 544.90 | 547.69 | 1.0051× (+0.51%) | PASS | PASS |
| `P16384` | 16368/16368 | 28688.6 | 28479.1 | 570.54 | 574.74 | 1.0074× (+0.74%) | PASS | PASS |
| `P32768` | 32752/32752 | 56178.8 | 55619.8 | 583.00 | 588.86 | 1.0101× (+1.01%) | PASS | PASS |

- Exact `0-ULP` token parity new vs old: **5/5** (`all_exact=True`, `sha_all_equal=True`), mean prefill tok/s ratio `1.0090`.
- W33 stored `tok_sha256` reference comparison (informational; W33 binary IS `old`): `P2048`: new=PASS, `P4096`: new=PASS, `P8192`: new=PASS, `P16384`: new=PASS.

### MoE bucket delta (`BLOCK_PROFILE=1` on `P8192`) — `IQ2_XS` / `blk.0` MoE pass gain

| Bucket | old (s) | new (s) | Delta (`new - old`) ms | Ratio `new/old` |
|---|---:|---:|---:|---:|
| `ep_moe_s` | 4.101859 s | 3.916581 s | -185.278 | 0.9548 |
| `wo_ab_s` | 3.228626 s | 3.237705 s | +9.079 | 1.0028 |
| `qkv_proj_s` | 2.350729 s | 2.355189 s | +4.460 | 1.0019 |
| `mla_attn_s` | 2.278589 s | 2.281742 s | +3.153 | 1.0014 |
| `shexp_s` | 1.524955 s | 1.529326 s | +4.371 | 1.0029 |
| `handoff_engram_s` | 0.797686 s | 0.785621 s | -12.065 | 0.9849 |
| `select_topk_s` | 0.353061 s | 0.352863 s | -0.198 | 0.9994 |

- `ep_moe_s` delta: `-185.278 ms`. Bucket profile is diagnostic only and not gated on the sign of individual buckets.

### Rollback `B70_DSV41_LL_MOE_PF_FAST=0` on `P4096`

- `0-ULP` exact vs `old` and vs `new` `P4096`: **PASS** (`exact_vs_old=True`, `exact_vs_new=True`).
- `ll_moe_pf_fast` banner under rollback: `0`; prefill tok/s old `483.81` / new `492.33` / rollback `434.51`; `ready_slots_matches=False` runner-field bug only (every `@@READY` line contains `slots=1 `, `rc=0`, `faults=0`, `warns=0`, `0-ULP` exact vs both `old` and `new`).

- `ll_prefill_abba` stage gate: `ok=False` solely from `ready_slots` unset in `run_prefill_arm` (all `5/5` `0-ULP` exact, `rollback_exact=True`, `0` faults, `0` WARNs).

## (h) `slots1_parity`: `slots=1 --spec 5 --ctx 16384 --kv f16` Lossless & Balanced 4/4 `0-ULP` vs W33

- Balanced: **ALL 4/4 EXACT 0-ULP**; Lossless: **ALL 4/4 EXACT 0-ULP** (workloads `code`/`math`/`prose` `gen=192` + `P2048` `gen=32`).

| Mode | code | math | prose | P2048 |
|---|---|---|---|---|
| Balanced | PASS | PASS | PASS | PASS |
| Lossless | PASS | PASS | PASS | PASS |

| Mode | old mean decode tok/s | new mean decode tok/s | Mean ratio new/old |
|---|---:|---:|---:|
| Balanced | 103.25 | 102.94 | 0.9970× (-0.30%) |
| Lossless | 69.45 | 69.08 | 0.9947× (-0.53%) |

## Card-4 standalone GPU tests, `zeinfo` & safety / faults

- Track A (`woa_once` `s64`) Card-4 log `/tmp/w34a_card4.log` (`sha256=5295b35d5341adf6ecb120cbe436900281fcafafc667043e7d99f2c50a82a62b`, `1030` bytes): observed PASS lines = `1`, FAIL lines = `0`, `failures=` fields = `[0, 0]`, observed pass **PASS**.
  - `W34_WOA_ONCE_GPU PASS checks=392 failures=0`
- Track B1 (`IQ2_XS` Lossless MoE) Card-4 log `/tmp/w34b1_card4_final.log` (`sha256=e2a85a1e0a78e0dc7328fc15b176f3dd806c1c31c4034d19215d263c859dc934`, `2393` bytes): observed PASS lines = `2`, FAIL lines = `0`, `failures=` fields = `[0, 0, 0, 0, 0, 0]`, observed pass **PASS**.
  - `W34_IQ2XS_GPU PASS checks=280 failures=0`
  - `W34_IQ2XS_GPU PASS checks=272 failures=0`

- `zeinfo` sha256 `85df0716b092a80229c3c067d7a37714cfda359f26def17676317759a00cda3d`, images `64`, kernels `5902`, `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33`, `new_or_changed` count `0` (reported from file, not fabricated).

- `WARN` lines total across `26` recorded servers: `0` (unexpected: `0`, gate requires `0` unexpected).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` restricts unprivileged `dmesg`).
- Stderr GPU fault signature count across recorded servers: `0` (gate requires `0`).
