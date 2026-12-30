# Wave-75M5A — MiniCPM-o 5.5 TTS Talker (`12.88×` Speedup)

models: opus=W75M5A kimi=W75M5A astra=W75M5A carbon=W75M5A
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Replaced `arcane/src/models/minicpmo_tts.hpp`'s strided scalar F16 GEMM, 1-thread-per-row norms, and 3-pass global-`scores` attention with coalesced `grf_size<128>` / `sub_group_size<16>` kernels and layer fusions (`263 → 143` launches/code, zero `getenv()`/`env_*()`, `0/0/0` spills/priv/tb):
- `GemvF16Kernel` (aligned `Half8`/`Float4` loads, `r_tile=4` prefill reuse, `N=6562` SG-uniform tail guard)
- `FusedQkvRopeStoreKvKernel` (Q/K/V + adjacent-pair `LLAMA_ROPE_TYPE_NORM` + F16 KV store in 1 launch)
- `FusedGateUpSwigluKernel` (fused Gate + Up + SwiGLU in 1 launch)
- Single-pass `WG=192` `float4` subgroup `RmsNormKernel` & `L2NormKernel`
- Register-resident online-softmax `CausalAttentionKernel` (`score == neg_inf` leading-NaN guard)
- Dropped dead scratch (`scores_offset_`, `up_offset_`, `k_offset_`, `v_offset_`, **`−3.28 MiB` VRAM**) and removed redundant mid-chunk `wait_and_throw()` waits on in-order queues.

## Card-4 (`0000:a3:00.0`) ABBA Results (`Base → Opt → Opt → Base`, `DIFF=0` Faults)
| Metric | `HEAD` Baseline (pooled mean) | Wave-75M5A (pooled mean) | Speedup / Delta |
|---|---:|---:|---:|
| `step_code` | `19.80 ms` (`19.58 GB/s`) | **`1.53 ms` (`253.33 GB/s`)** | **`12.94×`** |
| `prefill` (13 rows) | `38.93 ms` | **`3.21 ms` (`3.2145 ms`)** | **`12.11×`** |
| `unit` (25 codes, standalone Talker only) | `534.03 ms` (`RTF 0.534`) | **`41.47 ms` (`RTF 0.041`)** | **`12.88×`** |
| Talker VRAM | `990.77 MiB` | **`987.49 MiB`** | **`−3.28 MiB`** |
| Standalone component `.ze_info` | `21` kernels `0/0/0` | **`16` kernels `0/0/0`** | **`−5` kernels** |

- **Estimator note (`#790`):** Table means are pooled iteration means (`534.0288 ms/unit` base, `41.4737 ms/unit` opt). Equal-weight arm-pair averages of `base1`/`base2` and `opt1`/`opt2` are **`534.31045 ms/unit`** base and **`41.47305 ms/unit`** opt (`12.883×`).

## Parity, Scope Distinctions & Gates
- **Standalone vs integrated parity distinction:**
  - **Standalone Talker oracle parity (Card 4 vs `llama.cpp-omni` `0f7114f0`):** `build_condition cos=1.000000000` (`rmse=1.70e-8`), `step0..4 cos >= 0.999999982`, **`unit0 = 25/25` exact ref codes**, `reset_kv()` bit-exact `0.0`, prefill remainders `L=1,2,3,4,5,17,20,33` `max_abs=0.0`, long-KV `n_past=512` all finite.
  - **Integrated live Card-4 full-omni E2E (`88936d085314...`):** `passed: true`, **`24/25` live codes (scoped pass — NOT an exact full-path match)**, `cos_vs_oracle_wav = 0.999999900`, `SNAP`/`REWIND` top-1 match, `TOTAL_NEW_GPU_FAULTS=0`, total VRAM `23.84 GiB` (`−0.02 GiB`).
- **Live latency arithmetic correction (`#790`) & latency scope distinction:**
  - Observed 4-run live `TTS_UNIT` latencies (`[138.34, 93.86, 98.93, 120.25] ms`): conventional even-$N$ median is `(98.93 + 120.25) / 2` = **`109.59 ms`** (range `93.86–138.34 ms`, including Thinker condition build; prior receipt reported the lower-middle order statistic `98.93 ms`).
  - **Scope rule:** Standalone Talker unit latency (`41.47 ms/unit`, `12.88×` component speedup), integrated live `TTS_UNIT` latency (`109.59 ms` median), and full end-to-end omni request latency are distinct metrics — **never multiply standalone component speedups** (e.g., Talker × Vocoder).
- **Resource count distinction (standalone vs combined binary):**
  - Standalone Talker `.ze_info`: `4` images, `16` kernels, **`0/0/0`** spills/private/thread-buffer.
  - Combined full binary `.ze_info`: `73` images, `6,500` kernels (`−24` vs `6,524` combined with 5B1), unchanged at **`6/19/31 (+0/+0/+0)`**, `RESOURCE_SET_EQUAL=True`, `MCO_RESOURCE_KERNELS=[]`.
- **`env-check --no-allowlist`:** `ok: true`, `66/0/0/0/0/0`.
- **Audits:** Carbon Pro `PASS` (`0/0/2`, both P2s fixed); Codex Astra 6.3 `0/2/1` (expected FP32 reduction reassociation vs `HEAD` scalar loop; P2 `score == neg_inf` leading-NaN guard applied; standalone oracle verified `25/25` exact).
- **CPU tests:** `test_minicpmo55_stage5a_cpu.py` (offline checks + `#790` receipt arithmetic check; fixture test skips cleanly when `/mnt/fast-ai` is absent), `test_minicpmo55_stage4b_cpu.py` `13/13 OK`.
