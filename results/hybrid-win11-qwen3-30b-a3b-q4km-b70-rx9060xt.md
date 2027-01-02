# Win11 Cross-Vendor Hybrid — `Qwen3-30B-A3B-Q4_K_M` MoE (`17.28 GiB`) on Intel Arc Pro B70 + AMD Radeon RX 9060 XT (`gfx1200`)

- **Track:** `F2` | **Base commit:** `faee88cc89`
- **Host / OS:** `ai5090` / Windows 11 x86_64
- **Model:** `Qwen3-30B-A3B-Q4_K_M.gguf` (`unsloth/Qwen3-30B-A3B-GGUF`, `18,556,686,912` B / `17.28 GiB`, SHA-256 `9f1a24700a339b09c06009b729b5c809e0b64c213b8af5b711b3dbdfd0c5ba48`)
  - `qwen3moe`, `48` layers, `hidden=2048`, `ffn_dim=6144`, `q_dim=4096`, `heads=32/4`, `head_dim=128`, `n_experts=128`, `top_k=8`, `expert_ffn_dim=768`, `vocab=151936`, `has_qk_norm=1`, `rope_neox=1`, BF16 KV
  - Tensors: `289` `Q4_K`, `241` `F32`, `49` `Q6_K`. Every layer is `384.899 MiB` (`17,280.984 MiB` total for 48 layers):
    - `ffn_gate_inp` (`F32` router): `1.000 MiB` (`<128 MiB`)
    - `ffn_gate_exps` (`Q4_K`): `108.000 MiB` (`<128 MiB`)
    - `ffn_up_exps` (`Q4_K`): `108.000 MiB` (`<128 MiB`)
    - `ffn_down_exps` (`Q6_K`): `157.500 MiB`
    - Attention (`q/k/v/o` + norms): `<10.5 MiB` total (`<128 MiB` each)
  - `token_embd` (`Q4_K`, `166.922 MiB`): CPU host mmap (`m.embedding_bytes = 0`).
  - `output.weight` (`lm_head`, `Q6_K`, `243.428 MiB`): on-device `lm_head_v1`.
- **Devices & VRAM Safety:**
  - `device[0]`: `Intel(R) Graphics` (iGPU, unused in benchmarks)
  - `device[1]`: `Intel(R) Arc(TM) Pro B70 Graphics` (`ikc_opencl_plugin.dll`, driver `32.0.101.9261`, `256` CUs, `31.16 GiB`, `cl_intel_subgroups` SG16 path untouched)
  - `device[2]`: `gfx1200` / AMD Radeon RX 9060 XT (`ikc_opencl_plugin.dll`, driver `3661.0 (PAL,LC)`, `16` CUs, `15.92 GiB`, `max_alloc=13.53 GiB`, `align=256 B`, coexisting safely with untouched Radeon server PID `11556` at `14.381 GiB` dedicated VRAM usage)
  - AMD RX 9060 XT stage budgets (all safely under `1.2 GiB`):
    - `B70[0,47) + AMD[47,48) + AMD lm_head`: **`628.33 MiB`** weights
    - `B70[0,46) + AMD[46,48) + AMD lm_head`: **`1,013.23 MiB`** weights
    - `AMD[0,2) + B70[2,48) + B70 lm_head`: **`769.80 MiB`** weights

## `weight_arena` Audit & AMD `gfx1200` Optimizations (`arcane/plugins/hybrid/ikc_opencl_plugin.c`)

1. **`>=128 MiB` `clCreateSubBuffer` `weight_arena` confirmed for all 18 MoE layer slots:**
   - Verified `stage_open` packs all 18 slots (`ffn_router`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, attention, norms) plus `output_norm` and `lm_head` into one 256B-aligned `CL_MEM_READ_ONLY` `weight_arena` (`>=128 MiB`). Critically, this keeps the `108.0 MiB` `ffn_gate_exps`, `108.0 MiB` `ffn_up_exps`, `1.0 MiB` `ffn_gate_inp` router, and `<5 MiB` attention projections in discrete VRAM instead of hitting the AMD PAL `<128 MiB` `1.8 GB/s` silent host-read cliff.
2. **Pure OpenCL 1.2 `IKC_HAVE_WAVE32_LDS` MoE `Q4_K`/`Q6_K` + fused 2-launch dispatch (no `cl_khr_subgroups`, Intel SG16 untouched):**
   - Added `q4_k_lane16_half` / `q4_k_row_lane16_lds` (reused by `q4_k_row_lane32`) and wave32 LDS fast paths in `ikc_real_moe_matvec_q4_k` (4 rows/WG64, exact 16-lane reduction order) and `ikc_real_moe_matvec_q6_k` (2 rows/WG64, zero idle lanes even for `nb=3`).
   - Added fused `ikc_real_moe_gu_swiglu_q4_k` (8 rows/WG128, handles arbitrary `rows * top_k`, reuses `x`, eliminates `su` and `ikc_tf_swiglu`) + double-buffered LDS `ikc_real_moe_down_all_q4_k` (8 rows/WG128) and `ikc_real_moe_down_all_q6_k` (4 rows/WG128), collapsing **`40` MoE kernel launches + `EnqueueFillBuffer` per layer down to `2` launches** (preserving exact `j=0..top_k-1` accumulation order; `sg` sized to `max(max_dim, top_k * expert_ffn_dim)` with full overflow & VRAM accounting).
   - Isolated cold-L2 (`40 MiB` flush) `gfx1200` micro-benchmarks (`E=16, top_k=8, H=2048, eeff=768`):
     - `Q4_K` MoE FFN (`20.25 MiB` active): `0.2943 ms` (`72.2 GB/s`) → **`0.1578 ms` (`134.6 GB/s`, `1.86×`, `max_abs=0.000e+00`, `rel_L2=0.000e+00`)**.
     - `Q6_K` down MoE FFN (`23.34 MiB` active): `0.3119 ms` (`78.5 GB/s`) → **`0.1518 ms` (`161.2 GB/s`, `2.05×`, `rel_L2=8.521e-08`)**.
     - Live `clGetEventProfilingInfo` (boosted Step 20): `ikc_real_moe_gu_swiglu_q4_k` **`58.56 us` (`242 GB/s`)**, `ikc_real_moe_down_all_q6_k` **`44.72 us` (`231 GB/s`)**.
3. **Multi-WG `float4` MoE router + parallel 64-lane softmax/top-k (eliminated `1.38 ms` / 2 layers bottleneck):**
   - Binary-searching `stage1` in `46/2` exposed **`ikc_real_moe_router_topk`** as the dominant remaining bottleneck: its 1-WG uncoalesced `8 KiB`-strided `128×2048` dot product plus serial `lid==0` `exp()`/division/1024-step selection + private `uchar used[256]` stack array consumed **`1.42 ms` across 2 layers** (`no_dot_keep_smax = 1.74 ms`, `keep_dot_no_smax = 2.34 ms`, `distinct_experts_stub = 1.45 ms`, vs `2.83 ms` unoptimized router).
   - Replaced on `use_wave32_lds && max_wg_size >= 128u` (`E <= 256, top_k <= 16, E <= H`) with:
     - `ikc_real_moe_router_logits_f32`: multi-WG `float4` coalesced GEMV (4 rows/WG128 across all WGPs, reusing dead `sq` scratch — zero extra VRAM).
     - `ikc_real_moe_topk_from_logits`: parallel 64-lane `max`/`exp`/sum/division/top-k tree reduction using `__local` arrays only (zero private-array scratch spill, exact tie-breaking and `NaN`/`Inf`/`renorm` safety).

## Live `Qwen3-30B-A3B-Q4_K_M` Results (Prompt: `"The capital of France is"`, `--ignore-eos`)

| Config | `prefill` (ms) | `stage0` (ms) | `bnd` (ms) | `stage1` (ms) | `lm_head` (ms) | Decode (ms/tok) | `decode_tok_s` | vs Single B70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single B70 `48L+lm`, `ctx=64 s=24` (base) | 64.71 | 36.0573 | — | — | 2.6121 | 38.6890 | 25.85 | 1.000× |
| Single B70 `48L+lm`, `ctx=128 s=24` (base) | 64.48 | 36.0588 | — | — | 2.5515 | 38.6542 | 25.87 | 1.000× |
| Single B70 `48L+lm`, `ctx=64 s=32` (base) | 64.81 | 36.3059 | — | — | 2.6113 | 38.8892 | 25.71 | 1.000× |
| Single B70 `48L+lm`, `ctx=64 s=24` (final) | 64.84 | 36.0637 | — | — | 2.6047 | 38.7068 | 25.84 | 1.000× |
| Single B70 `48L+lm`, `ctx=128 s=24` (final) | 65.49 | 36.0809 | — | — | 2.5575 | 38.6437 | 25.88 | 1.000× |
| Single B70 `48L+lm`, `ctx=64 s=32` (final) | 65.74 | 36.3223 | — | — | 2.5981 | 38.9209 | 25.69 | 1.000× |
| Hybrid `47/1` `B70[0,47)+AMD[47,48)+lm`, `ctx=64 s=24` (base) | 73.85 | 35.4035 | 0.1145 | 1.8364 | 1.3635 | 38.7388 | 25.81 | 0.999× |
| **Hybrid `47/1`, `ctx=64 s=24` (final)** | **72.50** | 35.3726 | 0.1321 | **1.0084** (**1.82×**) | 1.9565 | **38.3909** | **26.05** | **1.008×** |
| Hybrid `47/1`, `ctx=128 s=24` (base) | 73.58 | 35.3723 | 0.1017 | 1.8723 | 1.9667 | 39.4252 | 25.36 | 0.980× |
| **Hybrid `47/1`, `ctx=128 s=24` (final)** | **72.70** | 35.3718 | 0.1163 | **1.0035** (**1.87×**) | 1.9744 | **38.6062** | **25.90** | **1.001×** |
| Hybrid `47/1`, `ctx=64 s=32` (base) | 74.20 | 35.6526 | 0.1146 | 1.9148 | 1.9722 | 39.6221 | 25.24 | 0.982× |
| **Hybrid `47/1`, `ctx=64 s=32` (final)** | **72.31** | 35.6782 | 0.1197 | **1.0193** (**1.88×**) | 1.9540 | **38.5279** | **25.96** | **1.010×** |
| Hybrid `46/2` `B70[0,46)+AMD[46,48)+lm`, `ctx=64 s=24` (base) | 73.66 | 34.5798 | 0.1088 | 3.3228 | 1.9831 | 39.9004 | 25.06 | 0.970× |
| **Hybrid `46/2`, `ctx=64 s=24` (final)** | **72.34** | 34.5576 | 0.1226 | **1.5012** (**2.21×**) | 1.9699 | **37.9450** | **26.35** | **1.020×** |
| Hybrid `46/2`, `ctx=128 s=24` (base) | 72.26 | 34.6471 | 0.1115 | 3.2701 | 1.9658 | 39.8404 | 25.10 | 0.970× |
| **Hybrid `46/2`, `ctx=128 s=24` (final)** | **71.75** | 34.6374 | 0.1304 | **1.5039** (**2.17×**) | 1.9719 | **38.2114** | **26.17** | **1.011×** |
| Hybrid `46/2`, `ctx=64 s=32` (base) | 74.64 | 34.8525 | 0.1022 | 3.2556 | 1.6442 | 39.7303 | 25.17 | 0.979× |
| **Hybrid `46/2`, `ctx=64 s=32` (final)** | **70.74** | 34.8227 | 0.1362 | **1.4799** (**2.20×**) | **1.4641** | **38.0469** | **26.28** | **1.023×** |
| Hybrid `AMD[0,2)+B70[2,48)+lm`, `ctx=64 s=24` (base) | 75.84 | 3.2911 (AMD) | 0.1987 | 34.5156 (B70) | 2.5796 | 40.7072 | 24.57 | 0.950× |
| **Hybrid `AMD[0,2)+B70[2,48)+lm`, `ctx=64 s=24` (final)** | **71.40** | **1.5413** (**2.14×**) | 0.2716 | 34.4856 (B70) | 2.5883 | **38.9597** | **25.67** | `0.993×` |
| Hybrid `AMD[0,2)+B70[2,48)+lm`, `ctx=128 s=24` (base) | 76.00 | 3.3080 (AMD) | 0.2278 | 34.5908 (B70) | 2.5850 | 40.7377 | 24.55 | 0.949× |
| **Hybrid `AMD[0,2)+B70[2,48)+lm`, `ctx=128 s=24` (final)** | **71.95** | **1.6087** (**2.06×**) | 0.3435 | 34.5500 (B70) | 2.5850 | **39.3135** | **25.44** | `0.983×` |
| Hybrid `AMD[0,2)+B70[2,48)+lm`, `ctx=64 s=32` (base) | 75.32 | 3.3351 (AMD) | 0.2620 | 34.7939 (B70) | 2.5802 | 41.1631 | 24.29 | 0.945× |
| **Hybrid `AMD[0,2)+B70[2,48)+lm`, `ctx=64 s=32` (final)** | **71.42** | **1.5980** (**2.09×**) | 0.2624 | 34.7435 (B70) | 2.5977 | **39.3795** | **25.39** | `0.988×` |

- **Marginal MoE layer cost on AMD RX 9060 XT (`46/2` − `47/1`):** dropped from **`1.398 ms/layer`** (base) to **`0.493 ms/layer`** (**`2.84×` faster**, and **`1.52×` faster than Intel Arc Pro B70's `0.75 ms/layer`**!).
- **2-stage multi-token prefill (5 prompt tokens) on AMD:** `47/1` `6.54 → 5.00–5.33 ms` (`1.23–1.31×`); `46/2` `9.34 → 6.09–7.56 ms` (`1.24–1.53×`); `AMD[0,2)+B70[2,48)` `9.45 → 5.36–5.78 ms` (`1.64–1.76×`).
- Offloading `lm_head` (`243.4 MiB` `Q6_K`, `2.56–2.61 ms` on B70 → `1.46–1.97 ms` on AMD) plus the last 2 MoE layers (`B70[0,46) + AMD[46,48) + AMD lm_head`) makes the **2-vendor hybrid faster than single-GPU B70** across every tested `(ctx, steps)` point (**`26.17–26.35` vs `25.69–25.88 tok/s`**).

## Regression Checks (`Qwen3-8B` & `qwen2.5-0.5b`)

| Model / Config | `stage0` (ms) | `bnd` (ms) | `stage1` (ms) | `lm_head` (ms) | Decode (ms/tok) | `decode_tok_s` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B-Q4_K_M` `34/2 ctx=128` (base) | 21.2822 | 0.0617 | 2.2503 | 1.9282 | 25.9198 | 38.58 |
| **`Qwen3-8B-Q4_K_M` `34/2 ctx=128` (final)** | 21.2572 | 0.1171 | 2.3631 | 2.0296 | **25.9754** | **38.50** |
| `qwen2.5-0.5b-instruct-q8_0` `20/4 ctx=64` (base) | 3.3005 | 0.0605 | 0.6649 | 0.6960 | 4.7610 | 210.04 |
| **`qwen2.5-0.5b-instruct-q8_0` `20/4 ctx=64` (final)** | 3.3015 | 0.0602 | 0.6786 | 0.7207 | **4.8265** | **207.19** |

## Exact Parity vs Single-Stage Intel Arc Pro B70

(`arcane_hybrid_verify_b70.exe`, a scratch-only build targeting `rdevs[1]` instead of iGPU `rdevs[0]`.)

| Run | Token Match | `rel_L2` | `max_abs` | `max_rel_L2` | `lm_head_host` | Teardown / Unload |
|---|---|---:|---:|---:|---|---|
| `Qwen3-30B-A3B` `46/2 ctx=64 s=24` (base) | **24/24 exact** | `1.420e-6` | `2.670e-5` | `5.646e-6` | **24/24** | `pass=true`, `unloaded=true` |
| `Qwen3-30B-A3B` `AMD[0,2)+B70[2,48) ctx=64 s=24` (base) | `4/24` (see note) | `4.452e-4` | `1.054e-2` | `1.155` | **24/24** | `unloaded=true` |
| **`Qwen3-30B-A3B` `47/1 ctx=64 s=24` (final)** | **24/24 exact** | **`1.262e-6`** | `1.526e-5` | `5.596e-6` | **24/24** | `pass=true`, `unloaded=true` |
| **`Qwen3-30B-A3B` `46/2 ctx=64 s=24` (final)** | **24/24 exact** | **`1.980e-6`** | `4.196e-5` | `1.866e-5` | **24/24** | `pass=true`, `unloaded=true` |
| **`Qwen3-30B-A3B` `46/2 ctx=128 s=32` (final)** | **32/32 exact** | **`1.980e-6`** | `4.196e-5` | `1.866e-5` | **32/32** | `pass=true`, `unloaded=true` |
| `Qwen3-30B-A3B` `AMD[0,2)+B70[2,48) ctx=64 s=24` (final) | `4/24` (see note) | `4.946e-4` | `9.931e-3` | `1.154` | **24/24** | `unloaded=true` |
| **`Qwen3-8B` `34/2 ctx=128 s=24` (final)** | **24/24 exact** | **`8.618e-6`** | `3.119e-4` | `2.814e-5` | **24/24** | `pass=true`, `unloaded=true` |
| **`qwen2.5-0.5b` `20/4 ctx=64 s=24` (final)** | **24/24 exact** | **`5.579e-7`** | `2.670e-5` | `2.861e-4` | **24/24** | `pass=true`, `unloaded=true` |

- **Coherent outputs:** Single B70, `47/1`, and `46/2` generated identical tokens at both 24 and 32 steps: `" Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital"`.
- **`AMD[0,2)+B70[2,48)` note:** Even on unmodified baseline `{16,4}`, propagating AMD layers `0–1` through 46 subsequent B70 MoE layers gives `rel_L2=4.452e-4` (final `4.946e-4`, tighter than `Qwen3-8B` Hybrid A `6.651e-4`), flipping a near-tied logit after `" Paris."` to a coherent alternative (`" Paris. Which of the following is the capital of Germany? A. Berlin B. Munich C. Hamburg D. Frankfurt"`).

## Build & Hygiene Verification

- **Win11 MSVC:** `ikc_opencl_plugin.dll` exit `0` (`/O2 /fp:precise /LD /std:c11 /W3`, `0` new warnings); `arcane_hybrid_run.exe` exit `0` (`/O2 /fp:precise /EHsc /std:c++20 /W3`).
- **WSL GCC `-Werror`:** `gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared` exit `0` (`0` warnings/errors).
- **Hygiene:** `PII_CHECK=CLEAN`, `LLAMA_SERVER_RUNNING=1` (PID `11556` untouched, `14.381 GiB` dedicated VRAM), `ORPHANS=0`, `C:` free space `21.84 GiB`.
