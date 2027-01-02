# Win11 Wave N — Official `ikc.pyz` Spill Audit, Real-Prompt Flash-GQA `PP_PIPE` (`128/128` Parity), & Post-Flash-GQA 70B `Q4_K_M` Role-Split Model

- **Track:** `N3`
- **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Devices:**
  - `Arc Pro B70`: `Intel(R) Arc(TM) Pro B70 Graphics` (`BMG-G31`, `31.16 GiB`, OpenCL `3.0 NEO`, `cl_intel_subgroups` SG16)
  - `RX 9060 XT`: `AMD Radeon RX 9060 XT` / `gfx1200` (`15.92 GiB` dedicated, OpenCL `2.0 AMD-APP (3661.0) PAL,LC`, `cl_khr_subgroups`, driver HIP `7.0.51384`, COMGR `v3.0`)
- **Safety & Hygiene (live Radeon `llama-server.exe` PID `11556` untouched throughout):**
  - Before: `LLAMA_SERVER_RUNNING=1`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB`.
  - After every benchmark step & final check: `LLAMA_SERVER_RUNNING=1`, identical `StartTime`, RX 9060 XT Dedicated **`14,802.07 MiB` (`+0.00 MiB` delta)**, Shared `1,174.98 MiB` (**`0` WDDM demotions**), `ORPHANS=0`, **`WHEA 17 = 0`**, `python -B tools/ikc/lint_core.py` -> **`0 errors`**.
  - All temporary `.c`, `.dll`, `.exe`, `.obj`, `.ids`, and `.hsaco` artifacts were compiled in temp scratch directories outside the repository and deleted automatically; zero `__pycache__` directories exist inside `experiments/hybrid-wave-n-real-prompt-and-70b/`.
  - Raw structured JSON (path-scrubbed, zero PII): `results/hybrid-win11-wave-n-real-prompt-and-70b-flash-gqa.json` (`109,614 B`). No `git commit` or `git push` performed.

## 1. Official IKC CLI Spill Audit (`ikc.pyz scan --profile amd-rocm`)

Script: `experiments/hybrid-wave-n-real-prompt-and-70b/audit_ikc_flash_gqa.py`

Compiled the Wave M `gfx1200` Flash-GQA + Split-K HIP kernel suite (8 kernels, COMGR `v3.0`, `-O3 -ffp-contract=off`, HSACO `50,688 B`, SHA-256 `a88bdffbf6a422781600bd075de48f51bb9b32909e4d9bc00dd7825a271c4bd4`) to temp scratch and ran:

```powershell
python -B ikc/ikc.pyz scan <temp>/flash_gqa_gfx1200.hsaco --profile amd-rocm --json
```

- **Exit code:** `0`
- **Overall verdict:** **`PASS`** (`"status": "pass"`, `"profile_id": "amd-rocm"`)
- **Totals across all `8` kernels:** `violating_kernels = 0`, `spill_bytes = 0`, `spill_registers = 0`, `vgpr_spill_count = 0`, `sgpr_spill_count = 0`, `scratch_bytes = 0`, `scratch_warnings = 0`, `scratch_inst_count = 0`.

| Kernel | `ikc.pyz` Status | `VGPR` / `SGPR` | `LDS` (B) | `VGPR` / `SGPR` Spill | `spill_bytes` | `scratch_bytes` | `scratch_reported` |
|---|---|---:|---:|---:|---:|---:|---|
| `legacy_tf_gqa` | **pass** | 25 / 43 | 512 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_hd64_bc32` | **pass** | 40 / 31 | 8,192 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_hd128_bc16` | **pass** | 46 / 32 | 8,192 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_hd128_bc32` | **pass** | 46 / 32 | 16,384 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_splitk_hd64` | **pass** | 29 / 30 | 0 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_splitk_hd128` | **pass** | 35 / 30 | 0 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_splitk_g4_hd128` | **pass** | 39 / 26 | 8,192 | 0 / 0 | **0** | **0** | `true` |
| `flash_gqa_splitk_reduce` | **pass** | 7 / 22 | 0 | 0 / 0 | **0** | **0** | `true` |

## 2. Bench 1 — Real-Prompt End-to-End Hybrid Flash-GQA `PP_PIPE` (Live Win11 B70 + RX 9060 XT)

- **Harness:** `experiments/hybrid-wave-n-real-prompt-and-70b/arcane_hybrid_real_prompt.cpp` (adds `--prompt-ids-file`, TTFT / E2E wall accounting, and symmetric Solo B70 reference verification)
- **Driver:** `experiments/hybrid-wave-n-real-prompt-and-70b/bench_real_prompt_pp_pipe.py`
- **Tokenizer:** `arcane/build/windows-intel_gpu_bmg_g31/arcane_tokenizer.exe` (GGUF vocab `E0` / `D` / `Q` pipe) tokenizing a real non-repeating multi-paragraph engineering essay on heterogeneous GPU memory hierarchies, Flash-GQA, micro-batched pipeline parallelism, WDDM safety, and 70B VRAM budgets, sliced cleanly to exact **`M=512`**, **`M=1024`**, and **`M=2048`** prompt tokens -> **`128` greedy tokens** each (`768/768` verified tokens total).
- **Kernel build:** Wave M scratch-only Flash-GQA OpenCL plugin (`ikc_opencl_b70_flash.dll` SG16 + `ikc_opencl_amd_flash.dll` OpenCL 2.0 `cl_khr_subgroups`, avoiding `g_lock` contention; `arcane/plugins/hybrid/` untouched).

### End-to-End Performance & Exact `128/128` Parity (Hybrid Flash-GQA `PP_PIPE` vs Solo B70 Flash-GQA)

> Note: `TTFT` = full prefill + first greedy token `lm_head` argmax. `E2E` = `TTFT` + sum of `127` decode step latencies (`128` tokens emitted). Both sessions use `--verify-solo-b70` with identical `prompt_ids` back-to-back.

| Model (Split, `m_micro`) | `M` | TTFT Pipe / Solo (ms) | TTFT Speedup | Prefill Pipe / Solo (`tok/s`) | Decode Med Pipe / Solo (`tok/s`, `ms/tok`) | E2E Wall Pipe / Solo (ms) | E2E Speedup | `ovlp_fwd` / `ovlp_tot` | Parity / Text Eq | `rel_L2` / `max_abs` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Qwen3-30B-A3B` (`46/2`, `c=256`) | 512 | 3,673.5 / 3,831.3 | **1.043×** | 139.4 / 133.6 | 15.91 (62.84) / 17.13 (58.37) | 11,569.4 / 11,240.5 | 0.972× | 1.005× / 1.012× | **128/128** (`true`) | `9.61e-06` / `4.08e-04` |
| `Qwen3-30B-A3B` (`46/2`, `c=256`) | 1024 | 7,534.1 / 7,889.3 | **1.047×** | 135.9 / 129.8 | 12.35 (80.96) / 13.07 (76.50) | 17,804.9 / 17,600.2 | 0.989× | 1.010× / 1.012× | **128/128** (`true`) | `9.96e-06` / `6.83e-04` |
| `Qwen3-30B-A3B` (`46/2`, `c=256`) | 2048 | 15,775.6 / 16,481.1 | **1.045×** | 129.8 / 124.3 | 8.48 (117.87) / 8.86 (112.90) | **30,705.7** / 30,808.2 | **1.003×** | 1.012× / 1.015× | **128/128** (`true`) | `4.69e-05` / `1.03e-03` |
| `Qwen3-8B` (`32/4`, `c=128`) | 512 | **8,710.6** / 10,012.6 | **1.149×** | 58.8 / 51.1 | **24.55** (40.73) / 23.54 (42.48) | **13,915.7** / 15,428.3 | **1.109×** | 1.022× / 1.024× | **128/128** (`true`) | `1.63e-05` / `5.04e-04` |
| `Qwen3-8B` (`32/4`, `c=128`) | 1024 | **17,626.8** / 20,272.8 | **1.150×** | 58.1 / 50.5 | **18.40** (54.35) / 17.67 (56.60) | **24,647.6** / 27,475.7 | **1.115×** | 1.027× / 1.029× | **128/128** (`true`) | `2.31e-05` / `5.73e-04` |
| `Qwen3-8B` (`32/4`, `c=128`) | 2048 | **35,796.4** / 41,130.1 | **1.149×** | 57.2 / 49.8 | 11.45 (87.36) / 11.76 (85.06) | **46,975.5** / 51,951.6 | **1.106×** | 1.030× / 1.032× | **128/128** (`true`) | `4.79e-05` / `8.94e-04` |

- **Honest E2E takeaway:** All six runs achieved **`128/128` exact greedy token parity** and **byte-identical UTF-8 decoded text** (`max rel_L2 <= 4.79e-05`). On `Qwen3-8B` (`32/4`), RX 9060 XT speeds up TTFT by **`1.149–1.150×`** (~`13.0%` shorter wait) and total E2E wall time by **`1.106–1.115×`** (~`9.6–10.3%` shorter) across `M=512..2048`. On `Qwen3-30B-A3B` (`46/2`, capped by live SSN free VRAM), TTFT improves **`1.043–1.047×`** (~`4.1–4.5%` shorter wait) at every prompt length, while the extra `~4.5 ms/tok` 2-layer AMD decode hop makes 128-token E2E `0.972–0.989×` at `M=512/1024` and **`1.003×` (break-even/ahead)** by `M=2048`.

### Verified Decoded-Text Snippets (Verbatim Model Output, Byte-Identical Pipe == Solo)

- **`Qwen3-30B-A3B` (`46/2`, `M=1024`, prompt ended `...Stage 0 computes`):**
  > ` the first micro-batch, Stage 1 computes the second, and the host copies the second micro-batch to Stage 0 while Stage 1 computes the first. This achieves 100% utilization of both devices during prefill.`
  > `For decode, the pipeline parallelism becomes more complex. Each decode step requires a full forward pass through the model, so the host must wait for Stage 0 to compute the first token, then Stage 1 to compute the second...`
- **`Qwen3-8B` (`32/4`, `M=512`, prompt ended `...2. Per-token barrier overhead: a`):**
  > ` 16-thread workgroup must wait for all 16 threads to complete before proceeding, creating a 16-cycle delay per token.`
  > `3. Shared memory bandwidth contention: 128 KiB of shared memory is shared across 16 threads, limiting the effective bandwidth to 128 KiB / 16 = 8 KiB per thread.`
  > `4. Sequential dot product computation: each thread computes a dot product across head_dim, which is O(1) per thread but O(head_dim) per workgroup.`

*(Verbatim greedy LLM continuations confirming coherent natural-language output with zero garbage or NaN; exact engineering numbers in Section 3 come from the calibrated GGML model, not model text.)*

## 3. Bench 2 — Calibrated Post-Flash-GQA 70B `Q4_K_M` Role-Split Model (**PROJECTED** — No Local 70B GGUF)

Script: `experiments/hybrid-wave-n-real-prompt-and-70b/model_70b_q4_split_flash_gqa.py`

> **Measured vs Projected:** No 40 GB 70B GGUF was downloaded. All weight/VRAM figures are exact Llama-3.3-70B-Instruct `Q4_K_M` GGML geometry (`80L`, `H=8192`, `FFN=28672`, GQA `64/8`, `HD=128`, `vocab=128256`, `40L` Q4_K down + `40L` Q6_K down = **`42.56 GB` / `39.63 GiB`**, `avg 490.0 MiB/L`, CPU-mmapped `token_embd` `563.62 MiB`, final-stage `lm_head` Q6_K `821.95 MiB`, BF16 KV = `320 KiB/tok`). All throughput and TTFT figures are **PROJECTIONS** calibrated from:
> - **Measured live Wave J linear/VRAM/PCIe:** B70 eff. layer BW `0.80 × 343.74 = 274.99 GB/s`, AMD PAL `0.90 × 177.73 = 159.96 GB/s`, AMD HIP `0.90 × 137.42 = 123.68 GB/s`, B70 D2H `40.596 GB/s`, AMD H2D `1.754 GB/s`.
> - **Measured live Wave M `q30b_*` attention microkernels (`32/4, HD=128, GQA 8:1`, scaled `2.0×` for 70B's `64/8` heads — same `8:1` group ratio):** OLS fits across `1K/2K/4K`: B70 legacy decode `R²=1.00000`, B70 Split-K `S=16` decode `R²=0.99997`, B70 Flash prefill `R²=0.99988`, AMD OCL Flash prefill `R²=0.99950`, AMD HIP `splitk16_g4` ev `R²=0.96429`. **Honest caveat:** AMD OCL Split-K `S=16` wall-clock pair avg shows host-launch jitter (`R²=0.63934`: `0.148 -> 0.112 -> 0.225 ms`), though its `4K` fit (`0.212 ms`) closely matches measured `0.225 ms`. Cross-check vs `q8b_*` (`32/8`, exact `NKV=8`) at `4K`: B70 Split-K `0.3391` vs `0.3375 ms`, AMD OCL Split-K `0.2255` vs `0.2086 ms`, B70 Flash PP `11.960` vs `11.636 ms`.
> - **Measured live Wave M `Qwen3-8B` linear prefill (current OpenCL plugin, unbatched B70 matvec vs batched AMD `M8` wave32):** `b70_8b_lin = 0.5438 ms/tok/L`, `amd_8b_lin = 0.1276 ms/tok/L`, scaled by exact `4.4348×` linear FLOP ratio.

### A. Idle 48 GB VRAM Budget Matrix (CPU-mmap `token_embd`, BF16 KV; Usable: B70 `30.66 GiB`, AMD `15.42 GiB`, Single PAL Arena `13.53 GiB`)

| `ctx` (`KV` total) | `60/20+AMD_lm` (`B70` / `AMD`) | `56/24+AMD_lm` (`B70` / `AMD`) | `54/26+AMD_lm` (`B70` / `AMD`) | `52/28+AMD_lm` (`B70` / `AMD`) |
|---|---|---|---|---|
| `4096` (`1.25 GiB`) | `29.65 / 10.69` (Fit, 1-arena) | **`27.67 / 12.66` (Fit, 1-arena)** | `26.68 / 13.65` (Fit, multi-arena) | `25.70 / 14.64` (Fit, multi-arena) |
| `8192` (`2.50 GiB`) | `30.59 / 11.00` (Fit, 1-arena) | **`28.55 / 13.04` (Fit, 1-arena)** | `27.53 / 14.06` (Fit, multi-arena) | `26.51 / 15.08` (Fit, multi-arena) |
| `16384` (`5.00 GiB`) | `32.46 / 11.62` (**B70 OOM**) | **`30.30 / 13.79` (Fit, multi-arena)** | **`29.21 / 14.87` (Fit, multi-arena)** | `28.13 / 15.95` (**AMD OOM**) |

- **Key VRAM takeaway:** At `ctx=4K–8K`, **`56/24+AMD_lm`** fits cleanly inside a **single `13.53 GiB` AMD PAL arena**. At `ctx=16K` BF16 KV, **`56/24` and `54/26` are the only balanced splits that fit 48 GB** (`60/20` overflows B70; `52/28` overflows RX 9060 XT). Live SSN (while PID `11556` occupies `14.46 GiB`) still requires `~7.72 GiB` CPU spill or freeing RX 9060 XT.

### B. Wave J (Un-Tiled GQA) vs Wave M/N (Flash-GQA + Split-K `S=16`) — **Projected 70B `Q4_K_M`**

| `ctx` | Split | Fit / 1-Arena | Wave J No-Attn Ref (`tok/s`) | Decode Legacy Un-Tiled (`ms` / `tok/s`) | Decode Flash+Split-K OCL (`ms` / `tok/s`, speedup) | Decode Flash+Split-K HIP `g4` (`tok/s`) | Decode `PP2` Bound (`tok/s`) | Attn-Only Prefill Leg -> Flash (speedup) | Current-Plugin Pipe TTFT Leg -> Flash (speedup) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | `56/24+AMD_lm` | Yes / **Yes** | 5.34 | 793.8 / **1.26** | 235.4 / **4.25** (**3.37×**) | 3.91 | 7.01 | `89.2s -> 17.9s` (**5.00×**) | `615.1s -> 568.3s` (`1.08×`) |
| 4096 | `52/28+AMD_lm` | Yes / No | 5.19 | 800.8 / 1.25 | 239.7 / 4.17 (`3.34×`) | 3.80 | **7.55** | `90.6s -> 18.2s` (**4.99×**) | `572.5s -> 528.6s` (`1.08×`) |
| 8192 | `56/24+AMD_lm` | Yes / **Yes** | 5.34 | 1,383.1 / **0.72** | 278.3 / **3.59** (**4.99×**) | 3.36 | 5.56 | `355.6s -> 72.1s` (**4.94×**) | `1,339.1s -> 1,155.0s` (`1.16×`) |
| 8192 | `52/28+AMD_lm` | Yes / No | 5.19 | 1,388.8 / 0.72 | 281.0 / 3.56 (`4.94×`) | 3.30 | **5.99** | `361.2s -> 73.5s` (**4.91×**) | `1,245.2s -> 1,073.5s` (`1.16×`) |
| 16384 | `56/24+AMD_lm` | **Yes** / No | 5.34 | 2,561.5 / **0.39** | 364.3 / **2.75** (**7.05×**) | 2.63 | 3.94 | `1,420.1s -> 289.6s` (**4.90×**) | `3,124.2s -> 2,394.0s` (`1.31×`) |
| 16384 | `54/26+AMD_lm` | **Yes** / No | 5.27 | 2,563.2 / 0.39 | 363.9 / 2.75 (`7.05×`) | 2.62 | **4.08** | `1,431.3s -> 292.7s` (**4.89×**) | `3,014.0s -> 2,309.1s` (`1.31×`) |

- **Why Flash-GQA transforms 70B decode:** Wave J's linear-only estimate (`5.34 tok/s` at `56/24`) omitted attention. Adding measured un-tiled GQA (`417.8 ms` B70 + `188.8 ms` AMD at `4K`) collapses decode to **`1.26 tok/s @ 4K`**, **`0.72 tok/s @ 8K`**, and **`0.39 tok/s @ 16K`**. Wave M's 0-spill Split-K `S=16` shrinks attention to `38.0 + 10.2 ms @ 4K`, `75.1 + 16.0 ms @ 8K`, and `149.4 + 27.7 ms @ 16K` — recovering **`80%` (`4.25 tok/s`)**, **`67%` (`3.59 tok/s`)**, and **`51%` (`2.75 tok/s`)** of the linear roof (**`3.37×` / `4.99×` / `7.05×`** speedup!).
- **Why OpenCL PAL still beats HIP `7.0` on total 70B decode:** Even though HIP `splitk16_g4` attention is faster, HIP `7.0` linear GEMV (`123.68 GB/s`) trails OpenCL PAL (`159.96 GB/s`), leaving `fl_ocl` faster end-to-end (`4.25` vs `3.91 tok/s @ 4K`).
- **Next TTFT bottleneck clearly exposed:** Flash-GQA cuts attention-only prefill **`~4.9–5.0×`**, but current-plugin TTFT remains dominated by B70's unbatched OpenCL linear matvec (`2.41 ms/tok/L` projected vs AMD's batched `M8` `0.57 ms/tok/L`). Adding batched `M8`/XMX GEMM on B70 (matching native SYCL) is the #1 remaining TTFT lever.
- **PCIe boundary sensitivity (FP32 `[ctx, 8192]`):** `4K` (`128 MiB`) = `79.83 ms` live (`40.6 / 1.75 GB/s`) vs `19.17 ms` Gen4 x8 vs `9.59 ms` Gen5 x8; `8K` (`256 MiB`) = `159.65 ms` vs `38.35 ms`; `16K` (`512 MiB`) = `319.31 ms` vs `76.70 ms`. Decode boundary (`32 KiB`) remains negligible (`0.069 ms/tok`).

## 4. Repro Commands

```powershell
python -B experiments\hybrid-wave-n-real-prompt-and-70b\audit_ikc_flash_gqa.py
python -B experiments\hybrid-wave-n-real-prompt-and-70b\bench_real_prompt_pp_pipe.py
python -B experiments\hybrid-wave-n-real-prompt-and-70b\model_70b_q4_split_flash_gqa.py
python -B tools\ikc\lint_core.py
```
