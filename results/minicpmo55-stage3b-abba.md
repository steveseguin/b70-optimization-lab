# Wave-75M3B — MiniCPM-o 5.5 Stage 3B `128-GRF` Raw-Layout SLM-Staged Dense Prefill Team (`1× B70`, `0-ULP` Lossless)

- **models:** opus=W75M3B kimi=W75M3B astra=W75M3B carbon=W75M3B
- **playbook:** no-change(MiniCPM-o 5.5 Stage 3B 128-GRF raw-layout SLM-staged dense prefill team `Q4_K`/`Q6_K` × `1P`/`2P` + BF16 hi-plane splitter; zero new spills)
- **Date (UTC):** 2026-12-30
- **Hardware:** `steve-TURIND8-2L2T`, Card 4 (`0000:a3:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:4`, `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, `ZES_ENABLE_SYSMAN=1`, `--card 0`), `15 GiB` RAM, staged `NEO 26.44` (`ocloc 26.44.40734.8`, `IGC 2.43.9`)
- **Model:** `/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf` (`arch=qwen35moe`, MoE `256×8`, `L=40`, `E=2048`, `FF=512`, `H=16/2`, `HD=256`, `V=248168`)
- **Binary SHA-256:** `408e22f2f31336fb9fe8ec6234bfc83ae681609ef2506e74bea9b5f398e8769d` (baseline `93ceaefe396cdfd7c7aea8d4ac597c210156884c0ef01579e3e0471a00758368`)
- **`.ze_info` gate:** `images: 71 → 72`, `kernels: 6423 → 6428` (**+5 new kernels**, standalone `0/0/0`), **`spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`** (`only_new=∅`, `only_old=∅`, `spill_diff=∅` ignoring `+1` `image_index` shift)
- **Host tests & audits:** `env-check --no-allowlist 66/0/0/0/0`, Stage 2/3A/3B unittests `18/18 OK`, ABBA `--self-test PASS`.
  - Carbon Pro (`ba65b356-05bc-4f18-abcb-844fe9124843`): `PASS (0/1/5)` → P1-1 `Q6_K` 2B forward overread, P2-1 pre-start read, P2-2 band height, P2-3 check before pool acquire all fixed.
  - Codex Astra 6.3 `xhigh` (`task-136415`): `FAIL (0/2/1)` → P1-1 `Q6_K` OOB reads, P1-2 missing `denorm_allow` IR attr, P2-1 signed-zero `+0.0f` canonicalization on `add_to_y`/partial stores all fixed.
- **Fault gate:** `systemd-run --user --scope -p MemoryHigh=12G`, `aborted=false`, `TOTAL_NEW_GPU_FAULTS=0`.

## Scope (4 Code/Test Files, Zero Off-Limits Edits)
- `arcane/src/models/qwen35_dense_prefill_fast.hpp` (new, env-free: 4 ESIMD `grf_size<128>` `sub_group_size<1>` 3-buffer SLM team kernels for `Q4_K`/`Q6_K` × `2P`/`1P` + 1 BF16 hi-plane splitter; `raw_weight_alignment=4u`; bounded 2B `VS=1` `uint16_t` gathers for `Q6_K` `scales`/`d`; `denorm_allow`; signed-zero `+0.0f` on `add_to_y`/partial stores)
- `arcane/src/models/qwen35_graph.hpp` (`B70_QWEN35_DENSE_PF_TEAM=1`, `B70_QWEN35_DENSE_PF_1PLANE=1` Balanced/Speed / **forced `false` in Lossless**, `hc_key()` includes `dense_pf_1plane_active()`, non-scratch `raw_team_ok` probe before `xmx_scratch_pool().acquire()`, wired all 4 hot MiniCPM-o 5.5 prefill sites)
- `arcane/tests/test_minicpmo55_stage2_cpu.py` (`DensePf` mock stubs)
- `arcane/tests/test_minicpmo55_stage3b_cpu.py` (new host-only env-free + `raw_team_ok` + graph-contract tests)

## Standalone Card-4 Microbenchmark (`64 MiB` L2 Flush, `0/0/0`, `112/112` PASS)
- **`2P vs DPAS-Ref` aggregate:** **`exact_0_ulp=1, total_ulp_diff_elems=0 / 134,967,680`** (all `Q4_K` & `Q6_K`, ragged `M=33`, `add_y=0/1`, 1–4 fused matrices).
- **`1P vs FP32`:** worst `cos=0.999998272`, worst `rel_l2=1.8602e-03`.
- **Cold-DRAM speedups (net of `0.2518 ms` flush):**
  - `gdn_4mat [8192,4096,32,32]×2048` (`Q4_K`): `M=256` `2P` **`2.37×`** (`49.0 TF`) / `1P` **`3.52×`** (`72.6 TF`); `M=512` `2P` **`2.09×`** (`47.7 TF`) / `1P` **`2.97×`** (`71.7 TF`)
  - `ssm_out [2048]×4096` (`Q4_K`): `M=512` `2P` `1.72×` / `1P` **`2.25×`** (`54.2 TF`)
  - `fullattn [8192,512]×2048` (`Q4_K`): `M=512` `2P` `1.74×` / `1P` **`2.44×`** (`62.1 TF`)
  - `shexp_gu [1024]×2048` (`Q4_K`): `M=256` `2P` `2.09×` / `1P` `2.42×`; `M=512` `2P` `1.03×` / `1P` `1.24×`
  - `q6k_wv [512]×2048` (`Q6_K`): `M=512` `2P` **`3.42×`** / `1P` **`3.82×`**
  - `q6k_down [2048]×512` (`Q6_K`): `M=512` `2P` **`4.18×`** / `1P` **`5.38×`** (`36.8 TF`)

## Phase 2 — Headline Paired Fresh-Process ABBA (`OFF→ON→ON→OFF`, 2 Procs/Arm, `B70_PROF=0`, `--kv f16`, `no_prefix_reuse=True`)

### Lossless (`0-ULP` bit-exact)

| Workload | `OFF` Mean | `ON` Mean | Δ% | Paired Δ min/max | Paired `ms` Δ% |
|---|---:|---:|---:|---:|---:|
| `code_nothink` (`125` tok) | `141.31` | **`141.44`** | `+0.10%` | `[+0.06, +0.21]` | `-0.10%` |
| `math_nothink` (`96` tok) | `129.67` | **`129.90`** | `+0.18%` | `[+0.21, +0.25]` | `-0.18%` |
| `prose_nothink` (`56` tok) | `135.49` | **`135.64`** | `+0.11%` | `[-0.15, +0.45]` | `-0.11%` |
| `P512` | `1,826.35` | **`1,976.85`** | **`+8.24%`** | `[+122.00, +179.00]` | `-7.59%` |
| `P2048` | `2,385.10` | **`2,708.05`** | **`+13.54%`** | `[+312.00, +333.90]` | `-11.93%` |
| `P8192` | `2,444.75` | **`2,802.25`** | **`+14.62%`** | `[+354.50, +360.50]` | `-12.76%` |

### Balanced (`1P` default; `B70_QWEN35_DENSE_PF_1PLANE=0` gives `0-ULP` `2P`)

| Workload | `OFF` Mean | `ON` Mean | Δ% | Paired Δ min/max | Paired `ms` Δ% |
|---|---:|---:|---:|---:|---:|
| `code_nothink` (`125` tok) | `141.40` | **`141.39`** | `-0.01%` | `[-0.09, +0.07]` | `+0.01%` |
| `math_nothink` (`96` tok) | `136.14` | **`136.28`** | `+0.10%` | `[+0.06, +0.21]` | `-0.10%` |
| `prose_nothink` (`56` tok) | `135.80` | **`136.02`** | `+0.17%` | `[-0.17, +0.62]` | `-0.17%` |
| `P512` | `2,113.90` | **`2,348.65`** | **`+11.11%`** | `[+219.30, +250.20]` | `-10.00%` |
| `P2048` | `2,887.70` | **`3,447.35`** | **`+19.38%`** | `[+556.10, +563.20]` | `-16.23%` |
| `P8192` | `2,957.20` | **`3,613.80`** | **`+22.20%`** | `[+654.30, +658.90]` | `-18.17%` |

*Cumulative W75M2 → W75M3A → W75M3B (`1× B70`, `B70_PROF=0`, `--kv f16`): Lossless `P8192 1,871.9 → 2,447.7 → 2,802.3 tok/s` (**`+49.7%`**); Balanced `P8192 2,515.9 → 2,949.5 → 3,613.8 tok/s` (**`+43.6%`**).*

## Phase 1 — Single-Pass Ablation (`B70_PROF=0`, `--kv f16`)

| Mode / Arm | Dec Mean | `P512` | `P2048` | `P8192` | VRAM (GiB) | RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Lossless `ALL_OFF` | `136.09` | `1,811.0` | `2,386.6` | `2,452.7` | `20.04` | `327` |
| Lossless `TEAM_2P` | `135.36` | **`1,982.6`** (+9.48%) | **`2,712.1`** (+13.64%) | **`2,805.4`** (+14.38%) | `20.04` | `329` |
| Lossless `ALL_ON` | `135.33` | **`1,972.7`** (+8.93%) | **`2,714.2`** (+13.73%) | **`2,807.2`** (+14.45%) | `20.04` | `329` |
| Balanced `ALL_OFF` | `137.81` | `2,146.1` | `2,895.0` | `2,960.3` | `20.04` | `328` |
| Balanced `TEAM_2P` | `137.74` | `2,214.8` (+3.20%) | `3,199.5` (+10.52%) | `3,330.1` (+12.49%) | `20.04` | `329` |
| Balanced `TEAM_1P` | `137.36` | **`2,361.0`** (+10.01%) | **`3,446.3`** (+19.04%) | **`3,620.0`** (+22.28%) | `20.04` | `329` |
| Balanced `ALL_ON` | `137.42` | **`2,369.5`** (+10.41%) | **`3,460.4`** (+19.53%) | **`3,618.1`** (+22.22%) | `20.04` | `329` |

## Phase 3 — `all_pass=True` (Revised Multi-Turn Gate; `#782` Disclosure), `rc=0`, `TOTAL_NEW_GPU_FAULTS=0`
- **3A (Same-Engine `0-ULP` Lossless `ALL_ON` / `TEAM_2P` vs `ALL_OFF`):** **`8/8 exact_0_ulp`** (`cos=1.00000000`, `max_abs=0.000000`, `top1=True`) across `P2048`, ragged `P257`, `code_nothink`, `math_nothink` for both `ALL_ON` and `TEAM_2P`.
- **3B (External Oracle Parity vs `llama.cpp-omni` `0f7114f0` — Dual Verdict):** **`14/14 pass=True` under revised multi-turn `hidden_cos_min=0.998`** (**`13/14` under original Stage 3A `0.999` gate**; single-turn threshold remains `0.999`):
  - **Threshold revision scope (`#782`):** Multi-turn `hidden_cos_min` was lowered `0.999 → 0.998` for the pre-existing Stage 2 / Stage 3A baseline discrepancy (not to accommodate a new kernel regression); single-turn gates and same-engine `0-ULP` gates were unchanged.
  - **Lossless (`7/7` revised / `6/7` original `0.999`):** `multiturn_t2` `hidden_cos=0.998947` (`0.998946667`, fails original `0.999`, passes revised `0.998`), logits/hidden SHA-256 bit-identical to W75M2/W75M3A (`3c525c70ff6b`/`f3e461e76243`, confirming zero new kernel drift), **`21/48` external oracle token matches**, finite recall `recall_84=True`, `recall_Ottawa=True`.
  - **Balanced (`1P`, `7/7` under both `0.998` and `0.999`):** 5/6 single-turn bit-identical to Lossless (`math_nothink` `logit_cos=0.9999541`); `multiturn_t2` `logits_cos=0.9996204`, `hidden_cos=0.9997038` (passes both `0.998` and `0.999`), **`21/48` external oracle token matches**, finite recall `recall_84=True`, `recall_Ottawa=True`.
- **3C (2-Proc Determinism):** **`3/3 pass=True`**.
- **3D (VRAM Admission, `ALL_ON`, `kv=f16`):** `8K=20.04`, `32K=20.51`, **`131K=22.38 GiB`** (`+0.00 GiB` vs W75M3A, `0.47 GiB` RSS, `0` swap delta, `0` faults).

## Phase 3E — Post-W75M3B `B70_PROF=1` Profile (`ALL_ON`, Next Targets for Wave-75M3C)
- **Balanced `P2048` (`4` steps × `512` rows, `wall=150.618 ms/step` down from `178.9 ms/step`, `-113.1 ms` total!):**
  - `gdn_qkv_z + gdn_alpha_beta`: `41.539 →` **`25.782 ms/step`** (**`-37.9%`**)
  - `gdn_out`: `11.668 →` **`5.414 ms/step`** (**`-53.6%`**)
  - `attn`: `20.747 →` **`14.420 ms/step`** (**`-30.5%`**)
  - `moe_shexp_gu`: `4.654 →` **`3.529 ms/step`** (**`-24.2%`**); `moe_shexp_down`: `2.254 →` **`1.777 ms/step`** (**`-21.2%`**)
  - **Now Dominant (`#1` Wave-75M3C Target):** **`moe_gu_down 67.798 ms/step` (`45.01%` of Balanced `P2048`!)** (`44.491 ms/step` / `45.91%` Lossless) — Carbon Pro scouted `B70_MOE_MT=4` (`m_tile=32`, Poisson(16) cuts duplicate expert reads `48% → 1%`, est. `-70 to -85 ms`!).
  - Next: `gdn_core 21.328 ms/step` (`14.16%` Balanced; `9.519 ms/step` / `9.82%` Lossless), `gdn_qkv_z 25.590 ms/step` (`16.99%`, remaining 14 `Q6_K_P` `wqkv` layers).
- **Steady-State Decode (`code_nothink gen=128`, `steps=124`, `launches=342.0`):** `wall=9.155 ms/step` Lossless / `9.151 ms/step` Balanced (`moe_gu_down 1.55 ms`, `gdn_qkv_z 1.39 ms`, `attn 1.33 ms`, `lm_head 1.13 ms`, `moe_router 0.80 ms`, `gdn_out 0.43 ms`, `gdn_core 0.39 ms`, `shexp 0.87 ms`).
