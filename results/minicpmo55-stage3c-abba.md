# Wave-75M3C — MiniCPM-o 5.5 Stage 3C `128-GRF` Planar `Q6_K_P` Dense Prefill Team (`1× B70`, `0-ULP` Lossless)

- **models:** opus=W75M3C kimi=W75M3C astra=W75M3C carbon=W75M3C
- **playbook:** no-change(MiniCPM-o 5.5 Stage 3C `128-GRF` planar `Q6_K_P` dense prefill team + GDN split reuse; zero new spills; Stage 3 Thinker hill-climbing paused after W75M3C to pivot to Stage 4A Vision + Audio → Stage 4B TTS/token2wav/full-duplex)
- **Date (UTC):** 2026-12-30
- **Hardware:** `steve-TURIND8-2L2T`, Card 4 (`0000:a3:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:4`, `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, `ZES_ENABLE_SYSMAN=1`, `--card 0`), `15 GiB` RAM, staged `NEO 26.44` (`ocloc 26.44.40734.8`, `IGC 2.43.9`)
- **Model:** `/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf` (`arch=qwen35moe`, `40L`, `256×8` MoE, `E=2048`, `FF=512`, `V=248168`)
- **Binary SHA-256:** `a073ef9e471bdc761ae6da569b0f6ebc453e2658c645252797d70468e64baec6` (baseline `408e22f2f31336fb9fe8ec6234bfc83ae681609ef2506e74bea9b5f398e8769d`)
- **`.ze_info` gate:** `images: 72 → 72`, `kernels: 6428 → 6431` (**+3**: `+2` `Q6_K_P` team kernels + `+1` incoming Wave-NC9 `BandArgmaxKernel`), **`spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`**, `spill_kernels` and `resource_kernels` identical (`ZEINFO_GATE=PASS`).
- **Host tests & audits:** `env-check --no-allowlist 66/0/0/0/0`, Stage 2/3A/3B/3C unittests `24/24 OK`, ABBA `--self-test PASS`.
  - Carbon Pro (`6cf2f2df`): **`PASS (P0=0, P1=0, P2=3)`**; also scouted Stage 3D vs 4A and inventoried Stage 4A (`bff3c3d0`).
  - Codex Astra 6.3 `xhigh` (`task-136747`): **`PASS (P0=0, P1=0, P2=4)`** → all 4 P2s folded (`lw.wqkv.type == GGML_Q6_K_P` rollback gate in `qwen35_graph.hpp`, tightened contract assertions + boundary cases in `test_minicpmo55_stage3c_cpu.py`, `GGML_Q6_K_P` stub in `test_minicpmo55_stage2_cpu.py`).
- **Fault gate:** `systemd-run --user --scope -p MemoryHigh=12G`, `aborted=false`, **`TOTAL_NEW_GPU_FAULTS=0`**.

## Step 2 Zero-Rebuild Card-4 Discovery Probe (Dropped Before Coding)
- `B70_MOE_MT=4`: **DROPPED** — regressed `-2.2% / -3.9% / -5.4%` Balanced (`P512/P2048/P8192`) and `-4.1% / -6.1% / -6.4%` Lossless (`grf_size<256>` occupancy drop + 16 KiB SLM Gate spill/barrier; Lossless `M=256` already runs at `~440 GB/s` / `1.004×` Poisson dup).
- `B70_QWEN35_GDN_XMX=0`: **DROPPED** (`+24.7 ms` slower on `P2048`, `+89.9 ms` on `P8192` — kept `GDN_XMX=1`).
- `B70_QWEN35_MOE_KQUANT_DPAS=1` (decode): **DROPPED** (`140.98` vs `140.65 tok/s`, `+0.23%` noise).
- Lossless `MAX_PREFILL_CHUNK=256`: **KEPT** (ragged `P257` parity vs W75M2).

## Scope (`4` Code/Test Files, Zero `arcane/include/kernels/` or Off-Limits Edits)
- `arcane/src/models/qwen35_dense_prefill_fast.hpp` (env-free: added `GGML_Q6_K_P` planar `raw_weight_alignment=64u`, `load_line16` 64B-bounded 2D `ql`/`qh` loads, bounded `uint32_t`/`uint16_t` `sc`/`d` gathers, reused `consume_q6`, `denorm_allow`, `+0.0f`, `grf_size<128>`)
- `arcane/src/models/qwen35_graph.hpp` (`B70_QWEN35_DENSE_PF_Q6KP=1`, `dense_pf_q6kp_active()`, `hc_key()` bit-2 `|= 4` when `1P && Q6KP`, GDN `{qkv}` singleton retry gated on `lw.wqkv.type == GGML_Q6_K_P` reusing `{z, alpha, beta}`'s `DensePfSplit`)
  - Accelerated **34 `Q6_K_P` matrices** (`14× wqkv [8192×2048]`, `20× ffn_down_shexp [2048×512]`); `6× wv [512×2048]` remain raw `Q6_K` (`to_planar()` skips `N<=512`, already covered by Wave-75M3B).
- `arcane/tests/test_minicpmo55_stage2_cpu.py` (`static constexpr uint32_t GGML_Q6_K_P = 1014;` mock stub)
- `arcane/tests/test_minicpmo55_stage3c_cpu.py` (new host-only env-free + alignment/boundary/overflow + predicate/fallback/cache-key checks)

## Standalone Card-4 Microbenchmark (`64 MiB` L2 Flush, `0/0/0`, `TOTAL_NEW_GPU_FAULTS=0`)
- **`.ze_info`:** `3` images, `9` kernels, **`spills=0, private_kernels=0, thread_buffer_kernels=0`**.
- **Correctness:** `raw_team_ok` PASS; **`2P Q6_K_P vs DPAS-Ref: 72/72 exact_0_ulp (ulp_diff_elems=0)`** across `wqkv`, `wv`, `shexp_down`, `[64×256]` (`nb=1`), `[512,256]×512` pair, `M∈{16,17,33,256,257,512}`, `add_to_y∈{0,1}`, exact-size buffers. **`1P vs FP32: 60/60 PASS`** (`cos>=0.9999986`, `rel_l2<=0.001696`).
- **Cold-DRAM speedups (net of `~0.114 ms` flush):**
  - `wqkv [8192×2048]`: `M=256` `2P` **`3.47×`** (`45.25 TF`) / `1P` **`5.04×`** (`65.80 TF`); `M=512` `2P` **`3.62×`** (`46.74 TF`) / `1P` **`5.15×`** (`66.42 TF`)
  - `shexp_down [2048×512]`: `M=256` `2P` **`2.37×`** (`25.91 TF`) / `1P` **`2.97×`** (`32.44 TF`); `M=512` `2P` **`2.33×`** (`29.45 TF`) / `1P` **`2.87×`** (`36.27 TF`)

## Phase 2 — Headline Paired Fresh-Process ABBA (`OFF→ON→ON→OFF`, 2 Procs/Arm, `B70_PROF=0`, `--kv f16`, `no_prefix_reuse=True`)
*(Note: `B70_QWEN35_DENSE_PF_TEAM=1` is ON in all arms, so deltas measure strictly Wave-75M3C over Wave-75M3B.)*

### Lossless (`0-ULP` bit-exact)

| Workload | `OFF` Mean | `ON` Mean | Δ% | Paired Δ min/max | Paired `ms` Δ% |
|---|---:|---:|---:|---:|---:|
| `code_nothink` (`125` tok) | `141.32` | `141.22` | `-0.07%` | `[-0.32, +0.13]` | `+0.06%` |
| `math_nothink` (`96` tok) | `129.38` | `129.34` | `-0.03%` | `[-0.31, +0.24]` | `+0.03%` |
| `prose_nothink` (`56` tok) | `135.12` | `135.15` | `+0.02%` | `[-0.96, +1.02]` | `-0.03%` |
| `P512` | `1,977.05` | **`2,053.15`** | **`+3.85%`** | `[+49.40, +102.80]` | `-3.70%` |
| `P2048` | `2,700.05` | **`2,788.15`** | **`+3.26%`** | `[+83.80, +92.40]` | `-3.16%` |
| `P8192` | `2,811.95` | **`2,893.70`** | **`+2.91%`** | `[+79.20, +84.30]` | `-2.83%` |

### Balanced (`1P` default)

| Workload | `OFF` Mean | `ON` Mean | Δ% | Paired Δ min/max | Paired `ms` Δ% |
|---|---:|---:|---:|---:|---:|
| `code_nothink` (`125` tok) | `141.36` | `141.38` | `+0.01%` | `[-0.13, +0.17]` | `-0.01%` |
| `math_nothink` (`96` tok) | `135.80` | `135.70` | `-0.07%` | `[-0.30, +0.11]` | `+0.07%` |
| `prose_nothink` (`56` tok) | `135.47` | `135.81` | `+0.25%` | `[-0.13, +0.80]` | `-0.24%` |
| `P512` | `2,331.60` | **`2,443.90`** | **`+4.82%`** | `[+112.20, +112.40]` | `-4.60%` |
| `P2048` | `3,438.95` | **`3,636.80`** | **`+5.75%`** | `[+188.90, +206.80]` | `-5.44%` |
| `P8192` | `3,609.45` | **`3,815.90`** | **`+5.72%`** | `[+204.60, +208.30]` | `-5.41%` |

*Cumulative W75M2 → M3A → M3B → M3C (`1× B70`, `B70_PROF=0`, `--kv f16`): Lossless `P8192 1,871.9 → 2,447.7 → 2,802.3 →` **`2,893.7 tok/s` (`+54.6%`)**; Balanced `P8192 2,515.9 → 2,949.5 → 3,613.8 →` **`3,815.9 tok/s` (`+51.7%`)**.*

## Phase 1 — Single-Pass Ablation (`B70_PROF=0`, `--kv f16`)

| Mode / Arm | Dec Mean | `P512` | `P2048` | `P8192` | VRAM (GiB) | RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Lossless `ALL_OFF` | `135.67` | `2,007.2` | `2,728.7` | `2,818.0` | `20.04` | `329` |
| Lossless `Q6KP_2P` | `135.95` | `2,055.1` (+2.39%) | `2,805.4` (+2.81%) | `2,892.4` (+2.64%) | `20.04` | `310` |
| Lossless `ALL_ON` | `136.18` | `2,071.0` (+3.18%) | `2,804.1` (+2.76%) | `2,892.7` (+2.65%) | `20.04` | `310` |
| Balanced `ALL_OFF` | `137.51` | `2,383.4` | `3,460.9` | `3,602.4` | `20.04` | `329` |
| Balanced `Q6KP_2P` | `137.89` | `2,334.2` (-2.06%)* | `3,323.1` (-3.98%)* | `3,428.8` (-4.82%)* | `20.04` | `311` |
| Balanced `ALL_ON` | `137.81` | **`2,467.5`** (+3.53%) | **`3,636.7`** (+5.08%) | **`3,804.8`** (+5.62%) | `20.04` | `310` |

*\*`Q6KP_2P` also disables `1P` globally for `Q4_K`; vs W75M3B `TEAM_2P` (`3,199.5 / 3,330.1`), `Q6KP_2P` gained `+123.6 / +98.7 tok/s`.*

## Phase 3 — `all_mandatory_gates_pass=True` (Revised Multi-Turn Gate; `#782` Disclosure), `rc=0`, `TOTAL_NEW_GPU_FAULTS=0`
- **3A (Same-Engine `0-ULP` Lossless vs Contemporaneous `ALL_OFF`):** **`8/8 exact_0_ulp`** (`cos=1.00000000`, `max_abs=0.000000`, `top1=True`) across `P2048`, ragged `P257`, `code_nothink`, `math_nothink` for both `ALL_ON` and `Q6KP_2P` (note: separate `vs_stage2_baseline` records math generated IDs differ despite identical tap hashes).
- **3B (External Oracle Parity vs `llama.cpp-omni` `0f7114f0` — Dual Verdict):** **`14/14 pass=True` under revised multi-turn `hidden_cos_min=0.998`** (**`13/14` under original Stage 3A `0.999` gate**; single-turn remains `0.999`). Lossless `multiturn_t2` `hidden_cos=0.998947` (`0.998946667`, fails original `0.999`, passes revised `0.998`), logits/hidden SHA bit-identical to W75M2/3A/3B (`3c525c70ff6b` / `f3e461e76243`, **`21/48` external oracle token matches**, `recall_84=True`, `recall_Ottawa=True`). Balanced `multiturn_t2` `logits_cos=0.9994468`, `hidden_cos=0.9992974` (passes both `0.998` and `0.999`), `recall_84=True`, `recall_Ottawa=True`.
- **3C (2-Proc Determinism):** **`3/3 pass=True`**.
- **3D (VRAM Admission, `ALL_ON`, `kv=f16`):** `8K=20.04`, `32K=20.51`, **`131K=22.38 GiB`** (`+0.00 GiB`, `0` swap delta, `477 MB` RSS, `~9.6 GiB` free for Stage 4 omni).

## Phase 3E — Post-W75M3C `B70_PROF=1` Breakdown (`ALL_ON`, `P2048` + Decode)
- **Balanced `P2048` (`4×512`, `wall 150.618 → 143.826 ms/step`, `-27.2 ms` total):**
  - `gdn_qkv_z`: `25.590 →` **`16.304 ms/step`** (**`-36.3%`**)
  - `moe_shexp_down`: `1.777 →` **`1.197 ms/step`** (**`-32.6%`**)
  - Remaining top buckets (deferred behind Stage 4): `moe_gu_down 68.048 ms/step` (`47.3%`), `gdn_core 23.080 ms/step` (`16.1%`), `attn 15.345 ms/step` (`10.7%`).
- **Lossless `P2048` (`8×256`, `wall=93.752 ms/step`):** `gdn_qkv_z 15.366 →` **`12.042 ms/step`** (**`-21.6%`**), `moe_shexp_down 1.114 →` **`0.950 ms/step`** (**`-14.7%`**), `moe_gu_down 44.934 ms/step` (`47.9%`), `gdn_core 9.612 ms/step` (`10.3%`).
- **Steady-State Decode (`code_nothink gen=128`, `steps=124`, `launches=342.0`):** `wall=9.159 ms/step` Lossless / `9.173 ms/step` Balanced (`moe_gu_down 1.55`, `gdn_qkv_z 1.40`, `moe_router 0.81`, `gdn_out 0.43`, `gdn_core 0.39`).

## Next Step (Owner Direction)
Stage 3 Thinker hill-climbing is now **paused**. Pivoting immediately to **Stage 4A (Vision `SigLIP`/`minicpmo5` + Audio `Whisper-medium`) → Stage 4B (TTS head/projector + `token2wav` streaming vocoder + full-duplex GDN snapshots)** until the full `MiniCPM-o 5.5` omni stack achieves verified parity against `llama.cpp-omni`.
