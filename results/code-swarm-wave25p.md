# Wave-25P Report — `steveseguin/b70-soft-mxfp4` Priorities 1 & 2 (`.st.uc` Cache-Hint A/B + IGC `bmg_g31` K-Loop Audit & Hoisting)

- **Date:** 2026-12-21
- **Commits:** Track B `661d0acb92` (Qwen4 `qwen4_xebit4_moe_fast.hpp` + `qwen4_graph.hpp` + `test_w25p_qwen4_xebit4_moe_cpu.cpp`); Track A `arcane/src/models/deepseek41_unsloth_bal_m32.hpp` (`+33/-9`, committed with this report).
- **Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):** SHA-256 `5626bd2df53cfbefea35877c55a28f702294c16f7018510d37c05f9aba9197f6` (`215,879,136 B`, `206 MiB`, `+41,952 B` vs Wave-25O).
- **Incremental Build:** **6/8 TUs reused** (`inkling2_tu.o`, `qwen35_tu.o`, `other_models_tu.o`, `lfm3_tu.o`, `muse_tu.o`, `b70_engine_main.o`); only `qwen4_tu.o` and `mla_moe_tu.o` recompiled.
- **ELF `.ze_info` Spill Audit:** `images=61 thread_buffer_kernels=33` (`0` new spills/scratch vs Wave-25O). All 5 Wave-25P kernels verified `GRF=128`, `0 B` spill/scratch (`GroupedMoeMt1` SLM `4096 B`, `EsimdQ6KXmxDualQkvM32Kernel<4, true/false>` SLM `8192 B`, `EsimdQ6KXmxWqbRopeM32Kernel<2, true/false>` SLM `4096 B`).
- **Independent Read-Only Audits (Carbon Pro):** Track A (`fe66f8c9`) **`CLEAN`** (`0 P0 / 0 P1 / 4 P2`); Track B (`e5b21ac0`) **`CLEAN`** (`0 P0 / 0 P1 / 5 P2`).
- **Host Gates:** `test_tu_decoupling.py` (`2/2`), `test_dsv41_w22w_stage3_formats_gpu.py` (`SOURCE_CONTRACT_OK`, `157,251` checks), ASan/UBSan `W25P` (`PASS`), `W25I` (`270,336`), `W25J` (`228,096`).
- **Safety:** `TOTAL_NEW_GPU_FAULTS=0`, `0` errors, `0` `earlyoom` kills.
- **Reference Provenance:** Read-only inspection of `steveseguin/b70-soft-mxfp4` (`63b3d0be`) via `gh api` (never cloned or modified).

## 1. Headline Verdict

| Lever | Scope | Verdict | Result |
|---|---|---|---|
| `.st.uc` (`L1=streaming, L2=uncached`) weight loads | Qwen4 XeBit4 MT1/NT2, ESIMD `Q8_0_P` head, DeepSeek `Q8_0_P`/`Q6_K`/`IQ1`/`IQ2` | **NO-GO (all shapes)** | Verified emitted in `ocloc disasm` (`0x041A0580 load.ugm.d32.a64.st.uc`), regressed every tested shape (`0.44–0.99×`). |
| Qwen4 `GroupedMoeMt1` base hoist + incremental 32-bit offsets + 8 panel loads | `qwen4_xebit4_moe_fast.hpp` (`M=16/32`, `k=6/8`, `n_exp=256`, `E=2048`, `FF=512`) | **GO (`661d0acb92`)** | K-loop `mul acc0/macl`: **`27/18 → 0/0`**. Cold-DRAM ABBA **`1.036–1.065×`**. Live Card-0 **`+1.4% to +2.4%`** end-to-end; `6× B70` `ITL p50` **`-0.4 to -0.7 ms/step`** across every cell. |
| DeepSeek `Q6_K` dense 2D-load header reuse (`XMsg` / `load_g_msg`) + running tile ptr | `deepseek41_unsloth_bal_m32.hpp` (`EsimdQ6KXmxDualQkvM32Kernel`, `EsimdQ6KXmxWqbRopeM32Kernel`) | **GO (`+33/-9`)** | `dual QKV` **`1.15–1.17×`** FP16 / `1.20–1.26×` FP32; `wq_b+RoPE` **`1.03–1.07×`** FP16 / `1.07–1.09×` FP32 (`64/64` `0-ULP` on system L0 & NEO 26.44). |
| DeepSeek `Q8_0_P` 2D-header reuse & `.st.ca` | `deepseek41_unsloth_bal_m32.hpp` | **NO-GO** | `0.89–1.014×` (header reuse; `shexp` `-8% to -11%`), `0.98–1.03×` (`.st.ca`, noise). `Q8_0_P` machine code verified byte-identical. |
| DeepSeek I-quant MoE K-loop hoist | `xe2_dsv41_iquant_moe_dpas.hpp` | **NO-GO (<1.015×)** | `M=32` `0.997–1.007×`, `M=512` `1.005–1.015×` (file untouched). |

## 2. Track B: Qwen4 Wide XeBit4 MoE (`661d0acb92`, Codex Astra 6.3 `high`, Card 5)

- **Cold-DRAM ABBA (5 rotating device banks, 120 ABBA groups/row, `0` bad values, `0` faults):**
  - `M=16, k=8`: GU **`1.0596×`** (`247.8 → 235.3 µs`), DN **`1.0471×`** (`115.4 → 110.0 µs`)
  - `M=16, k=6`: GU **`1.0537×`** (`185.2 → 175.8 µs`), DN **`1.0358×`** (`85.6 → 82.6 µs`)
  - `M=32, k=8`: GU **`1.0437×`** (`322.4 → 309.3 µs`), DN **`1.0516×`** (`174.0 → 165.0 µs`)
  - `M=32, k=6`: GU **`1.0597×`** (`317.5 → 299.5 µs`), DN **`1.0650×`** (`153.9 → 144.5 µs`)
- **`.st.uc` NO-GO screening:** `M=16, k=8` GU `0.961×` / DN `0.990×`; `M=32, k=8` GU `0.925×` / DN `0.996×`; `M=512, k=8` GU **`0.798×`**. Note Qwen4's live non-repacked `Q8_0_P` wide `lm_head` uses generic 2-plane BF16 `XmxExactGemmKernel` (`GRF=256`), not the ESIMD FP16 head.
- **`ocloc disasm` (`bmg_g31`):** `MT1` K-loop `mul acc0 / macl` cut from **`27/18`** (post-K `36/27`) to **`0/0`** (post-K `9/9`), `GRF=128`, `0 B` spill, `4096 B` SLM.

**Live Card-0 Qwen4 Gates (Wave-25O → Wave-25P, NEO 26.44):**
- `s32` Lossless (`f16`, `ctx=8192`): **`32/32 (288/288) [EXACT PASS]`** (`579.03 tok/s`, `55.26 ms/step`)
- `s16` Balanced (`q8_0`, `ctx=16384`): `643.58` → **`653.36 tok/s`** (`24.86 → 24.49 ms/step`, **`+1.5%`**, identical `95/144`)
- `s32` Balanced (`q8_0`, `ctx=16384`): `967.99` → **`990.92 tok/s`** (`33.06 → 32.29 ms/step`, **`+2.4%`**, identical `211/288`)
  - `B70_PROF=1` (`wide_decode`): `gpu_busy` **`30.673 → 30.206 ms/step` (`-0.467 ms`)**, `moe_gate_up` **`12.118 → 11.839 ms`** (`944.9 → 967.2 GB/s`), `moe_down` **`5.098 → 4.900 ms`** (`1135.3 → 1181.4 GB/s`).
- `s32` Speed (`q8_0`, `topk=6`): `1,060.71` → **`1,075.30 tok/s`** (`30.17 → 29.76 ms/step`, **`+1.4%`**, identical `194/288`)

## 3. Track A: DeepSeek `bal_m32` + I-Quant MoE (Claude Opus 5.6 `high` trial, Card 4)

- **Opus 5.6 Trial Evaluation:** Excellent — zero refusal, zero nerfing, caught exact DeepSeek shapes (`wo_b 5120×8192`, `sh_down 5120×2304`, `wq_b 32768×1280`), `Q6_K` already `L1=streaming, L2=cached`, and `.st.uc` cache-line split math upfront; ran full `ocloc disasm` + cold-DRAM ABBA on both system L0 and NEO 26.44 (`/mnt/fast-ai/neo-26.44`) in 14 min (note: `claude -p` requires `--dangerously-skip-permissions`).
- **`Q6_K` 2D-load header reuse (`XMsg` / `load_g_msg`) + running tile pointer (`wt += WK * 3360`):**
  - Eliminated 64-bit `mul 3360` per 256-K block and cut FP32 dual-QKV scalar moves **`288 → 100`** (K-loop `1868 → 1687` lines FP32, `1341 → 1161` FP16).
  - NEO 26.44 ABBA (`64/64` `0-ULP`): `q6k_dual_qkv` `M=24/32` **`1.168× / 1.150×`** (`34.9→29.8`, `41.1→35.7 µs`), `q6k_wq_b` `M=17/24/32` **`1.033× / 1.029× / 1.073×`** (`85.1→82.6`, `87.8→85.2`, `98.4→92.9 µs`).
- **Live `6× B70 EP=6` (`UD-IQ2_XXS` + `engram-MXFP8`):**
  - `s32` Lossless: **`DSV41_W25O_S32_LOSSLESS_0ULP_PASS`** (`16/16, 16/16, 1/1, 1/1`)
  - `s32` Balanced `W 32`: `61.68` → **`61.64 ms/step`** (`518.8` → **`519.1 tok/s`**, `forward_s: 5.894 → 5.904 s`, `ep_moe_s: 2.239 → 2.233 s`, `qkv_proj_s: 0.729 → 0.732 s`). (Note: `Q6_K` gains target `Q6_K`-dense DeepSeek checkpoints such as `UD-Q3_K_XL`; `UD-IQ2_XXS` stays flat within noise.)
  - `s32` Balanced `WC 512` `4×2048`: `1,156.2` → **`1,158.3 tok/s`** (`ep_moe_s: 3.036 → 2.996 s`).
- **`.st.uc` NO-GO summary (Card 4, system L0):** `Q8_0_P` w+s `0.44–0.65×`, w-uc/s-ca `0.49–0.71×`, `Q6_K` `0.81–0.90×`, `IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M` `M=32`: `0.82/0.81/0.87/0.98×`, `M=512`: `0.84/0.83/0.93/0.99×`.

## 4. Targeted `6× B70` Code-Swarm Showcase (`bench_code_swarm.py`, `0` errors, `0` `earlyoom`, `0` faults)

| Config | Workload | C | W25O Out tok/s | W25P Out tok/s | W25O → W25P ITL p50 (ms) | Notes |
|---|---|---:|---:|---:|---|---|
| Qwen4 `6×1 s32 bal 2K` | independent | 192 | 1991.0 | 1969.0 | `35.6 →` **`35.1`** | Decode `-0.5 ms/step`; PF `23.7k → 23.1k` jitter |
| Qwen4 `6×1 s32 bal 2K` | shared_prefix | 192 | 3774.9 | 3727.5 | `33.8 →` **`33.2`** | Decode `-0.6 ms/step`; hit `78.8% → 77.9%` |
| Qwen4 `6×1 s32 spd 2K` | shared_prefix | 192 | 3851.6 | 3289.5 | `31.1 →` **`30.7`** | Decode `-0.4 ms/step`; cold run (no prior `indep`) dropped hit `76.5% → 70.2%`, PF `58.9k → 41.8k` |
| Qwen4 `6×1 s32 bal 8K` | shared_prefix | 96 | 1248.6 | 1237.0 | `29.7 →` **`29.0`** | Decode `-0.7 ms/step`, `ITL p95 119.0 → 106.3 ms`; hit `70.7% → 68.9%` |
| DeepSeek `1×6 s32 bal 2K` | independent | 32 | 113.1 | **113.4** | `86.2 →` **`86.1`** | Steady `172.1 → 174.0` |
| DeepSeek `1×6 s32 bal 2K` | independent | 64 | 111.9 | 111.9 | `86.2 → 86.3` | Flat |
| DeepSeek `1×6 s32 bal 2K` | shared_prefix | 32 | 257.1 | 252.0 | `85.3 →` **`84.8`** | `ITL p95 303.5 → 298.3` |
| DeepSeek `1×6 s32 bal 2K` | shared_prefix | 64 | 263.1 | **263.3** | `85.7 →` **`85.4`** | Steady `269.4 → 269.8`, `ITL p95 341.0 → 334.5` |
| DeepSeek `1×6 s32 bal 8K` | shared_prefix | 32 | 138.7 | **138.8** | `88.8 → 88.9` | Steady `216.9`, PF `6405.3` |
