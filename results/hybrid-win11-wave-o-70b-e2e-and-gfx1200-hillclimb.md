# Win11 Wave O — Real-Prompt Split-K `PP_PIPE` E2E, Live 80L 70B-Geometry, IKC-Gated `gfx1200` Hill-Climb, & Solo B70 Muse Check

- **Track:** `O3`
- **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Devices & Toolchain:**
  - `Arc Pro B70`: `Intel(R) Arc(TM) Pro B70 Graphics` (`BMG-G31`, `31.16 GiB`, driver `32.0.101.9261`, OpenCL `3.0 NEO`, `cl_intel_subgroups` SG16)
  - `RX 9060 XT`: `AMD Radeon RX 9060 XT` / `gfx1200` (`15.92 GiB` dedicated, driver `32.0.22042.14002`, OpenCL `2.0 AMD-APP (3661.0) PAL,LC`, HIP `7.0.51384`, COMGR `v3.0`)
  - `ikc/ikc.pyz` SHA-256: `6E2894D9C285C63F8E4B746FDD5586CAB6F8F9E29D6A351AE52B4BD14E274F1F`
  - Scratch artifacts only: all `.c`, `.dll`, `.exe`, `.hsaco`, `.obj`, `.ids`, and logs live outside the repo under `<wave_o3_scratch>`. Zero engine/plugin/docs files modified.
- **Safety & Hygiene (live Radeon `llama-server.exe` PID `11556` untouched throughout):**
  - Before: `LLAMA_ALIVE=True`, `PID=11556`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB`.
  - After all benchmarks & final check: `LLAMA_ALIVE=True`, identical `StartTime`, RX 9060 XT Dedicated **`14,802.07 MiB` (`+0.00 MiB` delta)**, Shared `1,174.98 MiB` (**`0` WDDM demotions**), `ORPHAN_ARCANE=0`, **`WHEA 17 = 0`**, `python -B tools/ikc/lint_core.py` -> **`0 errors`**.
  - Raw structured JSON (path-scrubbed, zero PII): `results/hybrid-win11-wave-o-70b-e2e-and-gfx1200-hillclimb.json`. No `git commit` or `git push` performed.

## 1. Headline Breakthroughs

1. **Wiring 0-spill Split-K `S=16` Decode into the hybrid OpenCL plugin triples long-context real-prompt decode throughput (`64/64` exact parity & byte-identical UTF-8 across every single run):**
   - `Qwen3-30B-A3B-Q4_K_M` (`46/2`, `M=4096`): **`5.21 -> 15.85 tok/s` (`3.04×` vs Wave N Flash-GQA!)**, E2E `46,233.6 -> 38,139.7 ms` (**`1.21×`**), beating Solo B70 TTFT (`34.18` vs `35.77 s`) and E2E (`38.14` vs `39.46 s`).
   - `Qwen3-30B-A3B-Q4_K_M` (`46/2`, `M=2048`): **`5.59 (legacy) -> 8.54 (Wave N) -> 20.87 tok/s` (`3.73×` vs legacy, `2.44×` vs Wave N!)**, beating Solo B70 on TTFT, decode (`20.87` vs `20.68 tok/s`), and E2E (`18.79` vs `19.63 s`).
   - `Qwen3-8B-Q4_K_M` (`32/4`, `M=2048`): **`7.45 (legacy) -> 11.48 (Wave N) -> 30.57 tok/s` (`4.10×` vs legacy, `2.66×` vs Wave N, `1.08×` vs Solo B70!)**, E2E `52,490.1 -> 37,872.5 ms` (**`1.39×`** vs legacy).
2. **IKC-gated `gfx1200` HIP `7.0` `Q4_K` GEMV hits `98.2%` of the measured raw GDDR6 read-only ceiling (`303.73 GB/s`), flipping the 70B `Q4_K_M` backend winner from OpenCL PAL to HIP `7.0`:**
   - Cold `126 MiB` (>32 MiB Infinity Cache) `70b_gate_28672x8192`: `0.900 ms (146.8 GB/s) -> 0.443 ms` (**`298.31 GB/s`, `98.2%` raw, `2.03×`** vs Wave J baseline, `0`-spill / `0`-scratch `ikc.pyz` PASS).
   - Cold `126 MiB` `70b_down_8192x28672`: `0.927 ms (142.6 GB/s) -> 0.445 ms` (**`296.85 GB/s`, `97.7%` raw, `2.08×`**).
   - Calibrated full-resident `42.56 GB` 70B `Q4_K_M` (`56/24+AMD_lm`, conservative `0.90×` cold DRAM): **`5.12 tok/s @ 4K`**, **`4.25 tok/s @ 8K`**, **`3.17 tok/s @ 16K`** (`4.06× / 5.87× / 8.12×` vs Wave J un-tiled legacy, and **`1.21× / 1.18× / 1.16×` faster than Wave N OpenCL PAL**!).
3. **Official `ikc.pyz scan --profile amd-rocm` gate proven end-to-end across 57 compiled HSACOs:** caught both deliberate negative controls (`neg_spill_flash_gqa` -> `WARN` `scratch=272 B`; `neg_vgpr_spill_flash_gqa` -> **`FAIL` `rc=1`, `VGPR spill=129`**) **plus** 2 real unintended stack-allocating hill-climb candidates (`q4k_v4_coal_2r_w128`, `q4k_v5_coal_4r_w128` -> `WARN` `scratch=16 B`, rejected automatically).
4. **Solo B70 `Muse-Glimmer-1.5-30B-INT4-Q4_K` quick check (`arcane.exe` Wave 5):** `balanced q8_0` jumps prefill `91.0 -> 448.5 tok/s` (**`4.93×`**); adding `dflash` hits **`605.6 tok/s` prefill** and **`90.52 tok/s` decode (`2.57×`)**.

## 2. Live Win11 Real-Prompt E2E — Legacy vs Wave N (Flash-GQA) vs Wave O (Flash-GQA + Split-K `S=16` `PP_PIPE`)

> **Honest dataset note:** No 40 GB Llama-70B GGUF checkpoint exists locally on `ai-5090` (zero downloads performed). This section tests real GGUF weights with real non-repeating BPE prompts (`arcane_tokenizer.exe`, `E0`/`D` pipe) on `Qwen3-30B-A3B-Q4_K_M` (`46/2`, `m_micro=256`, `M=512..4096`) and `Qwen3-8B-Q4_K_M` (`32/4`, `m_micro=128`, `M=512..2048`), `64` greedy output tokens each. Section 3 covers the live 80-layer 70B-geometry harness and Section 4 updates the calibrated full-resident `42.56 GB` 70B `Q4_K_M` model.

### A. Full Real-Prompt Matrix (All 7 Wave O Runs: `64/64` Exact Parity, `512/512` Verified Tokens Including Cross-Parity)

| Model (`split`, `c`) | `M` | Variant | TTFT (ms) | Prefill (`tok/s`) | Decode (`tok/s`, `ms/tok`) | E2E (ms) | `ovlp_fwd` | vs Solo B70 (TTFT / DEC / E2E) | Parity (`txt_eq`, `rL2`) |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `Qwen3-30B-A3B (46/2, 256)` | 512 | Legacy serial | 3,972.5 | 128.9 | 12.93 (77.31) | 8,835.6 | 0.998× | — | — |
| `Qwen3-30B-A3B (46/2, 256)` | 512 | **Wave O `PP_PIPE`+SK16** | 3,681.2 | 139.1 | 24.79 (40.33) | 6,211.6 | 1.006× | 1.039× / 1.013× / 1.031× | **64/64** (`True`, `9.61e-06`) |
| `Qwen3-30B-A3B (46/2, 256)` | 1024 | Legacy serial | 8,757.3 | 116.9 | 9.00 (111.11) | 15,746.2 | 0.998× | — | — |
| `Qwen3-30B-A3B (46/2, 256)` | 1024 | Wave N Flash `PP_PIPE` | 7,541.5 | 135.8 | 12.45 (80.31) | 12,571.6 | 1.010× | — | — |
| `Qwen3-30B-A3B (46/2, 256)` | 1024 | **Wave O `PP_PIPE`+SK16** | 7,550.1 | 135.6 | 23.26 (42.99) | 10,251.2 | 1.010× | 1.049× / 1.008× / 1.040× | **64/64** (`True`, `9.96e-06`) |
| `Qwen3-30B-A3B (46/2, 256)` | 2048 | Legacy serial | 20,482.4 | 100.0 | 5.59 (178.96) | 31,683.3 | 0.998× | — | — |
| `Qwen3-30B-A3B (46/2, 256)` | 2048 | Wave N Flash `PP_PIPE` | 15,753.9 | 130.0 | 8.54 (117.04) | 23,101.8 | 1.014× | — | — |
| `Qwen3-30B-A3B (46/2, 256)` | 2048 | **Wave O `PP_PIPE`+SK16** | 15,779.7 | 129.8 | 20.87 (47.91) | 18,789.1 | 1.012× | 1.051× / 1.009× / 1.045× | **64/64** (`True`, `4.69e-05`) |
| `Qwen3-30B-A3B (46/2, 256)` | 4096 | Wave N Flash `PP_PIPE` | 34,187.4 | 119.8 | 5.21 (191.84) | 46,233.6 | 1.017× | — | — |
| `Qwen3-30B-A3B (46/2, 256)` | 4096 | **Wave O `PP_PIPE`+SK16** | 34,181.9 | 119.8 | 15.85 (63.08) | 38,139.7 | 1.017× | 1.047× / 0.928× / 1.035× | **64/64** (`True`, `1.31e-05`) |
| `Qwen3-8B (32/4, 128)` | 512 | Legacy serial | 9,104.6 | 56.2 | 19.35 (51.67) | 12,396.4 | 0.998× | — | — |
| `Qwen3-8B (32/4, 128)` | 512 | Wave N Flash `PP_PIPE` | 8,749.3 | 58.5 | 25.47 (39.27) | 11,236.6 | 1.022× | — | — |
| `Qwen3-8B (32/4, 128)` | 512 | **Wave O `PP_PIPE`+SK16** | 8,753.1 | 58.5 | 36.77 (27.20) | 10,520.1 | 1.022× | 1.149× / 1.118× / 1.138× | **64/64** (`True`, `1.63e-05`) |
| `Qwen3-8B (32/4, 128)` | 1024 | Legacy serial | 18,846.9 | 54.3 | 12.06 (82.93) | 24,087.9 | 0.998× | — | — |
| `Qwen3-8B (32/4, 128)` | 1024 | Wave N Flash `PP_PIPE` | 17,658.8 | 58.0 | 18.89 (52.93) | 21,054.2 | 1.027× | — | — |
| `Qwen3-8B (32/4, 128)` | 1024 | **Wave O `PP_PIPE`+SK16** | 17,670.3 | 58.0 | 34.51 (28.97) | 19,531.7 | 1.026× | 1.151× / 1.110× / 1.146× | **64/64** (`True`, `2.31e-05`) |
| `Qwen3-8B (32/4, 128)` | 2048 | Legacy serial | 40,109.3 | 51.1 | 7.45 (134.30) | 52,490.1 | 0.998× | — | — |
| `Qwen3-8B (32/4, 128)` | 2048 | Wave N Flash `PP_PIPE` | 35,776.2 | 57.2 | 11.48 (87.12) | 41,286.4 | 1.030× | — | — |
| `Qwen3-8B (32/4, 128)` | 2048 | **Wave O `PP_PIPE`+SK16** | 35,804.2 | 57.2 | 30.57 (32.71) | 37,872.5 | 1.030× | 1.151× / 1.084× / 1.147× | **64/64** (`True`, `4.79e-05`) |

- **Cross-parity (`Wave O solo` vs `Legacy solo`, `Qwen3-30B-A3B` `M=1024`):** **`64/64` exact (`True`)**.
- **RX 9060 XT VRAM safety across all 19 runs:** Dedicated Usage held at **`14,802.07 MiB` (`+0.00 MiB` delta)** on every intermediate and final checkpoint.

## 3. Live 80-Layer 70B `Q4_K_M`-Geometry Dual-GPU Run (`56/24`, B70 OpenCL + RX 9060 XT HIP `7.0`)

> **Explicit disclosure:** No 40 GB 70B GGUF cached locally. Live 80L exact 70B Q4_K_M geometry (H=8192, 64Q/8KV, HD=128, FFN=28672) with 2 alternating B70 slabs + 1 rotating AMD slab (459 MiB) + full 80L BF16 KV cache (1.25 GiB: 896 MiB B70 + 384 MiB AMD). Note: weights are synthetically initialized Q4_K slabs for timing; real-GGUF token parity is verified separately on Qwen3-30B-A3B and Qwen3-8B. Planned AMD allocation: **`867.0 MiB`** (`459.0 MiB` rotating `Q4_K` slab + `384.0 MiB` `24L×4K` BF16 KV cache + `24 MiB` scratch); observed peak Win32 dedicated delta (incl. HIP runtime overhead): **`+1086.15 MiB` (`<= 1.25 GiB` cap)**.

| `ctx` | Wave J Baseline 80L (`ms` / `tok/s`) | Wave O Live 80L (`ms` / `tok/s`) | Speedup | B70 `56L` (ms) | `32 KiB` Sync Hop (ms) | AMD `24L` HIP `7.0` (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 228.4 / 4.38 | **131.8 / 7.59** | **1.73×** | 85.8 | 3.364 | 42.7 |
| 1024 | 287.6 / 3.48 | **135.9 / 7.36** | **2.12×** | 88.8 | 3.329 | 43.8 |
| 2048 | 405.5 / 2.47 | **141.7 / 7.06** | **2.86×** | 94.7 | 3.421 | 43.8 |
| 4096 | 597.9 / 1.67 | **155.1 / 6.45** | **3.86×** | 106.6 | 3.356 | 45.1 |

*Note: live rotating-slab `6.45 tok/s @ 4K` omits `lm_head`, RMSNorm/RoPE/SwiGLU, and `Q6_K` down-projections; Section 4 provides the conservative full-resident `42.56 GB` projection using cold `126 MiB` DRAM reads.*

## 4. Updated Calibrated Full-Resident 70B `Q4_K_M` (`42.56 GB`) Model (**PROJECTED**)

- Uses conservative **cold `126 MiB` (>32 MiB Infinity Cache)** GDDR6 `Q4_K` GEMV bandwidth (`297.58 GB/s` raw -> **`267.82 GB/s`** @ `0.90×`, vs Wave J HIP `123.68 GB/s` and OpenCL PAL `159.96 GB/s`!), plus live `64/8` Split-K decode timings (`sk_g8_bc16_dbuf S=16` @ `4K`, `sk_g8_bc32_vec4 S=16` @ `8K`, `sk_g8_bc32_vec4 S=32` @ `16K`).

| `ctx` | Split | Fit / 1-Arena | Legacy (`tok/s`) | Wave N OCL (`tok/s`) | Wave N HIP `g4` (`tok/s`) | **Wave O HIP `7.0` (`ms` / `tok/s`)** | vs Legacy / vs WN HIP / vs WN OCL | `PP2` Bound (`tok/s`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 4096 | `56/24+AMD_lm` | Yes / **Yes** | 1.26 | 4.25 | 3.91 | **195.3 / 5.12** | **4.06×** / **1.31×** / **1.21×** | 7.01 |
| 4096 | `54/26+AMD_lm` | Yes / No | 1.25 | 4.21 | 3.85 | **194.4 / 5.14** | **4.10×** / **1.34×** / **1.22×** | 7.27 |
| 4096 | `52/28+AMD_lm` | Yes / No | 1.25 | 4.17 | 3.80 | **193.4 / 5.17** | **4.14×** / **1.36×** / **1.24×** | 7.55 |
| 8192 | `56/24+AMD_lm` | Yes / **Yes** | 0.72 | 3.59 | 3.36 | **235.5 / 4.25** | **5.87×** / **1.26×** / **1.18×** | 5.56 |
| 8192 | `54/26+AMD_lm` | Yes / No | 0.72 | 3.58 | 3.33 | **233.4 / 4.28** | **5.94×** / **1.29×** / **1.20×** | 5.77 |
| 8192 | `52/28+AMD_lm` | Yes / No | 0.72 | 3.56 | 3.30 | **231.4 / 4.32** | **6.00×** / **1.31×** / **1.22×** | 5.99 |
| 16384 | `56/24+AMD_lm` | Yes / No | 0.39 | 2.75 | 2.63 | **315.4 / 3.17** | **8.12×** / **1.21×** / **1.16×** | 3.94 |
| 16384 | `54/26+AMD_lm` | Yes / No | 0.39 | 2.75 | 2.62 | **311.2 / 3.21** | **8.24×** / **1.23×** / **1.17×** | 4.08 |
| 16384 | `52/28+AMD_lm` | No / No | 0.39 | 2.75 | 2.62 | **307.0 / 3.26** | **8.35×** / **1.25×** / **1.18×** | 4.24 |

- **Key architectural flip vs Wave N:** Because `r2_4sb_1r_w128` raises AMD HIP `7.0` effective layer BW from `123.68 -> 267.82 GB/s` (nearly matching B70's `274.99 GB/s`!), shifting layers from B70 to RX 9060 XT now *improves* serial decode (`56/24: 5.12 -> 54/26: 5.14 -> 52/28: 5.17 tok/s @ 4K`), and **HIP `7.0` decisively beats OpenCL PAL across every context length (`+16–24%`)**!

## 5. IKC-Gated `gfx1200` Kernel Hill-Climb (`ikc.pyz scan --profile amd-rocm`, COMGR `v3.0`, HIP `7.0.51384`)

- **Measured raw read-only VRAM ceiling (`128 MiB` `u32x4`):** **`305.74 GB/s`** (Round 1) / **`303.73 GB/s`** (Round 2).

### A. Negative Controls & Automatic IKC Rejection Proof

| Candidate | `ikc.pyz` `rc` | Status | VGPR / SGPR | LDS (B) | `VGPR`/`SGPR` Spill | `scratch_bytes` | Disasm `scratch_*` | Gate Decision |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `neg_spill_flash_gqa` | 0 | **warn** | 66 / 23 | 0 | 0 / 0 | 272 | 42 | **REJECTED** (private array stack) |
| `neg_vgpr_spill_flash_gqa` | 1 | **fail** | 96 / 10 | 0 | 129 / 0 | 392 | 263 | **REJECTED** (register spill `FAIL`) |
| `q4k_v4_coal_2r_w128` | 0 | **warn** | 35 / 18 | 0 | 0 / 0 | 16 | 22 | **REJECTED** (caught `sc_arr[3]` stack!) |
| `q4k_v5_coal_4r_w128` | 0 | **warn** | 43 / 20 | 0 | 0 / 0 | 16 | 44 | **REJECTED** (caught `sc_arr[3]` stack!) |
| `r2_4sb_1r_w128` | 0 | **pass** | 87 / 14 | 0 | 0 / 0 | 0 | 0 | **PASS** (Q4_K GEMV winner) |
| `r2_fg_br8_bc32_bf16` | 0 | **pass** | 49 / 28 | 16384 | 0 / 0 | 0 | 0 | **PASS** (Flash-GQA prefill winner) |
| `sk_g8_bc16_dbuf` | 0 | **pass** | 41 / 26 | 16384 | 0 / 0 | 0 | 0 | **PASS** (Split-K `1K-4K` winner) |
| `sk_g8_bc32_vec4` | 0 | **pass** | 40 / 26 | 16384 | 0 / 0 | 0 | 0 | **PASS** (Split-K `8K-16K` winner) |
| `r2_gemm_m16_w128` | 0 | **pass** | 106 / 22 | 0 | 0 / 0 | 0 | 0 | **PASS** (Q4_K GEMM `M=16` winner) |

### B. Family A — Flash-GQA Prefill Winners (`HD=128`, `rows=256`, 0-spill IKC-PASS)

| Case | Wave M `fg_base_bc16` (ms) | Round-1 Winner (ms, speedup) | Round-2 Winner (ms, p95, speedup) | `rel_L2` vs FP64 |
|---|---:|---|---|---:|
| `70b_pp_1k` | 7.410 | `fg_bc16_vec4_bf16` 6.210 (1.193×) | **`r2_fg_br8_bc32_bf16p` 5.774** (p95=6.222, **1.283×**) | `5.4e-07` |
| `70b_pp_2k` | 15.399 | `fg_bc16_vec4_bf16` 12.991 (1.185×) | **`r2_fg_br8_bc32_bf16` 12.326** (p95=12.566, **1.249×**) | `8.1e-07` |
| `70b_pp_4k` | 32.518 | `fg_bc16_vec4_bf16` 26.959 (1.206×) | **`r2_fg_br8_bc32_bf16` 24.391** (p95=24.676, **1.333×**) | `1.1e-06` |
| `30b_pp_4k` | 17.072 | `fg_br8_bc32_vec4` 13.917 (1.227×) | **`r2_fg_br8_bc32_bf16` 12.546** (p95=12.831, **1.361×**) | `1.1e-06` |

### C. Family B — Split-K Flash-GQA Decode Winners (`64/8`, `L=1K..16K`, `S in {8,16,32,64}`, 0-spill IKC-PASS)

| `L` | Wave M `sk_base_g4 S=16` (ms) | Winner (`S`, `reduce`) | Med / p95 (ms) | Speedup | Eff. KV BW (`GB/s`) | `rel_L2` vs FP64 |
|---:|---:|---|---:|---:|---:|---:|
| 1024 | 0.062 | `sk_g8_bc16_dbuf` (`S=16`, `f4`) | **0.056** / 0.059 | **1.09×** | 74.2 | `1.9e-07` |
| 2048 | 0.103 | `sk_g8_bc16_dbuf` (`S=16`, `f4`) | **0.081** / 0.086 | **1.27×** | 103.8 | `2.3e-07` |
| 4096 | 0.173 | `sk_g8_bc16_dbuf` (`S=16`, `f4`) | **0.141** / 0.150 | **1.23×** | 119.0 | `3.3e-07` |
| 8192 | 0.302 | `sk_g8_bc32_vec4` (`S=16`, `f4`) | **0.265** / 0.278 | **1.14×** | 126.7 | `4.2e-07` |
| 16384 | 0.605 | `sk_g8_bc32_vec4` (`S=32`, `f4`) | **0.503** / 0.522 | **1.20×** | 133.5 | `4.3e-07` |

### D. Family C — `Q4_K` GEMV (`M=1`) & `Q4_K` GEMM (`M=8`, `M=16`) Winners (0-spill IKC-PASS)

| Shape | Weight Size | Wave J Kernel (ms / `GB/s`) | Wave O Winner (`r2_4sb_1r_w*`) | Med / p95 (ms) | `GB/s` (% raw) | Speedup vs Wave J | Note |
|---|---:|---:|---|---:|---:|---:|---|
| `wavej_12288x4096` | 27 MiB | 0.476 / 59.5 | **`r2_4sb_1r_w64`** | **0.070** / 0.070 | **405.90** (133.6%) | **6.82×** | Warm Infinity Cache (32 MiB) |
| `70b_wq_8192x8192` | 36 MiB | 0.312 / 121.0 | **`r2_4sb_1r_w128`** | **0.108** / 0.109 | **349.04** (114.9%) | **2.88×** | Warm Infinity Cache (32 MiB) |
| `70b_gate_28672x8192` | 126 MiB | 0.900 / 146.8 | **`r2_4sb_1r_w128`** | **0.443** / 0.444 | **298.31** (98.2%) | **2.03×** | Cold GDDR6 (>32 MiB IC) |
| `70b_down_8192x28672` | 126 MiB | 0.927 / 142.6 | **`r2_4sb_1r_w128`** | **0.445** / 0.458 | **296.85** (97.7%) | **2.08×** | Cold GDDR6 (>32 MiB IC) |

- **`Q4_K` GEMM Prefill (super-block register reuse, 0-spill IKC-PASS):**
  - `M=8` `70b_wq_8192x8192` (`q4k_gemm_m8_2r_w128`): **`0.569 ms`** (`1885.6 GFLOP/s`, **`2.73×`** vs 8× Round-1 best GEMV, `rL2=1.5e-07`).
  - `M=8` `70b_gate_28672x8192` (`q4k_gemm_m8_2r_w128`): **`1.761 ms`** (`2133.6 GFLOP/s`, **`2.99×`** vs 8× Round-1 best GEMV, `rL2=1.5e-07`).
  - `M=16` `70b_wq_8192x8192` (`r2_gemm_m16_w128`): **`0.931 ms`** (**`2306.5 GFLOP/s`**, `rL2=1.5e-07`).
  - `M=16` `70b_gate_28672x8192` (`r2_gemm_m16_w128`): **`2.869 ms`** (**`2620.1 GFLOP/s`**, `rL2=1.2e-07`).

## 6. Live Win11 Solo Arc Pro B70 Check (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, Wave 5 `arcane.exe`)

| Run | `rc` | Wall (s) | Prefill (`tok/s`) | Decode (`tok/s`) | VRAM (GiB) |
|---|---:|---:|---:|---:|---:|
| `muse_30b_q4k_lossless_f16` | 0 | 12.0 | **91.0** | **35.79** | 14.32 |
| `muse_30b_q4k_balanced_q8` | 0 | 7.2 | **448.5** | **35.28** | 14.15 |
| `muse_30b_q4k_dflash_balanced_q8` | 0 | 7.1 | **605.6** | **90.52** | 15.97 |

## 7. Repro Commands (Scratch Harness Location)

```powershell
python -B <wave_o3_scratch>\hillclimb_gfx1200.py
python -B <wave_o3_scratch>\hillclimb_round2.py
python -B <wave_o3_scratch>\update_70b_model_wave_o.py
python -B <wave_o3_scratch>\bench_wave_o_real_prompt_e2e.py 16
python -B <wave_o3_scratch>\bench_live_70b_geom_e2e.py
python -B <wave_o3_scratch>\bench_b70_muse_quick.py
python -B tools\ikc\lint_core.py
```

