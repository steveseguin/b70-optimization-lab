# Win11 Wave P Track P3 — IKC-Gated Fused `Q4_K` SwiGLU & Down/Wo+Residual (`gfx1200` + Dual-GPU)

- **Track:** `P3`
- **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Devices & Toolchain:**
  - `Arc Pro B70`: `Intel(R) Arc(TM) Pro B70 Graphics` (`BMG-G31`, `31.16 GiB`, driver `32.0.101.9261`, OpenCL `3.0 NEO`, `cl_intel_subgroups` SG16)
  - `RX 9060 XT`: `AMD Radeon RX 9060 XT` / `gfx1200` (`15.92 GiB` dedicated, driver `32.0.22042.14002`, OpenCL `2.0 AMD-APP (3661.0) PAL,LC`, HIP `7.0.51384`, COMGR `v3.0`)
  - `ikc/ikc.pyz` SHA-256: `6E2894D9C285C63F8E4B746FDD5586CAB6F8F9E29D6A351AE52B4BD14E274F1F`
  - **Measured raw read-only GDDR6 ceiling (`128 MiB` `u32x4`):** **`301.61 GB/s`**
  - Scratch isolation: all `.py`, `.c`, `.hsaco`, `.dll`, `.ids`, and logs live under `<wave_p3_scratch>`. Zero modifications to `arcane/`, `tools/`, `cli/`, `README.md`, `llms.txt`, or any `.html`.
- **Safety & Hygiene (live Radeon `llama-server.exe` PID `11556` untouched throughout):**
  - Before: `LLAMA_ALIVE=True`, `PID=11556`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB`.
  - Live 80L 70B-geometry AMD allocation: planned **`843.9 MiB`** (`<= 900 MiB`), observed Win32 dedicated delta incl. HIP runtime **`+1062.15 MiB`** (`<= 1,250 MiB` cap).
  - After all benchmarks: `LLAMA_ALIVE=True`, identical `StartTime`, RX 9060 XT Dedicated **`14,802.07 MiB` (`+0.00 MiB` net delta)**.
  - Raw structured JSON (path-scrubbed): `results/hybrid-win11-wave-p-fused-q4k-swiglu-down-residual.json`. No `git commit` or `git push`.

## 1. Headline Findings (Exact Measured Numbers, Zero Hype)

1. **`42/43` compiled unique HSACOs passed `ikc.pyz scan --profile amd-rocm` with `0` VGPR/SGPR spills, `0 B` scratch, and `0` `scratch_*` disassembly instructions** (excluding the deliberate negative control `neg_scratch_swiglu_ctrl`, caught as `warn`, `scratch=272 B`, `17` `scratch_*` ops).
2. **Interleaving `gate`+`up` loads drops `gfx1200` VGPR footprint from `110 -> 83` (0 spills), unlocking large real speedups whenever kernels aren't already pinned at the `~300 GB/s` single-launch cold GDDR6 ceiling:**
   - **`Qwen3-30B-A3B` MoE 8-Expert Fused SwiGLU (`24 -> 1` launch, `E=128` pool):** `0.1923 -> 0.0491 ms` (**`3.92×` GPU / `3.05×` wall** vs 24 launches, `288.3 GB/s` active weight BW; Round-2 `fmoe_gu_4sb_w64_ilv` hits **`0.0466 ms`, `303.8 GB/s`**; cold `216 MiB` sweep improves `0.0706 -> 0.0612 ms`, **`+15.4%`** from VGPR `110 -> 83`!).
   - **`Qwen3-30B-A3B` MoE 8-Expert Fused Down+Residual (`17 -> 1` launch):** `0.0706 -> 0.0370 ms` (**`1.91×` GPU vs 17L, `1.051×` GPU vs 2L `down_all+vec_add`, `1.51×` wall vs 17L**, `fmoe_dn_4sb_w256` `0.0369 ms`).
   - **`8B` Dense Fused SwiGLU `M=1` (`54 MiB`):** `0.2097 -> 0.1767 ms` (**`1.187×` GPU / `1.464×` wall**, **`320.45 GB/s`**).
   - **`8B` Dense Fused Down+Residual `M=1` (`27 MiB`):** `0.0908 -> 0.0759 ms` (**`1.197×` GPU / `1.156×` wall**, **`373.26 GB/s`** warm Infinity Cache).
   - **Fused `Q4_K` SwiGLU GEMM (`M=8` / `M=16`):** **`1.239×–1.268×` GPU** across 70B & 8B (**up to `3,284.0 GFLOP/s`** on `70B M=16`, `0` spills!).
3. **Live 80-layer 70B-geometry (`56/24`, B70 OpenCL + RX 9060 XT HIP `7.0`) cuts AMD `24L` FFN/Wo launches `168 -> 72`:**
   - At `ctx=4096`: AMD `24L` drops **`44.29 -> 40.07 ms` GPU (`+4.21 ms` saved, `1.105×` GPU / `1.107×` wall; `+4.54 ms` / `1.120×` at `1K`)**, lifting live 80L rotating-slab throughput **`6.47 -> 6.66 tok/s @ 4K`** (`7.62 -> 7.87 tok/s @ 512`), benefiting slightly from warm Infinity Cache reuse on the rotating `459 MiB` weight slab (`24 × 459 MiB = 11.55 GB` cold GDDR6 would take `~38.50 ms` @ `300 GB/s` + `3.38 ms` Split-K attn = `~41.88 ms`).
   - Full-resident `42.56 GB` 70B `Q4_K_M` (`56/24+AMD_lm`, **PROJECTED**): `5.12 -> 5.13` (conservative isolated-kernel bound) / **`5.23 tok/s`** (live 24L pipeline bound) @ 4K; `4.25 -> 4.25 / 4.32 tok/s` @ 8K; `3.17 -> 3.17 / 3.21 tok/s` @ 16K.
4. **Honest Real-Prompt OpenCL E2E Check (`Qwen3-30B-A3B` `46/2` & `Qwen3-8B` `32/4`, `M=512..2048`, `64` greedy tokens):**
   - **`64/64` exact greedy token parity and byte-identical UTF-8 decoded text on all 6 Wave P3 runs (`384/384` tokens).**
   - Because `Qwen3-30B-A3B` already fused MoE `gu_swiglu` & `down_all` in Wave O3 and `46/48` (`32/36` on 8B) layers execute on B70, additional OpenCL fusion (`wo+res`, `gu_swiglu`, `down+res` / `down_all+res`, cutting `96–144` launches/tok) shifts stage times by `+0.03` to `-0.26 ms/tok` on `s0+s1` (excluding jittered `8B M=512`), lifting `Qwen3-8B M=512` to **`36.92 tok/s`** while keeping `30B-A3B` within `±0.06 ms/tok` of Wave O3 (`23.35` / `20.85 tok/s` vs `23.39` / `20.87 tok/s`). Unlocks larger real E2E wins once AMD runs the `gfx1200` HIP `7.0` `4sb` `ds_bpermute` backend directly instead of OpenCL PAL LDS.

## 2. Official IKC Gate Verification (`ikc.pyz scan --profile amd-rocm --json`)

| Candidate | `rc` | Status | VGPR / SGPR | LDS (B) | VGPR/SGPR Spill | `scratch` (B) | Disasm `scratch_*` | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `neg_scratch_swiglu_ctrl` | 0 | **warn** | 65 / 10 | 0 | 0 / 0 | 272 | 17 | **REJECTED** |
| `r2_4sb_1r_w128` | 0 | **pass** | 87 / 14 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fgup_4sb_seq2_w64` | 0 | **pass** | 95 / 15 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fgup_4sb_1r_w128_ilv` | 0 | **pass** | 83 / 16 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fgup_m8_w128` | 0 | **pass** | 153 / 24 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fgup_m16_w128` | 0 | **pass** | 184 / 24 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fdr_4sb_1r_w128_pre` | 0 | **pass** | 88 / 15 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fdr_4sb_1r_w256` | 0 | **pass** | 87 / 16 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fdr_4sb_1r_w128` | 0 | **pass** | 87 / 16 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fdr_m8_w128` | 0 | **pass** | 103 / 24 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fdr_m16_w128` | 0 | **pass** | 106 / 24 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fmoe_gu_4sb_w128` | 0 | **pass** | 110 / 22 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fmoe_gu_4sb_w64_ilv` | 0 | **pass** | 83 / 22 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fmoe_gu_4sb_w128_ilv` | 0 | **pass** | 83 / 22 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fmoe_dn_4sb_w128` | 0 | **pass** | 94 / 23 | 0 | 0 / 0 | 0 | 0 | **PASS** |
| `fmoe_dn_4sb_w256` | 0 | **pass** | 94 / 23 | 0 | 0 / 0 | 0 | 0 | **PASS** |

*(Full `43`-entry HSACO list with SHA-256 digests is recorded in the companion JSON.)*

## 3. Kernel Family A1 & B1 — `M=1` Decode Fused vs Unfused (`gfx1200`, HIP `7.0`)

| Family / Shape | Weight Size | Unfused (`gpu` / `wall` ms, `GB/s`) | Fused Winner | Fused (`gpu` / `wall` ms, `GB/s`) | Speedup (`GPU` / `wall`) | `rL2` vs FP64 (in-place) |
|---|---:|---|---|---|---:|---:|
| A1 `70b_ffn_28672x8192` | 252 MiB | 0.8559 / 0.9910 (308.73) | `fgup_4sb_seq2_w64` | **0.8515** / 0.9637 (310.34) | **1.005×** / 1.028× | `3.7e-07` |
| A1 `8b_ffn_12288x4096` | 54 MiB | 0.2097 / 0.3031 (270.05) | `fgup_4sb_1r_w128_ilv` | **0.1767** / 0.2070 (320.45) | **1.187×** / 1.464× | `4.4e-07` |
| B1 `70b_down_8192x28672` | 126 MiB | 0.4428 / 0.4947 (298.38) | `fdr_4sb_1r_w128_pre` | **0.4408** / 0.4790 (299.76) | **1.005×** / 1.033× | `1.3e-07` |
| B1 `70b_wo_8192x8192` | 36 MiB | 0.1318 / 0.1695 (286.30) | `fdr_4sb_1r_w128_pre` | **0.1239** / 0.1546 (304.55) | **1.064×** / 1.096× | `8.1e-08` |
| B1 `8b_down_4096x12288` | 27 MiB | 0.0908 / 0.1240 (311.80) | `fdr_4sb_1r_w256` | **0.0759** / 0.1073 (373.26) | **1.197×** / 1.156× | `1.2e-07` |
| B1 `8b_wo_4096x4096` | 9 MiB | 0.0378 / 0.0712 (249.33) | `fdr_4sb_1r_w128` | **0.0354** / 0.0675 (266.36) | **1.068×** / 1.054× | `1.4e-07` |

### `Qwen3-30B-A3B` MoE 8-Active-Expert Fused Launch (`d=2048, ffn=768, E=128` Pool)

- **Gate+Up+SwiGLU (`13.5 MiB` active / `216 MiB` pool, `24 -> 1` launch):**
  - Unfused 24 launches: `0.1923 ms` GPU / `0.2483 ms` wall.
  - Round-1 `fmoe_gu_4sb_w128` (`VGPR=110`): **`0.0491 ms`** (`288.3 GB/s`, **`3.92×` GPU / `3.05×` wall**, `rL2=1.2e-07`).
  - Round-2 `fmoe_gu_4sb_w64_ilv` (`VGPR=83`): **`0.0466 ms`** (**`303.8 GB/s`**, `diff_vs_base=0.0e+00`).
  - **Cold `216 MiB` rotating 16-set sweep:** `fmoe_gu_4sb_w128` `0.0706 ms` (`200.5 GB/s`) -> `fmoe_gu_4sb_w128_ilv` **`0.0612 ms` (`231.3 GB/s`, `+15.4%`)**.
- **Weighted Down+Residual (`6.75 MiB` active / `108 MiB` pool, `17 -> 1` launch):**
  - Unfused 17 launches: `0.0706 ms` GPU / `0.1058 ms` wall; 2 launches (`down_all + vec_add`): `0.0389 ms` GPU / `0.0704 ms` wall.
  - Fused `fmoe_dn_4sb_w128` / `w256`: **`0.0370 / 0.0369 ms`** (`191.3 / 191.8 GB/s`, **`1.91×` vs 17L GPU, `1.051×` vs 2L GPU, `1.51×` wall vs 17L**, `rL2=3.5e-08`).

## 4. Kernel Family A2 & B2 — `M=8` / `M=16` Prefill/Spec Fused GEMM

### A2. Fused `Q4_K` SwiGLU GEMM (`gate+up+SiLU*mul`, `3 -> 1` launch)

| Tile | Shape | Unfused (`gpu` / `wall` ms) | Winner | Fused (`gpu` / `wall` ms) | Speedup (`GPU` / `wall`) | `GFLOP/s` | `rL2` vs FP64 |
|---|---|---|---|---|---:|---:|---:|
| `M=8` | `70b_ffn_28672x8192` | 3.134 / 3.265 | `fgup_m8_w128` | **2.519** / 2.591 | **1.244×** / 1.260× | **2983.4** | `3.4e-07` |
| `M=8` | `8b_ffn_12288x4096` | 0.735 / 0.795 | `fgup_m8_w128` | **0.592** / 0.638 | **1.241×** / 1.248× | **2718.8** | `2.1e-07` |
| `M=16` | `70b_ffn_28672x8192` | 5.671 / 5.793 | `fgup_m16_w128` | **4.577** / 4.702 | **1.239×** / 1.232× | **3284.0** | `1.4e-07` |
| `M=16` | `8b_ffn_12288x4096` | 1.275 / 1.378 | `fgup_m16_w128` | **1.006** / 1.065 | **1.268×** / 1.293× | **3201.7** | `1.7e-07` |

### B2. Fused `Q4_K` Down+Residual GEMM (`2 -> 1` launch — honest wash at 70B!)

| Tile | Shape | Unfused (`gpu` / `wall` ms) | Fused (`gpu` / `wall` ms) | Speedup (`GPU` / `wall`) | `rL2` vs FP64 |
|---|---|---|---|---:|---:|
| `M=8` | `70b_down_8192x28672` | 1.688 / 1.791 | **1.698** / 1.812 | **0.994×** / 0.988× | `2.5e-07` |
| `M=8` | `8b_down_4096x12288` | 0.410 / 0.491 | **0.393** / 0.463 | **1.042×** / 1.062× | `1.7e-07` |
| `M=16` | `70b_down_8192x28672` | 2.946 / 3.070 | **3.018** / 3.133 | **0.976×** / 0.980× | `2.0e-07` |
| `M=16` | `8b_down_4096x12288` | 0.677 / 0.748 | **0.677** / 0.757 | **1.001×** / 0.987× | `1.2e-07` |

*Honest note:* At `70B M=16`, `[16, 8192]` residual (`512 KiB`) is tiny against `126 MiB` weights × 16-token compute (`2.95 ms`), so epilogue `res` read leaves `fdr_m16_w128` slightly slower (`0.976×`). Use fused `Down+Res` GEMM selectively on smaller matrices (e.g. `8B M=8`, `1.042×`) and `M=1` decode.

## 5. Live 80-Layer 70B `Q4_K_M`-Geometry Dual-GPU Run (`56/24`, B70 OpenCL + RX 9060 XT HIP `7.0`)

> **Honest disclosure:** No 40 GB 70B GGUF cached locally. Executes all 80 layers at exact 70B `Q4_K_M` geometry (`H=8192, 64Q/8KV, HD=128, FFN=28672`) with 2 alternating B70 slabs + 1 rotating AMD slab (`459 MiB`) + full 80L BF16 KV cache (`896 MiB` B70 + `384 MiB` AMD). Synthetic Q4_K slabs for timing; real-GGUF token parity verified in Section 7. Both Wave O3 unfused (`168` FFN/Wo launches on AMD 24L) and Wave P3 fused (`72` FFN/Wo launches) ran back-to-back in the same session.

| `ctx` | B70 `56L` (ms) | `32 KiB` Hop (ms) | AMD `24L` Unfused (`g`/`w` ms) | AMD `24L` Fused (`g`/`w` ms) | AMD Saved / Speedup | Wave O3 80L (`ms` / `tok/s`) | Wave P3 80L (`ms` / `tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 85.8 | 3.443 | 41.63 / 41.97 | **37.50** / 37.81 | **+4.13** ms (**1.110×**) | 131.2 / 7.62 | **127.1 / 7.87** |
| 1024 | 88.7 | 3.293 | 42.41 / 42.76 | **37.87** / 38.12 | **+4.54** ms (**1.120×**) | 134.8 / 7.42 | **130.2 / 7.68** |
| 2048 | 94.6 | 3.341 | 43.07 / 43.62 | **38.55** / 38.87 | **+4.51** ms (**1.117×**) | 141.6 / 7.06 | **136.8 / 7.31** |
| 4096 | 106.5 | 3.333 | 44.29 / 44.65 | **40.08** / 40.35 | **+4.21** ms (**1.105×**) | 154.5 / 6.47 | **150.2 / 6.66** |

## 6. Updated Calibrated Full-Resident 70B `Q4_K_M` (`42.56 GB`) Model (**PROJECTED**)

Shows **both** bounds cleanly: conservative **isolated cold-kernel delta** (`+14.40 µs/L` GPU: `gu +4.5`, `down +2.0`, `wo +7.9 µs`) and **live 24L back-to-back pipeline delta** (`+175.54 µs/L` GPU across `168 -> 72` FFN/Wo launches, scaled by `amd_l / 24`).

| `ctx` | Split | Fit / 1-Arena | Legacy (`tok/s`) | WN OCL (`tok/s`) | Wave O3 HIP (`ms` / `t/s`) | P3 Iso Bound (`ms` / `t/s`) | **P3 Live Bound (`ms` / `t/s`)** | vs WO / vs Leg |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 4096 | `56/24+AMD_lm` | Yes / **Yes** | 1.26 | 4.25 | 195.3 / 5.12 | 195.0 / 5.13 | **191.1 / 5.23** | 1.022× / 4.15× |
| 4096 | `54/26+AMD_lm` | Yes / No | 1.25 | 4.21 | 194.4 / 5.14 | 194.0 / 5.15 | **189.8 / 5.27** | 1.024× / 4.21× |
| 4096 | `52/28+AMD_lm` | Yes / No | 1.25 | 4.17 | 193.4 / 5.17 | 193.0 / 5.18 | **188.5 / 5.30** | 1.026× / 4.24× |
| 8192 | `56/24+AMD_lm` | Yes / **Yes** | 0.72 | 3.59 | 235.5 / 4.25 | 235.1 / 4.25 | **231.2 / 4.32** | 1.018× / 6.01× |
| 8192 | `54/26+AMD_lm` | Yes / No | 0.72 | 3.58 | 233.4 / 4.28 | 233.0 / 4.29 | **228.8 / 4.37** | 1.020× / 6.07× |
| 8192 | `52/28+AMD_lm` | Yes / No | 0.72 | 3.56 | 231.4 / 4.32 | 231.0 / 4.33 | **226.4 / 4.42** | 1.022× / 6.13× |
| 16384 | `56/24+AMD_lm` | Yes / No | 0.39 | 2.75 | 315.4 / 3.17 | 315.1 / 3.17 | **311.2 / 3.21** | 1.014× / 8.24× |
| 16384 | `54/26+AMD_lm` | Yes / No | 0.39 | 2.75 | 311.2 / 3.21 | 310.9 / 3.22 | **306.7 / 3.26** | 1.015× / 8.36× |
| 16384 | `52/28+AMD_lm` | No / No | 0.39 | 2.75 | 307.0 / 3.26 | 306.6 / 3.26 | **302.1 / 3.31** | 1.016× / 8.49× |

## 7. Real-Prompt E2E OpenCL A/B (`Qwen3-30B-A3B` `46/2` & `Qwen3-8B` `32/4`, `64` Greedy Tokens)

> *All 6 Wave P3 runs verified **`64/64` exact greedy token parity & byte-identical UTF-8 decoded text** vs Solo B70 (`384/384` tokens). All checkpoints held RX 9060 XT Dedicated at `14,802.07 MiB` (`+0.00 MiB` delta).*
> *\*Batch-1 hit transient shared-RX-9060-XT WDDM jitter (`lm_head`/`s1_dec` spike to `11.12 ms` on `q30b_wavep3 M=1024`, `3.16 ms` on `q30b_waveo M=2048`, `3.06 ms` on `q30b_wavep3 M=2048`, and `8.21 ms` on `q8b_waveo M=512`). Un-jittered side-by-side rerun recorded for `q30b M=1024/2048`; raw Batch-1 numbers are retained in the JSON.*
> *\*\*Wave O3 `q8b M=512` jittered to `21.42 tok/s` (`s1=8.21 ms`); compare `q8b_wavep3 M=512` (`36.92 tok/s`) against Wave O3's clean receipt (`36.77 tok/s`, `+0.15 tok/s`).*

| Model (`split`) | `M` | Wave O3 `tok/s` (`s0`/`s1` ms) | **Wave P3 `tok/s` (`s0`/`s1` ms)** | Solo B70 `tok/s` | Parity vs Solo B70 | Note |
|---|---:|---:|---:|---:|---|---|
| Qwen3-30B-A3B (`46/2`) | 512 | 24.91 (36.34/1.61) | **24.79** (36.36/1.62) | 24.47 | **64/64** (`eq=True`, `9.61e-06`) | batch1 |
| Qwen3-30B-A3B (`46/2`) | 1024 | 23.39 (38.99/1.75) | **23.35** (38.94/1.73) | 23.09 | **64/64** (`eq=True`, `9.96e-06`) | clean rerun* |
| Qwen3-30B-A3B (`46/2`) | 2048 | 20.87 (43.81/2.00) | **20.85** (43.76/1.97) | 20.68 | **64/64** (`eq=True`, `4.69e-05`) | clean rerun* |
| Qwen3-8B (`32/4`) | 512 | 21.42 (21.25/8.21) | **36.92** (21.09/3.57) | 33.10 | **64/64** (`eq=True`, `1.63e-05`) | WO jittered** |
| Qwen3-8B (`32/4`) | 1024 | 34.82 (22.94/3.60) | **34.51** (22.86/3.64) | 31.20 | **64/64** (`eq=True`, `2.31e-05`) | batch1 |
| Qwen3-8B (`32/4`) | 2048 | 30.45 (26.57/4.03) | **30.42** (26.42/3.92) | 28.42 | **64/64** (`eq=True`, `4.79e-05`) | batch1 |

## 8. Repro Commands (Scratch Harness Location)

```powershell
python -B <wave_p3_scratch>\wave_p3_kernels.py
python -B <wave_p3_scratch>\wave_p3_moe_r2.py
python -B <wave_p3_scratch>\bench_live_70b_geom_wave_p3.py
python -B <wave_p3_scratch>\update_70b_model_wave_p3.py
python -B <wave_p3_scratch>\build_and_bench_wavep3_e2e.py
python -B tools\ikc\lint_core.py
```
