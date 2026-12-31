# Wave 4 (`W75M5J`) — Read-Only BMG-G31 FP16 FTZ, Load-Time VNNI Prepack & Fused GELU Audit

> **Status / Scope Notice:** This document is a **read-only source / analytic + CPU-oracle analysis** — it is **not** a measured BMG-G31 GPU kernel improvement. All numerical ratios, launch counts, and VRAM deltas below come from source inspection, exact analytic derivations, and the standalone CPU golden oracle (`arcane/tests/test_minicpmo_vit_w75m5j_oracle_cpu.cpp`).

- **Scope:** Read-only code audit of `arcane/include/kernels/dpas/xe2_vit_ops.hpp`, `arcane/src/models/minicpmo_vision.hpp`, `arcane/src/models/qwen35_vision.hpp`, and `W75M5E`/`W75M5F` scaled-FP16 XMX precedents (`arcane/src/models/minicpmo_token2mel.hpp`, `arcane/src/models/minicpmo_vocoder.hpp`), backed by a standalone pure C++20 CPU golden oracle (`arcane/tests/test_minicpmo_vit_w75m5j_oracle_cpu.cpp`).
- **Audit Verdict (read-only source / analytic + CPU-oracle findings; no GPU kernel modified or benchmarked):**
  1. **CONFIRMED FP16 FTZ BUG in `xe2_vit_ops.hpp:71–73, 103–105` (`Gemm<sycl::half, false>`):** The unscaled 2-pass lossless residual `al[m] = es::convert<hf>(a - es::convert<float>(ah[m]))` runs inside an ESIMD kernel without `denorm_allow` (default BMG-G31 ESIMD FTZ flushes FP16 subnormals `< 2^-14 = 6.1035e-5` to `±0.0f`). **100.0%** of non-zero residuals flush to zero for `|x| < 0.125` (collapsing Lossless 2P **bit-identically** to 1P FP16!), and **51.1%–51.6%** flush to zero on standard ViT activations (`N(0, 0.65)`). Scaling by the `W75M5E`/`W75M5F` constant **`LO_SCALE = 2048.0f` (`2^11`)** with separate `acc_h` + `acc_l * (1.0f / 2048.0f)` recovers **`313.5×–1,038.5×`** tighter `rel_l2` on small LayerNorm activations and **`56.8×–216.0×`** tighter `rel_l2` on standard ViT activations — with **0 overflows** across the entire finite FP16 domain `[-65504, +65504]`.
  2. **LOAD-TIME FP16 VNNI PREPACK (`+0 B` permanent VRAM):** Replacing runtime 2D transposed loads (`xe2_vit_ops.hpp:98`, which read 32 B/row = 50% of a 64 B cache line across 16 strided rows) with load-time tiled VNNI prepack `[N/16][K/16][8][16][2]` inside the existing `8 MiB` `Arena::stage` buffer (`minicpmo_vision.hpp:834`, peak strip `538.0 KiB`) achieves **0-diff** roundtrip across all `1,112,666,112 B` (`1,061.12 MiB`, `proj=4096`) of MiniCPM-o 5.5 linear FP16 weights with **`+0 B` permanent VRAM**, **`+0 B` peak VRAM**, and **`+0 B` extra host staging** (saving `~1.06 GiB` vs a naive duplicate buffer).
  3. **FUSED GELU EPILOGUE:** `xe2_vit_ops.hpp:130–146, 169–172` launches GELU as a separate kernel after `Gemm`, causing **29 extra launches + DRAM R+W roundtrips per chunk** in MiniCPM-o 5.5 (`28` `gelu_tanh` [`27` ViT `b.up` + `1` merger `ds_up`] + `1` `gelu_erf` [`mm_up`]). On the locked **1080p MiniCPM-o 5.5 baseline** (`1920x1080`, `1` overview + `4×2 = 8` slices = **9 total chunks**), that is **261 total standalone GELU launches** (`27 × 9 = 243` ViT `b.up` + `1 × 9 = 9` merger `ds_up` = **252 `gelu_tanh` launches**, plus `9` `gelu_erf` launches); `290` total / `280` `gelu_tanh` are the theoretical **10-chunk** (`max_slice_nums = 9`: `1` overview + `9` slices) maxima. Fusing `gelu_tanh` via the `W75M5E` ESIMD identity `u / (1 + exp(min(-2z, 80)))` eliminates **28/29 (96.6%)** GELU launches (**252 launches per locked 9-chunk 1080p frame**; **280 launches at the 10-chunk maximum**) and **>99%** of GELU DRAM traffic while cutting negative-tail error from `621,780 ULP` (`1 + tanh(z)` cancellation) to **`29 ULP`** (`max_abs = 5.150e-7`).

---

## 1. Read-Only Kernel & Call-Site Inventory

### 1.1 `arcane/include/kernels/dpas/xe2_vit_ops.hpp` (454 lines)

| Symbol / Region | Lines | Weight / Operand Type | Current Behavior | Audit Finding |
|---|---|---|---|---|
| `enum class Activation` | L24 | — | `none`, `gelu_tanh`, `gelu_erf` | Drives separate post-GEMM `Gelu` launch (L169–172). |
| `struct EsimdProps` | L26–32 | — | `grf_size<128>`, `sub_group_size<1>` | Compliant with BMG-G31 ESIMD ceiling; **no `denorm_allow` attribute**. |
| `Gemm<WT, FAST_FP16>` | L41–128 | `WT ∈ {hf, bf, float}`; `operand = hf` iff `WT == hf`, else `bf` | `blocks = (WT==float ? 1 : 2)`; `one_pass = FAST_FP16 && !float`. | `MiniCpmOVisionEncoder` instantiates `WT = sycl::half` (`operand = hf`) exclusively (`minicpmo_vision.hpp:1318`). |
| Activation load & 2P split | L63–74 | `float` → `hf` / `bf` | `a = clamp(a, -65504, 65504)`; `ah = convert<hf>(a)`; `al = convert<hf>(a - convert<float>(ah))` | **FTZ BUG SITE (for `WT = hf`, `FAST_FP16 = false`):** unscaled `al` flushes FP16 subnormals `< 2^-14` to `±0.0f`. |
| F32 weight 4-pass path | L75–94 | `WT = float` → `operand = bf` | 4 DPAS (`residual*ah`, `residual*al`, `b*ah`, `b*al`) | Uses BF16 (`min_normal = 2^-126`): immune to FP16 `2^-14` FTZ cliff. |
| 16-bit weight DPAS loop | L95–108 | `WT ∈ {hf, bf}` | `lsc_load_2d<uint32_t, 8, 16, 1, true>(w, wp, rows-1, wp, k/2, r0+16*r)` → `bit_cast_view<operand>()`; single `acc[m][r]` accumulates both `dpas(b, ah)` and `dpas(b, al)`. | 1) Transposed 2D load fetches 32 B/row across 16 strided rows (50% cache-line utilization per tile). 2) Shared `acc[m][r]` cannot descale `acc_l` separately and suffers `acc_h` absorption of small `al` sums. |
| Epilogue store | L110–127 | `float` | `v = (row + biasv) * scalev`; optional `add_to_y`; `block_store` | No fused activation epilogue; writes full FP32 hidden buffer to DRAM before `Gelu` reads it back. |
| `struct Gelu` | L130–146 | `float` (`SG=16`, `GRF=128`) | `gelu_erf`: `0.5*v*(1 + sycl::erf(v * 0.7071067811865475f))`; `gelu_tanh`: `0.5*v*(1 + sycl::tanh(0.7978845608028654f * (v + 0.044715f*v^3)))` | Separate kernel launch + full DRAM read & write; `1 + tanh(z)` / `1 + erf(z)` suffer ~20-bit cancellation on negative tail (`x ≈ -4.7..-5.1`). |
| `matmul<WT>` | L150–173 | — | Validates `rows % 16 == 0`, `cols % 16 == 0`, `cols*sizeof(WT) >= 64`, 64 B alignment (`w`, `x`), 16 B alignment (`y`, `bias`, `scale`). Dispatches `Gemm` then optional `Gelu`. | Alignment contract already satisfies tiled VNNI `16×16` prepack (`512 B` tiles, `64 B` aligned). |
| Attention kernels (`FullAttention`, `PackQkvAttnKernel`, `FullAttentionPrepacked`) | L175–452 | `float` → `hf` (1-pass) | FP16 Q/K/V and FP16 softmax probabilities `es::convert<hf>(p)` (L216), FP32 softmax & accumulators. | Single-pass FP16 (not 2P); probability entries `< 2^-14` flush to `0` under FTZ (`< 6.1e-5` contribution against `sum(p) = 1.0`). |

### 1.2 Callers (`minicpmo_vision.hpp`, `qwen35_vision.hpp`) & `W75M5E`/`W75M5F` Precedents

- **`arcane/src/models/minicpmo_vision.hpp`:**
  - All 113 linear matrices in `MiniCpmOVisionEncoder` are `GGML_F16` (`WT = sycl::half`), routed through `linear()` → `b70::vit_xe2::matmul<hf>` (L1318).
  - Exact GELU split: 27 ViT blocks `b.up` (`1152 → 4304`, L1335) + `vit_merger` `ds_up` (`4608 → 17216`, L1357) use **`Activation::gelu_tanh`** (28 launches/chunk); final projector `mm_up` (`4608 → 4608`, L1367) uses **`Activation::gelu_erf`** (1 launch/chunk).
  - `Arena` (`minicpmo_vision.hpp:822–845`) already stages all weight uploads through a single `8 MiB` pageable vector (`stage.resize(size_t(8) << 20)`, L834) via `dc.upload_bytes_staged(...)`.
- **`arcane/src/models/qwen35_vision.hpp`:**
  - Routes `GGML_F16`, `GGML_BF16`, and `GGML_F32` weights to `vit_xe2::matmul` (L1115–1135); identical GELU split (`gelu_tanh` in 27 ViT blocks, `gelu_erf` in merger `mm.0`, L18–19, L410–414).
  - Any `GGML_F16` Qwen3-VL / LFM3 / Inkling2 / MiniCPM-o Audio projector (`minicpmo_audio.hpp:869`) calling `vit_xe2::matmul<hf>` inherits the exact same FTZ fix automatically.
- **`W75M5E` & `W75M5F` Precedents (`minicpmo_token2mel.hpp`, `minicpmo_vocoder.hpp`):**
  - `minicpmo_token2mel.hpp:252, 297–337`: `inline constexpr float LO_SCALE = 2048.0f;`, `hi = es::convert<hf>(f); lo = es::convert<hf>((f - es::convert<float>(hi)) * LO_SCALE);`, separate `acc_hi` and `acc_lo`, combined post-`K`-loop as `acc_hi[i] + acc_lo[i] * (1.0f / LO_SCALE)`.
  - `minicpmo_token2mel.hpp:364–370`: fused ESIMD `GemmEpi::GeluTanh` via `u * logistic(u * (u * u * 0.044715f + 1.0f) * (2.0f * 0.79788456080286535588f))`.
  - `minicpmo_token2mel.hpp:1132, 1170–1187`: `BlockPlan::pack` performs load-time VNNI packing (`(k / 2) * 32 + n * 2 + (k % 2)`) inside an `8 MiB` staging buffer at `+0 B` permanent weight VRAM.
  - `minicpmo_vocoder.hpp:208, 286–310`: identical `kXmxLoScale = 2048.0f` scaled-FP16 XMX pattern (`+0 B` weight VRAM).
  - **Key architectural difference for ViT:** Token2Mel & Vocoder store `GGML_F32` weights (`w_hi + w_lo/2048` → 3 DPAS passes), whereas `MiniCPM-o-5_5-vision-F16.gguf` stores **already-exact `GGML_F16` weights**, so Lossless ViT GEMM needs only **2 DPAS passes** (`b * ah` and `b * al_s`), NOT 3!

---

## 2. BMG-G31 FP16 FTZ Mathematical & Oracle Audit

### 2.1 Why Unscaled `al = half(a - float(ah))` Fails Under BMG-G31 FTZ

Per `playbook/hardware/intel-bmg-g31.md` (Section 6, ESIMD VC denormal law), BMG-G31 ESIMD kernels flush FP16 denormals (`|v| < 2^-14 = 6.103515625e-5`) to `±0.0f` unless explicitly decorated with `fp_mode::denorm_allow`. `xe2_vit_ops.hpp` has no `denorm_allow` decoration.

For any normal FP32 activation `x` in binary exponent band `[2^e, 2^(e+1))` (`e ∈ [-14, 15]`):
- The FP16 spacing (1 ULP) of `ah = fp16_rne(x)` is `2^(e - 10)`.
- The rounding residual `r = x - float(ah)` satisfies `|r| <= 0.5 * ULP(ah) = 2^(e - 11)`.
- Therefore:
  - For **`e <= -4` (`|x| < 0.125`)**: `|r| <= 2^-15 < 2^-14`, so **100% of all non-zero unscaled residuals are FP16 subnormals and flush to `±0.0f`!**
  - For **`e >= -3` (`|x| >= 0.125`)**: uniformly distributed residuals flush at rate `min(1, 2^(-3 - e))`: `~100%` in `[0.125, 0.25)`, `50%` in `[0.25, 0.5)`, `25%` in `[0.5, 1.0)`, `12.5%` in `[1.0, 2.0)`, `6.25%` in `[2.0, 4.0)`.
  - For **`|x| < 2^-14` (`e <= -15`)**: `ah = es::convert<hf>(x)` itself flushes to `±0.0f`, so `r = x - 0 = x` is ALSO subnormal and flushes to `0` unscaled — **whereas scaled `r * 2048.0f` promotes `|x| ∈ [2^-25, 2^-14)` directly into normal FP16 `[2^-14, 2^-3)`!**

### 2.2 Why `LO_SCALE = 2048.0f` (`2^11`) Is the Exact Mathematical Optimum

- After `xe2_vit_ops.hpp:69–70` clamps `a ∈ [-65504.0f, +65504.0f]`, the maximum possible FP16 rounding error occurs at midpoint `x = ±65488.0f` (`ah = ±65472.0f`, `|r| = 16.0f`).
- With `S = 2048.0f` (`2^11`): `|r * 2048.0f| <= 16.0 * 2048 = 32768.0f < 65504.0f` (**2× headroom, strictly 0 overflows** across all finite FP16 inputs).
- With `S = 4096.0f` (`2^12`): `16.0 * 4096 = 65536.0f → +Inf` (**overflows!** — explicitly verified in the CPU oracle).
- Descaling factor `1.0f / 2048.0f = 2^-11 = 0.00048828125f` is **exact** in binary32.

### 2.3 Measured Dynamic-Range FTZ Flush Rates (`test_minicpmo_vit_w75m5j_oracle_cpu.cpp`, 4,096 samples/band)

| Exponent Band `[2^e, 2^(e+1))` | Unscaled `al` FTZ Flush % | Scaled `al * 2048` FTZ Flush % | Max `|al_s|` |
|---|---:|---:|---:|
| `e=-15` `[3.052e-5, 6.104e-5)` | `100.00%` | **`0.00%`** | `1.249e-1` |
| `e=-14` `[6.104e-5, 1.221e-4)` | `100.00%` | `100.00%` *(r <= 2^-25)* | `6.098e-5` |
| `e=-13` `[1.221e-4, 2.441e-4)` | `100.00%` | `48.80%` | `1.221e-4` |
| `e=-10` `[9.766e-4, 1.953e-3)` | `100.00%` | `6.08%` | `9.766e-4` |
| `e=-6` `[1.562e-2, 3.125e-2)` | `100.00%` | `0.51%` | `1.562e-2` |
| `e=-4` `[6.250e-2, 1.250e-1)` | `100.00%` | `0.05%` | `6.244e-2` |
| `e=-3` `[1.250e-1, 2.500e-1)` | `99.93%` | **`0.00%`** | `1.250e-1` |
| `e=-2` `[2.500e-1, 5.000e-1)` | `49.79%` | **`0.00%`** | `2.499e-1` |
| `e=-1` `[5.000e-1, 1.000e+0)` | `24.93%` | **`0.00%`** | `5.000e-1` |
| `e=0` `[1.000e+0, 2.000e+0)` | `12.87%` | **`0.00%`** | `9.995e-1` |
| `e=1` `[2.000e+0, 4.000e+0)` | `5.94%` | **`0.00%`** | `1.998e+0` |
| `e=4` `[1.600e+1, 3.200e+1)` | `0.76%` | **`0.00%`** | `1.600e+1` |
| `e=15` `[3.277e+4, 6.550e+4)` | `0.00%` | **`0.00%`** | `3.277e+4` |

*(Measured overflow count for `LO_SCALE = 2048.0f` across full `[-65504, +65504]`: **`0`**.)*

### 2.4 Measured 5-Way ViT GEMM Oracle Results Across All 6 MiniCPM-o 5.5 Shapes (`M = 8`, full `K` depth, exact `K += 16` DPAS tile order)

#### Regime A — Small LayerNorm / Residual Activations (`|x| <= 0.12`, exact `100.0%` unscaled FTZ flush)

| Shape (`K → N`) | FP32 `max_abs` / `rel_l2` | 1P-FTZ `max_abs` / `rel_l2` | 2P-Unscaled-FTZ `max_abs` / `rel_l2` (`uFTZ%`) | **2P-Scaled-2048-FTZ `max_abs` / `rel_l2` (`sFTZ%`)** | `rel_l2` Gain (`2Pu / 2Ps`) |
|---|---:|---:|---:|---:|---:|
| `vit_mlp_up` (`1152 → 4304`) | `3.042e-7` / `5.839e-7` | `6.119e-5` / `1.752e-4` | `6.119e-5` / `1.752e-4` (`100.0%`) | **`9.740e-8` / `1.687e-7` (`0.5%`)** | **`1,038.5×`** |
| `vit_mlp_down` (`4304 → 1152`) | `1.038e-6` / `1.065e-6` | `1.173e-4` / `1.812e-4` | `1.173e-4` / `1.812e-4` (`100.0%`) | **`2.594e-7` / `2.883e-7` (`0.5%`)** | **`628.4×`** |
| `vit_qkv` (`1152 → 3456`) | `3.291e-7` / `6.046e-7` | `5.758e-5` / `1.835e-4` | `5.758e-5` / `1.835e-4` (`100.0%`) | **`8.376e-8` / `1.815e-7` (`0.7%`)** | **`1,011.4×`** |
| `merger_ds_up` (`4608 → 17216`) | `1.161e-6` / `1.196e-6` | `1.242e-4` / `1.941e-4` | `1.242e-4` / `1.941e-4` (`100.0%`) | **`3.268e-7` / `3.268e-7` (`0.5%`)** | **`594.0×`** |
| `merger_ds_down` (`17216 → 1152`) | `7.388e-6` / `2.529e-6` | `2.401e-4` / `1.925e-4` | `2.401e-4` / `1.925e-4` (`100.0%`) | **`1.251e-6` / `6.139e-7` (`0.5%`)** | **`313.5×`** |
| `mm_proj_up` (`4608 → 4608`) | `1.431e-6` / `1.273e-6` | `1.379e-4` / `1.885e-4` | `1.379e-4` / `1.885e-4` (`100.0%`) | **`2.623e-7` / `3.250e-7` (`0.5%`)** | **`579.9×`** |

*(In Regime A, `2P-Unscaled-FTZ` is **bit-for-bit identical** (`max_diff = 0.0`) to `1P-FTZ` on all 6 shapes — the entire 2nd DPAS pass performs zero useful work. `2P-Scaled-2048-FTZ` even beats sequential scalar FP32 by `~3–4×` because separate `acc_h` + `acc_l` with `K=16` DPAS partial sums reduces accumulation drift over large `K`.)*

#### Regime B — Standard ViT Activations (`N(0, 0.65)`, mixed magnitudes `0..2.5`)

| Shape (`K → N`) | FP32 `max_abs` / `rel_l2` | 1P-FTZ `max_abs` / `rel_l2` | 2P-Unscaled-FTZ `max_abs` / `rel_l2` (`uFTZ%`) | **2P-Scaled-2048-FTZ `max_abs` / `rel_l2` (`sFTZ%`)** | `rel_l2` Gain (`2Pu / 2Ps`) |
|---|---:|---:|---:|---:|---:|
| `vit_mlp_up` (`1152 → 4304`) | `4.498e-6` / `6.390e-7` | `8.346e-4` / `2.255e-4` | `1.432e-4` / `3.406e-5` (`51.1%`) | **`1.054e-6` / `1.693e-7` (`0.1%`)** | **`201.2×`** |
| `vit_mlp_down` (`4304 → 1152`) | `2.823e-5` / `1.275e-6` | `1.435e-3` / `1.999e-4` | `2.379e-4` / `3.200e-5` (`51.3%`) | **`4.402e-6` / `2.685e-7` (`0.1%`)** | **`119.2×`** |
| `vit_qkv` (`1152 → 3456`) | `5.275e-6` / `5.969e-7` | `7.896e-4` / `2.057e-4` | `1.378e-4` / `3.657e-5` (`51.4%`) | **`1.346e-6` / `1.693e-7` (`0.1%`)** | **`216.0×`** |
| `merger_ds_up` (`4608 → 17216`) | `1.205e-5` / `1.097e-6` | `1.830e-3` / `1.996e-4` | `2.650e-4` / `3.359e-5` (`51.6%`) | **`2.648e-6` / `2.931e-7` (`0.1%`)** | **`114.6×`** |
| `merger_ds_down` (`17216 → 1152`) | `8.373e-5` / `2.580e-6` | `3.127e-3` / `2.096e-4` | `4.941e-4` / `3.552e-5` (`51.3%`) | **`1.281e-5` / `6.250e-7` (`0.1%`)** | **`56.8×`** |
| `mm_proj_up` (`4608 → 4608`) | `1.490e-5` / `1.222e-6` | `1.736e-3` / `2.256e-4` | `2.862e-4` / `3.576e-5` (`51.6%`) | **`3.840e-6` / `3.489e-7` (`0.1%`)** | **`102.5×`** |

### 2.5 GRF Budget Check for Wave 4 (`grf_size<128>`, `0/0/0` spills)

- Keeping `blocks = 2` (`16 tokens × 32 channels/thread`):
  - `acc_h[2][2]` = `32 GRFs` + `acc_l[2][2]` = `32 GRFs` → `64 GRFs` for accumulators.
  - `ah[2]` (`8 GRFs`) + `al[2]` (`8 GRFs`) + `b` (`8 GRFs`, reused per `r`) + transient `a` (`8 GRFs`) ≈ `32 GRFs`.
  - Total live state ≈ **`96 GRFs < 128 GRFs`** (32 GRF margin).
- Alternative (`MT = 2, NT = 1`, `16 tokens × 16 channels/thread`, matching `W75M5E` `minicpmo_token2mel.hpp:254`):
  - `acc_h[2]` (`16 GRFs`) + `acc_l[2]` (`16 GRFs`) + `ah[2]`/`al[2]`/`b` (`24 GRFs`) ≈ **`56–64 GRFs`** (even higher latency-hiding headroom if `K`-loop prefetching or fused `gelu_tanh` epilogue adds live temporaries).
- **Important defensive note on `denorm_allow`:** Because `ah` is converted via `es::convert<hf>(a)` under ESIMD FTZ, `ah` flushes to `0` *before* `a - es::convert<float>(ah)`, so `al_s` automatically rescues `[2^-25, 2^-14)`. If `denorm_allow` is NOT set, do NOT mix a non-FTZ host/compiler conversion with an FTZ DPAS input — keeping both `ah` and `al_s` inside the same ESIMD FTZ domain guarantees self-consistency.

---

## 3. Load-Time FP16 VNNI Weight Prepack (`+0 B` Permanent VRAM)

### 3.1 Exact Hardware VNNI Permutation

In `xe2_vit_ops.hpp:98–100`:
```cpp
auto pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true>(
    reinterpret_cast<const uint32_t*>(w), wp, rows - 1, wp, k / 2, r0 + 16 * r);
es::simd<operand, 256> b = pairs.template bit_cast_view<operand>();
```
For each `16×16` weight tile `(nt, kt)` with local output channel `c ∈ [0..15]` and local `K` index `kk ∈ [0..15]`, this hardware transpose produces the exact `xmx::dpas<8, 8, float>` B-operand layout:
```text
Layout:      [N / 16][K / 16][8 (k_pair)][16 (n_local)][2 (k_sub)]   (256 FP16 = 512 B / tile)
Inner index: vnni_idx(kk, c) = (kk / 2) * 32 + c * 2 + (kk & 1)
Inverse:     kk = (idx / 32) * 2 + (idx & 1),   c = (idx % 32) / 2
```
This is **bit-identical** (`memcmp == 0`, verified in Section 3 of the CPU oracle) to `BlockPlan::pack` in `minicpmo_token2mel.hpp:1182` and replaces strided 2D transposed loads (16 rows × 32 B/row = 50% cache-line utilization per tile load across strides up to `34,432 B` for `ds_down`) with contiguous 64 B-aligned `es::block_load<hf, 256>(w_vnni + tile_idx * 256, ALIGN64)` (100% cache-line utilization, sequential prefetch along `kt`).

### 3.2 Full MiniCPM-o 5.5 Linear FP16 Weight Inventory & `+0 B` VRAM Proof

Verified via streaming 16-row strip pack → unpack (`memcmp == 0` on 100% of elements across all shapes, plus odd/tail zero-pad verification for `588 → 592`, `19×35 → 32×48`, `1×17 → 16×32`):

| Weight Tensor Group | `N × K` (Aligned) | Count | Tiles (`16×16`) / Matrix | Original Bytes / Matrix | Prepacked Bytes / Matrix | Permanent VRAM Delta | 16-Row Staging Strip | Roundtrip |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v.patch_embd` (`588 → 592` pad) | `1152 × 592` | `1` | `2,664` | `1,363,968 B` | `1,363,968 B` | **`+0 B`** | `18,944 B` | `0-diff` |
| `v.blk.*.qkv` (stacked Q/K/V) | `3456 × 1152` | `27` | `15,552` | `7,962,624 B` | `7,962,624 B` | **`+0 B`** | `36,864 B` | `0-diff` |
| `v.blk.*.attn_out` | `1152 × 1152` | `27` | `5,184` | `2,654,208 B` | `2,654,208 B` | **`+0 B`** | `36,864 B` | `0-diff` |
| `v.blk.*.ffn_up` | `4304 × 1152` | `27` | `19,368` | `9,916,416 B` | `9,916,416 B` | **`+0 B`** | `36,864 B` | `0-diff` |
| `v.blk.*.ffn_down` | `1152 × 4304` | `27` | `19,368` | `9,916,416 B` | `9,916,416 B` | **`+0 B`** | `137,728 B` | `0-diff` |
| `v.vit_merger.qkv + attn_out` | `4608 × 1152` | `1` | `20,736` | `10,616,832 B` | `10,616,832 B` | **`+0 B`** | `36,864 B` | `0-diff` |
| `v.vit_merger.ds_ffn_up` | `17216 × 4608` | `1` | `309,888` | `158,662,656 B` | `158,662,656 B` | **`+0 B`** | `147,456 B` | `0-diff` |
| `v.vit_merger.ds_ffn_down` | `1152 × 17216` | `1` | `77,472` | `39,665,664 B` | `39,665,664 B` | **`+0 B`** | **`550,912 B`** | `0-diff` |
| `mm.up + mm.down` (`proj=4096`) | `8704 × 4608` | `1` | `156,672` | `80,216,064 B` | `80,216,064 B` | **`+0 B`** | `147,456 B` | `0-diff` |
| **Total (`proj=4096`)** | — | **`113` mats** | — | **`1,112,666,112 B` (`1,061.12 MiB`)** | **`1,112,666,112 B` (`1,061.12 MiB`)** | **`+0 B`** | **`538.0 KiB <= 8 MiB`** | **`0-diff`** |

- **Staging & driver-safety contract:** `minicpmo_vision.hpp:834` (`Arena::stage`) already allocates an `8 MiB` (`8,388,608 B = 16,384 × 512 B` tiles) ordinary pageable host buffer. Packing 16-row strips directly from `t.host_ptr` into `Arena::stage` before `dc.upload_bytes_staged(...)` requires **0 extra device bytes**, **0 extra host bytes**, avoids direct file-backed DMA (`kcompactd0` userptr rule in `playbook/hardware/intel-bmg-g31.md`), and saves **`1,061.12 MiB`** vs keeping a duplicate prepacked copy.
- **Note on `load_qkv` (`minicpmo_vision.hpp:1203–1215`):** Since `C = 1152 = 72 × 16` is an exact multiple of 16, Q, K, and V each consist of `72` complete 16-row strips; packing each `[1152, 1152]` slice into contiguous offsets `[0, matrix)`, `[matrix, 2*matrix)`, `[2*matrix, 3*matrix)` produces the exact stacked `[3456, 1152]` VNNI tensor with zero cross-part boundary coupling!

---

## 4. Fused GELU Epilogue Audit (`tanh` vs `erf`)

### 4.1 Launch & Traffic Savings in `MiniCpmOVisionEncoder`

- Per chunk: **28** `gelu_tanh` calls (`27 × b.up` + `1 × ds_up`) and **1** `gelu_erf` call (`mm_up` on `P/16` tokens — only `64 × 4608` floats = `1.18 MiB` for a `448×448` chunk), i.e., **29** standalone GELU launches per chunk.
- **Locked 1080p MiniCPM-o 5.5 baseline (`1920x1080`, `1` overview + `4×2 = 8` slices = 9 total chunks):** `29 × 9 = 261` total standalone GELU launches per frame (`27 × 9 = 243` ViT `b.up` + `1 × 9 = 9` merger `ds_up` = **252 `gelu_tanh` launches**, plus `9` `gelu_erf` launches on `mm_up`). Fusing `gelu_tanh` into the `Gemm` epilogue eliminates **252 of 261 (96.6%)** standalone GELU launches per locked 9-chunk 1080p frame.
- **Theoretical 10-chunk maximum (`max_slice_nums = 9`: `1` overview + `9` slices, e.g. a `3×3` grid):** `29 × 10 = 290` total standalone GELU launches (`28 × 10 = 280` `gelu_tanh` launches eliminated + `10` `gelu_erf` launches).
- Across both chunk counts, fusing `gelu_tanh` eliminates **>99%** of GELU global DRAM read+write traffic (`27 × P_l × 4304 × 4 B × 2` + `(P/4) × 17216 × 4 B × 2`).
- Keeping `gelu_erf` as the single standalone SPMD `sycl::erf` kernel on `mm_up` (only `1.18 MiB` / `< 10 µs`) preserves exact libm `erf` parity with zero approximation risk; alternatively, an ESIMD fused `erf` candidate is quantified below.

### 4.2 Exact Measured FP32 vs FP64 Tolerances (200,001-point sweep `[-10, +10]` + 32 boundary/subnormal/extreme points in `[-100, +100]`)

| Variant | Formula | `max_abs` on `[-10, 10]` | `max_abs` on `[-100, 100]` | `max_ulp` (`|y| >= 1e-6`) | `max_ulp` on `[-4, 10]` | Notes |
|---|---|---:|---:|---:|---:|---|
| `gelu_tanh` (`xe2 std::tanh`) | `0.5f * v * (1.0f + tanh(c * (v + 0.044715f * v^3)))` | `4.325e-7` | `4.325e-7` (`x=4.71`) | `621,780` (`x=-4.74`) | `8,146` | ~20-bit cancellation in `1 + tanh(z)` for `x < -4`. |
| **`gelu_tanh` (`ESIMD W75M5E`)** | `u / (1.0f + exp(min(-2z, 80.0f)))` | **`5.150e-7`** | **`5.150e-7`** (`x=4.67`) | **`29`** (`x=-4.68`) | **`22`** | **Recommended for Wave 4:** native ESIMD `es::exp`, **`21,440×` tighter ULP** than `1 + tanh(z)`. |
| **`gelu_tanh` (`ESIMD clamp88`)** | `s < -88 ? 0 : (s > 88 ? u : u / (1 + exp(-s)))` | **`5.150e-7`** | **`5.150e-7`** (`x=4.67`) | **`29`** (`x=-4.68`) | **`22`** | Same accuracy + exact `0.0f` for `x < -11` (eliminates `~1e-35` clamp floor at `x = -100`). |
| `gelu_erf` (`xe2 std::erf`) | `0.5f * v * (1.0f + erf(v * 0.7071067811865475f))` | `4.472e-7` | `4.472e-7` (`x=5.07`) | `659,219` (`x=-5.05`) | `4,074` | Exact libm `erf`; `1 + erf` cancels on negative tail (use `0.5*v*erfc(-v/sqrt(2))` for `v<0` if zero cancellation desired). |
| `gelu_erf` (`ESIMD A&S 7.1.26`) | `v * (z >= 0 ? 1 - 0.5*erfc_poly : 0.5*erfc_poly)` | `4.184e-7` | `4.184e-7` (`x=3.10`) | `25,039` (`x=-4.94`) | `5,976` | Pure ESIMD `exp`+poly candidate (`max_abs <= 4.2e-7`), `26×` tighter negative-tail ULP than `1 + erf`. |

---

## 5. Actionable Wave 4 (`W75M5J`) Implementation Blueprint for BMG-G31

1. **`arcane/include/kernels/dpas/xe2_vit_ops.hpp`:**
   - Add `LO_SCALE = 2048.0f` (`kInvLoScale = 1.0f / 2048.0f`) to `Gemm<hf, false>`:
     - Compute `al[m] = es::convert<hf>((a - es::convert<float>(ah[m])) * 2048.0f);`
     - Split accumulators into `acc_h` and `acc_l`, combining post-`K`-loop as `acc_h + acc_l * (1.0f / 2048.0f)` (verify `grf_count: 128`, `0/0/0` spills/private/PTMB in `.ze_info`; fall back to `MT=2, NT=1` if `blocks=2` ever spills).
   - Add a prepacked-VNNI `Gemm` path (or opt-in template flag `bool PREPACKED_VNNI`) replacing `lsc_load_2d<uint32_t, 8, 16, 1, true>` with `es::block_load<hf, 256>(w + tile_idx * 256, ALIGN64)`.
   - Fuse `Activation::gelu_tanh` into the `Gemm` epilogue using `gelu_tanh_esimd_clamp88` (`u / (1 + exp(-2z))` with `-88 / +88` guards) and keep `Activation::gelu_erf` either on the single tiny SPMD `sycl::erf` pass (recommended for strict `mm_up` parity) or fused A&S 7.1.26 after verifying end-to-end cosine/token parity.
2. **`arcane/src/models/minicpmo_vision.hpp`:**
   - Pack `v.patch_embd`, `load_qkv`, and `load_linear` weights into tiled VNNI `[N/16][K/16][8][16][2]` inside the existing `8 MiB` `Arena::stage` during `load()` (`+0 B` permanent VRAM, `+0 B` host staging).
3. **Qualification Gates (on BMG-G31 GPU):**
   - Standalone & full-binary `.ze_info`: `grf_count: 128`, `0/0/0` spills/priv/PTMB, `new_or_changed == []` on unchanged kernels.
   - Lossless `--kv f16` & Balanced `--kv f16` parity across `vis_896`, `minicpmo_448x448`, `minicpmo_720p`, `minicpmo_1080p` (`cos >= 0.999995`, exact token SHA parity check, `DIFF=0` kernel faults).
   - `python3 -B arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` → `0/69`.

---

## 6. Verification Receipts (Read-Only Source / Analytic + CPU Golden Oracle — Not a Measured GPU Kernel Improvement)

- **Summary:** All findings above are **read-only source / analytic + CPU-oracle results** intended to guide a future BMG-G31 kernel wave; no GPU kernel was modified or benchmarked in this audit.
- **Oracle source:** `arcane/tests/test_minicpmo_vit_w75m5j_oracle_cpu.cpp` (registered in `.github/workflows/repository-hygiene.yml`).
- **WSL `g++ 13.3.0`** (`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`): `0` warnings, **`PASS checks=1137729 failures=0`** (`0.94s`).
- **WSL `clang++ 18.1.3`** (`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`): `0` warnings, **`PASS checks=1137729 failures=0`** (`0.84s`).
- **Windows MSVC 2022 `cl`** (`/nologo /std:c++20 /O2 /W4 /WX /EHsc`): `0` warnings, **`PASS checks=1137729 failures=0`**.
- **Env hygiene gate:** `python3 -B arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` → `ok: true`, `0/69` violations.
