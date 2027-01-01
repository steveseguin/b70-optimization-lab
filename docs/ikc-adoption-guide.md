# IKC Adoption Guide for Inference Engine Authors

The **Inference Kernel Contract (IKC)** is a vendor-neutral, zero-dependency conformance toolkit (`ikc/ikc.pyz`, 141 KB Python 3 stdlib zipapp) plus **MIT-0** C99 layout reference headers, golden numerical oracles, compiler spill scanners, and flagship operator blueprints.

It is built for external inference engines — **`xe-serve`**, **`b-line`**, **`llama.cpp`**, and custom **OpenCL**, **SYCL**, **CUDA**, **ROCm/HIP**, **Vulkan**, or **Metal** backends — with **zero dependency on Arcane internals**.

---

## 1. 15-Minute Quickstart (MIT-0 Consumer Kit)

Everything you need lives in three vendor-neutral paths:

- `ikc/ikc.pyz` — standalone single-file CLI (`python3 -I -S ikc/ikc.pyz ...`)
- `spec/ikc/reference/` — MIT-0 / Apache-2.0 C99 headers (`ikc_q8_0_planar.h`, `ikc_xetile16.h`)
- `examples/ikc/` — MIT-0 copy-paste consumer kit across all 6 backends (`c99/ikc_consumer_example.c`, `opencl/q8_0_planar_gemv.cl`, `vulkan/q8_0_planar_gemv.comp`, `sycl/xetile16_gemv_ref.cpp`, `cuda/xetile16_q4_k_gemv.cu`, `metal/q8_0_planar_gemv.metal`, `github-actions-ikc.yml`)

### Step 1 — Compile the Reference C99 Consumer (GCC, Clang, or MSVC)

```bash
# Linux / macOS / WSL (zero warnings, zero <math.h> dependency)
gcc -std=c99 -O2 -Wall -Wextra -Werror -Ispec/ikc/reference \
    examples/ikc/c99/ikc_consumer_example.c -o /tmp/ikc_consumer_example
```

```powershell
# Windows MSVC
cl /nologo /TC /W4 /WX /O2 /I spec\ikc\reference `
   examples\ikc\c99\ikc_consumer_example.c /Fe:ikc_consumer_example.exe
```

### Step 2 — Run All Layout & Numerical Gates in One Command (`verify --cmd`)

Verify every built-in weight layout (17 quant types) and every built-in numerical oracle (8 FP64/0-ULP oracles) in one pass:

```bash
python3 -I -S ikc/ikc.pyz verify --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz verify --cmd /tmp/ikc_consumer_example --json
```

You can also run `check-layout` and `check-oracle` individually:

IKC ships deterministic golden vectors covering **`Q8_0`** (`ikc:layout/q8_0-planar@1`) and all **16 `xetile16_v0` quant types** (`Q4_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `MXFP4`, `Q2_0`, and OCP **`MXFP8`** `E4M3FN+E8M0`), including NaN/Inf/subnormal scale bit-preservation and multi-tile `32×512` band strides:

```bash
python3 -I -S ikc/ikc.pyz check-layout --list
python3 -I -S ikc/ikc.pyz check-layout q8_0-planar --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-layout xetile16    --cmd /tmp/ikc_consumer_example
```

**External packer CLI contract:** `<CMD> pack|unpack <TYPE> <N> <K> <in_path> <out_path>`

### Step 3 — Verify Cross-Engine Numerical Parity (`check-oracle`, 8 FP64 Oracles)

IKC provides 8 deterministic golden oracles covering both `EXACT` (`0 ULP`) and `BOUNDED` (FP64 reference + `M=1..8` batch row-invariance) contracts:

| Oracle ID | Layout / Weight Type | Class | Gate |
|---|---|---|---|
| `q8_0_planar_gemv_exact_v0` | `ikc:layout/q8_0-planar@1` (`Q8_0`) | `EXACT` | `max_ulp == 0` |
| `q8_0_planar_gemv_fp32_v0` | `ikc:layout/q8_0-planar@1` (`Q8_0`) | `BOUNDED` | `max_abs <= 1e-4`, `rel_l2 <= 1e-5` |
| `q8_0_planar_gemm_m1_8_v0` | `ikc:layout/q8_0-planar@1` (`Q8_0`) | `BOUNDED` | FP64 + `M=1..8` invariance `<= 1e-4` |
| `xetile16_q4_k_gemv_fp32_v0` | `xetile16_v0` (`Q4_K`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` (`1×1` & `2×2` bands) |
| `xetile16_q4_0_gemv_fp32_v0` | `xetile16_v0` (`Q4_0`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` |
| `xetile16_q6_k_gemv_fp32_v0` | `xetile16_v0` (`Q6_K`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` |
| `xetile16_mxfp8_gemv_fp32_v0` | `xetile16_v0` (`MXFP8`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` |
| `xetile16_iq4_xs_gemv_fp32_v0` | `xetile16_v0` (`IQ4_XS`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` |

```bash
python3 -I -S ikc/ikc.pyz check-oracle --list
python3 -I -S ikc/ikc.pyz check-oracle xetile16_q6_k_gemv_fp32_v0   --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle xetile16_mxfp8_gemv_fp32_v0  --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle xetile16_iq4_xs_gemv_fp32_v0 --cmd /tmp/ikc_consumer_example
```

**External runner CLI contract:** `<CMD> <ORACLE_ID> <M> <N> <K> <packed_weights> <acts_f32> <out_f32>`

### Cross-GPU Reference Shaders & Kernels (`examples/ikc/`)

- **Vulkan (`examples/ikc/vulkan/q8_0_planar_gemv.comp`)**: Core GLSL 450 compute shader reading `ikc:layout/q8_0-planar@1` directly via `unpackHalf2x16` + `bitfieldExtract` (zero vendor extensions).
- **CUDA / HIP (`examples/ikc/cuda/xetile16_q4_k_gemv.cu`)**: Portable CUDA/HIP kernel reading coalesced `xetile16_v0` `Q4_K` tiles directly (zero framework dependencies; `nvcc --ptxas-options=-v` verified `0` spills under `ikc scan --profile nvidia-cuda`).
- **Apple Metal (`examples/ikc/metal/q8_0_planar_gemv.metal`)**: MSL 2.4+ kernel reading `ikc:layout/q8_0-planar@1` directly with `simd_sum` reduction (zero framework dependencies).
- **OpenCL C (`examples/ikc/opencl/q8_0_planar_gemv.cl`)** & **SYCL 2020 (`examples/ikc/sycl/xetile16_gemv_ref.cpp`)**: Portable Intel Xe / cross-vendor GPU reference kernels.

---

## 2. Zero-Spill Static CI Gates (`scan`, `--log`, and `--sarif`)

Run offline register-spill & scratch-memory audits in CI without attaching a GPU. `ikc scan` exits `0` on clean kernels (`PASS`), `0` with warnings on scratch/stack-only usage (`WARN`), `1` on register spills or compiler errors (`FAIL`), and `5` on unsupported artifacts (`UNSUPPORTED`, never a false pass):

```bash
# Intel Xe: binary ELF/.bin/.exe OR raw ocloc/icpx build log via --log <file|->
python3 -I -S ikc/ikc.pyz scan build/kernel.bin --profile intel-xe --sarif ikc.sarif
ocloc compile ... 2>&1 | python3 -I -S ikc/ikc.pyz scan --log - --profile intel-xe --exit-code 0 --sarif ikc.sarif

# NVIDIA CUDA: nvcc --ptxas-options=-v log (verified live on TITAN RTX sm_75)
python3 -I -S ikc/ikc.pyz scan build/ptxas.log --profile nvidia-cuda --sarif ikc.sarif

# AMD ROCm: HSACO ELF or hipcc/llvm-objdump metadata (verified live on RX 9060 XT gfx1200)
python3 -I -S ikc/ikc.pyz scan build/kernel.hsaco --profile amd-rocm --sarif ikc.sarif

# Vulkan: VK_KHR_pipeline_executable_properties JSON / compiler stats
python3 -I -S ikc/ikc.pyz scan build/pipeline_stats.json --profile vulkan --sarif ikc.sarif
```

For GitHub Actions, drop `examples/ikc/github-actions-ikc.yml` into `.github/workflows/ikc.yml` to upload SARIF findings directly to GitHub Code Scanning.

---

## 3. Vendor-Neutral Flagship Operator Blueprints (`MIT-0`)

Four normative blueprints under `spec/ikc/blueprints/` specify math semantics, layout bindings, numerical tolerances, and zero-spill invariants for modern LLM/omni architectures:

| Blueprint | Architecture Covered | Key Contracts |
|---|---|---|
| `spec/ikc/blueprints/qwen4_gdn_moe_v0.md` | Qwen4 Gated DeltaNet + Sparse MoE | FP32 recurrent state, causal conv1d parity, `M=1..8` MoE invariance |
| `spec/ikc/blueprints/minicpmo_vision_bicubic_v0.md` | MiniCPM-o Vision & Bicubic Resampler | Half-pixel bicubic pos-embed interpolation, `0-ULP` slice-cache parity, `prompt_id` framing |
| `spec/ikc/blueprints/deepseek_v4_mla_v0.md` | DeepSeek-V4 Multi-Head Latent Attention | Absorbed decode vs materialized prefill equivalence, FP32 online softmax & split-KV |
| `spec/ikc/blueprints/gemma4_ple_swa_v0.md` | Gemma 4 PLE + Sliding-Window Attention | `0-ULP` PLE row-cache transparency, SWA ring-buffer & tail prefix restore parity |

---

## 4. Preregistered Performance Receipts (`plan`, `verify`, `compare`)

To prevent cherry-picked timing regressions across compiler/driver updates, bind every speedup claim to a preregistered ABBA/BAAB device-timestamp plan:

```bash
python3 -I -S ikc/ikc.pyz plan --host-id my-gpu --driver-version 1.0 --compiler-version 2026.3 \
  --oracle-id xetile16_q6_k_gemv_fp32_v0 --profile intel-xe --buckets decode_m1,prefill_m8 --out plan.json
python3 -I -S ikc/ikc.pyz verify receipt.json
python3 -I -S ikc/ikc.pyz compare baseline_scan.json candidate_scan.json --md
```
