# Win11 Cross-Vendor Hybrid — `Qwen3-8B-Q4_K_M` on Intel Arc Pro B70 + AMD Radeon RX 9060 XT (`gfx1200`)

- **Base commit:** `7ebaca8e54` (follows Win11 hybrid commit `75eadbcb64`)
- **Host / OS:** `ai5090` / Windows 11 x86_64
- **Model:** `Qwen3-8B-Q4_K_M.gguf` (`Qwen/Qwen3-8B-GGUF`, `5,027,783,488` B, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`)
  - `qwen3`, 36 layers, `hidden=4096`, `ffn=12288`, `q_dim=4096`, `heads=32/8`, `head_dim=128`, `vocab=151936`, `has_qk_norm=1`, `rope_neox=1`, BF16 KV
  - Tensors: `145` F32, `217` `Q4_K`, `37` `Q6_K`. Layer sizes: `103.532 MiB` or `116.938 MiB` (`blk.0` & `blk.35` = `116.938 MiB`); all 36 layers = `3968.473 MiB`; `output.weight` (`lm_head`, `Q6_K`) = `486.855 MiB`.
  - **`token_embd` placement:** Stays on **CPU host mmap** (`333.844 MiB` `Q4_K`, `m.embedding_bytes = 0` in `arcane_gguf_hybrid_loader.hpp`); only `[rows, hidden]` FP32 activations cross H2D into Stage 0.
- **Devices:**
  - `device[0]`: `Intel(R) Graphics` (iGPU, unused in benchmarks)
  - `device[1]`: `Intel(R) Arc(TM) Pro B70 Graphics` (`ikc_opencl_plugin.dll`, `cl_intel_subgroups` SG16, unchanged)
  - `device[2]`: `gfx1200` / AMD Radeon RX 9060 XT (`ikc_opencl_plugin.dll`, OpenCL driver `3661.0 (PAL,LC)`, coexisting safely with untouched Radeon server PID `11556` at `14,726.6 MiB` dedicated VRAM usage)
- **`Qwen3-4B-Q4_K_M` note:** Rejected by `arcane_gguf_hybrid_loader.hpp` (`GGUF dense model requires n_heads * head_dim == hidden`: `32×128=4096 != 2560`; `Qwen3-0.6B` similarly has `16×128=2048 != 1024`). `qwen2-0_5b-instruct-q4_k_m.gguf` (`896 == 896`) was used as the small `Q4_K`/`Q6_K` check.

## Root Causes & Changes (`arcane/plugins/hybrid/ikc_opencl_plugin.c`)

1. **AMD PAL `<128 MiB` silent host-read spill (primary bottleneck — `1.8 GB/s` vs `218–447 GB/s`):**
   - Probing single allocations on `gfx1200` under live Radeon server load revealed a sharp PAL sub-allocator placement cliff: `48 MiB` ran at `129.3 GB/s`, `64–112 MiB` silently fell back to **`1.8 GB/s`** host-read memory (and cumulative `16 MiB` chunks spilled from `32 MiB` onward), while single **`>=128 MiB`** buffers landed in discrete VRAM at **`218.0–259.2 GB/s`** (`128 MiB`: `218.0 GB/s`, `192 MiB`: `247.7 GB/s`, `256 MiB`: `251.6 GB/s`).
   - Fix: On `use_wave32_lds` devices, `stage_open` (`IKC_STAGE_MODE_REAL_TF`, total weights `>=24 MiB`) allocates one `CL_MEM_READ_ONLY` parent `weight_arena` (`>=128 MiB`), slices 256-byte-aligned OpenCL 1.2 `clCreateSubBuffer` handles for every layer tensor plus `output_norm`/`lm_head`, and releases all sub-buffers strictly before `weight_arena` in `dispose()`. Isolated sub-buffer reads hit `447.3 GB/s` (`27 MiB`), `225.1 GB/s` (`39 MiB`), and `262.3 GB/s` (`41 MiB`).
2. **Pure OpenCL 1.2 `IKC_HAVE_WAVE32_LDS` fast paths for `Q4_K` and `Q6_K` (no `cl_khr_subgroups`):**
   - Isolated 20× batched `gfx1200` micro-benchmarks (inside VRAM fast pool):
     - `Q4_K 12288×4096` (`27.00 MiB`): `local={16,4}` `0.1132 ms` (`250.0 GB/s`) → **`q4_k_row_lane32` (2 super-blocks/wave32, 16 lanes/sb, `vload_half`) `0.1044 ms` (`271.2 GB/s`, +8.5%)**. (1-sb/wave32 was slower at `192.8 GB/s`; split-`p` `uchar4`/`float4` was `206.7 GB/s`; unrolled 1-sb was `227.7 GB/s`.)
     - `Q6_K 2048×12288` (`19.69 MiB`): `local={16,4}` `0.0768 ms` (`268.6 GB/s`) → **`q6_k_row_lane32` (32-lane coalesced, `vload_half`) `0.0702 ms` (`294.2 GB/s`, +9.5%)**.
   - Wired into `ikc_real_matvec_q4_k`, `ikc_real_matvec_q6_k`, `MV_RUN` dispatch, and `ikc_lm_argmax` (`Q8_0`/`Q4_K`/`Q6_K`), leaving Intel SG16 and generic paths untouched.

## Live `Qwen3-8B-Q4_K_M` Results (Prompt: `"The capital of France is"`, `--ignore-eos`)

| Config | `prefill` (ms) | `stage0` (ms) | `boundary` (ms) | `stage1` (ms) | `lm_head` (ms) | Decode (ms/tok) | `decode_tok_s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single B70 `36L+lm`, `ctx=64` (base) | 98.89 | 22.3163 | — | — | 5.4174 (B70) | 27.7950 | 35.98 |
| Single B70 `36L+lm`, `ctx=128` (base) | 99.79 | 22.3484 | — | — | 5.4417 (B70) | 27.9800 | 35.74 |
| Single B70 `36L+lm`, `ctx=64` (post) | 98.84 | 22.1983 | — | — | 5.4343 (B70) | 27.7326 | 36.06 |
| Single B70 `36L+lm`, `ctx=128` (post) | 100.68 | 22.3707 | — | — | 5.3216 (B70) | 27.6734 | 36.14 |
| Hybrid A `AMD[0,1)+B70[1,36)+lm`, `ctx=64` (base) | 362.31 | 41.1691 (AMD) | 0.5157 | 22.0291 (B70) | 5.3936 (B70) | 69.3792 | 14.41 |
| **Hybrid A `AMD[0,1)+B70[1,36)+lm`, `ctx=64` (post)** | **108.44** | **1.8431** (**22.3×**) | 0.3444 | 21.5761 (B70) | 5.2635 (B70) | **29.1153** | **34.35** (**2.38×**) |
| Hybrid A `AMD[0,1)+B70[1,36)+lm`, `ctx=128` (base) | 361.69 | 41.2102 (AMD) | 0.5532 | 22.1022 (B70) | 5.4844 (B70) | 69.3582 | 14.42 |
| **Hybrid A `AMD[0,1)+B70[1,36)+lm`, `ctx=128` (post)** | **108.72** | **1.8176** (**22.7×**) | 0.2769 | 21.5423 (B70) | 5.2926 (B70) | **29.1342** | **34.32** (**2.38×**) |
| Hybrid A-2L `AMD[0,2)+B70[2,36)+lm`, `ctx=64` (post) | 108.37 | 2.6821 (AMD) | 0.3207 | 20.7999 (B70) | 5.2721 (B70) | 29.0836 | 34.38 |
| Hybrid B `B70[0,35)+AMD[35,36) host-lm`, `ctx=64` (base) | 620.79 | 22.2510 (B70) | 0.0897 | 45.1063 (AMD) | 245.6353 (CPU) | 313.0943 | 3.19 |
| Hybrid B `B70[0,35)+AMD[35,36) host-lm`, `ctx=64` (post) | 315.26 | 22.2870 (B70) | 0.1444 | **6.1480** (**7.3×**) | 240.7535 (CPU) | 269.9682 | 3.70 |
| **Hybrid B-GPU `B70[0,35)+AMD[35,36)+lm`, `ctx=64` (post)** | **106.22** | 21.9969 (B70) | 0.0965 | **1.7291** (**26.1×**) | **1.9729** (AMD, **259 GB/s**) | **26.0052** | **38.45** (**1.07× vs B70**) |
| **Hybrid B-GPU `B70[0,35)+AMD[35,36)+lm`, `ctx=128` (post)** | **106.50** | 21.9802 (B70) | 0.0621 | **1.8280** (**24.7×**) | **2.0934** (AMD) | **26.0621** | **38.37** (**1.06× vs B70**) |
| **Hybrid B-GPU-2L `B70[0,34)+AMD[34,36)+lm`, `ctx=128` (post)** | **105.82** | 21.2406 (B70) | 0.0803 | **2.3090** (AMD) | **1.9149** (AMD, **267 GB/s**) | **25.6722** | **38.95** (**1.08× vs B70**) |

In **Hybrid B-GPU** (`35/1` and `34/2`), offloading `Q6_K` `lm_head_v1` (`486.9 MiB`) onto AMD RX 9060 XT inside the single PAL arena cut `lm_head` latency from **`5.32–5.44 ms` (B70)** to **`1.91–2.09 ms` (AMD, `2.7×` faster)**, making the **2-vendor hybrid faster than single-GPU B70** (`38.95` vs `36.14 tok/s`). In **Hybrid B host-lm**, the `240–246 ms` CPU `lm_head` gap between tokens allows the RX 9060 XT to clock down, explaining `6.15 ms` vs `1.73 ms` in GPU `lm_head_v1` mode.

## Regression Benchmarks (`20/4` and `21/3`)

| Model / Config | `prefill_stage1` AMD (ms) | `stage1` AMD (ms) | `lm_head` AMD (ms) | Decode (ms/tok) | `decode_tok_s` |
|---|---:|---:|---:|---:|---:|
| `qwen2-0_5b-instruct-q4_k_m` `20/4 ctx=64` (base) | 52.46 | 0.9666 | 0.7251 | 6.3424 | 157.67 |
| **`qwen2-0_5b-instruct-q4_k_m` `20/4 ctx=64` (post)** | **5.00** (**10.5×**) | **0.9060** | **0.7138** | **6.2146** | **160.91** |
| `qwen2.5-0.5b-instruct-q8_0` `20/4 ctx=64` (`75eadbcb64`) | 73.39 | 0.7350 | 0.7254 | 5.0322 | 198.72 |
| `qwen2.5-0.5b-instruct-q8_0` `20/4 ctx=64` (base today) | 71.79 | 0.7372 | 0.7294 | 4.8757 | 205.10 |
| **`qwen2.5-0.5b-instruct-q8_0` `20/4 ctx=64` (post)** | **2.34** (**30.7×**) | **0.6517** | **0.6912** | **4.7453** | **210.73** |
| `qwen2.5-0.5b-instruct-q8_0` `21/3 ctx=128` (`75eadbcb64`) | 55.44 | 0.5933 | 0.7298 | 5.0853 | 196.65 |
| **`qwen2.5-0.5b-instruct-q8_0` `21/3 ctx=128` (post)** | **2.08** (**26.7×**) | **0.5679** | **0.7135** | **4.8571** | **205.88** |

## Exact Parity vs Single-Stage Intel Arc Pro B70

(`tools/hybrid/arcane_hybrid_run.cpp` `--verify-single-stage` uses `rdevs[0]`, which is the Intel iGPU here; a scratch-only build pointing `--verify-single-stage` at `rdevs[1]` verified directly against Intel Arc Pro B70.)

| Run | Token Match | `rel_L2` | `max_abs` | `max_rel_L2` | `lm_head_host` | Teardown / Unload |
|---|---|---:|---:|---:|---|---|
| `Qwen3-8B` Hybrid A `1/35 ctx=64 s=24` | **24/24 exact** | `6.651e-4` | `4.005e-2` | `1.137e-3` | **24/24** | `pass=true`, `unloaded=true` |
| `Qwen3-8B` Hybrid B-GPU `35/1 ctx=64 s=24` | **24/24 exact** | **`2.209e-7`** | `1.526e-5` | `6.595e-6` | **24/24** | `pass=true`, `unloaded=true` |
| `Qwen3-8B` Hybrid B-GPU-2L `34/2 ctx=128 s=24` | **24/24 exact** | **`8.589e-6`** | `2.937e-4` | `2.810e-5` | **24/24** | `pass=true`, `unloaded=true` |
| `Qwen3-8B` Hybrid B host-lm `35/1 ctx=64 s=24` | **24/24 exact** | **`2.209e-7`** | `1.526e-5` | `6.595e-6` | `0/0` (host) | `pass=true`, `unloaded=true` |
| `Qwen3-8B` Hybrid A `1/35` & B-GPU `35/1` `ctx=64 s=32` | **32/32 exact** | — | — | — | — | `pass=true`, `unloaded=true` |
| `qwen2-0_5b-instruct-q4_k_m` `20/4 ctx=64 s=24` | **24/24 exact** | **`3.839e-7`** | `3.052e-5` | `4.596e-7` | **24/24** | `pass=true`, `unloaded=true` |
| `qwen2.5-0.5b-instruct-q8_0` `20/4 ctx=64 s=24` | **24/24 exact** | **`5.579e-7`** | `2.670e-5` | `2.861e-4` | **24/24** | `pass=true`, `unloaded=true` |

All runs generated identical coherent text: `" Paris. The capital of the United States is Washington, D.C. The capital of Japan is Tokyo. The capital of Brazil is Brasília. The capital of"`.

## Build & Hygiene Verification

- **Win11 MSVC:** `ikc_opencl_plugin.dll` exit `0` (`/O2 /fp:precise /LD /std:c11 /W3`); `arcane_hybrid_run.exe` exit `0` (`/O2 /fp:precise /EHsc /std:c++20 /W3`).
- **WSL GCC `-Werror`:** `gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared` on `ikc_opencl_plugin.c` exit `0` (`0` warnings/errors).
- **Hygiene:** `LLAMA_SERVER_RUNNING=1` (PID `11556`, untouched), `ORPHANS=0`, `C:` free space `39.26 GiB`.
