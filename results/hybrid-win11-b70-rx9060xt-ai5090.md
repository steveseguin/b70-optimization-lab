# Win11 Cross-Vendor Hybrid — Intel Arc Pro B70 + AMD Radeon RX 9060 XT (`gfx1200`)

- **Base commit:** `f7737b8ace` (rebased cleanly on Phase 4B `c16aec877f`, all `IKRW v4` MoE kernels preserved)
- **Host / OS:** `ai5090` / Windows 11 x86_64
- **Model:** `qwen2.5-0.5b-instruct-q8_0.gguf` (`qwen2`, 24 layers, `hidden=896`, `ffn=4864`, `vocab=151936`, BF16 KV)
- **Stage 0:** `Intel(R) Arc(TM) Pro B70 Graphics` (`ikc_opencl_plugin.dll`, `cl_intel_subgroups` SG16, `--device0 1`)
- **Stage 1:** `gfx1200` / AMD Radeon RX 9060 XT (`ikc_opencl_plugin.dll`, pure OpenCL 1.2 `IKC_HAVE_WAVE32_LDS` + borrowed single queue, `--device1 2`, driver `3661.0 (PAL,LC)`)

## Root Causes & Fixes

1. **10.5× AMD PAL 2-queue cliff (primary):** `open_device()` created `d->queue` and `stream_create()` created a second `cl_command_queue` on the same `cl_context`. Isolated A/B on 4L `qwen2.5-0.5b` dropped from `8.739 ms` (2 queues, second unused) to `0.832 ms` (1 queue). Fix: loan `d->queue` to the first `OBJ_STREAM` (`borrowed_queue`/`queue_lent`); allocate dedicated queues only for concurrent 2nd+ streams.
2. **Broken `cl_khr_subgroups` `sub_group_reduce_add` on AMD-APP 3661.0 + vectorized Q8_0:** `sub_group_reduce_add(1..32)` returned `136.0` (lanes `0..15` only) instead of `528.0` on `gfx1200`. Replaced with pure OpenCL 1.2 wave32 LDS (`vload_half` + `char4`/`float4` `vload4` + 1-barrier sum, `local={64,1}`) for Q8_0 matvec and `lm_head_v1` argmax (`295.2 GB/s` isolated `lm_head`), leaving Intel SG16 untouched.
3. **`~64.8 MB` AMD PAL fast sub-allocation cliff (under live Radeon server):** With `~15.73/15.92 GiB` VRAM already occupied, sub-allocated `cl_mem` beyond `~64.8 MB` spilled per 4.63 MB buffer at `+2.64 ms` (`1.76 GB/s`, matching host-allocated read speed). Added lazy-grow `o->scratch_rows` (starts at `1u`, grows safely across all 10 `IKRW v4` scratch buffers while retaining full `d->max_rows` VRAM accounting).
4. **Win32 `lm_head` poll jitter:** Yield (`Sleep(0)`) for the first `5 ms` before backing off to `100 us` `Sleep(1)`.
5. **Win32 portability shims:** Minimal `#ifdef _WIN32` shims in `arcane_gguf_hybrid_loader.hpp`, `ikc_opencl_plugin.c`, `ikc_cuda_plugin.cu`, and `arcane_hybrid_run.cpp` (Winsock2 + `--device0`/`--device1`).

## Live Results (Post-Rebase Repo Build)

| Config | `stage0` B70 (ms) | `boundary` (ms) | `stage1` AMD (ms) | `lm_head` AMD (ms) | Decode (ms/tok) | `decode_tok_s` | Parity (`--verify-single-stage`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline `20/4`, `ctx=128` | 3.4414 | 0.0671 | 9.0416 | 2.9736 | 15.8056 | 63.27 | 24/24 exact (`rel_L2=2.71e-7`) |
| **Post-rebase `20/4`, `ctx=64`** | 3.3103 | 0.0458 | **0.7350** (**12.3×**) | **0.7254** (**4.1×**) | **5.0322** | **198.72** (**3.14×**) | **24/24 exact** (`rel_L2=5.58e-7`, `lm_host=24/24`) |
| **Post-rebase `21/3`, `ctx=128`** | 3.4819 | 0.0801 | **0.5933** | **0.7298** (**4.1×**) | **5.0853** | **196.65** (**3.11×**) | **24/24 exact** (`rel_L2=5.49e-6`, `lm_host=24/24`) |
| Dual-B70 `20/4`, `ctx=128` (pre-rebase check) | 3.2984 | 0.0483 | 0.6769 (B70) | 0.8662 (B70) | 4.9395 | 202.45 | `pass=true` |

All post-rebase runs reported `quarantined=false`, `teardown_ok=true`, `unloaded=true`, `pass=true`.

## Build & `-Werror` Verification

- **Win11 MSVC:** `ikc_opencl_plugin.dll` exit `0`, `arcane_hybrid_run.exe` exit `0`.
- **Win11 `nvcc 12.9` (`sm_75`):** `ikc_cuda_plugin.dll` exit `0`, **34 kernels, `0 bytes spill stores, 0 bytes spill loads`**.
- **WSL `-Werror`:** `gcc -std=c99 -O2 -Wall -Wextra -Werror` `ikc_opencl_plugin.c` exit `0`; `nvcc 12.8 -O2 -std=c++17 -arch=sm_75 -Xcompiler "-fPIC -Wall -Wextra -Werror"` `ikc_cuda_plugin.cu` exit `0` (**34 kernels, 0 spills**); `g++ -std=c++20 -O2 -Wall -Wextra -Werror` `arcane_hybrid_run.cpp` exit `0`.
- **Win32 `ikc_hip_plugin.dll`:** Not built here because no HIP/ROCm compiler SDK is installed on this host (runtime driver DLLs only).
