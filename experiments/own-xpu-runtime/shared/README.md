# Shared Xe2 Runtime Header Layer (`experiments/own-xpu-runtime/shared/`)

Bottom-up shared source-of-truth for **both** `b70-engine` (already migrated) and `inkling2` (adopt incrementally after Mega-Win #59/#60 closes — **zero edits to `inkling2/src/*`** until promoted).

## Design Principles (Zero ABI / Numerics Drift)
1. **Strict Hardware Safety Contract** (matched 1:1 to `inkling2/src/device.hpp` & `tp_sync_opt.hpp`):
   - **Dedicated per-card `sycl::context(dev)`**: never the default shared platform context (prevents Intel `xe` driver VRAM→host-RAM spilling).
   - **512 MiB VRAM reserve guard** (`B70_MEM_RESERVE_MB` / `INK_MEM_RESERVE_MB`) + **20 ms destructor copy-engine drain** (`q.wait(); free; sleep_for(20ms)`).
   - **ZERO GPU P2P** and **ZERO pinned/USM-host/mlock memory** (`sycl::malloc_host` forbidden); multi-card TP uses ordinary 4096-byte page-aligned pageable RAM (`::operator new(..., align_val_t{4096})`).
   - **0.0% idle CPU**: event-scoped bounded user-space poll (`zeEventQueryStatus` up to `poll_us`, default `300 µs`) followed by blocking `ev.wait_and_throw()`.
2. **Bit-Exact IEEE-754 Numerics** (matched 1:1 to `inkling2/src/formats.hpp`, `bfsplit.hpp`, `moe_route_opt.hpp`, `tp_sync_opt.hpp`):
   - `mac(acc, a, b)` honors `B70_NO_FMA` / `INK_NO_FMA` so FMA and no-FMA reference builds agree bit-for-bit.
   - Exact 3-part FP32→BF16 split (`bf_rn`, `bf_f`, `split3`: `x = a + b + c` exact) shared by Xe2 XMX DPAS prefill kernels.
   - Exact GGML type IDs (`F32..NVFP4`), block sizes, `kv_nl` (IQ4_NL/XS), `kv_fp4` / `ue4m3` (NVFP4), and `scale_min_k4` (Q4_K/Q5_K).
   - Exact 0-ULP TP reduction order: `TP=2` (`p0 + p1`), `TP=4` (`(p0 + p1) + (p2 + p3)` pairwise tree).
   - Deterministic MoE routing tie-break: larger score first, ties broken by lower expert index.
3. **Host-Only Testability (`-DB70_SHARED_HOST_ONLY`)**:
   - `platform.hpp`, `gguf.hpp`, `tp_allreduce.hpp` (reductions), and `xe2_ops.hpp` (MoE routing reference) compile under plain `g++` with zero SYCL/GPU dependency so CPU CI verifies every invariant without touching GPUs.

## Header Boundary Map (`b70-engine/src/core/` vs `inkling2/src/`)

| Shared Header | Absorbs from `b70-engine/src/core/` | Aligns with `inkling2/src/` (for incremental adoption) |
|---|---|---|
| `shared/platform.hpp` | `core/platform.hpp` (`MappedFile`, `release_pages`, `env_int`) | `device.hpp` (`now_s`, `pread_exact`), `tp_sync_opt.hpp` (`alloc_page_aligned`, `ScopedThreadPin`) |
| `shared/gguf.hpp` | `core/gguf.hpp` (`GGMLType`, `GGUFFile`, `ModelConfig` + MoE fields) | `gguf.hpp` (`GType`, `type_block`), `formats.hpp` (`mac`, `kv_nl`, `kv_fp4`, `ue4m3`, `scale_min_k4`), `bfsplit.hpp` (`bf_rn`, `bf_f`, `split3`) |
| `shared/device.hpp` | `core/device.hpp` (`DeviceContext`, `DevWeight`, staged upload, TP row/col/expert slicing) | `device.hpp` (per-card `sycl::context`, 512 MiB reserve guard, 20 ms destructor drain, `enumerate_intel_gpus`) |
| `shared/tp_allreduce.hpp` | `TPAllReduce` extracted from `core/device.hpp` | `tp_sync_opt.hpp` (4096B pageable buffers, pairwise `TP=4` tree, bounded `zeEventQueryStatus` poll) |
| `shared/xe2_gemv.hpp` | `core/xe2_gemv.hpp` (`Gemv1R` `R=4`, SLM `R=2`, batched GEMM, embed, argmax) | `gemv2.hpp` (`Gemv1R`), `xmx_dense.hpp` (exact-split BF16 XMX `joint_matrix` prefill), `xmx_moe.hpp` (fused 3D MoE expert GEMV/GEMM) |
| `shared/xe2_ops.hpp` | `core/xe2_ops.hpp` (norms, RoPE, FP16/Q8_0/SWA/HD512 GQA, SwiGLU/GeGLU, GDN) | `moe_route_opt.hpp` (deterministic top-k MoE router), `wide_attn_prep.hpp` (multi-sequence `B<=32` wide RoPE/KV/GQA) |

## Migration Path for `inkling2` (Zero-Risk, Incremental)
1. **Phase A (now):** `b70-engine` includes `../../shared/*.hpp` directly; `inkling2/src/*` is 100% untouched.
2. **Phase B (after Inkling Mega-Win #60 closes):** `inkling2/src/gguf.hpp`, `formats.hpp`, `bfsplit.hpp`, and `tp_sync_opt.hpp` can delegate scalar/type definitions to `../../shared/` via thin `using` aliases in `namespace ink`, gated by Inkling's existing bit-exact `test_formats` and `test_plain_r24` suites.
3. **Phase C:** Unify `Device` / `DeviceContext` and release both graphs under one shared driver/allocator layer.
