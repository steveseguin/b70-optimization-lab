# Shared Xe2 Runtime Header Layer (`arcane/include/`, formerly `experiments/own-xpu-runtime/shared/`)

Wave-16A split this flat directory into `runtime/`, `loaders/` and `kernels/<family>/`; see `../ARCHITECTURE.md`.
The old flat path survives as per-file symlinks.
For the long-term cross-engine specification, two-tier architecture, and G0–G4 graduation gates governing `kernels/`, see [`docs/intel-xe-kernel-blueprint.md`](https://github.com/steveseguin/b70-optimization-lab/blob/main/docs/intel-xe-kernel-blueprint.md).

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
| `shared/xe2_gemv.hpp` | `core/xe2_gemv.hpp` (`Gemv1R` `R=4`, SLM `R=2`, batched GEMM, embed, argmax, dense `IQ3_S`/`IQ4_XS` XMX DPAS prefill `9–13.4×` / `5.7–10.3×` at `16.54 TFLOP/s`) | `gemv2.hpp` (`Gemv1R`), `xmx_dense.hpp` (exact-split BF16 XMX `joint_matrix` prefill), `xmx_moe.hpp` (fused 3D MoE expert GEMV/GEMM) |
| `shared/xe2_ops.hpp` | `core/xe2_ops.hpp` (norms, RoPE, FP16/Q8_0/SWA/HD512 GQA, SwiGLU/GeGLU, GDN) | `moe_route_opt.hpp` (deterministic top-k MoE router), `wide_attn_prep.hpp` (multi-sequence `B<=32` wide RoPE/KV/GQA) |
| `shared/xe2_xebit4.hpp` | Native Xe2 `XeBit4` (`G16`, HadAutoNoPerm) FWHT + ESIMD decode + FP16/INT8 XMX prefill | Shared `128-GRF` `0 B`-spill ESIMD/XMX patterns |
| `shared/xe2_fa2_esimd.hpp` | ESIMD XMX FlashAttention-2 (`HD=256`, FP16 & Q8_0 KV, `128-GRF` `0 B` spill) | Shared long-prefill FA2 primitive |
| `shared/xe2_gdn_xmx.hpp` | Chunkwise WY XMX DPAS Gated DeltaNet prefill (`F16X3`, `2.18–2.78×` speedup) | Shared GDN prefill primitive |
| `src/models/xe2_gdn_fused.hpp` + `test_gdn_fused_gpu.cpp` | Single-launch bit-exact (`0 ULP`) fused Gated DeltaNet decode/verify/DDTree/wide step (`M=1..16`, `128-GRF`, `SG16`, `0 B` spill, `global_and_local` arrival barriers, `494/494` GPU gate cases `0` ULP, TP=4 `1.44–1.48×`, `-30` launches/step) | Accelerates ALL 4 Qwen4 variants (`XeBit4`, `UD-Q4_K_XL`, `GSQ-RCO-IQ3_S`, `Full BF16`) across `1×`/`2×`/`4×` (`B70_GDN_FUSED=1` default) |
| `src/models/xe2_qsa_decode.hpp` + `test_qsa_decode_gpu.cpp` | Tiled QSA decode/verify attention + parallel 8-bit radix top-512 selector (`70` kernels `128-GRF`/`SG16`/`0 B` spill, `B70_QSA_FAST=1` default, `1,320/1,320` top-k + `2,208/2,208` attn `0-ULP` GPU gate incl. `2,754` DDTree serial-oracle rows) | **`5.3–6.1×` faster QSA attention** (`1.43 -> 0.27 ms` 2K, `1.56 -> 0.27 ms` 8K, `13.9×` 131K top-512), lifting `1×`/`2×`/`4×` Qwen4 2K–8K decode `+5.4%` to `+24%` bit-exact |
| `shared/xe2_gguf_moe_fast.hpp` | Single-launch `M=1..8` ESIMD `Q5_K`/`Q6_K` `moe_down_reduce` (`FF=256/512`, `#135 K1` 8-lane parallel epilogue `+40–50%` cold DRAM, `2×` GGUF `292.3 tok/s`) & small-M `Q6_K` GEMV/GEMM | Shared `Q5_K`/`Q6_K` decode rocket (`128-GRF` `0 B` spill) |
| `shared/tp_p2p_hc_fused.hpp` | Fused direct GPU P2P reduce + HC post-combine (+ grouped RMSNorm), `0-ULP` | Shared TP=2/3/4 P2P epilogue fusion (`128-GRF` `0 B` spill) |
| `shared/xe2_df2_attn.hpp` | Parameterized fast DFlash-2 block attention (`G=8` Qwen4 & `G=4` Inkling, `128-GRF` `0 B` spill) | Directly replaces `dflash2_fast.hpp` / `df2_attn_short1c.hpp` in unified `inkling2_graph.hpp` |
| `shared/xe2_iquant_gguf.hpp` | Canonical GGML I-quant GPU kernels (`IQ1_M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_XS` dense + MoE + all 6 routed-MoE I-quant XMX DPAS prefill kernels `5.5–16.3×` & fast `IQ3_S M=1` down, `128-GRF` `0 B` spill) | Unlocks `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`16.77 GiB`, live `build/arcane` P2048 **`2,450.0 tok/s`** [`5.73×` vs W8O], `163.6 tok/s` lossless) & `Inkling-2-Mini-GSQ-RCO` |
| `shared/xe2_nvfp4.hpp` | Clean-room shared NVFP4 dense + MoE (`SiTU`/`SwiGLU`/`GeGLU`, `COMPACT` lossless scales, fused `M=1` down, `DYNAMIC_TILE` 1/2/4/8 for wide `W=9..32`, `128-GRF` `0 B` spill, `0-ULP` vs Win #62) | Inkling-2-Mini `M2a` + `M6b` (`1.51–2.49×` faster prefill, `0.94–0.96×` decode, `W=32` `582 tok/s` live) & future NVFP4 models (`LFM3`, `Q1`) |
| `src/models/xe2_swa_relpe.hpp` | Clean-room shared shortconv + QKV/O clips + `tau` + `rel_pe` + sinks + gated SWA/full flash attention + Wide `B <= 32` / Ring9 multi-sequence attention/conv/cache-copy (`110/110` kernels `0 B` spill, `0-ULP` vs Win #62) | Inkling-2-Mini `M2b` + `M6` Wide (`5–29%` faster decode, up to `3×` faster prefill, `W=1..32` + Ring9 bit-exact vs Win #62) & future conv/SWA models |
| `shared/xe2_depth_mix.hpp` | Clean-room shared depth-residual mix + RMSNorm/pack + loop controllers (`238/238` kernels `0` failing / `0 B` spill, `0-ULP` vs Win #62) | Inkling-2-Mini `M2c` (`12–13%` faster decode, `2.0–2.4×` faster prefill vs Win #62) |
| `src/models/xe2_inkling_ops.hpp` | Clean-room Inkling-2 dense projections (XMX exact-split prefill, one-pass `W=9..32` compact projections, fast decode), Q6_K head + NaN-safe softcap/argmax, NaN-safe sigmoid-bias router, `p20..23` tail experts (`TailCheck`), & exact TP2/TP4 `SplitGate`/`SplitDown` (`0 B` spill, `0-ULP` vs Win #62) | Powers native `b70-engine/src/models/inkling2_graph.hpp` & `inkling2_wide.hpp` (now DEFAULT in `build/arcane`!) |
| `shared/tp_p2p_ink.hpp` + `tp_p2p_ink_host.hpp` | Direct GPU P2P (`zeMemOpenIpcHandle`, bounded process-owned `ExchangePool`, ordered TP=2/4 peer self-test, abort-safe fence->rendezvous->consumer exchange) + balanced expert placement + `12Q/4KV` (TP=2) / `6Q/2KV` (TP=4) attention-head split (`9.40/9.21 GiB/card` TP=2, `5.27/4.99 GiB/card` TP=4, `0-ULP` bit-exact) | Powers live `build/arcane` Inkling-2 TP=2 (`125.5–127.3` plain / `241.5` DF2) & TP=4 (`115.0` plain / `267.0` DF2) |
| `shared/tokenizer.hpp` + `tokenizer_unicode_classes.hpp` | Unified GGUF BPE/SPM tokenizer + official Qwen4 & Inkling-2 GPT-4o pre-tokenizer (`30K` split strings + `4,000` random texts 100% vs `llama.cpp`) & Inkling-2 chat template (`gen_tokenizer_unicode_classes.py`) | Powers native `--prompt`, `--chat`, and `--serve` `E`/`D` across Qwen4, Inkling-2, Gemma4, Llama, Qwen3.5 |

## True Unification Roadmap (`inkling2/` Retirement — `M0–M9` COMPLETE!)
See `notes/2026-12-06-inkling2-unification-plan.md` (`M0–M9`): **ALL milestones `M0–M9` are DONE & LIVE in `build/arcane`!** `inkling2_single_tu.cpp`, `inkling2_wide_tu.cpp`, `inkling2_backend.hpp`, and `B70_NO_INKLING` have been **deleted** in `M9`, slashing `build/arcane` from **`354 MiB -> 91 MiB` (`3.9×` smaller)** and AOT build time from **`~20 min -> 5m 20s`** with **`0` C++ source warnings, `0` register spills across the entire binary, `100%` bit-exact parity, and `TOTAL_NEW_GPU_FAULTS=0`**! Next (**Wave-8Z**): dedicated post-`M9` Arcane directory & multi-TU reorganization (`kernels/`, `models/`, `runtime/`, `serve/`, `tests/` + 3–4 parallel TUs -> `~1.5–2 min` incremental builds).
