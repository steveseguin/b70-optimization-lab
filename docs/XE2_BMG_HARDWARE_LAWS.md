# Intel Arc Pro B70 (Xe2 BMG G31) — Hardware & IGC Compiler Laws (Living Reference)

Read this file BEFORE designing, editing, or auditing any SYCL/ESIMD/XMX kernel in **Arcane** (`b70_engine`). Every rule below was empirically proven on our 6× Intel Arc Pro B70 (`intel_gpu_bmg_g31`, 32 GiB/card, EPYC 9015, 15 GiB host RAM).

## 1. Silicon Ceilings (Measured on Live B70 Hardware)
- **Effective DRAM bandwidth (read-heavy decode):** `~550–590 GB/s` per card (measured on `lm_head` & `hc_combine`).
- **L2 cache:** `24 MiB` per card.
- **FP16 XMX peak (`xmx::dpas<8,8>` / `joint_matrix`):** `~160–200 TFLOP/s` theoretical; proven `76 TFLOP/s` on dense `XeBit4` (`EsimdXeBit4XmxKernel<4,4,2,128,true>`, `0 B` spill) and `120–145 TFLOP/s` on `Q8_0_P` / `BF16` ESIMD XMX.
- **SLM occupancy cliff (PROVEN on Card 4):** Keep SLM `<= 32 KiB/WG` (4 resident WGs = 32 SGs/Xe-core at 256-GRF, 64 SGs/Xe-core at 128-GRF). Crossing `38.5–85 KiB` SLM drops occupancy and slows kernels by `4×` (`13.36 ms → 52–58 ms`).
- **128-GRF vs 256-GRF latency hiding:** On memory/latency-bound XMX kernels (e.g. grouped MoE), `grf_size<128>` (64 threads/Xe-core) achieves `~2×` the effective bandwidth of `grf_size<256>` (32 threads/Xe-core). Never jump to `256-GRF` unless `128-GRF` actually spills OR arithmetic intensity is very high.

## 2. Intel oneAPI 2026.1 / IGC Compiler Traps (DO NOT REPEAT!)
1. **ESIMD `SYCL_ESIMD_KERNEL` ignores `sycl::ext::intel::experimental::grf_size<256>`!** It STILL compiles at `grf_count: 128` (`8,192 B` registers/thread) and spills if live state exceeds 128 GRFs.
   - **Rule:** Design EVERY ESIMD kernel to fit cleanly inside **128 GRFs** (`0 B` spill). When iterating `M=5..8`, keep the weight row in registers (`5–8 GRFs`) and scope per-row `simd<float, 32/64>` accumulators so only 1–2 rows' vector accumulators are live at a time (`~25 GRFs` total!), and use `#pragma nounroll` on outer stream loops (`s = 0..3`).
   - **Audit rule:** ESIMD spills print `Spill memory used = N bytes` during `ocloc` AOT compile (and do NOT always appear under `spill_mem_size:` in `.ze_info`!). ALWAYS check BOTH `ocloc` stderr for `Spill memory used|spilled around` AND `.ze_info` for `spill_mem_size`/`private_mem_size`/`private_size`/`scratch_size`!
2. **Never wrap `sycl::ext::oneapi::experimental::matrix::joint_matrix` inside a `struct`!** IGC rejects it with `__spirv_AccessChain call 1st argument must be pointer to target extension type`. Always declare `MatA`/`MatB`/`MatC` as direct local variables with `if constexpr` accessor lambdas.
3. **Never runtime-index local register arrays (`float acc[8]` with runtime `m`)** in SYCL/ESIMD kernels — IGC promotes them to `__private` memory (thousands of bytes of scratch!). Always use compile-time `M_CONST` / `integral_constant` indexing or `simd<float, 8>`.
4. **Never put work-group `barrier()` inside a GEMM `K`-loop!** Even with `2–4 KiB` SLM, `64–256` barriers per WG slowed grouped MoE from `1.40 ms → 2.22 ms` (`-37%`). Only use SLM barriers in epilogues (e.g. SG-split fused SwiGLU = 2 barriers per M8 tile -> `+8.4%` win).
5. **Grid swizzling `(n_grp, tile_id)` on grouped MoE hurts L2 sharing** (`1.35 ms → 1.71 ms`). Keep `(tile_id, n_grp)` so concurrent N-groups share the tile's `A` rows in L2.
6. **FP16 Q clamp in XMX sparse attention:** Clamp FP16-cast `Q` before DPAS to avoid FP16 overflow on outlier logits; use `half4` 64-bit loads (`13.36 ms`, `669 GB/s` beat `uint4` `15.33 ms` and `128-GRF` `18.57 ms`).

## 3. Level Zero / Multi-GPU (`TP=2/4`) Laws
1. **NEO IOH `pthread_rwlock_wrlock` cliff on `SYCL_ESIMD_KERNEL` (`TP > 1`):**
   - `WG=8`: `6.46 µs` skew | `WG=16`: `13.15 µs` | `WG=32`: `45.31 µs` | `WG=64`: `157.46 µs` (`24.4×` cliff!).
   - **Rule:** On `TP > 1`, ALL hot decode `SYCL_ESIMD_KERNEL` launches MUST use **`WG <= 8`**!
2. **Host RAM & P2P:** System has **15 GiB host RAM** and NO GPU P2P. Use **ordinary 4096B pageable host RAM only** (`ZERO sycl::malloc_host`, `ZERO mlock`). Keep active models on `/mnt/fast-ai` (Samsung 9100 PRO PCIe 5.0 NVMe, NOT USB `/media/steve/extended-ssd`).

## 4. Fast Iteration Workflow Laws
1. **10-second Card-4 ablation FIRST:** Before asking Kimi to optimize any GPU kernel, Neon runs a 10s standalone ablation on spare Card 4 (`no_A`, `no_W`, `no_unpack`, `no_dpas`) to prove the exact bottleneck.
2. **Dev JIT vs Merge AOT:** Use `scripts/build_dev.sh` (`-fsycl-targets=spir64 -DB70_NO_INKLING`, `~15–25s` compile + persistent JIT cache) during active iteration; run full `scripts/build.sh` (`intel_gpu_bmg_g31` AOT + `.ze_info`/spill check + `0` warnings) as the pre-commit merge gate.
3. **Hard invariants (NEVER relax):** `0` C++ warnings (`-Wall -Wextra`), `0 B` spill/private/scratch on all `b70::*` & `b70::qdf2::*`, `0`-line diff on `experiments/own-xpu-runtime/inkling2/`, `100%` bit-exact deterministic greedy parity (`MTP=0 == MTP/Adapt5 == DFlash-2`), `ZERO_GPU_FAULTS`.
