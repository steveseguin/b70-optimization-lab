# Wave-8L B: XMX chunkwise Gated DeltaNet prefill (S = 128), 2026-12-06

**Outcome.** `shared/xe2_gdn_xmx.hpp` (new, standalone) runs the 30 GDN prefill layers of a 2048-token prompt
(H_v = 32) in **12.73 ms on one B70**. The production ESIMD kernel takes 27.74 ms and the SLM kernel 36.84 ms, so this
is **2.18x / 2.89x faster** and equally accurate. The ≤ 7 ms target was **not** reached. Measured floors (below) show
the current two-kernel design cannot go under about 8.5 ms, and a single fused kernel would need near-perfect overlap
of memory, matrix and ALU work to reach 7 ms.

Not wired into the engine: `qwen4_graph.hpp`, `inkling2/` and `scripts/build.sh` were left alone, as the brief
required. All runs used card 5 (`ZE_AFFINITY_MASK=5`).

## Benchmarking the integrated Qwen4 path (Wave-9C and later)

The standalone bench below and the integrated **non-wide S=128** Qwen4 path use different switches.
On Wave-9C+, `B70_GDN_XMX=0` by itself does **not** disable the new path in `balanced` or `speed`.
Use a fresh worker for each row; the selectors cache their settings on first use.

| FP32 chunk control for eligible plain prefill | Environment |
|---|---|
| Wave-9B | `B70_GDN_CHUNK=1 B70_GDN_XMX=0` |
| Wave-9C+ | `B70_GDN_CHUNK=1 B70_GDN_XMX_PREFILL=0` |

For an FP32 **step** control on Wave-9C+, set both `B70_GDN_CHUNK=0` and `B70_GDN_XMX_PREFILL=0`.
Integrated `B70_GDN_XMX_PREFILL=1` (default) permits XMX only in `balanced`/`speed`; `=2` explicitly
allows it in `lossless` too, subject to dispatch checks. The integrated precision values are `f16x3`
(default), `f16`, and `bf16x3`, not the numeric values used by the standalone bench.
The WY solve changes FP32 rounding. Don't infer cross-build token parity from matching quality labels
or the executed variant from the aggregate `gdn_step` timer. See [#210](https://github.com/steveseguin/b70-optimization-lab/issues/210)
for the dispatch checks and remaining native benchmark gate.

## Standalone entry point (Wave-8L bench)

`b70::try_launch_gdn_xmx_prefill_128(q, Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k[, final_dst])`
returns `false` (launches nothing) when `B70_GDN_XMX=0`, when `M < B70_GDN_XMX_MIN_M` (64), or when a 2D surface
pointer is not 64-byte aligned. It handles any `M >= 64`, including ragged tails (M = 73, 257, 2048 tested), and
non-zero initial state. The update is in place unless `final_dst` is given.

Env switches:
- `B70_GDN_XMX_PREC`: 1 = fp16 hi/lo split (default; not bit-identical to the FP32 reference); 0 = fp16; 2 = bf16; 3 = bf16 split.
- `B70_GDN_XMX_NPAIR`: 0 = auto; 4, 8 or 16.
- `B70_GDN_XMX_SEG`: tokens per segment, default 4096.
- `B70_GDN_XMX_FUSED`: default 0.

Method: chunks of 16 tokens using the WY form (FLA / Yang 2024), in two kernels.
- `GdnXmxChunkPrepKernel` (A) is fully parallel. For each chunk and v-head it computes the FP32 Gram matrices, the
  decays, T = (I+M)^-1, and the P / B_U tiles.
- `GdnXmxSeqKernel` (B) runs one work-group per v-head (NPAIR = 16). It has 32 XMX threads holding the 128x128 state in
  registers and 32 builder threads that prepare chunk c+1's tiles in SLM.
- Products use fp16 hi/lo splitting (3 dpas each) with power-of-two scales.

## Checks (bench `/tmp/bench_w8l_gdn_xmx.cpp`, logs `/tmp/w8l/acc_v6c.log`, `/tmp/w8l/perf_v6c.log`)

- Zero spill: `.ze_info` audit of the AOT bench build (`-O2 -std=c++20 -Wall -Wextra -fp-model=precise
  -ffp-contract=off`, target `intel_gpu_bmg_g31`). Every `GdnXmx*` kernel (prep, sequential and fused; NPAIR 4/8/16;
  all 4 precisions) has spill 0, private 0, scratch 0 and 128 GRF.
  - Sequential kernel SLM: 96,256 B at NPAIR 16 (126,976 B with the split precisions).
  - Unrelated finding: `launch_ple_dilated_conv1d_add_impl<true>` (xe2_ops.hpp, not touched) shows 8 B private.
- Accuracy: 60 configs (M 64/73/256/512/2048 x H_v 32/16/8 x hf 0/2, random non-zero state, g in [-10, -0.001]).
  Worst cases:

| kernel | out max-abs vs SLM | state max-abs vs SLM | out rel-L2 vs FP64 | state rel-L2 vs FP64 |
|---|---|---|---|---|
| SLM FP32 (reference) | 0 | 0 | 1.65e-7 | 1.71e-7 |
| ESIMD FP32 (production) | 2.98e-8 | 1.79e-7 | 1.57e-7 | 1.67e-7 |
| **XMX fp16 split (default)** | **4.47e-8** | **3.58e-7** | **2.50e-7** | **1.41e-7** |
| XMX bf16 split | 1.07e-6 | 1.19e-5 | 4.73e-6 | 4.69e-6 |
| XMX fp16 | 5.79e-5 | 5.71e-4 | 3.11e-4 | 3.07e-4 |
| XMX bf16 | 4.44e-4 | 4.40e-3 | 2.49e-3 | 2.48e-3 |

  Only the default meets < 1e-5 everywhere; single fp16/bf16 are lossy. TF32 was evaluated by probe only: plain TF32
  keeps fp16's 10-bit mantissa (same loss, ~3e-4). A TF32 3-way split costs 2x the fp16 split (TF32 dpas runs at half
  the rate), and its fp32 tiles do not fit SLM at NPAIR 16. Not built end to end.
- 30-layer latency (ms, 30 distinct layer buffers, best of 5):

| M | H_v | SLM | ESIMD | XMX fp16 | **XMX fp16 split** | XMX bf16 split |
|---|---|---|---|---|---|---|
| 256 | 32 | 4.56 | 3.44 | 1.52 | **1.80** | 1.73 |
| 512 | 32 | 8.87 | 6.64 | 2.76 | **3.21** | 3.12 |
| 1024 | 32 | 17.60 | 13.31 | 5.43 | **6.21** | 6.08 |
| 2048 | 32 | 36.84 | 27.74 | 11.33 | **12.73** | 12.43 |
| 2048 | 16 | 24.68 | 16.17 | 5.95 | **7.43** | 7.08 |
| 2048 | 8 | 19.75 | 14.40 | 3.90 | **5.18** | 5.13 |

## Why not 7 ms: floors and where B's time goes

- DRAM with random data: copy 560 GB/s, read 552-604 GB/s. Zero or untouched buffers compress and read about 2x faster,
  so an earlier 1154 GB/s figure was wrong.
- Unavoidable fp32 traffic at P2048, H_v = 32 (Q, K, V, out, state) is about 105 MB per layer, a floor of 5.2-5.7 ms
  for 30 layers.
- The two-kernel design re-reads K and Q in B and writes and reads per-chunk records, about 157 MB per layer.
  That floor is about 8.5 ms (A about 2.3, B about 6.2).
- fp16-split matrix floor: 3 big 128x128x16 products per chunk at 3 dpas each comes to 1,248 dpas per chunk per core.
  At the measured 0.87-1.04 G dpas/s per core, that is 4.6-5.5 ms.
- Split at P2048, H_v = 32: A 2.77 ms, B 10.20 ms.
- B with stages removed (`/tmp/w8l/abl10_drv.cpp`):

  | variant | ms |
  |---|---|
  | full | 10.24 |
  | barriers only | 0.63 |
  | barriers + streaming reads only | 4.43 |
  | without matrix work | 6.59 |
  | without builders | 7.61 |
  | compute with no DRAM reads (builders read one cached chunk, no prefetch) | 7.57 |
  | without the W/U ALU sums | 9.88 |
  | no prefetch | 10.20 |

  Memory, builder and matrix costs add up instead of overlapping, and prefetch at distance 2 has no effect.
- Using a third of the dpas (plain fp16) only takes B to 9.0 ms, so B is not dpas-bound.
- SLM measured about 500 GB/s per core (512 B block loads), about one 512 B load per dpas. Busy, but not the sole limit.
- Fused one-kernel version (`GdnXmxFusedKernel`, `B70_GDN_XMX_FUSED=1`): 15.0 ms at H_v = 32 (12.8 / 11.5 at
  16 / 8). Its in-kernel prep (Gram, M/P rows, T solve) sets a per-chunk critical path of about 8,000 clocks whatever
  the head count. Kept opt-in only.

## Card 5 fault, 2026-12-06 15:16 (own software, fixed path)

An ablation build of the fused kernel, with the Gram call removed, hung card 5. The kernel log showed "Timedout job …
in abl8", a CCS engine reset, and a devcoredump. The evidence is in `notes/evidence-2026-12-06-w8l-card5-timeout/`
(devcoredump copied before anything cleared it, plus kernel log).

The health probe passed and the log stayed clean afterwards. The same build hung again on each retry (more CCS engine
resets at 15:20, 15:23, 15:24 and 15:28, all from these test runs).

Per-thread progress marks written to host memory showed where it stops. All 16 Q/V helper threads stall inside loop
iteration -3, before any data-dependent work, while the other 48 threads wait at the next barrier. Zero-filling the
skipped data does not help. Adding a few more uncached stores in that loop makes the hang vanish. So this is a
code-generation or hardware hazard tied to instruction placement, not a logic error.

One copy-engine page fault at 15:24:55 came from my own test driver. It uploaded a 2 MiB state from a 1 MiB host
array when M = 64. The driver is fixed.

Shipped instantiations of every kernel ran clean through all accuracy and timing runs. The fused path is off by
default because of this and because it is slower.

## Next levers (in order)

1. Make B overlap memory with compute. Compute alone is 7.57 ms and streaming alone 4.43 ms, while the full kernel takes
   10.2 ms. Options: deeper staging (load chunk c+2..c+3 into SLM or registers instead of L1 prefetch); desynchronise
   builders from XMX threads with split / named barriers; or two independent work-groups per core (needs ≤ 32 threads
   and ≤ 64 KB SLM each).
2. Replace the ALU-built W tile: v_new^T = (V^T - X^T) * B_U with X^T = S * (gamma.K)^T computed on XMX. Builders then
   only scale and split K; T^T leaves the record. Worth about 0.36 ms of B (the "no W/U sums" ablation) plus 4.7 MB per
   layer less record traffic.
3. Only a fused kernel can beat the two-kernel design's 8.5 ms floor. Its prep critical path has to drop from about
   8,000 to about 4,000 clocks per chunk first (split the T solve across threads; batch the Gram loads).
