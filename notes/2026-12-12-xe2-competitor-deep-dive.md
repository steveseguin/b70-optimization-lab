# Xe2 and Arc Pro B70 kernel deep dive · 2026-12-12

**Start with Qwen4 score storage for long context, the BF16 router for cold prefill and the scheduler’s chunk size for mixed traffic.**
The [December 11 radar](2026-12-11-competitor-and-community-kernel-radar.md) left three important questions open.
Arcane already selects 512 blocks in one launch, shards eligible HC work by row, and prioritizes short prompts.
The remaining work is concentrated in a long-context fallback, intermediate writes and the duration of one scheduler tick.

## Ranked engineering matrix

**Adopt** means screen this specific idea in Arcane. **Already-Beaten** means the named work is already eliminated
or the cited resource budget is matched or smaller on the stated path. **Skip** excludes that implementation
from the lossless queue. Rank orders engineering work. No head-to-head speed win is claimed.

| Rank | Decision | Scope and first deciding observation |
| ---: | --- | --- |
| 1 | Adopt | [Tile QSA scores](#sparse-attention) and split the long-row selector. At 1,048,576 context the TP1 default score allocation alone is 1,024 MiB + 4 KiB. A 128-row allocation needs about 128 MiB. Count extra launches and compare ordered IDs. |
| 2 | Adopt | [Router v2](#router-and-experts) for the 256×2048 BF16 path. Keep four K partials inside the producer to remove one launch and 8,192 logical bytes per row. Reject on any router-logit bit change. |
| 3 | Adopt | [Bounded prefill slices](#scheduling-and-mtp). Use remaining work and waiting time. Require lower short-request p95 time to first token without worse decoder p99 gaps or starvation. |
| 4 | Adopt | [Last-row HC gather](#hyper-connections) on eligible TP2 flat prefill with MTP off. Count final residual bytes on the wire. Keep full gather for shifted hidden-state consumers. |
| 5 | Adopt | [DFlash-2 settle](#draft-and-verify). Delay the wide commit wait to the first dependency, then isolate selector transfers. Count waits and check rejected-slot state. |
| 6 | Adopt | [PLE lookahead and differential tests](#ple-and-storage). Stage the next known prompt chunk. Require a smaller exposed layer-1 stall and identical gathered bytes. |
| 7 | Adopt | [KV admission and miss attribution](#kv-capacity-and-reuse). Predict the worst rank’s mapped high-water mark and distinguish a temporary wait from an impossible fit. |
| 8 | Adopt | [Repeated turns](#kv-capacity-and-reuse). Pick donors before copying, share immutable host blocks and resolve one explicit hint. Measure copied bytes, unique bytes and peak RSS independently. |
| 9 | Adopt | [GDN front only](#gated-deltanet). Roll four taps across rows. Compare convolution, recurrent state and outputs before timing. |
| 10 | Adopt | [Command-list replay](#submission-and-phase-identity) where a trace shows submit gaps. Separate recording cost from per-step savings. |
| 11 | Already-Beaten | One-launch top-512 through 32,768 pooled blocks, compact TP exchange, draft index reuse, small-M GDN fusion, zero-SLM norm, vectorized grouped reduction, TP HC fusion and eligible HC row sharding. Keep the existing paths. |
| 12 | Already-Beaten | Ragged MTP batching, DF2 shortlist and rank-local top-16, current-chunk PLE overlap, parallel snapshot ranks, stable virtual KV addresses and Gemma KV-owner pruning. Test only the deltas above. |
| 13 | Skip | Direct WY substitution, lower-precision KV or wires, pinned host slabs, generic spin replacement, unconditional 8K chunks and committing rejected state. Each changes an arithmetic, memory or state contract. |

## Evidence and method

Reviewed December 12 UTC, December 11 Toronto time. Outside measurements remain `community-reported`.
Local evidence consists of source inspection, offline compilation and arithmetic. No outside runtime, model,
benchmark or GPU kernel ran. No external recipe was imported or promoted.

| Snapshot | What the revision establishes |
| --- | --- |
| [SergiioB/xe-serve main](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/version.hpp) | `7673686f5c` identifies v0.14.1 and the v0.14.0 pack. Compared [v0.9.0](https://github.com/SergiioB/xe-serve/releases/tag/v0.9.0) `5814df85da`, [Danmoreng’s RFC #25](https://github.com/SergiioB/xe-serve/issues/25) and [PR #53](https://github.com/SergiioB/xe-serve/pull/53) from `9baf1d27b7` to `f2f0e209c7`. |
| [ashhart/TensorFold main](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/build/xpu.zig#L18-L54) | `a834609124` contains the merges for tolewis #6769, #7348–7353 and #7480–7485. The [runner defaults](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/native/xpu_flashnext.zig#L136-L164) leave fast control, host cache, async transfers, DF2 options, spin, chunk WY and SP HC off. [Fast prefill](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_prefill.zig#L120-L156) has a separate switch. |
| [tolewis/TensorFold main](https://github.com/tolewis/TensorFold/blob/cc4d03a2feac8f7720fa2b0182061b5b8d4d2cb2/zig/kernels/xpu/flashnext/fn_hc_prefill.cl#L337-L384) | `cc4d03a2fe` has an eight-row HC writeback loop, WG256, alternating `2×4×16` FP32 reductions (512 B). Its [older four-launch selector](https://github.com/tolewis/TensorFold/blob/cc4d03a2feac8f7720fa2b0182061b5b8d4d2cb2/zig/kernels/xpu/flashnext/fn_ctrl_fast.cl#L603) coexists with [a single-launch version](https://github.com/tolewis/TensorFold/blob/cc4d03a2feac8f7720fa2b0182061b5b8d4d2cb2/zig/kernels/xpu/flashnext/fn_attn_prefill.cl#L532-L575). Use the upstream call sites below for merged behavior. |
| [supernovae/TensorFold main](https://github.com/supernovae/TensorFold/tree/6bc82acac41737e7159f2b597b562d12bf437291) | `6bc82acac4` predates the Flash Next directory. Inspected the actual [#6432 exchange](https://github.com/ashhart/TensorFold/blob/597a1a107d83d04374326a32e207b30d7d1ccc67/zig/src/families/flashnext/xpu_qsa_exchange.zig) and [#6433 dispatch](https://github.com/ashhart/TensorFold/blob/b2fae60b9f6302b373c35c5313d963e89b983fbe/zig/src/families/flashnext/xpu_ops.zig#L143-L155) heads. Both merged. |
| [vLLM XPU](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/ops/qsa.py#L658-L698) and [lxe](https://github.com/lxe/inference-optimization/tree/eae24f705385ac425f33048988bb196db53dc083) | `8498899ac1` and `eae24f7053`. The latter is a CC0 index with 824 Markdown files under `techniques/`. Credit belongs to the linked implementations. |

Arcane comparisons refer to files on disk. The local main ref read `1cc2fd4214`. SHA-256 prefixes for the
[Qwen4 graph](../arcane/src/models/qwen4_graph.hpp), [DF2](../arcane/src/models/qwen4_dflash2.hpp), [Gemma graph](../arcane/src/models/gemma4_graph.hpp) and
[scheduler](../arcane/serve/universal_server.py) were `0c7737a5de83`, `0c0be363f80c`, `942f2e107034` and `3f8a0c83ab0c`.
Qwen4 examples use [35B geometry](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_shape.zig#L45-L47), hidden width 2,048, four hyper-connection (HC)
streams, 256 routed experts, eight picks and 32 value heads before sharding. `M` denotes actual rows, `TP` rank count,
`WG` work-items per workgroup and `SG` subgroup width. Explicit SIMD (ESIMD) items each execute vector code.

### Compiler evidence

I compiled isolated OpenCL translation units with system `ocloc 26.22.38646.7` for `bmg-g31` and read ELF
`.ze_info` execution environments. Reproduce in disposable storage with
`ocloc compile -file FILE -device bmg-g31 -options "FLAGS" -output_no_suffix -output NAME`.
Inspect `.text.*` sizes with `readelf -SW` and the kernel records preceding `kernels_misc_info`.

- [TensorFold flags](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/build/xpu.zig#L18-L54) use CL3.0 and `-cl-intel-128-GRF-per-thread` for
  `flashnext.cl`, `fn_ctrl_fast.cl` and `fn_gdn_exact.cl` with `-DFN_SHAPE_35`. Include the Flash Next directory.
  Also examined the FP8 base with `-DFN_QWEN4_FP8`. `fn_dflash2.cl` uses 128 GRF with `-cl-mad-enable`.
  `fn_prefill_fast.cl` (35B define), `fn_gdn_chunk.cl` and `tp.cl` use 256 GRF.
- [xe-serve flags](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/kernels/build_all.sh#L105-L155) use CL3.0 with `-cl-fp32-correctly-rounded-divide-sqrt` for
  `qwen4_ops.cl`, both default and forced 256 GRF. `qwen4_moe_kernels.cl` decode uses `-cl-mad-enable`.
  [Module selection](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_model.cpp#L1188-L1287) matters when both images contain the same symbol.
- Arcane values combine header allocations with a read-only cross-check of the **existing** `arcane/build/b70_engine`,
  SHA-256 `2b3ff128ee683eced47b6471dbee7b21846d1db628f045e1cb5def593a53070f`. Its build provenance was not
  re-established. [Build flags](../arcane/scripts/build.sh#L87-L94) include `-fp-model=precise -ffp-contract=off`
  and precise offload divide/sqrt. [Explicit FMA](../arcane/include/loaders/gguf.hpp#L227) and DPAS retain
  their own rounding. Preserve operand splits, sum order, conversion points and nonlinear functions.

GRF is the register mode per hardware thread. The sampled SIMD16 images report eight EU threads in 128 mode,
four in 256 mode. Neither field gives peak live registers or measured occupancy. SLM below is bytes per WG.
OpenCL numbers are emitted static `slm_size` unless identified as source counts. Zero means no local array and no
static SLM field. SYCL accessors are additional dynamic requests. Arcane’s `QsaTopkKernel` reports 4,096 static
bytes **plus** 520 or 2,056 requested dynamically. A metadata barrier count describes hardware resources.
Count loop synchronizations from source.

Keep full FP16/BF16 KV and [ordinary 4 KiB-aligned pageable host memory](../arcane/include/runtime/platform.hpp#L53)
throughout. A driver can stage a pageable transfer synchronously. Measure overlap on the timeline.


## Sparse attention

At visible length `L`, `B=floor(L/4)` complete groups compete for 512 positions. The first sparse row is
**L=2,052**. Attend the selected groups and the remaining `L mod 4` tokens. For four index heads the score is
`sum_h max(0, dot(q_h,k_pool)) / sqrt(128)`. Matching the set is insufficient. Reordering keys changes the
FP32 online softmax. [Arcane’s row plan](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L51-L115) gives sparse rows 16 chains and dense rows up to 32.
Mixed verify rows can straddle the transition. Tree visibility follows each row’s logical depth.

| Selection path | Launch and memory budget | Ordering contract |
| --- | --- | --- |
| [Arcane fast](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L1096-L1291) | One launch, one WG/row, SG16, GRF128. WG256 with 4/8/16/32 keys per lane through 8,192 blocks, WG1024 with 16/32 through 32,768. Eight nibble passes over registers. Four packed 64-bit histogram words per SG plus two 32-bit state words in local memory. | Key is `v > 0 ? bits(v) : 0`. Lowest block ID wins ties. One packed greater/equal scan emits the entire set in ascending ID order. |
| [Arcane fallback](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L6052-L6149) | One WG256 per row, 72 B dynamic SLM. Eight full histogram traversals with local atomics, then a count and an emit traversal. At 262,144 scores that is 10 MiB of source-level score reads/row before caching. | Retains ascending order. The 32,769th **complete** block triggers fallback. |
| [tolewis #7350](https://github.com/ashhart/TensorFold/pull/7350) · [kernel](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_ctrl_fast.cl#L199-L590) | Under `XPU_CTRL_FAST`, four launches become one WG256/row at GRF128. Three 2,048-word arrays plus 39 words give 24,732 B declared, 24,736 B emitted. Adjacent lanes coalesce histogram atomics. Refine in SLM if ≤2,048 candidates, else rescan. | Float flip for signed keys. Emit strictly greater blocks ascending, **then** equal blocks ascending, expanded into token IDs. An early tie at ID 0 and a larger score at ID 1 give opposite traversal orders. |
| [xe-serve current](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/kernels/qwen4_ops.cl#L1037-L1518) | WG256 SG16 GRF128. `hist/collect/select` use 8,192 / 8,288 / 24,864 B. One launch for short rows or three for split rows. Whole rows up to 4,096 keys repurpose both halves of candidate storage. | Clamp sign-bit words to zero, refine 11+10+10 bits, stable scan in group order. More than 2,048 ties can stream through emission. Positive NaN payloads still differ from Arcane’s comparison. |

[Danmoreng’s #53 selector](https://github.com/SergiioB/xe-serve/blob/f2f0e209c7a3942dac149c011fc61e830701be2e/kernels/qwen4_ops.cl#L774-L829)
used a coarse 11-bit pass, candidate collection and a bitonic finish. The [later split implementation](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/CHANGELOG.md#L184)
reports about 45 → 20.7 µs per QSA layer at 128K decode and 278.8 → 24.9 µs for a 1M **microbenchmark**.
These refer to different workloads. [Current dispatch](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_qsa_topk.hpp#L11-L35) keeps one launch for
stride ≤4,096, fewer than 16 rows at stride ≤8,192, or more than 512 rows. Otherwise
`slices=clamp(floor(128/M),1,32)`. Two 512×2,048 word stores cost 8 MiB plus 2 KiB of counts.
Interleaving queues must each own or fence the histogram that select clears.

**First screen.** Keep Arcane’s fast path. For larger rows, test ordered slice histograms with a separate
full-row tie fallback. A 16-bit packed counter cannot represent 262,144 equal keys. Use 32-bit counts and
Arcane’s key transform. Compare every emitted ID on all-zero, alternating, signed-zero, nonfinite diagnostic,
one-ULP and equal-cut rows at 511/512/513, 4,096, 8,192 and 32,768±1 groups, including all four tails.
Compare subsequent attention outputs against [the existing GPU test](../arcane/tests/test_qsa_decode_gpu.cpp).

**Separate allocation from scan speed.** [Arcane allocates](../arcane/src/models/qwen4_graph.hpp#L4295-L4324) `4 × prefill_mb_cap × max_blocks`
bytes per rank even though [execution](../arcane/src/models/qwen4_graph.hpp#L6630-L6696) uses the visible stride and only the owned rows.
At 1M tokens `max_blocks=262145` and [TP1 defaults to 1,024 rows](../arcane/src/models/qwen4_graph.hpp#L5695-L5733).
[xe-serve’s allocation](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_idx_rows.hpp) reserves the lesser of all rows and the larger of
128 rows or 12 MiB. Its prefill row floors are 128/64/32 as stride passes 24,576 and 49,152.
The row floors can exceed the 12 MiB target. At 1M, 32 active rows already cost 32 MiB. Screen 128-row tiles first.
A full 1,024-row score/select pair becomes eight pairs. Offset the query, output and absolute position together,
retain all selected IDs, and issue one gather after the tiles. Count launch cost and memory independently.

[xe-serve’s scorer](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/kernels/qwen4_ops.cl#L4140-L4266) uses BF16 DPAS, GRF256 WG128, 16 queries × 64 groups
or ×256 for `nb4`, zero SLM. [Arcane’s scorer](../arcane/include/kernels/attention/xe2_qsa_score_fast.hpp#L157-L221)
uses FP32 Q and half K with FP32 dots, GRF128 WG256. The four-head fast path stages 2,048 B of Q at
M=1 above 2,048 blocks, or 4,096/8,192 B of K for M=2–8/larger. Tile storage first. Substituting the
BF16 dot could change the winner at the cutoff.

**Transport.** [supernovae #6432](https://github.com/ashhart/TensorFold/pull/6432) applies to [FP8 TP4, ≥256 rows and ≥8,192 preceding tokens](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_qsa.zig#L18-L43).
Owner `floor(row/64) mod 4` computes the tile. Each consuming peer pulls `64×(2052+2)×4 = 525,824 B`
including counts and flags. [Arcane](../arcane/src/models/qwen4_graph.hpp#L6631-L6735) splits contiguous row ranges, shards the Q projection
outside 3D RoPE and moves 512 int32 group IDs per sparse row, 131,072 B per 64 rows per consuming peer.
The default threshold is 2,048 visible blocks when direct P2P is ready and 6,144 otherwise, with `M≥4×TP`.
Trees and partial-buffer ownership limit this path. Borrow the [ordered receiver check](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_qsa.zig#L128-L145).
Arcane’s [single-slot indexer guard](../arcane/src/models/qwen4_graph.hpp#L3965) also closes the earlier proposal to optimize wide sparse reuse
without first enabling that geometry.

## Router and experts

[tolewis #7484](https://github.com/ashhart/TensorFold/pull/7484) combines three independently testable changes under fast MLX Q4 prefill for M>16.
The [loader](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_prefill.zig#L135-L224) pulls symbols from two images, which explains the different GRF modes.

- **Router.** [`fn_router_dpas_v2`](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_prefill_fast.cl#L549-L592) uses GRF256, WG256, SG16, zero SLM and
  zero WG barriers. A 4×4 subgroup grid covers 128×64. Each subgroup owns 32×16, with four `float8` running
  sums and four current-quarter accumulators per lane. The 257th output is the shared gate, giving
  `5×ceil(M/128)` WGs. Four independent 512-wide K sums combine as `((p0+p1)+p2)+p3`.
  [Top-k](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_moe_head.cl#L4-L71) remains separate, WG128, 64 B SLM, lowest-ID ties and BF16 weight rounding.
- **Arcane control.** [Non-wide BF16, dispatch M≥33](../arcane/src/models/qwen4_graph.hpp#L7979-L8027) reaches [four K splits](../arcane/include/kernels/dpas/xe2_gemv.hpp#L9969-L10015).
  [The producer and reduction](../arcane/include/kernels/dpas/xe2_gemv.hpp#L5268-L5340) split X into two BF16 planes, write four FP32 partials,
  then reduce with WG256 before routing. [Aligned ESIMD](../arcane/include/kernels/dpas/xe2_gemv.hpp#L4427-L4600) uses GRF128 and a 2×2 WG
  covering 32×64. For M=1,024, N=256, collapsing K within that geometry reduces producer groups from 512 to 128
  and avoids `2×4×1024×256×4 = 8 MiB` of logical partial reads/writes. Keep both activation planes,
  the exact quarter order and [Arcane’s route](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L2725-L2807). Check all logits, IDs, weights and shared
  gate at M=32/33/127/128/129/1024. Stop if the lost parallelism outweighs the reduction. The optional
  `B70_FUSED_ROUTER` decode/verify branch has a different dispatch contract.
- **Combine.** [`fn_moe_combine_128`](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_moe_head.cl#L475-L510) reads `float2` pairs, masks after the
  row-list sentinel and applies ordered FMAs then the shared contribution. GRF128, WG128, zero SLM, eight
  groups per 2,048-wide row. [Arcane grouped prefill](../arcane/include/kernels/dpas/xe2_gemv.hpp#L13118-L13170) already uses `float4`, WG256,
  two groups/row and ordered valid slots. [Shared down/add](../arcane/src/models/qwen4_graph.hpp#L8276-L8305) can be separate. Compare
  the whole epilogue before assigning any value to vector width.

**A spill claim tested offline.** [#7348](https://github.com/ashhart/TensorFold/pull/7348) changed [shared gate/up](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_moe_head.cl#L393-L455)
from holding both sets of operands to separate gate and up passes. A `2×8×8×16` float array now carries
quarter sums beside the 32×64 BF16 input tile. I compiled both GitHub base and head with the same options.
The `.text.fn_moe_sh_up_dpas` column is section size in bytes, including any padding.

| Variant | GRF / WG | SLM | 35B text | Default 2,560-wide text | Spill evidence |
| --- | --- | ---: | ---: | ---: | --- |
| Base `1629aac579` | 128 / 128 | 4,096 | 26,112 | 26,496 | No spill field or spill/fill buffer reported |
| Head `ca2e31a89c` | 128 / 128 | 12,288 | 28,608 | 28,992 | Same absence |

The SLM increase reproduced. This compiler did not expose the original spill. [Arcane’s shared expert](../arcane/src/models/qwen4_graph.hpp#L7946-L7976)
already dispatches fused and separate projections by layout. Reopen only for a demonstrated spill on the actual
producer. Do not charge a whole-stack throughput gain to this change.

**Race regression.** [#7480](https://github.com/ashhart/TensorFold/pull/7480) adds a [local fence](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_moe_head.cl#L78-L150) between reading
`e_cur` as the base of 32-pair groups and atomically incrementing it for scatter. Three local arrays cost
3,072 B for 256 experts. [Arcane’s plan](../arcane/include/kernels/dpas/xe2_gemv.hpp#L11332-L11460) spends 8,192 B on four 512-entry arrays
and separates immutable offsets from mutable cursors. Keep that separation. Stress one hot expert across
31/32/33 rows, empty local experts and a final partial tile. Compare group coverage and the inverse slot map.

**Scratch lifetime.** [#7349](https://github.com/ashhart/TensorFold/pull/7349) uses [256-byte-aligned offsets](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_arena.zig#L11-L94) and
`max(PLE,GDN,QSA,MoE)` capacity for disjoint phases. The 16-bit pair offset limits chunk rows to
`min(8192, floor(65536/top_k/64)×64)`, hence 8,192 for eight picks and 6,528 for ten.
[Arcane](../arcane/src/models/qwen4_graph.hpp#L4295-L4330) allocates separate arrays but already borrows GDN norm storage. Its flat cap is
2,048. Start with score tiling. Any later overlay must exclude live pipeline partials, DF2 taps, rings,
host-copy bounce buffers and data retained across asynchronous queues.


## Hyper-connections

**Upmix.** The [#7484 upmix](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_dpas.cl#L500-L582) is GRF128 WG256, 32 rows × 64 columns across
four streams. It exchanges sigmoid gates through `4×4×4×128` floats (32,768 B) and one barrier.
Affine Q4 groups accumulate dot×scale and row-sum×bias using explicit FMA. Products round to BF16 before
the ordered four-stream mean. [Arcane’s eligible BF16 path](../arcane/src/models/qwen4_graph.hpp#L6390-L6429) uses [ESIMD upmix](../arcane/include/kernels/dpas/xe2_gemv.hpp#L4862-L5076)
at M≥64 with GRF128, WG 8×2, 64×128 tiles, zero SLM and no WG barrier. It projects high and residual
BF16 components and retains FP32 stream accumulation. Porting the Q4 rounding would change the operation.

**Small TP reductions.** [#7353](https://github.com/ashhart/TensorFold/pull/7353) uses [peer writes, alternating receive slots and epoch flags](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/xpu/tp.zig#L17-L36).
The plain path uses one WG256 for up to 122,880 floats. [Fused HC](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/tp.cl#L215-L289)
uses GRF256, WG256 per row, 96 B emitted SLM, ordered rank addition and BF16 round points before
injection and normalization. [Host eligibility](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_tp_hc_fuse.zig#L9-L26) narrows it to unpaired TP2,
2–48 rows, supported widths and attention reduction. [Arcane’s direct peer reads](../arcane/include/runtime/tp_p2p_hc_fused.hpp#L220-L285)
already fuse combine/norm for TP2/4 at width 2,048, GRF128 WG256 and 64 B dynamic reduction storage.
Keep the [lab’s peer-read versus push control](../docs/release-notes/arcane-v1.6t-p2p-push-receipts.json)
separate from TensorFold’s own tests.

**Prefill.** [#7485](https://github.com/ashhart/TensorFold/pull/7485) enables [sequence-parallel HC](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_tp_sphc.zig#L29-L182)
on eligible TP2 chunks ≥64 without all-row logits or saved prompt streams. After the early PLE work,
split rows ceil/floor. Push FP32 partials to their row owner, write back and normalize locally, then
all-gather BF16 mixed rows. One ordinary exchange pair moves `(4+2)×M×H` logical peer bytes summed across
both directions. [Writeback](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/flashnext.cl#L215-L242) uses GRF128 WG256 and 64 B per stream-row.
DF2 tap means have their own transfer. At exit rank 1 broadcasts just the final wide row.

[Arcane’s eligibility check](../arcane/src/models/qwen4_graph.hpp#L9787-L9802) and [default-on switch](../arcane/src/models/qwen4_graph.hpp#L9941-L9955) require
P2P, M≥64×TP, H=2048 and four streams. Pipeline, wide, snapshots, trees, per-stream mode, native XeBit4 HC
weights and asymmetric XeBit4 shared placement can disqualify the path. [Ownership](../arcane/include/runtime/tp_p2p_hc_fused.hpp#L99-L152) uses
32-row strips with the tail on the last rank. Arcane gathers FP32 `float4` mixed rows and [stages the entire
residual](../arcane/src/models/qwen4_graph.hpp#L9824-L9843) at [trunk exit](../arcane/src/models/qwen4_graph.hpp#L10224). On TP2 the difference between all rows and one
is `32,768×(M−1)` logical remote bytes, plus local staging. Keep FP32. Test M=127/128/129 and a ragged
last tile. Skip the final transfer entirely only when no consumer needs a row.

**Why the earlier no-logits proposal needs a guard.** [Sudhendra Kambhamettu’s SGLang work indexed by lxe](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/prefill-batching/unread-last-layer-skip-breakable-cuda-graph.md)
cuts post-attention work after the final persistent write. Arcane [runs the final FFN](../arcane/src/models/qwen4_graph.hpp#L10120-L10155)
and [already gates the vocabulary head](../arcane/src/models/qwen4_graph.hpp#L10412-L10467). With MTP, block 40 consumes
`(token[p], trunk[p−1])` and saves the final hidden row, even for a no-logits chunk. A universal skip
would corrupt subsequent drafts. First count consumers with MTP off, preserve earlier PLE gathers and all
required taps, then compare every rank’s state after a fresh suffix. Changing M to 1 for a retained row can
itself switch kernels.

## Gated DeltaNet

Write state `H` as key × value, one 128×128 FP32 matrix per value head (65,536 B). With normalized keys
and scaled queries, the mathematical step is

```text
g = exp(−exp(A_log) · softplus(a + dt_bias))       β = sigmoid(b)
P = gH                  δ = β(v − kᵀP)
H = P + kδ              y = qᵀH
```

[tolewis #6769](https://github.com/ashhart/TensorFold/pull/6769) [fuses](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_gdn_exact.cl#L27-L162) four-tap convolution, SiLU, Q/K
normalization, decay, recurrence and gated RMS. [Dispatch](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_ops.zig#L131-L169) uses one launch for
1–16 rows excluding projections. With two value heads per key head, WG512 SG16 GRF128 owns the pair.
Each lane keeps 8×8 state floats. Local arrays need `4×(256+266×2)=3,152 B`, emitted 3,168 B.
It scales Q before the dot, rounds β and the recurrent output to BF16 and rounds again in gated norm.

[Arcane’s ordinary fused chain](../arcane/src/models/qwen4_graph.hpp#L7624-L7677) already covers eligible M=1–15 with ring, replay and tree
variants. [S=128 geometry](../arcane/include/kernels/ssm/xe2_gdn_fused.hpp#L308-L358) uses one WG1024
per value head, SG16 GRF128, 2×8 state floats per lane. [Dynamic storage](../arcane/include/kernels/ssm/xe2_gdn_fused.hpp#L122-L127)
is `4×(914M+256)+4` B including the last-reader flag, 4,684 B at M=1. Grouping both V heads could remove
the shared Q/K arrival counter but quadruples per-lane state. Retain Arcane’s post-dot scaling and FP32 order.

[supernovae #6433](https://github.com/ashhart/TensorFold/pull/6433) keeps scalar recurrence order. [In-place FP8 prefill](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_store.zig#L242-L249)
above 16 rows selects two value rows per SG16 workgroup instead of eight, 64 versus 16 WGs per value head,
GRF128 and zero static SLM. [Arcane’s aligned sequential prefill](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L4287-L4427) uses four ESIMD
WGs/head, 16 vector threads each, 32 state rows per group, T=16 and 18,560 B declared SLM for K/Q/V/g/β.
Count useful state rows and reloads before comparing group counts across execution models.

### Chunked WY and the rounding boundary

[#7483](https://github.com/ashhart/TensorFold/pull/7483) is opt-in at M≥64. For one chunk define `γ_i=∏₀ⁱ g`, `D_ij=∏_{j<t≤i} g_t` for
`j≤i`, diagonal matrices `B=diag(β)`, `G=diag(γ)`, and input state `H₀`. The lower-triangular solve
turns dependent deltas into matrix products.

```text
T = (I + strictLower(B (D ⊙ KKᵀ)))⁻¹
U = T B V                         W = T B G K
Δ = U − W H₀                      Y = G Q H₀ + tril(D ⊙ QKᵀ) Δ
Hout = γ_last H₀ + Kᵀ diag(D_last,:) Δ
```

[Preparation and scan](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_gdn_chunk.cl#L72-L398) use high/low products `hi·hi + hi·lo + lo·hi`,
omitting `lo·lo`. FP contraction off cannot recover that term or undo reassociation.
[Four WG128 launches](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_gdn_chunk.zig#L137-L177) cover the following stages, plus a shift for in-place convolution.

| Stage | Grid | GRF / static SLM |
| --- | --- | --- |
| Rolling front | `ceil(M/16) × ceil((2Nk+Nv)/8)` | 128 / 0 |
| WY prep | `ceil(M/64) × Nv` | 256 / 16,384 B |
| Scan with next-chunk WT/UT prefetch | `4 × Nv`, 32 value columns each | 256 / 24,576 B |
| Gated norm | `ceil(M/32) × Nv`, four rows per subgroup | 128 / 0 |

[WT, UT, QKT and decay records](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_gdn_chunk.zig#L38-L71) cost 32,768 + 32,768 + 16,384 + 512 =
82,432 B per 64 rows per value head. At M=2,048, Nv=32 that is 80.5 MiB. [Arcane Qwen4 itself](../arcane/src/models/qwen4_graph.hpp#L7145-L7214)
can run XMX from M=32 on ordered, aligned, non-ring inputs. Policy 1 excludes Lossless, 2 explicitly forces
the path. Default FP16×3 uses 16-row records, four × 2,304 B per 64 rows/head, 9 MiB for that shape,
borrowed from `d_gdn_norm`. [Sequence kernel](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L303-L340)
uses GRF128 and 4/8/16 pairs for local Nv below 16 / 16–31 / ≥32. That means 40/48/64 ESIMD items,
4/2/1 WGs per head and 76,992/93,376/126,144 B declared split-mode SLM. The existing binary reports
77,824/94,208/126,976 B for the corresponding rounded sizes.

**Skip WY for Lossless.** The contributor reports 5/5 first tokens but only 199/320 matching positions with
the option on. The default-off state hashes cannot qualify the changed arithmetic. [Arcane’s gated norm](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L4673-L4763)
already uses zero SLM, WG256 SG16, one row-head per subgroup. Isolate [the rolling front](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_mixers.cl#L346-L453).
Sixteen outputs require 19 distinct source taps per channel instead of 64 references. Keep [Arcane’s Q/K reduction](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L4867-L4981),
its eight FP32 partials (32 B), SiLU and scale placement. Check 15/16/17, 63/64/65, resets and split prompts.


## Scheduling and MTP

[xe-serve admission](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/main.cpp#L3572-L3607) can bypass a queued head longer than 4,096 tokens for
the first short request while the head is younger than two seconds. [Active scheduling](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/main.cpp#L3754-L3800)
prefers the shortest remaining prompt ≤4,096 when another has >16,384 left. Otherwise it rotates.
The two-second guard applies to admission. It gives no bound on an active decoder’s gap.
[Optional layer slicing](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_layer_slice.hpp#L13-L26) keeps token geometry fixed, finishes whole layers
and flushes BF16 HC. A 512-row stash for four 2,048-wide streams, PLE width 2,048, positions and three
RoPE coordinates costs `512×(2×10240+16)` = 10 MiB + 8 KiB before DF2 taps. Arcane must retain FP32 residuals.

[Arcane admission](../arcane/serve/universal_server.py#L4611-L4638) already favors the shortest eligible job under pressure with at most
seven bypasses. On W/WN, prompts over 256 rows participate every fourth contended tick with a ≤128-row
prompt or every second tick with decode. [The loop](../arcane/serve/universal_server.py#L4716-L4735) can run speculative WM, one
[round-robin WC](../arcane/serve/universal_server.py#L4845-L4871), then ordinary rows. The default WC limit is 64 tokens.
[Qwen4 WC](../arcane/src/models/qwen4_graph.hpp#L10808-L10838) requires wide speculative storage and splits internally at
`min(n_state_slabs,8)`, with a singleton at position zero. K=3 means **17 target passes** inside a fresh
WC64 call, `1+ceil(63/4)`. One wire command can therefore block many scheduling opportunities.

**Test** returning to the scheduler after one or two existing slab-sized passes under contention. Preserve the
singleton and final-logit mask. Replay a 28K cold arrival followed 200 ms later by a short prompt, then add a
continuous decoder, short bursts, cancellation and a long-job deadline. Compare identical arrivals, output caps
and token budgets. Log queue age, wall time per pass, long-job completion and verified throughput. The
[reported 29× example](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/CHANGELOG.md#L483) supplies an arrival pattern only.

### 1207 and the #53 kernels

`1207` denotes [replacement MTP weights](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/CHANGELOG.md#L515). Arcane [recognizes the shard tensors](../arcane/include/loaders/safetensors.hpp#L1228-L1302)
and [exposes a weight override](../arcane/serve/universal_server.py#L5797). Identify the loaded draft head separately from batching policy.

- [xe-serve’s row contract](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_verify_rows.hpp#L15-L70) sets `R=min(max_decode_batch,16)`.
  With C committed rows and D drafting slots the cap is `floor((R−C)/D)` for D>0, further limited by
  requested K, seven, output and context room. [Multi-slot scheduling](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/main.cpp#L3296-L3400) drafts
  per slot then verifies packed rows. At R=16 and all slots primed, C=4 permits K=3, C=8 permits K=1.
  Rows 9–16 use the exact small-row route. Prompt dispatch retains its separate eight-row threshold.
- [Arcane’s layout](../arcane/src/models/qwen4_graph.hpp#L3988-L4012) allows eight speculative slots, MTP K≤3 wide and ≤7 solo.
  [Packed drafting](../arcane/src/models/qwen4_graph.hpp#L10920-L11040) caps each depth by remaining budget, compacts live slots at each depth,
  carries `prev_draft_row`, verifies once and commits per slot. C4 K3 uses three batched draft passes versus
  twelve individual calls. C8 K3 can consume 32 verify rows. Screen an acceptance-based cap only where
  rejected rows dominate. Preserve EOS and slot isolation. [xe-serve deferred commits](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_model.cpp#L3405-L3419)
  fence position storage before reuse. Keep that lifetime rule with pageable buffers.

[Danmoreng #53](https://github.com/SergiioB/xe-serve/pull/53) measured a bundle on XeBit4 with **INT8 KV**, K=3 and 1,536-token chunks.
Its 4,608-token 248.41 → 315.14 tok/s MTP comparison cannot price any one change or the full-precision lane.
The budgets below are for corresponding symbols compiled from current main.

| Mechanism | xe-serve | Arcane disposition |
| --- | --- | --- |
| [Small projection dispatch](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_model.cpp#L3634-L3668) | BF16 DPAS 8×1 or 8×4 for M=1 or 2–4. GRF128, split-16 WG256 uses 1,024/4,096 B SLM, split-4 WG128 uses 512/2,048 B. | [XeBit4](../arcane/include/kernels/quant/xe2_xebit4.hpp#L3577-L3674) already separates FP32 rotated ESIMD GEMV from half-rotated XMX at dispatch M≥8. Preserve serial verify dispatch. BF16 DPAS needs a separate arithmetic qualification. |
| [Folded shared expert](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/kernels/qwen4_moe_kernels.cl) | Gate/up shares rotated inputs and offset correction. WG64 then WG144 for eight routed plus shared, GRF128, 512/1,088 B SLM. | [Arcane](../arcane/src/models/qwen4_graph.hpp#L8149-L8208) fuses gate, activation, optional FWHT and down reduction, with a separate shared path. Count duplicated reads only where shared and routed weights coexist on the rank. Preserve the shared gate and ordered sum. |
| [HC split and recurrent core](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/kernels/qwen4_i8_tiers.cl) | W8A16 HC uses eight ordered partials, fused SiLU in up for M=1 and a separate WG64 reduction for 2–8. [GDN](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/kernels/qwen4_ops.cl) M1 core and M8 step emit 2,688 and 8,768 B at GRF128. | Compare [HC mix](../arcane/src/models/qwen4_graph.hpp#L6390-L6429) and the complete fused GDN chain above. A partial step excludes projections and can exclude norm. Skip W8A16 conversion and INT8 attention in the exact comparison. |

## Draft and verify

[tolewis #6796](https://github.com/ashhart/TensorFold/pull/6796) added DF2. [#7351](https://github.com/ashhart/TensorFold/pull/7351) narrows its projection to
[98,304 leading rows and 320 rows from 248,000](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_df2_shortlist.zig#L10-L62).
A 32-bit rolling mask widens at six misses, or early at four misses comprising at least half the window.
TP2 splits the narrow work 98,304 to 320, so inspect rank skew. [Arcane’s host logic](../arcane/src/models/qwen4_dflash2_host.hpp#L580-L711)
already has these intervals and hysteresis. [Its graph](../arcane/src/models/qwen4_graph.hpp#L4014-L4051) distinguishes TP1 slicing from a mapped
MTP shortlist, checks committed history once and evaluates the prospective anchor separately.

| Per draft row | TensorFold | Arcane |
| --- | --- | --- |
| Head | [Gather path](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_df2_shortlist.zig#L99-L168) assembles 496,640 B of BF16 logits including the local shard. Optional TP top-16 sends 4,096 B hidden per peer and returns 128 B of IDs and scores per peer. | [Wide TP](../arcane/src/models/qwen4_dflash2.hpp#L2600-L2672) already returns 16 eight-byte candidates per rank to the host, waits, merges and sends 128 B back to rank 0. TP1 avoids that merge. |
| Selection | [Two stages](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/kernels/xpu/flashnext/fn_dflash2.cl#L337-L454), 32 then one WG256, GRF128, SLM 32,896 then 128 B. One walk WG per stream uses 96 B emitted, scores successors of the chosen predecessor and rounds at BF16 boundaries. | [Bitonic top-16](../arcane/src/models/qwen4_dflash2.hpp#L957-L1058) uses 32+1 WG256, GRF128, 2,048 B dynamic SLM each. [Wide lattice](../arcane/src/models/qwen4_dflash2.hpp#L1367-L1413) scores 16² pairs at width 256 from Q8_0 codebooks, WG256, 16 KiB dynamic SLM and 1,024 B score D2H, then a host walk per slot. |

[#7352](https://github.com/ashhart/TensorFold/pull/7352) [settles prior rows, checks position and linear paths, then submits proposals](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/native/xpu_lane_async.zig#L7-L46)
in groups of up to 32 streams. Full acceptance copies each GDN state (`65536×Nv` bytes), partial acceptance
[replays saved projections](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_forward.zig#L396-L438). [Alternating event sets](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_df2_async.zig#L10-L64)
are reset on device. Finish once per nonempty group still synchronizes [each rank](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/xpu/tp.zig#L294-L298).
Submission capacity differs from [eight-stream verification](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_engine.zig#L265-L269). Skip its pinned output slab.

[Arcane already batches drafts](../arcane/src/models/qwen4_graph.hpp#L11616-L11672), rotates [wide state slabs](../arcane/src/models/qwen4_graph.hpp#L10688-L10772)
and injects committed taps. It [waits after wide commit](../arcane/src/models/qwen4_graph.hpp#L11008-L11028). First test one completion event
per rank and slot generation. Drain before reading results, recycling input storage, migrating, cancelling,
resetting or freeing the slot. Surface async errors before publishing a reusable snapshot. Separately extend
[solo host selection](../arcane/src/models/qwen4_dflash2.hpp#L2307-L2359) to wide TP. A 256-float gate is also 1,024 B. The potential saving is a
wait, a launch and the candidate return. Reset the predecessor at each local
row zero. Compare every score and selected ID on ties, permuted slots, first/middle/last rejection and full acceptance.

[lxe’s ReAnchor entry](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/reanchor-drafts-from-rejected-rows.md) describes additional proposals
from rejected positions, beyond keeping the corrected anchor. [Arcane MTP](../arcane/src/models/qwen4_graph.hpp#L11345-L11374) already saves
`d_res_hc[k_accept−1]` and resynchronizes accepted block-40 rows. Rejected DF2 taps would need private
branch storage and fresh target verification. Skip unless extra accepted tokens cover those additional forwards.


## PLE and storage

[#7349’s SIMD dequantizer](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_ple.zig) feeds [#7482’s lookahead](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_ple_async.zig#L215-L286).
Above 16 rows a worker fills alternating BF16 slabs. Sequence pointer, position, length and a Wyhash over
history and IDs identify work. Compute IDs against copied history, consume after layer 0, advance actual
history once and submit the next known slice. Two pinned `C×H×2` slabs plus two `C×64×8` ID buffers cost
16 MiB + 2 MiB at C=H=2,048. [Arcane](../arcane/src/models/qwen4_graph.hpp#L10345-L10368) already overlaps this chunk with layer 0
using workers on TP1 or M≥16, with a small io_uring route and [rank-local completion handling](../arcane/src/models/qwen4_graph.hpp#L10169-L10214).
Its pageable FP32 slab costs 16 MiB at that shape. One extra slab doubles that payload.
Only prefetch known text. Confirm exact token/history equality, model and slot generation before use.
Retire every rank’s upload before reuse. Discard pending work on rollback, picture substitution or cancellation.

[xe-serve NVMe fuzzing](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/tests/test_ngram_nvme_cpu.cpp#L80-L147) compares BF16 words from RAM and
NVMe over 65,536 synthetic rows, 4,096 history tokens, 16 heads of width 128 and two sweeps over
M={1,4,16,17,63,64,128,256,512}. LM4 and INT8 rows occupy 64 and 130 B respectively.
[The reader](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_ngram.hpp#L943-L1025) sorts misses and coalesces 4/8 KiB spans. A positive read count
cannot establish direct I/O because [open can fall back](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_ngram.hpp#L533-L549).
[Arcane’s format reader](../arcane/include/loaders/safetensors.hpp#L446-L473) supports the 130-byte record.
[Gather and dedup](../arcane/src/models/qwen4_graph.hpp#L8753-L8857) and [hash tests](../arcane/tests/test_shared_cpu.cpp#L474-L619)
already cover pieces of the problem. Add a backend-asserting differential fixture over mmap, pread and eligible
io_uring. Force row 31 relative to a page-aligned payload (offset 4,030 ends at 4,160), repeated IDs, shuffled
shards, EOS, collisions and short reads. Compare raw records and resulting FP32 bits. Do not import LM4 or mlock.

## KV capacity and reuse

### Two different allocation units

[xe-serve #25 implementation](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/l0_runtime.cpp#L965-L1103) rounds 2 MiB to device granularity, reserves
stable virtual ranges and pre-counts growth before mapping, rolling back on failure. [Admission](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/kv_pool_admission.hpp#L26-L123)
considers prompt plus generation headroom. For buffer i with `g_i` tokens per group, `b_i` bytes per group
and page size P, charge `max(mapped_i, ceil(ceil(T/g_i)×b_i/P))` pages. Fresh slots start at zero.
Sum on each rank and use the tightest result. Reclaimable idle pages differ from the active commitments.

At TP1, two KV heads × 256 × 2 B = 1,024 B/token per plane, so one 2 MiB page holds 2,048 positions.
The pooled index uses 128×2 B per four tokens, 32,768 positions/page. At 2,049 tokens the
[xe-serve layout](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_model.cpp#L11123-L11164) takes 2+2+1 pages, 10 MiB per QSA layer for those three
ranges. [Arcane VMM](../arcane/include/runtime/xe2_vmm_kv.hpp#L282-L363) already maps and clears pages.
[Qwen4 auto mode](../arcane/src/models/qwen4_graph.hpp#L2316-L2375) starts at 256 MiB static KV, requires eligible ordered queues and
maps K/V only, 8 MiB in this example plus the separately allocated index. Avoid double charging it.

Arcane TP4 pair-replicates the two heads. Local block 40 can retain both. Independent slot ranges require
equal widths and exact page-aligned stride. Otherwise [flat mapping](../arcane/src/models/qwen4_graph.hpp#L9205-L9222) grows to the maximum
`(slot×slot_ctx+end)×row_bytes` for each plane, and [slot reset](../arcane/src/models/qwen4_graph.hpp#L10540-L10555) cannot release a hole.
For slot 3 of four at ctx=8,192, end=1, TP1 width 1,024, a flat plane needs 13 pages versus one in a
separate range. This example assumes flat mode. Use actual mode, speculative high-water marks and rank limits.
Test fit/wait/reject plus a forced map failure after one plane succeeds.

### Immutable host blocks and asynchronous copies

[xe-serve Qwen4 COW](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_prefix_cache.hpp#L557-L668) shares **host snapshots** in 1,024-token blocks.
[The synchronous capture](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_model.cpp#L2781-L2853) copies before deduplication. A full TP1 block
has 1 MiB per 16-bit plane and 64 KiB pooled index per attention layer. Complete blocks can share references
after checking the matching token/image prefix, split, rank layout, state dtype and lengths. This is not a byte
comparison. Partial tails and recurrent checkpoints stay private. [jonasrodrigues93 #105](https://github.com/SergiioB/xe-serve/pull/105)
uses [mmap-backed blocks](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/host_page_alloc.hpp#L34-L70) so eviction can return memory to the OS.
[The async path](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_model.cpp#L2978-L3034) separates mutable state from append-only rows but uses
pinned staging. Borrow the ownership split only.

[TensorFold #6767](https://github.com/ashhart/TensorFold/pull/6767) supplies the host tier. [#7481](https://github.com/ashhart/TensorFold/pull/7481) builds [rank plans](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/families/flashnext/xpu_host_cache_dma.zig#L12-L103)
with 64-byte offsets and up to 256 save operations per signal. Two 32 MiB pinned staging buffers per rank
operate at 8/16/32 MiB for snapshots ≤128/≤384/>384 MiB per rank. Large host copies use four threads.
Events protect reuse and workers join before return. This overlaps copying inside the call.
[Arcane saves in parallel](../arcane/src/models/qwen4_graph.hpp#L5617-L5654) and publishes only after [queue drain](../arcane/include/runtime/xe2_host_cache.hpp#L29-L40).
At prefix P the TensorFold index payload is `256×(P+ceil(P/4))` bytes per layer/rank. Arcane [saves](../arcane/src/models/qwen4_graph.hpp#L5479-L5574)
`256×floor(P/4)+512×(P mod 4)` when QSA is active, 0.5 versus 2.5 MiB at P=8,192.
[VMM slices](../arcane/src/models/qwen4_graph.hpp#L434-L465) bounce through device scratch, one copy kernel plus one transfer per piece.
Time that path separately. Retain pageable blobs, active convolution, GDN, PLE, last hidden and DF2 ring state.
Screen nonoverlapping bounce regions only if their serialization dominates.

### Gemma-4 and cache semantics

[Gemma-4’s donor search](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/gemma4_prefix_cache.hpp#L236-L361) happens **before** reading new KV.
Apply this ordering to sealed Qwen4 blocks only with demonstrably identical history and execution geometry.
[Arcane’s LRU](../arcane/include/runtime/xe2_host_cache.hpp#L181-L212) currently matches whole saved prefixes.
Fork at 1,023/1,024/1,025, diverge both children, evict the parent and cancel one child during copy. Verify
state and next logits on the survivor. Keep independent endpoint checkpoints for recurrent layers.

For [xe-serve live Gemma reuse](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/main.cpp#L346-L429), common length c leaves at least one prompt token.
Let W include the furthest speculative write, C ring capacity and w window. Rewind is safe only if
`W≤C` or `W−c≤C−w`, including drafter constraints. A saved ring at L must still cover
`max(0,c−w)` from `max(0,L−C)`. Tier 2 excludes a drafter. [The v0.13.0 drift report](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/CHANGELOG.md#L131)
makes cold-versus-live greedy checks essential. [Arcane Gemma](../arcane/src/models/gemma4_graph.hpp#L952-L1011)
already snapshots only owning layers but stores linear SWA rows. It invalidates missing MTP hidden state on
full hits and [prunes the shared suffix](../arcane/src/models/gemma4_graph.hpp#L2032-L2041) on eligible
no-logits calls. Test window-only storage first. The upper bound per SWA owner is
`4×local_kv_heads×head_dim×max(0,L−w)` fewer bytes, subject to rewind and sampling needs.

**Explain misses before pinning.** [xe-serve’s inspector](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_prefix_cache.hpp#L858-L920) tracks
32 dropped-entry summaries with length, hash and flags. A deeper refused or evicted match can supersede a
generic mismatch. The hash is diagnostic only. [HTTP reporting](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/http_server.cpp#L1213-L1216) exposes
position and reason. Extend [Arcane usage](../arcane/serve/universal_server.py#L6873) with eligible/matched/restored counts, worker generation,
boundary, refusal, eviction, incompatibility and restore failure. Never log prompt text or raw keys.

[Anthropic ephemeral hints](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/anthropic_api.hpp#L348-L381) collapse to one normalized message index.
[Re-rendering without a generation prompt](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/http_server.cpp#L1344-L1363) must yield an exact strict token prefix.
[The checkpoint planner](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_prefix_cache.hpp#L1054-L1082) requires at least 256 tokens and rounds down
to a 64-row WY boundary when it fits. A 3,911-token hint can save 3,904 and replay seven. Forcing n−1 had
changed cold chunk arithmetic. Arcane should honor only proven safe boundaries, key by tenant, model, template,
mode and exact IDs, and recheck sampling eligibility. Test tool-schema edits, partial hits and changed seeds.
Keep all hit timings separate from cold results.

## Submission and phase identity

- [tolewis #6771](https://github.com/ashhart/TensorFold/pull/6771) remained open at review. [Its head](https://github.com/ashhart/TensorFold/blob/4b2524988c462a31d4248fdacf06c7a7a326870e/zig/src/families/flashnext/xpu_graph.zig#L1-L80)
  allows TP1, 1–16 rows and no saved prompt streams. A 64-entry LRU keys sequence pointer, rows, in-place
  state, logits mode and one of six length ceilings (2,051 through 262,144). Device positions drive pool
  and score bounds. Arcane’s [GDN replay](../arcane/include/kernels/ssm/xe2_gdn_replay_esimd.hpp) repairs
  state. I found no equivalent regular command-list cache in the Qwen4 path. Screen only a fixed segment.
  Include allocation and slot generations in its identity. Test bucket crossing, VMM growth and mode switches.
- [vLLM #71939](https://github.com/vllm-project/vllm/pull/71939) merged December 8. [Current XPU BF16 attention](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/ops/qsa.py#L658-L698)
  uses BLOCK_N=8 and two warps. Round `4096/(rows×KV_heads×BLOCK_M)` to a power of two, clamp to 8–64
  and cap by available tiles. This differs from [index scoring](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/ops/qsa_indexer.py#L16)
  with decode BLOCK_N=64. [MTP skip-topk](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/qsa.py#L561-L565) retains the selection
  position. [Arcane](../arcane/src/models/qwen4_graph.hpp#L6582-L6623) reuses block-40 draft IDs only for M=1, no tree, and unchanged
  complete-block count. It still writes new K and attends the current tail. Keep the target independent.
  [lxe credits vLLM](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/attention-kernels/sparse-indexer-reuse-across-draft-steps.md).
- [dominick253’s packet](../community/dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/STATUS.md) pins
  `7c8aa4c51c → 1cdfe5e09a` atop Artur Fierka’s earlier PR head. The live fork branch still resolved to
  that candidate. TP2 rank isolation, pinned Engram, online W8A16 dense/HC, FP8 KV and indexer, repeated
  prompts and MTP2 are a separate comparison. Current upstream distinguishes [pinned table allocation](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/ngram_embedding.py#L491-L526)
  from [pageable synchronous staging](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/host_staged_embedding.py#L54-L86).
  The [submitted claim](../claims/dominick253-qwen4-35b-a3b-fp8-vllm-tp2.json) remains unverified.
- [dominick253](../community/dominick253-qwen38-27b-fp8-uniform-decode-alias/STATUS.md) and
  [bosd](../community/bosd-qwen36-35b-a3b-uniform-decode-alias/STATUS.md) supply a regression pattern.
  [vLLM #53059](https://github.com/vllm-project/vllm/pull/53059) remained open. Exercise the same row count
  in prefill, plain decode and verify. Assert [Arcane’s dispatch scope](../arcane/include/runtime/dispatch_m.hpp#L2-L35),
  cache cursor, ordered IDs and GDN writes independently. The incident does not establish a defect on this revision.

## Decision gate

Use a one-card operator screen with frozen inputs and an unchanged same-build control. For shape drift run the
production GEMM census before localization. Compare FP32 bits, ordered ties, cache/state bytes and continuation
tokens. Repeat at the relevant TP count for peer ownership and synchronization. Record compiler, flags, module,
shape, scratch, kernel count, host waits, bytes and timing distribution. Stop an arm on the first unexplained
mismatch. Batch surviving changes into fresh-server ABBA comparisons with at least two launches per arm,
unique cold prompts, full 16-bit KV and target verification. Keep replay, mixed arrivals and microbenchmarks
on separate scoreboards. No throughput uplift or default change follows from this review.
