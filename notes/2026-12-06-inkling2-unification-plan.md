# Wave-8N Track B — shared fast DFlash-2 attention + `inkling2/` retirement plan (2026-12-06)

Card 5 (`ZE_AFFINITY_MASK=5`), base `b911c83a97`. Two parts: (1) what landed in `shared/xe2_df2_attn.hpp` and
`qwen4_dflash2.hpp`, with measurements; (2) the phased plan to replace the `inkling2/` sub-runtime with a native
`b70-engine/src/models/inkling2_graph.hpp`.

## Part 1 — `shared/xe2_df2_attn.hpp` (namespace `b70::df2_attn`)

### Correction to the brief

Qwen4 DFlash-2 is **HQ 16 / HKV 2 / G 8** (`qwen4_dflash2_host.hpp:32-35`, 64 query rows per KV head), not HQ 32 / HKV 8
/ G 4. That geometry is Inkling-2-Mini's DFlash-2 (`inkling2/src/df2_attn_short1c.hpp:48-52`). Because of this mismatch, the
shared kernel takes `G` as a template parameter and every layout detail (Q row stride, block K/V stride, ring stride
and mask, partial-buffer strides) as a runtime `Geom` field. The probe build compiles both geometries
(`SpanK<CH, 8, causal>` for Qwen4 and `SpanK<CH, 4, non-causal>` for Inkling).

### Kernel

- `SpanK<CH, G, CAUSAL, MULTI>`: 128 lanes = 8 SG16s, RH = 8 query rows (one softmax sub-group per row).
  - **Q·K:** `DK = 128 / CH` sub-groups share one 16-key group and each covers `HD / DK` dims. CH = 32 gives 4 lanes per
    key and CH = 64 gives 2; CH = 128 gives 1 lane per key with the full 128-dim chain.
  - **Loads:** Q goes straight from global memory into registers. K is read with `sycl::vec<half, 8>` loads.
  - **SLM:** no Q staging and no running-state SLM. Total SLM is 4,096 B of scores plus 96 B for the per-row rescale, sum, and max.
  - **Barriers:** 2 per chunk (+1 between chunks when MULTI).
  - **Output:** with `nch == 1` it writes `ah` directly, using AttnCombK's expressions. Otherwise it writes `pO/pM/pL`
    and `CombK<G>` merges them.
- `MULTI = false`: span == CH (one chunk per work-group). `MULTI = true`: the work-group walks `span / CH` chunks with an
  online softmax. The running max and sum stay in the row's sub-group registers; only the rescale factor goes through SLM.
- `plan_for(nk, nch_cap, ch, span_target)` chooses the chunk size, span, and span count. `launch<G, CAUSAL>()` returns
  the events (no `depends_on`). Vector loads go through `vec::load` on a decorated `multi_ptr` (no `reinterpret_cast`),
  and `pO/pM/pL/out` are only offset on the path that writes them.

### The exactness finding

Splitting the Q·K dot across lanes (CH 32/64) re-associates the sum, so its bits **cannot** match AttnFusedK. Isolated
`ah` differs by 8.6e-6 to 1.4e-4 absolute (about 1e-6 relative). The `ah` values are around 15–100, where 1e-5 is less
than one rounding step, so the "≤ 1e-5 absolute" contract cannot hold for any re-associated dot.

With **CH = 128 and AttnFusedK's own spans** (`plan_for(nk, 16, 128)`), every row runs the same fma chains, the same
128-key softmax steps, and the same combine. The result is **0 ULP, bit-identical** everywhere, and still 1.7–2.3×
faster per layer (Q in registers, vector K loads, no `qs/rs` SLM, register softmax state). So:

| `B70_DF2_ATTN_FAST` | path | bits vs Wave-8M |
|---|---|---|
| **1 (default)** | `SpanK<128>` with AttnFusedK's spans (+CombK exactly where AttnCombK ran) | **identical** (y, logits, ah, top-16 values, draft) |
| 2 | dimension split: CH 32 (nk ≤ 128) / 64, span cap 16 (2048 ctx → 64/192/11 spans) | ~1e-6 relative on `ah`; top-16 ids + drafts identical on all 16 configs |
| 0 | Wave-8M `AttnFusedK<B70_DF2_ATTN_RH>` | reference |

Sweep knobs: `B70_DF2_ATTN_CH` (32/64/128), `B70_DF2_ATTN_NCH` (span cap 1..32; buffers sized for 32), and
`B70_DF2_ATTN_SPAN`. Any override drops mode 1 to the inexact planner. The drafter never feeds the target's verify, so
mode 2 can only change acceptance length, never the emitted tokens. It is still opt-in because mode 1 gives most of the
gain with no acceptance risk at all.

### Measurements (`/tmp/bench_w8n_df2_attn.cpp`; real Qwen4-35B-A3B-Dflash2 q4_0_p weights; real UD-Q4_K_XL embedding/head; synthetic N(0,1) taps as in Wave-8M)

**`.ze_info` audit.** The bench binary has 6 `SpanK<·,8,true,·>` + `CombK<8>`, and the probe adds the Inkling geometry
`SpanK<·,4,false,·>` + `CombK<4>`. All 7 + 14 are SIMD16, `grf_count 128`, with no `spill_size`, `private_size`,
`scratch_size`, or per-thread memory buffers, and no ocloc spill warning. The whole `b70::qdf2` namespace (21 kernels) is
also clean.
(The first build spilled ~13 GRF in `SpanK<64,8,true,false>` because the 4-step Q·K loop was fully unrolled. CH = 64
now unrolls by 2. For CH = 128, full vs 2× unroll was A/B'd at ≤ 2 % difference.)
Audit script: `/tmp/w8n_zeinfo_audit.py FILTER zebin.out...` (an ELF section reader, because objcopy rejects the zebin machine type).

**Parity, fast vs `=0`.** n = 1, 4, 6, 7 × P0 = 64, 256, 512, 2048, with 5 repeats of the fast path. All repeats were
bitwise stable.

| mode | y / logits / ah | top-16 ids | drafts | worst diffs |
|---|---|---|---|---|
| 1 | bitwise identical 16/16 | 1,152/1,152 | 16/16 | 0 |
| 2 | not bitwise | 1,152/1,152 | 16/16 | isolated ah 1.4e-4 (rel ~1e-6); end-to-end layer-4 ah 1.5e-2 (rel 3.2e-4); logits 5.6e-4 |

**Isolated attention, device µs per layer** (layer-4 inputs from a real forward, 120 launches, AttnFusedK<8>+AttnCombK
vs SpanK+CombK):

| P0 (nk at n=7) | Wave-8M n=1 / n=7 | mode 1 n=1 / n=7 | mode 2 n=1 / n=7 |
|---|---|---|---|
| 64 (72) | 18.5 / 18.9 | 9.4 / 10.5 (1.96× / 1.81×) | 6.1 / 6.7 (3.02× / 2.83×) |
| 256 (264) | 24.4 / 28.5 | 10.6 / 12.9 (2.30× / 2.20×) | 7.4 / 9.6 (3.32× / 2.97×) |
| 512 (520) | 24.4 / 29.7 | 11.0 / 14.4 (2.23× / 2.06×) | 8.5 / 12.6 (2.86× / 2.36×) |
| 2048 (2055) | 47.8 / 62.8 | 24.4 / 36.5 (1.96× / 1.72×) | 19.2 / 29.6 (2.48× / 2.12×) |

**`df2_trunk` busy ms/step** (B70_PROF=1, 30 steps each):

| P0 | n | Wave-8M | mode 1 | mode 2 |
|---|---|---|---|---|
| 64 | 1 | 0.546 | 0.442 (−19.0 %) | 0.426 (−23.1 %) |
| 64 | 7 | 0.898 | 0.784 (−12.7 %) | 0.764 (−15.5 %) |
| 256 | 1 | 0.663 | 0.473 (−28.7 %) | 0.442 (−33.4 %) |
| 256 | 7 | 1.009 | 0.809 (−19.8 %) | 0.776 (−23.7 %) |
| 512 | 1 | 0.667 | 0.476 (−28.7 %) | 0.450 (−32.8 %) |
| 512 | 7 | 1.017 | 0.818 (−19.6 %) | 0.789 (−22.7 %) |
| 2048 | 1 | 0.912 | 0.574 (−37.1 %) | 0.523 (−42.7 %) |
| 2048 | 7 | 1.268 | 0.947 (−25.3 %) | 0.887 (−29.8 %) |

Wall time per full drafter call (trunk + LM head + top-16), n = 7: P0 64 2.248 → 2.178 ms, P0 2048 2.598 → 2.282 ms
(mode 1).

Why the trunk gain is larger than the isolated gain: inside the trunk, AttnFusedK sees cold caches after the GEMMs
(Wave-8M measured ~33 µs/layer there vs 18.9 isolated). The new kernel's direct Q loads and wider grid hide that latency
better.

### Not done yet

- **`--mode lossless` end-to-end acceptance / tok/s on the real target.** This bench uses synthetic taps. Mode 1 needs
  no acceptance check because its bits are identical. Mode 2 needs an acceptance A/B on real prompts before anyone makes it the default.
- **`scripts/build.sh` full AOT + engine-wide `.ze_info` gate** was not run, by instruction. Everything here is a bench
  TU plus a kernel probe.
- **`shared/README.md` header map** still needs a `xe2_df2_attn.hpp` row (that file was outside this turn's edit list).
- **Next levers on mode 1, still exact:** RH = 4 work-groups (bits are RH-independent) to double the grid at P0 ≤ 512,
  where mode 1 runs only 16–80 work-groups; and folding QkNormRopeK into SpanK's Q load.

## Part 2 — retiring the `inkling2/` silo

### Today (read-only survey; file:line refs under `experiments/own-xpu-runtime/`)

- **The silo is included twice.** `inkling2/src` is 5.6 MB (128 files, ~106K lines; `engine.hpp` alone is 10,253) and
  `inkling2/tools` is 6.7 MB. Both are compiled into `b70_engine` by `#include "../../inkling2/tools/ink_run.cpp"`:
  - `b70-engine/src/inkling2_single_tu.cpp:19` (1× / TP2 / TP4 / DFlash-2 / DSpark / Vision);
  - `inkling2_wide_tu.cpp:68-80`, the same runtime again under `#define ink ink_wide` (B ≤ 32 / Ring9 / Split+Pipe).
- **Kernel count.** Those two copies are 3,630 + 3,484 of the binary's 7,993 unique kernels (CURRENT.md:8); `b70::*` is 880.
- **Build wiring.** `build.sh:36-38` (`B70_NO_INKLING`) and `:85-95` (TUs 2-3 with `-fsycl-device-code-split=per_source`);
  `build_dev.sh:16,23` always omits Inkling.
- **Stubs.** With the flag set, `inkling2_backend.hpp:9-20` replaces both entry points.
- **CLI routing** (`b70-engine/tools/b70_engine.cpp`): by argv[0] `ink_run(_multi)` (:546-553), by `--inkling2-single|wide` or
  `-multi-bench` (:558-565), by the GGUF arch `inkling2` / `inkling2_loop` (:440-441, 567-572), and to wide when
  `INK_SPLIT_PIPE` is set or `INK_SEQS > 8` (:444-451); argv is built at :837-848, 933-943.
- **Baseline to match: Mega-Win #62 `d2d1c7db82`** (CURRENT.md:19-22). Its numbers include 4× Plain M=1 125.43 tok/s,
  TP=4 CB100 259.04, 1× Wide W=32 692.89, and 2× Wide W=32 806.59. Its gates were check-exact 15/15, 12/12 1×/TP2/TP4
  bit-exact, and the wide widths 1-32 identical to the Win #19 oracle `c0d0c326…`.

### Inkling-2-Mini facts that shape the graph (`inkling2/notes/inkling2-forward.md:51-124, 785-822`)

- **Applications and layers.** 48 applications over 24 physical layers. Layers 0-5 run once (prelude), the core 6..17
  runs 3 passes, then 18-23 run once (`model.hpp:55-66`).
- **Attention geometry.** E 2304, **HQ 24 / HKV 8 (G = 3)**, HD 128, **no RoPE**. SWA window 1024; full attention at
  il % 6 == 5 (physical 5/11/17/23).
- **Attention path.**
  1. Input norms: `attn_norm` on SWA layers, separate q/k/v input norms on full layers.
  2. Q/K/V/rel/sink/gate projections. These are Q8_0 with Q6_K/Q5_K on some layers; sink is BF16.
  3. 4-tap shortconv on K and V. Full layers add dynamic taps via BF16 `k/v_conv_proj`.
  4. Clips and scales: q clip √512, k clip, V RMS without gamma, rel clip 8, and a log-scale tau on full layers.
  5. A relative-position bias table: 16 buckets, F32 [16, 1024].
  6. Attention with a sink term and a sigmoid gate in the P·V epilogue.
  7. `wo`, then a 4-tap post-conv, then the residual.
- **Depth mixes.**
  - `attn_res`, `ffn_res`, `output_res`, and loop: res-query mixes over block 6.
  - Loop control on core passes > 0: `loop_*_down` [4608, 64], then tanh of `gain` / `forget` [64, 2304]. All F32.
- **MoE.**
  - 128 experts, top-8. F32 router with sigmoid; the `exp_probs_b` bias affects selection only; renormalise (+1e-20) ×8.
  - Experts on p0-19: NVFP4 gate_up [2304, 2304] and down [1152, 2304], with a per-expert F32 scale.
  - Experts on p20-23: Q5_K / Q4_K / IQ4_XS gate_up, Q5_0 / IQ4_NL down.
  - SiTU activation (β 4, linear β 25), then a 4-tap FFN post-conv.
- **Head.** Q6_K [2304, 201024]. Softcap 30 is computed as `tanh(x * (1/cap)) * cap` (`inkling2/src/ops.hpp:247`).
- **Drafters.**
  - DFlash-2: 5 layers, E 2304, F 6912, HQ 32 / HKV 8 (G 4), SWA 2048, non-causal block, Q8_0.
  - DSpark: 3 layers, SWA [T, F, T] 1024, FFN 9216, Q8_0, Markov head, 47,912-token shortlist.
- **Vision.** 23-block ViT plus projector (`vision.hpp`, mmproj BF16).

### Inkling ops vs `shared/` (S = `shared/`)

| Op | Inkling kernels | `shared/` today | Action |
|---|---|---|---|
| Embed Q8_0 + norms (also V RMS without gamma) | `ops::get_rows`, `fused.hpp:1965`, `rms_norm3_nopriv.hpp` | `launch_embed_lookup` (S/xe2_gemv.hpp:13446), `launch_rmsnorm` (S/xe2_ops.hpp:587), `launch_head_rmsnorm` with a nullable weight (:626) | reuse after a bit-check; 3-way input-norm fusion later |
| Dense projections Q8_0/Q6_K/Q5_K/BF16 | `multi.hpp` job table, `gemv2.hpp:448`, `xmx_esimd*`, `xmx_dense*`, `xmx_q6*` | `launch_gemm` covers every type (S/xe2_gemv.hpp:8654, 8932-8967; XMX for Q8_0/K-quants/BF16) | reuse; port the multi-job launch (one launch for q/k/v/rel/sink/gate) |
| Shortconv K/V (+ dynamic taps), clips, tau, rel table, F16 KV store | `fused.hpp:88,188`, `attn_prep_{opt,nopriv,win_m18}.hpp`, `wide_attn_prep.hpp` | **none** (`conv1d_silu_split` is a SiLU conv; `head_l2_norm` normalises, it doesn't clip) | **new `xe2_swa_relpe.hpp`** (prep half) |
| SWA + full attention with rel bias, sink, sigmoid gate; G 3, no RoPE | `attn_flash.hpp`, `attn_tiles.hpp`, `attn_win_*.hpp`, `swa_ring_wide.hpp`, `wide_attn_win_*.hpp` | `launch_gqa_attn_impl` has only a generic windowed kernel (fast paths are HD 256 / no window); **no sink, rel bias or tau anywhere** | **new `xe2_swa_relpe.hpp`** (decode, prefill tiles, wide B ≤ 32) |
| Post-convs + residual / FFN tail | `fused.hpp:284,385-451`, `ffn_tail_*.hpp` | MoE combine in `launch_moe_down_reduce`; no 4-tap post-conv | small new op (in `xe2_swa_relpe.hpp` or `xe2_depth_mix.hpp`) |
| attn_res / ffn_res / output / loop depth mixes; loop control | `mix_*.hpp`, `loop_mix_nopriv.hpp`, `ctl_*.hpp` | **none** (`hc_*` at S/xe2_ops.hpp:3331-3649 is different math) | **new `xe2_depth_mix.hpp`** |
| Router: sigmoid + selection bias + renorm ×8 | `moe_route_opt.hpp:188`, `router_*.hpp`, `wide_router_f32h.hpp` | `launch_moe_route` (S/xe2_ops.hpp:2773): no selection bias, no route scale | extend (bias + scale), keeping the larger-score / lower-index tie rule |
| Experts NVFP4 + per-expert scale, SiTU | `xmx_nvfp4_*.hpp`, `xmx_moe*.hpp`, `xmx_small3_*.hpp`, `nvfp4_*.hpp` | MoE launchers: **no NVFP4, no SiTU, no per-expert scale** (S/xe2_gemv.hpp:9740-9752, 10085-10098); dense NVFP4 GEMV is SIMD only | **new `xe2_nvfp4.hpp`** (dense + MoE XMX, SiTU epilogue; also unlocks LFM3 / Q1 NVFP4 checkpoints) |
| Experts p20-23 (Q5_K/Q4_K/IQ4_XS gate_up; Q5_0/IQ4_NL down) | `xmx_q*.hpp` (K_XQ layout) | gate_up types are present; **down lacks Q5_0**; no SiTU | extend MoE down with Q5_0; SiTU from `xe2_nvfp4.hpp` |
| Head Q6_K + softcap (+ argmax) | `out_q6_m28.hpp`, `wide_q6_out.hpp`, `wide_softcap_argmax.hpp` | generic Q6_K `launch_gemm`; `launch_logit_softcap` computes `cap*tanh(x/cap)`, a different op order (S/xe2_ops.hpp:3104) | add Inkling's op order as a variant; port `out_q6_m28` as a tuned path |
| DFlash-2 attention (G 4, non-causal) | `dflash2_fast.hpp`, `df2_attn_short1c.hpp`, `df2_attn_xmx.hpp` | **`xe2_df2_attn.hpp` (this wave)**: `SpanK<CH,4,false,·>` compiles, 0 B spill | **done** except an Inkling-bits pass: FP16 `ah` output, `p != 0` V mask, `-DINK_NO_FMA` toggle, its combine; then bit-check against `AttnSpanFastK` / `AttnSpanShort1cK` |
| DFlash-2 rest (conv, injection, selector, top-16 walk) | `dflash2_kernels.hpp`, `df2_*.hpp` | Qwen4-geometry ports in `b70::qdf2` (`qwen4_dflash2.hpp`) | promote to `shared/xe2_dflash2.hpp`, with geometry parameters for both models |
| DSpark, Vision, cache files / snapshot | `dspark*.hpp`, `dsp_vocab.hpp`, `vision.hpp`, `cache_file`, `snapshot` | none | port into `models/inkling2_*.hpp` on shared ops |
| TP2 / TP4, Split+Pipe | `tp2_moe.hpp` (expert split 64/32), `tp_sync_opt.hpp`, `tp_down_combine*.hpp` | `tp_allreduce.hpp` (same pairwise order, :3, 221) | reuse the allreduce; port the expert split and fused down+combine |
| Wide B ≤ 32, Ring9 (1,152-slot SWA ring) | `multi_plan.hpp`, `swa_ring_plan.hpp`, `wide_*.hpp` | none | after single-sequence parity |

### Rules for the port

1. **Port before generalising.** Each hand-tuned Inkling kernel moves into `shared/` under `b70::` with the same
   K-order, split3 BF16, and FMA / no-FMA behaviour. Bit-check it against the Inkling kernel on real weights first;
   generalise only after that check passes.
2. **No speed regressions are accepted to buy unification.** If a shared kernel is slower than Win #62's, port the
   Win #62 kernel itself.
3. Every new kernel: `grf_size<128>`, SIMD16, 0 B spill / private / scratch, no `depends_on`, no aliasing UB, and
   `ZERO_GPU_FAULTS` on its gate run.

### Milestones (in order; each ends with its gate on cards 0-5 in parallel)

| # | Milestone | Gate (vs Win #62 `d2d1c7db82`) |
|---|---|---|
| M0 | `shared/xe2_df2_attn.hpp` (**done**, Part 1) | Qwen4: 0 ULP mode 1, 16/16 configs |
| M1 | **Parity harness.** `ink2_parity` runs Win #62 (`--inkling2-single`) and the new graph on one card with the same prompt and writes per-op tensors under `INK_DUMP` names; it reports the first divergence. Nothing after M1 can be measured without it. | the harness itself reproduces check-exact card A |
| M2a | `xe2_nvfp4.hpp`: dense GEMV + MoE gate_up(SiTU, per-expert scale) / down, XMX, ported from `xmx_nvfp4_scale_pack*` / `xmx_moe` / `xmx_small3*` | per-layer expert outputs bitwise on p0-19 (1-token and 300-token steps); LFM3/Q1 smoke test |
| M2b | `xe2_swa_relpe.hpp`: prep (shortconv, clips, tau, rel table, KV store) + decode / prefill attention (rel bias, sink, gate epilogue, G 3, SWA 1024 + full) | per-layer attention outputs bitwise at ctx 5 / 300 / 3,127 (windowed and full past 1,024 keys) |
| M2c | `xe2_depth_mix.hpp` (res-query mixes, loop control) + `xe2_ops` extensions (router bias / scale, softcap op order, Q5_0 MoE down) | per-op bitwise; router tie cases |
| M2d | `xe2_df2_attn` Inkling-bits pass (FP16 out, p ≠ 0 mask, FMA toggle) + `shared/xe2_dflash2.hpp` | bitwise vs `AttnSpanFastK` / `AttnSpanShort1cK` in FMA and `-DINK_NO_FMA` builds |
| M3 | `b70-engine/src/models/inkling2_graph.hpp`: one card, prefill + M=1 decode, greedy | check-exact cards A-E bitwise (dumps, haiku 64 / code 128 ids + logits, p300, long 3127+16 at ctx 4200) |
| M4 | Drafters: DFlash-2 (shared), DSpark, prompt lookup, `INK_SPEC` checks | check-exact spec section: ids and every chosen logits row identical; same acceptance counts |
| M5 | TP2 / TP4 (expert split, `tp_allreduce`), 2× Split+Pipe | 12/12 1× / TP2 / TP4 bit-exact (Win #62's own gate) |
| M6 | Wide B ≤ 32 + Ring9 admission | widths 1, 4, 8, 16, 24, 32 identical to the Win #19 oracle `c0d0c326…` |
| M7 | Vision (mmproj) + KV cache files / snapshot | image prompt ids identical; cache round-trip identical |
| M8 | **Speed gate**, same day, same cards, Win #62 binary alternated with the new one | ≤ 1 % slower on every row: 1× M=1, 4× Plain M=1 (125.43), TP=2 / TP=4 CB100 (259.04), 1× / 2× Wide W=32 (692.89 / 806.59), 3K / 100K / 200K prefill, 1M needle (pass) |
| M9 | **Switch, then delete.** The CLI routes `inkling2` / `inkling2_loop` to the native graph, with `--inkling2-legacy` kept for one release. After one release with no regressions, delete `inkling2_single_tu.cpp`, `inkling2_wide_tu.cpp`, `inkling2_backend.hpp`, `B70_NO_INKLING` (`build.sh:36-38`, `build_dev.sh:16,23`), and TUs 2-3 (`build.sh:85-95`). `inkling2/` stays in git history as the reference oracle; the frozen Win #62 binary stays the parity baseline. | full `scripts/build.sh` with 0 warnings, the engine-wide `.ze_info` 0 B gate, `cli/test_b70.py`, and `ZERO_GPU_FAULTS` |

**Why this order.**
1. M1 first, because every later gate is a bitwise diff.
2. NVFP4 (M2a) next, because 20 of the 24 physical layers' experts are NVFP4: most of the decode bytes, and also the LFM3 / Q1 unlock.
3. Attention (M2b) is the largest net-new kernel family. The depth mixes and loop control are small but numerous.
4. Wide, Vision, and TP come after single-card parity, because they reuse every single-card op.

**What deletion buys.**
- Roughly 7,100 of the binary's ~8,000 unique kernels go away.
- Inkling is no longer compiled twice; the second copy only exists via the `#define ink ink_wide` trick.
- One allocator and device layer for all models.
- Every Inkling kernel improvement then also reaches Qwen4 / LFM / Gemma, and the reverse. This wave's DFlash-2 attention is the first example.
