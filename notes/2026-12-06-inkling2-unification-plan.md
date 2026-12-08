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
| M1 | **Parity harness.** `ink2_parity` runs Win #62 (`--inkling2-single`) and the new graph on one card with the same prompt and writes per-op tensors under `INK_DUMP` names; it reports the first divergence. Nothing after M1 can be measured without it. | the harness itself reproduces check-exact card A — **done 2026-12-06** (Part 3: cards A and D 426/426 bit-identical) |
| M2a | `xe2_nvfp4.hpp`: dense GEMV + MoE gate_up(SiTU, per-expert scale) / down, XMX, ported from `xmx_nvfp4_scale_pack*` / `xmx_moe` / `xmx_small3*` | **DONE (Wave-8O+8P, Codex `xhigh` audited):** `100/100` `.ze_info` `0 B` spill, `100%` bit-identical (`0 ULP`) across all 20 real `p0–19` layers + cross-M `1..64` vs `300`, `COMPACT` lossless scales + fused `M=1` down lifted decode `0.85× -> 0.94–0.96×` Win #62 (`76.4 µs` M=1) & prefill **`1.51–2.49×` faster** than Win #62. |
| M2b | `xe2_swa_relpe.hpp`: prep (shortconv, clips, tau, rel table, KV store) + decode / prefill attention (rel bias, sink, gate epilogue, G 3, SWA 1024 + full) | **DONE (Wave-8P, Codex `xhigh` audited):** `74/74` `.ze_info` `0 B` spill, `0 ULP` across `8.7G+` words vs Win #62 (`123.4M` real dumps + `7.76G` prep + `674M` fused prep+attn), `5–29%` faster decode & up to `3×` faster prefill than Win #62. |
| M2c | `xe2_depth_mix.hpp` (res-query mixes, loop control) + `xe2_ops` extensions (router bias / scale, softcap op order, Q5_0 MoE down) | **DONE (`xe2_depth_mix.hpp`, Wave-8P, Codex `xhigh` audited):** `238/238` `.ze_info` `0 B` spill, `0 ULP` across `78.7M+` words, `12–13%` faster decode & `2.0–2.4×` faster prefill than Win #62. (`Q5_0` MoE down & Inkling router/softcap fold cleanly into `M3`.) |
| M2d | `xe2_df2_attn` Inkling-bits pass (FP16 out, p ≠ 0 mask, FMA toggle) + `shared/xe2_dflash2.hpp` | **DONE (Wave-8R, Opus `xhigh` + Codex `xhigh` audited):** `shared/xe2_df2_attn.hpp` needed **0 lines changed** (existing `launch<4, false>` passes CPU ref across all launch/wrap plans at `<= 4.9e-5` rel error; Qwen4 `G=8, CAUSAL=true` 100% untouched). |
| M3 | `b70-engine/src/models/inkling2_graph.hpp` + `shared/xe2_inkling_ops.hpp`: one card, prefill + M=1 decode, greedy | **DONE (`M3` + `M3b`, Wave-8Q, Card 5 ABBA):** `429/429` `.ze_info` kernels `0 B` spill/priv/scratch (`128 GRF`, `SG16`, `0` warnings, `0` faults), **0 ULP across ALL gates A–E** (`s5` 426/426, `p300` 426/426, Haiku 64×200,058, Code 128×200,058, Long 3127+16 single & 512-chunk), **BEATS frozen Mega-Win #62 on ALL 3 workloads**: M=1 decode **`104.36`** vs `100.67 tok/s` (**`1.037×`**), p300 **`1,446.78`** vs `984.70 tok/s` (**`1.469×`**), p3127 **`1,843.12`** vs `1,827.00 tok/s` (**`1.009×`**), `10.22 GiB` free VRAM! |
| M4 | Drafters: DFlash-2 (shared), DSpark, prompt lookup, `INK_SPEC` checks | **DONE (`M4` + `M4b` DFlash-2 Q4 + prompt lookup, Wave-8R+8S, Card 5 ABBA, Codex `xhigh` hardened):** Clean-room `b70-engine/src/models/inkling2_dflash2.hpp` (`b70::ink_df2`, `0` `inkling2/` includes, **`500/500` `.ze_info` kernels `0` failing / `0 B` spill** across all 7 families including `depth_mix` 238/238, `0` warnings, `0` faults): **0 ULP across ALL gates** (`s5`/`p300` 426/426, Haiku 64, Code 128, Long 3127+32, teacher-forced `M=2..8` 63/63, `FULL_VOCAB_PARITY_PASS`, `INK_DF2_Q8=1` fallback verified, plain `M=1` `104.9–105.6 tok/s`), **higher acceptance than Win #62 on ALL 4 workloads** (`Code128 5.12/4.43 -> 207.1 tok/s [0.919× W62]`, `Code256 5.06/4.60 -> 205.0 tok/s`, `Haiku 3.39/3.10 -> 164.1`, `Long 2.57/2.44 -> 119.4`, Q4 draft `26–29 ms`, `19.93 GiB` VRAM). Proceeding to `M5` (TP2/TP4)! |
| M5 | TP2 / TP4 (expert split, `tp_allreduce`), 2× Split+Pipe | **DONE (`M5` TP=1 / TP=2 / TP=4 exactness gate, Wave-8T, Opus `xhigh` + Codex `xhigh` hardened):** Clean-room multi-device `Inkling2Graph` + exact `SplitGate`/`SplitDown` in `shared/xe2_inkling_ops.hpp` (**`508/508` `.ze_info` kernels `0` failing / `0 B` spill**, `0` warnings, `0` faults across Cards 0–5, all 5 Codex P0 + 4 P1 + 3 P2 fixed): **0-ULP bit-exact** across **TP=1, TP=2 (Cards 4–5), AND TP=4 (Cards 0–3)** (`s5` 426/426 default & `INK_TP_MOE=1`, `p300` 426/426, `rows M=2..8` 63/63 `bad=0`, `Haiku 64`, `Code 128`, `Long 3127+32` plain & DFlash-2, `5.12` tok/check; TP=1 regression intact `104.9` plain / `207.0` DF2; TP=4 `110.17` plain / `216.43` DF2; TP=2 ABBA `0.71–0.88×` Win #62 — direct GPU P2P / head-split speed pass queued for `M8`!). |
| M6 | Wide B ≤ 32 + Ring9 admission | **DONE (`M6` exactness gate — standalone harness, Wave-8U, Opus `xhigh` + Codex `xhigh` hardened):** New clean-room `b70-engine/src/models/inkling2_wide.hpp` + wide multi-sequence SWA/full/conv section in `shared/xe2_swa_relpe.hpp` (`0` `inkling2/` includes/diff, `inkling2_graph.hpp` untouched; all 2 Codex P0 + 5 P1 + 2 P2 fixed; **`545/545` `.ze_info` kernels `0` failing / `0 B` spill**, `0` source warnings, `0` Card-5 GPU faults): **0-ULP bit-exact (`IDENTICAL`)** across 3,531 rows (`W = 1..32` + Ring9 wrap past `1,024` & `1,152` to `pos = 2,023`, 492 rows past 1,152) and 2,746 rows vs Win #62 (`W=1`: `102.7` vs `98.8` [`1.04×`], `W=4..8`: `0.95–0.96×`, `W=32`: `427.9` vs `624.1` [`0.69×`]). **Next (Wave-8V):** wire native `Inkling2Graph` + `Inkling2WideGraph` into `b70_engine.cpp` (real `build/arcane` cutover!) + direct GPU P2P TP2/TP4 + close Wide `W=16..32` (`428 -> 624+`) & `1× DF2` (`0.92× -> >=1.00×`) speed gaps! |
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

## Part 3 — Wave-8O Track B: M1 and M2a status (2026-12-06, card 5, base `ef3fa79de2`)

Card 5 only (`ZE_AFFINITY_MASK=5`), with the card-5 lock in `/home/steve/inkling-work/locks/card5.lock`. Nothing in
`inkling2/`, `qwen4_graph.hpp` or `xe2_gemv.hpp` changed, and `scripts/build.sh` was not run. Harness and bench files
live in `/tmp` and `/mnt/fast-ai/qwen4-work/ai/`. **Copy them into the repo before the next reboot** (list at the end).

### M1 — parity harness: done

`/mnt/fast-ai/qwen4-work/ai/run_ink2_m1_m2a.sh m1` runs the frozen Win #62 binary
(`b70-engine/build/arcane --inkling2-single`, model `Inkling-2-Mini-UD-IQ4_XS.gguf`) with `INK_DUMP` and diffs every
dump with `/tmp/ink2_parity` (426 tensors per step). It reports max_abs, ULP, and the first diverging tensor and index.

| check | result |
|---|---|
| check-exact card A (`s5`, 5-token prompt) vs gate baseline | 426/426 tensors bit-identical; max_abs 0, ULP 0, first diverging: none |
| check-exact card D (`p300`, 300-token step) vs gate baseline | 426/426 bit-identical; max_abs 0, ULP 0, none |
| run-to-run repeat, 1-token step (`t1` vs `t1b`) | 426/426 bit-identical |
| run-to-run repeat, 8-token step (`t8` vs `t8b`) | 426/426 bit-identical |
| sanity: planted 1-ULP flip (`ffn_inp-3`, index 777) | detected: 425/426, ULP 1, first diverging `ffn_inp-3` (777,0) |

Extra reference dumps for later milestones: `t1`, `t6`, `t7`, `t8`, `t64` (the first n tokens of p300), in
`/tmp/ink2_m1/`. All 9 dumps took 45 s.

Notes:
- `inkling2/scripts/on-card.sh` refuses to start while `/home/steve/dsv41-work/six.active` exists. That claim file is
  stale (written 2026-12-04 13:20; `dsv41-server.service` has been `failed` since). The harness takes the same per-card
  flock without that check. Remove the stale claim file, or have the check also test the service.
- Device link always prints four `Undefined function intel_sub_group_bf16_bf16_matrix_mad_k16 ...` warnings. These are
  the DPAS builtins, which IGC resolves at AOT time; Win #62's TUs print the same. They are not source warnings.

### M2a — `shared/xe2_nvfp4.hpp` (namespace `b70::nvfp4`): exact everywhere; prefill faster; decode still slower

Clean-room header (about 1,080 lines). It does not include anything from `inkling2/`.

**Arithmetic.** The exact Win #62 expert arithmetic:
- x is split into 3 bf16 parts.
- E2M1 × UE4M3 is decoded exactly to a bf16 (0x7F → +0, bit 7 of the scale ignored).
- c1 / c23 DPAS chains per 16-step segment; segments are folded in ascending order.
- Per-expert F32 scale is applied before the activation: SiTU (β 4, linear β 25), SwiGLU, or GeGLU.
- Down: ordered combine, `acc = v0; acc = acc + vk`. Out-of-shard experts are skipped before any of their bytes are read.

**Weight layout "NVT".** 16-row blocks, made of 4-step passes of 576 B:
- code word of step i, row n at `32i+n` (low) and `32i+16+n` (high); scale word at `128+n`;
- one pass = two sub-group block reads;
- `pack_tiles_host()` builds it from ggml NVFP4 rows, with the same size as the ggml tensor.

**API.**
- `pack_tiles_host`, `tile_words`, `alloc_workspace(q, max_tokens, top_k, n_exp, max_k, max_n)`, `free_workspace`.
- `launch_nvfp4_gemm(q, ws, Wt, X, Y, N, K, M, bias)`.
- `launch_nvfp4_moe_gate_up_act(q, ws, Wt, X, ids, escale, H, M, top_k, FF, K, ap, exp_lo, exp_hi, reuse_grouping)`.
- `launch_nvfp4_moe_down_reduce(q, ws, Wt, H, ids, wts, escale, out, M, top_k, E, FF, add_to_out, exp_lo, exp_hi, from_gate_up)`.
- TP shards are `[exp_lo, exp_hi)`.
- `from_gate_up = true` means H is exactly what the preceding gate_up wrote on this workspace. The down then reuses that
  grouping (prefill) or the gate_up's bf16 parts of H and its leader list (decode). The bench checks it is bit-identical
  to down from H alone.

**Paths (all produce the same bits).**
- **M = 1:** "leader" grouping inside the kernel (sub-group ballot over the step's slots); input split on the fly.
- **M = 2..8:** `SplitRowsK` splits the token rows once and builds the leader list. Then per-expert DPAS tiles with
  RC = 1/2/4/8 picked per expert. DPAS rows are independent, so a row's bits do not depend on RC.
- **M > 8:** grouping kernel → gather-split → RC 8 × 2-tile products → ordered combine.

**Kernel laws.** `grf_size<128>`, SG16, no `depends_on`, no type punning, 0 warnings under `-Wall -Wextra` (header and
bench, engine numerics flags).

| `.ze_info` audit (`/tmp/w8n_zeinfo_audit.py nvfp4`) | result |
|---|---|
| real-weight bench build (`/tmp/w8o_bench`, incl. the M = 1 sweep variants) | 34 `b70::nvfp4` kernels: 0 spill / private / scratch, all grf 128 / SIMD16 |
| microbench build (`/tmp/w8o_mb`, every instantiation incl. no-workspace paths) | 51 kernels: same, 0 failing |

**Real-weight parity vs Win #62** (`/tmp/bench_w8o_nvfp4`).
- Setup: Win #62's own production kernels from `inkling2/src` vs `b70::nvfp4`, on the real p0..p19 expert weights.
- Inputs: the M1 dumps' real `ffn_inp` rows, RMS-normed with `ffn_norm`, routed with the real router (bias + weights
  scale 8).
- Steps: t1 / t6 / t7 / t8 / t64 / p300.

| compared words | result |
|---|---|
| H (gate·up + SiTU per slot), 20 layers × 6 steps | 71,147,520 / 71,147,520 bit-identical |
| Y (down per slot) | 142,295,040 / 142,295,040 bit-identical |
| C (ordered combine; paired path and down-from-H-alone path) | 35,573,760 / 35,573,760 bit-identical |
| cross-M: rows of an M = 1/2/4/5/8/9/64 step vs the same rows in the M = 300 step (L0, L9, L19) | all bit-identical |
| TP shards [0,64) / [64,128) at M = 8 and 300 | in-shard H identical, out-of-shard untouched, combine = host ordered in-shard sum |
| dense `launch_nvfp4_gemm` M = 1/3/8/96 vs MoE Y rows (expert 13 down) | all bit-identical |
| microbench (random weights, M = 1..8, 16, 64, 300, shards, from-H): new layout vs the first version | all bit-identical |

**Card-5 speed vs Win #62** (host wall clock per application including launches, 4 real layers cycled, ABBA, median;
GB/s = nominal NVFP4 bytes of the distinct experts / time).

| M | Win #62 gate_up + down µs | ours µs | Win #62 time ÷ ours (>1 = ours faster) | Win #62 gate_up / down µs | ours gate_up / down µs | distinct experts | weight GB/s Win #62 / ours |
|---|---|---|---|---|---|---|---|
| 1 | 73.7 | 86.0 | 0.86× | 47.1 / 24.5 | 54.6 / 30.5 | 8.0 | 486 / 417 |
| 6 | 257.9 | 293.1 | 0.88× | 170.5 / 96.9 | 189.3 / 114.6 | 30.0 | 521 / 458 |
| 7 | 294.0 | 338.7 | 0.87× | 194.5 / 109.0 | 220.7 / 127.6 | 33.8 | 514 / 446 |
| 8 | 312.7 | 363.8 | 0.86× | 206.3 / 113.7 | 237.8 / 132.6 | 35.8 | 512 / 440 |
| 64 | 3,051.1 | 1,277.3 | **2.39×** | 1,950.2 / 977.6 | 833.8 / 477.4 | 98.8 | 145 / 346 |
| 256 | 4,236.9 | 2,636.6 | **1.61×** | 2,736.0 / 1,266.6 | 1,738.5 / 966.3 | 121.5 | 128 / 206 |
| 300 | 4,387.1 | 2,954.4 | **1.48×** | 2,848.8 / 1,324.0 | 1,954.0 / 1,084.4 | 122.8 | 125 / 186 |

Across six runs during the day, the M = 1 pair spread over 86-92 µs while Win #62 stayed at 73.7-75.1 µs. M ≥ 6 rows
moved by less than 2 %.

Accounting:
- Win #62's M = 1 "down" is `down_tail`, which also does the fused `ffn_tail` work.
- At M ≥ 2 Win #62's down excludes the combine (its `ffn_tail` does it); ours includes `CombineK`.
- The inputs are RMS-normed `ffn_inp` rows, not the engine's depth-mixed fx. Speed does not depend on the values.

**Verdict.** M2a passes its parity gate. It fails plan rule 2 at decode sizes:
- M = 1 is about 14-19 % slower than Win #62 (0.81-0.86× over the runs);
- M = 6..8 is about 12-14 % slower;
- prefill is 1.5-2.4× faster.

Until decode matches, the M3 graph must not route M ≤ 8 through this header. Either keep Win #62's decode kernels for
those sizes, or close the gap first.

**Why decode is slower, as far as measured.**
1. **Bytes.** Win #62's certified `SEP_PACK` format stores each 16-row × 16-step group's scale bytes as a base plus
   4/5/6/8-bit residuals (`inkling2/src/xmx_nvfp4_scale_pack.hpp`). That is 4.25-4.5 bits per weight depending on each
   group's width, against our 4.5: up to 5.6 % fewer bytes on the memory-bound path. The real tensors' width mix was
   not measured here.
2. **Same decode.** Win #62's B-operand decode (`DecPP`) is the same instruction sequence as ours, so the decode itself
   is not the difference.
3. **Launch structure.**
   - M = 1: Win #62 fuses the down with the combine and FFN tail (`down_tail`). Ours runs gate_up, then down, then
     `CombineK`.
   - M = 6..8: Win #62 uses SLM-staged kernels (`slmgu1`, `small3_slm_dn`).

**Levers tried and closed.** Measured on card 5; random-weight microbench unless marked "real".

| lever | outcome |
|---|---|
| register prefetch of the next pass | kept at M > 1; off at M = 1 gate_up |
| L1 prefetch | slower |
| step-ahead A loads | slower |
| fewer workers per segment set | M = 1 gate_up: 3 workers taken (best real pair, 88.3 vs 90.3 µs); 2 and 4 workers 30-45 % slower |
| one-worker down at M = 1 | faster alone (24 vs 28 µs), but 2-4 µs slower right after the gate_up on real weights; not taken |
| two blocks per sub-group (BS 2) | taken for down at M ≥ 2; gate_up stays at BS 1 |
| BS 4 | spills (153 B) / slower |
| compact A pitch | no gain |
| minimum RC 2 | no gain |
| block-read weights (v1 → NVT layout) | taken: M = 4..8 1.3-1.8× faster than the first version |
| prefetch off for the M = 8 list-path down | about 2 % (microbench); not taken without a real-weight check |

The random-weight microbench mis-predicted the M = 1 real-weight pair by about 8 µs, so only real-weight results decide.

**Next levers, in order.**
1. A scale-residual format of our own (or adopt `SEP_PACK` bytes behind the NVT reader), certified lossless per
   tensor like Win #62's.
2. M = 1: fuse the down with the ordered combine (one launch fewer, and no `y` round trip).
3. M = 6..8: SLM-staged A operands.
4. If these do not reach parity: rule 2. Port `nvgu_m1::K9_9SG`, `slmgu1` and `small3_slm_dn` into `shared/` as they
   are, and keep this header for prefill and for other models (LFM3 / Q1).

The LFM3/Q1 smoke test in M2a's gate is not run yet.

**Files to copy into the repo** (all outside the repo now):
- `/tmp/ink2_parity.cpp` (M1 diff tool, `g++ -std=c++20 -Wall -Wextra`);
- `/mnt/fast-ai/qwen4-work/ai/run_ink2_m1_m2a.sh` (M1 + M2a driver);
- `/tmp/bench_w8o_nvfp4.cpp` + `/tmp/w62_ref.hpp` + `/tmp/build_bench_w8o.sh` (real-weight parity and speed vs Win #62;
  `BENCH_PARITY`, `BENCH_SPEED`, `BENCH_M1SWEEP`);
- `/tmp/mb_nvfp4.cpp` + `/tmp/xe2_nvfp4_v1.hpp` (random-weight microbench vs the first version);
- `/tmp/mb_m1.cpp` / `/tmp/mb_m8.cpp` (variant sweeps);
- `/tmp/w8n_zeinfo_audit.py`.
