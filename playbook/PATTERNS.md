# Optimization Patterns (Hardware- and Model-Agnostic)

Curated, reusable patterns grouped by bottleneck class. Principles here apply across model families and accelerators; specific silicon ceilings, cache sizes, launch costs and toolchain caps live in the hardware layer ([`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md)), never duplicated as per-bullet tables here.

How to use: profile first to classify the active bottleneck, pick a pattern whose preconditions match, gate with an A/B rollback switch and a bit-exact (`0-ULP`) or explicitly labeled lossy contract, and confirm on live end-to-end workloads rather than standalone microbenchmarks alone.

## 1. Bandwidth-Bound Decode

### Weight-Amortized Multi-Row Decode / Small-Batch GEMV
- **Mechanism:** Unpack each weight block once into registers and reuse it across multiple activation rows (or verify tokens), issuing enough independent wide loads in flight per SIMD lane to cover DRAM latency instead of one thread per output row.
- **When it wins:** Single-slot decode and small-batch speculative verify where weight traffic dominates and arithmetic intensity per weight byte is still far below the compute roof.
- **Preconditions / Cost:** Per-row reduction order and accumulator mapping must stay fixed for `0-ULP`; larger row tiles raise register pressure and must be gated by shape (`M` buckets) so small `M` does not regress.
- **Known failure modes:** Naive one-thread-per-row loops stall on load latency at roughly half the DRAM read ceiling; over-wide tiles spill registers or serialize unpack and lose to simpler kernels.
- **Example reference:** Muse Wave-2AA `SimtXmxQ80M8` and Wave-2AB `SimtXmxAhead` Mode 1/2 (`results/muse-glimmer-1x-wave2ac.md`, `notes/2026-12-06-master-tracker-and-north-star.md`); calibration baseline in [`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md).

### Lossless-Friendly Layout Repack at Load Time
- **Mechanism:** Convert packed/quantized weights once during load into an interleaved, SIMD- or block-load-friendly layout (paired low/high nibbles, pre-split high bits, aligned block strides) so hot kernels do pure contiguous loads and cheap shifts.
- **When it wins:** Decode and narrow verify kernels spend a large fraction of time unpacking scales/codes or issuing strided gather loads.
- **Preconditions / Cost:** Extra load-time CPU work and possible repack buffer during load; version every new layout in cache/host-cache keys and free staging buffers before serving.
- **Known failure modes:** Repack that pads rows wastefully inflates DRAM traffic; unversioned layout changes silently alias old cached buffers.
- **Example reference:** Muse Wave-17A / 17C packed tile layout (`notes/2026-12-06-master-tracker-and-north-star.md`); Wave-2AB split nibble unpack (`arcane/src/models/muse_glimmer_kq_int8.hpp`).

### Collapse Tiny Launch Chains into One Kernel or One Wait
- **Mechanism:** Fuse sequential elementwise, norm, activation, routing or small recurrent spans into a single launch (or submit batched work with one event dependency instead of per-kernel host waits) so fixed host-submit and inter-kernel gaps are paid once.
- **When it wins:** Decode steps composed of many microsecond-scale kernels where sum of launch gaps rivals GPU execution time.
- **Preconditions / Cost:** Keep fused register and SLM footprints small; use event-based cross-stage overlap rather than serial `queue.wait()` chains. Check burst cost and GPU gap against hardware ceilings before fusing compute-heavy stages.
- **Known failure modes:** Over-fusion inflates live registers past the GRF ceiling or creates giant serial kernels that lose occupancy; submitting N kernels still pays per-kernel GPU gaps even if host submits are batched.
- **Example reference:** Qwen4 Wave-41 batched 1-launch `gdn_step` (`results/qwen4-wave41.md`); DeepSeek Wave-30E 7→1 launch fusion (`notes/2026-12-06-master-tracker-and-north-star.md`).

## 2. Compute / Cache-Bound Prefill

### Route Medium and Wide `M` onto Staged XMX / Matrix-Unit Tiles
- **Mechanism:** Convert weight and activation tiles into matrix-unit (BF16/FP16 or INT8 DPAS) fragments with SLM/block-2D staging and multiple concurrent accumulators (`MT`/`NT` tiles, `KC` inner blocking), replacing scalar FMA loops once `M` exceeds GEMV territory.
- **When it wins:** Prefill and wide speculative verification (`M >= 8..16`) where vector FMA units saturate long before matrix units do.
- **Preconditions / Cost:** Use `MT` tiers by shape (`MT=4` only for narrow-`K`, aligned multi-row bands; smaller `MT` for wide-`K` or narrow bands); matrix-unit tree changes are `0-ULP` only if the DPAS/reduction order matches the oracle, otherwise label precision explicitly.
- **Known failure modes:** Unstaged matrix kernels cap far below peak compute because operand loads bottleneck; one tile config shipped for all widths wins `wo` yet regresses `gate_up`.
- **Example reference:** Qwen4 Wave-40 wide-verify XMX (`results/qwen4-wave40.md`) and Wave-42 wide PLE BF16 XMX (`results/qwen4-wave42.md`); Muse Wave-2AD `ExactTeam` consumer loops (`results/muse-glimmer-1x-wave2ad.md`).

### Consumer-Loop Reorganization with Independent Interleaved DPAS Chains
- **Mechanism:** Keep the exact staging, SLM layout and per-accumulator DPAS/FMA sequence unchanged, but hoist weight/scale fragments out of inner loops, load each weight piece once for all row tiles and each activation tile once per column pair, and interleave independent accumulator chains to hide matrix-unit latency.
- **When it wins:** Prefill GEMMs already using matrix units but bottlenecked on operand re-loads and dependent accumulator chains.
- **Preconditions / Cost:** Must use compile-time unrolled row/column indexing and verify `memcmp` parity (`0-ULP`) across band remainders, odd offsets and padded tails; `lsc_load_2d` multi-block strides require `K` alignment guards.
- **Known failure modes:** Uniform consumer variants across all quant/shape buckets regress wide `gate_up` while winning `wo`/`qkv_gate` — always ship per-bucket opt-in/out switches (`Q5_V3`, `Q6_V3`) after live bucket profiling.
- **Example reference:** Muse Wave-2AD V3 and Wave-2AE `Q5_V3` rollback result (`results/muse-glimmer-1x-wave2ad.md`, `results/muse-glimmer-1x-wave2ae.md`).

### Keep Hot Recurrent / Working Slabs in L2 and Cut Intermediate VRAM
- **Mechanism:** Reorganize recurrent state or KV-like slabs into compact rings (e.g., 2-slab double-buffered rings) and split monolithic per-head state into narrow slabs that fit inside the L2 cache plateau, updating state with one fused pass per token span.
- **When it wins:** Linear-attention / gated recurrent / state-space layers and mixing stages whose step time is dominated by repeated DRAM reads/writes of state slabs and many tiny launches.
- **Preconditions / Cost:** Respect replay/snapshot boundaries for speculative rollback (bounded span lengths, validated replay offsets); VRAM savings can then fund wider serving slots.
- **Known failure modes:** Oversized rings spill out of L2 into DRAM; slab stride/alignment mismatches silently corrupt non-contiguous rows unless guarded by `max_pos` and stride assertions.
- **Example reference:** Qwen4 Wave-41 wide `DC-GDN` 2-slab ring + batched step (`results/qwen4-wave41.md`); Wave-42 batched wide QSA (`results/qwen4-wave42.md`).

## 3. Speculative Decoding

### Target-Verified Tree Drafting with Confidence-Guided Pruning
- **Mechanism:** Propose a tree of candidate continuations from cheap draft passes, prune branches below a confidence margin, and verify the packed tree in one target-model pass that accepts only target-approved prefixes.
- **When it wins:** Predictable spans (code structure, math derivations, repetitive templates) where acceptance depth exceeds single-chain draft depth and target verify is not yet compute-saturated.
- **Preconditions / Cost:** Verification must use the unchanged target distribution/greedy rule for lossless output; bound tree width by verify `M` buckets that have fast matrix/GEMV paths, not just by tree coverage.
- **Known failure modes:** Wide trees inflate verify `M` into slow kernel regimes and hurt prose/low-entropy-mismatch workloads; non-lossless KV or sampling shortcuts break `0-ULP` claims if applied to Lossless mode.
- **Example reference:** DeepSeek Wave-30D DICE child expansion and Muse DDTree Lossless `df2_ll_s15` bit-exact runs (`notes/2026-12-06-master-tracker-and-north-star.md`, `results/muse-glimmer-1x-wave2ad.md`).

### Draft-Skip / Window Bypass on Verbatim or High-Confidence Spans
- **Mechanism:** Detect windows (copy spans, repeated n-grams, high-confidence local predictions) where drafting is unnecessary, copy candidate tokens directly and run only the target verify pass; fall back to normal drafting outside eligible windows.
- **When it wins:** Copy-heavy, retrieval/self-similar and long-repetition prompts where drafter runs add latency but little extra acceptance over direct proposal.
- **Preconditions / Cost:** Every bypassed token must still be verified by the target model; maintain hysteresis (`stay_len <= enter_len`), gear/mode eligibility checks and a `--spec` cap override so bypass cannot hijack other modes.
- **Known failure modes:** Ungated bypass in non-eligible modes or sampling gears changes outputs; sticky bypass state after an empty match (`count < 1`) wastes steps.
- **Example reference:** Muse Wave-2AE `WindowBypassPolicy` (`B70_MUSE_PL_BYPASS`, default `0`) — lossless, `100%` `0-ULP` bit-identical (`results/muse-glimmer-1x-wave2ae.md`).

### Uniform-Quant `M=16` Draft-Depth Policy Parity Isolated from Mixed-Quant Flags
- **Mechanism:** Extend a profitable draft-depth override (e.g. Balanced `K=15` for `M=16` verification, normally enabled for mixed `Q5_K`/`Q6_K`/`Q8_0` targets with int8 matrix paths) to a uniform low-bit target (`uniform Q4_K`) by giving it its **own** post-load eligibility predicate (`bal_m16_q4k_`: uniform quant + packed VNNI matrices present + int8 path on + `min_m <= 16` + `verify_chunk_width >= 16`) rather than folding it into the shared mixed-target flag (`has_kq_or_q8p_target_`). Explicit `--spec` and adaptive/custom spec-depth environment settings still take precedence, with a single env rollback switch.
- **When it wins:** Speculative draft models whose `M=16` verification cost on a uniform quantized target is nearly flat relative to narrower verify, where forcing narrow Balanced depth (`6,3,15`) underutilizes the matrix/int8 verify tiles. Lifts both greedy and sampled decode throughput at zero extra VRAM.
- **Preconditions / Cost:** Keep `verify_chunk_width >= 16` so `M=16` verify is never split into narrow chunks that lose the matrix-unit amortization; keep the new predicate **separate** from flags that also gate unrelated features (Lossless adaptive depth, wide Q8 KV layouts) so a decode policy change cannot silently flip memory layouts or precision paths.
- **Known failure modes:** Overloading `has_kq_or_q8p_target_` leaks uniform `Q4_K` into Lossless adaptive-depth or wide-Q8-KV eligibility; skipping `verify_chunk_width >= 16` splits verify into slower sub-tiles; overriding explicit `--spec` user choices.
- **Example reference:** Muse Wave-2AI `bal_m16_q4k` on `UD-Q4_K_XL` Balanced — live ABBA `+19.72%` greedy mean (`140.39 → 168.07 tok/s`), `+25.0%` code, `+16.06%` sampled `topk0`, `+15.93%` sampled `topk64`, `0 B` extra VRAM, isolated from `has_kq_or_q8p_target_` (`results/muse-glimmer-1x-wave2ai.md`).

### Survival-Weighted, Measured-Cost Draft Depth Control
- **Mechanism:** Estimate expected kept tokens from the survival product of conditional accept probabilities (`surv *= p_acc[j]`, `E[kept] = 1 + Σ surv`) and divide by measured `(draft_ms + verify_ms)` per gear, with exploration for unmeasured gears and hysteresis before switching.
- **When it wins:** Regimes where verify cost genuinely rises with `K` (compute-bound verify, large batches or long KV) and acceptance rate varies by domain.
- **Preconditions / Cost:** Clamp `p_acc` to `[0,1]`, reject non-finite or negative timings before updating EMAs, and inspect the measured cost-vs-`K` curve first: on DRAM-flat verify (`K` barely changes ms), keep fixed large `K` instead.
- **Known failure modes:** Summing conditional probabilities without survival overvalues deep tokens; shrinking `K` on DRAM-flat models cuts accepted tokens per step while saving almost no verify time.
- **Example reference:** Muse Wave-2AE `StepKCalib` (`B70_MUSE_STEPK_CALIB`, default `0`) and survival fix (`results/muse-glimmer-1x-wave2ae.md`).

### Screened Low-Bit Full-Vocab Shadow Head + Per-Band Exact Rescore
- **Mechanism:** Build a compact low-bit copy of the LM-head weights in a separate-plane aligned K-major layout (group centroids/scales in plane 0, packed codes in plane 1); compute approximate logits with quantized activations using `q` DPAS (closing each tile once via `sum(x)` with zero per-element ALU correction), pick the best band per partition by `band_max`, hand the top `16×` candidate count over in L2, and run exact target-weight DPAS rescore per band — exploiting cache-line amplification (`16×` more exact candidates reloaded from already-fetched lines at `0` extra DRAM bytes).
- **When it wins:** Speculative draft heads whose full-precision LM projection over a large vocabulary is a large per-step latency/DRAM bottleneck, especially where a fixed static shortlist (`TOPK=k`) overfits frequent tokens and collapses on out-of-distribution prompts.
- **Preconditions / Cost:** Persistent shadow copy costs extra VRAM (`~0.18–0.36 GB` for a 202K-vocab head at 1–2 bits); Lloyd-Max optimal-level quantization beats absmax on scale MSE and lifts recall at 1–2 bits; exact band rescore must run on the unchanged target weights and verification must remain target-model greedy (`100%` `0-ULP` in Lossless mode). Screening only selects which tokens get exact logits — never skip exact target verification for tokens outside the shadow candidate set unless the mode explicitly allows lossy drafting.
- **Known failure modes:** 1-bit screening has lower top-16 recall under sharper logits scaling (`alpha` high), causing Balanced arms to lose accepted tokens if `sh2` is forced where `sh1` wins; scattered gather-rescore can be slower than contiguous band-DPAS rescore despite fewer rows; static `TOPK` shortlists look good on standard prompts yet regress OOD throughput badly.
- **Example reference:** Muse Wave-2AF `B70_MUSE_DF2_SHADOW_HEAD=1|2` (`Q2_SYM128` `1.933x`, `Q1_SYM256` `2.846x` standalone; Lossless `0-ULP`, OOD `+1.56%` to `+4.09%` with zero OOD collapse vs closed `TOPK=1`) (`results/muse-glimmer-1x-wave2af.md`).

## 4. Attention & Long Context

### Paired SIMD Folds and Compact Quantized KV Paths with Honest Mode Scoping
- **Mechanism:** Restructure softmax/V-quant reductions into paired wide SIMD folds to cut reduction passes, or use quantized KV (`q8_0`/INT8 DPAS or packed FP4) with hybrid host-resident embedding/prefix tiers to stretch context length per GiB of VRAM.
- **When it wins:** Long-context prefill/decode where attention read traffic and KV VRAM footprint exceed L2 capacity and KV bytes dominate bandwidth.
- **Preconditions / Cost:** Changed reduction trees and 8-bit/FP4 KV are **lossy** relative to FP16 reference: ship them only in Speed/Balanced `--kv q8_0`/FP4 paths, keep full-FP16 Lossless untouched and report them as compressed-KV results (never as full-16-bit headline KV).
- **Known failure modes:** Calling a re-associated fold or compressed KV `0-ULP` against the old tree; FP16 Q/K overflow on outlier logits unless Q is clamped before cast/DPAS.
- **Example reference:** Muse Wave-2AB `FA2-128` S8 V3 (`results/muse-glimmer-1x-wave2ac.md` scope/tests) and DeepSeek Wave-31 FP4 KV (`CURRENT.md`, `docs/XE2_BMG_HARDWARE_LAWS.md` clamp rule).

### Batched Multi-Row ESIMD / Split-K Attention and Sparse Context Cones
- **Mechanism:** Replace one-token-at-a-time decode attention loops with batched multi-row split-K/split-Q ESIMD kernels that share KV reads across head groups and write partials once; in non-lossless modes, prune KV blocks with a causal/row-cone visibility mask.
- **When it wins:** Wide-slot serving and speculative verify at long context where serial per-token attention launches and repeated KV streams dominate step time.
- **Preconditions / Cost:** Keep attention SLM working set per WG small (well under SLM occupancy cliffs) and rely on registers/L1 for streaming KV tiles rather than staging all K/V into SLM; cone pruning belongs only to Balanced/Speed with canary/needle gates.
- **Known failure modes:** Cooperative K/V-in-SLM attention triggers per-thread memory buffers and occupancy loss (`~0.5–0.6x` speed); causal-cone or mask edge bugs at `pos=0` / `smax==0` produce empty softmax rows (guard `sum > 0`).
- **Example reference:** Qwen4 Wave-42 batched wide QSA ESIMD (`results/qwen4-wave42.md`); DeepSeek Wave-36/38 causal/row-cone (`CURRENT.md`); killed KSLM in `results/muse-glimmer-1x-wave2ad.md`.

### Causal-Safe Fused Rotary + Projection Handoffs
- **Mechanism:** Fuse position-dependent rotary/packing directly with projection or attention input staging and write output in the exact dtype/layout consumed by the next attention stage, eliminating intermediate global-memory round trips.
- **When it wins:** Attention projections followed immediately by rotary, packing or layout transpose where intermediate tensors are bandwidth-bound but small.
- **Preconditions / Cost:** Alignment checks (`8B`/`16B` vector stores), `max_pos`/position bounds checks, and strict preserve-or-clear semantics when a fused mode is toggled off mid-session.
- **Known failure modes:** Plain-mode fallback retaining stale buffer bits after toggling fused attention off; unguarded pointer alignment on odd head dimensions.
- **Example reference:** DeepSeek Wave-29M direct `FP16` `wq_b + RoPE → MLA` handoff (`CURRENT.md`); Qwen4 Wave-42 fallback bit-retention fix (`results/qwen4-wave42.md`).

### Match Attention Quant Paths to Both Target-Quant Admission and Error Budget
- **Mechanism:** Gate fast quantized attention sub-paths on the same predicate that enables their KV DPAS arithmetic (e.g. Q8 `s8` DPAS enabled only when target weights are admitted to the `s8` path, `q8_kv_s8_dpas_ && !target_all_q4k_`), and evaluate Q-quantization variants (`FA2-128 Q8 I8Q`, `kI8Q`) against both stage time and relative L2 error budget before choosing opt-in vs default.
- **When it wins:** On Q8-KV Speed-mode prefill (`65K–131K`), packing Q to signed 8-bit alongside Q8 K/V cuts Q SLM per WG in half (`16 → 8 KiB`) and improves live prefill throughput (`+1.95%` at `65K`, `+3.19%` at `131K`, attention `-6.70%`) with full needle retrieval on that compressed-KV path.
- **Preconditions / Cost:** Compressing Q raises numeric error (`relL2=7.4e-3` vs V3 `4.7e-3`, worse under outlier dimensions) even where the KV path is already compressed — keep such kernels behind an explicit default-off opt-in flag (and never on full-FP16 Lossless KV) unless the owner approves the lossy default. Also measure target-quant admission separately: uniform `target_all_q4k_` disabling Q8 `s8` DPAS caused a `1.58x` E2E `131K` prefill gap (`825` vs `1305 tok/s`) on identical hybrid KV layout.
- **Known failure modes:** Benchmarking a Q8-attention variant with Q8 `s8` DPAS off (masking or faking its benefit); shipping a higher-`relL2` Q8 kernel as default because standalone microbenchmarks pass.
- **Example reference:** Muse Wave-2AH `B70_MUSE_FA2_Q8_S8_I8Q` live ABBA and `target_all_q4k_` Q8 `s8` gating (`results/muse-glimmer-1x-wave2ah.md`).

## 5. Systems, Loading & 0-ULP Verification

### Register-Only or Direct-Ring Indexing Without Host Bounce Buffers
- **Mechanism:** Read drafter/lookup tables directly from device-resident ring buffers or embed compact tables directly in kernel scope instead of copying candidates/indices through host-pinned staging or repeated full-vocab gathers.
- **When it wins:** Draft head, embedding gather and expert-routing lookup stages that touch a tiny subset of a large table per step.
- **Preconditions / Cost:** Guard host-memory budget before any zero-copy host-USM gather (fit within free RAM and check PCIe latency vs compute saving — large tables on small-RAM hosts are a NO-GO); keep exact greedy tie-breaking.
- **Known failure modes:** Oversized host tables exhaust RAM or trigger swap stalls; host-sync gather per draft step costs more PCIe latency than it saves in GPU compute.
- **Example reference:** DeepSeek Wave-30F `DsparkRingKeys` direct ring read and Wave-30C TP vocab-row sharding (`CURRENT.md`); host-USM `<=4 GiB` rule (`CURRENT.md` Wave-42 backlog).

### Coalesce Small H2D Metadata Tables into One Staged Pageable Upload
- **Mechanism:** Pack many small host-side metadata arrays (per-patch/per-tile offsets, sizes, strides, masks — e.g. 13 tiny descriptor arrays) into one contiguous aligned host staging block on the CPU, then issue **one** H2D copy per batch/frame into a single device buffer (slicing pointer views on device) instead of issuing N separate `memcpy`/queue upload calls.
- **When it wins:** GPU pre-processing or encoder pipelines dominated by fixed per-transfer submission and pageable-staging latency rather than payload bytes — tables totaling a few KiB to a few hundred KiB pay N fixed launch/DMA setup costs when sent separately, versus ~1 setup cost when coalesced. A coalesced **pageable** upload captures almost all of this win without needing pinned host allocations.
- **Preconditions / Cost:** Compute the exact total byte count and per-table byte offsets on the host, keep 4B/16B alignment per table inside the packed block, and verify bitwise equality of every uploaded table view against the separate-transfer baseline (`exact=N/N`). Free or reuse the staging block per call so steady-state VRAM cost does not grow.
- **Known failure modes:** Reaching for a pinned-staging ring to fix small-table latency before trying simple packing (pinned rings add allocation-failure modes and can lose to plain coalesced pageable copies at larger table sizes); unaligned packed offsets causing misaligned scalar loads on device.
- **Example reference:** Muse Wave-2AI vision coalesced H2D metadata tables (`muse_glimmer_vision_host.hpp`) — 13 separate H2D transfers `319.6–339.6 us` reduced to one pageable upload `13.2–48.1 us` (**`7–24x` faster** shipped pageable path, `exact=3/3` across 64/4,096/16,384 patches, `0` new kernels) (`results/muse-glimmer-1x-wave2ai.md`).

### Bit-Exact Reduction Reordering via Layout Transposition, Not Tree Changes
- **Mechanism:** Map rows to SIMD lanes with a temporary SLM transpose (or hold multiple token rows of one weight lane in registers via transposed 2D loads and broadcast decoded weight/scale scalars across tokens, or keep an `H×K` / `H×D` register tile so one key load serves multiple heads with scalar weight broadcasts), so the per-output floating-point reduction tree and DPAS order stay identical while memory access patterns become coalesced and parallel (register-only with zero SLM/barriers when the inner tile fits registers).
- **When it wins:** Quantized GEMV/verify, lossless attention, and lossless prefill kernels that must remain `0-ULP` against a fixed scalar/FMA or lane-tree reference but suffer from strided per-lane loads, repeated weight/key decoding, or poor ILP.
- **Preconditions / Cost:** Explicit `+ 0.0f` canonicalization of outputs only when the reference itself canonicalizes (preserve `-0.0f` when matching an uncanonicalized reference such as `acc * inv`); preserve exact FMA or separate `mul+add` operand rounding (on ESIMD/VC, use inline vISA `mul` when `-ffp-contract=off` still contracts into `mad`, and enable `denorm_allow` IR attr when matching SPMD denormals); explicit `es::properties{es::alignment<4>}` on 4-byte-strided scalar `slm_block_store<float, 1>`; tight `lsc_load_2d` surface bounds (`height - 1` on narrow tail panels); verify odd block-byte strides (e.g., 210 B) and underflow/subnormal inputs.
- **Known failure modes:** Assuming SIMD `simd` reduction equals scalar left-to-right order (it does not — verify halving tree matches); guarding `+ 0.0f` on only one mode (or adding it when the reference retains `-0.0f`) breaks `-0.0f` parity; relying on implicit 16 B alignment for scalar SLM stores; unaligned multi-block loads across odd byte strides read past tile boundaries.
- **Example reference:** Muse Wave-2AB `Mode=2` SLM transpose back to original halving tree and Wave-2AA/2AC `+ 0.0f` fixes (`results/muse-glimmer-1x-wave2ac.md`, `CURRENT.md` Wave-2AB); DeepSeek Wave-43 `LlPfFastQ6Kernel` 16-token transposed 2D-load Q6_K prefill (`results/deepseek41-wave43.md`); DeepSeek Wave-44 `mla_v4` 8-head register-tiled ESIMD Lossless MLA (`results/deepseek41-wave44.md`).

### Universal Quant Admission and `const_sm` Tile-Packing Exactness
- **Mechanism:** Separate quant admission (a per-arch allowlist mapping each GGUF tensor role — projection, embedding, draft head — to its supported dequant/VNNI/tile-packing path, rejecting unsupported types cleanly per target backend) from tile constant packing. For block-scaled formats with zero-point/min terms, precompute per-block scale/min constants (`d*s` and `-(dmin*m)`) in exact FP32 at pack time so the inner product loop consumes packed weights and precomputed FP32 constants without changing the per-element multiply/accumulate order.
- **When it wins:** Shipping mixed-quant or unfamiliar GGUF checkpoints (dozens of tensor quant types) where per-tensor-type ad-hoc fallbacks block loading, or where VNNI/DPAS inner loops repeatedly recompute scale/zero-point products. Precomputing `const s/m` removes per-tile FP32 multiplies while staying `0-ULP` against the unpacked scalar reference.
- **Preconditions / Cost:** Never silently substitute a neighboring quant format or approximate integer requantization at admission — reject unsupported `(arch, role, ggml_type)` tuples explicitly and unit-test the exact admitted/rejected histogram on both primary and reduced-feature backends. Precomputed `s/m` products must use the exact same FP32 operands and rounding as the reference (`d*s` and `-(dmin*m)`, no fused reassociation that alters bits), guarded by a `0` rollback env switch and verified by `0-ULP` golden SHAs and Lossless speculative token-ID parity (`df2_parity`).
- **Known failure modes:** Unadmitted draft-side quant types (e.g. `Q2_0` in mixed I-quant drafter inputs) crashing or silently falling back unless the draft unpacker is extended too; repack paths assuming a single uniform quant for the whole model and mishandling heterogeneous per-layer mixes; Xe-LPG or narrower SIMD targets needing stricter admission subsets than full desktop/server SKUs.
- **Example reference:** Muse Wave-2AG `GGML_Q2_0` drafter admission (`+7` lines) and `B70_MUSE_TARGET_CONST_SM=1` (`VNNI packed matrices: 417, const s/m: 417`, `df2_parity=True`, `O mode` exact) (`results/muse-glimmer-1x-wave2ag.md`).

### Extract the Final User-Visible Reply Channel Before Quality Grading
- **Mechanism:** In multi-channel chat formats where the model emits private reasoning (e.g. `to=self<|message|>...`) followed by the user-facing answer (`to=user<|message|>...<|eom|>`), extract the last user-channel segment (splitting on `to=user<|message|>` from the right and stripping `<|eom|>`/`<|start|>` terminators) before running JSON/schema validators, exact-match checks, or NIAH needle comparison. Return empty string if only private reasoning is present with no user reply.
- **When it wins:** Reasoning/agentic models evaluated on structured tool-call outputs or long-context needle retrieval where private chain-of-thought quotes instructions, schemas or even the needle itself before the final answer.
- **Preconditions / Cost:** Keep raw generation text and token IDs in receipts alongside extracted reply for auditability; never use reply extraction to hide truncation or missing answers (a missing `to=user` block must fail closed, and `max_tokens` must be sized to allow reasoning plus final answer).
- **Known failure modes:** Grading raw text or fixed-length `reply_preview` slices scores correct answers as invalid JSON (`1/6` instead of `6/6`) or misses a needle located after a long private thought block — producing false model-quality regressions that waste GPU debugging campaigns.
- **Example reference:** Muse Wave-2AG `extract_user_reply()` in `bench_muse_suite.py` (`toolcall` `json_valid/schema_pass` `1/6 → 6/6`, NIAH `reply_preview` `BLUE-FALCON-7429`, zero model weight/kernel change) (`results/muse-glimmer-1x-wave2ag.md`).

### Dual-Audit, `.ze_info` + ELF Spill Audit and Live ABBA Rollback Gates
- **Mechanism:** Gate every kernel wave on (a) CPU/GPU property tests across odd shapes, bands and rollback env combinations, (b) AOT binary audit (`.ze_info` + `ocloc` stderr + raw ELF `per_thread_memory_buffers`), (c) independent read-only code audits and (d) live alternating baseline/candidate ABBA (`0→1→1→0`) with per-bucket timers and output SHA checks.
- **When it wins:** Any performance kernel or policy change where microbenchmark gains can be reversed by live cache state, and regressions must be isolated to a bucket in minutes.
- **Preconditions / Cost:** Ship each feature behind its own env rollback switch; fail fast on kernel journal fault signatures; check new GPU fault counts are zero and golden SHAs match on all ABBA arms.
- **Known failure modes:** Checking `spill_mem_size` alone misses per-thread memory buffers (`tb > 0` / `ptmb=True`) and private-memory promotion; standalone microbenchmark wins cancel out or invert live without bucket timers and rollback switches.
- **Example reference:** Muse Wave-2AC/2AD/2AE receipts (`results/muse-glimmer-1x-wave2ad.md`, `results/muse-glimmer-1x-wave2ae.md`); Qwen4 Wave-40–42 raw ELF `PTMB` checks (`results/qwen4-wave40.md`, `results/qwen4-wave42.md`); model-based stage budgets in `data/inference-results/README.md`.

### Modal-Epoch Key-Bit Partitioning, Range Sanitization and Aggregate Cache Telemetry
- **Mechanism:** Pack a monotonically advancing modality/generation counter (e.g. `vision_epoch`) into reserved upper bits of a host prefix-cache key (`decode_wire_req` bits `[2..31]`, reserving `0` for text-only and preserving low format bits), and advance it when the vision projector changes instead of wiping the whole cache. Clear the cache only on counter wrap (`next_ep <= epoch`) to prevent aliasing, sanitize lookup tokens by their fixed reserved ID range (`[kPictureTokenId0, 1<<30)`) independent of evictable table residency, and compute oversize admission/warnings on the aggregate snapshot total (`rank0_total = target + df2`, plus per-rank sums) against the configured budget.
- **When it wins:** Multimodal prefix caches where a new image must not collide with cached visual tokens, but must also not discard valid text-only prefix entries; and host-cache budget guards that must predict skip behavior accurately before allocating or saving multi-GiB snapshots.
- **Preconditions / Cost:** Reserve and mask bits so epoch values never collide with existing flag bits; bound wrap handling with an explicit clear; route every token-history / bypass / draft-history lookup through the same range sanitizer (not an `is_picture()` check tied to current residency).
- **Known failure modes:** Clearing the entire host cache on every `add_picture` (destroying warm text prefixes); checking oversize on individual planes rather than `target + df2` totals (silent under-budget warning or wasted `keep` work).
- **Example reference:** Muse Wave-2AH `vision_epoch` bits `[2..31]` with wrap-only `hc_cache_.clear()`, 4 `sanitize_lookup_token` call sites fixed, and `rank0_total=954.3 MiB` oversize diagnostic at `B70_HOST_CACHE_MB=512` (`results/muse-glimmer-1x-wave2ah.md`).

## Cross-References
- Silicon, cache, launch, PCIe and compiler ceilings for Xe2 / BMG-G31: [`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md).
- First-principles traps and invalid re-open conditions: `playbook/ANTI-PATTERNS.md`.
- Repo hardware/compiler law details and diagnostic budget method: `docs/XE2_BMG_HARDWARE_LAWS.md`, `data/inference-results/README.md`.
