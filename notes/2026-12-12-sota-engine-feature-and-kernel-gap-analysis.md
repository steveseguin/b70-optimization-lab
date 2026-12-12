# Arcane engine feature and kernel gap analysis · Waves 17C–18

**12 December 2026 UTC · Swarm 7 · Static review of Arcane and upstream source**

**First fix the long-context answer.** Qwen4 wide slots can be configured past the point where serial attention selects blocks. The wide code still uses dense KV. At 2,052 visible tokens those paths can use different keys. A successful request proves the allocation worked. It says nothing about the selected keys.

**First speed bets** are one Gated DeltaNet (GDN) launch across speculative slots, fewer wasted MTP rows and a scheduler that budgets prompt chunks against the next decode deadline. **First cold-prompt bet** is to stop the last MLA layer after its last persistent write on chunks with no output. **First memory bet** is to grow both Qwen3.8 caches together. Start the DeepSeek-V4.1-Flash six-stage fit check in 17C even though its performance case ranks lower.

This updates the [prioritized backlog](2026-12-11-arcane-prioritized-backlog.md) and [kernel radar](2026-12-11-competitor-and-community-kernel-radar.md). Gemma-4 is excluded. No engine changes, new runs or new B70 measurements. Outside performance claims remain `community-reported`. No implementation or speed credit transfers between projects.

## What changes the ranking

| Evidence in this tree | Consequence for the next experiment |
|---|---|
| [16Z, track A](../docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) records GLM-4.7-Flash UD-Q4_K_XL, one B70, Lossless P1024 **1,260.96 → 415.34 ms**, lookup-5 decode **231.3 tok/s**. [MLA dispatch](../arcane/src/models/mla_moe_graph.hpp#L395-L435) has absorbed prefill DPAS and XMX head projections. | Use 16Z as the historical control. The 16W timing is stale. The receipt's SIMT comparison is token equality. It cannot certify all intermediate floats. Track B1's wide `pos2052_ok` has the same evidentiary limit. |
| [16X](../docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) includes Qwen4 XeBit4, TP4, P10240 **1,614.77 ms** and DF2 decode **454.49 tok/s**. The one-card selector comparison was **285.96 → 286.32 tok/s**. | Index projection sharding, QSA peer gather and fast serial selection have landed. 454.49 means 2.20 ms per **emitted token** on that run. A speculative step can emit several tokens. |
| [Lab tracker](2026-12-06-master-tracker-and-north-star.md), 14A-B, one B70, Qwen4 XeBit4 + DF2, four slots, concurrent long prompt and decoder. `WN` plus `WC` reduced decoder TTFT **360 → 156 ms**. 9R-A, one B70, Lossless FP16 VMM + DF2, 2,864/2,894 tokens reused, **644.5 → 89.5 ms**. | Beat today's chunked policy. Compare prefix changes against today's full-entry cache. Those two savings are already spent. The second workload belongs only on a repeated-turn chart. |
| [Qwen4 commit path](../arcane/src/models/qwen4_graph.hpp#L11351-L11371) saves the accepted verifier residual and resyncs KV only. [Qwen3.8](../arcane/src/models/qwen35_mtp.hpp#L475-L498) has its own KV-only path. [DF2](../arcane/src/models/qwen4_dflash2.hpp#L1237-L1267) already combines head normalization and rotation. | Rejected-row redrafting would be extra proposal work. There is no missing full recovery forward to reclaim by assumption. Do not budget a whole fused draft front end. |

## How to read the rankings

Risk of a wrong answer comes first, then work removed on reachable shapes, frequency, proof cost and dependencies. Rank is within each list. The wave is the earliest sensible start. **17C** establishes correctness and capacity, **17D** addresses contention and repeated turns, **18** takes on new state ownership or models. The Wave 18 sequencing is a proposal.

**ROI is a conditional engineering estimate.** The examples below tell an experimenter how much exposed work would justify a trial. Durations without a cited receipt are assumptions, not measurements or forecasts of a B70 score. Replace them with critical-path timers on the named workload. Zero eligible work means zero gain. Extra copies, stalls and setup can make any candidate slower. Do not add the savings, especially when two rows remove the same wait.

- A step is one target forward or verify batch across all active slots. A tick can contain several forwards. Compare verified tok/s as `1000 × sum(committed tokens) / sum(elapsed ms)` including drafting, rejection and recovery. With fixed yield, saving `d` of `t` ms gives relative gain `d / (t − d)`. A depth change requires remeasuring both terms.
- For launch estimates, tracker 15C-A removed 30 launches and saved 0.125 ms on four-card Qwen4 plain. That included fusion effects. Use **1–4 µs per exposed launch** as a sensitivity range only. Overlapped launches earn zero.
- **0-ULP compatibility** is labeled throughout. **Direct** preserves the arithmetic by construction if implemented as specified. **Conditional** needs a layout, reduction or state proof. **Contract** requires comparison with the same requested feature, constraints, seed and model. None is a new pass. Compare consumed intermediates, state and logits byte-for-byte, then committed IDs and a fresh continuation. Draft-only policy changes can change proposals. The unchanged target must make every decision.
- In the [wire protocol](../arcane/ARCHITECTURE.md#L183-L196), `W` advances slots, `WN` supplies output demand, `WC` processes one prompt slice and `WM` verifies speculative continuations. `M` is row count. [VerifyScope](../arcane/include/runtime/dispatch_m.hpp#L66-L78) can force the selection width to one. Record physical rows, effective width and phase separately.

## Top 15 kernel optimizations

### K01 · 17C · Give each Qwen4 slot its own sparse QSA plan

[Wide configuration](../arcane/src/models/qwen4_graph.hpp#L3955-L3965) disables the indexer. [Slot attention](../arcane/src/models/qwen4_graph.hpp#L6960-L7000) passes a null block list or uses dense wide attention. The [planner](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L347-L355) switches when `floor(length / 4) > 512`. Guard all wide commands and lookahead before mutation until C15–16 work. Carry per-slot raw rings, pooled keys, ordered top-512 IDs and the dense tail into [xe2_qsa_decode](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L1392-L1421).

**Conditional · 0 ms credited before parity.** At 8,192 visible tokens selection visits 2,048 keys per eligible row. Versus independent **correct sparse** launches, removing 50 exposed dispatches would save **0.05–0.20 ms/step**. Compare IDs, ties, attention bytes and rollback at lengths 2,051/2,052/2,053, including zero-based position 2,051 and mixed-slot reuse. Dense timing past the boundary is ineligible.

### K02 · 17C · Batch GDN ring updates across speculative slots

[xe2_gdn_fused](../arcane/include/kernels/ssm/xe2_gdn_fused.hpp#L695-L705) covers ordinary wide steps. [Speculative rows](../arcane/src/models/qwen4_graph.hpp#L7426-L7440) still launch per contiguous slot span. Dispatch one grid over independent slot/head pairs using [ring descriptors](../arcane/src/models/qwen4_graph.hpp#L7225-L7289), separate arrival counters and the original sequential recurrence within each span. The plain wide normalization has a different reduction.

**Conditional · 0.09–0.36 ms/verify** if four spans collapse to one at each of 30 recurrent layers. Compare every saved convolution and FP32 state slab, fresh-slot zeros, wrap, partial acceptance and next-step logits. Drop if counters serialize the grid or spill.

### K03 · 17C · Reuse IQ expert weights across repeated routes at small M

[Grouped small-M](../arcane/include/kernels/dpas/xe2_gemv.hpp#L13930-L13941) accepts K-quants, Q8_0 and BF16. [IQ dispatch](../arcane/include/kernels/dpas/xe2_gemv.hpp#L15473-L15513) has different gates. Start with IQ1_S and IQ3_S separately on [MLA routes](../arcane/src/models/mla_moe_graph.hpp#L445-L460). Decode a shared expert tile once for matching rows. Keep codebook, scales, gate/up activation, route order and down sums intact. Check #334 first. Only IQ1_S is explicitly singled out at this call.

**Conditional · 0.10–0.25 ms/step** if 1 ms is weight fetch and 20–25% of routes duplicate, with half to all of that saving realized. Measure unique IDs per rank. Start at non-verify M=2–8, then prove single-row arithmetic on verify. Bypass unique-only batches.

### K04 · 17C · Project only requested Qwen4 wide vocabulary rows

[WN](../arcane/src/models/qwen4_graph.hpp#L10795-L10802) folds the mask to `any_needed`. [The head](../arcane/src/models/qwen4_graph.hpp#L10619-L10647) then scores all B rows. [Final WC](../arcane/src/models/qwen4_graph.hpp#L10832-L10864) consumes only the last prediction. Pass demand indices through the head and scatter back, leaving trunk writes and pre-head commits intact. Start with a contiguous last row.

**Conditional · 0.05–0.15 ms/affected forward** if a 0.20 ms head loses 25–75% of its actual time after gathering. Shared weight reads limit savings. All-zero and all-one masks have **0** upside. Test mixed masks, TP ties, discarded outputs and continuation with the existing skip disabled as control.

### K05 · 17C · End the wide DF2 selector round trip

[TP merge](../arcane/src/models/qwen4_graph.hpp#L11652-L11668) reads each rank's top 16, waits, then merges on the host. [Batched selection](../arcane/src/models/qwen4_dflash2.hpp#L2600-L2672) uploads merged candidates and downloads 16 × 16 FP32 scores per row, **1,024 bytes**, for a CPU walk. Compare one packed transfer plus the CPU vector scorer per slot against a device merge and walk returning just IDs and lengths.

**Conditional · 0.05–0.15 ms/WM step** if 0.20 ms of waits is exposed. Tracker 16G-A's 0.165 ms residual was serial TP2. Time wide separately. Reset predecessors per slot and test permuted slots, uneven shards, ties, shortened drafts and EOS. Close if transfer savings disappear at the barrier.

### K06 · 17C · Stop unused MLA prefill work after the last KV write

[MLA forward_rows](../arcane/src/models/mla_moe_graph.hpp#L504-L540) skips the head for zero logits but still executes every attention output, reduction and FFN. First omit only the final FFN, then stop after [latent KV and RoPE](../arcane/src/models/mla_moe_graph.hpp#L406-L419) on middle chunks. Gate Qwen4 separately. [Layer 40 consumes prior trunk rows](../arcane/src/models/qwen4_graph.hpp#L10413-L10465) and [DF2 can tap them](../arcane/src/models/qwen4_graph.hpp#L10071-L10097).

**Direct for wholly unread chunks · 3–6 ms/P1024** if three 256-row chunks each expose 1–2 ms of dead work, under 1.5% of the 16Z total. Keep the final chunk unchanged first. Check 255/256/257, multi-chunk suffixes, lookup, logprob demand and TP synchronization.

### K07 · 17D · Share FP16 KV loads across wide GQA heads

[DenseGraph](../arcane/src/models/dense_graph.hpp#L814-L844) dispatches wide separately. [Serial attention](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L2653-L2719) already has XMX FlashAttention, extended geometry and split-K paths. Wide uses the generic 8/16-subgroup kernel. Stage a tile per slot and KV head for several query heads, preserving each row's serial reduction order. Start with one validated head ratio and length bucket.

**Conditional · 0.15–0.30 ms/wide step** if 1 ms of KV stalls falls 15–30% net. Compare ragged 2→1→2 occupancy, slot strides, head coverage and boundary masks. Fall back on unsupported ratios. A different split tree needs independent proof.

### K08 · 17D · Pipeline the exact absorbed MLA decode tile

[The FP16 path](../arcane/include/kernels/attention/xe2_mla_attn.hpp#L595-L617) loads latent and rotary portions into local memory each iteration. [Head grouping and split merge already exist](../arcane/include/kernels/attention/xe2_mla_attn.hpp#L1836-L1955). Move next-tile addresses and guarded block reads ahead of current compute. Keep 512 latent + 64 rotary dimensions, absolute-position split boundaries, causal traversal and FP32 online softmax identical.

**Conditional · 0.05–0.15 ms/verify** for a 0.5 ms load stall hidden by 10–30%. Test M=1–8 at each split transition, odd last tiles and actual head counts per rank. Stop on extra register spills, occupancy loss or a single changed partial.

### K09 · 17D · Size grouped MoE work from the actual expert histogram

[Arcane's planner](../arcane/include/kernels/dpas/xe2_gemv.hpp#L11301-L11344) estimates tile width from average load. It [already groups routes on device](../arcane/include/kernels/dpas/xe2_gemv.hpp#L11416-L11436) and [skips inactive tiles](../arcane/include/kernels/dpas/xe2_gemv.hpp#L11597-L11608). Use the existing counts to issue compact short and long expert lists for skewed K-quant prefill. Keep one column owner per output and scatter by original route index.

**Conditional · 0.3–0.9 ms/prefill step** if 6 ms of grouped work sheds 5–15% net. Compare flat, one-hot and captured skew, count issued versus useful tiles and charge list construction. Reject an extra host count read or a changed sum order.

### K10 · 17D · Feed two Q6_K down tiles from one activation load

[B14's actual inner loop](../arcane/include/kernels/dpas/xe2_gemv.hpp#L11861-L11896) already hoists high and low planes. Compute adjacent 16-column outputs with separate accumulators while sharing the A fragment. Keep raw 210-byte blocks on their safe alignment path and preserve planar scale order.

**Conditional · 0.05–0.15 ms/prefill step** if activation rereads cost 0.30 ms and one sixth to one half disappear. Compare odd N tiles, partial expert groups, DPAS instructions, GRF spills and whole prefill. K09 changes this denominator. Retire if bandwidth is all weights.

### K11 · 17D · Make ragged DF2 injection preserve isolated row arithmetic

[Injection](../arcane/src/models/qwen4_dflash2.hpp#L1997-L2056) already compacts descriptors. [K-parallel scheduling](../arcane/src/models/qwen4_dflash2.hpp#L3173-L3265) splits runs by count. With the seven-row cap, an isolated eight-row high run in `[8,1]` can become `3+5`. First compare isolated FC, K, V and final ring bytes. Group compatible workgroups in one submission without changing their logical widths.

**Conditional · 0 ms until the shape check passes**, then **0.01–0.08 ms/commit** for 10–20 removed launches. Include `[1,8]`, wrap and noncontiguous taps. A mismatched intermediate is a correctness result even if draft acceptance looks unchanged.

### K12 · 17D · Fuse eligible LFM planar gate and up dispatches

[LFM dense FFN](../arcane/src/models/lfm3_graph.hpp#L1419-L1424) issues two GEMMs then scaled SwiGLU. For eligible planar Q8_0_P weights, put both grids in one launch, preserving [R2 selection](../arcane/include/kernels/dpas/xe2_gemv.hpp#L1424-L1442), pointer offsets, bias and the two intermediate buffers. Leave the activation separate.

**Direct · 0.02–0.08 ms/step** for 20 eligible layers. Count actual R2 hits before building. Check odd output rows and M=1/2/3/5/8. Give this zero budget on models that miss the shape guards.

### K13 · 17D · Save only live Inkling depth-mix query groups

[Wide setup](../arcane/src/models/inkling2_wide.hpp#L578-L594) enumerates the query bank. [Boundary saves](../arcane/src/models/inkling2_wide.hpp#L665-L686) pass every query to [eight-query groups](../arcane/include/kernels/norm_hc/xe2_depth_mix.hpp#L394-L422). Derive a fixed map of later readers per boundary. Preserve the inverse norm writer even if group zero disappears.

**Conditional · 0.02–0.06 ms/small wide step** if saves cost 0.12 ms and 17–50% are dead. Poison skipped cells, compare all consumed scores and final IDs across feedback passes. Close if all groups are live. Do not retry wider expert tiles for this.

### K14 · 18 · Evaluate sparse legal-token rows for constrained greedy decode

[The mask kernel](../arcane/include/kernels/sampling/xe2_sampler.hpp#L912-L928) sweeps local logits. After S05, gather only eligible vocabulary **weight rows** for tiny allowed sets and reduce using global token-ID ties. Retain dense masks for open strings, logprobs, unsupported sampling and unconstrained requests.

**Contract · 0.05–0.15 ms/constrained step** if a 0.20 ms projection loses 25–75% net of list generation. Compare every allowed logit against full projection plus mask, including empty local shards, banned IDs and accepting EOS. A sparse scan after full projection cannot earn this saving.

### K15 · 18 · Capture recurrent checkpoints at already computed boundaries

[Snapshot slicing](../arcane/src/models/qwen4_graph.hpp#L5479-L5654) collects finished state. For S07, have the exact GDN scan and convolution write a requested immutable checkpoint while the boundary state is live. Pair it with the matching KV, QSA, PLE and draft state before publication. Do not split arithmetic merely to create a hit.

**Conditional · 0 ms on cold decode**, **0.2–1 ms/checkpoint** if it avoids that much separate state capture after extra stores. Compare internal and chunk-end snapshots, cancellation and eviction. Stop if checkpoint writes slow every prefill or if another component cannot checkpoint at that position.

## Top 15 serving, UX and architecture features

### S01 · 17C screen, 17D integrate · Priority prefill chunking with decode deadlines

[ContinuousBatchScheduler](../arcane/serve/universal_server.py#L4611-L4638) already favors short admissions with a seven-bypass bound. [A tick](../arcane/serve/universal_server.py#L4725-L4738) can run WM, one WC and W/WN. [WC](../arcane/serve/universal_server.py#L4845-L4870) rotates by slot, defaulting to 64 requested tokens when supported. Select the next eligible slice using queue age, remaining prompt cost and the oldest due decode. Respect the graph's smaller [internal cap and position-zero rule](../arcane/src/models/qwen4_graph.hpp#L10808-L10840). Keep arithmetic boundaries fixed first.

**Conditional · 10–40 ms less short-request TTFT** if one or two 10–20 ms turns are avoided. No single-user speed expectation. Compare current policy, FIFO and budgeted scheduling on identical arrivals. Reject starvation, worse decode p99 gaps or changed prompt states. A fully occupied pool needs safe slot suspension before a new request can run.

### S02 · 17C · Price MTP depth per active slot

[WM](../arcane/serve/universal_server.py#L4773-L4782) caps each request. [Qwen4](../arcane/src/models/qwen4_graph.hpp#L10922-L11043) already packs ragged offsets and commits per slot, but MTP uses the configured depth clipped to budget. [DF2](../arcane/src/models/qwen4_graph.hpp#L11616-L11629) already adapts. Choose MTP depth 0–3 before packing, using each slot's recent survival by depth, marginal verify cost, expert overlap and tile boundaries. Reset history on reuse.

**Conditional · 0.2–0.6 ms/WM step** if two low-yield rows cost 0.1–0.3 ms each on the critical path. Keep only if total verified tok/s rises after lost acceptances. Test 1/2/4/8 slots, opposite acceptance, near-limit drafts, rejection at every position and cancellation. Never infer gain from acceptance percentage alone.

### S03 · 17C · Grow Qwen3.8 trunk and MTP KV as one transaction

[Qwen3.8 uses the Qwen35 factory](../arcane/src/models/qwen35_tu.cpp). Wave-17C adds [transactional FP16 KV growth](../arcane/src/models/qwen35_kv_growth.hpp) for dense 27B at TP1 and TP2. The [trunk](../arcane/src/models/qwen35_graph.hpp) and [draft](../arcane/src/models/qwen35_mtp.hpp) reserve stable addresses and commit pages together before verification. [CPU tests](../arcane/tests/test_qwen35_vmm_kv_cpu.py) cover lookahead, rollback, restore, reset and [pool teardown](../arcane/include/runtime/xe2_vmm_kv.hpp) with a simulated driver. Device parity and memory measurements remain open. Qwen4's [flat fallback](../arcane/src/models/qwen4_graph.hpp#L10545-L10554) can retain gaps up to high slot IDs.

**Direct · 0 tok/s assumed**, with possible page-growth stalls. For 8K live versus 256K configured, each FP16 KV layer of rank-local width 1,024 avoids **992 MiB** before page rounding and lookahead. Use `4 × width × (262144 − 8192)` bytes per layer, separately for the draft. Gate page ±1 and injected failure with old continuation intact. Report reserved, mapped, live and retained bytes.

### S04 · 17C · Expose per-request SSE timing and speculation receipts

[Wide counters](../arcane/serve/universal_server.py#L4904-L4926), [Ollama clocks](../arcane/serve/universal_server.py#L6250-L6301), trace IDs and [optional OpenAI usage](../arcane/serve/universal_server.py#L6867-L6876) exist. Add opt-in final SSE metrics and bounded aggregate histograms. Timestamp enqueue, admission, prefill end, first committed token, first nonempty text, first socket flush and last token. Include requested/drafted/accepted counts, restored tokens, miss reason, worker generation and cancellation. Use null for unavailable timings.

**Direct · 0 tok/s gain**, aim for **under 0.05 ms/request** overhead. Check a reasoning-only stream, tool-only output, buffered multi-token WM, client disconnect and one-token answer. Use N−1 intervals after first token. Server flush does not measure client receipt. Omit prompt text, arguments and keys. Run this instrumentation before judging S01 or S02.

### S05 · 17C · Verify native JSON constraints across target selectors

Wave-17B added [HTTP request validation](../arcane/serve/universal_server.py#L6520-L6599) for the supported JSON formats and [native grammar state](../arcane/src/models/model_graph.hpp) for six model families. The [target sampler](../arcane/src/models/model_sampling.hpp) applies the allowed mask before token selection. The [Wave-17B receipts](../docs/release-notes/arcane-v1.7b-json-schema-kquant-dpas-receipts.json) identify the configurations tested. Check [HTTP validation](../arcane/serve/test_json_schema_serving.py) and [worker state](../arcane/tests/test_w17b_json_protocol.py) on each change. Verify that rejected drafts leave the cursor unchanged and unsupported formats fail before streaming.

**Contract · 0 raw tok/s gain assumed.** Budget **≤0.10 ms/token added** on mask hits. Measure compilation, cold mask, transfer and sampler separately. The backlog's sub-µs CPU goal covers only hot lookup and advance. Extend the [independent oracle](../arcane/tests/test_json_schema_mask_unit.py) through HTTP, split UTF-8, empty sets, EOS, truncation and rollback. Unconstrained outputs must stay identical.

### S06 · 17D · Overlap scheduling with execution, then isolate command replay

[Wide exchanges](../arcane/serve/universal_server.py#L4257-L4329) block on replies. The serial protocol already [pipelines commands](../arcane/serve/universal_server.py#L4348-L4357). Prepare the next independent admissions and metadata while the current batch runs. Use generation-tagged in-flight records and a result fence before dependent token, slot reuse or snapshot publication. Separately test a fixed one-card Level Zero command list with device parameters. [Immediate copies](../arcane/include/runtime/device.hpp#L1890-L1904) and GDN rollback are different mechanisms.

**Conditional · 0.10–0.30 ms/tick** if 0.4 ms of CPU gaps is 25–75% hideable. Replay gets only the remaining measured submission gap. Invalidate on shape, allocation generation, mode and workspace changes. Tracker 15D-A recorded just 0.029 ms host overhead on TP2 Qwen3.8 MTP2. Start elsewhere. Discard if recording cost exceeds session savings.

### S07 · 17D · Index reusable hybrid checkpoints by exact token prefix

[HostPrefixCache](../arcane/include/runtime/xe2_host_cache.hpp#L183-L264) searches complete LRU entries and can replace an unknown prediction. [Qwen4](../arcane/src/models/qwen4_graph.hpp#L5292-L5314) restores at most N−1 for sampling and [limits caching to single-slot text](../arcane/src/models/qwen4_graph.hpp#L5431-L5475). Add RadixAttention-style longest-prefix lookup over sealed checkpoints with exact token verification. Bind tenant, model, tokenizer/template, adapter, projector, arithmetic, positions and chunk plan. Publish KV, GDN/conv, QSA, PLE, draft and prediction together.

**Conditional · 50–200 ms/repeated turn** if a newly usable shared boundary removes 60–210 ms of prefill at 10 ms restore. **0 cold gain.** Test a one-token edit, 256 versus 128+128, expiry, tenant changes and sampled full hits. Never slice a recurrent snapshot at an arbitrary matching token.

### S08 · 17D · Admit sampled requests without draining every greedy slot

[Today's scheduler](../arcane/serve/universal_server.py#L4666-L4675) drains for exclusive sampled or image work. Start with text. Carry seed, absolute Philox position, penalties, stop matcher, grammar and generation per slot. Preserve phase-specific kernels when the same row count occurs in prefill and decode. Keep image work exclusive until projector ownership is proven.

**Conditional · 20–100 ms less queueing** when a request avoids 2–10 outstanding 10 ms ticks. Measure mixed-client verified tok/s and cancellations too. Replay every seed in isolation and with permuted neighbors. One cross-slot RNG advance or a token after cancellation rejects the design.

### S09 · 17D · Fork sealed device pages and copy only the writable tail

[Qwen4 VMM](../arcane/src/models/qwen4_graph.hpp#L2320-L2349) reserves stable addresses. [The pool](../arcane/include/runtime/xe2_vmm_kv.hpp#L21-L82) uses at least 2 MiB rounded to device granularity. Add page references, generation checks and deferred retirement. Map full immutable pages into child slots only where the driver supports aliasing. Copy private partial tails and restore matching S07 recurrent checkpoints. Logical token blocks need not align across layers.

**Conditional · 2–8 ms/fork** if 64–256 MiB of copying at an assumed 32 GiB/s disappears before remap costs. Measure actual bytes, fragmentation and peak VRAM. Test page ±1, parent eviction, first-write OOM and a surviving sibling. Short private tails may lose. **0 cold gain.**

### S10 · 17D · Publish host snapshots asynchronously under a byte cap

[Copy batches](../arcane/include/runtime/xe2_host_cache.hpp#L33-L42) drain the queue. [Qwen4 save](../arcane/src/models/qwen4_graph.hpp#L5593-L5654) waits for rank copies. Reserve pageable host capacity first, hold immutable source generations, stage bounded chunks and publish only after every fence and rank status passes. Skip optional capture explicitly under pressure. Preserve explicit save failures.

**Direct · 2–5 ms less foreground pause** if half of a 4–10 ms save overlaps. Measure both next-request availability and decode interference. Reject retained-buffer growth, reuse of mutable scratch or synchronous driver staging that hides nothing. Restore time is a separate timer.

### S11 · 17D · Route on verified cache benefit and honor explicit breakpoints

[ReplicaPool](../arcane/serve/universal_server.py#L5014-L5069) already hashes cumulative boundaries and exact ends. [Affinity](../arcane/serve/universal_server.py#L6749-L6753) is limited to native non-image, non-scheduler traffic and favors idle matches. Rank workers by wait + restore + suffix time. Revalidate engine-side. Extend [Anthropic conversion](../arcane/serve/universal_server.py#L6037-L6139) with a supported `cache_control` subset, TTL and exact rendered tool/system boundaries. Separate created, read and uncached tokens in streaming and final usage.

**Conditional · 30–150 ms/repeated request** if a newly routed hit saves 50–170 ms after a 20 ms wait. Hints alone earn **0**. Test busy hit versus idle miss, stale worker, expired prefix and altered tool schema. Never bill a routing hash as a hit.

### S12 · 17D · Stream validated tool arguments before frame completion

[ToolCallParser](../arcane/serve/universal_server.py#L790-L818) frames incrementally but joins the body before dispatch. [Anthropic SSE](../arcane/serve/universal_server.py#L6492-L6502) sends a complete argument string in one delta. With S05, commit the permitted name and stable call index, then emit irreversible UTF-8-safe argument fragments. Keep the legacy buffered path where malformed frames must round-trip as text. Enforce required/named tools and argument schemas explicitly.

**Contract · 0 raw tok/s gain**. At 100 tok/s, releasing a first fragment 20–100 tokens earlier cuts visible tool latency by **200–1,000 ms**. Reassemble parallel calls, escaped delimiters and interrupted strings against the nonstreamed object. Never execute partial arguments or report a truncated call as valid.

### S13 · 17C feasibility, 18 throughput · Establish DeepSeek-V4.1-Flash PP=6

[Engine dispatch](../arcane/src/engine.hpp#L134-L142) routes deepseek2 and glm4moelite to [one-slot MLA with TP1/2/4](../arcane/src/models/mla_moe_graph.hpp#L175-L184). A router enum or existing six-card TP result does not provide a V4.1 pipeline. Follow C01–09. Inventory actual tensors, partition consecutive layers across cards 0–5, include endpoints, routed peaks, KV and scratch. Use one context per card, two bounded host buffers per edge and a 15 GiB host budget. Validate five cuts against same-weight unsplit traces before independent microbatches.

**Conditional · 0 single-request speed credit.** With stage times including non-overlapped edge costs, the ideal steady interval is at least the slowest stage. A hypothetical 20 ms bottleneck caps one-token microbatches at **50 aggregate tok/s** before bubbles. Report fill, drain, slowest stage and actual throughput. Abort sequence gaps before logits. Repartition on capacity failure.

### S14 · 18 · Add model-gated EAGLE-3 batching beside MTP and DFlash

[DDTree](../arcane/src/models/qwen4_graph.hpp#L4053-L4064) requires one slot. Wide MTP and DF2 already have different commit contracts. Add an adapter for a compatible EAGLE-3 drafter with declared hidden-layer taps, token map, parent indices, per-slot ancestor masks and KV ownership. Prove a single request first, then pack compatible trees with generation-bound offsets. Preserve independent verification and rollback.

**Conditional · 0 budget without matching weights.** Illustrative break-even against four committed tokens in 10 ms is **more than 4.4 tokens in 11 ms**. Five would mean **+55 aggregate tok/s** rounded, under those assumptions only. Compare against the best existing drafter on the same target. Reject extra tap traffic, stale branches or padding that consumes the gain.

### S15 · 18 · Separate prefill and decode only when state transfer pays

[Replica workers](../arcane/serve/universal_server.py#L4936-L4998) own complete requests. First test one bounded local producer/consumer pair. Send only missing sealed prefix blocks plus all hybrid state, last hidden row, next position and generation. Use sequence numbers, checksum, producer fence, receiver acknowledgment and cancellation. The source remains owner until acceptance. This separates request phases. PP=6 splits layers.

**Conditional · 0 default gain.** At an assumed 16 GiB/s, 256 MiB takes **15.6 ms** one way before packing. Avoiding 40 ms contention leaves at most **24.4 ms/request**. Count both host-staged legs and duplicate model memory. Compare equal-card continuous batching. Stop if transfer plus queue delay exceeds avoided interference or either side lacks memory.

## Upstream audit and coverage

The live [read-only technique API](https://inference-optimization.lxe.co/api/techniques) returned **435 distinct IDs** across the eight requested primary categories on 12 December UTC. Each linked GET used `limit=100`. Returned item counts equaled `total` in every category. Counts describe the query snapshot. The table maps the selected leads to their actual residual work.

| Category and returned rows | Technique selected | Arcane decision |
|---|---|---|
| [linear-attention-ssm · 21](https://inference-optimization.lxe.co/api/techniques?category=linear-attention-ssm&limit=100) | [Checkpoint during the scan](https://inference-optimization.lxe.co/api/techniques/gdn-in-kernel-prefix-snapshot), phase-specific recurrence | K02, K15. Keep serial state updates and split phases. |
| [moe · 61](https://inference-optimization.lxe.co/api/techniques?category=moe&limit=100) | [Expert reuse](https://inference-optimization.lxe.co/api/techniques/unique-expert-dedup-token-grouping), [count buckets](https://inference-optimization.lxe.co/api/techniques/token-count-bucketed-expert-kernels) | K03, K09. Extend the existing device planner only on proven duplicate or skewed routes. |
| [speculative · 33](https://inference-optimization.lxe.co/api/techniques?category=speculative&limit=100) | [Marginal draft cost](https://inference-optimization.lxe.co/api/techniques/cost-model-per-step-draft-length), [re-anchoring](https://inference-optimization.lxe.co/api/techniques/reanchor-drafts-from-rejected-rows) | S02, S14, K05, K11. Count useful rows and extra drafter passes. |
| [quant-weights · 50](https://inference-optimization.lxe.co/api/techniques?category=quant-weights&limit=100) | [Native IQ codebooks](https://inference-optimization.lxe.co/api/techniques/ggml-iq-codebook-expert-kernels) | K03. Preserve original bits and reference dequantization. No new quantization. |
| [attention-kernels · 62](https://inference-optimization.lxe.co/api/techniques?category=attention-kernels&limit=100) | [Sparse selection](https://inference-optimization.lxe.co/api/techniques/sparse-indexer-topk-selection), [packed GQA](https://inference-optimization.lxe.co/api/techniques/gqa-packed-decode-attention) | K01, K07, K08. Serial top-k and grouped latent heads exist. |
| [gemm-gemv · 63](https://inference-optimization.lxe.co/api/techniques?category=gemm-gemv&limit=100) | [Activation reuse](https://inference-optimization.lxe.co/api/techniques/taller-tiles-amortize-activation-reads), per-shape dispatch | K10–12. Keep isolated reduction trees and verify dispatch. |
| [low-level-gpu · 73](https://inference-optimization.lxe.co/api/techniques?category=low-level-gpu&limit=100) | [Address hoisting](https://inference-optimization.lxe.co/api/techniques/loop-invariant-address-hoisting), [aligned vectors](https://inference-optimization.lxe.co/api/techniques/vector-width-global-accesses) | K08, K10, K13. Check emitted Xe instructions and spills before timing. |
| [serving-system · 72](https://inference-optimization.lxe.co/api/techniques?category=serving-system&limit=100) | [Prefix routing](https://inference-optimization.lxe.co/api/techniques/prefix-affinity-replica-routing), [incremental arguments](https://inference-optimization.lxe.co/api/techniques/incremental-tool-call-streaming) | S07–12. Separate hit accounting, fork ownership, and time to visible output. |

Two supplemental lookups supplied [consumed output rows](https://inference-optimization.lxe.co/api/techniques/prefill-consumed-rows-only-output) for K04/K06 and [device-side graph parameters](https://inference-optimization.lxe.co/api/techniques/graph-capturable-device-side-params) for S06. They are outside the 435.

### What the four upstream codebases actually contribute

- **ggml-org/llama.cpp** · [SYCL oneMKL XMX prompt attention](https://github.com/ggml-org/llama.cpp/commit/9d9a6d29f6b981cc7f41983d26e56485c6af1811), [event dependencies](https://github.com/ggml-org/llama.cpp/commit/0a9ef00678c285d4a9ff638037780f560396b3d8) and [576/512 shape rejection](https://github.com/ggml-org/llama.cpp/commit/e571a692a21a9588bbd591c1f730f77cb2d8e963) suggest K07–08 and S06. The [small-batch DPAS kernel](https://github.com/ggml-org/llama.cpp/commit/f7c01c5226cac1de1052c17920ff38cdefea0ae6) uses quantized KV. The [MLA grouping and split work](https://github.com/ggml-org/llama.cpp/commit/b11253a1d31b5c0dde6178cabba14c7da7cff1e6) is Vulkan. Neither supplies an FP16 B70 speed estimate. [XMX gather type expansion](https://github.com/ggml-org/llama.cpp/commit/6e782a1e679bc9dcc1d9ea65b0f97baa97666008) suggests checking per-format dispatch before K03.
- **Vision and audio** · llama.cpp [Qwen3-Omni projector handling](https://github.com/ggml-org/llama.cpp/commit/f6d944f6d5d3fd08e21414811d592a68d1f2c558) and [bounded multimodal allocation](https://github.com/ggml-org/llama.cpp/commit/489b7443e8611f256bef3bdd0d3344ec4510060d) motivate explicit modality, width and scratch checks. Arcane already [attaches mmproj](../arcane/src/models/qwen4_graph.hpp#L4555-L4564), [rejects stale picture identities](../arcane/src/models/qwen4_graph.hpp#L5366-L5382), runs [native video](../docs/release-notes/arcane-v1.6q-video-receipts.json) and [transcribes audio](../arcane/serve/universal_server.py#L6509-L6535). Native audio embeddings require a compatible checkpoint and their own oracle. **Below the top 15**, prioritize D13's [one-pass probe](../arcane/benchmarks/bench_video_sampling.py) over a new encoder. [Production still seeks per frame](../arcane/serve/universal_server.py#L2832-L2870). Seven avoided 5 ms process starts would save **35 ms/eight-frame request**, conditional on exact RGB, repeated indices, timestamps, VFR and EOF. No frame dropping or ASR-as-native-audio claim.
- **ikawrakow/ik_llama.cpp** · [Masked fused up/gate](https://github.com/ikawrakow/ik_llama.cpp/commit/48e450c8189837221a9a42af9dc1b1aca1e5ee27), [consistent vector activation tails](https://github.com/ikawrakow/ik_llama.cpp/commit/7013f054d05e5d127ff37ece2c4f633013d6aefa), [interleaved IQ loaders](https://github.com/ikawrakow/ik_llama.cpp/commit/2fef2b90b68a1959e1d93ad08ec9d0646acf0144), [IQ6_K/Q6_K scaling](https://github.com/ikawrakow/ik_llama.cpp/commit/2a1f1ba92260fda33f45ce944099ce1e51a277c9) and [expert-column tiling](https://github.com/ikawrakow/ik_llama.cpp/commit/3073eeff841348380214f71e099b6befbfbcb7b8) motivate K03/K09–12. Borrow work ownership and tail tests. Integer scale folding changes rounding. [Single-token MLA permutation removal](https://github.com/ikawrakow/ik_llama.cpp/commit/9462969f112c07f355df4293f8791e4234e993cb) has no obvious copy to remove in Arcane's direct latent projection. [Indexed gather stride checks](https://github.com/ikawrakow/ik_llama.cpp/commit/469ee7a6bb18ff4c7ede47342f33e83dcaf0e0f7) belong in K01/K08.
- **sgl-project/sglang** · [Radix tree locking and splits](https://github.com/sgl-project/sglang/blob/15896eae761c0d64fa3ea4d262f4bd929ffcd78d/python/sglang/srt/mem_cache/radix_cache.py#L450-L790), [priority plus longest-prefix ordering](https://github.com/sgl-project/sglang/commit/d071667f69c097dcec4b86e86ca00158841a6c4c) and the [overlap loop](https://github.com/sgl-project/sglang/blob/15896eae761c0d64fa3ea4d262f4bd929ffcd78d/python/sglang/srt/managers/scheduler.py#L2484-L2543) inform S01, S06 and S07. [Zero-overhead scheduling](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/) prepares ahead while the GPU runs. Its [deterministic mixed-chunk restriction](https://github.com/sgl-project/sglang/commit/fcf43983d947ed7fbc1fd6d518c7a5c5c12b5f1d) is a warning for S08. [MTP, EAGLE-3 and DFlash modes](https://github.com/sgl-project/sglang/blob/15896eae761c0d64fa3ea4d262f4bd929ffcd78d/docs/docs/advanced_features/speculative_decoding.mdx) and [captured KV lifetime](https://github.com/sgl-project/sglang/commit/85d46f4a7e5399e99c7eab9d363e6ce134d09993) inform S02/S14. [Stage-complete transfer](https://github.com/sgl-project/sglang/commit/3b46a0cd305c8be236f2ba04abe935b184670266) and [decode-side prefix reuse](https://github.com/sgl-project/sglang/commit/4ce5e7140638a63ecc7ac095d7e9b3c64147bce3) inform S13/S15.
- **vllm-project/vllm** · [Decode-first token budgeting](https://github.com/vllm-project/vllm/blob/080618df55d7f7356899cfd7515a6ce7c17eaddb/docs/configuration/optimization.md#L95-L116), [bounded asynchronous depth](https://github.com/vllm-project/vllm/commit/949de0581ae886c12dfc9b10910f4123b60847d5) and [hybrid prefix checkpoints](https://github.com/vllm-project/vllm/blob/080618df55d7f7356899cfd7515a6ce7c17eaddb/docs/features/automatic_prefix_caching.md#L5-L22) inform S01/S06/S07. [XPU MTP step routing](https://github.com/vllm-project/vllm/commit/080618df55d7f7356899cfd7515a6ce7c17eaddb), [DFlash QK/RoPE/KV fusion](https://github.com/vllm-project/vllm/commit/a4eb68bdcf3aa39a805835f06c702869d9579d66) and [EAGLE-3 hidden states across stages](https://github.com/vllm-project/vllm/commit/dce91fea6b13c99b8fa91d9f58673e7123c6dc65) motivate K11/S02/S14. [First-content timing](https://github.com/vllm-project/vllm/commit/b7186d137addf271d4dd24c8d73c9985437baddc), [speculative metrics](https://github.com/vllm-project/vllm/commit/4216a234cf0c1f911642ab49be3ee0e2983bd2af), [constraint conflicts](https://github.com/vllm-project/vllm/commit/623d9a4c062e5e8cb1fe44e34e9a26986b15f8f7) and [Inkling argument streaming](https://github.com/vllm-project/vllm/commit/89c908a1b81c0b1826260818e60668c99a577642) supply concrete S04/S05/S12 tests.

## Dead ends and release gates

1. **Do not buy speed with arithmetic.** Keep publisher/accepted quant bytes, full BF16 or FP16 KV, full target routing, FP32 lossless transport and exact acceptance. No FP8/Q8 KV, new weight quant, expert pruning, relaxed acceptance, reordered softmax or WY recurrence as a lossless shortcut. The [radar's WY lead](2026-12-11-competitor-and-community-kernel-radar.md) had only 199/320 matching token positions. [Qwen4's split Q8_0_P M8 guard](../arcane/src/models/qwen4_graph.hpp#L6140-L6144) excludes Lossless. B13 cannot be priced as a default win.
2. **Do not repeat closed transport or expert arms.** [16T](../docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) recorded 435.95 → 200.22 tok/s for TP4 Qwen4 XeBit4 DF2 one-workgroup PUSH. Keep fused peer reads where qualified. [16V](../docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json) rejected the FP16 shared-expert replacement in Balanced. [Inkling's negative index](../archive/own-xpu-runtime-legacy/inkling2/DO-NOT-REPEAT.md) records the wider expert-tile losses. Reopen only for an identified new bottleneck and shape.
3. **Do not optimize nonexistent gaps.** [Draft index reuse](../arcane/src/models/qwen4_graph.hpp#L6582-L6594) exists. Equal visible counts cannot justify sharing different target queries. [Fast top-k](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L1275-L1291) already handles 32,768 pooled blocks. That ceiling, the 2,048-block TP sharding threshold and the 513th-block sparsity transition are three different things. Do not disable VerifyScope to force a faster dispatch.
4. **17C proof order.** Recheck #228 with [mailbox and snapshot regressions](../arcane/tests/test_p2p_mailbox_and_host_cache.py) and delayed ranks. A failure must publish no tokens, snapshot or success. Run S04 clocks and S03 memory accounting first. Extend the [QSA](../arcane/tests/test_qsa_decode_gpu.cpp), [GDN](../arcane/tests/test_gdn_fused_gpu.cpp) and [VMM](../arcane/tests/test_vmm_kv_gpu.cpp) controls. For any batch-dependent flip, run the production shape census before endpoint localization.
5. **17D and 18 evidence.** Pin checkpoint, quant, executable, build flags, board identities, topology, phase, chunk plan, precision and prompt/output hashes. Screen one card with state and timing checks, then batch exact survivors into preregistered ABBA runs with at least two fresh servers per arm. Use unique cold prompts, zero restored tokens and no history for speed claims. Keep cache traces, mixed arrivals, profiler runs and capacity tests separate. Report TTFT, p99 gaps, verified throughput, failures, peak memory and control drift. Stop servers gracefully, record every skip explicitly and close neutral arms with evidence. A new architecture earns its own model-specific qualification.
