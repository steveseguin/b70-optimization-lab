# Competitor and community kernel radar · 2026-12-11

**Wave-17B decision — start with two independent experiments.**
On Qwen4, count and remove final-layer work on prefill rows with no output consumer.
In the server, let a short request run at the next safe long-prefill boundary.
The first can cut cold time to first token (TTFT). The second can cut queueing time even if every kernel stays the same.

**Next decode experiment — replay a fixed one-card step with the existing arithmetic.**
Require a visible gap between GPU submissions first. If the device stays busy, move straight to speculative recovery.
Keep repeated-turn cache work on its own scoreboard. It earns no credit on cold prompts.

## Reading the evidence

- [Master tracker](2026-12-06-master-tracker-and-north-star.md) rows 16S–16Y supply the dated local measurements below.
- Its older AA queue mixes delivered work and proposals. A queued multiplier is a hypothesis.
- [Community index](../community/README.md) supplies contributor identities, review scope and B70 evidence labels.
- The supplied `blitz5_harvested_notes.txt` is a progress digest. It flags risks but contains no patch bodies or run logs.
- External leads below are `community-reported` unless a linked intake gives a narrower local result.
- PR numbers are discovery pointers. Pin the author, revision and exact delta before adopting a technique.
- This ranking weighs removable work, affected requests and cost of proving correctness. It predicts no speed ratios.

## Ranked queue

| Rank | Candidate and source | First observable win | Drop or narrow it when |
| ---: | --- | --- | --- |
| 1 | lxe · no-logits prefill tail | Fewer final-block rows per cold prompt | Only the requested rows already execute |
| 2 | xe-serve · priority prefill preemption | Lower short-request p95 TTFT under load | Decode stalls or long jobs starve |
| 3 | TensorFold #6771 · Level Zero replay | Fewer host submissions per decode step | GPU idle gaps survive replay |
| 4 | lxe · rejected-row draft re-anchoring | Fewer recovery forwards per rejection | Recovery already consumes saved state |
| 5 | xe-serve · 1207 multi-slot MTP | More verified tokens per GPU millisecond | Padding or rollback absorbs the gain |
| 6 | lxe · sparse indexer draft reuse | Fewer indexer launches at long context | No duplicate eligible selections remain |
| 7 | xe-serve · Cache-Miss Inspector and routing | Fewer avoidable misses across replicas | Queue delay exceeds saved prefill |
| 8 | TensorFold #7481 / #6767 · async host cache | Less foreground snapshot time | Copies compete with decode or exhaust RAM |
| 9 | xe-serve · Tier-2 copy-on-write (COW) | Fewer bytes copied per branch | Most tails are private or short lived |
| 10 | xe-serve · Anthropic `cache_control` | Predictable, observable reuse boundaries | Hints cannot map to exact token spans |
| 11 | TensorFold #6796 · TP DFlash-2 head | Smaller batched candidate merge | Existing sharding covers the cost |
| 12 | TensorFold #7483 · chunked-WY GDN | Less recurrent work on long prefill | State or token equality fails |
| 13 | llama.cpp SYCL · Q8_0 and attention | Lower weight traffic or fewer KV reads | The model never dispatches that layout |
| 14 | vLLM XPU · phase-aware batching | Correct kernel selection on mixed batches | Current dispatch already distinguishes phases |

Ranks 7–10 share one dependency. Instrument misses before changing cache placement, storage or API semantics.
Rank 14 also supplies a mandatory correctness test for ranks 1–6, regardless of its standalone speed potential.

## What Arcane already covers

These are the baselines a new arm must beat. The available comparisons are local A/Bs.
There is no matched Arcane versus TensorFold or xe-serve speed test in this evidence.

| Existing advantage | Evidence and engineering decision |
| --- | --- |
| Fused P2P + HC | 16T-A, four B70s, Qwen4-35B-A3B XeBit4 + DF2 Lossless. Fused peer reads delivered 435.95 tok/s against 200.22 for one-workgroup PUSH, with exact tokens. Keep `TpP2pHcCombineNorm2048Kernel`. |
| `SpanK<128>` DF2 attention | Treat the span-specialized path as the incumbent. Time attention separately from proposal selection and head reduction. The excerpt has no isolated SpanK A/B. |
| 2 MiB `VmmKvPool` | Fixed virtual addresses and demand-mapped physical pages already address reservation waste. The open question is how much immutable prefix data branches can share. |
| FlashMLA XMX | Keep the absorbed-attention design as the comparison target. The tracker lists the phase-2 kernels under active 16Z. Confirm dispatch before claiming a measured XMX win. |
| PTQ1_0 ESIMD XMX | 16Y-A, one B70, Bonsai-27B, Balanced P256. `EsimdPtq1XmxKernel` reached 678.3 tok/s versus 129.8 in 16W. Lossless retained SIMT `T=8`. |

Three details change the order of work.

- **QSA already crosses GPUs directly.** 16X-A shards `idx_q` and uses `TpP2pQsaAllGatherU4Kernel<2|4>`.
  At P10240, two-card prefill rose from 5,459 to 5,548 tok/s. Count repeat selections before optimizing transport.
- **DF2 already cut host synchronization.** The same wave moved four-card Lossless decode from 448.18 to 454.49 tok/s.
  That combined result cannot price a new attention tile, a sharded head or command-list replay in isolation.
- **MLA already escaped the eight-row cap.** 16W-A changed `VerifyScope` with `logits_rows > 1`.
  One-card GLM-4.7-Flash UD-Q4_K_XL Lossless P1024 fell from 3,444.95 to 1,266.52 ms.
  Attribute that win to dispatch. Measure `MlaHeadGemmXmxKernel` and `MlaAbsorbedPrefillDpasKernel` independently.

Local anchors — [16T](../docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) · [16W](../docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) · [16X](../docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) · [16Y](../docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json).

## Wave-17B · cold prefill and scheduling

### 1. Remove the unused final-layer tail

Lead — [lxe/inference-optimization](https://github.com/lxe/inference-optimization), no-logits prefill tail skip.
Arcane precedent — 16X-B masked Inkling wide batches and 16Y-B wired `NativeInklingEngine::decode_wide_masked`.
The `WN` test returned `-1,-1` for two zero-demand slots. That proves a head skip on that path only.

1. Trace row counts at final KV/state write, attention output, output projection, FFN, final norm and vocabulary head.
2. In `qwen4_graph.hpp`, mark rows required by sampling, prompt logprobs, verification, pooling and DF2 taps.
3. For a completely unobserved chunk, stop after the last required persistent write in the final block.
4. For the final chunk, run the suffix only on demanded rows if the kernels preserve row-wise arithmetic.
5. Preserve KV for every input row, recurrent updates, position increments and any hidden state needed on resume.

Start with a head-only control, then add the final FFN cut. Count avoided rows separately for each operation.
A logit mask applied after a full GEMM saves no work. A missing recurrent update can corrupt the next turn.
Test 1, chunk−1, chunk, chunk+1 and multiple chunks, then append a fresh suffix and compare every greedy token.
Include prompt logprobs, an aborted prefill and a mixed batch where only one slot requests logits.
Record cold TTFT, final-block GPU time and extra gather bytes. Retire the arm if dispatch already prunes the suffix.

### 2. Let short prompts interrupt long prefill at chunk boundaries

Lead — [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve), priority prefill preemption.
Arcane hook — [#128](https://github.com/steveseguin/b70-optimization-lab/issues/128), `PREFILL_BETWEEN` in the wide scheduler.
The masked head is useful groundwork. Queue policy still decides how long a new arrival waits.

- Finish the current chunk, commit each slot’s cursor and state, then drain due decode work.
- Admit a bounded prompt slice by waiting time and work remaining. Age long jobs to guarantee progress.
- Keep tokenization outside the decode critical section. Track queue wait independently of device prefill time.
- A cancelled slot must release its references before reuse. A partial chunk must never publish a complete prefix.

Replay a fixed arrival trace with one long prompt, short arrivals and a continuous decoder.
Compare FIFO, equal chunks and priority chunks with identical token budgets and arrival times.
Report short p50/p95 TTFT, decoder p99 inter-token gap, long-job completion and total verified tokens/s.
The tracker’s 29× figure lacks a matched trace here. Use the latency distribution to decide.

## Wave-17C · decode submission and speculative recovery

### 3. Isolate regular Level Zero command-list replay

Lead — [tolewis/TensorFold](https://github.com/tolewis/TensorFold) and [ashhart/TensorFold #6771](https://github.com/ashhart/TensorFold/pull/6771).
The harvest says the timing bundled kernel changes. Hold kernel binaries, launch shapes and arithmetic fixed.
GDN state replay and replaying a recorded GPU submission list solve different problems.

- Begin with one B70, one slot, greedy decode, stable allocations and a fixed graph segment.
- Put position (`DPOS`), lengths and other changing scalars in a device parameter block.
- Order its update before execution. Never overwrite parameters still consumed by an in-flight step.
- Key recordings by graph, device, shape, mode and allocation generation. Invalidate on buffer replacement.
- Fall back to ordinary submission on an unrecorded shape. Count fallbacks and recording time.

Compare identical immediate and recorded runs. Separate CPU submit time, GPU gaps, execution time and wall time.
Exercise position rollover, slot reset, KV growth, mode changes and a final short verify batch.
Keep replay only if the same kernels return exact outputs and fresh sessions recover the setup cost.

### 4. Re-anchor the drafter on the first rejected row

Lead — [lxe technique index](https://inference-optimization.lxe.co/api/techniques), rejected-row draft re-anchoring.
Count verifier rows whose hidden state is already available when the draft chain breaks.
For accepted length `a`, identify the verifier row that predicted the correction at the accepted-prefix boundary.
Use its state only if the drafter expects that precise token alignment and representation.

1. Commit the accepted prefix and the unchanged target’s correction once.
2. Discard speculative KV, recurrent deltas and draft taps beyond the committed boundary.
3. Feed the correction with the valid saved state. Recompute if the required post-correction state is absent.
4. Compare the next draft input against a clean rebuild, including absolute position and per-slot history.

Force first, middle and last rejection, full acceptance, EOS and a cancellation between verify and commit.
Measure recovery forwards per rejection, retained bytes, accepted length and wall time per emitted token.
A higher acceptance rate alone cannot justify retaining an extra hidden-state tensor.

### 5. Make batched multi-slot MTP pay for useful rows

Lead — xe-serve’s **1207 multi-slot MTP** work. Treat 1207 as a source label.
The harvest reports Qwen4 already batches speculation but uses fixed depth on the wide MTP path.
The experiment is per-slot draft budgeting plus compact verification, with fixed-depth batching as control.

- Predict a small depth from recent accepted lengths and measured marginal verify cost per slot.
- Pack live rows as `(slot, generation, depth, absolute_position)`. Carry explicit offsets through scatter.
- Reset CPU selector history at every slot boundary in `qwen4_dflash2.hpp` if sharing that helper.
- Never let the first candidate in slot B inherit the last candidate of slot A.
- Commit and roll back per slot. Keep the unchanged target as sole authority for emitted tokens.

Test C=1/2/4, unequal lengths, opposite acceptance patterns, permuted slots, mid-step EOS and slot reuse.
Compare each output against its isolated greedy run. Count padded rows, rejected rows and tokens per verify.
Use a separate DF2 test for the selector hazard. MTP and DF2 have different state contracts.

### 6. Reuse sparse indices only where identity is provable

Lead — lxe sparse indexer draft reuse, alongside [supernovae’s TensorFold #6432](https://github.com/ashhart/TensorFold/pull/6432).
16W-C explicitly found `B70_MTP_SHARE_QSA_INDEX` already implemented. First log which wide shapes bypass it.
Trace indexer calls by layer, query identity, slot generation, visible KV range, causal mask and top-k policy.
Compare the ordered indices, including tie breaks, against independent selection on the same inputs.
Reuse identical selections within a step. Invalidate on rollback, append, slot recycling or a changed query.
If draft and target queries differ, keep any approximation draft-only and recompute target selection exactly.
Sweep below, at and above the 2,048-block dispatch threshold. Include equal scores and ragged batches.
Report avoided scans and selection time separately from the existing P2P gather. Close if eligible duplicates are zero.

## Wave-17D · repeated turns and cache placement

### 7. Explain misses before routing by prefix

Lead — xe-serve Cache-Miss Inspector and the [Arcane restoration report #272](https://github.com/steveseguin/b70-optimization-lab/issues/272).
The harvest flags cached-token counters without replica affinity. A counter cannot distinguish eviction from misrouting.
Attach a bounded reason code to the existing `X-Arcane-Trace-Id` in `universal_server.py`.
Record eligible, matched and restored token counts, worker generation, queue delay and restore duration.
Distinguish cold, incompatible identity, partial boundary, evicted, wrong replica and restore rejected.
Keep prompt text, tool arguments and raw cache keys out of traces.
Compare least-loaded routing with predicted queue wait plus restore plus residual prefill time.
Test a busy hit versus an idle miss and stale affinity after worker replacement. The worker revalidates every hit.

### 8. Move snapshot copies off the foreground path

Lead — TensorFold [#6767](https://github.com/ashhart/TensorFold/pull/6767) and [#7481](https://github.com/ashhart/TensorFold/pull/7481).
Arcane already has `HostPrefixCache`. The experiment separates foreground synchronization from total transfer cost.
Capture an immutable generation at a committed boundary. Retain its storage until the copy fence completes.
Queue bounded chunks into pageable host storage. Measure actual overlap because the driver may stage synchronously.
Publish only after KV, recurrent state, positions and metadata for every rank are complete.
Drop an optional snapshot on backpressure. Do not let pending copies retain unbounded device or host memory.
Compare disabled, synchronous and asynchronous snapshots on identical repeated-turn traces.
Report foreground pause, copy bytes, peak RSS, peak VRAM, decode contention and restored-token equality.

### 9. Add COW above the 2 MiB allocator

Lead — [Danmoreng’s xe-serve pool proposal #25](https://github.com/SergiioB/xe-serve/issues/25) and xe-serve Tier-2 KV blocks.
The tracker mentions 1,024-token logical blocks. Compute bytes per layer and rank before choosing their mapping.
A token block and a 2 MiB physical page have different boundaries. Never assume a one-to-one mapping.
Share sealed blocks by reference. Copy a shared partial tail before the first write and keep new tails private.
Map at stable slot addresses. Defer unmapping until all readers retire, including in-flight snapshots.
Pair hybrid KV with the matching GDN or convolution checkpoint. Reject an incomplete checkpoint.
Fork at block−1, block and block+1, diverge both children, cancel one, evict the parent and continue the survivor.
Measure copied bytes, physical pages, fragmentation and restore p95. The queued 9.62× is unverified here.

### 10. Turn Anthropic `cache_control` into explicit prefix boundaries

Lead — xe-serve’s Anthropic-compatible cache hints. Start with a documented subset and explicit unsupported cases.
Resolve a requested breakpoint against the final templated token stream, including tools and role separators.
Key by tenant, model revision, tokenizer/template, adapter, arithmetic mode, modality identity and exact prefix.
Treat the hint as permission to consider a boundary. A hit still requires complete compatible state.
Compare hinted and automatic caching on identical turns. Report actual cache creation and read counts separately.
Test changed tool schemas, a one-token edit, mode switching, expiry and a different tenant with identical text.
On a full hit, recompute the final sampling decision when needed. A saved greedy token cannot serve a new seed.

## Conditional kernel work and community controls

### 11. TP DF2 head — measure the remaining merge

[tolewis / TensorFold #6796](https://github.com/ashhart/TensorFold/pull/6796) points to tensor-parallel drafting.
The older tracker already records `df2_lm_head` sharded at 0.049 ms on four cards. Re-time it on the current shape.
Split projection, local top-k, transfer and `merge_topk16_local` timers before changing the partition.
For wide batches, merge rank-local candidates per slot with deterministic global token-ID ties.
Compare against full-vocabulary selection on ties, uneven shards and empty slots. Stop if transfer is negligible.

### 12. Chunked-WY Gated DeltaNet — keep the exact recurrence as oracle

[TensorFold #7483](https://github.com/ashhart/TensorFold/pull/7483) suggests expressing a chunk of recurrent updates as tiled matrix products.
The harvest reports **199/320 matching token positions** on the faster run. That fails the lossless gate.
16S-B already wired `GdnXmxChunkPrepKernel` and `GdnXmxSeqKernel` in `qwen35_graph.hpp`.
Two-card Ornith 1080p Balanced TTFT fell from 806.3 to 673.8 ms. The separate Lossless control stayed exact.
Compare boundary states and per-row outputs on partial chunks, resets and split prompts before timing WY.
Preserve the recurrence’s rounding order for a lossless path. Keep changed arithmetic isolated and default-off.

### 13. llama.cpp SYCL — borrow the comparison, isolate the kernel

- [ljedrz’s Inkling and Q8_0 candidates](../community/ljedrz-inkling2-sycl/STATUS.md) have static review only.
  Check actual GGUF tensor types first. Time M=1 Q8_0 weight reads separately from long-prompt attention.
- [mndodd’s Qwen3.6-27B Q8_0 fork](../community/mndodd-qwen36-27b-llamacpp-sycl/STATUS.md) has `B70-verified` target-only TP1/TP2 rows.
  Speculation is `B70-tested`. Reuse the split logits and token gates against [upstream SYCL](https://github.com/ggml-org/llama.cpp).
- Require the same quant, row pitch, context and output policy. A Q8_0 win cannot price Bonsai ternary or XeBit4.

### 14. vLLM XPU — test phase identity and quality independently

- [dominick253](../community/dominick253-qwen38-27b-fp8-uniform-decode-alias/STATUS.md) and [bosd](../community/bosd-qwen36-35b-a3b-uniform-decode-alias/STATUS.md) flag uniform-decode shape aliasing.
  Feed equal row counts from prefill, decode and verification. Assert the phase and state updates selected by each path.
- [SergiioB’s INT4 G16 sweep](../community/sergiiob-vllm-hf-int4-g16-xpu/STATUS.md) gives B70-tested TP and oneCCL controls.
  Compare collective time and synchronization at equal batch shape before considering a change to fused peer reads.
- [Qwen3.8 GPTQ MTP4](../community/sergiiob-qwen38-27b-vllm-xpu/STATUS.md) matched its target while the target failed a Python canary.
  Keep target quality and speculative parity as independent gates. The [Qwen4 FP8 TP2 intake](../community/dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/STATUS.md) remains community-reported.

## Decision protocol

1. Record checkpoint, quant, runtime revision, device BDFs, TP, mode, full 16-bit KV, prompt hashes and output demand.
2. Screen one card with counters and exact state checks. For shape-dependent drift, run the production GEMM census first.
3. Compare greedy streams to the unchanged target. Gate changed arithmetic separately and preserve the original control.
4. Batch survivors into fresh-server ABBA runs with at least two launches per arm and identical workload distributions.
5. Keep cold prompts unique within each server. Report cache replay, mixed arrivals and operator timings separately.
6. Record failed arms, faults and explicit skips. Stop each test server after measurement.
7. Advance the first exact arm that removes measured work and improves the intended endpoint beyond control drift.

**First handoff** — collect final-block row counts and the mixed-arrival timeline. Those two traces decide Wave-17B.
