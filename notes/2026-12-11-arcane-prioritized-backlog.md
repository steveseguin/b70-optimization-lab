# Arcane master roadmap · 11 December 2026

**Dispatch first** · Contain #228, reproduce the field failure and establish the C++ build baseline.
**17A** protects correctness and shortens the edit loop. **17B** adds native constrained generation and screens kernel fusions.
**17C** brings up DeepSeek-V4.1-Flash PP=6 and grows Qwen3.8 KV on demand. **17D** covers reuse, serving and hardware.
**Zero Gemma-4 packages** across all four waves. No shared-kernel result qualifies another model.

## How to use this backlog

One row is one **25–35 minute** package for one owner. End with a fixture, a focused diff, a measured screen or a documented blocker.
Full builds, long-context tests and hardware runs may outlast a package. Separate setup, execution and verdict where necessary.
The baseline is the supplied harvest, four Astra63 audits and PR triage at `8f53378a1f`, with separate Wave-16Z edits including `ffbf1ccf`.
Recheck the named behavior at dispatch. Where it already works, run the missing regression and preserve the evidence.
All scores and performance targets are planning judgments. No new measurements are claimed here.

### ROI scoring

Read each score as **I/C/E/T → ROI**. Impact 5 prevents silent corruption or unlocks a lane, 3 removes recurring friction.
Confidence 5 means a reproducer or clear invariant, 3 a plausible mechanism, 1 an untested hypothesis.
Effort 1 means an isolated fixture, 3 a code change plus test, 5 a difficult integration slice. Every slice stays timeboxed.
TU isolation 5 means independent files and objects, 3 one private translation unit, 1 a shared header or central dispatcher.
**ROI = 3I + 2C + T − 2E**. Rank ready work by score. P0 containment, dependencies and exclusive file ownership take precedence.
Break ties by downstream work unlocked, then the cheapest decisive test. Keep the first available graph slot for A01 regardless of score.

### Ranked queue by wave

- **17A · safety and review** — **28** A04, A12 · **26** A06, A09, A20 · **24** A21, A27, A28 · **23** A30, A32, A34, A35 · **22** A01, A07, A11, A22 · **21** A08, A14, A17, A19 · **20** A10, A16, A18 · **19** A23, A25, A31 · **18** A02, A13, A24, A26, A29 · **16** A03, A15 · **15** A33 · **14** A05
- **17A · C++ speed** — **23** S1 · **21** S2 · **19** S3, S4, S6, S7 · **17** S5 · **14** S8
- **17A · TU split** — **19** T4 · **18** T0 · **17** T1, T2, T3, T5, T6, T7 · **15** T8
- **17B** — **26** B01 · **21** B02, B07, B11 · **19** B03, B13 · **17** B04, B05, B06, B09, B10, B14, B15, B16, B18 · **16** B17 · **15** B08, B19 · **14** B20 · **12** B12
- **17C** — **26** C01, C10 · **21** C02, C03 · **20** C13 · **18** C12 · **17** C04, C05, C06, C09, C15, C17 · **16** C07, C11, C16 · **14** C08 · **13** C14
- **17D** — **23** D17, D20 · **21** D01, D04, D05, D07, D08, D10, D14 · **19** D12, D13, D18, D19 · **18** D09 · **17** D02, D03, D06, D15 · **16** D16 · **15** D11

### File and build ownership

- `Q` = `qwen4_graph.hpp`, `M` = `tp_allreduce.hpp`, `H` = `tp_p2p_hc_fused.hpp`, `E` = `b70_engine.cpp`.
- `K` = `xe2_gemv.hpp`, `O` = `xe2_ops.hpp`, `V` = `xe2_vmm_kv.hpp`, `D` = `qwen4_dflash2.hpp`.
- Bare filenames identify runtime basenames. `+` denotes a proposed private path. Resolve role names to actual paths before dispatch.
- A row owns only its listed writes plus a private test and receipt named for its ID. Other files are read-only.
- Parallel rows require disjoint writes **and** disjoint affected objects. Compare compiler dependency lists before launching builds.
- Header fan-out overrides different filenames. Serialize overlaps, including `tokenizer.hpp` versus Qwen4 and `K` versus `O`.
- Freeze interfaces before parallel work. One integrator owns build manifests, command dispatch and graph call sites in successive slots.
- Keep private build directories per track. Compare timings on one controlled build host. Run one GPU lane per host at a time.
- First ready batch **A01 + A04 + A06 + A09 + A12 + A20 + A30**. Only A01 edits production C++.
- Next split **A02 + A27 + A32 + A35 + S1**. Collect S1 timings after other builds drain. Queue A03 then A05 on the TP path.

## Wave-17A · Safe results and faster C++ iteration

### A1 · Quarantine failed requests before output

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| A01 | 5/5/2/1 → **22** | `Q` | **P0 #228 containment.** Route affected mailbox users to host rendezvous. Confirm actual fallback on FP32, BF16 and QSA gathers. |
| A02 | 5/5/4/1 → **18** | `M` | Use supported system-scope release/acquire atomics. Validate imported owner tags individually. Unsupported IPC atomics or a rank permutation must fail the fast-path probe. |
| A03 | 5/4/4/1 → **16** | `M`, `H` | Guard every peer consumer, including fused HC, on rendezvous success. Inject a delayed rank and sticky failure. Poisoned partials and block IDs must stay unread. |
| A04 | 5/5/1/5 → **28** | `+tests/mailbox_fault/` | Build the #228 oracle. Delay each rank in turn, fail a second collective, assert zero token, snapshot or success record on every rank. |
| A05 | 5/4/5/1 → **14** | `Q` | Copy status before the existing fence, propagate failure to all ranks, drain queues and rebuild the session. Phase reset alone must fail. Re-enable only after A02–04 pass. |
| A06 | 5/5/2/5 → **26** | `+tests/field_327/` | **#327** Replay one slot, two clients, MTP2 near context limit. Capture first HTTP failure, worker exit and parser outcome separately with retries disabled. |
| A07 | 5/5/3/3 → **22** | Serving worker lifecycle module | **#328/#335** Diff Wave-16Z drain and rejection handling first. Fail queued and active futures on worker death, release slots once, then run A06. |
| A08 | 5/5/3/2 → **21** | `E` | Validate prefill length, IDs, remaining context and wide request shape before mutation. Invalid prefill must preserve the pending token and next valid continuation. |
| A09 | 5/5/2/5 → **26** | `+tests/mode_history/` | Reproduce `F(4) → W 1 0:0:42 → F`, skipped positions, rewind, sampling plus wide, stale picture IDs and failed refresh. Assert atomic rejection. |
| A10 | 5/5/3/1 → **20** | `Q` | Enforce continuity for all layouts. Reject incompatible serial/wide transitions and unsupported wide sampling before staging. Run A09 with three-gram PLE. |
| A11 | 5/5/2/1 → **22** | `Q` | **#317** Bound dense-only wide slots to the exact range. At 2,051 tokens there are 512 complete blocks, at 2,052 there are 513. Reject the divergent step before writes. |
| A12 | 5/5/1/5 → **28** | `+tests/geometry/` | Cover zero heads, 24 Q / 6 KV / TP4, invalid GQA, non-128 GDN state, bad indexer sizes and valid replication. Require rejection before allocation. |

### A2 · P1 model, state and loader integrity

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| A13 | 5/5/4/1 → **18** | `Q`, `+qwen4_geometry.hpp` | Use one checked geometry plan for GGUF and Safetensors. Prove exact head coverage for each rank and run A12 on both loaders. |
| A14 | 5/5/3/2 → **21** | `xe2_host_cache.hpp` | Replace an unknown-prediction entry as one complete snapshot. Replay history H, fresh F H, exact hit. Check KV, GDN, PLE, draft, next ID and LRU bytes. |
| A15 | 5/4/4/1 → **16** | `Q` | Bind snapshots to arithmetic and chunk boundaries. Replay incompatible tails. Compare cold 256 versus 128+128 at HC K=8192, including state and logits. |
| A16 | 5/5/3/1 → **20** | `Q` | **#326** Check effective projector identity on every old-ID lookup. Test mode 0→1→0 and 1→0 without re-registration, including failed refresh. Compare fresh processes. |
| A17 | 5/4/2/2 → **21** | `qwen35_vision.hpp` | Cap raw bytes with checked arithmetic before reading. Reject the 128 × 16,384² RGB case even when projected rows fit. Retain a small exact clip control. |
| A18 | 5/5/3/1 → **20** | `Q` | Keep publisher BF16 XeBit4 auxiliaries for Lossless or reject the label on requantized uploads. Verify LM head, HC and beta/alpha identities after mode changes. |
| A19 | 5/5/3/2 → **21** | `engine.hpp`, `safetensors.hpp` | **#209** Share required MTP tensor and shape validation between dispatch reporting and startup. A count-correct malformed override must fail both. |
| A20 | 5/5/2/5 → **26** | `+tests/catalog_caps/` | **#301** Stub old v1.6 and capable runtimes. Exercise MLA, LFM2 and explicit embedded MTP. Assert zero weight bytes transferred on incompatibility. |
| A21 | 5/5/3/5 → **24** | `catalog.py` | Check installed and downloadable runtime capabilities before model transfer. Report the missing feature and compatible choice. Pass A20 offline. |
| A22 | 5/5/3/3 → **22** | `inkling2_tu.cpp` | **#195** Reserve optional snapshot host memory before submission. Inject allocation failure after valid prefill. Preserve inference, surface explicit save and device errors. |
| A23 | 5/4/3/2 → **19** | `xe2_gdn_xmx.hpp` | Lease scratch per queue and chain segment events. Race two queues through resize and verify output and scratch lifetime against serialized execution. |
| A24 | 5/4/3/1 → **18** | `Q` | Own IPC imports with an unwind guard that closes before exported allocations. Inject post-prewarm draft attachment failure and check close order and outstanding handles. |
| A25 | 5/4/3/2 → **19** | `device.hpp` | Provide a queue-completion upload helper for discarded-event queues. Poison reused Q4 staging and compare uploaded bytes before converting Q and D call sites. |
| A26 | 5/4/3/1 → **18** | `Q`, `D` | Adopt A25 at affected upload waits. Exercise normal and discarded-event queues, late failures and repeated staging-buffer reuse. |
| A27 | 5/4/2/5 → **24** | `+tests/mla_334/` | **#334** Run IQ3_S and IQ1_S controls on `ae4b19a7db`, current flag-off and flag-on. Record routed-expert policy separately from prefill XMX. |
| A28 | 5/4/2/5 → **24** | `+tests/transport_229/` | **#229/#307/#312** Trace staged versus direct input/output rounding. Test 129 with chunk 128, dense 2→1→2 occupancy and rejected-tail MLA continuation. |
| A29 | 5/4/3/1 → **18** | `Q` | Keep one-row prompt tails and slot prefill under prefill transport. Compare A28 to explicit FP32 and log effective GDN precision overrides. |

### A3 · Recover useful review work without replaying old changes

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| A30 | 4/5/2/5 → **23** | `+tools/cache_trace_286.py` | **#286/#285** Port the trace comparison independently. Cover retry, edit, continuation, exact capacity, one byte over and eviction. Compare saved prompt work and bytes. |
| A31 | 4/4/3/5 → **19** | `+tests/cache_policy_286/` | Check trace accounting against a hand-computed LRU walk, duplicate keys, zero budget and oversized entries. Separate simulated deltas from engine measurements. |
| A32 | 4/5/2/5 → **23** | `+tests/tokenizer_283/` | **#283/#282** Pin the actual Qwen3.5 artifact and golden IDs. Cover mixed scripts, combining marks, digits, whitespace and literal special-token text. |
| A33 | 4/4/3/1 → **15** | `tokenizer.hpp` | Port only the corrected opt-in Unicode profile. Preserve ordinary versus special encoding and default IDs. Run A32 outside Qwen4 rebuilds. |
| A34 | 4/5/2/5 → **23** | `+tests/prompt_284/` | **#284/#329** Gate whole rendered prompts, E/E0 splits, developer/system roles, thinking, reversed tool results and EOS. Keep profile opt-in on any mismatch. |
| A35 | 4/5/2/5 → **23** | `+tools/fresh_concurrency.py` | **#177/#291/#160** Distinct warmup and measured prompts, cached-token evidence, observed draft depth and first-token clock. Use N−1 intervals after first token. |

Leave #144 closed. Salvage dependency checks under #137. Triage marks #331/#333 integrated.
#332 and #269 have receipts. #275 was a measured no-go. #87 has attribution. No implementation slots for those items.

### A4 · Seven C++ speed tracks

**Objective** Reduce clean build, one-leaf edit and shared-header rebuild time without stale device code.
Run S1 first to fix the comparison. S2–S7 use separate probes and build roots. Only S8 edits the production build script here.
Collect wall time, peak RSS, compiler invocations, object bytes and rebuilt TU names for the same compiler, flags and target.

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| S1 | 4/5/2/5 → **23** | `+build_probes/baseline/` | Record clean, no-op, CLI edit, Qwen edit and common-header edit. Separate host parsing, SYCL device compile, AOT and link time. |
| S2 | 4/5/3/5 → **21** | `+build_probes/deps/` | **#137 H2** Hash resolved dependencies, compiler/backend identity and flags. Catch preserved mtimes, include shadowing, changed system headers and same-path tools. |
| S3 | 4/4/3/5 → **19** | `+build_probes/includes/` | Rank transitive parse time. Trial a small device-only TP sum/wire header outside production. Verify the fused HC object drops host scheduler dependencies. |
| S4 | 4/4/3/5 → **19** | `+build_probes/variants/` | Measure guard coverage for the experimental GDN body and Qwen-only TP3 instantiations. Keep standalone TP3 tests. Compare kernel inventory and compile time. |
| S5 | 4/3/3/5 → **17** | `+build_probes/pch/` | Try a stable host-only precompiled header. Change one macro, target and compiler in turn. Discard on invalid reuse or negligible edit-loop savings. |
| S6 | 4/4/3/5 → **19** | `+build_probes/jobs/` | Sweep bounded compile concurrency within available RAM. Preserve locks and parallelism. Record peak RSS and reject configurations that cause memory pressure. |
| S7 | 4/4/3/5 → **19** | `+build_probes/link/` | Measure host-only relink and per-object device/AOT reuse with identical flags. Force misses on target change. Check binary startup and kernel resolution. |
| S8 | 4/4/4/2 → **14** | `build.sh` | Integrate the best proven change alone. Replay S1 and S2, including two simultaneous builds. Keep reuse off for compiler comparisons until validated. |

### A5 · Seven-TU split

Proposed ownership defines seven production objects in scope. Inventory existing objects first and reuse their filenames where possible.
Move one shallow seam per package. Keep one external definition per factory, private graph types and no concrete graph includes in the entry TU.
T0 fixes signatures. T1–T7 prepare isolated implementations. T8 alone removes old definitions and switches the build after each passing link.

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| T0 | 4/5/3/2 → **18** | `+engine_factories.hpp` | Declare opaque factories and metadata queries with explicit ownership/error contracts. Compile a host-only consumer without SYCL graph headers. |
| T1 | 4/4/3/3 → **17** | `E` | **1 · CLI/protocol.** Dispatch through T0. Replay malformed input, mode changes and exit. Confirm a CLI edit rebuilds only the entry object. |
| T2 | 4/4/3/3 → **17** | `+qwen4_tu.cpp` | **2 · Qwen4.** Own graph and DFlash attachment. Link TP1/2/4 dispatch and compare supported modes and first-token fixture. |
| T3 | 4/4/3/3 → **17** | `+qwen35_tu.cpp` | **3 · Qwen3.x.** Contain vision and projector dependencies. Compare text-only dispatch and one picture registration. |
| T4 | 4/5/3/3 → **19** | `inkling2_tu.cpp` | **4 · Inkling.** Reuse the existing boundary. Confirm A22 and verify another family's edit does not recompile Inkling. |
| T5 | 4/4/3/3 → **17** | `+mla_tu.cpp` | **5 · MLA.** Isolate routed-expert and PromptLookup implementation. Preserve A27 comparator settings at the factory boundary. |
| T6 | 4/4/3/3 → **17** | `+dense_tu.cpp` | **6 · Dense.** Keep TP transport dispatch private. Replay the A28 occupancy transition and inspect symbol ownership. |
| T7 | 4/4/3/3 → **17** | `+lfm_tu.cpp` | **7 · LFM.** Fence convolution and expert dispatch here. Check LFM2/LFM3 capability output and unsupported format errors. |
| T8 | 4/5/4/1 → **15** | `build.sh`, `engine.hpp` | Register objects once. Check duplicate symbols, missing device images, unchanged dispatch for untouched families and S1 incremental rebuild counts. |

**A exit** No failed-step publication. All P1 reproducers pass or the affected path rejects safely. Report build timing with the dependency matrix.
Proceed with independent B fixtures during A. Keep paths implicated by a failing A gate disabled until their targeted checks pass.

## Wave-17B · Native structured output and kernel fusions

### B1 · C++20 json_object / json_schema bitmask engine

**Target** Under 1 µs p99 CPU time per steady-state mask lookup and state advance on a named host.
Report lookup, advance, mask construction on miss, schema compilation, device transfer and total sampler latency separately.
Use real vocabulary size, varied reachable states, nested objects, arrays, strings and dead ends. Record sample count, p50/p95/p99 and peak bytes.
A hot-state result cannot establish the cold or end-to-end target. No Python callback, per-token JSON reparse or full-vocabulary scan on hits.

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| B01 | 5/5/2/5 → **26** | Serving response-format parser | Fail closed on unsupported formats and schema keywords before streaming. Advertise only wired modes. Test malformed, absent and explicit strict requests. |
| B02 | 4/5/3/5 → **21** | `+constraints/contract.hpp` | Freeze immutable compiled grammar, slot-local cursor, token-byte table, packed 64-bit mask view, checkpoint and rollback API. Define explicit empty-set failure. |
| B03 | 4/5/4/5 → **19** | `+constraints/json_machine.cpp` | Implement incremental object-root JSON with a bounded stack. Test escapes, UTF-8 split across tokens, surrogate pairs, numbers, whitespace and trailing garbage. |
| B04 | 4/4/4/5 → **17** | `+constraints/schema.cpp` | Compile a declared subset covering types, properties, required keys, enums, arrays and additionalProperties. Reject unsupported recursion and constraints explicitly. |
| B05 | 4/4/4/5 → **17** | `+constraints/vocab.cpp` | Build a byte trie from decoded token pieces keyed by tokenizer identity. Cover multi-character delimiters, byte fallback, empty pieces and special IDs. |
| B06 | 4/4/4/5 → **17** | `+constraints/masks.cpp` | Traverse B05 against B03/B04 once per new state. Intern immutable masks by grammar, tokenizer and complete cursor state. Bound storage and test eviction. |
| B07 | 4/5/3/5 → **21** | `+tests/constraint_oracle/` | Enumerate allowed IDs independently for small vocabularies. Fuzz split tokens, nested required keys, invalid prefixes and EOS. Require zero mask disagreements. |
| B08 | 4/3/4/5 → **15** | `+tools/constraint_bench.cpp` | Measure the stated target with fixed CPU/build identity, timer overhead and hit/miss counts. Include changing schemas and concurrent slots. Retain the distribution. |
| B09 | 5/4/4/2 → **17** | Target sampler implementation | Apply eligibility before selection and normalization. Preserve penalties, ties and seeded RNG. EOS only in accepting states. Empty masks return a typed error. |
| B10 | 5/4/4/2 → **17** | Engine generation loop | Advance only on committed target tokens. Test rollback after rejected drafts, cancellation and slot reuse. Disable unsupported speculative combinations explicitly. |
| B11 | 4/5/3/5 → **21** | Serving request adapter | Wire both formats after B07/B09/B10. Validate complete streamed and non-streamed responses independently. Treat length truncation as incomplete. |
| B12 | 3/3/3/3 → **12** | `+constraints/sparse_sampler.cpp` | **#288** Only after B11, compare sparse iteration with dense masks across allowed-set sizes. Preserve exact selected IDs, RNG and empty-set behavior. |

### B2 · Kernel screens in expected return order

First capture production shape frequencies and baseline dispatch counts. Change one mechanism per screen.
A launch saved establishes the mechanism. Require operator exactness and full request timing before changing a default.

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| B13 | 5/4/3/2 → **19** | `Q` | **#295** Combine eligible zero-repack Q8_0_P Q/K/V dispatches. Retain original offsets, per-projection guards and reduction trees. Compare all three outputs and tails. |
| B14 | 5/4/4/2 → **17** | `K` | **#318** Reuse activations across two adjacent 16-column Q6_K grouped-down tiles. Check FP32 order, odd tiles, spills, bytes read and whole prefill. |
| B15 | 4/4/3/3 → **17** | LFM dense projection TU | **#306** Combine Q8_0_P R2 Gate/Up workgroups in one dispatch. Compare both pre-SwiGLU buffers bitwise and count launches. |
| B16 | 4/4/3/3 → **17** | `dense_graph.hpp` | **#287** Sweep packed DPAS above eight rows and at prompt tails. Check NVFP4 crossover and reject incompatible raw/repacked dispatch. |
| B17 | 4/4/3/2 → **16** | `D` | Preserve isolated injection arithmetic for accepted counts [8,1]. Compare FC, KV and draft state before combining grid submissions. Record launches per verified step. |
| B18 | 4/4/3/3 → **17** | Inkling score kernel | **#232** Derive active eight-query groups from small-M wide schedules. Compare saved scores, masked tails and downstream IDs, including partial groups. |
| B19 | 4/3/3/3 → **15** | Inkling shortlist kernel | **#271** Keep base tiles fixed and prompt extras ordered. Compare against `8c0629fa41` D17/D18 with duplicate extras and tie cases. |
| B20 | 4/3/3/2 → **14** | `H` | Share owner-copy work only after A05. Preserve HC tiles, QSA row boundaries, padded tails and rank order. Compare peer bytes and total step latency. |

**B exit** Test constrained and unconstrained traffic together. Report verified output tokens per second including rejected drafts.
Batch surviving kernels into matched endpoint gates. Park neutral variants with their exact shape, patch and reopen condition.

## Wave-17C · DeepSeek-V4.1-Flash PP=6 and dynamic KV

### C1 · Six physical B70s, six consecutive pipeline stages

Prior six-card tensor-parallel evidence does not qualify PP=6. Start with one microbatch and host-staged transfers.
Use one context per card on the 15 GiB host. Inventory free device bytes, bounded host staging and physical PCI identity before loading.
The first useful result is an exact single-request pipeline. Measure pipeline fill, steady state and drain separately.

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| C01 | 5/5/2/5 → **26** | `+pp6/inventory.py` | Pin publisher revision, tensor names, quantization, layer sizes, embedding/head ties, routed experts and state. Fail on missing, duplicate or unexplained tensors. |
| C02 | 4/5/3/5 → **21** | `+pp6/partition.py` | Assign contiguous layer intervals across cards 0–5. Include KV growth, scratch, expert peaks and endpoint weights. Prove one owner per layer and a feasible margin. |
| C03 | 4/5/3/5 → **21** | `+pp6/boundary.hpp` | Specify activation dtype, layout, residuals, positions, sequence and microbatch IDs. Round-trip synthetic boundary records and reject mismatched shapes. |
| C04 | 4/4/4/5 → **17** | `+pp6/stage_loader.cpp` | Load one interval only after a free-memory check. Bound temporary copies, release staging promptly and unwind a failed stage without affecting peers. |
| C05 | 4/4/4/5 → **17** | `+pp6/transport.cpp` | Use two bounded host buffers per active edge with producer and consumer events. Test delayed stages and failed copies. Never recycle a live buffer. |
| C06 | 4/4/4/5 → **17** | `+pp6/scheduler.cpp` | Simulate six ordered stages and five edges. Trace fill/drain, cancellation and backpressure. Sequence gaps must abort before logits escape. |
| C07 | 5/3/4/3 → **16** | `+pp6/stage.cpp` | Run a single contiguous interval with real weights. Compare boundary tensors against the matching unsplit layer trace before extending to six stages. |
| C08 | 5/3/5/3 → **14** | `+pp6/runner.cpp` | Chain all stages for one prompt and continuation. Compare each cut, final logits, greedy IDs and reset against the same-weight reference. Localize the first mismatch. |
| C09 | 4/3/3/5 → **17** | `+tools/pp6_gate.py` | After C08, sweep one then multiple independent requests. Log stage time, bubble fraction, edge bytes, TTFT, inter-token latency, throughput and peak memory. |

### C2 · #262 belongs to Qwen3.8, independently of PP=6

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| C10 | 5/5/2/5 → **26** | `+tests/kv_growth_262/` | Compare 8K occupied with 8K and 256K configured. Record trunk and MTP reserved, mapped, live and retained bytes separately at load, append and reset. |
| C11 | 4/5/4/2 → **16** | `V` | Implement checked close and retryable ownership for failed unmap/free. Fault-inject partial growth and teardown. Keep unresolved mappings attached to their context. |
| C12 | 5/4/4/3 → **18** | Qwen3.8 KV allocator | Grow FP16 trunk and MTP pages transactionally before writes. Test page−1/page/page+1, verifier lookahead, rewind and failed growth with old state intact. |
| C13 | 5/4/3/3 → **20** | Qwen3.8 decode TU | Wire C12 into prefill, decode, acceptance and reset. Compare against eager FP16 KV through rejected tails. Charge growth stalls to TTFT and decode p99. |
| C14 | 4/4/4/1 → **13** | `Q` | **#219/#317** Budget page-rounded growth before PLE admission. Exercise sparse high slots and release. Measure committed gaps, retained pages and reclaim. |
| C15 | 5/4/4/2 → **17** | `O` | Implement per-slot QSA planning and selected-block attention. Check exact block IDs at 2,051/2,052 and mixed slot lengths against serial selection. |
| C16 | 5/4/4/1 → **16** | `Q` | Integrate C15 before relaxing A11. Gate 8×16K and 16×8K with reset, reuse, mixed lengths, memory accounting and serial output parity. |
| C17 | 4/4/3/3 → **17** | MLA verification allocator | **#308** Lazily allocate disabled PromptLookup logits. Test 0→5→0, failed activation and reclaim. Measure memory independently of #262. |

**C exit** Keep separate receipts for PP, dynamic allocation and wide attention. A capacity claim needs a measured full-length run.
If the six-stage plan does not fit, report the limiting stage and bytes. Repartition before changing arithmetic or cache precision.

## Wave-17D · Reuse, scheduling, interfaces and G21

### D1 · Copy-on-write KV and Anthropic cache_control

Keep cache-hit experiments outside cold performance claims. Start integration only after A14–15.
Share complete immutable blocks. Snapshot identity covers tenant, model revision, tokenizer, adapter, projector, precision, positions and chunk schedule.

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| D01 | 4/5/3/5 → **21** | `+cache/block_table.cpp` | Build immutable block handles with generation counters, reference counts and deferred frees. Fork, evict the parent, cancel one child and detect stale handles. |
| D02 | 4/4/4/5 → **17** | `+cache/cow.cpp` | Copy the writable tail on first append. Fence outstanding readers before release. Inject OOM midway and prove both branches still restore correctly. |
| D03 | 5/4/4/2 → **17** | Snapshot restore TU | Pair block tables atomically with recurrent, PLE, drafter and prediction state. Compare divergent continuations, rewind and recapture to independent cold runs. |
| D04 | 4/5/3/5 → **21** | `+tests/cache_isolation/` | Fake the clock and force eviction during active reads. Test tenant, model, mode, image, TTL and failed-publication isolation. Assert no cross-client hit. |
| D05 | 4/5/3/5 → **21** | Anthropic request parser | Parse supported `cache_control` breakpoints and TTLs. Reject unsupported combinations explicitly. Preserve exact system, tools and content ordering. |
| D06 | 4/4/4/5 → **17** | `+cache/anthropic_policy.py` | Admit only compatible completed prefixes. Exercise fresh create, read, partial miss, expiry and budget pressure using A30 traces and D04. |
| D07 | 4/5/3/5 → **21** | Anthropic usage serializer | Report created, read and uncached input tokens without double counting. Match streaming and final usage after eviction, cancellation and full misses. |

### D2 · Serving improvements

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| D08 | 4/5/3/5 → **21** | `+tests/priority_128/` | **#128** Replay long prompts alongside short arrivals and active decodes. Record queue delay, TTFT p50/p95, decode gaps, starvation and cancellation latency. |
| D09 | 5/4/4/3 → **18** | Prefill scheduler | Yield at canonical chunk boundaries. Bound priority bursts, age waiting requests and preserve decode service. Compare D08 to FIFO with identical prompt IDs and logits. |
| D10 | 4/5/3/5 → **21** | `+api/embeddings.py` | Define `/v1/embeddings` capability checks, ordered batches, input limits, encoding and usage. Reject unsupported pooling or dimensions before engine work. |
| D11 | 4/4/4/3 → **15** | Embedding model adapter | Extract the declared layer, pooling and normalization for one supported model. Compare single versus batch, padded inputs, vector length and reference values. |
| D12 | 4/4/3/5 → **19** | Browser frame producer | Skip only byte-identical canonical frames under the same dimensions and projector identity. Force resend after reconnect, resize or mode change. Test a one-pixel difference. |
| D13 | 4/4/3/5 → **19** | Video frame reader | **#325/#330** Use the existing #331 harness. Check duplicate indices, VFR timestamps, EOF and bounded frame pairs. Keep fallback for unverified pixel formats. |
| D14 | 4/5/3/5 → **21** | `+api/realtime_session.py` | Define the supported `/v1/realtime` text event subset. Test ordered session creation, response deltas, completion, cancellation, malformed events and explicit unsupported audio. |
| D15 | 4/4/4/5 → **17** | `+api/realtime_socket.py` | Bound outgoing queues and handle slow readers, disconnects and cancellation races. Verify one terminal event per live response and no orphaned slots. |
| D16 | 4/4/3/2 → **16** | Serving route registry | Expose D10–11 and D14–15 only on capable runtimes. Run simultaneous streaming, embeddings and realtime clients. Verify slot and usage isolation. |

### D3 · G21 qualification is per board

| ID | I/C/E/T → ROI | Exclusive writes | Deliverable and decisive check |
|---|---|---|---|
| D17 | 4/5/2/5 → **23** | `+tools/g21_preflight.py` | Audit the existing G21 build switch. Record target image, PCI ID, driver, supported subgroup widths, memory and actual selected kernels. Reject silent fallback. |
| D18 | 4/4/3/5 → **19** | `+qualification/b580/` | **Arc B580** Run the exact operator canary, small supported model prefill/decode, reset and context growth. Capture memory ceiling, output identity and fault log. |
| D19 | 4/4/3/5 → **19** | `+qualification/b60/` | **Arc B60** Repeat independently on physical B60 hardware. Check device selection, AOT coverage and the same reference vectors. Keep separate limits and timings. |
| D20 | 4/5/2/5 → **23** | `+qualification/g21_matrix.md` | List pass, fail or untested per board, model, precision and feature. A compile-only result leaves hardware pending. Link failures to the first divergent operator. |

**D exit** State precisely which model, route, event subset and physical board passed. Keep any untested combination visibly pending.

## Evidence and handoff for every wave

1. Check the lane's prior negative results and protected work. Pin source, model, compiler, build flags, hardware, transport and effective precision.
2. Save one focused diff and a deterministic failure or baseline. Screen micro-variants with a narrow exactness check and one-card timing where applicable.
3. Preserve publisher weights and full BF16/FP16 KV. Compare intermediate bytes, logits, token IDs and continuation on the same arithmetic identity.
4. Batch survivors into a preregistered end-to-end runner. Use distinct cold prompts, zero reuse, verified drafts and at least two fresh server starts per arm.
5. Report prompt and output rates separately, tails, memory, failed requests and quality. Keep diagnostics, cache hits and simulation outside headline numbers.
6. Stop experimental servers gracefully. Capture faults and run the bounded health procedure before resuming. Every omitted stage must emit `SKIPPED` with a reason.
7. Record pass, fail or pending with evidence, remaining blocker and next ready ID. Close negative arms with the four-column lane entry and a linked closeout.

**Dispatch rule** Take the highest-scoring unblocked package whose files and rebuild set are free. When a screen passes, move it to its endpoint gate.
