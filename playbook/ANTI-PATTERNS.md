# Anti-Patterns (Hardware- and Model-Agnostic)

Recurring failure modes grouped by first-principles cause. Each entry states why the approach fails, the verified evidence class behind it, and the explicit hardware, compiler or workload trigger required to re-open it.

Silicon ceilings referenced here (DRAM read/write ceilings, cache sizes, GRF/WG/SLM limits, launch and PCIe costs) are calibrated per architecture — for Intel Xe2 / BMG-G31 see [`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md) and `docs/XE2_BMG_HARDWARE_LAWS.md`.

## Measurement & Benchmarking Mirages

### Hardware Compression (FlatCCS) and Write-Combining Fake Bandwidth
- **Why it fails:** GPUs apply lossless in-memory compression (e.g. FlatCCS ~2:1 on uniform or repeating fills). Sequential uniform buffers report nearly `2x` the physical DRAM read bandwidth (`~1,045–1,174 GB/s` style mirage), while default uncached write hints (`wo_default`) look far faster than streaming writes (`~758 vs ~435 GB/s`) because dirty lines coalesce in L2 or write-combine and never drain to DRAM inside the timing window.
- **Evidence:** `b70_hw_calib` first pass with repeating `seed+gid` fills hit `1,045–1,174 GB/s`; switching to high-entropy `murmur/xorshift` PRNG drops reads to the true physical ceiling and exposes `wo_streaming` as the real write limit (`data/inference-results/hardware/intel-b70-230w-20261227/README.md`, [`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md)).
- **Re-open when:** Benchmark buffers are filled with incompressible per-element PRNG data and verified non-compressible (read ceiling stays near the calibrated physical DRAM read ceiling), and write benchmarks stream-flush or measure persistent DRAM traffic rather than L2 dirty-line absorption.

### Constant-Folded or Loop-Hoisted Synthetic Peak Kernels
- **Why it fails:** Synthetic FMA or SLM loops initialized with compile-time constants let the compiler fold entire chains of FMAs into a constant store or hoist loop-invariant SLM loads out of the loop — the kernel finishes near-instantly and reports imaginary TF/s or TB/s peaks that no real workload can reproduce.
- **Evidence:** `b70_hw_calib` had to introduce runtime kernel scalar arguments (`b_val`, `c_val`), device-loaded initial seeds (`seed_ptr`), device-sink reduction output and rotating SLM offsets `(i & 3) * 256` specifically to defeat folding and hoisting ([`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md)).
- **Re-open when:** A new peak probe is compiled and proven by SASS/ELF inspection or cycle-level timing to execute the full instruction count (data-dependent inputs that the compiler cannot prove, with non-elidable side effects on the result).

### Cold-L2-Flush Microbenchmark vs Hot-Activation Live-State Reversal
- **Why it fails:** Flushing L2 with a `64 MiB` buffer before every standalone GEMM leaves all operands cold, whereas in live prefill activations are already hot in L2 while weights stream from DRAM. A cache hint or inner-block size that reduces cold-miss latency in isolation can thrash or evict live shared activations, or help one shape bucket (`down`) while hurting another (`gate_up`) in the model.
- **Evidence:** Muse Wave-2AD standalone `Q5_K` `V3_kc128` showed `~1.03–1.05x` (and `Q6_K down` `MT4` looked `<1x` standalone), yet live `Q5_K gate_up` V3 regressed `144.5→146.9 ms` (`+1.65%`), dragging `P4096` net to `+0.37%`. In Wave-2AE `XHint::cached` regressed wide `gate_up` vs `down` until gated by `K`, and disabling Q5 V3 (`Q5_V3=0`) beat default V3 live (`802.15` vs `792.72 tok/s`) (`results/muse-glimmer-1x-wave2ad.md`, `results/muse-glimmer-1x-wave2ae.md`).
- **Re-open when:** Standalone sweeps include a realistic hot-activation / warm-L2 arm alongside cold-DRAM flush, and the candidate passes a live model ABBA with **per-bucket** timers (every touched bucket non-regressing or net gain above noise) plus explicit rollback flags.

### Profiler-On Stage Gaps, Ideal Budgets and Replay Summations as Measured Speedup
- **Why it fails:** Profilers change queue overlap; a positive gap between profiled stage time and a modeled budget includes unmodeled work and rank skew. Nested expert/cache counters already include warmup and overlap with stage timers — summing them double-counts. Likewise host burst `us/kernel` and GPU inter-kernel gap overlap on device and must not be added together.
- **Evidence:** Upstream `fe1ec3ef8d` model documentation explicitly warns that positive gaps do not prove speedup, nested counters must never be added to stage totals, only `modeledUs` is summable for budgets, and burst/gap metrics are not additive (`data/inference-results/README.md`, `data/inference-results/hardware/intel-b70-230w-20261227/README.md`).
- **Re-open when:** Candidate savings are confirmed with the profiler **off** on fresh unprofiled timed runs (median of multiple runs), per-rank waits separated from kernel time, and each cost scenario changed one variable at a time.

## Cache/Memory/Register Traps

### Cooperative K/V-in-SLM Attention Staging (Thread-Buffer Spill Trap)
- **Why it fails:** Cooperatively staging large K (or K+V) tiles in SLM per work-group inflates SLM footprint per WG, drops resident WG occupancy and forces the compiler to allocate per-thread memory buffers (`thread_buffer_kernels`, `ptmb=True`, `tb=4`) to index/distribute the staged tiles — even when reported `spills=0`.
- **Evidence:** Muse Wave-2AD Track B `FA2-128 Q8` cooperative K/V-in-SLM was killed at `0.527x–0.631x` (`0.52x–0.63x` speedup, `1.6–1.9x` slower than V3, best variant `34.27 ms` vs `21.64 ms` at 131K) despite `2116/2116` bitwise PASS and `spills=0` — it had `thread_buffer_kernels=4` (`results/muse-glimmer-1x-wave2ad.md`). SLM occupancy law in `docs/XE2_BMG_HARDWARE_LAWS.md` (`<=32 KiB/WG` ceiling).
- **Re-open when:** SLM per WG stays small enough to preserve target WG residency, ELF inspection shows `thread_buffer_kernels` delta `0` and `ptmb=False` on every new kernel, and Card ABBA beats the register/L1 streaming baseline.

### `XHint::cached` on Wide-`N` / `K<=8192` Prefill GEMMs
- **Why it fails:** Forcing `XHint::cached` on weight tiles that do not fit or get reused across the live working set pollutes L1/L2 cache lines and evicts hot activation blocks; the benefit depends sharply on `K` and bucket shape (`gate_up` vs `down` behave oppositely at the same `K` threshold).
- **Evidence:** Muse Wave-2AD/2AE `Q6_K` `XHint::cached` helped `down` (`94.36→92.79 ms` after fix) but regressed wide `gate_up` (`K<=8192`); Wave-2AE shipped `K > 8192 ? cached : none` (`B70_MUSE_EXACT_TEAM` XHint fix) which lifted default live prefill from `787.74` to `792.72 tok/s` (`results/muse-glimmer-1x-wave2ae.md`).
- **Re-open when:** Tile cache hints are tuned per `(K, N, bucket)` and validated against a live multi-bucket ABBA (not one GEMM shape alone) after cache size or working-set residency changes.

### Wide `MT=4` / High-Unroll Tiles Overflowing the Fixed GRF Budget
- **Why it fails:** Doubling row tiles (`MT=2→4`) or unrolling more independent columns multiplies live accumulators, staged weight vectors and in-flight load buffers simultaneously. Because ESIMD is hard-capped at 128 GRFs/thread (ignoring `grf_size<256>`), excess live values spill to private memory or per-thread buffers, or IGC serializes loads to fit, inverting the expected ILP gain.
- **Evidence:** Muse Wave-2AD `MT=4` only won on narrow `K<=4096 && Mpad%32==0 && band_rows>128` (`wo` `+9.7%`) while losing on `down` standalone (`0.955x–0.976x`); Wave-2AC `SimtXmxAhead` `NC=2` lost across 19/19 cells (`0.69x–0.99x`); `ExactTeam` `KC=128/256` coop staging reached only `0.676x–0.927x` (`results/muse-glimmer-1x-wave2ad.md`, `results/muse-glimmer-1x-wave2ac.md`).
- **Re-open when:** Target silicon/toolchain genuinely raises per-thread GRF capacity, or `.ze_info` + `ocloc` stderr + ELF `ptmb` confirm `grf=128`, `spill=0`, `priv=0`, `tb=0` for the wider tile and it beats `MT=2` in live ABBA per bucket.

### Runtime-Indexed Local Arrays, Struct-Wrapped `joint_matrix` and K-Loop Barriers
- **Why it fails:** Runtime-indexed C arrays (`acc[m]`) cannot be promoted to GRF registers by IGC and land in `__private` scratch memory; wrapping `joint_matrix` in a struct triggers an invalid `__spirv_AccessChain` compile error; work-group barriers inside a `K`-loop serialize every SIMD lane dozens/hundreds of times per tile. Grid swizzling that breaks tile locality also destroys L2 operand sharing.
- **Evidence:** `docs/XE2_BMG_HARDWARE_LAWS.md` compiler laws #2–4 (private memory promotion, `joint_matrix` struct `__spirv_AccessChain` failure, `1.40→2.22 ms` (`-37%`) K-loop barrier penalty, `1.35→1.71 ms` grid-swizzle regression).
- **Re-open when:** Only if a newer IGC explicitly documents and demonstrates compile-time register promotion of runtime-indexed arrays / `joint_matrix` in aggregates — verified by `0` `private_mem_size` / `ptmb` in compiled output. K-loop barriers remain forbidden for GEMM inner loops regardless.

## Speculative Decoding & Policy Traps

### Static Frequency-Ranked Vocab Shortlist for the Drafter
- **Why it fails:** Restricting the draft LM head to a static top-frequency vocab slice makes drafter logits cheaper in-domain but removes legitimate rare/domain-specific tokens from proposals. Out-of-distribution acceptance rate drops, causing more partial rejections and extra draft steps that far outweigh the drafter time saved.
- **Evidence:** Muse Wave-2AD 12-prompt OOD matrix (`ctx=8192`, `gen=256`): `TOPK=1` 49K shortlist regressed OOD by `-2.7%` in Speed (`117.30→114.11 tok/s`) and `-8.1%` in Balanced (`117.30→107.84 tok/s`, overall `-4.5%` to `110.30`); Wave-2AC `wide32_topk1_30k` and `49k` also lost overall and OOD to `TOPK=0` (`results/muse-glimmer-1x-wave2ad.md`, `CURRENT.md` Wave-2AC Track C).
- **Re-open when:** Vocab restriction is context-conditioned (e.g., n-gram/retrieval boosted candidates unioned with top logits rather than a static global frequency list) and beats `TOPK=0` on overall **and** OOD means across code, math and prose suites.

### `StepK` Adaptive Shrinking on DRAM-Flat Verification Regimes
- **Why it fails:** Adaptive `K` policies assume proposing more tokens costs proportionally more verify time. On weight-bandwidth-bound models, verify at `K=15` streams nearly the same weight bytes as `K=3` (`K=15` costs only `~1.3%` more step time than `K=3`). Shrinking `K` therefore discards almost-free verified tokens and cuts throughput, especially when the policy gets stuck on a middle gear.
- **Evidence:** Muse Wave-2AE `StepKCalib` measured `stepk_ms` across gears `{3,7,15}` of `46.47 / 46.38 / 46.90 ms` (`K=15` only `+1.3%` vs `K=3`), yet `StepK=1` got stuck at `K=7` for `56/58` steps on code, dropping Balanced code `97.88→84.56 tok/s` and Speed code `94.58→85.90`. Shipped opt-in default `B70_MUSE_STEPK_CALIB=0` (`results/muse-glimmer-1x-wave2ae.md`).
- **Re-open when:** Target verify becomes compute- or KV-bandwidth-bound so measured `(verify_ms(K) - verify_ms(K_min))` per added slot exceeds the marginal acceptance value — verified by a measured cost-vs-`K` curve that is non-flat and outperforms fixed max `K` on code, math and prose.

### Tuning Spec Policies on Uniform 100%-Acceptance Replays or Ignoring Policy Eligibility
- **Why it fails:** A synthetic structured prompt (hundreds of positions per unique token ID) where every proposal is accepted behaves like an ideal copy workload; tuning tree widths, bypass thresholds or linear budget models on it overstates production acceptance and forces branching traces into a linear cost model. Bypass/shrink policies without mode/gear eligibility guards also fire inside Lossless or non-spec modes.
- **Evidence:** `data/inference-results/README.md` warns that the reference replay has `174` unique IDs over `2,048` positions with every proposal accepted — "a verification stress case", not a default-tuning workload — and that branching traces must not be forced into a linear budget (`fe1ec3ef8d`). Muse Wave-2AE audit had to add `apply_spec_policy` mode/DDTree/gear eligibility, `--spec` bypass cap and `cur_in_cands` hysteresis (`results/muse-glimmer-1x-wave2ae.md`).
- **Re-open when:** Policies are evaluated on natural multi-domain prompts (code, math, prose with real rejections and non-trivial branch factors), preserve actual step traces for model-based budgets, and pass explicit mode/eligibility unit tests.

## Numerical/0-ULP/Audit Traps

### Missing `+ 0.0f` Signed-Zero Canonicalization (or Mode-Gating It)
- **Why it fails:** Independent FMA/reduction orderings (including `int8` code unpack where codes cancel or underflow to `-2^-149`) can produce `-0.0f` where a reference adding `+0.0f` bias produces `+0.0f`. `a == b` treats them equal, so casual float compares pass while `memcmp` / bitwise `0-ULP` parity fails (`0x80000000` vs `0x00000000`). Fixing only one template mode leaves other modes broken.
- **Evidence:** Muse Wave-2AA Astra P1.1 underflow counterexample (scale `0x0001` = `2^-24`, codes `-1,0`, `X=2^-126`) produced `-0.0f` vs `+0.0f` across 4 wide Q8P paths; Wave-2AB/2AC caught guarded `+ 0.0f` (`if constexpr (Mode != 0)`) and missing `WG_SG==16` cases (`results/muse-glimmer-1x-wave2ac.md`, `CURRENT.md` Wave-2AA/2AB).
- **Re-open when:** Never remove unconditional `+ 0.0f` on FP32 reduction outputs compared against a biased reference; re-open only if the reference oracle's signed-zero convention itself is explicitly versioned and changed.

### IGC `mad` Quiet-NaN Commutativity and Unlabeled Reduction-Tree Drift
- **Why it fails:** IGC's `mad` requires the accumulator as a specific operand position and can commute multiplicative operands when NaNs collide, propagating a different NaN operand's quiet-NaN payload/sign (`0x7fc00000` vs `0xffc00000`). Similarly, changing SIMD fold pairing order changes rounding and is not `0-ULP` against the old tree even if `relL2` is tiny.
- **Evidence:** `muse_glimmer_kq_int8.hpp` audit notes document IGC `mad` swapping operands/commuting on FP16 NaN collisions (`nan_payload_diffs` in the millions vs legacy ref on synthetic NaN tests, `results/muse-glimmer-1x-wave2ac.md`). Muse Wave-2AB Track B `kFold` (`16,1,2,4,8` vs `16,8,4,2,1`) changed bits (`relL2 < 1e-4` vs V2, whose own `relL2` vs FP64 is `~4.9e-3`) and was correctly scoped to Speed/Balanced `--kv q8_0` only, never Lossless (`CURRENT.md` Wave-2AB).
- **Re-open when:** Kernel domain provably excludes NaN/Inf inputs (finite clamp tests + underflow tests pass and strict `0-ULP` oracle regenerated on the same arithmetic kernel identity per AGENTS rule 2), or label tree changes as non-`0-ULP` and restrict to non-Lossless modes.

### Non-Transactional Dual-Vector State Init and Pre-Guard State Mutation
- **Why it fails:** Initializing or advancing two coupled state vectors (`head_`/`prev_` or history/current buffers) with sequential in-place mutations leaves them half-updated if allocation/validation throws or an early-return guard fires. Mutating cursor/state counters before checking `out.count < 1` (empty match) corrupts sliding-window state on no-op probes. Related float guards (`ema_rate` before `int(...)` cast, negative/NaN timings into `cost_ms`) silently invoke UB or skew scores.
- **Evidence:** Muse Wave-2AE audits (Astra P1 + Carbon P1) caught non-transactional `head_`/`prev_` handling and missing empty-hit/timing guards; fixed with compute-then-`swap` transactionality, `out.count < 1` early return **without** state mutation, finite non-negative `draft_ms`/`verify_ms` checks and float clamp before `int(...)` (`results/muse-glimmer-1x-wave2ae.md`).
- **Re-open when:** State transitions are pure functions returning a new immutable snapshot (single atomic commit) and fault-injection unit tests cover allocation failure, empty hits, NaN/negative timings and counter saturation (`stay_len <= enter_len`).

### Conditional-vs-Survival Probability Math Bug in Yield Estimators
- **Why it fails:** Treating `p_acc[j] = P(accept j | accepted 0..j-1)` as if each draft position independently contributes `p_acc[j]` to expected kept length ignores that position `j` is only reached if all `0..j-1` were accepted. Omitting the survival product `surv *= p_acc[j]` systematically overestimates long drafts and biases `K` upward on low-acceptance buckets (or misestimates expected cost savings).
- **Evidence:** Muse Wave-2AE `StepKCalib::score_k()` audit fix replaced conditional summation with `surv *= std::clamp(p_acc[j][b], 0.f, 1.f); acc += surv;` (`acc / max(0.05f, cost_ms[k])`) and clamped `ema_rate` to `[0,1]` before integer conversion (`arcane/src/models/muse_glimmer_dflash_host.hpp:430-437`, `results/muse-glimmer-1x-wave2ae.md`).
- **Re-open when:** Only if the estimator stores unconditional marginal acceptance probabilities directly (in which case survival is implicit — must be proven by calibration tests against empirical kept-length histograms per bucket).

### Uncached Hot-Path `std::getenv`, Uninitialized Warmup Buffers & Scalar-Folded Oracles
- **Why it fails:** Reading `std::getenv` inside a per-launch `Options` default initializer both wastes linear `environ` scans on every dispatch and allows in-process env changes to drift arithmetic relative to cached snapshot/host-cache keys. Warmup kernel launches reading uninitialized device-allocated scratch buffers feed arbitrary VRAM (NaN/sNaN/denormals), risking sanitizer failures or slow-path timing noise. And CPU reference oracles that accumulate all SIMD lanes into one scalar (or compare floats with loose tolerances) miss cancellation-order mismatches and `0-ULP` regressions.
- **Evidence:** DeepSeek Wave-43 dual audits (Astra 6.3 + Carbon Pro) caught all three: uninitialized `head_in` buffers in `warm_tp_head()` (fixed with in-order `q.memset(..., 0, ...)`), uncached `std::getenv("B70_DSV41_IQ2XS_M512")` in `Options` (fixed by caching `moe_iq2xs_m512_` per graph + `static const bool`), and a scalar-accumulator Q6_K Python oracle returning `0.0` where the 16-lane `8→4→2→1` FP32 tree returns `1.0` on `[16777216, 1, -16777216]` (plus a no-op mutation test) (`results/deepseek41-wave43.md`).
- **Re-open when:** Env flags are parsed once per graph lifetime (immutable with respect to cache keys), warmup buffers are zero-filled before submission, and `0-ULP` oracles mirror the exact per-lane accumulator array, reduction tree, `+ 0.0f` bias, and bitwise FP32 comparison.

## ROI & Process Traps

### Micro-Tweaks `< 1-2%` Once a Kernel Is `>= 90%` of Its Hardware Floor
- **Why it fails:** A kernel already sustaining `>= 90%` of its physical DRAM, cache or compute ceiling has at most a `10%` theoretical headroom and usually `< 2%` after fixed launch/unpack overheads. Chasing `< 1-2%` consumes a multi-hundred-second AOT build plus audits per attempt and lands inside host control drift (`~3%` back-to-back, up to `10%` cross-session). Shipping a bundle of mixed tweaks also hides winners behind losers (`wo` `-8.8%` masked by `gate_up` `+1.65%`).
- **Evidence:** `AGENTS.md` Diagnosis rules (control-vs-control drift ~3% back-to-back, up to 10% across session); Muse Wave-2AC 4 high-rigor ablations all landing at `0.996x–1.002x` or worse and killed cleanly (`results/muse-glimmer-1x-wave2ac.md`); Wave-2AD `+9.7%` `wo` win diluted to `+0.37%` net by `gate_up` (`results/muse-glimmer-1x-wave2ad.md`).
- **Re-open when:** Profiling shows the target stage accounts for a large share of unprofiled step time with a modeled gap `>5–10%` E2E (ranked via stage-gap budgets, confirmed profiler-off), or silicon/toolchain raises the physical ceiling itself.

### Speed Verdicts Without ABBA, Fresh Processes, Rollback Switches or Scope Discipline
- **Why it fails:** Single-run A/B without alternation confuses clock/page-cache warmup drift with kernel gains; a candidate with no rollback env switch cannot be isolated after a mixed live result, forcing a full revert and rebuild. Expanding a scoped wave into shared CLI or unrelated lanes without approval stalls the wave on cross-owner blockers.
- **Evidence:** Muse Wave-2AE isolating `Q5_V3=0` immediately recovered `+1.2%` on `P4096` because V3 had a per-bucket flag (`results/muse-glimmer-1x-wave2ae.md`). Multi-slot `--slots 2..8` remained cleanly deferred because its blocker sits in shared CLI `b70_engine.cpp:2528` outside wave scope requiring owner approval (`results/muse-glimmer-1x-wave2ad.md`).
- **Re-open when:** Every arm uses an explicit rollback switch, preregistered `0→1→1→0` ABBA across fresh server processes (no speed verdict from fewer than two fresh servers per repo rules), and stays inside its approved file/TU scope unless the owner expands it.

## Cross-References
- Positive counterparts to these traps: `playbook/PATTERNS.md`.
- Calibrated hardware ceilings and toolchain limits: [`playbook/hardware/intel-bmg-g31.md`](hardware/intel-bmg-g31.md).
- Hardware/compiler law details: `docs/XE2_BMG_HARDWARE_LAWS.md`.
