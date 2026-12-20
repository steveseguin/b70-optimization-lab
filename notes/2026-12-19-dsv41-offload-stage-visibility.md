# DeepSeek 1214 streamed experts and router packet readback

<!-- campaign-closeout -->

## Question and identity

Why did the six-card DeepSeek Flash 1214 Q3 run fail the Lossless suite? The suite compares answers from workers that should produce identical tokens.

We used the [Unsloth 1214 release](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) in UD-Q3_K_XL on six 32 GiB Arc Pro B70s. Routed experts that do not fit on the cards are read from host memory or NVMe while the worker runs. Workers used Lossless mode, FP16 KV, an 8,192-token context, `--embed-host --moe-host-gb auto --xeh off` and no prompt reuse. The engine was built from `5a60566218`.

## Outcome

**Streamed results remain on hold pending a live solo-GPU suite rerun.** We retained the cross-queue barrier from `8631b434cd` and changed how the host gets router packets and chosen tokens. Later two-card IQ2 traces localized all 12 observed v6 divergences to the host copy of the target router packet.

In the original six-card Q3 target-only test, 5 of 9 workers using only a host wait differed from the reference. **All 10 barrier workers matched** (six runs on the test build and four final-engine runs). **Six separate workers** staged directly on the compute queue and also matched. The eight tasks took 174–177 seconds per worker, with no measurable barrier cost in that test. Six-card resident IQ2 never uses the staging bank.

On the final engine, the six-card Q3 suite still stopped. Its first assisted worker chose tokens 1142, 366 at output 328 of benchmark-analysis, where every target-only worker chose 477, 2915. The two-card IQ2 suite also stopped. Its first assisted worker chose 9479, 8900 at output 35 of customer-email, where the target-only worker chose 15568, 55102. Four-card IQ2 matched in all four workers. An earlier assisted Q3 repeat had also changed a different task once. Two assisted Q3 workers with identical expert placement produced different answers. The original score trace covered target-only workers, so it could not establish whether those failures had a common cause.

## What happened

In the suite, the first target-only worker and the first assisted worker differed on the eighth task at output token 208. Each worker started fresh and ran the same tasks in the same order. The discrepancy also appeared in target-only repeats.

- The same eight tasks gave the target-only worker's token 208 only once in seven workers, both target-only and assisted. In every other worker that task produced the same tokens as the assisted worker in the suite.
- An assisted repeat changed a different task, code-review, at token 456. That task had matched in the suite.
- Turning off expert promotions, multirow kernels or decode kernels did not change the usual answer.

These were one-time events. Token comparisons catch an event only when it changes a near-tie, so we recorded every score instead. With `B70_DSV41_SERIAL_TRACE`, a target-only worker writes the compressed layer-20 rows and all 129,280 scores at every step, totaling 2.01 GB for the eight tasks. Identical workers should write identical files.

| Engine and setting | Workers | Workers that differed | Notes |
| --- | ---: | ---: | --- |
| Suite build, default | 3 | 1 | Two files were identical. All output tokens matched. |
| Suite build, card-to-card transfers off (`B70_DSV41_EP_P2P=0`) | 6 | 4 | Each started to differ at its own step. |
| Test build, compute queue waits on a copy-queue event | 6 | 0 | All six equal the clean default file bit for bit. |
| Test build, staging copies on the compute queue | 6 | 0 | Same as above. |
| Final engine, barrier on by default | 4 | 0 | Same as above. Run with the trace probe below. |

Every differing trace stayed different across later requests and resets. A promoted expert could persist that long, but we never captured stale expert bytes.

## Cross-queue mitigation

Consecutive layers reuse the staging bank. After the host waits for the copy engine (BCS), `run_offloaded_experts` now queues a compute barrier on a copy-queue event before the expert kernels and promotion copies. This makes the dependency explicit without changing arithmetic. The measurements support keeping it as a visibility mitigation. They do not establish what caused the original failures or the non-repeatable 21 changed score rows in the [offload-width test](2026-12-19-dsv41-offload-wide.md).

For diagnosis, `B70_DSV41_STAGE_ENGINE=nodep` restores the host wait alone. Setting it to `compute` gives up copy-engine overlap by staging on the compute queue.

## What failed or remains uncertain

With the barrier in place, `B70_DSV41_PASS_HASH` recorded hashes of input tokens, layer-20 source rows and scores for each target pass, including assisted runs. Fresh two-card IQ2 workers ran the same six tasks.

- With the default settings, 7 of 8 workers were identical. In the eighth, the scores of one six-row check differed, and so did the scores of every later pass in that request. Its draft tokens and layer-20 rows never differed, and the next request was identical again. No output token changed. This points to one wrong result after layer 20 during a multi-row check, kept in that request's attention cache but not in an expert slot.
- With staging on the compute queue (`B70_DSV41_STAGE_ENGINE=compute`), 5 of 6 workers matched. The sixth changed the same way at a three-row check. The error can occur even without copy-engine staging.

Later arms ran all twelve tasks per worker. We compared the traces for each task separately.

| Arm | Workers | Task runs | Events |
| --- | ---: | ---: | ---: |
| Card exchanges on one thread (`B70_DSV41_EPN_PARALLEL_RANKS=0`) | 3 | 33 | 4 |
| Card exchanges through host memory (`B70_DSV41_EP_P2P=0`) | 6 | 72 | 3 |

Three of these seven events changed an output token. Several first appeared at or before block 20. Neither setting eliminated the errors. Each card kept only 4 to 26 experts permanently. About 100 lived in host memory and about 7,500 streamed from SSD. The layer probe recorded block outputs and cache activity to locate the first difference.

## Router packet evidence from 20 December

The uncommitted incident record is at `/tmp/opus-scratch-archive-20261220/scratch/q3_6_flip/INCIDENT.md`. Its `layerhash/compare5.py` compares the six workers in `layerhash/h_v6default` against the per-task majority.

- **lhash6** recorded 12 divergences in 72 task runs on two-card IQ2. Six changed output tokens. In **12/12** the first differing block had matching device router logits, top-6 packet, recomputed logits and router parameters, but different host routes after readback. Five of those blocks had zero misses, staged experts and promotions across both ranks. Two passes were single-row (`M=1`) outside verification.
- **lhash7** added an immediate second pinned read and a wait. Both arms stayed clean across 96 task runs. The extra synchronization changed the timing, so this run cannot establish a fix.
- **lhash8** recorded two events in 48 task runs with pageable copies and zero in 48 with pinned `memcpy`. One event was outside verification. The sample was small.
- **lhash9** stopped early. Pageable copies produced two events in about 56 task runs. Kernel stores produced zero in about 67 runs across six workers, two partial. The pinned `memcpy` arm never ran. These are preliminary observations.

The copied **FP32 routing weights** differed in all 12 v6 events. The archived graph (`layerhash/deepseek41_graph.hpp.v6`) hashes IDs and weight bits together. To check if IDs alone could explain a change, let `N = 6*M` and `C = 0x9E3779B97F4A7C15`. Slot `i` gives its ID a coefficient of `2*i*C + 1` modulo 2^64. With valid IDs 0–383, an ID-only hash difference must be `2*C*j + k` modulo 2^64, where `abs(j) <= 383*N*(N-1)/2` and `abs(k) <= 383*N`. Checking every allowed `j` against the recorded differences ruled that out in all 12 cases. This test leaves open whether any IDs also changed.

## Pinned kernel store

The timing probe matched NEO 26.44's CPU copy-through-lock path for small driver copies to both pageable and pinned destinations. That path reads device memory over the PCIe BAR. The timing evidence implicates the path without identifying the driver's precise failure mechanism.

With `B70_DSV41_PINNED_READBACK=1` (default), `PinnedHostStoreWordsKernel` bypasses that CPU BAR read. The GPU writes 32-bit words to pinned host memory in the producer queue's context. The host waits before unpacking the exact bits. This covers packed target and DSpark router packets and the target's chosen tokens. Setting the flag to `0` restores waited pageable copies. The separate unpacked target diagnostic keeps its two copies.

## Evidence and patches

The [record](../data/2026-12-19-dsv41-offload-stage-visibility.json) holds, for every worker in the five arms, the trace digest, the first differing byte, the run time and the token check of each task against the suite. The [trace probe](deepseek41-1214/probes/stage_trace.py) runs fresh target-only workers with the suite's flags and compares their score traces bit for bit. The barrier is in [the DeepSeek graph](../arcane/src/models/deepseek41_graph.hpp).

The same review folded Steve Seguin's [#536](https://github.com/steveseguin/b70-optimization-lab/pull/536) (`9fa1a8ef3c`, automatic RAM warning for SSD worker buffers) and [#540](https://github.com/steveseguin/b70-optimization-lab/pull/540) (`fe72308daf`, skip unused next-block normalization at a resident row-cone cut). The latter remains off by default. Host checks covered the planner and dispatch guards. Neither change has a measured speed result here.

## Wave-24A live verification (2026-12-20 UTC)

Verified on installed `b70_engine` (`SHA-256 10bd84fbeb5d05f4e453e86aceebb571495e7cdfab8622a2063cc9ec752d85f9`, `NEW_SPILLS=0`, `PinnedHostStoreWordsKernel` `spill=0 priv=0 scratch=0`) with `TOTAL_NEW_GPU_FAULTS=0` since `2026-12-20 07:14:41 UTC`:

- **Two-card `UD-IQ2_XXS` streamed experts** (6 sequential trigger tasks, 512 tokens max, default `B70_DSV41_PINNED_READBACK=1`): `depth=0` `0/6` mismatches, `depth=5` (4 fresh workers × 6 tasks) `0/24` mismatches, `30/30` bit-identical token IDs across all workers and vs `serial1`.
- **Six-card `UD-Q3_K_XL` streamed experts** (`benchmark-analysis`, `bug-report-synthesis`, 512 tokens max, default `B70_DSV41_PINNED_READBACK=1`): `depth=0` `0/2` mismatches, `depth=5` (2 fresh workers × 2 tasks) `0/4` mismatches, `6/6` bit-identical token IDs across all workers and vs `serial1`.
- **PR `#540` `6× UD-IQ2_XXS` resident `P4096` ABBA** (`0,1,1,0`, `Lossless`, `FP16 KV`, `--spec 0`): `POST_ONLY=0` mean `12,626.60 ms (324.40 tok/s)` vs `POST_ONLY=1` mean `12,602.53 ms (325.01 tok/s)` (`+0.19%`, `-24.07 ms`; identical `6/6` tokens to EOS across all 4 arms).

## When to revisit

The targeted Wave-24A streamed determinism gate passed **36/36** with zero divergences and zero GPU faults. Before lifting the published hold on streamed suites, rerun the full 12-task Lossless suites with exclusive GPU access (and consider repeating a longer pageable-vs-kernel-store A/B for statistical power). Keep `B70_DSV41_PINNED_READBACK=1` on by default and `B70_DSV41_ROW_CONE_POST_ONLY` opt-in until tested at wider prefill shapes.
