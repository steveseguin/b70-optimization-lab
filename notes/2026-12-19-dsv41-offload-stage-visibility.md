# DeepSeek 1214: streamed experts read before the copy was visible

<!-- campaign-closeout -->

## Question and identity

Why did the six-card DeepSeek Flash 1214 Q3 run fail the Lossless suite? The suite compares answers from workers that should produce identical tokens.

We used the [Unsloth 1214 release](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) in UD-Q3_K_XL on six 32 GiB Arc Pro B70s. Routed experts that do not fit on the cards are read from host memory or NVMe while the worker runs. Workers used Lossless mode, FP16 KV, an 8,192-token context, `--embed-host --moe-host-gb auto --xeh off` and no prompt reuse. The engine was built from `5a60566218`.

## Outcome

One cause is fixed; a second, rarer one remains in assisted runs, so every DeepSeek result that streams experts is held.

The compute queue now waits on an event from the copy queue before it reads streamed experts. Without it, 5 of 9 fresh target-only workers wrote a score trace that differed from the others. With it, 16 of 16 wrote the same trace bit for bit: 12 in two test builds and 4 on the final engine. The barrier costs nothing measurable: the eight tasks took 174–177 seconds per worker either way. It is on by default. Layouts that keep every expert on the cards, such as six-card IQ2, never use the staging buffer.

On the final engine, the six-card Q3 suite still stopped. Its first assisted worker chose tokens 1142, 366 at output 328 of benchmark-analysis, where every target-only worker chose 477, 2915. The two-card IQ2 suite stopped the same way: its first assisted worker chose 9479, 8900 at output 35 of customer-email, where the target-only worker chose 15568, 55102. Four-card IQ2 matched in all four workers. Before the fix, one assisted Q3 repeat had also changed a different task once. The assisted Q3 worker that changed and an earlier one that did not had identical expert placement on every card, so the difference depends on timing, not on the cache plan. The score trace covers target-only workers only, so we cannot yet count these events or tell whether they share the first cause.

## What happened

In the suite, the first target-only worker and the first assisted worker differed on the eighth task at output token 208. Each worker started fresh and ran the same tasks in the same order. Repeats showed that the assisted path was not at fault:

- The same eight tasks gave the target-only worker's token 208 only once in seven workers, both target-only and assisted. In every other worker that task produced the same tokens as the assisted worker in the suite.
- An assisted repeat changed a different task, code-review, at token 456. That task had matched in the suite.
- Turning off expert promotions, multirow kernels or decode kernels did not change the usual answer.

These were one-time events. Token comparisons catch an event only when it changes a near-tie, so we recorded every score instead. With `B70_DSV41_SERIAL_TRACE`, a target-only worker writes the compressed layer-20 rows and all 129,280 scores at every step: 2.01 GB for the eight tasks. Identical workers should write identical files.

| Engine and setting | Workers | Workers that differed | Notes |
| --- | ---: | ---: | --- |
| Suite build, default | 3 | 1 | Two files were identical. All output tokens matched. |
| Suite build, card-to-card transfers off (`B70_DSV41_EP_P2P=0`) | 6 | 4 | Each started to differ at its own step. |
| Test build, compute queue waits on a copy-queue event | 6 | 0 | All six equal the clean default file bit for bit. |
| Test build, staging copies on the compute queue | 6 | 0 | Same as above. |
| Final engine, barrier on by default | 4 | 0 | Same as above. Run with the trace probe below. |

Every difference lasted to the end of the file, across later requests and their resets. The worker had changed state that outlives a request. A probation slot fits: the worker copies a streamed expert from the staging buffer into a card-resident slot and reuses it from then on. Output tokens changed only when the change hit a near-tie, which is why the suite saw it so rarely.

## What worked

The cause and the fix: the card's copy engine writes each missing expert into a staging buffer, and consecutive layers reuse the same buffer addresses. The worker waited on the host for the copies to finish, then queued the expert kernels and the promotion copies on the compute queue. Nothing told the driver that the compute queue depended on the copy queue. The likeliest reading is that a kernel or promotion copy sometimes saw part of the previous expert at those addresses.

The fix queues a compute-queue barrier on an event from the copy queue after the host wait, in `run_offloaded_experts`. It changes no arithmetic: workers with the barrier wrote the same bits as clean workers without it. `B70_DSV41_STAGE_ENGINE=nodep` restores the old behaviour for diagnosis.

Two- and four-card IQ2 and both Q3 layouts stream experts. The four-card Q3 change seen in the [offload-width test](2026-12-19-dsv41-offload-wide.md) the same morning (21 score rows, not repeatable) fits the same cause.

## What failed or remains uncertain

The assisted change on the final engine is unexplained. Its candidates include a copy-engine write that overwrites a staging bank the compute queue last wrote (ordered only by host waits), and paths used only when the target checks several rows at once. Testing them needs a score trace for assisted workers.

We did not catch the stale bytes themselves. The evidence is that a queued dependency removed every event, in 16 workers, while 5 of 9 workers without it changed.

Turning off card-to-card transfers did not help: 4 of 6 workers still changed. Turning off promotions, multirow kernels or decode kernels left the usual answer in place, but those runs compared output tokens only, so they could not show whether the events stopped.

Moving the staging copies onto the compute queue also gave identical traces. It gives up the copy engine's overlap with compute, so it stays a diagnostic (`B70_DSV41_STAGE_ENGINE=compute`).

A code review found no missing host wait. It ranked this hand-off first of three that relied on host waits alone. The second, card-to-card transfers, is ruled out above. The third, host-memory reads, reaches the staging buffer through the same copy queue, so the barrier covers it. Other models' copy-engine queues were not checked.

## Evidence and patches

The [record](../data/2026-12-19-dsv41-offload-stage-visibility.json) holds, for every worker in the five arms, the trace digest, the first differing byte, the run time and the token check of each task against the suite. The [trace probe](deepseek41-1214/probes/stage_trace.py) repeats the test: fresh target-only workers with the suite's flags, one score trace each, then a bit-for-bit comparison. The barrier is in [the DeepSeek graph](../arcane/src/models/deepseek41_graph.hpp).

## When to revisit

Next: extend the score trace to assisted workers, count the remaining events, and test a GPU-visible dependency for the reverse hand-off (copy engine after compute). Rerun every streamed layout after any fix. Check other copy-engine queues the same way, starting with Qwen4's tensor-parallel copies. Run the score trace on any new streaming path before its first suite.
