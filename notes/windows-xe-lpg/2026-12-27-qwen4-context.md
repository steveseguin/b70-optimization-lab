# Qwen4-35B on Windows Xe-LPG at 2,048 tokens

<!-- campaign-closeout -->

- models: Codex for implementation and measurement
- playbook: no-change(existing isolation and exact-token checks apply)

## Question and identity

Can the 512-token Windows Qwen4 Desktop preview safely use more history on the Core Ultra 7 265K? The test system used Intel Graphics 8086:7d67, driver 32.0.101.9261, Windows 11 and oneAPI 2026.2.1. The worker was built from lab revision `91524a8f3a` with the private context patch. The [two GGUF hashes](../../arcane/tests/xe_lpg_qwen4_reference.json) identify the UD-Q4_K_XL main and embedding shards. The worker uses card 0, one slot, greedy text, FP16 KV and no draft.

## Scope

Only the Windows test worker receives the changed patch. A request above 2,048 is capped, and the graph checks the requested capacity against the model's trained maximum and indexer top-k before allocating. The pinned model has a top-k of 2,048. The private attention path expects dense attention. Extending it to 4,096 requires separate sparse-indexer support and correctness checks. All 48 selected per-kernel SPIR-V images matched the previous preview byte for byte and compiled offline for arl-s. This comparison covers the selected set. The production Xe-LPG worker, standalone 512-token probe, Linux, G31 and DeepSeek sources and settings are unchanged. No physical B70 was used.

## What worked

The [serial CPU fixture](../../arcane/tests/xe_lpg_qwen4_context.json) uses the same pinned llama.cpp implementation and MSVC FP32 input dot products as the short oracle. A 2,044-token chat records a name and locker number at the start, adds 109 other assignments and asks for the original number. The reference records 22 next-token predictions, including both sides of 512 and 1,024, and four raw completion IDs. The worker stops at the end-of-turn ID. Only IDs through that stop are compared for the completion.

The checks request 512, 1,024 and 4,096. The last request tests that the worker advertises the effective ceiling of 2,048. At each capacity an oversized prompt is rejected, a series of smaller feeds reaches the CPU checkpoints, and reset recovers the short tests. The largest run also compares the native prompt template, a fresh full prefill, and a full prefix restored after reset. The 512 and 1,024 correctness runs overlapped independent CPU work. Their times are excluded. The full-length run and Desktop timings ran with one worker after the CPU reference exited.

| Active context | FP16 KV | Allocated bytes at load | Prefix predictions | Short reference IDs |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 10 MiB | 24,294,183,536 | 5/5 | 95/95 |
| 1,024 | 20 MiB | 24,304,669,296 | 11/11 | 95/95 |
| 2,048 | 40 MiB | 24,325,640,816 | 22/22 | 95/95 |

The measured difference at load is 30 MiB. Scratch remained 129,484,912 bytes. Host snapshots and mapped files have separate costs. On this integrated GPU the reported graphics allocation and process working set overlap. Adding them would double-count memory.

## Outcome

On a new load the engine generated the first visible text after 37.37 seconds for a 1,144-token warehouse log. It retrieved locker 47 correctly. The next two questions asked about the middle of the log and then the first name at the start. Both answers were correct.

| Question | Prompt tokens | Tokens reused | First answer text | Completed |
| --- | ---: | ---: | ---: | ---: |
| Initial lookup | 1,144 | 0 | 37.37 s | 37.83 s |
| Worker 038 | 1,176 | 1,148 | 1.22 s | 1.80 s |
| Quinn’s first name | 1,205 | 1,181 | 1.00 s | 1.45 s |

The clock starts on Send after model load and samples nonblank assistant text in the WPF chat history. Loading took 17.79 seconds for this run. A separate fresh short-chat worker loaded in 8.41 seconds and answered four questions correctly. Its first visible text took 0.88–1.24 seconds. File caches were not flushed. The model-free Desktop suite passed 705 checks. Stopping Qwen4 mid-stream released its process, and the replacement Gemma E4B worker answered correctly and unloaded.

In the separate worker replay, fresh prefill of 2,044 tokens took 75.76 seconds, about 27 tokens/s. Restoring that identical prompt took 11.54 ms. Full prefill, the cached repeat and the incremental feed all gave 47 followed by end-of-turn. During that replay, the worker peaked at 25.89 GB of process working set. Minimum available physical memory was 26.63 GB and remaining commit headroom was 8.86 GB on this PC.

## What failed or remains uncertain

Processing a new long prompt still takes time. A full cache hit measures an identical request. Normal follow-ups include new text and partial prefix reuse. Stopping a reply unloads the model and releases that cache. Results cover this quantization and this device. Longer contexts, other Qwen4 weights, speculative decoding, sampling and images remain outside the preview.

## Evidence and patches

[Worker and Desktop measurements](../../data/2026-12-27-xe1-qwen4-context.json) include the tested binary hashes and the effective limit. [Earlier preview measurements](2026-12-27-interactive-closeout.md) describe the initial 512-token setup. Rebuild the isolated worker in a Windows oneAPI and VS x64 shell with a fresh staged Xe-LPG build, an unused output directory, the first model shard and the pinned CPU archive.

```powershell
python -B arcane/tests/reference_xe_lpg_qwen4.py $archive $firstShard --context
python -B arcane/tests/build_xe_lpg_qwen4_chat.py --build-dir $build --output-dir $scratch
foreach ($ctx in 512,1024,4096) {
    python -B arcane/tests/check_xe_lpg_qwen4_chat.py "$scratch/arcane.exe" $firstShard --ctx $ctx --check-context
    if ($LASTEXITCODE) { throw "Context check failed at $ctx" }
}
& "$desktop/build/Smoke.exe" --local-context "$scratch/arcane.exe" $firstShard
& "$desktop/build/Smoke.exe" --local-latency "$scratch/arcane.exe" $firstShard
& "$desktop/build/Smoke.exe" --local-handoff "$scratch/arcane.exe" $firstShard "$build/arcane.exe" $e4b
```

## When to revisit

Before increasing the ceiling, isolate the sparse indexer, compile the required images offline and compare selected blocks and outputs around the transition to sparse attention. Keep the 512-token and 2,048-token workers available as controls. Require physical B70 measurements before changing shared kernels.
