# DeepSeek V4.1 Flash 1214 cold expert placement on Arcane

<!-- campaign-closeout -->

## Question and identity

Can Arcane keep more recently used experts on the GPU when DeepSeek needs to read experts from NVMe? This comparison used the Unsloth DeepSeek-V4.1-Flash-1214 GGUF, MXFP8 Engram, Q8_0 DSpark at depth 5, FP16 KV and an 8,192-token context. The six-card host has Intel Arc Pro B70 32 GiB cards and 15.5 GiB of system RAM. Each run used the first two or four cards. [Measurements and model identities](../data/2026-12-19-dsv41-cold-cache.json) include the worker SHA-256, all process timings, per-rank expert counts, direct read volume and output digests.

**Replaying these inputs.** The standalone `--chat` command still used fallback markers when we recorded these fixed-input tests. Both sides received identical prompts. Use [the measured revision](https://github.com/steveseguin/b70-optimization-lab/tree/2e6acae85d0f4a2dc2e65077548549afabedc456) to reproduce their token IDs. The [corrected text command](../arcane/README.md#deepseek-41-text-prompts) follows the server template. Keep these measurements separate from native chat speeds.

## Outcome

Each row combines two fresh processes per policy in control, candidate, candidate, control order. The Lossless averages give equal weight to code, math and prose. Each output was 128 tokens. All 36 Lossless generations matched the first control for the same model, layout and prompt.

| Cold split | Cache slots per layer per rank | Generation, tokens/s | Change | Prompt processing, tokens/s | Startup, seconds | Direct reads |
| --- | --- | --- | ---: | --- | --- | ---: |
| 4 × IQ2_XXS | 42–44 → 49–52 | 34.189 → 36.744 | +7.47% | 59.532 → 67.398 | 14.625 → 14.372 | −7.71% |
| 2 × IQ2_XXS | 36–38 → 57–60 | 15.619 → 18.958 | +21.38% | 26.955 → 29.002 | 11.188 → 7.091 | −16.63% |
| 4 × Q3_K_XL | 27 → 38 | 14.390 → 16.150 | +12.24% | 18.985 → 20.908 | 14.637 → 8.145 | −9.23% |

The [independent checks](../data/2026-12-19-dsv41-cold-cache.json) used three more prompts covering SQL, French and reasoning. Each cold split matched its own serial, no-drafter reference for all 288 IDs. A six-card Q3 run with a read-only expert profile kept one slot per layer. It reproduced the same placement, the same 192 output IDs across both settings and the saved [Wave-23K](../data/2026-12-19-w23k-auto-confirmation.json) Lossless digest prefixes. The profile bytes stayed unchanged. These are ID checks. No logits were compared.

Cold means the worker had no saved expert profile. The host file cache was left alone. Every request started from position zero with zero restored prompt tokens. A process can retain loaded model weights and expert slots across requests. The read counters cover the whole process, including the additional 64-token Balanced runs after switching modes. Those switched runs are diagnostic. No worker fell back to buffered expert reads and no new GPU faults were recorded.

## What worked

The planner reserves each cache slot at the size of the largest expert. All experts within a layer have the same size, but layers can differ. Once permanent placement is known, the exact additional cost of one slot per layer is the sum of one expert from each layer. Using that cost recovers otherwise unused VRAM without changing the backing store or the host-RAM ceiling.

When host RAM cannot hold the remaining weights even with an empty cache and less than half the expert bytes fit on a rank, the cold planner also gives recently used experts priority over fixed placement. This second change applied to two-card IQ2 and four-card Q3. The policy keeps the existing 64-slot limit, per-layer miss caps, GPU reserve and host admission checks. Loading a profile or choosing an explicit slot count bypasses both changes.

## What failed or remains uncertain

The first code prompt processed 7.14% more slowly on two-card IQ2 and 8.65% more slowly on four-card Q3. These splits start with very few fixed experts. Startup plus that first prefill fell from 15.750 to 12.004 seconds and 22.291 to 16.524 seconds respectively. This sum excludes tokenization and transport. On four-card IQ2 the 1.4% difference in that sum is within normal run variation.

These generation speeds apply to this three-prompt comparison. The change leaves the no-offload path alone. There is no claim here for a different host, saved profile, longer outputs or other quantizations. The small source change did not eliminate inherited compiler diagnostics. Both the previous and current build logs have 36 warning lines. The [corrected compiler audit](../data/2026-12-19-arcane-compiler-baseline.json) flags the same 19 of 4,391 kernels as in the previous build.

## Evidence and patches

The [shared graph](../arcane/src/models/deepseek41_graph.hpp) uses [the existing expert planner](../arcane/include/runtime/dsv41_expert_tier.hpp). The [CPU checks](../arcane/tests/test_dsv41_w23k_prob64_cpu.cpp) cover mixed sizes, overflow, host limits and the 50% boundary. The [worker checks](../arcane/tests/test_arcane_probe_cpu.py) reject invalid counts, prompt reuse, nonfinite timings and direct-I/O fallbacks.

Run the [controlled comparison](../arcane/tests/verify_dsv41_cold_cache.py) on an idle host with the Arcane environment loaded. Set DSF1214 to the parent directory containing the two Unsloth quantization folders, the drafter and the engram directory.

```bash
python3 -B arcane/tests/verify_dsv41_cold_cache.py \
    --models "$DSF1214" --engine arcane/build/b70_engine --output "$OUT"
```

Set both `B70_DSV41_COLD_LRU=0` and `B70_DSV41_PROBATION_SLACK=0` on a normal launch to restore the previous allocation. The comparison sets the flags itself. It leaves the user's expert profile alone.

## When to revisit

Recheck first-prompt cost with longer independent inputs and a different request order. To reduce miss latency next, measure time spent reading slices, waiting for a copy slot and waiting for GPU compute separately. Any overlap experiment needs the current per-copy completion rule for pageable host memory.
