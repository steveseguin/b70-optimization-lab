# DeepSeek Flash 1214 single-expert reads on NVMe

<!-- campaign-closeout -->

## Question and identity

Can we start copying an expert into GPU memory earlier and shorten generation? An expert has three matrices. The 1214 worker normally gives one read to each matrix. We tested four aligned pieces per matrix when an entire batch has just one expert left to read from disk. This gives four workers twelve smaller requests to share.

We used [Unsloth DeepSeek](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) V4.1 Flash 1214 UD-IQ2_XXS on two and four 32 GiB Arc Pro B70s and UD-Q3_K_XL on four. Both used MXFP8 Engram and Q8_0 DSpark, an 8,192-token context and FP16 KV. Each arm started a fresh worker without a saved expert profile or prompt cache. The code, math and prose prompts used the corrected chat format. A separate target-only worker supplied a Lossless reference before each set of four runs. We ran the original and candidate twice each in A, B, B, A order. The [full results](../data/2026-12-19-dsv41-single-miss.json) record token digests, reads and placement. The threshold was at least 5% faster average Lossless generation and at most 3% slower average prompt processing on the same inputs.

## Outcome

Splitting one missing expert into smaller reads sped up four-card Q3 by **6.07%**. Four-card IQ2 improved by 2.81%, below the 5% threshold. Two-card IQ2 also missed the threshold at +3.12%.

On a similar NVMe setup you can try `B70_DSV41_TIER2_SPLIT_SINGLE=1` in Lossless mode. This is an opt-in setting. The number of extra calls depends on how often just one expert is missing. Storage, queue depth and the fraction of experts that fit in memory all affect the result. The standard reader stays in place for other batches.

| Cards and GGUF | Lossless generation, tokens/s | Change | Prompt change | Balanced generation change | Split misses | GiB read per worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × IQ2 | 34.26 → 35.23 | +2.81% | +0.24% | -0.05% | 2,456 | 163.17 |
| 4 × Q3 | 15.16 → 16.08 | +6.07% | +0.13% | -0.03% | 4,786 | 491.00 |
| 2 × IQ2 | 18.93 → 19.52 | +3.12% | -0.20% | -0.12% | 3,955 | 352.89 |

We used the native standalone template at its default high reasoning effort. Each run processed code, math and prose in that order, with a reset between prompts. We allowed 128 tokens for each Lossless answer, reset and switched to Balanced for another 64 per task. Rates give each task equal weight. The worker counts all output IDs in its generation rate, including the first prediction from prompt processing. Each read total includes loading experts into host memory and both generation modes. Only Lossless can split a miss.

Across all three layouts, the four assisted runs per layout matched their respective references on 6,912 output IDs in total. Lossless matched the separate target-only worker running all layers. Balanced matched the original reader in Balanced mode. Direct bytes, placements, proposal counts and thresholds matched within each comparison. We saw no buffered read, fallback or new GPU fault.

## What worked

We timed the pool separately on card 5 using actual gate, up and down slices from 12 layers and forcing direct reads. We checked the device contents against mapped weights. The [first screen](../data/2026-12-19-dsv41-reads/first.json) covered one, two and eight misses and one, two, four and eight pieces per matrix. Four pieces helped the single miss most consistently.

The [second screen](../data/2026-12-19-dsv41-reads/native.json) used the proposed production pool. Both settings read exactly the same disk bytes, including alignment, with zero buffered reads or fallbacks. Times below include file reads, synchronization and device copy. The 96 pairs alternated the order on each pass. No prompt generation is included.

| Expert weights | One piece | Four pieces | Wall time change | Pairs won | Bytes checked on device |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2 | 1,533.76 µs | 1,269.79 µs | −17.21% | 85/96 | 246,435,840 |
| Q3 | 2,603.97 µs | 1,974.05 µs | −24.19% | 95/96 | 417,669,120 |

## What failed or remains uncertain

The change increases the number of device copies and read calls. For batches of eight experts, four pieces took 7.94% more time on IQ2 and 1.05% more on Q3. We therefore tested it only on a single miss in a single batch, with at least 1 MiB per matrix and at most eight input rows in Lossless mode. Buffered reads and other storage configurations have no performance result here.

A separate [cache replay](../data/2026-12-19-dsv41-reads/replay/results.txt) used three earlier Lossless route recordings to screen 88 policies per layout. Converting up to 16 permanent slots per layer into rotating slots, limited to 64 rotating slots, raised the estimated number of small-batch disk fetches by 8.22% on four-card IQ2. Of 72 policies weighting recent or frequent experts, the best reductions were only 0.36% there, 2.37% on four-card Q3 and 3.42% on two-card IQ2. None reached the 8% screening threshold. The replay approximates layer placement by spreading each rank's totals over 40 layers. Its counts do not measure disk time. We kept the [existing cache policy](2026-12-19-dsv41-cold-cache.md).

## Evidence and patches

The [reader](../arcane/include/runtime/dsv41_expert_tier.hpp) cuts each matrix at 4 KiB file offsets. The first and last pieces handle any padding. The [graph](../arcane/src/models/deepseek41_graph.hpp) copies each piece to its original offset and waits for it before reusing the backing buffer. The [CPU tests](../arcane/tests/test_dsv41_offload_quarters_cpu.cpp) include concurrent callers and failures. The [timing driver](../arcane/tests/verify_dsv41_cold_cache.py) checks for exactly nine extra read calls per split expert. The [test for the counters](../arcane/tests/test_dsv41_offload_quarters_cpu.py) rejects a change in disk volume, hits, placement or draft work.

The measured graph also included the separate Wave-23P prompt trial, disabled for these runs. Its full source hash and the measured engine hash are in the record.

The [first screen](deepseek41-1214/probes/first.cpp) and [change for the second screen](deepseek41-1214/probes/native.patch) use the same BMG-G31 compiler flags and include directories as the [Glimmer diagnostic](2026-12-19-muse-glimmer-15-tp.md#evidence-and-patches). Set `OUT` to a fresh folder, `MODEL` to the first shard of the chosen quantization and `DSF1214` to the root of the two shard directories with the drafter and Engram. Run on idle cards under a monitored user unit. The first screen takes four rounds, the second eight.

```bash
src=notes/deepseek41-1214/probes
patch -s -o "$OUT/native.cpp" "$src/first.cpp" <"$src/native.patch"
icpx "${flags[@]}" "${inc[@]}" "$src/first.cpp" -o "$OUT/first"
icpx "${flags[@]}" "${inc[@]}" "$OUT/native.cpp" -o "$OUT/native"
B70_DSV41_TIER2_DIRECT=1 "$OUT/first" "$MODEL" 5 4
B70_DSV41_TIER2_DIRECT=1 "$OUT/native" "$MODEL" 5 8
python3 -B arcane/tests/verify_dsv41_cold_cache.py --models "$DSF1214" \
  --configs iq2_4 q3_4 iq2_2 --split-single --output "$OUT/run"
```

The CPU replay uses the [recorded route files](../data/2026-12-19-dsv41-reads/replay/manifest.json) from the earlier Wave-23K engine. Each file contains the layer, row count and verification flag, followed by six expert IDs per row as little-endian 32-bit integers. [The replay source](deepseek41-1214/probes/replay.cpp) describes the output columns. Run on a little-endian host.

```bash
routes=data/2026-12-19-dsv41-reads/replay
for name in iq2_4 q3_4 iq2_2; do
  gzip -dc "$routes/$name.bin.gz" >"$OUT/$name.bin"
done
g++ -std=c++20 -Wall -Wextra -O2 "$src/replay.cpp" -o "$OUT/replay"
"$OUT/replay" "$OUT" | cmp - "$routes/results.txt"
```

## When to revisit

Test the tradeoff on a second storage system, a different reader count and a warm expert profile before considering automatic selection. For larger batches, measure how much time a reader could overlap with computation on an independent expert bank.
