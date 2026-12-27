---
name: profile-inference
description: Inventory an inference system, collect comparable hardware or model measurements, validate raw timed repetitions and prepare a local ml-bottleneck contribution on any backend.
---

# Profile an inference system

Work in `data/ideal-profiles`. Read [the measurement contract](../../../data/ideal-profiles/MEASURE.md) before collecting. Use Python 3.9+ with the existing inference runtime. Keep working files and raw receipts outside the catalog.

1. Check the authorized scope, current workload, safety margins, available files and installed tools. Do not displace running jobs, install software, download weights, alter the machine or publish results without specific approval. Limit concurrent CPU workers to half the logical processors or less. If a benchmark cannot run, complete the inventory and report what is missing.
2. Run `python3 reference.py verify`. Create a local form with `python3 benchmark.py init PATH --devices N`. Reuse the random system ID from an earlier local record of this machine. Match runtime ranks to device models, board variants, memory, limits, drivers, host, placement and directed links. Record shared fabric and storage. Identify any host or disk offload. Preserve differences between machines.
3. For Arcane on six B70s with DeepSeek 1214, follow the [EP6 profile](../../../data/ideal-profiles/profiles/b70-ep6/6gpu/arcane/deepseek-v4-1-flash-1214/ud-iq2-xxs-mxfp8/PROFILE.md). Use `--ep6 balanced` or `--ep6 lossless` instead of `--devices N`. Check the local headers and engine settings. Never substitute an older checkpoint or another board's calibration.
4. For hardware-only measurements, run `python3 benchmark.py probes PATH PROBES`. Use existing backend tools with explicit worker counts and checksum checks. Collect repeated, steady read, compute, link and relevant storage measurements. Remove unavailable probe rows. Preserve the protocol name, sizes, precision and raw receipt. A hardware measurement does not establish model throughput.
5. For inference, pin exact files, binary, build, normalized settings, workload and expected token IDs. Use a trusted independent baseline, at least one excluded warmup and at least two complete synchronized timed repetitions. Require exact output parity, identical cache conditions, no tracing and no new faults. Stop unsafe work. Keep diagnostic traces, failed runs and simulations separate.
6. Fill only verified fields. Check each record with `python3 benchmark.py check PATH`, then `python3 benchmark.py pack PATH OUT_DIR`. Aggregate accepted records with `python3 benchmark.py aggregate FILE...`. Report medians, counts, differing configurations and gaps separately. Never promote a prediction or an archived receipt to a matched measurement.
7. Return the local files, hashes, reproduction instructions and blockers. Check for private data before sharing. With explicit publication approval, follow the contribution instructions in the measurement guide.
