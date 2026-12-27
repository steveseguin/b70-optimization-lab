# Measure and compare inference systems

Run `benchmark.py` from `data/ideal-profiles` with Python 3.9+ and your existing benchmark harness. It creates local forms, validates results and groups measurements. You control the runtime, hardware tests and publication. No account, network access or model download is required by the tool.

## Describe the machine once

```sh
python3 benchmark.py init run.json --devices 1
```

Count participating ranks. For a CPU or single unified-memory device, use one. For [DeepSeek 1214 on six B70s](profiles/b70-ep6/6gpu/arcane/deepseek-v4-1-flash-1214/ud-iq2-xxs-mxfp8/PROFILE.md), use `--ep6 balanced` or `--ep6 lossless` instead. Add `--plain` for target only.

Fill the form from runtime and OS reports. Linux prints PCI hints separately. Check rank order under load. PCI enumeration can differ from the runtime. Use plain short names, consistent units and public identifiers.

- **Host**. Supply CPU model, architecture, OS release, physical RAM bytes and memory type, speed and channels. Set storage to `none` for resident workloads. Otherwise include device class, interface, shared root and cache policy. Identify each participating host in the layout for distributed runs.
- **Devices**. Each rank needs kind, vendor, model, board variant, memory type and usable bytes, driver, attachment and role. Use the negotiated interface and width or `integrated`. Enter NUMA node, power cap in W and clock limit in MHz when available. Use null for unavailable limits or NUMA. Shared memory is one pool even when multiple ranks reference it.
- **Placement**. Give the layout a stable name and revision. Specify layer ranges, tensor or expert slices, replicas, host work, offload and collective strategy in the roles and settings. Record a path in each direction, including unused pairs. Choose `direct`, `staged`, `unified`, `network` or `unused`. Name the fabric and shared uplink group consistently. Use `none` for an unused fabric or no sharing.
- **Identity**. Keep the random `systemId` across sessions on the same physical machine. A new machine needs a new ID. Keep a clean local form with the same system ID. Use a fresh `sessionId` for each collection. Exclude serials, account names, network addresses, private paths, environment dumps, prompts and generated text.

## Optional hardware probes

```sh
python3 benchmark.py probes run.json hardware.json
```

This copies the topology and creates a separate hardware record. No model is required. Use an idle, authorized host and its existing tools. Never change clocks, drivers or power settings to fill a form. Delete unavailable **probe rows**. Keep all measured samples and repeat a steady test at least three times after warmup. Record a versioned `method` per metric. Include size, precision, concurrency and queue depth as applicable. Keep the exact commands and raw results in the local receipt.

| Metric | Method and units |
| --- | --- |
| readGBs | Read randomized data larger than cache. Verify a checksum. Count useful bytes once, decimal GB/s. |
| vectorTF, matrixTF | Record vector and matrix TFLOP/s separately. Specify arithmetic, accumulation precision and shape. Count an FMA as two operations. |
| transferGBs, latencyUs | Test each used direction with the runtime's real route. Record sustained one-way payload GB/s and fixed transfer latency in microseconds from a size sweep. Include both legs for staging. |
| hostGBs, hostUs, sharedGBs | Measure host uploads and fixed overhead. Measure the aggregate shared bottleneck with simultaneous traffic. Count bytes on each traversing leg. |
| randomReadIOPS, storageGBs, readUs | Use read-only randomized reads matching the lookup pattern. Record requests/s, decimal GB/s and per-request latency in microseconds. Specify hit policy and the size mix. |

For the six-card calculator, collect all ranks, all 30 directions and all host metrics. Use FP32 vector, FP16 matrix and the actual Engram I/O mix. Convert the checked probes with `python3 benchmark.py rates hardware.json rates.local.json`. Adjust hit fraction, upload and pull width only from observed behavior. Project with `node ep6.mjs project rates.local.json NEW_DIRECTORY`. Projected timings always remain estimates.

## Measure inference

1. Pin the model revision, quantization, draft configuration, KV type, engine, exact build, compiled engine digest, runtime and mode. For `weightsSha256`, use the SHA-256 of a compact JSON array of lowercase SHA-256 strings in loader order, including overrides and draft. For 1214 use the metadata file order and exclude the draft for plain. Verify actual payload hashes against a trusted local manifest or read the files once. A header match alone cannot certify weights.
2. Set `settingsSha256` to the digest of normalized inference options including placement, compiler flags, speculative limits and cache settings. Use UTF-8 JSON with sorted keys and no whitespace. Keep the normalized settings in the receipt. Use the same normalization across systems.
3. Use greedy sampling. Keep input and output lengths fixed per slot, including special tokens. Record context capacity per slot. For `promptSha256`, `expectedSha256` and each `outputSha256`, hash compact JSON arrays of token ID arrays in slot order. Establish the expected output with an independent, trusted baseline for the same quality mode and inputs. Exclude prompts from output IDs.
4. Warm up at least once. Use `fresh` for empty prompt state or `warm` for an explicitly restored prefix, consistently for every repetition. Exclude loading, tokenization, warmups and tracing. Time at least two complete, unprofiled repetitions with a monotonic clock and synchronized boundaries. Retain all repetitions in order.
5. For a fixed batch, `firstMs` runs from model submission until every slot has produced its first token. `decodeMs` runs from that synchronized boundary until the final committed token. Count all output tokens including first tokens in `tokens`. Variable-length and continuous batches need a different workload. Record rows in `runs` with `rep` starting at 1, `firstMs`, `decodeMs`, `tokens` and `outputSha256`. Exclude draft rejections and padding.

For either type of record, enter `warmups`, `status` as `measured`, `profiled` as false, `faults` as 0 and `evidenceSha256` as the digest of the unique raw session receipt only when supported by that receipt. Keep failures, estimated values and traced runs outside the submission. The validator checks the record. Reviewers still need the original evidence to verify its claims.

## Check, group and contribute

Use the [lab workflow](../inference-results/README.md) to automate Arcane EP6 collection, rebuild reports and submit data for forecast review. Other hardware can use the same packed records without an Arcane trace.

```sh
python3 benchmark.py check run.json
python3 benchmark.py pack run.json submissions
python3 benchmark.py repeat run.json next.json
python3 benchmark.py aggregate submissions/*.json
```

Use the same commands for hardware records. In shells without wildcard expansion, list files individually. `repeat` keeps system identity and clears measurements. Review system fields, options and hashes before every run.

The summary separates workloads by all recorded settings and separates systems by ordered devices, host, placement and routes. Hardware probes also group by method. Compare groups with the same workload key. Decode uses committed tokens after the first in each slot. The tool takes medians within each session, then within each physical system, then across machines. It reports machine and session counts and the range of machine medians. It rejects duplicate receipts or session IDs. Keep missing hardware limits separate from confirmed configurations.

To contribute, review the packed JSON for privacy. With publication approval, propose just that file under `data/inference-results/<digest>.json` in [ml-bottleneck](https://github.com/steveseguin/ml-bottleneck) by pull request. Include public reproduction steps, benchmark revision and the verification source. Keep raw receipts available for authorized review. Check the file and aggregate it with existing records before accepting it. A submission does not change catalog validation or forecasts automatically.
