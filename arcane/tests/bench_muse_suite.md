# Muse benchmark receipts

Run `python3 -B arcane/tests/test_bench_muse_suite_cpu.py` to check the scorecard on synthetic data. The real [runner](bench_muse_suite.py) requires an idle Linux host, readable kernel journal and local Arcane binary and model files. Keep the logs private.

```sh
python3 -B arcane/tests/bench_muse_suite.py \
  --binary "$ENGINE" --model "$TARGET" --draft "$DRAFT" \
  --sections golden,ood,sampled,longctx,toolcall \
  --out-json "$OUT/run.json" --out-md "$OUT/run.md"
```

The scorecard counts prompt jobs. By default it requests eight plain golden jobs, one additional draft job when provided, 36 greedy OOD jobs, 48 sampled jobs, four long-context checks and six schema checks. Sampled defaults to Balanced and Speed with top-k 0 and 64. Explicit `--modes` selects the listed modes for both OOD and sampled sections. Tool calls use Balanced when available or the first selected mode. Long context checks one needle per KV type and context length. A scoped run such as `--sections longctx --kv-arms f16,q8_0 --longctx-lens 8192,32768` declares its own matrix.

Each requested job must run and qualify for a section to pass. OOM skips and unsupported FP16 lengths above 262,144 stay visible. A partial run exits nonzero. Faults, missing rows, parity failures and incorrect answers also fail the relevant checks. Keep the measured rows for diagnostics.

## Independent golden checks

The default golden section compares repeated greedy token IDs for code, math and prose. It also runs 2K and 4K prose prompts. With a draft, the only cross-arm comparison is the first 128 math IDs or the earlier EOS. Historical Q5 hash prefixes are a separate sanity check. A passing run with `independent_match` set to null establishes only the checks named in the report.

Use `--golden-manifest FILE` for a preregistered independent reference from a trusted Lossless FP16 run. The JSON object has `schema` equal to `arcane.muse-goldens.v1` and a `models` array. Each model entry has the following fields.

* `model_sha256` and `draft_sha256` are full lowercase file digests. Use null for an absent draft. Exactly one entry must match both files.
* `expected` maps `code`, `math`, `prose`, `P2048_prose` and `P4096_prose` to reference objects. Include `df2_ll_math_g128` exactly when a draft is supplied.
* Each reference object contains `prompt_sha256`, `sha256`, `gen_limit`, `gen_tokens` and `eos`. The two hashes cover the prompt IDs and emitted IDs respectively, using [sha_ids](arcane_probe.py) on comma-separated decimal IDs with no spaces. Include the terminal EOS ID in the output hash. The worker counts generated tokens excluding EOS and flags EOS separately. The limits for the six labels above are 256, 256, 256, 4, 4 and 128.

Hashing the binary, target and optional draft happens before timing. The receipt records those digests, the manifest digest, token counts, EOS and the full prompt and output ID hashes. The [CPU replay tests](test_bench_muse_suite_cpu.py) include a synthetic manifest and negative controls.
