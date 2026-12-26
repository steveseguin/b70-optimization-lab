models: opus=W31 kimi=W31 astra=W31 carbon=W31

# DeepSeek-V4.1 Wave-31 `--kv fp4` live gate

- Overall gate: **PASS** (live runner `ok=True`, elapsed `975.4 s`).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=92d8ee61967bad15f33643c1e8b0c59662c05af10ab99de53c6a0f512ee69ca1`).
- Baseline binary (d): `/tmp/w30f_b70_engine.bak` (`sha256=4af45adea93f334d3d053c2a717b79a9f7b653384b330b4e95a3f2fc852fc24e`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). KV cache is lossy for FP4; FP4 numbers are never presented as lossless or 0-ULP. No context points are extrapolated.

## (a) Balanced (`--spec 5`) `--kv fp4` vs `--kv f16` (`slots=1`, `--ctx 65536`)

- `@@READY` KV label check (`f16` arm reports `f16`, `fp4` arm reports `fp4`): **PASS** (actual `f16` arm `f16`, `fp4` arm `fp4`).
- FP4 worker refuses interactive `O mode 0` (Lossless): `True` (`@@ERR bad_option`).
- VRAM banner: f16 `166.950 GiB`, fp4 `166.700 GiB`, delta `-0.250 GiB` (fp4 − f16).

| Workload | F16 prefill tok/s | FP4 prefill tok/s | Prefill ratio FP4/F16 | F16 gen tok/s | FP4 gen tok/s | Gen ratio FP4/F16 | Greedy exact | Prefix match |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| code | 198.20 | 233.41 | 1.1776× (+17.76%) | 95.54 | 99.07 | 1.0369× (+3.69%) | FAIL | 0.068 |
| math | 855.79 | 902.63 | 1.0547× (+5.47%) | 140.72 | 107.49 | 0.7639× (-23.61%) | FAIL | 0.068 |
| prose | 436.07 | 495.49 | 1.1363× (+13.63%) | 87.01 | 69.48 | 0.7985× (-20.15%) | FAIL | 0.005 |
| P16K | 2824.13 | 2779.10 | 0.9841× (-1.59%) | 139.11 | 139.37 | 1.0019× (+0.19%) | PASS | 1.000 |
| P32K | 3031.48 | 2972.69 | 0.9806× (-1.94%) | 127.53 | 127.21 | 0.9975× (-0.25%) | PASS | 1.000 |
| P64K | 3106.56 | 3043.70 | 0.9798× (-2.02%) | 133.27 | 133.10 | 0.9987× (-0.13%) | PASS | 1.000 |

- Mean prefill `P16K/P32K/P64K` throughput ratio (FP4/F16): `0.9815× (-1.85%)` (P64K prompt `65000` tokens, prefill probe `gen=16` under `--ctx 65536`; `code/math/prose` use `gen=192`).
- `code/math/prose` mean token-prefix match (FP4 vs FP16): `0.047`.

## (a2) `s32` shared-prefix `C=32` (slots=32 Balanced)

Wide `--slots 32` runs without DSpark (`--draft` requires `--slots 1`); shared prefix 512 tokens + per-slot suffix, batched `W 32` decode.

| KV | WC shared-prefill tok/s | W32 median step ms | C=32 decode agg tok/s | Slot traces exact | Prefix match mean |
|---|---:|---:|---:|:---:|:---:|
| f16 | 1534.15 | 45.02 | 710.80 | n/a | n/a |
| fp4 | 1534.42 | 45.18 | 708.21 | 8.00 | 0.495 |

- C=32 decode throughput ratio (FP4 vs F16): `0.9964× (-0.36%)`; mean per-slot greedy prefix match: `0.495`.

## (b) 64K needle-in-a-haystack & greedy prefix match (`fp4` vs `f16`)

- Passphrase `BLUE-COMET-7419` inside 64000 filler tokens, depths ~20% / ~50% / ~80%, `gen=64`, cold prefill (`B70_HOST_CACHE_MB=0`, `--ctx 65536`).
- Retrieval (`f16`): `3 / 3`; retrieval (`fp4`): `3 / 3`. FP4 retrieval is reported as measured (lossy KV, not silently relaxed or promoted).
- Mean token-prefix match across needles (fp4 vs f16): `1.000`.

| Needle | Depth | F16 retrieved | FP4 retrieved | Token prefix match | F16 text | FP4 text |
|---|---:|---|---|---:|---|---|
| needle_p20 | 20% | PASS | PASS | 1.000 | ` BLUE-COMET-7419
;
                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % mo` | ` BLUE-COMET-7419
;
                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % mo` |
| needle_p50 | 50% | PASS | PASS | 1.000 | ` BLUE-COMET-7419
;
                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % mo` | ` BLUE-COMET-7419
;
                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % mo` |
| needle_p80 | 80% | PASS | PASS | 1.000 | ` BLUE-COMET-7419
;
                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % mo` | ` BLUE-COMET-7419
;
                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % mo` |

## (c) HostPrefixCache FP4 save/restore & cross-format isolation

- FP4 (`--kv fp4`, `B70_HOST_CACHE=1`): saved prefix restored tokens `1024` (eval `0`), greedy replay exact match: **PASS** (gate `PASS`).
- FP16 (`--kv f16`) save/restore replay exact match: **PASS** (restored `1024` tokens).
- Cross-format isolation: `HostCacheKey.quality_mode` bit `24` (`1 << 24`) separates FP4 keys from FP16 keys (`hc_key()` bit `24` never collides with bits `0..1` or `8..23`). Verified on the real `b70::HostPrefixCache` class by `arcane/tests/test_dsv41_w31_kv_fp4_cpu.py` (insert FP16, FP4 lookup misses; insert FP4, both coexist and each format restores only its own exact bytes). `HostPrefixCache` is per-process RAM; separate engine processes cannot cross-read each other's snapshots.

## (d) FP16 `--kv f16` Balanced + Lossless 0-ULP parity vs `/tmp/w30f_b70_engine.bak`

- Balanced 0-ULP across fresh ABBA servers `['base_a', 'new_b1', 'new_b2', 'base_a2']`: **PASS**
- Lossless 0-ULP across fresh ABBA servers `['base_a', 'new_b1', 'new_b2', 'base_a2']`: **PASS**

| Group | Workload | base_a == new_b1 == new_b2 == base_a2 |
|---|---|:---:|
| Balanced | code | PASS |
| Balanced | math | PASS |
| Balanced | prose | PASS |
| Balanced | P2048 | PASS |
| Lossless | code | PASS |
| Lossless | math | PASS |
| Lossless | prose | PASS |
| Lossless | P2048 | PASS |

## (e) CLI rejection (`--mode lossless --kv fp4`)

- `--mode lossless --kv fp4` exit code: `2` (required `2`): **PASS**.
- `--help` advertises `fp4`: `True`.

## WARNs & GPU Faults

- Total `WARN` lines across recorded arms: `0` (unexpected non-FP4 WARNs: `0`; FP4 arms allow only an explicit FP4 KV lossy notice and count every other WARN as a failure).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta, filtered by baseline `FAULT_RE`): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` blocks unprivileged `dmesg`).
- Stderr GPU fault signature matches across all recorded arms: `0` (gate requires `0`).
