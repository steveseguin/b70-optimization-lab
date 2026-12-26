models: opus=W30E kimi=W30E astra=W30E carbon=W30E

# DeepSeek-V4.1 Wave-30E Receipt — TopK Split Stages, CopyDrafter Precision & Host LCP-64K

- Wave stamp: `models: opus=W30E kimi=W30E astra=W30E carbon=W30E`
- Config: `6× B70 EP=6` (`UD-IQ2_XXS` + `engram-MXFP8` + `dspark-Q8_0`), `--kv f16`, `--spec 5`, `slots=1`, ABBA `base_a -> new_b1 -> new_b2 -> base_a2` (base = W30D binary `/tmp/w30d_b70_engine.bak`, new = Wave-30E binary).
- Profiling state: **UNPROFILED** (`B70_DSV41_BLOCK_PROFILE=0`, `B70_DSV41_EP_PROFILE=0`, `B70_PROF=0` on every arm; the `stages` split table and `[DSPARK_PROF]` captures are separate 1-shot diagnostic runs).
- New binary SHA-256: `fccb227f3547a0ffb472caf69436e217d60d4c21255cabd1bbc587adae78f9d2` (`/home/steve/b70-optimization-lab/arcane/build/b70_engine`)
- Baseline binary SHA-256: `f6587718a39f93671a7dffc59cc78238648a0e6e1b4c8f62a154d843b7f1818d` (`/tmp/w30d_b70_engine.bak`)
- Live gate JSON: `/tmp/w30e_live/gate_all.json` (`sha256=714c768ab3a8669ec1f98e96c4585bfe12ca49247a5d888e7f57f68c7d435ebe`), gate `ok=True`.
- **Verdicts:** Balanced prefill `0-ULP` parity `True`; Lossless prefill `0-ULP` parity `True`; Balanced slots=1 decode parity `True`; Lossless slots=1 decode parity `True`; WARNs=`0`; `TOTAL_NEW_GPU_FAULTS`=`0` (`journalctl -k` delta, dmesg delta=`None`).

## Balanced Long-Context Prefill (`--mode balanced --ctx 65536 --kv f16`, `gen=16`) — `P16K` / `P32K` / `P64K`

- Exact `0-ULP` token parity across all 4 ABBA arms: `True` — `{'P16K': True, 'P32K': True, 'P64K': True}`.
- `P64K` prompt length is `65000` tokens (leaves 536 positions under `--ctx 65536` for `gen=16`).

| Workload | Base prefill (tok/s) | New prefill (tok/s) | Base `fed_ms` | New `fed_ms` | Prefill speedup (`base fed_ms` / `new fed_ms`) | `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `P16K` | 2633.90 | **2764.09** | 6220.44 | 5927.46 | 1.0494× (+4.94%) | True |
| `P32K` | 2857.81 | **3025.43** | 11466.13 | 10830.87 | 1.0587× (+5.87%) | True |
| `P64K` | 2846.51 | **3100.31** | 22835.00 | 20965.65 | 1.0892× (+8.92%) | True |

| Arm | Role | `P16K` pf (tok/s) | `P32K` pf (tok/s) | `P64K` pf (tok/s) | WARNs |
|---|---|---:|---:|---:|---:|
| `base_a` | base | 2636.20 | 2861.22 | 2848.68 | 0 |
| `new_b1` | new | 2764.35 | 3027.09 | 3100.19 | 0 |
| `new_b2` | new | 2763.82 | 3023.77 | 3100.42 | 0 |
| `base_a2` | base | 2631.60 | 2854.41 | 2844.34 | 0 |

## Lossless Long-Context Prefill (`--mode lossless --ctx 65536 --kv f16`) — `LL P32K` (`gen=16`)

- Exact `0-ULP` token parity: `True` — `{'P32K': True}`.

| Workload | Base prefill (tok/s) | New prefill (tok/s) | Base `fed_ms` | New `fed_ms` | Prefill speedup | `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `LL P32K` | 538.03 | **541.10** | 60902.80 | 60558.76 | 1.0057× (+0.57%) | True |

## Top-K Split Stages Diagnostic (`B70_DSV41_TOPK_STAGES=1/2/4/7`, Balanced `P64K`, 1-shot)

- Diagnostic-only timing comparison: **no `0-ULP` parity assertion for `stages != 7`** (`stages=7` parity vs default new arm = `True`).

| `B70_DSV41_TOPK_STAGES` | Prefill (tok/s) | `fed_ms` | `select_topk_s` | Decode gen (tok/s) | Matches `stages=7` tokens |
|---:|---:|---:|---:|---:|---|
| `1` | 2826.06 | 23000.22 | 0.130561 | 70.14 | True |
| `2` | 2753.20 | 23608.92 | 0.772257 | 74.53 | True |
| `4` | 2797.18 | 23237.66 | 0.396514 | 72.27 | True |
| `7` | 2984.46 | 21779.49 | 1.052137 | 76.06 | True |

## Single-User Decode (`slots=1`, Balanced `--mode balanced --ctx 16384`) — ABBA `code` / `math` / `prose` (`gen=192`)

- Exact `0-ULP` token parity vs W30D baseline across all 4 ABBA arms: `True` — `{'code': True, 'math': True, 'prose': True}`.

| Workload | Base gen (tok/s) | New gen (tok/s) | Base gen ms | New gen ms | Speedup (`base ms` / `new ms`) | `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `code` | 94.19 | **95.03** | 2038.55 | 2020.50 | 1.0089× (+0.89%) | True |
| `math` | 137.38 | **139.38** | 1397.59 | 1377.60 | 1.0145× (+1.45%) | True |
| `prose` | 85.60 | **85.84** | 2243.03 | 2236.98 | 1.0027× (+0.27%) | True |
| `canon_mean` | 105.72 | **106.75** | 1893.06 | 1878.36 | 1.0078× (+0.78%) | True |

| Arm | Role | `code` gen tok/s | `math` gen tok/s | `prose` gen tok/s | WARNs |
|---|---|---:|---:|---:|---:|
| `base_a` | base | 94.08 | 137.36 | 85.61 | 0 |
| `new_b1` | new | 94.85 | 140.46 | 85.23 | 0 |
| `new_b2` | new | 95.20 | 138.30 | 86.44 | 0 |
| `base_a2` | base | 94.29 | 137.40 | 85.59 | 0 |

## Single-User Decode (`slots=1`, Lossless `--mode lossless --ctx 16384`) — ABBA `code` / `math` / `prose` (`gen=192`)

- Exact `0-ULP` token parity vs W30D baseline across all 4 ABBA arms: `True` — `{'code': True, 'math': True, 'prose': True}`.

| Workload | Base gen (tok/s) | New gen (tok/s) | Base gen ms | New gen ms | Speedup (`base ms` / `new ms`) | `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `code` | 65.18 | **65.50** | 2945.81 | 2931.31 | 1.0049× (+0.49%) | True |
| `math` | 88.27 | **88.67** | 2175.21 | 2165.36 | 1.0045× (+0.45%) | True |
| `prose` | 55.22 | **55.45** | 1647.95 | 1641.14 | 1.0041× (+0.41%) | True |
| `canon_mean` | 69.56 | **69.87** | 2256.32 | 2245.94 | 1.0046× (+0.46%) | True |

| Arm | Role | `code` gen tok/s | `math` gen tok/s | `prose` gen tok/s | WARNs |
|---|---|---:|---:|---:|---:|
| `base_a` | base | 65.15 | 88.36 | 55.14 | 0 |
| `new_b1` | new | 65.52 | 88.68 | 55.47 | 0 |
| `new_b2` | new | 65.48 | 88.66 | 55.43 | 0 |
| `base_a2` | base | 65.20 | 88.18 | 55.30 | 0 |

## `[DSPARK_PROF]` Capture Breakdown (`B70_DSV41_DSPARK_PROF=1`, `slots=1`, `code` / `math` / `prose`)

### Balanced (`--mode balanced`) `bal_prof` — `1` `[DSPARK_PROF]` stderr lines

| Field | Mean | Last | Samples |
|---|---:|---:|---:|
| `d2h_sync` | 1.480 | 1.480 | 1 |
| `dense_layers` | 463.641 | 463.641 | 1 |
| `dice_children` | 17.295 | 17.295 | 1 |
| `drafts` | 155.000 | 155.000 | 1 |
| `embed_tap` | 40.885 | 40.885 | 1 |
| `head_in_gemv` | 76.636 | 76.636 | 1 |
| `inject_calls` | 158.000 | 158.000 | 1 |
| `markov_chain` | 63.718 | 63.718 | 1 |

Sample raw lines:

- `[DSPARK_PROF] embed_tap=40.885ms/313 dense_layers=463.641ms/155 head_in_gemv=76.636ms/155 markov_chain=63.718ms/155 dice_children=17.295ms/155 d2h_sync=1.480ms/155 | drafts=155 inject_calls=158 (queues drained per part)`

### Lossless (`--mode lossless`) `ll_prof` — `1` `[DSPARK_PROF]` stderr lines

| Field | Mean | Last | Samples |
|---|---:|---:|---:|
| `d2h_sync` | 1.111 | 1.111 | 1 |
| `dense_layers` | 518.441 | 518.441 | 1 |
| `dice_children` | 0.000 | 0.000 | 1 |
| `drafts` | 140.000 | 140.000 | 1 |
| `embed_tap` | 72.397 | 72.397 | 1 |
| `head_in_gemv` | 94.246 | 94.246 | 1 |
| `inject_calls` | 143.000 | 143.000 | 1 |
| `markov_chain` | 52.931 | 52.931 | 1 |

Sample raw lines:

- `[DSPARK_PROF] embed_tap=72.397ms/283 dense_layers=518.441ms/140 head_in_gemv=94.246ms/140 markov_chain=52.931ms/140 dice_children=0.000ms/0 d2h_sync=1.111ms/140 | drafts=140 inject_calls=143 (queues drained per part)`

## VRAM Delta (`new` minus `base` ABBA means)

- Banner `VRAM` total: base = `166.705 GiB`, new = `166.705 GiB`, delta = `+0.0000 GiB`.
- Mean per-rank `ready_usm`: base = `27.784 GiB`, new = `27.784 GiB`, delta = `+0.0000 GiB`.
- Minimum `vram phase=ready` `min_free`: `3.139 GiB` (`vram_fit=True`).
- Per-rank USM delta GiB: `{"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0}`

## WARNs & GPU Faults

- Total `WARN` lines across all arms: `0` (gate requires `0`).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k` since campaign start minus baseline count): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` blocks unprivileged `dmesg`).
- Stderr GPU fault signature matches across all arms: `0`.
