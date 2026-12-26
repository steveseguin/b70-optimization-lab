models: opus=W30F kimi=W30F astra=W30F carbon=W30F

# DeepSeek-V4.1 Wave-30F Receipt — #638 Lossless DSpark Fast Paths (`0-ULP`)

- Wave stamp: `models: opus=W30F kimi=W30F astra=W30F carbon=W30F`
- Config: `6× B70 EP=6` (`UD-IQ2_XXS` + `engram-MXFP8` + `dspark-Q8_0`), `--ctx 16384`, `--kv f16`, `--spec 5`, `--slots 1`, ABBA `base_a -> new_b1 -> new_b2 -> base_a2`.
- Baseline (`base`): Wave-30E binary `/tmp/w30e_b70_engine.bak`; `new`: installed Wave-30F binary (`arcane/build/b70_engine`).
- DICE / DDTree defaults: `B70_DSV41_DDTREE_DICE` **unset** on all arms so production auto-defaults run (Balanced auto-ON, Lossless auto-OFF).
- Profiling state: **UNPROFILED** (`B70_DSV41_BLOCK_PROFILE=0`, `B70_DSV41_EP_PROFILE=0`, `B70_PROF=0`) for both ABBA groups; the `[DSPARK_PROF]` tables come from separate 1-shot `B70_DSV41_DSPARK_PROF=1` runs.
- New binary SHA-256: `4af45adea93f334d3d053c2a717b79a9f7b653384b330b4e95a3f2fc852fc24e` (`/home/steve/b70-optimization-lab/arcane/build/b70_engine`)
- Baseline binary SHA-256: `fccb227f3547a0ffb472caf69436e217d60d4c21255cabd1bbc587adae78f9d2` (`/tmp/w30e_b70_engine.bak`)
- Live gate JSON: `/tmp/w30f_live/gate_all.json` (`sha256=4823430c0ccba529487d6e4ce8b89f08c3f97f61a294bf1bf781cda4abb5db72`), gate `ok=True`, `aborted=None`.
- **Verdicts:** Balanced `0-ULP` parity (incl. `P2048`) `True`; Lossless `0-ULP` parity (incl. `P2048`) `True`; VRAM banner delta `0.000 GiB` (`vram_banner_delta_zero=True`); WARNs=`0`; `TOTAL_NEW_GPU_FAULTS`=`0`.

## Balanced ABBA (`--mode balanced --ctx 16384 --kv f16`, UNPROFILED) — `code` / `math` / `prose` (`gen=192`) + `P2048` (`gen=32`)

- Exact `0-ULP` token parity across all 4 ABBA arms: `True` — `{'code': True, 'math': True, 'prose': True, 'P2048': True}`.
- `P2048` prompt length `2048` tokens, `gen=32`; canonical `gen=192`.

| Workload | Base gen (tok/s) | New gen (tok/s) | Base `gen_ms` | New `gen_ms` | Base ms/out-tok | New ms/out-tok | Speedup (`base ms` / `new ms`) | `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `code` | 95.09 | **95.85** | 2019.13 | 2003.12 | 10.516 | 10.433 | 1.0080× (+0.80%) | True |
| `math` | 138.85 | **140.57** | 1382.88 | 1365.82 | 7.202 | 7.114 | 1.0125× (+1.25%) | True |
| `prose` | 86.45 | **87.09** | 2220.98 | 2204.79 | 11.568 | 11.483 | 1.0073× (+0.73%) | True |
| `P2048` | 93.32 | **94.85** | 342.94 | 337.38 | 10.717 | 10.543 | 1.0165× (+1.65%) | True |
| `canon_mean` | 106.80 | **107.84** | 1874.33 | 1857.91 | 9.762 | 9.677 | 1.0088× (+0.88%) | True |

| Arm | Role | `code` tok/s | `math` tok/s | `prose` tok/s | `P2048` tok/s | Banner DICE | VRAM (GiB) | WARNs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_a` | base | 95.25 | 138.83 | 86.46 | 92.28 | 1 | 166.69 | 0 |
| `new_b1` | new | 95.90 | 139.89 | 87.13 | 94.94 | 1 | 166.69 | 0 |
| `new_b2` | new | 95.80 | 141.26 | 87.04 | 94.76 | 1 | 166.69 | 0 |
| `base_a2` | base | 94.93 | 138.86 | 86.44 | 94.36 | 1 | 166.69 | 0 |

### `balanced` `draft_ms/step` (server destructor DSpark stats: `draft_s / verify_steps`)

- Base mean `draft_ms/step` = `3.6205` ms; new mean = `3.3373` ms; delta (new − base) = `-0.2832` ms.

| Arm | `draft_ms/step` | `draft_s` | `verify_steps` | `tok/step` | Accept % |
|---|---:|---:|---:|---:|---:|
| `base_a` | 3.6265 | 0.602 | 166 | 3.670 | 52.6 |
| `new_b1` | 3.3434 | 0.555 | 166 | 3.670 | 52.6 |
| `new_b2` | 3.3313 | 0.553 | 166 | 3.670 | 52.6 |
| `base_a2` | 3.6145 | 0.600 | 166 | 3.670 | 52.6 |

## Lossless ABBA (`--mode lossless --ctx 16384 --kv f16`, UNPROFILED) — `code` / `math` / `prose` (`gen=192`) + `P2048` (`gen=32`)

- Exact `0-ULP` token parity across all 4 ABBA arms: `True` — `{'code': True, 'math': True, 'prose': True, 'P2048': True}`.
- `P2048` prompt length `2048` tokens, `gen=32`; canonical `gen=192`.

| Workload | Base gen (tok/s) | New gen (tok/s) | Base `gen_ms` | New `gen_ms` | Base ms/out-tok | New ms/out-tok | Speedup (`base ms` / `new ms`) | `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `code` | 65.53 | **66.44** | 2929.80 | 2889.64 | 15.259 | 15.050 | 1.0139× (+1.39%) | True |
| `math` | 88.68 | **89.80** | 2165.12 | 2138.23 | 11.277 | 11.137 | 1.0126× (+1.26%) | True |
| `prose` | 55.57 | **56.29** | 1637.60 | 1616.64 | 17.996 | 17.765 | 1.0130× (+1.30%) | True |
| `P2048` | 66.50 | **67.41** | 481.23 | 474.75 | 15.038 | 14.836 | 1.0136× (+1.36%) | True |
| `canon_mean` | 69.93 | **70.84** | 2244.17 | 2214.84 | 14.844 | 14.651 | 1.0132× (+1.32%) | True |

| Arm | Role | `code` tok/s | `math` tok/s | `prose` tok/s | `P2048` tok/s | Banner DICE | VRAM (GiB) | WARNs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_a` | base | 65.54 | 88.58 | 55.69 | 66.42 | 0 | 166.46 | 0 |
| `new_b1` | new | 66.54 | 89.90 | 56.37 | 67.87 | 0 | 166.46 | 0 |
| `new_b2` | new | 66.35 | 89.69 | 56.21 | 66.95 | 0 | 166.46 | 0 |
| `base_a2` | base | 65.53 | 88.78 | 55.45 | 66.58 | 0 | 166.46 | 0 |

### `lossless` `draft_ms/step` (server destructor DSpark stats: `draft_s / verify_steps`)

- Base mean `draft_ms/step` = `4.6953` ms; new mean = `4.2947` ms; delta (new − base) = `-0.4006` ms.

| Arm | `draft_ms/step` | `draft_s` | `verify_steps` | `tok/step` | Accept % |
|---|---:|---:|---:|---:|---:|
| `base_a` | 4.6821 | 0.707 | 151 | 3.380 | 79.8 |
| `new_b1` | 4.3377 | 0.655 | 151 | 3.380 | 79.8 |
| `new_b2` | 4.2517 | 0.642 | 151 | 3.380 | 79.8 |
| `base_a2` | 4.7086 | 0.711 | 151 | 3.380 | 79.8 |

## Before/After `[DSPARK_PROF]` Delta (`B70_DSV41_DSPARK_PROF=1`, 1-shot, `code/math/prose` `gen=192`, `slots=1`)

- Note: `B70_DSV41_DSPARK_PROF=1` drains queues at every part boundary (instrumented diagnostic timing, slower than unprofiled ABBA above).
- `ms/draft` = cumulative part `ms` divided by `drafts` reported on the same `[DSPARK_PROF]` line; delta = `new − base` (negative = faster).

| Capture | Mode | Role | `[DSPARK_PROF]` lines | WARNs | `draft_ms/step` (dspark stats) |
|---|---|---|---:|---:|---:|
| `bal_base` | balanced | base | 1 | 0 | 4.0387 |
| `bal_new` | balanced | new | 1 | 0 | 3.7871 |
| `ll_base` | lossless | base | 1 | 0 | 4.8143 |
| `ll_new` | lossless | new | 1 | 0 | 4.4071 |

### Balanced `balanced` before → after

| Part | Base ms/draft | New ms/draft | Delta ms/draft | Delta % | Base mean ms total | New mean ms total |
|---|---:|---:|---:|---:|---:|---:|
| `embed_tap` | 0.2612 | 0.2643 | **+0.0031** | +1.19% | 40.488 | 40.965 |
| `dense_layers` | 2.9733 | 2.7002 | **-0.2731** | -9.19% | 460.869 | 418.528 |
| `head_in_gemv` | 0.4787 | 0.4941 | **+0.0154** | +3.22% | 74.204 | 76.590 |
| `markov_chain` | 0.4129 | 0.4166 | **+0.0037** | +0.90% | 64.007 | 64.566 |
| `dice_children` | 0.1118 | 0.1115 | **-0.0003** | -0.27% | 17.336 | 17.284 |
| `d2h_sync` | 0.0097 | 0.0098 | **+0.0001** | +1.03% | 1.497 | 1.521 |
| **6-part sum** | 4.2476 | 3.9965 | **-0.2511** | n/a | — | — |
| `draft_ms/step` (dspark stats) | 4.0387 | 3.7871 | -0.2516 | n/a | — | — |

### Lossless `lossless` before → after

| Part | Base ms/draft | New ms/draft | Delta ms/draft | Delta % | Base mean ms total | New mean ms total |
|---|---:|---:|---:|---:|---:|---:|
| `embed_tap` | 0.5146 | 0.4656 | **-0.0490** | -9.52% | 72.040 | 65.178 |
| `dense_layers` | 3.7041 | 3.2959 | **-0.4082** | -11.02% | 518.579 | 461.426 |
| `head_in_gemv` | 0.6707 | 0.6663 | **-0.0044** | -0.66% | 93.902 | 93.281 |
| `markov_chain` | 0.3788 | 0.3785 | **-0.0003** | -0.08% | 53.034 | 52.994 |
| `dice_children` | 0.0000 | 0.0000 | **+0.0000** | n/a | 0.000 | 0.000 |
| `d2h_sync` | 0.0079 | 0.0081 | **+0.0002** | +2.53% | 1.109 | 1.132 |
| **6-part sum** | 5.2761 | 4.8144 | **-0.4617** | n/a | — | — |
| `draft_ms/step` (dspark stats) | 4.8143 | 4.4071 | -0.4072 | n/a | — | — |

## VRAM Delta (`new` minus `base` ABBA means)

- Banner `VRAM` total: base = `166.575 GiB`, new = `166.575 GiB`, delta = `+0.0000 GiB` (`0.000 GiB`; gate requires `0.000 GiB`).
- Mean per-rank `ready_usm`: base = `27.762 GiB`, new = `27.762 GiB`, delta = `+0.0000 GiB`.
- Minimum `vram phase=ready` `min_free`: `3.198 GiB` (`vram_fit=True`).
- Per-rank USM delta GiB: `{"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0}`

## WARNs & GPU Faults

- Total `WARN` lines across all arms: `0` (gate requires `0`).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta, filtered by baseline `FAULT_RE`): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` blocks unprivileged `dmesg`).
- Stderr GPU fault signature matches across all arms: `0` (gate requires `0`).
