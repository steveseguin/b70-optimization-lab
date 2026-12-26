models: opus=W30D kimi=W30D astra=W30D carbon=W30D

# DeepSeek-V4.1 Wave-30D Receipt — DICE Markov-Tree Child Expansion (#586, `B70_DSV41_DDTREE_DICE`)

- Wave stamp: `models: opus=W30D kimi=W30D astra=W30D carbon=W30D`
- Config: `6× B70 EP=6` (`UD-IQ2_XXS` + `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`), `--ctx 16384`, `--kv f16`, `slots=1`, `spec=5`, canonical `gen=192` (`code`/`math`/`prose`) + `P2048` (`gen=32`). ABBA toggles `B70_DSV41_DDTREE_DICE` only (`off_a=0 -> on_b1=1 -> on_b2=1 -> off_a2=0`) with `B70_DDTREE=1`, `B70_DSV41_DDTREE=1` and `B70_DSV41_DSPARK_TP_HEAD=1`; plus one Balanced `B70_DDTREE=0` (`DICE=0`) control arm.
- Profiling state: **UNPROFILED** (`B70_DSV41_BLOCK_PROFILE=0`, `B70_DSV41_EP_PROFILE=0` on all arms — draft latency is not profile-inflated).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf`; PLE: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file`; DSpark: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`
- Binary SHA-256: `f6587718a39f93671a7dffc59cc78238648a0e6e1b4c8f62a154d843b7f1818d`
- Baseline binary SHA-256: `5c2b14a73f59b0580c91dc0f3c9583e6db31efe1513e469b497a9cc904518051`
- Live gate JSON: `/tmp/w30d_live/gate_all.json` (`sha256=69c6cee747ad42dba1a9199c81cf515c56b05b5ebf489d9d93e8334dd6563875`), gate `ok=True`.
- **Verdicts:** Balanced `0-ULP` parity `4/4` (`all_exact=True`, banner ok=`True`, `DDTREE=0` compared=`True`); Lossless `0-ULP` parity `4/4` (`all_exact=True`, banner ok=`True`); WARNs=`0`; new GPU faults (`journalctl -k` / `dmesg`)=`0`; `min_free` min=`3.198 GiB` (`vram_fit=True`).

## Balanced `6× B70 EP=6` ABBA (`--kv f16`, UNPROFILED) — Canonical `code` / `math` / `prose` (`gen=192`)

- Exact `0-ULP` token/ID parity across all 4 ABBA arms: **4/4** (canonical mean exact=`True`, `all_exact=True`); banner `ddtree_dice` `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0', 'ddtree0': '0'}` (`banners_ok=True`).

| Workload | `off` gen (tok/s) | `on` gen (tok/s) | `off` gen ms | `on` gen ms | Speedup (`off` ms / `on` ms) | Exact `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `code` | 93.06 | **94.25** | 2063.00 | **2037.14** | **1.0127× (+1.27%)** | True |
| `math` | 137.96 | **137.83** | 1391.70 | **1393.01** | **0.9991× (-0.09%)** | True |
| `prose` | 80.51 | **85.60** | 2384.82 | **2243.05** | **1.0632× (+6.32%)** | True |
| `canon_mean` | 103.85 | **105.89** | 1946.50 | **1891.07** | **1.0293× (+2.93%)** | True |

| Arm | `ddtree_dice` banner | `code` gen tok/s | `math` gen tok/s | `prose` gen tok/s | `canon_mean` | WARNs |
|---|---:|---:|---:|---:|---:|---:|
| `off_a` | 0 | 93.17 | 138.01 | 80.52 | 103.90 | 0 |
| `on_b1` | 1 | 94.36 | 137.45 | 85.64 | 105.82 | 0 |
| `on_b2` | 1 | 94.14 | 138.21 | 85.56 | 105.97 | 0 |
| `off_a2` | 0 | 92.96 | 137.92 | 80.50 | 103.79 | 0 |

## Lossless `6× B70 EP=6` ABBA (`--kv f16`, UNPROFILED) — Canonical `code` / `math` / `prose` (`gen=192`)

- Exact `0-ULP` token/ID parity across all 4 ABBA arms: **4/4** (canonical mean exact=`True`, `all_exact=True`); banner `ddtree_dice` `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}` (`banners_ok=True`).

| Workload | `off` gen (tok/s) | `on` gen (tok/s) | `off` gen ms | `on` gen ms | Speedup (`off` ms / `on` ms) | Exact `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `code` | 65.16 | **63.61** | 2946.40 | **3018.43** | **0.9761× (-2.39%)** | True |
| `math` | 88.42 | **85.70** | 2171.54 | **2240.42** | **0.9693× (-3.07%)** | True |
| `prose` | 55.17 | **54.49** | 1649.32 | **1669.88** | **0.9877× (-1.23%)** | True |
| `canon_mean` | 69.59 | **67.94** | 2255.75 | **2309.58** | **0.9767× (-2.33%)** | True |

| Arm | `ddtree_dice` banner | `code` gen tok/s | `math` gen tok/s | `prose` gen tok/s | `canon_mean` | WARNs |
|---|---:|---:|---:|---:|---:|---:|
| `off_a` | 0 | 65.19 | 88.54 | 55.22 | 69.65 | 0 |
| `on_b1` | 1 | 63.62 | 85.54 | 54.51 | 67.89 | 0 |
| `on_b2` | 1 | 63.60 | 85.86 | 54.48 | 67.98 | 0 |
| `off_a2` | 0 | 65.14 | 88.30 | 55.13 | 69.52 | 0 |

## Balanced `B70_DDTREE=0` Control Arm (`DICE=0`, `DDTREE=0`) vs `DICE=0` / `DICE=1` ABBA

- Control banner `ddtree_dice=0`, `ddtree=0`; parity detail `ddtree0_compared=True`.

| Workload | `DDTREE=0` gen tok/s | `DICE=0` gen tok/s | `DICE=1` gen tok/s | `DICE=1` vs `DDTREE=0` | `0-ULP` parity (`DICE` vs `DDTREE=0`) |
|---|---:|---:|---:|---:|---|
| `code` | 89.35 | 93.06 | 94.25 | 1.0548× (+5.48%) | True |
| `math` | 138.56 | 137.96 | 137.83 | 0.9947× (-0.53%) | True |
| `prose` | 78.46 | 80.51 | 85.60 | 1.0910× (+9.10%) | True |
| `canon_mean` | 102.12 | n/a | n/a | n/a | n/a |
| `P2048` | 97.76 | 93.32 | 93.25 | 0.9539× (-4.61%) | True |

## `P2048` Prefill Sanity (`gen=32`)

| Group | Workload | `off` prefill (tok/s) | `on` prefill (tok/s) | `off` ms | `on` ms | Prefill speedup | `off` gen tok/s | `on` gen tok/s | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Balanced | `P2048` | 1924.49 | **1897.43** | 1064.18 | 1079.60 | 0.9857× (-1.43%) | 93.32 | 93.25 | True |
| Lossless | `P2048` | 364.85 | **365.56** | 5613.24 | 5602.46 | 1.0019× (+0.19%) | 67.03 | 59.09 | True |

## Draft Latency Receipt — `DsparkStats` / Destructor `spec dspark` (UNPROFILED)

- Source: `~DeepSeek41Graph` `[DeepSeek41] spec dspark(k=…): … N verify steps, … | draft S s, …` (and `DsparkStats` key=value fields where present), captured after clean stdin EOF on each fresh server with `B70_DSV41_BLOCK_PROFILE=0`. `draft_ms/step` = `draft_s × 1000 / verify_steps`; `tok/step` = engine `tokens/step` (`spec_tokens / spec_steps`). Counters are cumulative over each server's session (identical warmup and workload sequence across ABBA arms).

### Balanced

| Arm | `draft_s` (s) | `steps` | `drafted` / `proposed` | `accepted` | `dice_child_wins` | `draft_ms/step` | `tok/step` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `off_a` | 0.663 | 177 | 766 | 433 | 0 | **3.7458** | **3.450** |
| `on_b1` | 0.653 | 166 | 844 | 444 | 8 | **3.9337** | **3.670** |
| `on_b2` | 0.655 | 166 | 844 | 444 | 8 | **3.9458** | **3.670** |
| `off_a2` | 0.660 | 177 | 766 | 433 | 0 | **3.7288** | **3.450** |
| `off_mean` | 0.661 | 177 | 766 | 433 | 0 | **3.7373** | **3.450** |
| `on_mean` | 0.654 | 166 | 844 | 444 | 8 | **3.9398** | **3.670** |

- `off` vs `on` `draft_ms/step` ratio (`on`/`off`): `1.0542×` (`off` mean `3.7373` ms vs `on` mean `3.9398` ms).

### Lossless

| Arm | `draft_s` (s) | `steps` | `drafted` / `proposed` | `accepted` | `dice_child_wins` | `draft_ms/step` | `tok/step` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `off_a` | 0.742 | 151 | 451 | 360 | 0 | **4.9139** | **3.380** |
| `on_b1` | 0.753 | 146 | 521 | 365 | 2 | **5.1575** | **3.500** |
| `on_b2` | 0.761 | 146 | 521 | 365 | 2 | **5.2123** | **3.500** |
| `off_a2` | 0.735 | 151 | 451 | 360 | 0 | **4.8675** | **3.380** |
| `off_mean` | 0.738 | 151 | 451 | 360 | 0 | **4.8907** | **3.380** |
| `on_mean` | 0.757 | 146 | 521 | 365 | 2 | **5.1849** | **3.500** |

- `off` vs `on` `draft_ms/step` ratio (`on`/`off`): `1.0602×` (`off` mean `4.8907` ms vs `on` mean `5.1849` ms).

## Per-Rank VRAM Receipt (`rank0`–`rank5`)

- `Extra VRAM` = mean `ready_free` (`off_a`, `off_a2`) − mean `ready_free` (`on_b1`, `on_b2`) from `vram phase=ready` (positive = more VRAM used with DICE ON). `plan` columns are from `preflight rank R` lines; USM from `B70_DSV41_VRAM_LOG=1`.

### Balanced

| Rank | `off` plan GiB | `on` plan GiB | plan Δ GiB | `off` free GiB | `on` free GiB | Extra VRAM GiB | `off` USM GiB | `on` USM GiB | USM Δ GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rank0` | 28.663 | 28.663 | +0.0000 | 3.736 | 3.736 | **+0.0000 GiB** | 27.957 | 27.957 | +0.0000 |
| `rank1` | 28.130 | 28.130 | +0.0000 | 4.351 | 4.351 | **+0.0000 GiB** | 27.416 | 27.416 | +0.0000 |
| `rank2` | 28.258 | 28.258 | +0.0000 | 4.223 | 4.223 | **+0.0005 GiB** | 27.544 | 27.544 | +0.0000 |
| `rank3` | 28.404 | 28.404 | +0.0000 | 4.050 | 4.050 | **+0.0000 GiB** | 27.708 | 27.708 | +0.0000 |
| `rank4` | 28.229 | 28.229 | +0.0000 | 4.258 | 4.258 | **+0.0000 GiB** | 27.508 | 27.508 | +0.0000 |
| `rank5` | 29.251 | 29.251 | +0.0000 | 3.198 | 3.198 | **+0.0000 GiB** | 28.555 | 28.555 | +0.0000 |

- **Rank 5 extra VRAM:** `+0.0000 GiB`; **peers mean extra VRAM:** `+0.0001 GiB` (per-peer `[0.0, 0.0, 0.0005, 0.0, 0.0]`).

### Lossless

| Rank | `off` plan GiB | `on` plan GiB | plan Δ GiB | `off` free GiB | `on` free GiB | Extra VRAM GiB | `off` USM GiB | `on` USM GiB | USM Δ GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rank0` | 28.663 | 28.663 | +0.0000 | 3.777 | 3.777 | **+0.0000 GiB** | 27.917 | 27.917 | +0.0000 |
| `rank1` | 28.130 | 28.130 | +0.0000 | 4.385 | 4.385 | **+0.0000 GiB** | 27.384 | 27.384 | +0.0000 |
| `rank2` | 28.258 | 28.258 | +0.0000 | 4.256 | 4.256 | **+0.0000 GiB** | 27.512 | 27.512 | +0.0000 |
| `rank3` | 28.404 | 28.404 | +0.0000 | 4.101 | 4.101 | **+0.0000 GiB** | 27.658 | 27.658 | +0.0000 |
| `rank4` | 28.229 | 28.229 | +0.0000 | 4.285 | 4.285 | **+0.0000 GiB** | 27.483 | 27.483 | +0.0000 |
| `rank5` | 29.251 | 29.251 | +0.0000 | 3.249 | 3.249 | **+0.0000 GiB** | 28.505 | 28.505 | +0.0000 |

- **Rank 5 extra VRAM:** `+0.0000 GiB`; **peers mean extra VRAM:** `+0.0000 GiB` (per-peer `[0.0, 0.0, 0.0, 0.0, 0.0]`).

## Parity, Banners, WARNs and GPU Faults

- Balanced parity: `4/4` (`{'code': True, 'math': True, 'prose': True, 'P2048': True}`).
- Lossless parity: `4/4` (`{'code': True, 'math': True, 'prose': True, 'P2048': True}`).
- Banner `ddtree_dice`: Balanced `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0', 'ddtree0': '0'}`, Lossless `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}`.
- **WARNs:** `0` across all recorded arms. **New GPU faults (`dmesg`/`journalctl -k`):** `0`.
- **VRAM fit:** min `min_free` at `vram phase=ready` = `3.198 GiB` (`vram_fit=True`).

## Provenance: `.ze_info`, Card-4 Test and Dual Audits

### `.ze_info` #1

- Source: `/mnt/fast-ai/tmp/w30d/zeinfo_arcane_w30d.json` (`sha256=f6587718a39f93671a7dffc59cc78238648a0e6e1b4c8f62a154d843b7f1818d`, `1594` B); binary sha `f6587718a39f93671a7dffc59cc78238648a0e6e1b4c8f62a154d843b7f1818d`.
- `images=62`, `kernels=5775`, `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33`, `new_or_changed=0`.

### `.ze_info` #2

- Source: `/mnt/fast-ai/tmp/w30d/opus/zeinfo_v3.json` (`sha256=7da7507d49a7b85eab87019a1d82cad3a24972139eeb24edf61577dd7a7d2e3b`, `210` B); binary sha `7da7507d49a7b85eab87019a1d82cad3a24972139eeb24edf61577dd7a7d2e3b`.
- `images=101`, `kernels=101`, `spills=0`, `private_kernels=0`, `thread_buffer_kernels=0`, `new_or_changed=n/a`.

### Card-4 GPU Test

- Source: `/mnt/fast-ai/tmp/w30d/opus/dice_v3_run.log` (`sha256=39c1283cd0c0c1c5aaf31dd538eee56914569aabbb66c757344bc8714db428f7`, format `text`).

| Card-4 metric | Value |
|---|---|
| `ipc` | `0` |
| `cases` | `305` |
| `fails` | `0` |
| `diff_bits` | `0` |

```text
ipc=0 cases=305 fails=0 diff_bits=0
ipc=1 cases=599 fails=0 diff_bits=0
W30D_DSV41_DICE_PASS cases=600 fails=0 diff_bits=0
```

### Dual Audits

| Audit | Verdict | P0 | P1 | P2 | SHA-256 (16) | Source |
|---|---|---:|---:|---:|---|---|
| `astra` | `FIX-FIRST` | 0 | 0 | 1 | `e50fd77aa584671f` | `/mnt/fast-ai/tmp/w30d/astra/audit.md` |
| `carbon` | `FIX-FIRST` | 0 | 0 | 1 | `ff40cb6e62e22717` | `/mnt/fast-ai/tmp/w30d/carbon/audit.md` |


## `B70_DSV41_DICE_MIN_GAIN` Sweep (Balanced, Unprofiled, Prior Binary `03ea808eae86`)

| `min_gain` | `canon_mean` (tok/s) | mean ms | `code` | `math` | `prose` | `P2048 gen` | `steps` | `tok/step` | `verify_s` | `branch_wins` | `dice_child_wins` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` (ABBA) | 104.05 | 1921.57 | 92.55 | 134.87 | 84.72 | 88.50 | 165 | 3.70 | 5.543 | 31 | 11 |
| **`0.10` (default)** | **106.06** | **1890.75** | **93.86** | **138.67** | **85.64** | **91.24** | **166** | **3.67** | **5.430** | **30** | **8** |
| `0.15` | 103.74 | 1933.43 | 92.42 | 135.54 | 83.26 | 92.40 | 172 | 3.55 | 5.532 | 25 | 4 |
| `0.20` | 103.59 | 1944.77 | 92.93 | 136.54 | 81.29 | 94.34 | 175 | 3.49 | 5.532 | 16 | 3 |
| `0.25` | 102.57 | 1972.66 | 89.71 | 137.29 | 80.70 | 94.18 | 179 | 3.41 | 5.604 | 11 | 3 |

## Auto-Default Verification (`B70_DSV41_DDTREE_DICE` & `B70_DSV41_DICE_MIN_GAIN` Unset, Binary `f6587718a39f`)

- **Balanced (`auto_bal`):** banner `ddtree_dice=1`, `code 94.18 / math 137.44 / prose 85.64` (`105.75 tok/s` mean), `P2048 gen 91.21`, `166` steps, `3.67 tok/step`, `draft 0.654 s`, `verify 5.432 s`, `101` branched, `30 branch_wins`, `dice_child_wins=8` (exact match to `bal_on_b1`).
- **Lossless (`auto_ll`):** banner `ddtree_dice=0`, `code 65.11 / math 88.26 / prose 55.11` (`69.49 tok/s` mean), `P2048 gen 66.21`, `151` steps, `3.38 tok/step`, `draft 0.735 s`, `verify 6.765 s`, `20` branched, `5 branch_wins`, `dice_child_wins=0` (exact match to `ll_off_a`; zero Lossless regression).
