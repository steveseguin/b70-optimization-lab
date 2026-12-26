models: opus=W30C kimi=W30C astra=W30C carbon=W30C

# DeepSeek-V4.1 Wave-30C Receipt — 0-ULP DSpark Vocab-Row TP6 Sharding (`B70_DSV41_DSPARK_TP_HEAD`)

- Wave stamp: `models: opus=W30C kimi=W30C astra=W30C carbon=W30C`
- Config: `6× B70 EP=6`, `--ctx 16384`, `--kv f16`, `slots=1`, `spec=5`, canonical `gen=192` + `P2048` (`gen=32`); toggled env `B70_DSV41_DSPARK_TP_HEAD` only.
- Profiling state: **UNPROFILED** (`B70_DSV41_BLOCK_PROFILE=0`, `B70_DSV41_EP_PROFILE=0` on all arms — draft latency is not profile-inflated).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf`; PLE: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file`; DSpark: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`
- Binary SHA-256: `5c2b14a73f59b0580c91dc0f3c9583e6db31efe1513e469b497a9cc904518051`
- Baseline binary SHA-256: `3c0dc1828736d6a47316ec0ed298a6d826898168edc61bd36ec1497189fe2d08`
- Live gate JSON: `/tmp/w30c_live/gate_all.json` (`sha256=2c592613b03d16fe1198fb105c498e7a41bbb54801b0445869dcdfbb976d5ef5`), gate `ok=True`.
- **Verdicts:** Balanced `0-ULP` parity `4/4` (`all_exact=True`, banner ok=`True`); Lossless `0-ULP` parity `4/4` (`all_exact=True`, banner ok=`True`); WARNs=`0`; new GPU faults (`dmesg`/`journalctl -k`)=`0`; `min_free` min=`3.198 GiB` (`vram_fit=True`).

## Balanced `6× B70 EP=6` ABBA (`--kv f16`, UNPROFILED) — Canonical `code` / `math` / `prose` (`gen=192`)

- Exact `0-ULP` token/ID parity across all 4 ABBA arms: **4/4** (canonical mean exact=`True`, `all_exact=True`); banner `dspark_tp_head` `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}` (`banners_ok=True`).

| Workload | `off` gen (tok/s) | `on` gen (tok/s) | `off` gen ms | `on` gen ms | Speedup (`off` ms / `on` ms) | Exact `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `code` | 90.15 | **92.73** | 2129.82 | **2070.53** | **1.0286× (+2.86%)** | True |
| `math` | 133.90 | **138.17** | 1433.91 | **1389.62** | **1.0319× (+3.19%)** | True |
| `prose` | 77.87 | **80.53** | 2465.81 | **2384.11** | **1.0343× (+3.43%)** | True |
| `canon_mean` | 100.64 | **103.81** | 2009.85 | **1948.09** | **1.0317× (+3.17%)** | True |

| Arm | `dspark_tp_head` banner | `code` gen tok/s | `math` gen tok/s | `prose` gen tok/s | `canon_mean` | WARNs |
|---|---:|---:|---:|---:|---:|---:|
| `off_a` | 0 | 90.16 | 134.31 | 77.89 | 100.79 | 0 |
| `on_b1` | 1 | 93.08 | 138.05 | 80.56 | 103.90 | 0 |
| `on_b2` | 1 | 92.38 | 138.28 | 80.50 | 103.72 | 0 |
| `off_a2` | 0 | 90.14 | 133.49 | 77.84 | 100.49 | 0 |

## Lossless `6× B70 EP=6` ABBA (`--kv f16`, UNPROFILED) — Canonical `code` / `math` / `prose` (`gen=192`)

- Exact `0-ULP` token/ID parity across all 4 ABBA arms: **4/4** (canonical mean exact=`True`, `all_exact=True`); banner `dspark_tp_head` `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}` (`banners_ok=True`).

| Workload | `off` gen (tok/s) | `on` gen (tok/s) | `off` gen ms | `on` gen ms | Speedup (`off` ms / `on` ms) | Exact `0-ULP` parity |
|---|---:|---:|---:|---:|---:|---|
| `code` | 63.62 | **65.70** | 3017.68 | **2922.32** | **1.0326× (+3.26%)** | True |
| `math` | 86.20 | **88.63** | 2227.31 | **2166.18** | **1.0282× (+2.82%)** | True |
| `prose` | 53.46 | **55.11** | 1702.24 | **1651.30** | **1.0309× (+3.09%)** | True |
| `canon_mean` | 67.76 | **69.81** | 2315.75 | **2246.60** | **1.0308× (+3.08%)** | True |

| Arm | `dspark_tp_head` banner | `code` gen tok/s | `math` gen tok/s | `prose` gen tok/s | `canon_mean` | WARNs |
|---|---:|---:|---:|---:|---:|---:|
| `off_a` | 0 | 63.60 | 86.18 | 53.50 | 67.76 | 0 |
| `on_b1` | 1 | 65.73 | 88.74 | 55.10 | 69.86 | 0 |
| `on_b2` | 1 | 65.67 | 88.53 | 55.11 | 69.77 | 0 |
| `off_a2` | 0 | 63.65 | 86.22 | 53.42 | 67.76 | 0 |

## `P2048` Prefill Sanity (`gen=32`)

| Group | Workload | `off` prefill (tok/s) | `on` prefill (tok/s) | `off` ms | `on` ms | Prefill speedup | `off` gen tok/s | `on` gen tok/s | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Balanced | `P2048` | 1924.16 | **1922.47** | 1064.36 | 1065.30 | 0.9991× (-0.09%) | 90.96 | 94.19 | True |
| Lossless | `P2048` | 365.85 | **365.73** | 5597.98 | 5599.77 | 0.9997× (-0.03%) | 56.17 | 57.10 | True |

## Draft Latency Receipt — `DsparkStats` / Destructor `spec dspark` (UNPROFILED)

- Source: `~DeepSeek41Graph` `[DeepSeek41] spec dspark(k=…): … N verify steps, … | draft S s, …` (and `DsparkStats` key=value fields where present), captured after clean stdin EOF on each fresh server with `B70_DSV41_BLOCK_PROFILE=0`. `draft_ms/step` = `draft_s × 1000 / verify_steps`; `tok/step` = engine `tokens/step` (`spec_tokens / spec_steps`). Counters are cumulative over each server's session (identical warmup and workload sequence across ABBA arms).

### Balanced

| Arm | `draft_s` (s) | `steps` | `drafted` / `proposed` | `accepted` | `draft_ms/step` | `tok/step` |
|---|---:|---:|---:|---:|---:|---:|
| `off_a` | 0.870 | 177 | 766 | 433 | **4.9153** | **3.450** |
| `on_b1` | 0.659 | 177 | 766 | 433 | **3.7232** | **3.450** |
| `on_b2` | 0.659 | 177 | 766 | 433 | **3.7232** | **3.450** |
| `off_a2` | 0.872 | 177 | 766 | 433 | **4.9266** | **3.450** |
| `off_mean` | 0.871 | 177 | 766 | 433 | **4.9209** | **3.450** |
| `on_mean` | 0.659 | 177 | 766 | 433 | **3.7232** | **3.450** |

- `off` vs `on` `draft_ms/step` ratio (`on`/`off`): `0.7566×` (`off` mean `4.9209` ms vs `on` mean `3.7232` ms).

### Lossless

| Arm | `draft_s` (s) | `steps` | `drafted` / `proposed` | `accepted` | `draft_ms/step` | `tok/step` |
|---|---:|---:|---:|---:|---:|---:|
| `off_a` | 0.927 | 154 | 437 | 357 | **6.0195** | **3.320** |
| `on_b1` | 0.743 | 154 | 437 | 357 | **4.8247** | **3.320** |
| `on_b2` | 0.743 | 154 | 437 | 357 | **4.8247** | **3.320** |
| `off_a2` | 0.927 | 154 | 437 | 357 | **6.0195** | **3.320** |
| `off_mean` | 0.927 | 154 | 437 | 357 | **6.0195** | **3.320** |
| `on_mean` | 0.743 | 154 | 437 | 357 | **4.8247** | **3.320** |

- `off` vs `on` `draft_ms/step` ratio (`on`/`off`): `0.8015×` (`off` mean `6.0195` ms vs `on` mean `4.8247` ms).

## Per-Rank VRAM Receipt (`rank0`–`rank5`)

- `Extra VRAM` = mean `ready_free` (`off_a`, `off_a2`) − mean `ready_free` (`on_b1`, `on_b2`) from `vram phase=ready` (positive = more VRAM used with TP-head ON). `plan` columns are from `preflight rank R` lines. Expected blueprint signature: **Rank 5 `+0.00 GiB` extra** (reuses existing Rank-5 `output_w_` / `markov_w2`), **peers `~+0.10 GiB`** (~86.26 MiB `output_w` Q6_K shard + ~10.5 MiB `markov_w2` BF16 shard ≈ 96.8 MiB ≈ 0.095 GiB, rounded to `0.10 GiB` at `%.3f`/2-decimal free GiB).

### Balanced

| Rank | `off` plan GiB | `on` plan GiB | plan Δ GiB | `off` free GiB | `on` free GiB | Extra VRAM GiB | `off` USM GiB | `on` USM GiB | USM Δ GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rank0` | 28.568 | 28.663 | +0.0950 | 3.832 | 3.736 | **+0.0960 GiB** | 27.861 | 27.957 | +0.0960 |
| `rank1` | 28.034 | 28.130 | +0.0960 | 4.447 | 4.351 | **+0.0960 GiB** | 27.320 | 27.416 | +0.0960 |
| `rank2` | 28.163 | 28.258 | +0.0950 | 4.318 | 4.223 | **+0.0955 GiB** | 27.449 | 27.544 | +0.0950 |
| `rank3` | 28.309 | 28.404 | +0.0950 | 4.146 | 4.050 | **+0.0955 GiB** | 27.612 | 27.708 | +0.0960 |
| `rank4` | 28.134 | 28.229 | +0.0950 | 4.354 | 4.258 | **+0.0960 GiB** | 27.413 | 27.508 | +0.0950 |
| `rank5` | 29.251 | 29.251 | +0.0000 | 3.198 | 3.198 | **+0.0000 GiB** | 28.555 | 28.555 | +0.0000 |

- **Rank 5 extra VRAM:** `+0.0000 GiB`; **peers mean extra VRAM:** `+0.0958 GiB` (per-peer `[0.096, 0.096, 0.0955, 0.0955, 0.096]`).

### Lossless

| Rank | `off` plan GiB | `on` plan GiB | plan Δ GiB | `off` free GiB | `on` free GiB | Extra VRAM GiB | `off` USM GiB | `on` USM GiB | USM Δ GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rank0` | 28.568 | 28.663 | +0.0950 | 3.937 | 3.777 | **+0.1600 GiB** | 27.822 | 27.917 | +0.0950 |
| `rank1` | 28.034 | 28.130 | +0.0960 | 4.544 | 4.385 | **+0.1590 GiB** | 27.288 | 27.384 | +0.0960 |
| `rank2` | 28.163 | 28.258 | +0.0950 | 4.416 | 4.256 | **+0.1600 GiB** | 27.417 | 27.512 | +0.0950 |
| `rank3` | 28.309 | 28.404 | +0.0950 | 4.261 | 4.101 | **+0.1600 GiB** | 27.563 | 27.658 | +0.0950 |
| `rank4` | 28.134 | 28.229 | +0.0950 | 4.444 | 4.284 | **+0.1600 GiB** | 27.388 | 27.483 | +0.0950 |
| `rank5` | 29.251 | 29.251 | +0.0000 | 3.313 | 3.249 | **+0.0640 GiB** | 28.505 | 28.505 | +0.0000 |

- **Rank 5 extra VRAM:** `+0.0640 GiB`; **peers mean extra VRAM:** `+0.1598 GiB` (per-peer `[0.16, 0.159, 0.16, 0.16, 0.16]`).

## Parity, Banners, WARNs and GPU Faults

- Balanced parity: `4/4` (`{'code': True, 'math': True, 'prose': True, 'P2048': True}`).
- Lossless parity: `4/4` (`{'code': True, 'math': True, 'prose': True, 'P2048': True}`).
- Banner `dspark_tp_head`: Balanced `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}`, Lossless `{'off_a': '0', 'on_b1': '1', 'on_b2': '1', 'off_a2': '0'}`.
- **WARNs:** `0` across all recorded arms. **New GPU faults (`dmesg`/`journalctl -k`):** `0`.
- **VRAM fit:** min `min_free` at `vram phase=ready` = `3.198 GiB` (`vram_fit=True`).

## Provenance: `.ze_info`, Card-4 Test and Dual Audits

### `.ze_info` #1

- Source: `/mnt/fast-ai/tmp/w30c/zeinfo_arcane_w30c.json` (`sha256=5c2b14a73f59b0580c91dc0f3c9583e6db31efe1513e469b497a9cc904518051`, `1594` B); binary sha `5c2b14a73f59b0580c91dc0f3c9583e6db31efe1513e469b497a9cc904518051`.
- `images=62`, `kernels=5770`, `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33`, `new_or_changed=0`.

### `.ze_info` #2

- Source: `/mnt/fast-ai/tmp/w30c/opus/zeinfo_v2.json` (`sha256=b4f3340593113de6d5b9356c923dbf0e9345ac205ca8be2c23a1b78056960a53`, `210` B); binary sha `b4f3340593113de6d5b9356c923dbf0e9345ac205ca8be2c23a1b78056960a53`.
- `images=262`, `kernels=262`, `spills=0`, `private_kernels=0`, `thread_buffer_kernels=0`, `new_or_changed=n/a`.

### Card-4 GPU Test

- Source: `/mnt/fast-ai/tmp/w30c/opus/tphead_run_v2.log` (`sha256=2d331f1df813d92fceac245abe29a2943579e0ddaca3c0dd5dcc412fb4e72095`, format `text`).

| Card-4 metric | Value |
|---|---|
| `ipc` | `0` |
| `cases` | `1201` |
| `fails` | `0` |
| `diff_bits` | `0` |

```text
ipc=0 cases=1201 fails=0 diff_bits=0
ipc=1 cases=2402 fails=0 diff_bits=0
W30C_DSPARK_TP_HEAD_PASS cases=2402 fails=0 diff_bits=0
```

### Dual Audits

| Audit | Verdict | P0 | P1 | P2 | SHA-256 (16) | Source |
|---|---|---:|---:|---:|---|---|
| `astra` | `FIX-FIRST` | 0 | 0 | 4 | `5efe096382ef5cba` | `/mnt/fast-ai/tmp/w30c/astra/audit.md` |
| `carbon` | `GO` | 0 | 0 | 0 | `93ee7d6702377d9e` | `/mnt/fast-ai/tmp/w30c/carbon/audit.md` |

