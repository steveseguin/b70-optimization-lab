# DeepSeek-V4.1 Wave-36 `#641 + #677` — Wide Causal-Cone Qualification & Live Cancel/Recycle (`6× B70 EP=6`)

- **Verdict:** **`QUALIFIED_PASS`**
- **Date (UTC):** `2026-12-30T12:20:41Z`
- **models:** `opus=W36 kimi=W36 astra=W36 carbon=W36` *(read-only live re-qualification on prebuilt binary; zero C++ rebuild)*
- **Host / GPU:** `turind8` — `6× Intel Arc Pro B70 32 GiB` (`EP=6`, cards `0..5`, `BMG-G31`), staged `NEO 26.44` (`1.18.40734+8`, `IGC 2.43.9`), `oneAPI 2026.1.1`, `SYCL_UR_USE_LEVEL_ZERO_V2=1`
- **Pinned Binary SHA-256:** `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` (zero C++ rebuild)
- **Configuration:** `--ctx 16384 --slots 4 --kv f16`, `prefill_chunk=512`, `B70_HOST_CACHE=0`, `B70_HOST_CACHE_MB=0`, `B70_DSV41_VRAM_LOG=1`
- **Live Loads:** **`10/10` clean** · **`0` WARN lines** · **`TOTAL_NEW_GPU_FAULTS=0`** (`journalctl -k`: `0`, `stderr`: `0`, `dmesg_fault_delta=null` — kernel buffer restricted)
- **Paired JSON:** [`deepseek41-wave36-641-causal-cone-turind8.json`](deepseek41-wave36-641-causal-cone-turind8.json)

## 1. Executive Summary

All three live `6× B70 EP=6` gates for DeepSeek-V4.1 Wave-36 **`#641`** (wide causal-cone prefill) and **`#677`** (canceled dirty-cone slot recycle isolation) **PASS `10/10` fresh loads with `100%` bit-exact continuation parity and zero faults**:

1. **Lossless 4-Slot Cold `WC` ABBA (`--mode lossless --kv f16`):** **`1.6279×` (`+62.79%`)** overall speedup (`298.04s → 183.08s`; aggregate prefill **`384.38 → 625.72 tok/s`**), **`P16384` `1.7151×`**, strict **`0-ULP` exact across all 4 arms × 3 lengths × 4 slots × 17 tokens**.
2. **Balanced 4-Slot Cold `WC` ABBA (`--mode balanced --kv f16`):** **`1.6129×` (`+61.29%`)** overall speedup (`56.22s → 34.86s`; aggregate prefill **`2037.76 → 3286.64 tok/s`**), **`P16384` `1.6925×` (`3,473.05 tok/s`)**, **`100%` bit-exact across all 4 arms × 3 lengths × 4 slots × 17 tokens** *(cleanly completes the previously aborted W36 Balanced gate)*.
3. **Live `#677` Cancel & Recycled-Slot Isolation (`wide_cone=1`, `0` worker resets):** **`2/2 PASS`** (`balanced` and `lossless`) — abandoning two wide causal-cone slots mid-`WC` (`Slot 0` at `pos=1536`, `Slot 2` at `pos=1024`) while a live survivor (`Slot 1`) continues and immediately recycling both canceled slots at `pos0=0` (`2048`-tok long + `64`-tok short) yields **bit-exact golden output on all three slots with `0` worker resets and `0` state leakage**.

## 2. Phase 1 — Lossless 4-Slot Cold `WC` ABBA (`wc0_a1 → wc1_b1 → wc1_b2 → wc0_a2`)

- Overall: `WIDE_CONE=0` **`298.0352s`** (`384.38 tok/s`) → `WIDE_CONE=1` **`183.0846s`** (`625.72 tok/s`) = **`1.6279×` (`+62.79%`)**
- `@@CAP wide_cone` verified (`0/1/1/0`): **`True`** · 6-field `WC` with `future_tokens` on `wc1` arms: **`True`** · Strict `0-ULP` all arms vs `wc0_a1`: **`True`**
- VRAM high-water: **`158.81 GiB`** · min rank free: **`5.090 GiB`**

| Label (`P`) | `wc0` wall s (mean, `a1/a2`) | `wc1` wall s (mean, `b1/b2`) | Speedup (`wc0/wc1`) | Agg `WC` tok/s | Finish (`s0..s3`) | Continuation SHA-256 prefix (`s0..s3`) |
|---|---:|---:|---:|---:|---|---|
| `P4096` (`4096`) | 42.145 (42.105/42.184) | 30.248 (30.344/30.151) | **1.3933×** (+39.33%) | 388.76 → **541.66** | length/length/eos/eos | `70a7c3ae`, `0c037d32`, `932a9f6d`, `99710201` |
| `P8192` (`8192`) | 84.133 (84.272/83.994) | 52.691 (52.770/52.612) | **1.5967×** (+59.67%) | 389.48 → **621.89** | length/length/length/length | `0c35455b`, `18ccf4fd`, `ce1e6e21`, `34eb5594` |
| `P16384` (`16352`) | 171.758 (171.878/171.637) | 100.146 (100.150/100.143) | **1.7151×** (+71.51%) | 380.82 → **653.13** | length/length/length/length | `7defa21b`, `6d379ac5`, `6d379ac5`, `a9b2e037` |

### Per-Slot Cumulative `WC` Engine Time (ms, `wc0_a1` vs `wc1_b1`)
| Label | `wc0_a1` (`s0, s1, s2, s3` ms) | `wc1_b1` (`s0, s1, s2, s3` ms) |
|---|---|---|
| `P4096` | 10987, 10372, 10349, 10393 | 8269, 7345, 7354, 7372 |
| `P8192` | 21005, 21096, 21128, 21035 | 13195, 13169, 13191, 13197 |
| `P16384` | 42964, 43000, 42898, 42991 | 24996, 25000, 25024, 25097 |

## 3. Phase 2 — Balanced 4-Slot Cold `WC` ABBA (`wc0_a1 → wc1_b1 → wc1_b2 → wc0_a2`)

- Overall: `WIDE_CONE=0` **`56.2186s`** (`2037.76 tok/s`) → `WIDE_CONE=1` **`34.8563s`** (`3286.64 tok/s`) = **`1.6129×` (`+61.29%`)**
- `@@CAP wide_cone` verified (`0/1/1/0`): **`True`** · 6-field `WC` with `future_tokens` on `wc1` arms: **`True`** · Bit-exact all arms vs `wc0_a1`: **`True`**
- VRAM high-water: **`159.03 GiB`** · min rank free: **`4.978 GiB`**

| Label (`P`) | `wc0` wall s (mean, `a1/a2`) | `wc1` wall s (mean, `b1/b2`) | Speedup (`wc0/wc1`) | Agg `WC` tok/s | Finish (`s0..s3`) | Continuation SHA-256 prefix (`s0..s3`) |
|---|---:|---:|---:|---:|---|---|
| `P4096` (`4096`) | 8.626 (8.783/8.470) | 6.187 (6.261/6.113) | **1.3942×** (+39.42%) | 1899.30 → **2648.09** | length/length/length/eos | `7defa21b`, `0c037d32`, `488e8656`, `50095e94` |
| `P8192` (`8192`) | 15.717 (15.778/15.656) | 9.836 (9.857/9.815) | **1.5979×** (+59.79%) | 2084.87 → **3331.37** | length/length/length/length | `0c35455b`, `18ccf4fd`, `ce1e6e21`, `3387b0d8` |
| `P16384` (`16352`) | 31.875 (31.666/32.085) | 18.833 (18.570/19.096) | **1.6925×** (+69.25%) | 2052.00 → **3473.05** | length/length/length/length | `7defa21b`, `6d379ac5`, `6d379ac5`, `6d379ac5` |

### Per-Slot Cumulative `WC` Engine Time (ms, `wc0_a1` vs `wc1_b1`)
| Label | `wc0_a1` (`s0, s1, s2, s3` ms) | `wc1_b1` (`s0, s1, s2, s3` ms) |
|---|---|---|
| `P4096` | 2897, 1953, 1966, 1962 | 2088, 1374, 1393, 1402 |
| `P8192` | 3943, 3934, 3941, 3952 | 2461, 2471, 2461, 2448 |
| `P16384` | 7870, 7892, 7915, 7939 | 4629, 4644, 4645, 4639 |

## 4. Phase 3 — Live `#677` Cancel & Recycled-Slot Isolation (`wide_cone=1`, `0` Worker Resets)

Scenario (single live `b70_engine` per mode, zero `R` resets during the scenario): interleave `512`-tok 6-field `WC` chunks on `Slot 0` (`4096`-tok victim abandoned at `pos=1536`, `future_tokens=2560`), `Slot 1` (`2048`-tok live survivor), and `Slot 2` (`4096`-tok victim abandoned at `pos=1024`, `future_tokens=3072`). Finish `Slot 1` + decode `8` `WN 1` steps, immediately recycle `Slot 0` (`pos0=0`, `2048`-tok prompt) and `Slot 2` (`pos0=0`, `64`-tok prompt), then run `8` joint `WN 3` steps and `8` joint `WN 2` steps (`17` total continuation tokens per slot).

| Mode | Result | Worker Resets | Survivor Exact (`Slot 1`) | Recycled Long Exact (`Slot 0`) | Recycled Short Exact (`Slot 2`) | SHA-256 prefixes (`surv / long / short`) |
|---|---:|---:|---:|---:|---:|---|
| `balanced` | **`PASS`** | `0` | `True` | `True` | `True` | `90351900` / `1eb8c439` / `7a4b476b` |
| `lossless` | **`PASS`** | `0` | `True` | `True` | `True` | `90351900` / `646b5dac` / `1b9e291f` |

## 5. Artifact Digests, Host Memory & Fail-Closed Fault Accounting

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `b70_engine` (pinned, full) | — | `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` |
| `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` *(prefix 1 MiB)* | `5782365` | `9200f0abe68dcf16222842c00d8a2b663f523801eb27f3abf2a2cb051212788d` |
| `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` *(prefix 1 MiB)* | `202758032592` | `f6f573a53d29344808e226f89ed14dcca3fc1f7bd34f3b74fe4255ab63c0fd9b` |

### Per-Load VRAM, Host `MemAvailable` & Warnings (`10/10` Loads)
| Load | `WIDE_CONE` | VRAM Loaded (GiB) | Min Rank Free (GiB) | `MemAvail` Before (MiB) | `MemAvail` Min (MiB) | `WARN` | Stderr Faults |
|---|---|---:|---:|---:|---:|---:|---:|
| `lossless/wc0_a1` | `0` (`@@CAP=0`) | 158.81 | 5.090 | 7198.1 | 580.2 | 0 | 0 |
| `lossless/wc1_b1` | `1` (`@@CAP=1`) | 158.81 | 5.090 | 3943.5 | 581.8 | 0 | 0 |
| `lossless/wc1_b2` | `1` (`@@CAP=1`) | 158.81 | 5.090 | 4778.9 | 754.0 | 0 | 0 |
| `lossless/wc0_a2` | `0` (`@@CAP=0`) | 158.81 | 5.090 | 5166.7 | 829.3 | 0 | 0 |
| `balanced/wc0_a1` | `0` (`@@CAP=0`) | 159.03 | 4.978 | 3592.7 | 436.9 | 0 | 0 |
| `balanced/wc1_b1` | `1` (`@@CAP=1`) | 159.03 | 4.978 | 5205.1 | 1159.6 | 0 | 0 |
| `balanced/wc1_b2` | `1` (`@@CAP=1`) | 159.03 | 4.978 | 6223.8 | 788.0 | 0 | 0 |
| `balanced/wc0_a2` | `0` (`@@CAP=0`) | 159.03 | 4.978 | 5668.4 | 1013.7 | 0 | 0 |
| `cancel_recycle/balanced` | `1` | 159.03 | 4.978 | 6003.9 | 697.6 | 0 | 0 |
| `cancel_recycle/lossless` | `1` | 158.81 | 5.090 | 5734.3 | 1400.0 | 0 | 0 |

### Fault Gate & Hygiene
- **`journal_ok`:** `True`
- **`journal_fault_count`:** `0`
- **`stderr_fault_count`:** `0`
- **`total_new_gpu_faults`:** **`0`**
- **`dmesg_fault_delta`:** `null` *(`dmesg: read kernel buffer failed: Operation not permitted`)*
- **JSON strictness:** `allow_nan=False` verified.
- **Local path scan:** zero local user or mount path prefixes in either receipt file.
