# Wave-LFM1 (`lfm3_tu.o`) Q8_0_P MoE / Embed Benchmark & Test Report

- Generated: `2026-12-30T07:35:47.025385+00:00`
- Status: **PASS** · Overall pass: `True`
- GPU journal faults: **`TOTAL_NEW_GPU_FAULTS=0`** (fail-closed `journalctl -k -b --no-pager` before & after every run)
- Binary: `$HOME/b70-optimization-lab/arcane/build/b70_engine` · Card: `0` · Git: `a30a77a4b5c4`
- 24B model: `/mnt/raid-models/models/nvme-offload-20261108/lfm25-24b-a2b-q8-gguf/LFM2.5-24B-A2B-Q8_0.gguf`
- 24B model SHA-256 (`model_24b_sha256`): `f09bf094a8a138c5b645598ca1abb6696a0fde26662d7af649b0713fdef330b6` (supplied via `--model-sha256`; not re-hashed by harness)
- 2.6B model: `/mnt/raid-models/models/nvme-offload-20261108/lfm2.5-2.6b-q8/LFM2.5-2.6B-Q8_0.gguf`
- `dpas_requested`: `0` (Lossless always forces `B70_LFM3_Q8P_MOE_DPAS=0` / `dpas=off`)
- Sections run: `abba_lossless, abba_balanced, coherence, lossless_chat, prof`
- **Performance note (`abba_balanced`):** candidate prefill is **`0.2472x` (`4.05x` slower)** than raw `B70_MOE_XMX=1`, decode `1.0779x` (+7.79%).

## 1. `abba_lossless` — Token SHA-256 Parity ABBA (strict `oracle_strict_xmx0`)

Strict oracle `oracle_strict_xmx0` (`B70_MOE_XMX=0` vs `1` on flag 0 vs 1) is kept unmodified; see `abba_balanced` below for the matched-XMX (`B70_MOE_XMX=1` vs `1`) layout comparison.

### LFM2.5-24B-A2B `--mode lossless --kv f16`

- Mode `lossless`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA order `[0, 1, 1, 0]` · pass=`True`
- `dpas_requested`: `0` · arm labels: flag0=`oracle_strict_xmx0`, flag1=`planar_q8p_dpas0_xmx1`
- Attribution note: Lossless flag=0 is oracle_strict_xmx0 (B70_MOE_XMX=0, raw MoE, dpas=0, emb=0); flag=1 uses B70_MOE_XMX=1 planar weights. The Lossless 1/0 speed ratio mixes MoE XMX arithmetic (B70_MOE_XMX=0 vs 1) with planar weight layout and must NEVER be attributed to planar layout alone. The matched-XMX weight-layout comparison is abba_balanced (B70_MOE_XMX=1 vs 1 on both arms).
- `TOKENS` token_sha_equal (token-ID SHA-256 equality, not floating-point 0-ULP): **`True`** · full `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671`

| Flag | Arm label | Fresh procs | Prefill tok/s (mean) | Decode tok/s (mean) | Prefill samples | Decode samples |
|---|---|---:|---:|---:|---|---|
| 0 (baseline) | `oracle_strict_xmx0` | 2 | 282.85 | 118.39 | [283.4, 282.3] | [118.26, 118.52] |
| 1 (candidate) | `planar_q8p_dpas0_xmx1` | 2 | 700.70 | 128.47 | [701.2, 700.2] | [128.49, 128.46] |
| **Ratio (1 / 0)** | - | - | **2.4773x** | **1.0852x** | - | - |

| Pos | Flag | `B70_MOE_XMX` | `q8p_moe` | `dpas` | `q8p_emb` | VRAM GiB | P tok | D tok | tokens_count | `tokens_sha256` (full 64-char) | NEW_FAULTS | Banner / RC |
|---:|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---|
| 0 | 0 | 0 | off | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 1 | 1 | 1 | on | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 2 | 1 | 1 | on | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 3 | 0 | 0 | off | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |

## 2. `abba_balanced` — Shipped Balanced Q8_0_P Planar (`dpas=0`) Speed ABBA (`B70_MOE_XMX=1` requested)

### LFM2.5-24B-A2B `--mode balanced --kv f16` (`B70_MOE_XMX=1` requested)

- Mode `balanced`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA order `[0, 1, 1, 0]` · pass=`True`
- `dpas_requested`: `0` · arm labels: flag0=`raw_moe_xmx1_dpas0`, flag1=`planar_q8p_xmx1_dpas0`
- Attribution note: Both Balanced arms request B70_MOE_XMX=1; however, raw MoE (flag=0) can dispatch XMX matrix kernels while shipped planar Q8_0_P at --dpas 0 (flag=1, emb=0) forces exact non-DPAS arithmetic (--dpas 1 is the historical DPAS-on arm). Thus --dpas 0 measures the shipped Balanced implementation change (planar layout + DPAS-off kernel arithmetic vs raw B70_MOE_XMX=1), not pure weight-layout isolation.
- `TOKENS` token_sha_equal (token-ID SHA-256 equality, not floating-point 0-ULP): **`True`** · full `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671`

| Flag | Arm label | Fresh procs | Prefill tok/s (mean) | Decode tok/s (mean) | Prefill samples | Decode samples |
|---|---|---:|---:|---:|---|---|
| 0 (baseline) | `raw_moe_xmx1_dpas0` | 2 | 2939.15 | 121.41 | [2912.3, 2966.0] | [121.38, 121.43] |
| 1 (candidate) | `planar_q8p_xmx1_dpas0` | 2 | 726.65 | 130.86 | [726.7, 726.6] | [130.87, 130.85] |
| **Ratio (1 / 0)** | - | - | **0.2472x** (4.05x slower) | **1.0779x** | - | - |

| Pos | Flag | `B70_MOE_XMX` | `q8p_moe` | `dpas` | `q8p_emb` | VRAM GiB | P tok | D tok | tokens_count | `tokens_sha256` (full 64-char) | NEW_FAULTS | Banner / RC |
|---:|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---|
| 0 | 0 | 1 | off | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 1 | 1 | 1 | on | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 2 | 1 | 1 | on | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 3 | 0 | 1 | off | off | off | 23.80 | 2048 | 64 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |

## 3. `coherence` — Balanced Mode Prose & Code (`--chat`, `dpas_requested=0`)

Section pass: **`True`**
- Caveat: Heuristic coherence checks non-degenerate matching output and does not verify final task completion when short `--gen` budgets truncate during reasoning preamble.
- Preamble note: All --chat generations at --gen 96/64 truncated during reasoning preamble ('We need to produce...'); checks establish non-degenerate identical token streams rather than task completion.

### Case `prose` (`--mode balanced --kv f16`, `--chat`)

Prompt: > Public libraries have changed repeatedly as new technologies reshaped how people read, learn, and share information. In three or four clear paragraphs, explain how libraries adapted to printed books, radio and television, and the internet, and describe what those lessons suggest for libraries in the age of artificial intelligence. Use concrete examples and plain language.

- Text similarity (SequenceMatcher ratio): `1.0` · exact `TOKENS` match: `True`

#### `flag=0` — coherent=`True` (ok), `q8p_moe=off dpas=off q8p_emb=off`, NEW_FAULTS=0

- tokens_count=`96` · `tokens_sha256`: `c97df5e3a24a2c4f2a8f0a47a89c6238b9157eccb3adaec35757f8f479eeeed0`

```text
We need to produce a response: "Public libraries have changed repeatedly as new technologies reshaped how people read, learn, and share information. In three or four clear paragraphs, explain how libraries adapted to printed books, radio and television, and the internet, and describe what those lessons suggest for libraries in the age of artificial intelligence. Use concrete examples and plain language."

We need to produce 3-4 paragraphs. Each paragraph should be clear. The first paragraph: adaptation
```

#### `flag=1` — coherent=`True` (ok), `q8p_moe=on dpas=off q8p_emb=off`, NEW_FAULTS=0

- tokens_count=`96` · `tokens_sha256`: `c97df5e3a24a2c4f2a8f0a47a89c6238b9157eccb3adaec35757f8f479eeeed0`

```text
We need to produce a response: "Public libraries have changed repeatedly as new technologies reshaped how people read, learn, and share information. In three or four clear paragraphs, explain how libraries adapted to printed books, radio and television, and the internet, and describe what those lessons suggest for libraries in the age of artificial intelligence. Use concrete examples and plain language."

We need to produce 3-4 paragraphs. Each paragraph should be clear. The first paragraph: adaptation
```

### Case `code` (`--mode balanced --kv f16`, `--chat`)

Prompt: > Write a Python function merge_intervals(intervals) that merges overlapping closed intervals, handles an empty input, rejects non-finite bounds with ValueError, and returns a new list sorted by start value. Explain the time complexity briefly and give three assert-based examples including touching endpoints.

- Text similarity (SequenceMatcher ratio): `1.0` · exact `TOKENS` match: `True`

#### `flag=0` — coherent=`True` (ok), `q8p_moe=off dpas=off q8p_emb=off`, NEW_FAULTS=0

- tokens_count=`96` · `tokens_sha256`: `11cb878b0718b2d32df1751bb1159783ccb26b80838f7c83934fbaeb5f2a8f38`

```text
We need to produce a Python function merge_intervals(intervals) that merges overlapping closed intervals. Requirements:

- Input: intervals: list of intervals, each interval is a tuple/list of two numbers (start, end). Possibly unsorted.
- Output: new list sorted by start value, containing merged intervals.
- Handle empty input: return empty list.
- Reject non-finite bounds with ValueError: i.e., if any bound is not a
```

#### `flag=1` — coherent=`True` (ok), `q8p_moe=on dpas=off q8p_emb=off`, NEW_FAULTS=0

- tokens_count=`96` · `tokens_sha256`: `11cb878b0718b2d32df1751bb1159783ccb26b80838f7c83934fbaeb5f2a8f38`

```text
We need to produce a Python function merge_intervals(intervals) that merges overlapping closed intervals. Requirements:

- Input: intervals: list of intervals, each interval is a tuple/list of two numbers (start, end). Possibly unsorted.
- Output: new list sorted by start value, containing merged intervals.
- Handle empty input: return empty list.
- Reject non-finite bounds with ValueError: i.e., if any bound is not a
```

## 4. `lossless_chat` — Lossless Chat-Templated Exact Token-ID Parity (`--chat`)

Section pass: **`True`** · mode=`lossless` · gen=`64`

- Attribution: Lossless flag=0 is oracle_strict_xmx0 (B70_MOE_XMX=0, raw MoE, dpas=0, emb=0); flag=1 uses B70_MOE_XMX=1 planar weights. The Lossless 1/0 speed ratio mixes MoE XMX arithmetic (B70_MOE_XMX=0 vs 1) with planar weight layout and must NEVER be attributed to planar layout alone. The matched-XMX weight-layout comparison is abba_balanced (B70_MOE_XMX=1 vs 1 on both arms).
- Caveat: Exact generated token-ID parity checks identical token streams and does not verify final task completion when short `--gen` budgets truncate during reasoning preamble.
- Preamble note: All --chat generations at --gen 96/64 truncated during reasoning preamble ('We need to produce...'); checks establish non-degenerate identical token streams rather than task completion.

### Case `prose` — `exact_ids_match` = **`True`** · pass=`True`

- `flag=0` (`oracle_strict_xmx0`): tokens_count=`64`, prefill_n=`76`, decode_n=`64`, `tokens_sha256`=`3f218bb201c124d1c2b3d63d891a2bb0b22adc499af745612c49a51121cdc413`
- `flag=1` (`planar_q8p_dpas0_xmx1`): tokens_count=`64`, prefill_n=`76`, decode_n=`64`, `tokens_sha256`=`3f218bb201c124d1c2b3d63d891a2bb0b22adc499af745612c49a51121cdc413`

### Case `code` — `exact_ids_match` = **`True`** · pass=`True`

- `flag=0` (`oracle_strict_xmx0`): tokens_count=`64`, prefill_n=`69`, decode_n=`64`, `tokens_sha256`=`8fb6093b5f715eb6775fc469261ea996f3a40de460dcb69be9bd9acd7b29c16e`
- `flag=1` (`planar_q8p_dpas0_xmx1`): tokens_count=`64`, prefill_n=`69`, decode_n=`64`, `tokens_sha256`=`8fb6093b5f715eb6775fc469261ea996f3a40de460dcb69be9bd9acd7b29c16e`

## 5. `prof` — `B70_PROF=1` Top `lfm3_prefill` / `lfm3_decode` Buckets

Section pass: **`True`** (top N = `25`, `dpas_requested`=`0`)

> Note: `B70_PROF=1` Amdahl attention bounds are computed from instrumented time and differ from uninstrumented decode wall time. Use uninstrumented ABBA wall-time A/B results for end-to-end claims.


### `flag=1` (`--mode balanced --kv f16`, NEW_FAULTS=0, banner `q8p_moe=on dpas=off q8p_emb=off`)

- `parity_vs_control`: **`True`** — P n=`2048`/`2048`, D n=`64`/`64`, tokens_count=`64`/`64`, control checked=`True`
  - Profile `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671`
  - Control `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671`

#### `lfm3_prefill` — blocks=1, steps=8, wall=354.447 ms/step, gpu_busy=347.524 ms/step, buckets_total=8

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch | GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `moe_ffn` | 323.620 | 1.2641 | 91.30% | 38.0 | 8516.32 | 0.0 |
| `shortconv` | 13.407 | 0.0524 | 3.78% | 30.0 | 446.91 | 0.0 |
| `attention` | 4.221 | 0.0165 | 1.19% | 10.0 | 422.05 | 0.0 |
| `dense_ffn` | 2.984 | 0.0117 | 0.84% | 2.0 | 1491.80 | 0.0 |
| `moe_router` | 2.444 | 0.0095 | 0.69% | 38.0 | 64.33 | 0.0 |
| `moe_residual` | 0.552 | 0.0022 | 0.16% | 38.0 | 14.53 | 0.0 |
| `embed` | 0.234 | 0.0009 | 0.07% | 1.0 | 234.25 | 0.0 |
| `lm_head` | 0.062 | 0.0002 | 0.02% | 0.1 | 494.90 | 0.0 |

#### `lfm3_decode` — blocks=1, steps=63, wall=18.694 ms/step, gpu_busy=16.041 ms/step, buckets_total=8

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch | GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `shortconv` | 4.565 | 4.5650 | 24.42% | 30.0 | 152.18 | 0.0 |
| `moe_ffn` | 3.649 | 3.6490 | 19.52% | 38.0 | 96.03 | 0.0 |
| `moe_router` | 3.184 | 3.1840 | 17.03% | 38.0 | 83.80 | 0.0 |
| `attention` | 2.693 | 2.6930 | 14.41% | 10.0 | 269.34 | 0.0 |
| `moe_residual` | 0.964 | 0.9640 | 5.16% | 38.0 | 25.37 | 0.0 |
| `lm_head` | 0.518 | 0.5180 | 2.77% | 1.0 | 517.66 | 0.0 |
| `dense_ffn` | 0.390 | 0.3900 | 2.09% | 2.0 | 194.90 | 0.0 |
| `embed` | 0.077 | 0.0770 | 0.41% | 1.0 | 77.08 | 0.0 |

