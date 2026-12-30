# LFM2.5-24B Q8P-MoE DPAS Prefill Fix — Live ABBA Benchmark Receipt

- Status: **`PASS`** · `overall_ok`: **`True`**
- GPU kernel-journal audit: **`TOTAL_NEW_GPU_FAULTS=0`** (`journalctl -k -b --no-pager` checked fail-closed before & after every run across two separate invocations; see `Merge note` below)
- **Merge note:** Merged 5 passed sections from part 1 (before render_md pct_wall->pct_wall_mean key fix) with sanity_26b part 2; same binary 8c617b8bf429471ab3836516c42ea202416563f0881a251dce929358b4104d80 and Card 0.
- Generated UTC: `2026-12-30T13:22:18.841524+00:00` · Git: `1d416d467768`
- Binary: `arcane/build/b70_engine` · SHA-256: `8c617b8bf429471ab3836516c42ea202416563f0881a251dce929358b4104d80`
- Card: `0` · `ONEAPI_DEVICE_SELECTOR=level_zero:0` · ctx `8192` · KV `f16` (full 16-bit) · gen `64`
- 24B prompt: exact `2048` tokens from `results/lfm25-715-shipped-planar-steve-b70s.json` (`sections.abba_balanced.runs[0].cmd` after `--tokens`); CSV SHA-256 `1573f79794779a3dbc53b0a11edac55ebcdb43b222907ace40e2ec01471aefce`
- Clean child-env policy: all 15 benchmark env keys stripped from `os.environ` before per-arm env; `B70_LFM3_ATTN_HD64=B70_LFM3_ATTN_HD64_FA2=B70_GQA_SPLITK=B70_FA_XMX=1` pinned; default arm leaves `B70_LFM3_Q8P_MOE` and `B70_LFM3_Q8P_MOE_DPAS` **UNSET**.
- Sections run: `bal_vs_raw, bal_vs_rollback, lossless_parity, coherence, prof, sanity_26b` · full suite: `True`

## Comparison vs pre-fix `ede9cfe6ed` (same 2048-token prompt, Balanced `--kv f16`)

| Configuration | Source | Prefill tok/s | Decode tok/s | Prefill vs prior planar dpas=0 |
|---|---|---:|---:|---:|
| Planar Q8P `dpas=0` (pre-fix shipped default) | `ede9cfe6ed` | 726.65 | 130.86 | 1.0000x |
| Raw MoE `B70_MOE_XMX=1` | `ede9cfe6ed` | 2939.15 | 121.41 | 4.0448x |
| raw (arm 0) | `bal_vs_raw` | 2981.10 | 122.33 | 4.1025x (+310.25%) |
| default UNSET (arm 1) | `bal_vs_raw` | 3128.90 | 132.06 | 4.3059x (+330.59%) |
| rollback dpas=0 (arm 0) | `bal_vs_rollback` | 726.45 | 131.65 | 0.9997x (-0.03%) |
| default UNSET dpas=on (arm 1) | `bal_vs_rollback` | 3108.90 | 131.78 | 4.2784x (+327.84%) |

## 1. `bal_vs_raw` — Balanced 24B raw (`Q8P_MOE=0`, `MOE_XMX=1`) vs shipped default (UNSET)

- Mode `balanced`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA `[0, 1, 1, 0]` · **pass=`True`**
- Prompt CSV SHA-256: `1573f79794779a3dbc53b0a11edac55ebcdb43b222907ace40e2ec01471aefce`

| Arm | Label | Runs | Prefill tok/s mean (samples) | Decode tok/s mean (samples) | Token SHA-256 stable |
|---|---|---:|---|---|---|
| flag0 | 0 (`raw`) | 2 | 2981.10 `[2989.6, 2972.6]` | 122.33 `[122.5, 122.15]` | `True` |
| flag1 | 1 (`default`) | 2 | 3128.90 `[3127.6, 3130.2]` | 132.06 `[132.21, 131.91]` | `True` |
| **Ratio (1 / 0)** | - | - | **1.0496x** | **1.0796x** | cross-arm token_sha_equal=`True` |

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `raw` | `0` | `UNSET` | `off/off/off` | 2989.60 | 122.50 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 3127.60 | 132.21 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 3130.20 | 131.91 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 3 | 0 | `raw` | `0` | `UNSET` | `off/off/off` | 2972.60 | 122.15 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |

Token SHA-256 stability/equality: within-arm stable=`True`, cross-arm equal=`True` (`445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671`).

## 2. `bal_vs_rollback` — Balanced 24B rollback (`Q8P_MOE_DPAS=0`) vs default (UNSET, DPAS-on)

- Mode `balanced`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA `[0, 1, 1, 0]` · **pass=`True`**
- Prompt CSV SHA-256: `1573f79794779a3dbc53b0a11edac55ebcdb43b222907ace40e2ec01471aefce`
- Prefill recovery gate: **`True`** — measured `4.2796x`, minimum `2.0x`, reference target ~4x (`4.0448x` raw/planar pre-fix)

| Arm | Label | Runs | Prefill tok/s mean (samples) | Decode tok/s mean (samples) | Token SHA-256 stable |
|---|---|---:|---|---|---|
| flag0 | 0 (`rollback`) | 2 | 726.45 `[726.2, 726.7]` | 131.65 `[131.75, 131.55]` | `True` |
| flag1 | 1 (`default`) | 2 | 3108.90 `[3112.3, 3105.5]` | 131.78 `[131.84, 131.73]` | `True` |
| **Ratio (1 / 0)** | - | - | **4.2796x** | **1.0010x** | cross-arm token_sha_equal=`True` |

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `rollback` | `UNSET` | `0` | `on/off/off` | 726.20 | 131.75 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 3112.30 | 131.84 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 3105.50 | 131.73 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 3 | 0 | `rollback` | `UNSET` | `0` | `on/off/off` | 726.70 | 131.55 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |

## 3. `lossless_parity` — Lossless 24B strict raw oracle (`MOE=0, XMX=0`) vs default (UNSET)

- Mode `lossless`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA `[0, 1, 1, 0]` · **pass=`True`**
- Prompt CSV SHA-256: `1573f79794779a3dbc53b0a11edac55ebcdb43b222907ace40e2ec01471aefce`
- Golden full SHA-256 gate (`445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671`): **`True`**

| Arm | Label | Runs | Prefill tok/s mean (samples) | Decode tok/s mean (samples) | Token SHA-256 stable |
|---|---|---:|---|---|---|
| flag0 | 0 (`strict_raw_oracle`) | 2 | 281.80 `[282.1, 281.5]` | 119.36 `[119.3, 119.43]` | `True` |
| flag1 | 1 (`default`) | 2 | 700.55 `[700.6, 700.5]` | 128.84 `[128.71, 128.98]` | `True` |
| **Ratio (1 / 0)** | - | - | **2.4860x** | **1.0794x** | cross-arm token_sha_equal=`True` |

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `strict_raw_oracle` | `0` | `UNSET` | `off/off/off` | 282.10 | 119.30 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `on/off/off` | 700.60 | 128.71 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `on/off/off` | 700.50 | 128.98 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |
| 3 | 0 | `strict_raw_oracle` | `0` | `UNSET` | `off/off/off` | 281.50 | 119.43 | 64 | `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | 0 | OK |

## 4. `coherence` — Balanced 24B `--chat` non-degeneration smoke check (rollback `dpas=0` vs default UNSET, `gen=96` per run)

Section pass: **`True`** · ABBA `[0, 1, 1, 0]` · each case compares rollback (flag 0) vs default (flag 1). Note: short `--gen` budgets stop during thinking-model preamble and verify non-degeneration only, not task completion.

| Case | Runs per arm | Text similarity (mean / min pair) | `token_sha_equal` | Rollback coherent | Default coherent | Pass |
|---|---:|---|---|---|---|---|
| `prose` | 2 / 2 | 0.4913 / 0.4913 | `False` | `True` | `True` | **`True`** |
| `code` | 2 / 2 | 1.0000 / 1.0000 | `True` | `True` | `True` | **`True`** |

### `prose` runs

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `rollback` | `UNSET` | `0` | `on/off/off` | 390.40 | 145.37 | 96 | `c97df5e3a24a2c4f2a8f0a47a89c6238b9157eccb3adaec35757f8f479eeeed0` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 475.80 | 145.32 | 96 | `559678f6664c695be725ebef01b949c1089c3422212a1fff9207cf42e9129ced` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 472.80 | 145.41 | 96 | `559678f6664c695be725ebef01b949c1089c3422212a1fff9207cf42e9129ced` | 0 | OK |
| 3 | 0 | `rollback` | `UNSET` | `0` | `on/off/off` | 389.10 | 145.17 | 96 | `c97df5e3a24a2c4f2a8f0a47a89c6238b9157eccb3adaec35757f8f479eeeed0` | 0 | OK |
- `coherence_prose_pos0_flag0_rollback` text (`ok`): We need to produce a response: "Public libraries have changed repeatedly as new technologies reshaped how people read, learn, and share information. In three or four clear paragraphs, explain how libraries adapted to printed books, radio and television, and the internet, and describe what those lessons suggest for libr...
- `coherence_prose_pos1_flag1_default` text (`ok`): We need to produce a response: 3-4 clear paragraphs, explaining how libraries adapted to printed books, radio and television, and the internet, with concrete examples and plain language. Then describe what those lessons suggest for libraries in the age of artificial intelligence. So we need to cover adaptation to print...
- `coherence_prose_pos2_flag1_default` text (`ok`): We need to produce a response: 3-4 clear paragraphs, explaining how libraries adapted to printed books, radio and television, and the internet, with concrete examples and plain language. Then describe what those lessons suggest for libraries in the age of artificial intelligence. So we need to cover adaptation to print...
- `coherence_prose_pos3_flag0_rollback` text (`ok`): We need to produce a response: "Public libraries have changed repeatedly as new technologies reshaped how people read, learn, and share information. In three or four clear paragraphs, explain how libraries adapted to printed books, radio and television, and the internet, and describe what those lessons suggest for libr...

### `code` runs

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `rollback` | `UNSET` | `0` | `on/off/off` | 368.90 | 145.28 | 96 | `11cb878b0718b2d32df1751bb1159783ccb26b80838f7c83934fbaeb5f2a8f38` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 429.70 | 145.37 | 96 | `11cb878b0718b2d32df1751bb1159783ccb26b80838f7c83934fbaeb5f2a8f38` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `on/on/off` | 414.80 | 145.33 | 96 | `11cb878b0718b2d32df1751bb1159783ccb26b80838f7c83934fbaeb5f2a8f38` | 0 | OK |
| 3 | 0 | `rollback` | `UNSET` | `0` | `on/off/off` | 370.00 | 145.37 | 96 | `11cb878b0718b2d32df1751bb1159783ccb26b80838f7c83934fbaeb5f2a8f38` | 0 | OK |
- `coherence_code_pos0_flag0_rollback` text (`ok`): We need to produce a Python function merge_intervals(intervals) that merges overlapping closed intervals. Requirements:  - Input: intervals: list of intervals, each interval is a tuple/list of two numbers (start, end). Possibly unsorted. - Output: new list sorted by start value, containing merged intervals. - Handle em...
- `coherence_code_pos1_flag1_default` text (`ok`): We need to produce a Python function merge_intervals(intervals) that merges overlapping closed intervals. Requirements:  - Input: intervals: list of intervals, each interval is a tuple/list of two numbers (start, end). Possibly unsorted. - Output: new list sorted by start value, containing merged intervals. - Handle em...
- `coherence_code_pos2_flag1_default` text (`ok`): We need to produce a Python function merge_intervals(intervals) that merges overlapping closed intervals. Requirements:  - Input: intervals: list of intervals, each interval is a tuple/list of two numbers (start, end). Possibly unsorted. - Output: new list sorted by start value, containing merged intervals. - Handle em...
- `coherence_code_pos3_flag0_rollback` text (`ok`): We need to produce a Python function merge_intervals(intervals) that merges overlapping closed intervals. Requirements:  - Input: intervals: list of intervals, each interval is a tuple/list of two numbers (start, end). Possibly unsorted. - Output: new list sorted by start value, containing merged intervals. - Handle em...

## 5. `prof` — `B70_PROF=1` top `lfm3_prefill` / `lfm3_decode` buckets (`moe_ffn` focus)

Section pass: **`True`** · unprofiled SHA controls: `unprofiled control map supplied` · B70_PROF=1 timings are instrumented; use unprofiled bal_vs_raw / bal_vs_rollback for headline speed.
- `lfm3_prefill` `moe_ffn`: raw `55.2905 ms/step` (61.45% wall) vs default `51.6035 ms/step` (59.62% wall) · raw/default ratio `1.0714x`
- `lfm3_decode` `moe_ffn`: raw `4.2105 ms/step` (22.56% wall) vs default `3.6425 ms/step` (19.65% wall) · raw/default ratio `1.1559x`

#### Pos 0 flag=0 `raw` — banner `off/off/off`, SHA matches unprofiled: **`True`**

- Profile `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · unprofiled control: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · NEW_FAULTS=0

`lfm3_prefill`: steps=8, wall=89.971 ms/step, **moe_ffn=55.29 ms/step (61.45% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `moe_ffn` | 55.290 | 0.2160 | 61.45% | 38.0 | 1455.00 |
| `shortconv` | 12.568 | 0.0491 | 13.97% | 30.0 | 418.95 |
| `lm_head` | 4.447 | 0.0174 | 4.94% | 0.1 | 35578.85 |
| `attention` | 4.443 | 0.0174 | 4.94% | 10.0 | 444.28 |
| `dense_ffn` | 3.050 | 0.0119 | 3.39% | 2.0 | 1524.83 |
| `moe_router` | 2.625 | 0.0103 | 2.92% | 38.0 | 69.09 |
| `moe_residual` | 0.517 | 0.0020 | 0.57% | 38.0 | 13.60 |
| `embed` | 0.218 | 0.0008 | 0.24% | 1.0 | 217.63 |

`lfm3_decode`: steps=63, wall=18.642 ms/step, **moe_ffn=4.21 ms/step (22.58% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `shortconv` | 4.501 | 4.5010 | 24.14% | 30.0 | 150.04 |
| `moe_ffn` | 4.210 | 4.2100 | 22.58% | 38.0 | 110.78 |
| `moe_router` | 3.162 | 3.1620 | 16.96% | 38.0 | 83.22 |
| `attention` | 2.673 | 2.6730 | 14.34% | 10.0 | 267.30 |
| `lm_head` | 0.517 | 0.5170 | 2.77% | 1.0 | 517.37 |
| `moe_residual` | 0.458 | 0.4580 | 2.46% | 38.0 | 12.05 |
| `dense_ffn` | 0.404 | 0.4040 | 2.17% | 2.0 | 202.18 |
| `embed` | 0.077 | 0.0770 | 0.41% | 1.0 | 77.23 |

#### Pos 1 flag=1 `default` — banner `on/on/off`, SHA matches unprofiled: **`True`**

- Profile `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · unprofiled control: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · NEW_FAULTS=0

`lfm3_prefill`: steps=8, wall=86.672 ms/step, **moe_ffn=51.569 ms/step (59.5% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `moe_ffn` | 51.569 | 0.2014 | 59.50% | 38.0 | 1357.07 |
| `shortconv` | 12.742 | 0.0498 | 14.70% | 30.0 | 424.72 |
| `lm_head` | 4.802 | 0.0188 | 5.54% | 0.1 | 38417.19 |
| `attention` | 4.397 | 0.0172 | 5.07% | 10.0 | 439.73 |
| `dense_ffn` | 2.991 | 0.0117 | 3.45% | 2.0 | 1495.34 |
| `moe_router` | 2.535 | 0.0099 | 2.92% | 38.0 | 66.72 |
| `moe_residual` | 0.516 | 0.0020 | 0.60% | 38.0 | 13.58 |
| `embed` | 0.218 | 0.0008 | 0.25% | 1.0 | 218.32 |

`lfm3_decode`: steps=63, wall=18.574 ms/step, **moe_ffn=3.645 ms/step (19.62% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `shortconv` | 4.529 | 4.5290 | 24.38% | 30.0 | 150.98 |
| `moe_ffn` | 3.645 | 3.6450 | 19.62% | 38.0 | 95.92 |
| `moe_router` | 3.169 | 3.1690 | 17.06% | 38.0 | 83.38 |
| `attention` | 2.654 | 2.6540 | 14.29% | 10.0 | 265.43 |
| `moe_residual` | 0.946 | 0.9460 | 5.09% | 38.0 | 24.89 |
| `lm_head` | 0.517 | 0.5170 | 2.78% | 1.0 | 517.28 |
| `dense_ffn` | 0.390 | 0.3900 | 2.10% | 2.0 | 194.78 |
| `embed` | 0.077 | 0.0770 | 0.41% | 1.0 | 77.42 |

#### Pos 2 flag=1 `default` — banner `on/on/off`, SHA matches unprofiled: **`True`**

- Profile `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · unprofiled control: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · NEW_FAULTS=0

`lfm3_prefill`: steps=8, wall=86.428 ms/step, **moe_ffn=51.638 ms/step (59.75% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `moe_ffn` | 51.638 | 0.2017 | 59.75% | 38.0 | 1358.90 |
| `shortconv` | 12.711 | 0.0496 | 14.71% | 30.0 | 423.69 |
| `lm_head` | 4.604 | 0.0180 | 5.33% | 0.1 | 36829.27 |
| `attention` | 4.392 | 0.0172 | 5.08% | 10.0 | 439.20 |
| `dense_ffn` | 3.003 | 0.0117 | 3.47% | 2.0 | 1501.69 |
| `moe_router` | 2.526 | 0.0099 | 2.92% | 38.0 | 66.47 |
| `moe_residual` | 0.515 | 0.0020 | 0.60% | 38.0 | 13.56 |
| `embed` | 0.211 | 0.0008 | 0.24% | 1.0 | 211.47 |

`lfm3_decode`: steps=63, wall=18.495 ms/step, **moe_ffn=3.64 ms/step (19.68% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `shortconv` | 4.480 | 4.4800 | 24.22% | 30.0 | 149.35 |
| `moe_ffn` | 3.640 | 3.6400 | 19.68% | 38.0 | 95.79 |
| `moe_router` | 3.148 | 3.1480 | 17.02% | 38.0 | 82.84 |
| `attention` | 2.650 | 2.6500 | 14.33% | 10.0 | 265.00 |
| `moe_residual` | 0.949 | 0.9490 | 5.13% | 38.0 | 24.98 |
| `lm_head` | 0.517 | 0.5170 | 2.80% | 1.0 | 517.12 |
| `dense_ffn` | 0.389 | 0.3890 | 2.10% | 2.0 | 194.75 |
| `embed` | 0.077 | 0.0770 | 0.42% | 1.0 | 77.19 |

#### Pos 3 flag=0 `raw` — banner `off/off/off`, SHA matches unprofiled: **`True`**

- Profile `tokens_sha256`: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · unprofiled control: `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` · NEW_FAULTS=0

`lfm3_prefill`: steps=8, wall=89.986 ms/step, **moe_ffn=55.291 ms/step (61.44% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `moe_ffn` | 55.291 | 0.2160 | 61.44% | 38.0 | 1455.02 |
| `shortconv` | 12.534 | 0.0490 | 13.93% | 30.0 | 417.80 |
| `lm_head` | 4.485 | 0.0175 | 4.98% | 0.1 | 35876.56 |
| `attention` | 4.452 | 0.0174 | 4.95% | 10.0 | 445.22 |
| `dense_ffn` | 3.040 | 0.0119 | 3.38% | 2.0 | 1520.08 |
| `moe_router` | 2.647 | 0.0103 | 2.94% | 38.0 | 69.65 |
| `moe_residual` | 0.520 | 0.0020 | 0.58% | 38.0 | 13.68 |
| `embed` | 0.218 | 0.0008 | 0.24% | 1.0 | 218.42 |

`lfm3_decode`: steps=63, wall=18.681 ms/step, **moe_ffn=4.211 ms/step (22.54% wall)**

| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |
|---|---:|---:|---:|---:|---:|
| `shortconv` | 4.569 | 4.5690 | 24.46% | 30.0 | 152.29 |
| `moe_ffn` | 4.211 | 4.2110 | 22.54% | 38.0 | 110.82 |
| `moe_router` | 3.153 | 3.1530 | 16.88% | 38.0 | 82.97 |
| `attention` | 2.672 | 2.6720 | 14.30% | 10.0 | 267.22 |
| `lm_head` | 0.517 | 0.5170 | 2.77% | 1.0 | 517.45 |
| `moe_residual` | 0.439 | 0.4390 | 2.35% | 38.0 | 11.55 |
| `dense_ffn` | 0.404 | 0.4040 | 2.16% | 2.0 | 202.08 |
| `embed` | 0.077 | 0.0770 | 0.41% | 1.0 | 76.75 |

## 6. `sanity_26b` — `LFM2.5-2.6B-Q8_0` Lossless & Balanced default (UNSET)

- Section pass: **`True`** · golden SHA-256 prefix `c476d95570196636` · prompt `2048` tok

## `sanity_26b` `lossless` (dense banners all `off`)

- Mode `lossless`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA `[0, 1, 1, 0]` · **pass=`True`**
- Prompt CSV SHA-256: `1573f79794779a3dbc53b0a11edac55ebcdb43b222907ace40e2ec01471aefce`

| Arm | Label | Runs | Prefill tok/s mean (samples) | Decode tok/s mean (samples) | Token SHA-256 stable |
|---|---|---:|---|---|---|
| flag0 | 0 (`default`) | 2 | 3457.00 `[3457.6, 3456.4]` | 130.41 `[130.38, 130.45]` | `True` |
| flag1 | 1 (`default`) | 2 | 3454.10 `[3452.1, 3456.1]` | 130.31 `[130.13, 130.48]` | `True` |
| **Ratio (1 / 0)** | - | - | **0.9992x** | **0.9992x** | cross-arm token_sha_equal=`True` |

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3457.60 | 130.38 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3452.10 | 130.13 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3456.10 | 130.48 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |
| 3 | 0 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3456.40 | 130.45 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |

## `sanity_26b` `balanced` (dense banners all `off`)

- Mode `balanced`, KV `f16`, ctx `8192`, prompt `2048` tok, gen `64` · ABBA `[0, 1, 1, 0]` · **pass=`True`**
- Prompt CSV SHA-256: `1573f79794779a3dbc53b0a11edac55ebcdb43b222907ace40e2ec01471aefce`

| Arm | Label | Runs | Prefill tok/s mean (samples) | Decode tok/s mean (samples) | Token SHA-256 stable |
|---|---|---:|---|---|---|
| flag0 | 0 (`default`) | 2 | 3908.70 `[3912.8, 3904.6]` | 132.43 `[132.53, 132.33]` | `True` |
| flag1 | 1 (`default`) | 2 | 3903.10 `[3914.8, 3891.4]` | 132.46 `[132.42, 132.5]` | `True` |
| **Ratio (1 / 0)** | - | - | **0.9986x** | **1.0002x** | cross-arm token_sha_equal=`True` |

| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|
| 0 | 0 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3912.80 | 132.53 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |
| 1 | 1 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3914.80 | 132.42 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |
| 2 | 1 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3891.40 | 132.50 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |
| 3 | 0 | `default` | `UNSET` | `UNSET` | `off/off/off` | 3904.60 | 132.33 | 64 | `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` | 0 | OK |

