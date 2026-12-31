# `Inkling-2-Mini-UD-IQ4_XS` `1×` & `6× TP1` Wide Burst + Chaos — **`2,601.43 tok/s`** (`steve-TURIND8-2L2T`)

- **Wave:** `b70-inkling-or-gemma4-6x-tp1-burst-turind8`
- **HEAD commit:** `66fd14a014a635df24fe1e3b256a05d79f851ab6`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Model:** `Inkling-2-Mini-UD-IQ4_XS` (`1×`: auto `dflash2-Inkling-2-Mini-Q8_0 spec=7`; `6×`: `--profile concurrent`, `kv=q8_0`, NVFP4 FP16 DPAS, `B70_HOST_CACHE_MB=256`).
- **Totals:** **`193/193` (`100.00%`) HTTP `200`**, **`6/6` TCP-RST aborts isolated**, **`0`** errors, **`0`** resets, **`final_in_flight=0`**, **`0.000 GiB` chaos VRAM drift**, **`0`** orphans, **`journal_fault_delta=0`**.

## `1× B70` (Card 4) Anchor (`--slots 1 --ctx 32768`, auto `DFlash-2 Q8_0 spec=7`)

| Prompt Tok | `ct` | TTFT (`ms`) | **Decode (`t/s`)** | Finish | Load / VRAM / `SIGTERM` |
|---:|---:|---:|---:|---|---|
| `6,573` | `1,024` | `5,313.18` | **`173.06`** | `length` (`<think>` @ `1024`) | `66.16 s` / `20.023 GiB` / `0.714 s` |

## `6× TP1` Wide-Batch Concurrent Bursts & Chaos (`cards 0..5`, `--profile concurrent --ctx 8192`, `max_tokens=512`)

| Arm (`slots`) | Phase | Normal HTTP `200` (`stop`) | RST | Wall (`s`) | Total `ct` | **Agg Decode** | User Decode `p50` | TTFT `p50` / `p95` | Dispatch (`reps`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `6x_tp1_s8_chaos` (`48`) | `burst48_clean` | `48/48` (`1`) | `0/0` | `13.64` | `24,526` | **`1,797.75 t/s`** | `40.51 t/s` | `882.1` / `1105.2 ms` | `[8, 8, 8, 8, 8, 8]` |
| `6x_tp1_s8_chaos` (`48`) | `burst48_rst` | `42/42` (`3`) | `6/6` | `12.93` | `21,320` | **`1,648.40 t/s`** | `43.28 t/s` | `633.7` / `885.1 ms` | `[8, 8, 8, 8, 8, 8]` |
| `6x_tp1_s8_chaos` (`48`) | `post_chaos_6req` | `6/6` (`0`) | `0/0` | `6.99` | `3,072` | **`439.45 t/s`** | `97.38 t/s` | `120.9` / `223.1 ms` | `[0, 1, 2, 1, 1, 1]` |
| `6x_tp1_s16_clean` (`96`) | `burst96_clean` | `96/96` (`9`) | `0/0` | `18.74` | `48,751` | **`2,601.43 t/s`** | `30.16 t/s` | `1388.5` / `2153.7 ms` | `[16, 16, 16, 16, 16, 16]` |

## v2.11 `6× B70` Cluster Leaderboard (`steve-TURIND8-2L2T`)

| Rank | Model | Mode | Peak Aggregate Decode |
|---:|---|---|---:|
| 1 | `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` | `6× TP1 --slots 8` (`96` reqs) | **`4,257.49 t/s`** (`4,170.06` clean) |
| 2 | **`Inkling-2-Mini-UD-IQ4_XS`** | `6× TP1 --slots 16` (`96` slots) | **`2,601.43 t/s`** (`1,797.75` @ `48` slots) |
| 3 | `LFM2.5-24B-A2B-Q8_0` | `6× TP1 --slots 1` (`24` reqs) | **`887.05 t/s`** |
| 4 | `Muse-Glimmer-1.5-30B-INT4-Q4_K` | `6× TP1` (`48` slots) | **`823.44 t/s`** |
| 5 | `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` | `6× EP6` | **`296.52 t/s`** |

> **Thinking-budget & RAM disclosures:** `Inkling-2-Mini` is verbose inside `<think>`, so the `1×` anchor (`max_tokens=1024`) and most burst replies (`max_tokens=512`) hit `finish_reason='length'` (`193/193` HTTP `200`, `0` errors). During `6x_tp1_s16_clean` load, `MemAvailable` briefly dipped to `780.5 MiB` before recovering to `7,719.4 MiB`.

## Hygiene

- **VRAM (`fdinfo`):** `1×` `20.023 GiB`; `6× s8` `117.714 GiB` (`chaos_drift=0.000 GiB`, `final_in_flight=0`); `6× s16` `128.706 GiB` (`final_in_flight=0`).
- **Graceful `SIGTERM`:** `1×` **`0.714 s`**, `6× s8` **`2.367 s`**, `6× s16` **`3.017 s`** (all `rc=0`, `orphans=0`, `forced_sigkill=false`).
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=7,747.7 MiB` (`7.57 GiB`), `SwapFree=21,770.3 MiB` (`21.26 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
