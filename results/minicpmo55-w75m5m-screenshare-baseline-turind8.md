# MiniCPM-o 5.5 Wave 7 `screen_share_video` 8-Frame 1080p Baseline (`b70-w75m5m-screenshare-baseline-turind8`)

- **Fallback status:** Executed coordinator Fallback #3 for `b70-784-realtime-linux-turind8` because TurinD8 lacks the `arcane-voice` binary (zero-compile track), multilingual `whisper-base` checkpoint, `silero-vad-v5` checkpoint, and WAV speech clips required by `arcane/tests/bench_realtime_multilingual_linux.py` (only English-only `openai/whisper-tiny.en`, `hexgrad/Kokoro-82M`, and `facebook/mms-tts-eng` are cached). `#784` remains routed to a host with `arcane-voice` + multilingual weights.
- **Verdict:** **PASS** (exact pre-Wave-7 live 8-frame `1080p` temporal slice-cache before-receipt locked)
- **Host / GPU:** `steve-TURIND8-2L2T` — `1x Intel Arc Pro B70 32 GiB BMG-G31` (`Card 4`, `0000:a3:00.0`)
- **Timestamp (UTC):** `2026-12-30T17:57:36Z`
- **Repo HEAD (read-only sparse clone):** `5b5adce71d329e648330877f2d3c29960453458d`
- **Pinned Assets (SHA-256 verified):**
  - Engine: `b70_engine (post-W75M5F dfe0b2a829)` — `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
  - Thinker GGUF: `MiniCPM-o-5_5-Q4_K_M.gguf` — `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`
  - Vision GGUF: `MiniCPM-o-5_5-vision-F16.gguf` — `f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b`
- **Config:** `--cards 4 --ctx 8192 --kv f16`, `max_slice_nums=9` (`578` rows, `chunks=[66,64,64,64,64,64,64,64,64]`), `vision_framing=minicpmo5`, `B70_PROF=0`, `VRAM=21.17 GiB` (both modes), `max_tokens=64`, `seed=0`, distinct frame keys (zero whole-frame cache hits).
- **Fixture:** `vision_fixtures.py` `screen_share_video` `1920x1080` (`8` frames, `4x2` grid, unchanged static slices `[0, 1, 2, 4, 5, 6]`, changing slices `[3, 7]`, `expected_cache_hit_ratio_frames_1_to_7=0.75` = `42/56` slice lookups unchanged, bicubic boundary margin `20 px`).

## Summary (Pre-Wave-7 Before-Numbers — All 9 Chunks Re-Encoded Every Frame)

| Mode | Full-Frame Cache Hits | Total Seq Wall (ms) | Total 8-Frame Enc Sum (ms) | `f0` Cold Enc (ms) | `f1..f7` Enc Median (ms) | `f1..f7` `image_encode_fps` Med | `f1..f7` `raw_frame_e2e_fps` Med | `f1..f7` `committed_turn_fps` Med | Dynamic Token Recall (exact) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **lossless `--kv f16`** | 0/8 | 5751.1 | 2004.0 | 318.0 | **241.0** | 4.15 | 2.11 | 1.51 | **15/16** (`f1..f7`: 14/14) |
| **balanced `--kv f16`** | 0/8 | 5172.4 | 1774.0 | 289.0 | **212.0** | 4.72 | 2.50 | 1.70 | **15/16** (`f1..f7`: 14/14) |

- **Note on `vit_gpu_fps`:** Strictly `null` under `B70_PROF=0` (zero fallback conflation per `#795`); `image_encode_fps` uses `1000 / encode_cold_ms`.
- **Note on `f0` dynamic recall (`1/2`):** On `f0` both modes read `TERM-TICK-00` and started listing the live log lines, hitting `max_tokens=64` before outputting `CLK-00:00:00`. On `f1..f7`, both modes scored **`14/14` (`100%`) exact** on `TERM-TICK-xx` and `CLK-00:00:xx`.
- **Arithmetic Wave 7 note (NOT a measured speedup):** Skipping the `6/8` unchanged refined slices while still encoding `1` overview + `2` changed slices leaves `3/9` chunks (`33.3%`): ~`80.33 ms` (Lossless) / ~`70.67 ms` (Balanced) under linear chunk-cost scaling.

## Per-Frame Measurements (`f0..f7`)

| Mode | Frame | Cached | Slice Hit Ratio | Enc ms | `vit_gpu_fps` | `image_encode_fps` | `raw_frame_e2e_fps` | `ttft_fps` | `committed_turn_fps` | `pure_decode_tok_s` | Gen toks | `gen_sha256` | Dyn Tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| lossless | `f0` | False | 0.00 | 318.0 | null | 3.14 | 1.66 | 1.66 | 0.92 | 131.7 | 64 | `33bac1db2465` | 1/2 |
| lossless | `f1` | False | 0.75 | 243.0 | null | 4.12 | 2.1 | 2.1 | 1.47 | 145.72 | 30 | `68cdd8b51b3e` | 2/2 |
| lossless | `f2` | False | 0.75 | 241.0 | null | 4.15 | 2.11 | 2.11 | 1.51 | 145.9 | 27 | `649ed3859e5f` | 2/2 |
| lossless | `f3` | False | 0.75 | 241.0 | null | 4.15 | 2.11 | 2.11 | 1.52 | 145.82 | 27 | `c3137f5a03d7` | 2/2 |
| lossless | `f4` | False | 0.75 | 241.0 | null | 4.15 | 2.11 | 2.11 | 1.52 | 145.19 | 27 | `27c639cd01d9` | 2/2 |
| lossless | `f5` | False | 0.75 | 240.0 | null | 4.17 | 2.11 | 2.11 | 1.52 | 146.18 | 27 | `20fdf10e876c` | 2/2 |
| lossless | `f6` | False | 0.75 | 240.0 | null | 4.17 | 2.11 | 2.11 | 1.47 | 146.26 | 30 | `a3c83ac76a10` | 2/2 |
| lossless | `f7` | False | 0.75 | 240.0 | null | 4.17 | 2.11 | 2.11 | 1.51 | 144.04 | 27 | `e9096c9f0878` | 2/2 |
| balanced | `f0` | False | 0.00 | 289.0 | null | 3.46 | 1.9 | 1.9 | 0.99 | 131.66 | 64 | `33bac1db2465` | 1/2 |
| balanced | `f1` | False | 0.75 | 214.0 | null | 4.67 | 2.49 | 2.49 | 1.65 | 144.93 | 30 | `68cdd8b51b3e` | 2/2 |
| balanced | `f2` | False | 0.75 | 210.0 | null | 4.76 | 2.52 | 2.52 | 1.71 | 145.38 | 27 | `649ed3859e5f` | 2/2 |
| balanced | `f3` | False | 0.75 | 211.0 | null | 4.74 | 2.51 | 2.51 | 1.71 | 144.86 | 27 | `c3137f5a03d7` | 2/2 |
| balanced | `f4` | False | 0.75 | 212.0 | null | 4.72 | 2.5 | 2.5 | 1.71 | 145.05 | 27 | `27c639cd01d9` | 2/2 |
| balanced | `f5` | False | 0.75 | 214.0 | null | 4.67 | 2.5 | 2.5 | 1.7 | 145.1 | 27 | `20fdf10e876c` | 2/2 |
| balanced | `f6` | False | 0.75 | 212.0 | null | 4.72 | 2.51 | 2.51 | 1.65 | 145.06 | 30 | `a3c83ac76a10` | 2/2 |
| balanced | `f7` | False | 0.75 | 212.0 | null | 4.72 | 2.5 | 2.5 | 1.65 | 145.77 | 30 | `35735964ead3` | 2/2 |

*Full raw `generated_ids` arrays, decoded `generated_text`, and per-frame `stage_timers` are stored verbatim in `results/minicpmo55-w75m5m-screenshare-baseline-turind8.json`.*

## Cross-Mode Parity (Lossless vs Balanced `--kv f16`)

**`7/8` frames (`f0..f6`) are 100% bit-exact cross-mode.**

| Frame | Bit-Exact | `first_diff_idx` | Lossless SHA-256 | Balanced SHA-256 |
|---|---|---:|---|---|
| `f0` | True | null | `33bac1db2465` | `33bac1db2465` |
| `f1` | True | null | `68cdd8b51b3e` | `68cdd8b51b3e` |
| `f2` | True | null | `649ed3859e5f` | `649ed3859e5f` |
| `f3` | True | null | `c3137f5a03d7` | `c3137f5a03d7` |
| `f4` | True | null | `27c639cd01d9` | `27c639cd01d9` |
| `f5` | True | null | `20fdf10e876c` | `20fdf10e876c` |
| `f6` | True | null | `a3c83ac76a10` | `a3c83ac76a10` |
| `f7` | False | 0 | `e9096c9f0878` | `35735964ead3` |

## Hygiene

- **RAM guardrail (`>= 3500 MiB`):** Lossless before/min/after = `5629.5 / 4965.7 / 5478.6 MiB`; Balanced before/min/after = `5478.1 / 4931.6 / 5561.9 MiB`.
- **Kernel GPU faults (`journalctl -k --after-cursor`, broad case-insensitive regex):** `14 -> 14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (restricted: Operation not permitted).
- **Orphans:** `0` engine/server processes remaining.
- **Source repo:** clean and untouched (`0` modifications, `0` C++ compiles).
- **Forbidden host path leaks:** `0`.
