# MiniCPM-o 5.5 Vision Sprint Wave 1 OCR & Duplex Gate Anchor (`b70-w75m5g-ocr-duplex-gate-turind8`)

- **Verdict:** **PASS** (zero-compile live Card 4 regression gate anchors locked)
- **Host / GPU:** `steve-TURIND8-2L2T` — `1x Intel Arc Pro B70 32 GiB BMG-G31` (`Card 4`, `0000:a3:00.0`)
- **Timestamp (UTC):** `2026-12-30T17:53:46Z`
- **Repo HEAD (read-only sparse clone):** `02f3a45c5f590a11eef424a14b66735233e499fe` (includes `vision_fixtures.py` and `#795` `bench_vision.py` from `c338ccb042`)
- **Pinned Assets (SHA-256 verified):**
  - Engine: `b70_engine (post-W75M5F dfe0b2a829)` — `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
  - Thinker GGUF: `MiniCPM-o-5_5-Q4_K_M.gguf` — `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`
  - Vision GGUF: `MiniCPM-o-5_5-vision-F16.gguf` — `f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b`
- **Config:** `--cards 4 --ctx 8192 --kv f16`, `max_slice_nums=9` (`fresh_full_detail`), `vision_framing=minicpmo5`, `B70_PROF=0`, `VRAM=21.17 GiB` (both modes), `PROOF1_MAX_TOKENS=256`, `DUPLEX_MAX_TOKENS=64`, fixture `seed=0`, token-ID hash format `sha256_csv_ascii`.

> **Note on `vit_gpu_fps` under `B70_PROF=0`:** Per `#795`, `vit_gpu_fps` is strictly `null` when `vit_gpu_ms` is unexposed (no fallback to `encode_cold_ms`). `image_encode_fps` reports `1000 / encode_cold_ms` separately.

## Proof 1 — `ocr_ui` & `photo_synthetic` Ground-Truth Baseline (`1920x1080` & `448x448`)

| Mode | Case | Rows | Enc ms | `vit_gpu_fps` | `image_encode_fps` | `raw_frame_e2e_fps` | `ttft_fps` | `committed_turn_fps` | `pure_decode_tok_s` | `e2e_wall_output_tok_s` | Gen toks | `gen_sha256` | OCR Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| lossless | `ocr_ui_1920x1080` | 578 | 325.0 | null | 3.08 | 1.6 | 1.6 | 0.41 | 141.01 | 104.93 | 256 | `c83544a75d6f` | exact 4/6, ci 5/6, ws+ci 6/6 |
| lossless | `ocr_ui_448x448` | 64 | 23.0 | null | 43.48 | 12.65 | 12.65 | 0.54 | 144.17 | 138.02 | 256 | `a7eef421014c` | exact 1/6, ci 1/6, ws+ci 1/6 |
| lossless | `photo_synthetic_1920x1080` | 578 | 244.0 | null | 4.1 | 2.06 | 2.06 | 0.45 | 145.34 | 113.99 | 256 | `734535b919c9` | n/a (photo) |
| lossless | `photo_synthetic_448x448` | 64 | 24.0 | null | 41.67 | 12.12 | 12.12 | 0.54 | 144.01 | 137.62 | 256 | `defc3bcdb340` | n/a (photo) |
| balanced | `ocr_ui_1920x1080` | 578 | 290.0 | null | 3.45 | 1.88 | 1.88 | 0.43 | 142.16 | 109.72 | 256 | `1de515f5fac5` | exact 4/6, ci 5/6, ws+ci 6/6 |
| balanced | `ocr_ui_448x448` | 64 | 21.0 | null | 47.62 | 13.63 | 13.63 | 0.55 | 146.17 | 140.29 | 256 | `0556c343b77d` | exact 0/6, ci 0/6, ws+ci 0/6 |
| balanced | `photo_synthetic_1920x1080` | 578 | 215.0 | null | 4.65 | 2.45 | 2.45 | 0.46 | 146.38 | 118.71 | 256 | `296948a980f4` | n/a (photo) |
| balanced | `photo_synthetic_448x448` | 64 | 21.0 | null | 47.62 | 13.28 | 13.28 | 0.55 | 145.99 | 139.98 | 256 | `2f9c3a32150b` | n/a (photo) |

- All 8 warm cache probes (`register_image` repeat) returned `cached=True` (`0.0 ms`).
- **Full raw `generated_ids` arrays (256 tokens each) and decoded `generated_text`** are stored verbatim in `results/minicpmo55-w75m5g-ocr-duplex-gate-turind8.json`.

### OCR Ground-Truth Token Recall Breakdown

Expected tokens (seed 0): `['OCR-<RES>', 'CRC-0xA41B', 'DPAS_TILE(M=64,K=4304)', '473.40', '592.30', 'SLICE_CACHE_EXACT']`

- **`ocr_ui_1920x1080` (both Lossless & Balanced):**
  - Exact substring: **`4/6`** (missed `OCR-1920X1080` and `DPAS_TILE(M=64,K=4304)`)
  - Case-insensitive: **`5/6`** (matched `OCR-1920x1080`; missed only whitespace around comma in `DPAS_TILE(M=64, K=4304)`)
  - Whitespace + case-insensitive: **`6/6`** (every ground-truth token transcribed!)
  - Cross-mode parity: bit-exact through `idx=162` (`first_diff_idx=163`), covering the full top code transcription block.
- **`ocr_ui_448x448` (single 448x448 overview, 0 refined slices, tiny `scale=1` 5x7 bitmap font):**
  - Lossless: **`1/6`** exact/ci/ws+ci (`592.30` matched; transcribed `473.48` vs `473.40` and full alphabet line).
  - Balanced: **`0/6`** exact/ci/ws+ci (diverged at `idx=4` into repeated `-` separator characters).

## Proof 2 — Duplex `SNAP 0` / `REWIND 0` Parity Anchor (Wave 6 `W75M5L` Before-Number)

Sequence exercised on Card 4 (`duplex=1` verified in `@@CAP`):
1. Prefill visual+text prefix (`ocr_ui_448x448` + chat turns -> `snap_pos=99`, non-empty GDN recurrent state & KV cache, `last_prefill_had_picture_=true`).
2. `SNAP 0` (3x reps, host-RAM GDN recurrent state snapshot: `65,863,680` bytes = **`62.812 MiB`**).
3. Feed visual+text Turn A (`photo_synthetic_448x448` + prompt, `G2 64`).
4. `REWIND 0` #1 -> re-feed identical Turn B (`G2 64`) -> `REWIND 0` #2 -> re-feed identical Turn C (`G2 64`) -> `REWIND 0` #3.

| Mode | `snap_pos` | Snapshot Bytes | `SNAP` median ms (reps) | `REWIND` median ms (reps) | Gen toks | `gen_sha256` | Pre vs Post #1 | Pre vs Post #2 |
|---|---:|---|---:|---:|---:|---|---|---|
| lossless | 99 | 65863680 (62.812 MiB) | 22.376 ([22.211, 22.923, 22.376]) | 3.117 ([9.198, 3.11, 3.117]) | 64 | `51567e302731` | True | True |
| balanced | 99 | 65863680 (62.812 MiB) | 21.990 ([21.644, 22.589, 21.99]) | 3.082 ([9.055, 3.08, 3.082]) | 64 | `51567e302731` | True | True |

- **100% bit-exact parity** on BOTH `post_1` and `post_2` in **BOTH** Lossless and Balanced `--kv f16` (`first_diff_idx=null`).
- **Cross-mode parity:** Lossless and Balanced generated identical `64/64` token IDs (`51567e302731...`, `first_diff_idx=null`).
- Note on `REWIND` cold vs warm latency: first H2D `REWIND` (`~9.1 ms`) vs subsequent warm `REWIND` (`~3.1 ms`); `SNAP` D2H stayed `~22 ms` across all 3 reps — clean before-numbers for Wave 6 `W75M5L` VRAM Duplex SNAP.
- Full raw pre/post `generated_ids` arrays (64 tokens each) and decoded text are stored verbatim in the companion JSON.

## Cross-Mode Parity (Lossless vs Balanced `--kv f16`)

| Case | Bit-Exact | `first_diff_idx` | Lossless SHA-256 | Balanced SHA-256 |
|---|---|---:|---|---|
| `ocr_ui_1920x1080` | False | 163 | `c83544a75d6f` | `1de515f5fac5` |
| `ocr_ui_448x448` | False | 4 | `a7eef421014c` | `0556c343b77d` |
| `photo_synthetic_1920x1080` | False | 51 | `734535b919c9` | `296948a980f4` |
| `photo_synthetic_448x448` | False | 8 | `defc3bcdb340` | `2f9c3a32150b` |
| `duplex_turn_pre_rewind` | True | null | `51567e302731` | `51567e302731` |

## Hygiene

- **RAM guardrail (`>= 3500 MiB`):** Lossless before/min/after = `4344.5 / 3579.3 / 4078.4 MiB`; Balanced before/min/after = `4083.7 / 3574.7 / 4143.0 MiB`.
- **Kernel GPU faults (`journalctl -k --after-cursor`, broad case-insensitive regex):** `14 -> 14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (restricted: Operation not permitted).
- **Orphans:** `0` engine/server processes remaining.
- **Source repo:** clean and untouched (`0` modifications, `0` C++ compiles).
- **Forbidden host path leaks:** `0`.
