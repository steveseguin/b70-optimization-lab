# Wave 1A (W75M5G) — Live 1x B70 MiniCPM-o 5.5 HTTP Framing & 5-Resolution Baseline (TurinD8)

- **Verdict:** **`PASS`**
- **Lane:** `b70-w75m5g-baseline-turind8`
- **Host / GPU:** `steve-TURIND8-2L2T`, `1x Intel Arc Pro B70 32 GiB BMG-G31` (Card 4, `0000:a3:00.0`)
- **Source Under Test:** unmodified `universal_server.py` & `bench_vision.py` from `origin/main` `5c56dc25bf92` (Wave CK / W75M5G-A `2e8329a4c97f`, zero edits, zero C++ compilation)
- **Pinned Assets (SHA-256):**
  - `b70_engine` (post-W75M5F `dfe0b2a829`): `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
  - `MiniCPM-o-5_5-Q4_K_M.gguf`: `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`
  - `MiniCPM-o-5_5-vision-F16.gguf`: `f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b`
- **Results JSON:** `results/minicpmo55-w75m5g-baseline-turind8.json` (contains full raw prompt + generated token-ID arrays, SHAs, and full stage timers)

## 1. Proof 1A — Balanced Auto-`--kv f16`, `/health`, and Fail-Closed `max_slice_nums=4`

- **Auto-selected KV flags (no `--kv` passed):** `--ctx 8192 --kv f16 --mode balanced` (`auto_kv_f16=True`, no `q8`!)
- **`/health` advertisement:** `vision_framing="minicpmo5"`, `vision_max_slice_nums_default=9`, `client_capabilities.vision=True`, raw `@@CAP` `max_slice_nums=1` absent (`True`).
- **Fail-closed `max_slice_nums=4` (before C++ Wave 1B):**
  - Top-level `max_slice_nums: 4` -> **HTTP `400`** (`application/json`, `zero_engine_cmds=True`, `worker_resets=0`)
  - `image_url.max_slice_nums: 4` -> **HTTP `400`** (`application/json`, `zero_engine_cmds=True`, `worker_resets=0`)
- **Balanced default full-detail smoke (`vis_896`, `max_slice_nums=9`):** HTTP `200`, `chunks=[63, 63, 63, 63, 63]`, `resets=0`

## 2. Proof 1B — Lossless `--kv f16` Bit-for-Bit Parity (Live HTTP `/v1/chat/completions` vs Direct Pipe Stage 4A)

*(Note: `universal_server.py` sends `KP` keep-prefix prefill on the wire; both prompt IDs and generated output IDs match Direct Pipe Stage 4A `F` + `G 64` bit-for-bit.)*

| Case | Res | Chunks | Prompt Len | Prompt SHA-256 | Prompt Exact | Gen Len | Gen SHA-256 | Gen Exact |
|---|---|---|---:|---|---|---:|---|---|
| `vis_896` | 896x672 | `[63, 63, 63, 63, 63]` | 372 | `a25c6e7ba38f6d86...` | **`True`** | 64 | `eebe6a1d823a7fa7...` | **`True`** (64/64) |
| `minicpmo_448x448` | 448x448 | `[64]` | 106 | `cebe3ae28c92ccad...` | **`True`** | 32 | `be18396b7f4b8b6f...` | **`True`** (32/32 natural EOS) |

## 3. Proof 2 — 5-Resolution Pre-Optimization E2E Baseline (`fresh_full_detail`, `max_slice_nums=9`, `#790` Separated Scopes)

*(Zero scope mixing: `ViT-only FPS = 1000/encode_cold_ms`; `Raw-Frame E2E FPS = 1000/arrival_to_fed_ms`; `Committed Turn FPS = 1000/(arrival_to_fed_ms + decode_ms)` for full generated turn.)*

### 3A. Balanced `--kv f16` (`mode=balanced`, Card 4)

| Case | Res | Vision Rows | Cold ViT (ms) | ViT-only FPS | Prefill (ms) | `arrival->@@FED` (ms) | Raw-Frame E2E FPS | `arrival->1st_tok` (ms) | Decode (ms / toks / tok/s) | Committed Turn FPS | OCR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `minicpmo_1080p` | 1920x1080 | 578 | 284.0 | 3.52 | 233.58 | 549.36 | 1.82 | 549.42 | 516.74 (44t, 85.2 tok/s) | 0.94 | 33% |
| `minicpmo_720p` | 1280x720 | 444 | 159.0 | 6.29 | 119.45 | 291.81 | 3.43 | 291.85 | 429.94 (41t, 95.4 tok/s) | 1.39 | 67% |
| `minicpmo_896x896` | 896x896 | 320 | 104.0 | 9.62 | 102.59 | 218.04 | 4.59 | 218.07 | 659.72 (64t, 97.0 tok/s) | 1.14 | 50% |
| `minicpmo_448x448` | 448x448 | 64 | 20.0 | 50.00 | 54.45 | 77.73 | 12.86 | 77.76 | 334.91 (32t, 95.5 tok/s) | 2.42 | 67% |
| `vis_896` | 896x672 | 315 | 114.0 | 8.77 | 103.15 | 225.04 | 4.44 | 225.08 | 658.42 (64t, 97.2 tok/s) | 1.13 | 100% |

### 3B. Lossless `--kv f16` (`mode=lossless`, Card 4)

| Case | Res | Vision Rows | Cold ViT (ms) | ViT-only FPS | Prefill (ms) | `arrival->@@FED` (ms) | Raw-Frame E2E FPS | `arrival->1st_tok` (ms) | Decode (ms / toks / tok/s) | Committed Turn FPS | OCR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `minicpmo_1080p` | 1920x1080 | 578 | 313.0 | 3.19 | 283.67 | 628.23 | 1.59 | 628.27 | 515.71 (44t, 85.3 tok/s) | 0.87 | 33% |
| `minicpmo_720p` | 1280x720 | 444 | 180.0 | 5.56 | 166.79 | 359.35 | 2.78 | 359.39 | 428.82 (41t, 95.6 tok/s) | 1.27 | 67% |
| `minicpmo_896x896` | 896x896 | 320 | 120.0 | 8.33 | 146.97 | 278.52 | 3.59 | 278.55 | 661.76 (64t, 96.7 tok/s) | 1.06 | 25% |
| `minicpmo_448x448` | 448x448 | 64 | 23.0 | 43.48 | 58.12 | 84.42 | 11.85 | 84.45 | 335.03 (32t, 95.5 tok/s) | 2.38 | 67% |
| `vis_896` | 896x672 | 315 | 128.0 | 7.81 | 148.82 | 285.10 | 3.51 | 285.13 | 659.70 (64t, 97.0 tok/s) | 1.06 | 100% |

### 3C. Per-Stage Timings (ms) — Balanced `--kv f16`

| Case | decode | sha256_cli | sha256_rgb | ipc_tmp | resize_slice_norm | patchify_hwc | idx_up | vit_gpu | d2h_h2d | reg | prefill_chunks | arrival->FED | arrival->1st_tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `minicpmo_1080p` | 11.79 | 0.06 | 3.07 | 1.08 | - | - | - | - | - | - | 233.58 | 549.36 | 549.42 |
| `minicpmo_720p` | 4.42 | 0.03 | 1.38 | 0.44 | - | - | - | - | - | - | 119.45 | 291.81 | 291.85 |
| `minicpmo_896x896` | 3.69 | 0.03 | 1.19 | 0.38 | - | - | - | - | - | - | 102.59 | 218.04 | 218.07 |
| `minicpmo_448x448` | 0.92 | 0.01 | 0.30 | 0.14 | - | - | - | - | - | - | 54.45 | 77.73 | 77.76 |
| `vis_896` | 2.33 | 0.02 | 0.89 | 0.25 | - | - | - | - | - | - | 103.15 | 225.04 | 225.08 |

### 3D. Per-Stage Timings (ms) — Lossless `--kv f16`

| Case | decode | sha256_cli | sha256_rgb | ipc_tmp | resize_slice_norm | patchify_hwc | idx_up | vit_gpu | d2h_h2d | reg | prefill_chunks | arrival->FED | arrival->1st_tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `minicpmo_1080p` | 12.05 | 0.06 | 3.08 | 1.07 | - | - | - | - | - | - | 283.67 | 628.23 | 628.27 |
| `minicpmo_720p` | 4.26 | 0.03 | 1.37 | 0.38 | - | - | - | - | - | - | 166.79 | 359.35 | 359.39 |
| `minicpmo_896x896` | 3.67 | 0.03 | 1.19 | 0.38 | - | - | - | - | - | - | 146.97 | 278.52 | 278.55 |
| `minicpmo_448x448` | 0.93 | 0.01 | 0.30 | 0.15 | - | - | - | - | - | - | 58.12 | 84.42 | 84.45 |
| `vis_896` | 2.32 | 0.02 | 0.89 | 0.26 | - | - | - | - | - | - | 148.82 | 285.10 | 285.13 |

*(`resize_slice_norm` .. `reg` are honestly `null`/`-` because the post-W75M5F binary does not yet emit `[B70_PROF:minicpmo_vision]` sub-stage lines.)*

## 4. VRAM & Hygiene

- **Card 4 (`0000:a3:00.0`) ready VRAM (engine Level Zero report):** **`21.17 GiB`** (both Balanced `--kv f16` `9.19s` and Lossless `--kv f16` `9.73-9.80s`).
- **`xpu-smi` post-1080p VRAM delta:** `null` (`XPUM_STATS_MEMORY_USED` not exposed by `xpu-smi` on this BMG driver/kernel; post-1080p `@@IMG` succeeded: `@@IMG 272045742 578 1073741824 0.293 chunks=66,64,64,64,64,64,64,64,64`).
- **Kernel fault check (`journalctl -k --after-cursor`, broad regex):** pre=`14`, post=`14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (`dmesg` restricted: Operation not permitted).
- **Orphans after all runs:** `0`; **local repo untouched:** `True`; **strict JSON (`allow_nan=False`):** `True`; **forbidden host path leaks:** `0`.
