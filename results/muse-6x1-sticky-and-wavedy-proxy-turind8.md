# Muse 6×1 Sticky Multi-Turn (`slots=1` vs `slots=4` Control) & Card-4 Wave DY/DZ Proxy Receipt (TurinD8)

- **Wave:** `b70-wavedx-6x1-sticky-2x-and-wavedy-proxy-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `e908817c` (includes Wave DX `709e27a4`, Wave DY `9c0f1b4f`, and Wave DZ `e908817c`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` (pre-Wave-2/3 binary symlink-bundled with HEAD `cli/b70` + `arcane/serve`)

---

## Executive Summary

1. **Part 1a — Requested `6× B70` `Muse-Glimmer-1.5` `6×3` (`--slots 1, ctx=32768`, `~8K → ~16K → ~24K`):**
   - **`18/18 HTTP 200`, `18/18 PASS`, `0/18` cross-bleed**, **`sticky_hits=12/12 (100%)`**, `sticky_fallbacks=0`, **`6/6` sessions strictly pinned** (`3` auto-prefix + `3` explicit `X-Arcane-Session-Id` forwarded through `b70d`, `reps=[1,1,1,1,1,1] → [2,2,2,2,2,2] → [3,3,3,3,3,3]`).
   - **Key v2.12 finding:** **`cached_tokens=0/95,784 (0.0%)` on Turn 2 and `0/142,448 (0.0%)` on Turn 3** (`T2` speedup vs projected cold = `1.024×`, `T3` = `0.995×`). Root cause confirmed in `arcane/serve/universal_server.py:9005-9053,16201-16204,16564`: `--slots 1` disables `WideScheduler`/`wide_cache` and sends an unconditional `R` reset before every turn unless **both** `--prefix-cache-dir` and `X-Arcane-Session` (not just `X-Arcane-Session-Id`) are supplied.
2. **Part 1b — Companion `6× B70` `Muse-Glimmer-1.5` `6×3` Control (`--slots 4, ctx=32768`, exact same 6 sessions):**
   - **`18/18 HTTP 200`, `18/18 PASS`, `0/18` bleed**, **`sticky_hits=12/12 (100%)`**, `sticky_fallbacks=0`, **`6/6` pinned** (`3` auto-prefix + `3` explicit `X-Arcane-Session-Id`, identical `51.1%` / `34.4%` restore across both modes).
   - **Turn 2:** **`48,937/95,784 (51.09% = 100.0% of Turn 1)`** restored via `wide_cache` — **`mean_ttft=5,263.73 ms`** (**`1.72×` faster** than `--slots 1` `9,055.2 ms`, **`1.847×`** vs projected cold `9,721.38 ms`, **`-32.4%` wall time** `10.97 → 7.41 s`).
   - **Turn 3:** **`48,937/142,448 (34.35%)`** restored — **`mean_ttft=10,681.63 ms`** (**`1.298×` faster** than `--slots 1` `13,861.69 ms`, **`1.353×`** vs projected cold `14,457.42 ms`, **`-15.97%` wall time** `17.26 → 14.51 s`).
   - **Second v2.12 finding:** Turn 3 restored the **exact same `48,937` tokens** as Turn 2 (`100.0%` of Turn 1 only, `0%` of Turn 2's added tokens), leaving Turn 2→3 growth uncached even with `1` session/replica and zero eviction.
3. **Part 2 — Live Card-4 Managed `cli/b70 serve minicpm-o-5.5 --omni` (Wave DY Proxy + Wave DZ `/v1/realtime`):**
   - **Binary disclosure:** Run against pinned pre-Wave-2/3 `19b0c3d90312` binary; **no vision speed claims mixed**.
   - **CORS `OPTIONS 204` through `b70d`:** allows `X-Arcane-Session-Id`, `X-Session-Id`, `X-OpenAI-Session-Id`; exposes all 6 Wave DM/DY headers (`X-Arcane-Max-Slice-Nums` + all 5 `X-Arcane-Vision-*`).
   - **SSE vision through `b70d`:** `VIS1` fresh (`Cached=0`, `Max-Slice-Nums=9`, `Rows=203`, `Chunks=63,70,70`, `Encode-Ms=152.0000`) → `VIS2` repeat (`Cached=1`, `Encode-Ms` omitted); both returned `'Red circle, blue square. ARCANE-77'`. `X-Arcane-Vision-Vit-Ms` is exposed in CORS and omitted because `vit_gpu_ms` is `null` on `19b0c3d90312`.
   - **Wave DY native-omni audio hints:** `POST /v1/audio/speech` and `GET /v1/audio/voices` both returned HTTP `400` (`unsupported_input`) distinguishing duplex `/v1/realtime` vs standalone `--tts-helper`; `GET /v1/audio/transcriptions/stream` preserved HTTP `501` (`voice_server_required`).
   - **Wave DZ (`e908817c`) managed `b70d → /v1/realtime` WebSocket:** **`HTTP/1.1 101 Switching Protocols`**, `session.created` (`modalities: ["text"]`), `session.updated`, structured `voice_server_required` errors on audio modality & `input_audio_buffer.append` without dropping the socket, full text turn **`HELLO_WAVEDZ`** (`status=completed`, `ttft=85.06 ms`), `same_engine_pids=True`, `resets=0/0`.

---

## Part 1 — `6× B70` `Muse-Glimmer-1.5` `6×3` Heavy Multi-Turn (`~8K → ~16K → ~24K`)

Config: `replicas=6, ctx=32768, kv=f16, quality=balanced, --no-vision, --tool-dialect muse_atem, B70_HOST_CACHE_MB=256, reasoning_effort=low, max_tokens=512`, managed `cli/b70 serve @ e908817c`. Sessions `0..2` used automatic leading-prefix affinity; sessions `3..5` sent explicit `X-Arcane-Session-Id: sess-muse-0{i}` through `b70d`.

| Config | Turn | HTTP 200 | Pass | Bleed | Cached / Prompt (%) | `wide_cache` Δ | Sticky Δ (H,F) | Wall (s) | Mean TTFT (ms) | vs Proj Cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `--slots 1` (requested) | 1 | 6/6 | 6/6 | 0 | 0 / 48,937 (0.0%) | 0 | (0,0) | 6.54 | 4738.00 | 1.000× |
| `--slots 1` (requested) | 2 | 6/6 | 6/6 | 0 | 0 / 95,784 (0.0%) | 0 | (6,0) | 10.97 | 9055.20 | 1.024× |
| `--slots 1` (requested) | 3 | 6/6 | 6/6 | 0 | 0 / 142,448 (0.0%) | 0 | (6,0) | 17.26 | 13861.69 | 0.995× |
| `--slots 4` (control) | 1 | 6/6 | 6/6 | 0 | 0 / 48,937 (0.0%) | 0 | (0,0) | 6.81 | 4966.77 | 1.000× |
| `--slots 4` (control) | 2 | 6/6 | 6/6 | 0 | 48,937 / 95,784 (51.09%) | +48,937 | (6,0) | 7.41 | 5263.73 | **1.847×** |
| `--slots 4` (control) | 3 | 6/6 | 6/6 | 0 | 48,937 / 142,448 (34.35%) | +48,937 | (6,0) | 14.51 | 10681.63 | **1.353×** |

### Routing Mode Parity (`--slots 4` Control)

| Mode | Turn 1 Prompt | Turn 2 Cached / Prompt (%) | Turn 3 Cached / Prompt (%) | Replicas |
|---|---:|---:|---:|---|
| `auto_prefix` (0..2, no header) | 24,475 | 24,475 / 47,875 (51.12%) | 24,475 / 71,241 (34.36%) | `1, 4, 5` |
| `explicit_session_id` (3..5, `X-Arcane-Session-Id`) | 24,462 | 24,462 / 47,909 (51.06%) | 24,462 / 71,207 (34.35%) | `3, 2, 0` |

### VRAM & Host RAM

- `--slots 1`: `fd_ready=14.723 GiB × 6`, `mem_before=4651.8 MiB`, `mem_ready=3071.8 MiB`, `mem_min=1481.0 MiB`, `mem_after=4761.7 MiB`, `resets=0/0`, `same_engine_pids=True`, `orphans=0`.
- `--slots 4`: `fd_ready=16.855 GiB × 6`, `mem_before=5628.8 MiB`, `mem_ready=3900.6 MiB`, `mem_min=1551.0 MiB`, `mem_after=4691.9 MiB`, `resets=0/0`, `same_engine_pids=True`, `orphans=0`.

---

## Part 2 — Card-4 Managed `cli/b70 serve minicpm-o-5.5 --omni` (Wave DY Proxy + Wave DZ `/v1/realtime`)

> **Binary disclosure:** Executed against pinned pre-Wave-2/3 `b70_engine` (`19b0c3d90312`) symlink-bundled with HEAD `cli/b70` + `arcane/serve`. Header/UX/WebSocket parity is verified; **no vision speed claims** are made.

- **`/health`:** `native_omni=True`, `native_audio=MiniCPM-o-5_5-audio-F16.gguf`, `native_tts=MiniCPM-o-5_5-tts-F16.gguf`, `native_token2wav=token2wav-gguf`, `tts={enabled: False}`, `vision_max_slice_nums_default=9`.
- **CORS `OPTIONS /v1/chat/completions`:** `HTTP 204`; allows `X-Arcane-Session-Id`, `X-Session-Id`, `X-OpenAI-Session-Id`; exposes all 6 Wave DM/DY headers (`X-Arcane-Max-Slice-Nums`, `X-Arcane-Vision-Rows`, `X-Arcane-Vision-Cached`, `X-Arcane-Vision-Chunks`, `X-Arcane-Vision-Encode-Ms`, `X-Arcane-Vision-Vit-Ms`).
- **SSE Vision through `b70d`:**
  - `VIS1` (fresh): `HTTP 200`, `X-Arcane-Max-Slice-Nums=9`, `X-Arcane-Vision-Rows=203`, `X-Arcane-Vision-Cached=0`, `X-Arcane-Vision-Chunks=63,70,70`, `X-Arcane-Vision-Encode-Ms=152.0000` (`vit_gpu_ms=null` on `19b0c3d90312`), content `'Red circle, blue square. ARCANE-77'`, `ttft=302.07 ms`.
  - `VIS2` (repeat): `HTTP 200`, `X-Arcane-Max-Slice-Nums=9`, `X-Arcane-Vision-Rows=203`, `X-Arcane-Vision-Cached=1`, `X-Arcane-Vision-Chunks=63,70,70` (`Encode-Ms` omitted when cached), content `'Red circle, blue square. ARCANE-77'`, `ttft=78.28 ms`.
- **Audio UX endpoints through `b70d`:**
  - `POST /v1/audio/speech` → HTTP `400`, `code=unsupported_input`, Wave DY native-omni hint distinguishing duplex `/v1/realtime` vs standalone `--tts-helper`.
  - `GET /v1/audio/voices` → HTTP `400`, `code=unsupported_input`, same Wave DY hint.
  - `GET /v1/audio/transcriptions/stream` → HTTP `501`, `code=voice_server_required` (preserved).
- **Managed `b70d → /v1/realtime` WebSocket (Wave DZ `e908817c`):**
  - Upgrade: **`HTTP/1.1 101 Switching Protocols`** (`Sec-WebSocket-Protocol: realtime`).
  - `session.created`: `True` (`modalities: ['text']`), `session.updated`: `True`.
  - Audio guards without socket drop: `session.update` audio modality → `error.code=voice_server_required`; `input_audio_buffer.append` → `error.code=voice_server_required`.
  - Text turn: **`HELLO_WAVEDZ`** (`status=completed`, `ttft=85.06 ms`).
  - Cancel race note: `cancel_turn` finished 2 deltas and emitted `response.done` before `response.cancel` arrived, so the server correctly returned `response_cancel_not_active`; the client loop exited on that error frame while waiting for `recovery_turn`. Zero crashes or resets.
- **Card-4 residency & RAM:** `fd_ready r4=23.962 GiB → fd_post r4=24.080 GiB` (`r0..r3,r5=0.002 GiB`), `mem_ready=4214.2 MiB`, `mem_min=4059.0 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across all 3 runs.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `3,910 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
