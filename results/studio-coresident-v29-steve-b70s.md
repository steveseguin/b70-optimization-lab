# Live `1× B70` Co-Resident Arcane Studio Qualification & Linux `v2.9-universal` RC Staging

- **Date (UTC):** 2026-12-30
- **Host:** `steve-b70s` (`1× Intel Arc Pro B70`, Card 0 `0000:43:00.0`, `32 GiB` VRAM, `117 GiB` host RAM)
- **Engine:** `arcane/build/b70_engine` (`SHA-256: 774fc3ef80c9ca3d4b0cf5f2c5abe55f80bcacf2640b70f3730e7ddf78a0777c`)
- **Voice binary:** portable `arcane-voice` (`970 KiB`, `ZMM_COUNT=0`, stdlib-only `ldd`, built from `a90d9f817e` `arcane/voice/` sources; `/mnt/raid-models/models/voice/{whisper-base,kokoro-82m,silero-vad-v5,cmudict}`)
- **Harness:** `arcane/tests/bench_studio_coresident_b70.py` (`--self-test`: `31/31 OK`, hardened after Codex Astra 6.3 `high` audit `task-1355`)
- **Raw receipt:** `/tmp/studio_coresident_live/studio_coresident_receipt.{json,md}`
- **models:** `opus=n/a(zero-cpp-edit) kimi=task-1102+task-1103+task-1370+task-1371 astra=task-1355 carbon=f77e5a74`

## 1. Live `1× B70` Full Co-Resident Studio Qualification — **`PASS` (`16/16`)**

All 3 GPU models remained pinned and resident simultaneously on Card 0 (`0000:43:00.0`) alongside CPU-only `arcane-voice` (`whisper-base` multilingual STT + `kokoro-82m` TTS, `0 MiB` VRAM). Cold startup for the full stack: **`18.42 s`**. Includes live qualification of the opt-in **`B70_PREFILL_CHUNK=64`** setting on single-slot `qwen3.5-4b-q4km` matching `arcane/serve/examples/arcane-studio.phase3.example.json`.

| Model / Service | Role(s) | Config | VRAM est (MiB) | PID pre → post | Post State |
|---|---|---|---:|---|---|
| `muse-gsq-iq3xxs` | `main` | `ctx=8192 kv=f16 mode=balanced slots=4 pin=true` | 14,336 | `1799086 → 1799086` | `ready` |
| `qwen3.5-4b-q4km` + `mmproj-BF16.gguf` | `fast`, `vision` | `ctx=4096 kv=f16 mode=lossless slots=1 pin=true vision=true B70_PREFILL_CHUNK=64` | 4,608 | `1799263 → 1799263` | `ready` |
| `qwen3-4b-q4km` | `translator` | `ctx=4096 kv=f16 mode=lossless slots=8 pin=true` | 8,192 | `1799303 → 1799303` | `ready` |
| `arcane-voice` (`whisper-base` + `kokoro-82m`) | `stt`/`tts` | `--stt-model whisper-base --language auto` (CPU, `0600` token) | 0 | HTTP loopback | `ready` |

*(No edits were made to `lfm3_vision.hpp`, `qwen35_*`, `mla_moe_tu.o`, or `MiniCPM-o 5.5`.)*

### Workload Results (Hardened Post-Astra Live Run)

| Workload | Result | Measured Numbers |
|---|---|---|
| **`wl1_main_llm`** (`model: "main"`, `enable_thinking: false`, `max_tokens: 256`) | **PASS** | `1,606.95 ms`, `HTTP 200`, `prompt=154 / completion=43`, reply: `"The capital of France is Paris."` |
| **`wl2_local_vision`** (`model: "vision"`, `B70_PREFILL_CHUNK=64`, `224×224` PNG, `temp=0`, strict word check) | **PASS** | Red: **`331.47 ms`** → `"Red"` (`72`/`1` tok); Blue: **`82.70 ms`** → `"Blue"` (`72`/`1` tok); `0` leaked `arcane-img-*` in `/tmp` or `/dev/shm` |
| **`wl3_multilingual_voice`** (`whisper-base` + `kokoro-82m` via Studio proxy) | **PASS** | `3` voices; Kokoro WAV `299.37 ms` (`24 kHz`, `262,844 B`); STT `en` **`233.90 ms`** / `auto` **`201.25 ms`** (`detected="en"`, exact transcript `"Hello from Arcane Studio, running live on one Intel Arc Pro B70."`); `WS /v1/realtime?model=qwen3-4b-q4km` Clock A cold **`450.82 ms`** (`576.67 ms` total), barge-in **`0.43 ms`** (`done_status="cancelled"`, `pre_done_audio_deltas=4`, **`post_done_audio_deltas=0`**) |
| **`wl4_translate_live_8lang`** (`model: "translator"`, `slots=8`, SSE stream) | **PASS** | **`saw_done=true`**, **`8/8`** target languages (`es, fr, de, it, pt, ja, ko, zh`) completed in **`3,177.60 ms`** (`0` errors) |

### Hygiene & Co-Residency Checks

- **`all_3_still_loaded_post`:** `True`
- **`zero_evictions_same_pids`:** `True` (`evictions=0`, PIDs unchanged vs `baseline_engine_pids`-filtered set)
- **`zero_leaked_arcane_img_files` / `final` (`/tmp` + `/dev/shm`):** `0`
- **`TOTAL_NEW_GPU_FAULTS` (immutable pre-launch kernel journal cursor, strict regex, fail-closed):** **`0`** (`log_fault_count=0`)
- **`zero_orphan_processes_after_cleanup`:** `0` (graceful root `SIGTERM` → group escalation; `SIGTERM`/`SIGINT` handlers installed)
- **`token_file_0600`:** `True` (token value never logged/printed; `studio.token` unlinked cleanly in `finally:`, verified `token_exists=False`)

*(Prior runs: Run 1 passed `15/16` before `enable_thinking=False` / `max_tokens=256` was added for Muse's reasoning output; Run 2 passed `16/16` without `B70_PREFILL_CHUNK=64` — Vision Blue `66.65 ms` vs `82.70 ms` with `chunk=64`, splitting `72 = 64 + 8` chunks.)*

## 2. Local Linux `v2.9-universal` Release Candidate Staging (Local-Only — NO GitHub Tag/Publish)

- **Staged path:** `/mnt/raid-models/tmp/arcane-v2.9-universal-rc/` (`/` stayed at `50G` free; `/mnt/raid-models` at `3.1T` free)
- **Tarball:** `arcane-v2.9-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` (`84 MiB`)
  - **SHA-256:** `cb1f926daa63e0fad5f45125dc2c38db4eb890ecccd680ebeb31df87f76945cf`
- **Manifest:** `manifest.json` (`5.4 KiB`, `git_commit: a90d9f817e2113c2118a87281700ee24ce77d8ac`, `gpu_target: intel_gpu_bmg_g31`, `arcane_voice: true`, `studio_residency: true`, `realtime_bridge: true`, `sycl_bundled: true`, `ltx25: false`, `minimax_h3: false`)
  - **SHA-256:** `8df43f14bbbaaaf8bc49427512d5f9d7c389f950c1caa711c76df7e472c4efeb`
- **Verification:**
  - `make-release.sh` internal checks: **`==> Zero-oneAPI Arcane verification PASSED cleanly!`** (`ldd -r` clean, no `/opt/intel/oneapi` leak, **`==> Arcane smoke-test PASSED cleanly!`**).
  - Independent `sha256sum -c SHA256SUMS.txt` in `/mnt/raid-models/tmp/arcane-v2.9-universal-rc/`: both files **`OK`**.
  - Independent unpack & `sha256sum -c SHA256SUMS.txt && bash scripts/smoke-test.sh` on ext4 (`/tmp/arcane-v2.9-verify`, removed immediately after): **`UNPACK_SHA256=OK`**, **`==> Arcane smoke-test PASSED cleanly!`**. *(Note: `/mnt/raid-models` is an NTFS mount, so `smoke-test.sh` must run from a POSIX/ext4 filesystem.)*
  - `bin/arcane_ltx25` and `bin/arcane_minimax_h3` were skipped because they are not built under `arcane/build/`.
  - **No GitHub tag or release was created or pushed.**
