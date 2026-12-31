# MiniCPM-o-5.5 `--omni` Wave DU/DM Card-4 Proof & 6x B70 Muse-Glimmer-1.5 `12x3` Multi-Turn (TurinD8)

- **Wave:** `b70-omni-cli-launch-and-muse-multiturn-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Engine Disclosure:** Zero compile; HEAD `cli/b70` + `arcane/serve/universal_server.py` (Wave DU + Wave DM) symlink-bundled with pinned pre-Wave-2/3 `b70_engine` (`sha256=19b0c3d90312...`). **No vision FPS or Wave-2/3 speed claims are mixed.**
- **Headline Result:** **Wave DU fail-closed (`rc=1`) & positive `--omni` launch (`rc=0`) verified**, **Wave DM `vision_meta` + `X-Arcane-Vision-*` SSE telemetry `PASS` (`cached=0 → 1`, `3.78x` TTFT hit)**, **two real `P1` omni findings caught with exact line numbers**, and **`6x B70` Muse `12x3` multi-turn hit `36/36 PASS`, `0/36` bleed**, discovering that `wide_cache` restores **`100%` of prior turns on same-replica hits (`1.66x–2.16x` TTFT speedup!)** while round-robin DP routing drops the rest to the `1,715t` shared prefix!

## Part 1 — Card-4 Managed `cli/b70 serve minicpm-o-5.5 --omni` (Wave DU + Wave DM)
- **Plan verification:** Old checkout cleanly failed closed (`rc=1`); HEAD bundle exited `0` emitting `--kv f16`, `--max-slice-nums 9`, `--vision`, `--audio`, `--tts`, `--token2wav`.
- **`/health` & VRAM:** `status=ready`, `kv=f16`, `vision_max_slice_nums_default=9`, `vision=MiniCPM-o-5_5-vision-F16.gguf`, `audio=MiniCPM-o-5_5-audio-F16.gguf`, `token2wav=token2wav-gguf`, `tts={'enabled': False}` (**P1 collision below!**), `fdinfo`: `r0=0.002, r1=0.002, r2=0.002, r3=0.002, r4=23.962, r5=0.002` (`r4=23.962 GiB`, others `0.002 GiB`), `same_engine_pids=True`, `resets=0→0`, `orphans=0`.

| SSE Vision Probe | HTTP | `X-Arcane-Vision-Cached` | Rows / Chunks | Encode (ms) | `arrival_to_fed_ms` | `ttft_ms` | Answer |
|---|---:|---|---|---:|---:|---:|---|
| `VIS1` (fresh) | `200` | `0` | `203` / `[63, 70, 70]` | `146.0` | `296.81` | `296.8646` | `Red circle / Blue square / ARCANE-77` |
| `VIS2` (repeat) | `200` | **`1`** | `203` / `[63, 70, 70]` | `None` (hit) | `78.4796` | **`78.5121`** (`3.73x`) | `Red circle / Blue square / ARCANE-77` |

### Two Real `P1` Omni Findings (Zero Source Edits Made)
1. **Duplicate `"tts"` key collision in `/health` (`arcane/serve/universal_server.py:15045,15065`):** Line `15065` (`"tts": tts_helper.metadata() if tts_helper else {"enabled": bool(voice_server)}`) unconditionally overwrites line `15045`'s native tower entry (`"tts": Path(primary_eng.tts).name`), hiding the attached `MiniCPM-o-5_5-tts-F16.gguf` tower.
2. **Managed `b70d` `/v1/realtime` `501 Not Implemented` & `/v1/audio/speech` `400`:** WebSocket upgrade to `/v1/realtime` through `b70d` returned `HTTP/1.1 501 Not Implemented` (no WS proxy in `cli/b70_cli/daemon.py`), and `POST /v1/audio/speech` returned `400` requiring `--tts-helper` instead of driving native `TTS_UNIT`/`TTS_CODES`/`TTS_WAV`.

## Part 2 — `6x B70` `Muse-Glimmer-1.5` `12x3` Multi-Turn (`B70_HOST_CACHE_MB=256`, `reasoning_effort=low`)
- **Config & stability:** `6x TP1` DP (`--slots 4 --ctx 32768 --kv f16 --quality balanced --no-vision --tool-dialect muse_atem`), `capabilities={'host_cache': False, 'wide_cache': '1', 'prefix_ckpt': False}`, `same_engine_pids=True`, `resets=0→0`, `orphans=0`.
- **`fdinfo` VRAM (`r0..r5` GiB):** ready `r0=16.855, r1=16.855, r2=16.855, r3=16.855, r4=16.855, r5=16.855` (`101.130` GiB); post `r0=16.965, r1=16.963, r2=16.963, r3=16.963, r4=16.963, r5=16.963` (`101.780` GiB). `MemAvailable`: `5098.7 / 3374.9 / 1541.4 / 5081.1` MiB.

| Turn | HTTP / PASS / Bleed | Wall (s) | Prompt Toks | Comp Toks | `cached_tokens` / `d_wr` (%) | `mean_ttft_ms` | Replica Balance |
|---|---|---:|---:|---:|---:|---:|---|
| Turn `1` | `12/12` / **`12/12`** / **`0`** | `8.41` | `71,489` | `754` | `10,290` (`14.4%`) | `6,361.8` | `[2, 2, 2, 2, 2, 2]` |
| Turn `2` | `12/12` / **`12/12`** / **`0`** | `12.37` | `122,812` | `692` | `29,072` (`23.7%`) | `9,277.5` | `[4, 4, 4, 4, 4, 4]` |
| Turn `3` | `12/12` / **`12/12`** / **`0`** | `20.05` | `174,026` | `1,272` | `27,393` (`15.7%`) | `14,103.5` | `[6, 6, 6, 6, 6, 6]` |

### Muse `6x TP1` vs DeepSeek-V4.1 `EP6` (`51c27a07ec`) Multi-Turn Prefix-Cache Comparison

| Engine | Workload | `capabilities` | T1 / T2 / T3 Restore % | Key Mechanism / `v2.12` Win |
|---|---|---|---|---|
| DeepSeek-V4.1 `EP6` (`51c27a07ec`) | `8x3` (`~8K→16K→24K`), `24/24 PASS` | `wide_cache=1, host_cache=false, prefix_ckpt=false` | `13.4% / 8.3% / 5.7%` | Restored only global shared system+tools prefix (`~1,398t/user`) |
| Muse `6x TP1` (this wave) | `12x3` (`~6K→10.2K→14.5K`), `36/36 PASS` | `wide_cache=1, host_cache=false, prefix_ckpt=false` | `14.4% / 23.7% / 15.7%` | **Same-replica hits restored `100%` of prior turn** (`muse_07_t2` `5,950t`, `muse_09_t2` `5,972t` → **`1.67x`** TTFT; `muse_06_t3` `10,243t` → **`2.21x`** TTFT!); cross-replica round-robin fell back to `1,715t` shared prefix → **sticky DP routing is a high-ROI `v2.12` Python win!** |

## Hygiene
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`; validated with `tools/v211_receipt_audit.py --strict`.
