# `1× B70` (Card 4) Full 4-Tower `MiniCPM-o 5.5` Live `/v1/realtime` WebSocket Omni E2E

- **Wave:** `turind8-minicpm-o55-4tower-realtime-ws-e2e`
- **Server:** `universal_server.py` @ `906b552163` (`python3 -B`, clean `env -i`, HEAD `833a6bb7b3`) driving shipped `arcane-v2.11-universal` `bin/arcane`
- **4-Tower VRAM Breakdown (`ctx=8192`, `kv=f16`, `HC=0`):** **`24.156 GiB`** `fdinfo` (`24.04 GiB` engine log, **`32.02 s`** load)
  - `picture_slab_`: `128 MiB` | `vision`: `1,288 MiB` | `audio`: `687 MiB` | `tts`: `1,000 MiB` | `token2wav`: `1,060 MiB`

## Live `/v1/realtime` WebSocket Omni Results (`1080p` RGB, `shm` Exact Slice Cache)

| Check | Result | Key Details |
|---|---|---|
| WS handshake & `session.created` | **PASS** (`HTTP 101`) | `has_video=True`, default `policy="full"` |
| `session.update` `exact_slice_cache` | **PASS** | `policy="exact_slice_cache"`, `error=None` |
| `session.update` `adaptive_overview` | *normalized* | accepted (`error=None`), returned `policy="adaptive"` |
| `1080p` RGB `frame1` (cold) | **PASS** | **`207.57 ms`**, `committed=True`, `596` tok (`578` rows, `shm`) |
| `1080p` RGB `frame2` (repeat identical) | **PASS** | **`77.47 ms` (`2.68×`!)**, **`9/9` slice cache hits** (`0` misses, `11.14 ms`) |
| `input_video_buffer.request_hd` | **PASS** | `input_video_buffer.hd_requested` (`applied_on_next_frame`) |
| `response.create` | **PASS** | `completed`, `arcane.video_prompt` emitted, `'I am ready to assist you.'` |
| `response.cancel` (idle) | **PASS** | clean `error_code="response_cancel_not_active"` |
| `input_video_buffer.reset` | **PASS** | `input_video_buffer.reset` ack |

## Bonus Catches for AI-5090 / Arcane Desktop

1. **`python3 -I` isolated mode breaks `/v1/realtime` → `HTTP 501` (`universal_server.py:15871`):**
   - `-I` strips the script's directory from `sys.path`, so `_ensure_voice_bridge()` hits `ImportError` on sibling `ws_stdlib`/`realtime_bridge` even with all 4 towers loaded. Running with `python3 -B` (keeping `env -i`) immediately succeeded with `HTTP 101`.
2. **`adaptive_overview` normalizes to `adaptive`:**
   - `session.updated` reports `video.policy="adaptive"` when given `"adaptive_overview"` — worth noting in `ArcaneRealtimeClient.cs`.

## Hygiene

- `load_s=32.02 s` | `total_process_elapsed_s=35.75 s` | `mem_before=4,092.6` / `mem_min=3,419.8` / `mem_after=3,897.8 MiB` | `swap_after=22,256.3 MiB`
- `SIGTERM 0.514 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
