# `1× B70` (Card 4) `MiniCPM-o 5.5` `HC=2048` `24K` Cache Probe & `/v1/realtime` Omni Smoke

- **Wave:** `turind8-minicpm-o55-realtime-omni-and-kv-probe`
- **Server:** `universal_server.py` @ `906b552163` (HEAD `396c53f639`) driving shipped `arcane-v2.11-universal` `bin/arcane` under clean `env -i`
- **Elapsed:** `57.28 s` | **`journal_fault_delta=0`** | `orphans=0`

## Part 1: Exact `24K` Host-Cache Snapshot Probe (`B70_HOST_CACHE_MB=2048`, `kv=q8_0`)

| Step | `pt` | `cached` | TTFT (`ms`) | Engine `VmRSS` (`MiB`) | Delta vs Ready (`MiB`) |
|---|---:|---:|---:|---:|---:|
| Ready (`load=10.21 s`) | `—` | `—` | `—` | `215.1` | `0.0` |
| `T1` cold | `23,531` | `0` | `5,833.39` | `866.6` | **`+651.5`** |
| `T2` follow-up | `23,586` | **`0 (0.0%)`** | `5,858.54` (`1.00×`) | `1481.4` | **`+1266.3`** |

- **Smoking gun for AI-5090:** `MiniCPM-o 5.5` **allocated `~615–652 MiB` host RAM per `24K` snapshot** (`+1,266.3 MiB` across 2 turns — exceeding `HC=1024`!), **yet** `T2` still returned `cached=0 (0.0%)` inside `HC=2048` (`x_arcane_prefix_restored='0'`), whereas short `356`-token prompts hit `100%` in `396c53f639`. Check `qwen35moe` `24K` host-cache lookup/restore!
- **`Catalog.cs` note:** budget **`B70_HOST_CACHE_MB >= 2048`** for `24K` MiniCPM-o 5.5 multi-turn once the restore bug is fixed (`~615–652 MiB`/snapshot).

## Part 2: `/v1/realtime` WebSocket Omni Smoke (`--vision`, `--kv f16`, `HC=512`)

- **Load / VRAM:** `READY in 28.21 s`, **`21.471 GiB`** `fdinfo` (`128 MiB` `picture_slab_`, `1,288 MiB` vision encoder, `kv=f16`).
- **Result:** **`HTTP/1.1 501 Not Implemented`** on WebSocket upgrade (`ws://127.0.0.1:<port>/v1/realtime`).
- **Exact root cause (`universal_server.py`):**
  - `_has_native_omni_towers` (`line 16362`) requires **all 4 towers** (`--vision`, `--audio`, `--tts`, `--token2wav`).
  - `supports_omni_video` (`line 5437`) requires `vision=1` + `vision_framing=minicpmo5` + wired session-bound callbacks (`#796`), which returned `False` on shipped `v2.11` `bin/arcane`.
- **Follow-up ready:** TurinD8 has all 4 tower directories (`vision/` `1.1G`, `audio/` `602M`, `tts/` `803M`, `token2wav-gguf/` `876M`) on NVMe for a full-4-tower `/v1/realtime` WS smoke once requested.

## Hygiene

- `mem_before=4,312.8` / `mem_min=2,485.2` / `mem_after=3,870.6 MiB` | `swap_after=22,256.3 MiB`
- `SIGTERM` Part 1 `0.314 s` (`0` orphans between parts) / Part 2 `0.664 s` (`0` orphans), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
