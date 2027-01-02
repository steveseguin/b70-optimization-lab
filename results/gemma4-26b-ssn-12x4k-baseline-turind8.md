# Linux `1× B70` BEFORE Baseline: `Gemma-4-26B-A4B-it-UD-Q8_K_XL` SSN (`12×1K` / `10×4K` / `12×4K`)

- **Wave:** `turind8-gemma4-ssn-12x4k-linux-baseline`
- **Host / GPU:** `steve-TURIND8-2L2T`, single **`Intel Arc Pro B70 32 GiB`** (`0000:03:00.0`, `level_zero:0`, `renderD129`, `ZE_AFFINITY_MASK=0`; `fdinfo` strictly filtered to `drm-driver=xe` & `drm-pdev=0000:03:00.0`)
- **Stack:** shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`) + `universal_server.py @ 3c0d6f22ed` (`python3 -I -B`, clean `env -i`, `B70_HOST_CACHE_MB=1024`, zero compiles, zero local lab edits)
- **Model:** `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` (`kv=q8_0`, `mode=balanced`, staged from HDD to NVMe temp file for repeatable timing, deleted post-run)

## Summary vs Win11 AI-5090 Reference

| Arm | Linux `1× B70` `v2.11` (*this run*) | Win11 `1× B70` Arcane (coord. ref) | Win11 `llama.cpp` Vulkan+MTP (coord. ref) |
|---|---|---|---|
| **`12×1K`** (`ctx=1024`) | **`12/12` OK**, `27.25 → 27.39 GiB` (static KV), **`114.49 / 115.58 t/s`**, TTFT `4.95–6.21 s` / `4.83–6.08 s` | `236.6 t/s` | `189.3 t/s`, `~28.9 GiB`, `0.74–0.89 s` flat |
| **`10×4K`** (`ctx=4096`) | **`0/10` (`HTTP 502`)**, `26.16 →` **`29.651 GiB`**, `VMM device VRAM reserve exceeded` (`17.50 s`, `35,028` pt) | `185.2 t/s`, `9.06 s` last TTFT | `—` |
| **`12×4K`** (`ctx=4096`) | **`0/12` (`HTTP 502`)**, `26.21 →` **`29.651 GiB`**, `VMM device VRAM reserve exceeded` (`14.17 s`, `42,082` pt) | `OOM` | `—` |

## Detailed Linux `1× B70` Measurements

### Arm 1 — `12×1K` (`--slots 12 --ctx 1024`, `max_tokens=128`, `load_s=22.84 s`)
- Engine log: `[Gemma4] unaligned wide KV stride; using static KV` (`VRAM=27.15 GiB`, `fdinfo=27.254 → 27.386 GiB`).
- **`wave1_cold`:** `12/12` HTTP `200` (`err=0`), `wall_s=13.417 s`, `pt=9,826`, `ct=1,536`, **`agg_output_tok_s=114.49 t/s`** (`agg_input_tok_s=732.38 t/s`)
  - TTFT `min / med / p95 / p99 / max`: **`4,954.51 / 5,742.28 / 6,176.10 / 6,201.78 / 6,208.20 ms`**
  - Sorted per-slot TTFT (`ms`): `[4954.51, 5085.73, 5215.85, 5359.4, 5515.48, 5666.3, 5818.26, 5976.92, 6034.44, 6091.87, 6149.84, 6208.2]`
- **`wave2_steady`:** `12/12` HTTP `200` (`err=0`), `wall_s=13.290 s`, `pt=9,826`, `ct=1,536`, **`agg_output_tok_s=115.58 t/s`** (`agg_input_tok_s=739.37 t/s`)
  - TTFT `min / med / p95 / p99 / max`: **`4,825.98 / 5,613.18 / 6,050.77 / 6,076.25 / 6,082.62 ms`**
  - Sorted per-slot TTFT (`ms`): `[4825.98, 4955.47, 5095.1, 5231.57, 5371.77, 5533.8, 5692.55, 5852.1, 5909.69, 5967.2, 6024.72, 6082.62]`
- *(All 12 slots used unique `~819`-token chat histories with zero cross-slot prefix sharing, spending `~4.8–6.2 s` in prefill before decode.)*

### Arm 2 — `10×4K` (`--slots 10 --ctx 4096`, `max_tokens=192`, `load_s=22.44 s`)
- Booted cleanly with VMM Paged KV (`VRAM=26.05 GiB`, `fdinfo_ready=26.162 GiB`).
- Under 10 simultaneous unique prompts (`3,460–3,598` tok/slot, **`35,028` total prompt tokens**), `fdinfo` peaked at **`29.651 GiB`** (`+3.489 GiB` VMM KV pages) and returned **10/10 clean `HTTP 502`** in `17.497 s`:
  `Unexpected slot-chunk reply: '@@ERR failed WC: VMM device VRAM reserve exceeded'`

### Arm 3 — `12×4K` (`--slots 12 --ctx 4096`, `max_tokens=192`, `load_s=22.44 s`)
- Booted cleanly with VMM Paged KV (`reserved=5,280.00 MiB VA`, `VRAM=26.10 GiB`, `fdinfo_ready=26.212 GiB`).
- Under 12 simultaneous unique prompts (`3,460–3,598` tok/slot, **`42,082` total prompt tokens**), `fdinfo` hit the **exact same `29.651 GiB` ceiling** and returned **12/12 clean `HTTP 502`** in `14.174 s`:
  `Unexpected slot-chunk reply: '@@ERR failed WC: VMM device VRAM reserve exceeded'`

## Hygiene

- `total_process_elapsed_s=135.33 s` | `mem_before=13469.1` / `mem_min=11771.8` / `mem_after=13463.8 MiB` | `swap_after=36863.7 MiB`
- `SIGTERM`: Arm 1 `0.464 s` (`rc=0`, `0` orphans) | Arm 2 `0.264 s` (`rc=0`, `0` orphans) | Arm 3 `0.564 s` (`rc=0`, `0` orphans)
- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (boot baseline): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
