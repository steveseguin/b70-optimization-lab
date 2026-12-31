# `1× B70` (`card0`) `Muse-Glimmer-1.5-30B-INT4 + DFlash-2 k=15` `57K–64K` Coding E2E

- **Wave:** `turind8-1xb70-muse-glimmer-64k-longctx-coding-e2e`
- **Host / Topology:** `steve-TURIND8-2L2T` dedicated **`1× Intel Arc Pro B70 32 GiB`** (`card0` / `renderD128` / `pci-0000:03:00.0`, `ZE_AFFINITY_MASK=0`)
- **Stack:** `universal_server.py @ 7d5f6ff3b6` (`python3 -I -B`, clean `env -i`, `B70_HOST_CACHE_MB=4096`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`, zero compiles, zero local lab edits)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K` + `DFlash-2` (**NO `--dflash-spec` → native default `k=15`!**, `kv=q8_0`, `ctx=65536`, `mode=balanced`)
- **Verdict:** **`12/12` PERFECT PASS (`55.03 s` total, `16.551 GiB` peak VRAM, `0` evictions, `0` leaks, `0` GPU faults!)**

## Head-to-Head: `Muse 21K (k=7)` vs `Muse 57K (k=15)` vs `Qwen4 58K (spec=7)`

| Metric | `Muse 21K` (`a97ca1aa`, `k=7`) | `Muse 57K` (*this run*, **`k=15`**) | `Qwen4 58K` (`5388283a`, `spec=7`) |
|---|---:|---:|---:|
| Load / Peak `fdinfo` VRAM | `8.03 s` / `16.210 GiB` | **`7.54 s` / `16.551 GiB` (`15.2+ GiB` FREE)** | `14.01 s` / `20.867 GiB` |
| `T1` cold (`pt` / TTFT) | `20,976` / `12,287.9 ms` | **`56,797` / `34,494.8 ms`** | **`58,322` / `7,043.1 ms`** |
| `T2` warm (`cached %` / TTFT / speedup) | `98.99%` / `395.4 ms` (`31.07×`) | **`99.74%` / `620.8 ms` (`55.57×`)** | **`99.81%` / `617.1 ms` (`11.41×`)** |
| `T2` decode / DFlash-2 / AST | `200.10 t/s` / `k=7` / `24/24` | **`420.70 t/s` (`85.6%`, `AL=13.85`!) / `24/24`** | **`478.31 t/s` (`96.1%`, `AL=7.73`) / `24/24`** |
| `T3` warm (`cached %` / TTFT / decode) | `98.72%` / `455.9 ms` / `176.1 t/s` | **`99.54%` / `718.8 ms` / `386.76 t/s`** | `99.81%` / `954.7 ms` / *withheld* |
| `T3` `report_defect` exact | **PASS** | **`PASS` (`0` leaks)** | FAIL (missing `"name"`) |
| Anthropic `/v1/messages` | `4/5` (`th` ignored) | **`5/5` PASS (`th=0` disabled)** | **`5/5` PASS** |
| Codex `/v1/responses` | `3/4` (`effort=none` ignored) | **`4/4` PASS (`ARC-8821`, `106.8 ms` SSE)** | `2/4` |
| Host-cache evictions | `14` (`HC=1024`) | **`0` (`HC=4096`)** | `4` (`HC=2048`) |

## Exact `57K` KV & Host-Cache Footprint (`[Muse-HC]`, `max_bytes=4,294,967,296`)

- `T1` (`pos=56,896`, `eval=56,797`): `keep_ms=143.96`, `finish_keep_ms=139.50`, `entries=2`, **`used_bytes=974,823,712` (`929.7 MiB` → `~464.8 MiB`/entry)**, `evictions=0`.
- `T2` (`pos=57,123`, **`restored=56,797`**): **`restore_ms=74.40 ms`**, `eval=146`, `entries=4`, `used_bytes=1,952,285,280` (`1,861.8 MiB`), `hits=1`, `evictions=0`.
- `T3` (`pos=57,387`, **`restored=56,943`**): **`restore_ms=74.44 ms`**, `eval=265`, `entries=6`, **`used_bytes=2,933,487,936` (`2,797.6 MiB`)**, `hits=2`, `evictions=0`.
- **DFlash-2 `k=15` telemetry:** `T1` `84/225` (`37.3%`, `AL=6.60`), **`T2` `167/195` (`85.6%`, `AL=13.85`, `13` steps in `425.48 ms` = `~32.7 ms/step`!)**, **`T3` `164/225` (`72.9%`, `AL=11.93`, `15` steps in `460.23 ms`!)**.
- **SSE buffering note:** `T1` (`871.19 t/s` over `112.49 ms` for `99` tok) is inflated by SSE flush buffering inside `ttft_ms=34,494.79 ms`; `T2` (`420.70 t/s`) and `T3` (`386.76 t/s`) match actual `DFlash-2 k=15` step timing (`~31–33 ms/step`).

## Hygiene

- `total_process_elapsed_s=55.03 s` | `mem_before=13,530.2` / `mem_min=9,815.5` / `mem_after=13521.4 MiB` | `swap_after=36864.0 MiB`
- `SIGTERM 0.714 s` (`rc=0`, `0` orphans), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (baseline `i=7c22b5`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
