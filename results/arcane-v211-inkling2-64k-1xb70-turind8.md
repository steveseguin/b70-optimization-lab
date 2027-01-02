# `1× B70` (`card0`) `Inkling-2-Mini` `58K–64K` Coding E2E & Complete 3-Way Flagship Matrix

- **Wave:** `turind8-1xb70-inkling2-64k-longctx-coding-e2e`
- **Host / Topology:** `steve-TURIND8-2L2T` dedicated **`1× Intel Arc Pro B70 32 GiB`** (`card0` / `renderD128` / `pci-0000:03:00.0`, `ZE_AFFINITY_MASK=0`)
- **Stack:** `universal_server.py @ 7d5f6ff3b6` (`python3 -I -B`, clean `env -i`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`, zero compiles, zero local lab edits)
- **Model:** `Inkling-2-Mini-UD-IQ4_XS` + `DFlash-2 k=7` (`kv=f16` fallback, `ctx=65536`, `B70_HOST_CACHE_MB=4096`, `INK_SNAP_MAX_MB=4096`)
- **Run Time:** `127.54 s` (`56.55 s` load, `SIGTERM 0.715 s`, `0` orphans, `0` leaks, **`0` GPU faults**)

## Complete 3-Way `1× B70` `57K–59K` Large-Repo Coding Matrix (`ctx=65536`, `0` Faults!)

| Metric | `Qwen4-35B-A3B + DBlaze-V4` (`5388283a`) | `Muse-Glimmer-1.5 + DFlash-2 k=15` (`86b08401`) | `Inkling-2-Mini + DFlash-2 k=7` (*this run*) |
|---|---:|---:|---:|
| Load / Peak `fdinfo` VRAM | `14.01 s` / `20.867 GiB` | **`7.54 s` / `16.551 GiB`** | `56.55 s` / `21.963 GiB` |
| VRAM Growth (`0 → ~58K`) | `+0.603 GiB` (`q8_0`) | **`+0.122 GiB` (`q8_0`)** | `+1.932 GiB` (`f16`) |
| `58K` Host-Cache / Snap Entry | `~684 MiB`/entry (`HC=2048`) | **`~465 MiB`/entry (`HC=4096`)** | `2,047.0 MiB` (`~36.2 KiB/pos`) |
| `T1` cold (`pt` / TTFT) | **`58,322` / `7,043.1 ms`** | `56,797` / `34,494.8 ms` | `57,853` / `53,058.7 ms` |
| `T2` warm (`cached %` / restore) | **`99.81%` / `110.3 ms`** | `99.74%` / **`74.4 ms`** | `99.71%` / `198.0 ms` |
| `T2` TTFT (speedup vs `T1`) | **`617.1 ms` (`11.41×`)** | **`620.8 ms` (`55.57×`)** | `3,513.8 ms` (`15.10×`) |
| Warm Decode (`t/s`) | **`478.31` (`T2`, `96.1%`)** | **`420.70` (`T2`, `AL=13.85`)** | `223.34` (`T3` genuine) |
| `T2` `ShardAllocator` AST | **`24/24` PASS** | **`24/24` PASS** | FAIL (cut @ `max_tokens=384`) |
| `T3` warm (`cached %` / TTFT) | **`99.81%`** / `954.7 ms` | `99.54%` / **`718.8 ms`** | `99.69%` / `2,165.8 ms` (`24.50×`) |
| `T3` `report_defect` exact | FAIL (no `"name"` key) | **`PASS` (`0` leaks)** | FAIL (`args={}`, `0` leaks) |
| Anthropic `/v1/messages` | **`5/5` PASS** | **`5/5` PASS** | **`5/5` PASS** |
| Codex `/v1/responses` | `2/4` | **`4/4` PASS** | **`4/4` PASS** |

> **Clear 1× B70 Winner by Use Case:** **`Muse-Glimmer-1.5` (`k=15`)** = best overall end-to-end reliability & smallest VRAM (`12/12`, `16.55 GiB` peak, `55.57×` TTFT, `420.7 t/s`); **`Qwen4-35B-A3B-XeBit4`** = fastest cold prefill (`7.04 s` @ `58.3K`) & fastest decode (`478.31 t/s`); **`Inkling-2-Mini`** = `9/9` Anth+Codex spotless, `24.50×` `T3` TTFT, needs **`max_tokens>=1024`** for long coding turns.

## `Inkling-2-Mini` `58K` Detailed Results

- **Snapshots (`B70_HOST_CACHE_MB=4096, INK_SNAP_MAX_MB=4096`):** `T1` `57,853` pos (`2,047.0 MiB`, `0.459 s`) → `T2` restored `57,853/58,022` in **`0.198 s`**, kept `2,052.3 MiB` (`0.551 s`) → `T3` restored `58,022/58,203` in **`0.198 s`**, kept `2,058.0 MiB` (`0.518 s`).
- **DFlash-2 `k=7`:** `T1` `130/233` (`55.8%`, `AL=3.55`), `T2` `280/543` (`51.6%`, `AL=4.04`), `T3` `196/375` (`52.3%`, `AL=3.13`).
- **OpenAI `58K` honest notes:** `T1` (`966.21 t/s` / `187.33 ms`) & `T2` (`1,341.18 t/s` / `285.57 ms`) were SSE flush-buffered; `T3` (`223.34 t/s` / `1,347.72 ms`) is genuine streaming decode. `T2` truncated mid-`__init__` at `max_tokens=384` (`finish_reason='length'`, hidden internal thinking); `T3` returned `report_defect({})`.
- **Anthropic `5/5` & Codex `4/4`:** ALL passed (`th=0` disabled, `th=1` `'391'`, `3/3` spotless `['tool_use']`, `ARC-8821` `606.52 ms`, SSE `1,016.10 ms` TTFT, `wire/seq/exact=True`, **`0` raw tag leaks**).

## Hygiene

- `total_process_elapsed_s=127.54 s` | `mem_before=13,521.6` / `mem_min=11,008.3` / `mem_after=13509.9 MiB` | `swap_after=36864.0 MiB`
- `SIGTERM 0.715 s` (`rc=0`, `0` orphans), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (baseline `i=7c22b5`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
