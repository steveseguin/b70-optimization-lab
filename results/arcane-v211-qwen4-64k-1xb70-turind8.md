# `1× B70` (`card0`) `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` `58K–64K` Coding E2E

- **Wave:** `turind8-1xb70-qwen4-64k-longctx-coding-e2e`
- **Host / Topology:** `steve-TURIND8-2L2T` dedicated **`1× Intel Arc Pro B70 32 GiB`** (`card0` / `renderD128` / `pci-0000:03:00.0`, `ZE_AFFINITY_MASK=0`)
- **Stack:** `universal_server.py @ 7d5f6ff3b6` (`python3 -I -B`, clean `env -i`, `B70_HOST_CACHE_MB=2048`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`, zero compiles, zero local lab edits)
- **Model:** `Qwen4-35B-A3B-XeBit4` + `DBlaze-V4` (`spec=7`, `kv=q8_0`, `ctx=65536`, `mode=balanced`)
- **Run Time:** **`29.02 s` total** (`14.01 s` load, `SIGTERM 0.464 s`, `0` orphans, `0` GPU faults)

## Headline: `24K` (`ctx=32768`) vs `58K–59K` (`ctx=65536`) on `1× B70`

| Metric | `24K` Baseline (`3fc84dced2`, `HC=1024`) | `58K–59K` (*this run*, `card0`, `HC=2048`) |
|---|---:|---:|
| Load / `READY` `fdinfo` VRAM | `14.01 s` / `20.206 GiB` | **`14.01 s` / `20.264 GiB`** |
| Peak `fdinfo` VRAM @ `58.8K` | `—` | **`20.867 GiB` (`+0.603 GiB`, `~11 GiB` FREE!)** |
| `T1` cold (`pt` / TTFT / decode) | `~24K` / `3,089.3 ms` | **`58,322` / `7,043.1 ms` / `211.22 t/s`** |
| `T2` warm (`cached %` / TTFT / speedup) | `99.24%` / `344.5 ms` (`8.97×`) | **`99.81%` / `617.1 ms` (`11.41×`, `110.3 ms` restore)** |
| `T2` decode / DBlaze-V4 / AST | `472.53 t/s` / `—` / `24/24` | **`478.31 t/s` / `96.1%` kept (`AL=7.73`) / `24/24` PASS** |
| `T3` warm (`cached %` / TTFT / speedup) | `99.50%` | **`99.81%` / `954.7 ms` (`7.38×`, `110.5 ms` restore)** |
| `T3` tool call | `PASS` | `FAIL` (raw `<tool_call>` JSON missing `"name"` key) |

## Exact `60K` KV & Host-Cache Footprint

- **Hybrid architecture (`config.json`):** `40` trunk layers = **`10` `full_attention` + `30` `linear_attention` (GDN)** (`H_kv=2`, `HD=256`).
- **Theoretical `q8_0` KV only:** `10 × 2 × 256 × 2 × (34/32) = 10,880 B/tok` → **`604.6 MiB` @ `58,322` tok** (`622.6 MiB` @ `60,000` tok) — **`12.8×` smaller per token than dense `Qwen3.8-27B`** (`139,264 B/tok`).
- **Observed `[Qwen4-HC]` (`max_bytes=2,147,483,648` = `2,048 MiB`):**
  - `T1`: `prefill_eval=58322`, `prefill_keep_ms=201.703`, `finish_keep_ms=200.660`, `entries=2`, **`used_bytes=1,434,607,744` (`1,368.1 MiB` → `~684.1 MiB`/entry)**
  - `T2`: `prefill_restored=58363`, `prefill_eval=112`, **`prefill_restore_ms=110.279`**, `entries=2`, `used_bytes=1,439,614,464` (`1,372.9 MiB`), `hits=1`
  - `T3`: `prefill_restored=58645`, `prefill_eval=111`, **`prefill_restore_ms=110.523`**, `entries=2`, `used_bytes=1,445,266,304` (`1,378.3 MiB`), `hits=2`

## API Compatibility & Open Catch

- **Anthropic `/v1/messages` (`5/5` PASS):** `anth_off` (`th=0`), `anth_on` (`th=1`, `'391'`), `stream_tool_auto`, `stream_tool_forced`, `nonstream_tool_auto` — ALL spotless `['tool_use']`, `exact=True`, `0` stray `</think>`.
- **Codex `/v1/responses` (`2/4` PASS):** `resp_ns_text` (`186.21 ms`, **PASS**), `resp_ns_roundtrip` (`ARC-8821`, `163.28 ms`, **PASS**). `resp_ns_tool` (`['message']`, `116` tok) and `resp_sse_tool` (`cached=257/257`, `wire=True`, `seq=True`, `116` tok) returned plain text.
- **Root-cause catch on OpenAI `T3`:** Qwen4 emitted `<tool_call>` JSON containing **all 5 exact args** but **omitted the outer `"name": "report_defect"` wrapper** (and `<function=report_defect>` XML), so `chatml_qwen` left it as `finish_reason='stop'` raw text (`decode_span_ms=0.0 ms` burst withheld). Flagged for AI-5090.

## Hygiene

- `total_process_elapsed_s=29.02 s` | `mem_before=13,512.8` / `mem_min=10,687.8` / `mem_after=13,503.7 MiB` | `swap_after=36,864.0 MiB`
- `SIGTERM 0.464 s` (`rc=0`, `0` orphans), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (baseline `i=7c22b5`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
