# `1× B70` (Card 4) `LFM2.5-24B-A2B-Q8_0` **PLAIN** (No DSpark, `host_cache=on`) `#805` Ladder — **`4.95×` Prefill & `10.84×` Decode vs DSpark!**

- **Wave:** `turind8-lfm25-24b-card4-plain-warmcache-805` (paired with DSpark receipt `52844b055d`)
- **HEAD commit:** `52844b055d45c29b9de31128ecf0bdba3b06e18c` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Approved RAM Policy (Option a):** pre-launch floor `>= 3.5 GiB`, `B70_HOST_CACHE_MB=1024`, abort if `MemAvailable < 1.5 GiB`. Actual: `mem_before=3,757.6 MiB`, **`mem_min=2,108.6 MiB`**, `mem_after=5,664.3 MiB`, `swap_after=22,111.2 MiB`.
- **Verified Plain Config:** `use_drafter=False`, `has_draft_flag_in_cmdline=false`, `r4=23.931 → 24.535 GiB` (`+0.604 GiB` VMM KV; `r0..r3, r5` flat at `0.002 GiB`). Total elapsed: **`137.03 s`** (vs `574.73 s` with DSpark = **`4.19×` faster**).

## Three Major Findings

1. **Plain `LFM2.5-24B` crushes `DSpark k=5` at `32K–64K`:**
   - `32K` cold prefill TTFT: `37,094.9 ms` → **`10,975.2 ms` (`3.38×` faster)**; decode `T1/T2`: `29.31/66.39` → **`100.65/114.46 t/s` (`3.43×`/`1.72×`)**.
   - `64K` cold prefill TTFT: `132,336.1 ms` → **`26,753.9 ms` (`4.95×` faster)**; decode `T1/T2/T3`: `8.43/26.00/16.30` → **`91.38/93.10/92.08 t/s` (`10.84×`/`3.58×`/`5.65×`)**.
2. **`host_cache=on` logged, YET `cached=0 (0.0%)` on all 4 warm turns:**
   - Engine printed `[LFM3] Host prefix cache enabled (budget=1024 MiB, min_tokens=16, pageable)`, yet `x_arcane_prefix_restored=0` and `cached_tokens=0` on `32k_T2/T3` (`0.99×`/`0.89×` TTFT) and `64k_T2/T3` (`0.99×`/`0.98×` TTFT). Follow-up needed in `arcane/src/models/lfm3_graph.hpp:920,930,1083-1102` and `dense_graph.hpp:58-107`.
3. **`32k_T3` double root cause (DSpark bug + `universal_server.py` parser gap):**
   - Plain `32k_T3` **eliminated** DSpark's `<|tool_call_index>N` loop and emitted the **exact verbatim 5-argument call** wrapped in `<|tool_call_start|>\n<|tool_call_name|>report_defect\n<|tool_call_argument|>{...JSON...}\n<|tool_call_end|>` — which `universal_server.py:992-1044` (`_lfm_function_calls`) dropped to `tool_calls=[]` because it only parses `[fn(key=literal)]` or bare JSON.
   - `64k_T3` emitted the exact same plain-text `DEFECT=ERR-64K-8823-QUASAR...` summary as DSpark (base-model behavior at `64K`).

## `32K` & `64K` Results (Plain vs DSpark `52844b055d`)

| Rung | Turn | `pt` | `cached` | Plain TTFT (`ms`) | DSpark TTFT (`ms`) | Plain/DSpark TTFT | Plain Decode (`t/s`) | DSpark Decode (`t/s`) | Finish / Verdict | `rsn` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`32K`** | `T1` cold audit | `28,200` | `0` (`0.0%`) | **`10,975.2`** | `37,094.9` | **`3.38×`** | **`100.65`** | `29.31` | `stop` / **PASS** | `0` |
| **`32K`** | `T2` `ShardAllocator` | `28,424` | `0` (`0.0%`) | **`11,032.3`** | `37,382.1` | **`3.39×`** | **`114.46`** | `66.39` | `stop` / **`24/24` AST PASS** | `0` |
| **`32K`** | `T3` `report_defect` | `28,716` | `0` (`0.0%`) | **`12,268.1`** | `62,463.3` | **`5.09×`** | *withheld* (`8.62 ms` burst) | *withheld* | `stop` / **FAIL** (unparsed exact XML call) | `0` |
| **`64K`** | `T1` cold audit | `55,029` | `0` (`0.0%`) | **`26,753.9`** | `132,336.1` | **`4.95×`** | **`91.38`** | `8.43` | `stop` / **PASS** | `0` |
| **`64K`** | `T2` `ShardAllocator` | `55,251` | `0` (`0.0%`) | **`27,041.2`** | `133,824.5` | **`4.95×`** | **`93.10`** | `26.00` | `stop` / **`24/24` AST PASS** | `0` |
| **`64K`** | `T3` `report_defect` | `55,541` | `0` (`0.0%`) | **`27,254.7`** | `135,332.8` | **`4.97×`** | **`92.08`** | `16.30` | `stop` / **FAIL** (plain text, `tool_calls=[]`) | `0` |

## Engine Log Proof (`host_cache=on`, no DSpark)

```text
[LFM3] VMM Paged KV active (reserved=640.00 MiB VA, physical=0.00 MiB, page=2 MiB) on card 4
[LFM3] Host prefix cache enabled (budget=1024 MiB, min_tokens=16, pageable)
[b70_engine] Loaded LFM2.5-24B-A2B (arch=lfm2moe MoE 64x4, L=40, E=2048, FF=11776, H=32/0, HD=64, V=128000) on card(s) 4 [0000:a3:00.0] (TP=1) | ctx=65536 slots=1 kv=q8_0 kv_layout=q8_0 mode=balanced mtp=0 | VRAM=23.85 GiB | 10.90s
[universal_server] Ready: lfm2.5-24b-a2b-q8-0 (lfm2moe, mode=balanced, kv=q8_0, wire=f32, mtp=0, slots=1 [single-slot], replicas=1 [4], tok=native) on http://127.0.0.1:41013
```

## Plain `T3` Outputs (Verbatim, Scrubbed)

### `32k_T3` (`finish_reason=stop`, `ct=117`, `tool_calls=[]`)
```text
<|tool_call_start|>
<|tool_call_name|>report_defect
<|tool_call_argument|>{"file_path": "arcane/src/runtime/kv_ring_03.cpp", "symbol": "evict_oldest_slot_32k", "error_code": "ERR-32K-7419-ORBIT", "severity": "P1", "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp"}
<|tool_call_end|>
```

### `64k_T3` (`finish_reason=stop`, `ct=69`, `tool_calls=[]`)
```text
DEFECT=ERR-64K-8823-QUASAR FILE=arcane/src/runtime/kv_ring_07.cpp SYMBOL=commit_prefix_span_64k SEVERITY=P1 SUMMARY=active defect ERR-64K-8823-QUASAR in arcane/src/runtime/kv_ring_07.cpp
```

## Hygiene

- `load_s=12.69 s` | `total_process_elapsed_s=137.03 s` | `same_engine_pids=True` | `SIGTERM 0.864 s` (`rc=0`, `orphans=0`)
- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
