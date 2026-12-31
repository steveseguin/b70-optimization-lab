# `1× B70` (Card 4) `LFM2.5-24B-A2B-Q8_0 + DSpark-F16 (spec=5)` `#805` Long-Context Coding Ladder (`32K` & `64K`)

- **Wave:** `turind8-lfm25-24b-card4-longctx-805`
- **HEAD commit:** `047e5d5ee9ac1ba14556404fe38509887f27ed32` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Card 4 ONLY (`r4=25.237 GiB` at load → `25.841 GiB` post-`64K`, `+0.604 GiB` VMM paged KV commit; `r0..r3, r5` flat at `0.002 GiB`)
- **Key Findings:**
  - **`4/6` PASS (`T1` + `T2` at both `32K` and `64K`, `24/24` AST `PASS` on both `T2` turns, `rsn=0` on all `6/6` turns).**
  - **`host_cache=off` with DSpark (`cached=0%` on all warm turns):** `arcane/src/models/lfm3_graph.hpp:875-880,997-1001` disables host prefix caching whenever `dspark_k_ > 0` because snapshots hold target KV only and restoring target KV without DSpark draft KV would leave the drafter behind `cur_pos`.
  - **`0/2` `T3` structured `tool_calls`:** `32k_T3` hit a degenerate `<|tool_call_start|><|tool_call_index>N</|tool_call_end|>` loop (`ct=1024`, `finish_reason=length`, `tool_calls=[]`), while `64k_T3` emitted the exact active defect fields as plain text (`DEFECT=... FILE=... SYMBOL=... SEVERITY=P1 SUMMARY=...`, `finish_reason=stop`, `tool_calls=[]`).
  - **Prefill scales superlinearly at `64K` (`760.2` → `415.8 tok/s`):** `32K` cold `T1` (`28,200` pt) took `37.1 s` vs `64K` cold `T1` (`55,029` pt) at `132.3 s`.

## `32K` & `64K` Results (`ctx=65536`, `kv=q8_0`, `spec=5`, `B70_HOST_CACHE_MB=2048` → `host_cache=off`)

| Rung | Turn | `pt` | `cached` (`%`) | TTFT (`ms`) | Prefill (`t/s`) | Speedup vs `T1` | Decode (`t/s`) | `ct` | Finish / Verdict | `rsn` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`32K`** | `T1` cold audit | `28,200` | `0` (`0.0%`) | `37,094.9` | `760.2` | `1.00×` | `29.31` | `39` | `stop` / **PASS** | `0` |
| **`32K`** | `T2` `ShardAllocator` | `28,424` | `0` (`0.0%`) | `37,382.1` | `760.4` | `0.99×` | `66.39` | `174` | `stop` / **`24/24` AST PASS** | `0` |
| **`32K`** | `T3` `report_defect` | `28,716` | `0` (`0.0%`) | `62,463.3` | `459.7` | `0.59×` | *withheld* (`0.07 ms` burst) | `1024` | `length` / **FAIL** (`<|tool_call_index>` loop) | `0` |
| **`64K`** | `T1` cold audit | `55,029` | `0` (`0.0%`) | `132,336.1` | `415.8` | `1.00×` | `8.43` | `37` | `stop` / **PASS** | `0` |
| **`64K`** | `T2` `ShardAllocator` | `55,251` | `0` (`0.0%`) | `133,824.5` | `412.9` | `0.99×` | `26.00` | `174` | `stop` / **`24/24` AST PASS** | `0` |
| **`64K`** | `T3` `report_defect` | `55,541` | `0` (`0.0%`) | `135,332.8` | `410.4` | `0.98×` | `16.30` | `69` | `stop` / **FAIL** (plain text, `tool_calls=[]`) | `0` |

## Engine Log Proof (`host_cache=off` with DSpark)

```text
[LFM3] VMM Paged KV active (reserved=640.00 MiB VA, physical=0.00 MiB, page=2 MiB) on card 4
[LFM3] DSpark drafter <PATH> on card 4: k=5 p_min=0.000 draft_mib=1337.6 target_kv=q8_0 host_cache=off
[b70_engine] Loaded LFM2.5-24B-A2B (arch=lfm2moe MoE 64x4, L=40, E=2048, FF=11776, H=32/0, HD=64, V=128000) on card(s) 4 [0000:a3:00.0] (TP=1) | ctx=65536 slots=1 kv=q8_0 kv_layout=q8_0 mode=balanced mtp=0 spec=dspark(k=5) | VRAM=25.15 GiB | 11.46s
[universal_server] Ready: lfm2.5-24b-a2b-q8-0 (lfm2moe, mode=balanced, kv=q8_0, wire=f32, mtp=dspark(k=5), slots=1 [single-slot], replicas=1 [4], tok=native) on http://127.0.0.1:49011
```

Source code confirmation: `arcane/src/models/lfm3_graph.hpp:875-880` (`if (dspark_k_ == 0) hc.init("LFM3", 1);`) and `arcane/src/models/lfm3_graph.hpp:997-1001` (`hc.cache.configure(false, 0);`).

## `T3` Tool-Call Failure Snippets (Verbatim, Scrubbed)

### `32k_T3` (`finish_reason=length`, `ct=1024`, `tool_calls=[]`)
```text
<|tool_call_start|>
<|tool_call_index>0
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>1
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>2
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>3
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>4
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>5
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>6
</|tool_call_end|>
<|tool_call_start|>
<|tool_call_index>7
</|tool_call_end|>
<|tool_call_start|>
<|tool_c
```

### `64k_T3` (`finish_reason=stop`, `ct=69`, `tool_calls=[]`)
```text
DEFECT=ERR-64K-8823-QUASAR FILE=arcane/src/runtime/kv_ring_07.cpp SYMBOL=commit_prefix_span_64k SEVERITY=P1 SUMMARY=active defect ERR-64K-8823-QUASAR in arcane/src/runtime/kv_ring_07.cpp
```

## Hygiene & Memory

- `load_s=13.18 s` | `total_process_elapsed_s=574.73 s` | `same_engine_pids=True`
- `mem_avail_before=5,220.2 MiB` | **`mem_avail_min=4,536.5 MiB`** | `mem_avail_after=7,464.1 MiB` | `swap_free_after=22,111.1 MiB`
- `SIGTERM 0.864 s`, `rc=0`, `orphans=0`; `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
