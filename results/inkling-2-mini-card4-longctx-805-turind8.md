# `1× B70` (Card 4) `Inkling-2-Mini-UD-IQ4_XS + DFlash-2` Long-Context Coding Ladder (`#805`)

- **Wave:** `turind8-inkling2-card4-longctx-805`
- **HEAD commit:** `b4715a24370c4c3fc5104c1142b79dad65d3cf2d` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Card 4 only (`r0..r3, r5` idle at `0.002 GiB`), `--slots 1 --ctx 131072 --quality balanced` (`kv=f16`), auto **`dflash2-Inkling-2-Mini-Q8_0.gguf (spec=7)`** active through `120K`, `B70_HOST_CACHE_MB=1024`, byte-identical `tools=[report_defect]` across `T1/T2/T3`.
- **Verdict:** **Completed to `120K` (`7/9` `#805` PASS: `3/3` `T1`, `3/3` `T2` `24/24` AST `PASS`, `1/3` `T3` `CONTRACT_PASS`), `rsn=0` on all `9/9` turns**, **`133.97–195.32 t/s` DFlash-2 decode**, `24.87 GiB` VRAM, `SIGTERM 1.466 s`, `0` orphans, **`journal_fault_delta=0`**.

## `32K` / `64K` / `120K` Results (`reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=1024`)

| Rung | Turn | `pt` | `cached` (`%`) | TTFT (`ms`) | Speedup vs `T1` | Decode (`t/s`) | Finish / Verdict | `bytes` / `rsn` |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`32K`** | `T1` | `31,680` | `0` (`0.0%`) | `27,092.0` | `1.00×` | `195.32` | `stop` / **PASS** | `93 B` / `0` |
| **`32K`** | `T2` | `31,944` | `0` (`0.0%`) | `27,364.8` | `0.99×` | `190.86` | `stop` / **AST PASS (24/24)** | `595 B` / `0` |
| **`32K`** | `T3` | `32,297` | `0` (`0.0%`) | `27,778.8` | `0.98×` | `181.30` | `tool_calls` / **FAIL (`tool_args={}`)** | `0 B` / `0` |
| **`64K`** | `T1` | `63,740` | `0` (`0.0%`) | `61,772.5` | `1.00×` | `183.96` | `stop` / **PASS** | `95 B` / `0` |
| **`64K`** | `T2` | `64,003` | `0` (`0.0%`) | `62,160.9` | `0.99×` | `167.33` | `stop` / **AST PASS (24/24)** | `595 B` / `0` |
| **`64K`** | `T3` | `64,357` | `0` (`0.0%`) | `62,686.1` | `0.99×` | `148.62` | `tool_calls` / **CONTRACT_PASS** | `0 B` / `0` |
| **`120K`** | `T1` | `119,569` | `0` (`0.0%`) | `140,611.8` | `1.00×` | `133.97` | `stop` / **PASS** | `95 B` / `0` |
| **`120K`** | `T2` | `119,832` | `0` (`0.0%`) | `140,937.7` | `1.00×` | `138.76` | `stop` / **AST PASS (24/24)** | `595 B` / `0` |
| **`120K`** | `T3` | `120,184` | `0` (`0.0%`) | `141,604.8` | `0.99×` | `136.90` | `tool_calls` / **FAIL (`tool_args={}`)** | `0 B` / `0` |

## Two Actionable Engine Findings

1. **`INK_SNAP_MAX_MB` blocks all `32K–120K` snapshots under `kv=f16` (`cached=0%`):**
   - Worker log explicitly recorded every turn as `not kept (... MiB exceeds INK_SNAP_MAX_MB)`:
     - `32K`: `1,229.0 / 1,237.3 / 1,248.3 MiB`
     - `64K`: `2,231.0 / 2,239.2 / 2,250.3 MiB`
     - `120K`: `3,975.9 / 3,984.1 / 3,995.1 MiB`
   - Because `Inkling-2-Mini` runs `kv=f16` (even in `balanced` mode), snapshots exceed the `1,024 MiB` cap and force cold prefill on every turn (`27.1–27.8 s` @ `32K`, `61.8–62.7 s` @ `64K`, `140.6–141.6 s` @ `120K`). Quantized KV (`q8`/`fp4`) or a higher `INK_SNAP_MAX_MB` cap would unlock major warm TTFT speedups.
2. **`T3` `report_defect` `tool_args={}` on `32K` & `120K` (vs exact match on `64K`):**
   - `64k_T3` returned `tool_name='report_defect'` with all 5 `expected_tool` arguments matching verbatim (`CONTRACT_PASS`, `ct=236`).
   - `32k_T3` (`ct=219`) and `120k_T3` (`ct=218`) emitted `finish_reason='tool_calls'`, `tool_name='report_defect'`, with empty parsed `tool_args={}`.

## Hygiene

- `load_s=66.25 s`, `same_engine_pids=True`; Card 4 VRAM `21.006 GiB` ready → `24.877 GiB` post-`120K` (`+3.871 GiB` lazy KV pages; idle cards `r0..r3, r5` stayed `0.002 GiB` each).
- `SIGTERM 1.466 s`, `rc=0`, `orphans=0`; `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Host memory: `mem_before=7,391.5 MiB`, `mem_min=5,532.2 MiB`, `mem_after=7,613.9 MiB` (`7.44 GiB`), `SwapFree=22,110.4 MiB` (`21.59 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
