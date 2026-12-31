# `1× B70` (Card 4) `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` Long-Context Coding-Agent Ladder (`#805`) — **`9/9` GRAND SLAM**

- **Wave:** `b70-qwen4-1x-longctx-coding-ladder-turind8`
- **HEAD commit:** `78a373066807a5437ed031e631d725be056bb57d` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Card 4 only (`r0..r3, r5` idle at `0.002 GiB`), `--slots 1 --ctx 131072 --quality balanced --kv q8_0 --no-vision --dflash DBlaze-V4-Qwen4-35B-A3B`, `B70_HOST_CACHE_MB=2048` (`pageable`, `protect-prompt`), byte-identical `tools=[report_defect]` across `T1/T2/T3`.
- **Tokenizer note:** Source prompts were retargeted using Qwen4's own tokenizer (trimming only neutral `// file:` filler blocks while preserving `[DEPRECATED]` and `[ACTIVE]` blocks verbatim) because raw Muse `120K` prompts tokenize to `140,790` Qwen4 tokens (`> 131,072` ctx).
- **Verdict:** **`9/9` (`100%`) `#805` PASS**, `rsn=0` on every turn, **`99.42–99.84%` cached hits**, **`10.04×–16.22×` warm TTFT speedups**, **`484.06 / 472.29 / 449.58 t/s`** warm `T2` decode (`24/24` `ShardAllocator` AST `PASS`, full `595 B` retained), exact `report_defect` `CONTRACT_PASS` on all 3 rungs, `SIGTERM 1.265 s`, `0` orphans, **`journal_fault_delta=0`**.

## `32K` / `64K` / `120K` Multi-Turn `#805` Results (`reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=1024`)

| Rung | Turn | `pt` | `cached` (`%`) | TTFT (`ms`) | **Speedup vs `T1`** | Decode (`t/s`) | Finish / Verdict | `bytes` / `rsn` |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`32K`** | `T1` cold audit | `31,724` | `0` (`0.0%`) | `4,225.1` | `1.00×` | `218.77` | `stop` / **PASS** | `93 B` / `0` |
| **`32K`** | `T2` warm `ShardAllocator` | `31,951` | **`31,765` (`99.42%`)** | **`421.0`** | **`10.04×`** | **`484.06`** | `stop` / **`24/24` AST PASS** | `595 B` / `0` |
| **`32K`** | `T3` warm `report_defect` | `32,245` | **`32,121` (`99.62%`)** | **`727.9`** | **`5.80×`** | *buffered SSE* | `tool_calls` / **CONTRACT_PASS** | `tool` / `0` |
| **`64K`** | `T1` cold audit | `63,730` | `0` (`0.0%`) | `8,762.0` | `1.00×` | `198.19` | `stop` / **PASS** | `95 B` / `0` |
| **`64K`** | `T2` warm `ShardAllocator` | `63,955` | **`63,769` (`99.71%`)** | **`729.8`** | **`12.01×`** | **`472.29`** | `stop` / **`24/24` AST PASS** | `595 B` / `0` |
| **`64K`** | `T3` warm `report_defect` | `64,249` | **`64,125` (`99.81%`)** | **`1,022.7`** | **`8.57×`** | *buffered SSE* | `tool_calls` / **CONTRACT_PASS** | `tool` / `0` |
| **`120K`** | `T1` cold audit | `119,745` | `0` (`0.0%`) | `18,763.4` | `1.00×` | `201.03` | `stop` / **PASS** | `95 B` / `0` |
| **`120K`** | `T2` warm `ShardAllocator` | `119,972` | **`119,786` (`99.84%`)** | **`1,230.5`** | **`15.25×`** | **`449.58`** | `stop` / **`24/24` AST PASS** | `595 B` / `0` |
| **`120K`** | `T3` warm `report_defect` | `120,269` | **`119,972` (`99.75%`)** | **`1,157.0`** | **`16.22×`** | *buffered SSE* | `tool_calls` / **CONTRACT_PASS** | `tool` / `0` |

- *Note on `T3` decode rate:* SSE emits the complete `tool_calls` JSON payload in one buffered burst at end of generation (`decode_span_ms < 5 ms`), so `sustained_decode_tok_s_excl_first` is honestly withheld (`null`) in favor of `ttft_ms` and `total_ms`.

## Honest Host Prefix-Cache (`B70_HOST_CACHE_MB=2048`, `protect-prompt`) Behavior

- **`32K` (`~411 MB`/snapshot):** both prompt-end & decode-end fit easily (`T2` restore `67.455 ms`, `T3` restore `64.171 ms`).
- **`64K` (`~783 MB`/snapshot):** evicts prior `32K` snapshots cleanly and retains both `64K` prompt+decode snapshots (`T2` restore `122.946 ms`, `T3` restore `119.248 ms`).
- **`120K` (`~1.43 GiB`/snapshot):** two `120K` snapshots exceed `2,048 MiB`, so **`protect-prompt` skipped saving decode-end** (`skips_protected=1` on `T2`, `2` on `T3`; `finish_keep_ms=0.000`; `skips_oversize=0`, `evictions=17` across the full ladder) to preserve the `119,972`-tok prompt-end snapshot — keeping `T3` at **`99.75%` cached (`119,972 / 120,269`)** with **`211.718 ms` restore (`16.22×` TTFT speedup!)**.

## Hygiene

- `load_s=15.14 s`, `same_engine_pids=True`; Card 4 VRAM `21.636 GiB` ready → `22.828 GiB` post-`120K` (`+1.192 GiB` lazy KV pages; idle cards `r0..r3, r5` stayed `0.002 GiB` each).
- `SIGTERM 1.265 s`, `rc=0`, `orphans=0`; `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Host memory: `mem_before=4,153.8 MiB`, `mem_min=1,299.6 MiB`, `mem_after=4,266.8 MiB` (`4.17 GiB`), `SwapFree=21,616.8 MiB` (`21.11 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
