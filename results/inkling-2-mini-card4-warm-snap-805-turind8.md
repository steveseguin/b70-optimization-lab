# `1× B70` (Card 4) `Inkling-2-Mini + DFlash-2` Warm Snapshot Proof (`INK_SNAP_MAX_MB=2560`) — **`46.01×` TTFT!**

- **Wave:** `turind8-inkling2-card4-warm-snap-805`
- **HEAD commit:** `d5f7063d7ca763ca074775b45d4a0e1b1ac78b00` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Key Proof:** `INK_SNAP_MAX_MB` (default `1024`, `inkling2_tu.cpp:233,395`) is **independent** of `B70_HOST_CACHE_MB` (`try_take` replaces the single previous snapshot). Setting **`INK_SNAP_MAX_MB=2560`** unlocked **`98.91–99.59%` prefix-cache hits**, **`30.12×` (`32K`)** & **`46.01×` (`64K`) warm TTFT speedups**, `rsn=0` on all `6/6` turns, **`24/24` AST `PASS`** on both `T2` turns, `CONTRACT_PASS` on `64k_T3`, `mem_min=2,914.0 MiB`, `SIGTERM 1.065 s`, and **`journal_fault_delta=0`**.

## `32K` & `64K` Cold → Warm Results (`INK_SNAP_MAX_MB=2560` vs `d5f7063d7` Default `1024 MiB`)

| Rung | Turn | `pt` | `cached` (`%`) | TTFT (`ms`) | **Speedup vs `T1`** | Prior `d5f7063d7` (`0%`) | Decode (`t/s`) | Finish / Verdict | `rsn` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`32K`** | `T1` cold audit | `31,680` | `0` (`0.0%`) | `27,386.5` | `1.00×` | `27,092.0` | `196.31` | `stop` / **PASS** | `0` |
| **`32K`** | `T2` warm `ShardAllocator` | `31,944` | **`31,680` (`99.17%`)** | **`909.3`** | **`30.12×`** | `27,364.8` | **`192.00`** | `stop` / **`24/24` AST PASS** | `0` |
| **`32K`** | `T3` warm `report_defect` | `32,297` | **`31,944` (`98.91%`)** | **`924.5`** | **`29.62×`** | `27,778.8` | **`183.27`** | `tool_calls` / *see below* | `0` |
| **`64K`** | `T1` cold audit | `63,740` | `0` (`0.0%`) | `62,276.1` | `1.00×` | `61,772.5` | `184.31` | `stop` / **PASS** | `0` |
| **`64K`** | `T2` warm `ShardAllocator` | `64,003` | **`63,740` (`99.59%`)** | **`1,353.6`** | **`46.01×`** | `62,160.9` | **`167.69`** | `stop` / **`24/24` AST PASS** | `0` |
| **`64K`** | `T3` warm `report_defect` | `64,357` | **`64,003` (`99.45%`)** | **`1,367.3`** | **`45.55×`** | `62,686.1` | **`149.24`** | `tool_calls` / **CONTRACT_PASS** | `0` |

## Snapshot Restore Log Lines (Verified)

```text
[b70_engine] Inkling-2 DFlash-2 drafter <PATH> up to 7 drafts, draft vocabulary <PATH> (found)
[b70_engine] Loaded Inkling-2-Mini (arch=inkling2, native Inkling2Graph) on card(s) 4 [0000:a3:00.0] (TP=1) | ctx=131072 slots=1 kv=f16 mode=balanced spec=dflash2 | VRAM=20.82 GiB | 64.67s
[b70_engine] snapshot: 31680 positions kept (1229.0 MiB, 0.302 s)
[b70_engine] snapshot: 31680 of 31944 prompt positions restored in 0.194 s
[b70_engine] snapshot: 31944 positions kept (1237.3 MiB, 0.332 s)
[b70_engine] snapshot: 31944 of 32297 prompt positions restored in 0.149 s
[b70_engine] snapshot: 32297 positions kept (1248.3 MiB, 0.327 s)
[b70_engine] snapshot: 63740 positions kept (2231.0 MiB, 0.545 s)
[b70_engine] snapshot: 63740 of 64003 prompt positions restored in 0.249 s
[b70_engine] snapshot: 64003 positions kept (2239.2 MiB, 0.587 s)
[b70_engine] snapshot: 64003 of 64357 prompt positions restored in 0.206 s
[b70_engine] snapshot: 64357 positions kept (2250.3 MiB, 0.557 s)
```

## **SOLVED: `32k_T3` `tool_args={}` Root Cause (For `universal_server.py` / `AI-5090`)**

`32k_T3` emitted **TWO** `tool_calls` entries in `raw_tool_calls_snippet` — **`tcalls[0]` was a phantom leading empty call `report_defect({})`, while `tcalls[1]` was the exact verbatim 5-argument call!**

```json
[
  {
    "id": "call_4fe5415d1bd04b61b63f9e449bec8ed0",
    "type": "function",
    "name": "report_defect",
    "raw_arguments": "{}"
  },
  {
    "id": "call_2d9c7d590d874fe6b7378de126101dd4",
    "type": "function",
    "name": "report_defect",
    "raw_arguments": "{\"file_path\":\"arcane/src/runtime/kv_ring_03.cpp\",\"symbol\":\"evict_oldest_slot_32k\",\"error_code\":\"ERR-32K-7419-ORBIT\",\"severity\":\"P1\",\"summary\":\"active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp\"}"
  }
]
```

## Hygiene & Memory Disclosure

- `mem_before=4,802.9 MiB` (`4.69 GiB`; Antigravity `language_server` held `~9.1 GiB` RSS, `SwapFree=21.59 GiB`). Single-snapshot replacement kept **`mem_min=2,914.0 MiB`**, `post-64k=4,175.6 MiB`, `mem_after=7,019.8 MiB` (`6.86 GiB`).
- `SIGTERM 1.065 s`, `rc=0`, `orphans=0`; `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
