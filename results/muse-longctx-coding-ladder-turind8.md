# Muse-Glimmer-1.5 Long-Context Coding-Agent Prefix-Cache Ladder (`steve-TURIND8-2L2T`)

- **Wave:** `b70-muse-longctx-coding-ladder-turind8`
- **HEAD commit:** `a26b5ee37b278f88125527fe1d37236c2a8c5f6c`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**pre-#580 HD=128 G=16 baseline**, zero compiles, zero repo edits)
- **Config:** `Muse-Glimmer-1.5-30B-INT4-Q4_K`, managed `b70d` with `X-Arcane-Session-Id`, `--slots 1 --ctx 131072 --kv f16 --quality balanced --tool-dialect muse_atem --no-vision`; `tools` kept byte-identical across T1/T2/T3 (default `tool_choice=auto`) to preserve token-0 prefix cache.
- **Result:** **`24/24` (`100.00%`) turns PASS** across `8` runs (`32K/64K/120K` `f16`), **exact `report_defect` `tool_calls` `8/8` PASS**, **`8/8` Wave EV graceful `SIGTERM` (`1.015–1.465 s`, `rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## `2× TP2` (`Cards 4,5`) vs `1× B70` (`Card 4`) Matched Ladder

| Rung | `T1` Prompt Tok | Cold Prefill TTFT (`1×` → `2×`) | Decode (`1×` → `2×`) | `1×` `T2` Warm TTFT (vs `T1`) | `2× TP2` `T2` Warm TTFT (vs `T1`) |
|---|---:|---|---|---|---|
| 32K (f16, hc=2048) | 31,993 | 19,765.0 → **14,481.4 ms** (**1.36×**) | 35.28 → 48.01 t/s (**1.36×**) | 463.2 ms (42.7×) | 423.2 ms (34.2×) |
| 64K (f16, hc=2048) | 63,562 | 44,121.3 → **32,715.7 ms** (**1.35×**) | 33.94 → 39.37 t/s (**1.16×**) | 730.9 ms (60.4×) | 701.8 ms (46.6×) |
| 120K (f16, hc=2048, self-eviction bug) | 121,820 | 101,337.5 → **75,097.3 ms** (**1.35×**) | 31.91 → 29.56 t/s (**0.93×**) | 101,838.2 ms (1.0×) | 75,394.1 ms (1.0×) |
| 120K (f16, hc=3600, 2-snapshot fix proof) | 121,820 | 101,234.0 → **75,158.2 ms** (**1.35×**) | 31.91 → 29.56 t/s (**0.93×**) | 1,296.3 ms (78.1×) | 1,296.8 ms (58.0×) |

## Full Per-Rung Telemetry (`--kv f16`)

| Tag | Cards | `hc` MiB | `T1` ms | `T2` ms (cache%) | `T3` tool ms (cache%) | `T1` dec t/s | HC `hit/miss/evict` | VRAM GiB | Min `MemAvail` MiB | `SIGTERM` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `tp1_c4_32k` | `[4]` | 2048 | 19,765.0 | 463.2 (99.7%) | 462.2 (99.7%) | 35.28 | `2/1/2` | 15.941 | 1999 | 1.115s |
| `tp1_c4_64k` | `[4]` | 2048 | 44,121.3 | 730.9 (99.8%) | 714.1 (99.9%) | 33.94 | `2/1/4` | 15.941 | 3550 | 1.265s |
| `tp1_c4_120k` | `[4]` | 2048 | 101,337.5 | 101,838.2 (0.0%) | 102,056.9 (0.0%) | 31.91 | `0/3/5` | 15.941 | 5138 | 1.165s |
| `tp2_c45_32k` | `[4, 5]` | 2048 | 14,481.4 | 423.2 (99.7%) | 428.9 (99.7%) | 48.01 | `2/1/2` | 21.505 | 3690 | 1.015s |
| `tp2_c45_64k` | `[4, 5]` | 2048 | 32,715.7 | 701.8 (99.8%) | 687.1 (99.9%) | 39.37 | `2/1/4` | 21.505 | 3837 | 1.065s |
| `tp2_c45_120k` | `[4, 5]` | 2048 | 75,097.3 | 75,394.1 (0.0%) | 75,361.3 (0.0%) | 29.56 | `0/3/5` | 21.505 | 5255 | 1.415s |
| `tp1_c4_120k_hc3600` | `[4]` | 3600 | 101,234.0 | 1,296.3 (99.9%) | 1,322.2 (99.9%) | 31.91 | `2/1/4` | 15.941 | 3406 | 1.315s |
| `tp2_c45_120k_hc3600` | `[4, 5]` | 3600 | 75,158.2 | 1,296.8 (99.9%) | 1,336.0 (99.9%) | 29.56 | `2/1/4` | 21.505 | 3135 | 1.465s |

## Architecture Discovery & Real `[Muse-HC]` Self-Eviction Bug

1. **Exact `f16` KV math (`39` SWA `window=2048` + `13` global layers):** Muse-Glimmer-1.5 caps `39/52` layers at `2,048` rows (`78 MiB` constant), leaving only `13` global layers (`13 KiB/tok`). Full `--kv f16` snapshots are **`~487 MiB` (32K)**, **`~897 MiB` (64K)**, and **`~1,624 MiB` (120K)** — ALL fit inside `B70_HOST_CACHE_MB=2048` on a 15 GiB host.
2. **Real `[Muse-HC]` self-eviction bug at `120K` (`hc=2048`):** `finish_request_impl` saves **both** the prompt-end snapshot (`pos=121,820`, `~1,624 MiB`) **and** the decode-end snapshot (`pos=122,402`, `~1,632 MiB`, including `reasoning_content`). Because `2 × 1,624 = 3,248 MiB > 2,048 MiB`, saving decode-end **self-evicts the same request's prompt-end snapshot** (`entries=1, evictions=1, skips_oversize=0`). Standard OpenAI multi-turn history omits `reasoning_content`, so `T2` diverges at token `121,820` → **`hits=0, misses=3, evictions=5`** (`101,838 ms` on `1×`, `75,394 ms` on `2× TP2`).
3. **Verified proof with `B70_HOST_CACHE_MB=3600` (`MemAvailable >= 5.0 GiB`):** Both snapshots fit (`entries=2`) → **`120K` warm `T2` TTFT drops from `101,838 ms → 1,296 ms` (`78.10×`, `99.92%` cached)** on `1× B70`, and **`75,394 ms → 1,297 ms` (`57.96×`, `99.92%` cached)** on `2× TP2` (`T3 tool_calls`: `1,322 ms` / `1,336 ms`, exact PASS).
4. **Recommended engine fix:** Skip saving the decode-end snapshot when `2 * snapshot_bytes > max_bytes`, or protect the current request's prompt-end snapshot from eviction by its own decode-end snapshot.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- `total_process_elapsed_s`: `1304.30 s` across the 3 batch invocations.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
