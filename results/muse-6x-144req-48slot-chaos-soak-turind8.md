# `6× B70` Muse-Glimmer-1.5 144-Request 48-Slot Chaos Soak (`steve-TURIND8-2L2T`)

- **Wave:** `b70-muse-6x-144req-48slot-chaos-soak-turind8`
- **HEAD commit:** `bc4096abed3ba70b6b186154e119644c17ad1f76`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (symlink-bundled with HEAD `cli/b70` and `arcane/serve`; zero C++ compiles)
- **Result:** **PASS** — **`138/138` (`100.00%`) normal PASS**, `6/6` abrupt mid-stream `SO_LINGER(1,0)` TCP RSTs hit **every single replica (`0,1,2,3,4,5`)**, `[8,8,8,8,8,8]` balance on all 3 waves, **`0` resets, `0` slot leaks (`drain<=290.5 ms`), `0.000 GiB` VRAM drift post-W1 (`104.214 GiB` flat), `-89.8 MiB` RSS delta, `0` swap creep post-W1, `0` kernel faults, and Wave 3 recovery goodput `823.44 t/s` (`137.24 t/s/card`, `+13.8%` vs Wave 1)**.

## Configuration

- Single long-lived managed `cli/b70 serve --cards 0,1,2,3,4,5 --replicas 6 --slots 8 --no-vision --ctx 8192 --quality balanced --kv f16 --tool-dialect muse_atem` (`max_tokens=1024`, `temperature=0.0`, `stream=True`, `include_usage=True`, `B70_PROF=0`, `B70_HOST_CACHE_MB` **UNSET**).
- Ready in `39.72 s` with 6 engine PIDs `[1654950, 1657228, 1659505, 1661779, 1664052, 1666327]` (`same_engine_pids_all_waves=True`), `fdinfo_ready_total=103.572 GiB` (`17.262 GiB` on every card `r0..r5`), `engine_rss_ready_total=1321.8 MiB`, `mem_avail_before=3738.2 MiB`, `mem_avail_ready=2375.9 MiB`, `mem_avail_min=554.6 MiB`, `mem_avail_after=7561.6 MiB`, `swap_free_before=20700.6 MiB`, `swap_free_min=20340.7 MiB`, `swap_free_after=20826.9 MiB`, `total_process_elapsed_s=108.95 s`, `orphans=0`.

### Per-Wave Summary (`threading.Barrier(49)`)

| Wave | Reqs | Normal Pass | TCP RST | Replica Deltas | Burst Wall (s) | Goodput (t/s) | t/s/card | E2E In (t/s) | TTFT p50/p95 (ms) | Active Post (Drain) | VRAM Post (GiB) | Eng RSS Tot (MiB) | MemAvail Post (MiB) | SwapFree Post (MiB) | Resets |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 48 | 48/48 | 0/0 | `[8, 8, 8, 8, 8, 8]` | 23.086 | **723.30** | 120.55 | 2786.80 | 3146.5 / 3945.1 | 0 (290.5 ms) | 104.214 | 3944.5 | 612.9 | 20377.0 | 0 |
| W2 | 48 | 42/42 | 6/6 | `[8, 8, 8, 8, 8, 8]` | 19.969 | **732.23** | 122.04 | 2818.47 | 1635.0 / 2504.2 | 0 (213.2 ms) | 104.214 | 3913.4 | 3079.9 | 20826.9 | 0 |
| W3 | 48 | 48/48 | 0/0 | `[8, 8, 8, 8, 8, 8]` | 19.982 | **823.44** | 137.24 | 3219.70 | 1720.0 / 2377.9 | 0 (210.9 ms) | 104.214 | 3854.7 | 3132.9 | 20826.9 | 0 |

- **Drift W1 → W3:**
  - **VRAM (`fdinfo_post_total_gib`):** `104.214 → 104.214 → 104.214 GiB` (`17.369 GiB` identically on every card `r0..r5`; **`+0.000 GiB` drift** after the one-time `+0.642 GiB` W1 warmup from `103.572 GiB`).
  - **RSS:** 6-engine combined `3944.5 → 3913.4 → 3854.7 MiB` (**`-89.8 MiB`**); `b70d` RSS `92.7 → 94.1 → 94.5 MiB` (`+1.8 MiB`).
  - **Swap:** `20377.0 → 20826.9 → 20826.9 MiB` (**`+449.9 MiB`** free delta; flat in W2/W3).
  - **Recovery throughput:** Wave 3 **`823.44 t/s`** (`137.24 t/s/card`, **`+13.8%`** vs Wave 1 `723.30 t/s`), `48/48 PASS`, `drain=210.9 ms`.
  - **By-kind normal totals:** `json: 40/40`, `math: 52/52`, `tool: 46/46` (**`138/138` = `100.00%`**).

### Wave 2 Injected Mid-Stream TCP RST Disconnects (Every Replica Hit!)

| Replica | Req ID | Kind | HTTP | SSE Chunks Before RST | RST Sent | Elapsed to RST (ms) | Finish |
|---|---|---|---:|---:|---|---:|---|
| `0` | `j05` | `json` | 200 | 2 | `True` | 2330.34 | `client_rst` |
| `1` | `t00` | `tool` | 200 | 2 | `True` | 1868.98 | `client_rst` |
| `2` | `m06` | `math` | 200 | 2 | `True` | 2389.66 | `client_rst` |
| `3` | `m00` | `math` | 200 | 2 | `True` | 1246.98 | `client_rst` |
| `4` | `j00` | `json` | 200 | 2 | `True` | 1404.64 | `client_rst` |
| `5` | `t05` | `tool` | 200 | 2 | `True` | 2505.93 | `client_rst` |

### `#804` Auto-Budgeting & Wave ER `/health` Advisory Observation

With `B70_HOST_CACHE_MB` **UNSET**, `b70d` auto-budgeted `planner_auto` at `448 MiB/rep × 6 = 2,688 MiB` while startup `MemAvailable` was `3543 MiB` (`usable=2519 MiB`, `headroom=-169 MiB`). `/health` and the server log accurately emitted `status="unsafe"`, `fits=False`, and `recommended_per_replica_cap_mib=419` without blocking launch. Host RAM briefly dipped to `554.6 MiB` (`612.9 MiB` post-W1) before cleanly reclaiming to `3079.9 → 3132.9 MiB` in W2/W3 with zero OOM, zero resets, and zero faults.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
