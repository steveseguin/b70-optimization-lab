# `6× B70 EP6` `DeepSeek-V4.1` Max-64-Slot 128-Request Chaos & Recovery (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep6-128req-64slot-chaos-turind8`
- **HEAD commit:** `f065fc46d28106a2275142e86be6fae2bd06ed1d`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (symlink-bundled with HEAD `cli/b70` and `arcane/serve`; zero C++ compiles)
- **Result:** **PASS** — **`122/122` (`100.00%`) normal PASS** (`json 38/38`, `math 46/46`, `tool 38/38`), `6/6` abrupt mid-stream `SO_LINGER(1,0)` TCP RSTs cleanly recovered in Wave 1, **`296.52 tok/s`** Wave 2 recovery goodput (`+41.0%` vs W1, `e2e_in=3,438.46 tok/s`), **`0` resets, `0` slot leaks (`drain<=211.6 ms`), `0.000 GiB` VRAM drift post-W1 (`161.482 GiB` flat), `-1.1 MiB` RSS delta, `0` orphans, and `0` kernel faults**.

## Configuration

- Managed `cli/b70 serve --cards 0,1,2,3,4,5 --slots 64 --ctx 16384 --quality balanced --kv fp4 --tool-dialect deepseek_dsml` (`spec=none`, `max_tokens=512`, `temperature=0.0`, `stream=True`, `include_usage=True`, `B70_HOST_CACHE_MB=1024`, `B70_PROF=0`).
- Ready in `45.28 s` with single unrestarted engine PID `[1679824]` (`same_engine_pids_all_waves=True`), `fdinfo_ready_total=161.157 GiB`, `mem_avail_before=5769.7 MiB`, `mem_avail_ready=2528.9 MiB`, `mem_avail_min=1163.7 MiB`, `mem_avail_after=7441.5 MiB`, `swap_free_before=21469.1 MiB`, `swap_free_min=19897.3 MiB`, `swap_free_after=20017.1 MiB`, `total_process_elapsed_s=99.80 s`.

### Per-Wave Summary (`threading.Barrier(65)`)

| Wave | Reqs | Normal Pass | TCP RST | Burst Wall (s) | Goodput (t/s) | E2E In (t/s) | TTFT p50/p95 (ms) | Active Post (Drain) | VRAM Post (GiB) | Eng RSS (MiB) | MemAvail Post (MiB) | SwapFree Post (MiB) | Resets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 64 | 58/58 | 6/6 | 27.572 | **210.36** | 2560.35 | 6113.3 / 10119.8 | 0 (211.6 ms) | 161.482 | 2838.4 | 1890.4 | 19942.5 | 0 |
| W2 | 64 | 64/64 | 0/0 | 22.670 | **296.52** | 3438.46 | 3744.4 / 7624.9 | 0 (204.3 ms) | 161.482 | 2837.3 | 1928.7 | 19897.3 | 0 |

- **Drift W1 → W2:**
  - **VRAM (`fdinfo_post_total_gib`):** `161.482 → 161.482 GiB` (`+0.000 GiB` drift on every card `r0..r5` after the one-time `+0.325 GiB` W1 warmup from `161.157 GiB`).
  - **RSS (PID `1679824`):** `2838.4 → 2837.3 MiB` (`-1.1 MiB`).
  - **SwapFree:** `19942.5 → 19897.3 MiB` (`-45.2 MiB`).
  - **Recovery throughput:** Wave 2 **`296.52 t/s`** (`+41.0%` vs W1 `210.36 t/s`), **`64/64 PASS`**, `drain=204.3 ms`.

### Wave 1 Injected Mid-Stream TCP RST Disconnects (`SO_LINGER(1,0)`)

| Req ID | Kind | HTTP | SSE Chunks Before RST | RST Sent | Elapsed to RST (ms) | Finish |
|---|---|---:|---:|---|---:|---|
| `j00` | `json` | 200 | 2 | `True` | 9251.40 | `client_rst` |
| `j05` | `json` | 200 | 2 | `True` | 9381.19 | `client_rst` |
| `m00` | `math` | 200 | 2 | `True` | 9667.36 | `client_rst` |
| `m06` | `math` | 200 | 2 | `True` | 3824.22 | `client_rst` |
| `t00` | `tool` | 200 | 2 | `True` | 6935.36 | `client_rst` |
| `t05` | `tool` | 200 | 2 | `True` | 5325.59 | `client_rst` |

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
