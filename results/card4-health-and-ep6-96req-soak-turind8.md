# Card-4 Post-Reset Health & 6× B70 EP6 96-Request Soak (`steve-TURIND8-2L2T`)

- **Wave:** `b70-card4-health-and-ep6-96req-soak-turind8`
- **HEAD commit:** `bab2045bb217e6ce1bb420d48e85829de42802af`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (symlink-bundled with HEAD `cli/b70` and `arcane/serve`; zero C++ compiles)
- **Result:** **PASS** — Card 4 healthy (`2/2 PASS`, `0` faults); EP6 96-req 3-wave soak with `4×` mid-stream `SO_LINGER(1,0)` TCP RSTs had **`0` worker resets, `0` slot leaks (`drain<=204.2 ms`), `0.000 GiB` VRAM drift post-warmup, `+1.3 MiB` (`+0.046%`) primary RSS creep, `0` swap creep post-W1, and `218.60 t/s` Wave 3 recovery (`+19.7%` vs Wave 1)**.

## Part 1 — Card 4 Post-Reset Health Check (`Muse-Glimmer-1.5`)

Verified Card 4 (`0000:a3:00.0`, `renderD129`) after the Wave ER `SIGTERM` `bcs` teardown event (journal baseline cursor `i=7be3d1`). Launched with `--card 4 --ctx 8192 --kv f16 --mode balanced` (`reasoning_effort="low"`, `max_tokens=128`), graceful `SIGTERM` exit (`13.59 s` total process elapsed), `resets=0`, `fdinfo_ready` `r4=14.408 GiB`, `orphans=0`, `journal_fault_delta=0`.

| # | Expected | Returned | HTTP | TTFT (ms) | Total (ms) | Tokens (P/C) | Finish | Grade |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `CARD4_HEALTH_ONE` | `CARD4_HEALTH_ONE` | 200 | 253.32 | 1416.26 | 153/47 | `stop` | PASS |
| 2 | `CARD4_HEALTH_TWO` | `CARD4_HEALTH_TWO` | 200 | 193.27 | 1409.74 | 154/49 | `stop` | PASS |

## Part 2 — `6× B70 EP6` 96-Request Saturation & TCP-RST Soak (`DeepSeek-V4.1`)

Single long-lived managed server (`cli/b70 serve --cards 0,1,2,3,4,5 --slots 32 --ctx 16384 --quality balanced --kv fp4 --tool-dialect deepseek_dsml`, `spec=none`, `max_tokens=384`, `temperature=0.0`, `stream=True`, `include_usage=True`) held across all 3 waves with identical PIDs `[1653211, 1653212]`. Each wave fired 32 requests via `threading.Barrier(33)` (0 ms simultaneous release: `12 math + 10 json + 10 DSML tool`).

- **Ready state:** `fdinfo_ready_total=160.157 GiB` (`r0=26.907`, `r1=26.357`, `r2=26.538`, `r3=26.781`, `r4=26.564`, `r5=27.010`), `mem_avail_ready=1613.9 MiB`, `mem_avail_min=1254.6 MiB`, `mem_avail_after=7092.8 MiB`, `swap_free_before=21866.2 MiB`, `swap_free_min=18767.1 MiB`, `total_process_elapsed_s=97.84 s`, `orphans=0`.

### Per-Wave Summary

| Wave | Reqs | Normal Pass | TCP RST | Burst Wall (s) | Goodput (t/s) | E2E In (t/s) | TTFT p50/p95 (ms) | Active Post (Drain) | VRAM Post (GiB) | Primary RSS (MiB) | MemAvail Post (MiB) | SwapFree Post (MiB) | Resets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 32 | 31/32 | 0/0 | 18.471 | **182.61** | 2110.06 | 4427.5 / 5986.6 | 0 (204.2 ms) | 160.483 | 2810.9 | 1692.0 | 18767.2 | 0 |
| W2 | 32 | 27/28 | 4/4 | 14.832 | **182.11** | 2306.70 | 1716.9 / 3517.6 | 0 (196.4 ms) | 160.483 | 2811.7 | 1673.0 | 18767.2 | 0 |
| W3 | 32 | 32/32 | 0/0 | 13.788 | **218.60** | 2826.73 | 1963.7 / 3500.0 | 0 (196.2 ms) | 160.483 | 2812.2 | 1675.2 | 18767.2 | 0 |

- **Drift across W1 → W3:**
  - **VRAM (`fdinfo_post_total_gib`):** `160.483 → 160.483 → 160.483 GiB` (`+0.000 GiB` drift after the one-time `+0.326 GiB` Wave 1 workspace warmup from `160.157 GiB`).
  - **RSS:** Primary engine PID `1653212` moved `2810.9 → 2811.7 → 2812.2 MiB` (`+1.3 MiB`, `+0.046%`). Combined across both PIDs (`[1653211, 1653212]`): `2865.4 → 2866.7 → 2867.4 MiB` (`+2.0 MiB`).
  - **Swap:** Flat at `18767.2 MiB` after Wave 1 through Wave 3 (`0.0 MiB` swap creep).
  - **Recovery throughput:** Wave 3 goodput `218.60 t/s` (`+19.7%` vs Wave 1 `182.61 t/s`), `32/32 PASS`, `drain=196.2 ms`.

### Wave 2 Injected Mid-Stream TCP RST Disconnects (`SO_LINGER(1,0)`)

| Req ID | Kind | HTTP | SSE Chunks Before RST | RST Sent | Elapsed to RST (ms) | Finish |
|---|---|---:|---:|---|---:|---|
| `j00` | `json` | 200 | 2 | `True` | 1825.53 | `client_rst` |
| `m00` | `math` | 200 | 2 | `True` | 3484.94 | `client_rst` |
| `m06` | `math` | 200 | 2 | `True` | 1956.44 | `client_rst` |
| `t00` | `tool` | 200 | 2 | `True` | 2632.48 | `client_rst` |

### Normal Request Grading & Disclosure of 2 Misses

- **Totals across all 3 waves:** `92/92` HTTP 200, `0` errors, **`90/92` (`97.83%`)** grader PASS (`json`: `29/29`, `math`: `34/34`, `tool`: `27/29`).
- Both misses were the exact same DSML tool prompt (`req_id=t01`, `prompt_tokens=1442`) hitting the harness `max_tokens=384` cap (`finish_reason=length`) before closing its tool call in Waves 1 and 2. In Wave 3, `t01` completed cleanly (`finish_reason=tool_calls`, `completion_tokens=304`, `28.50 t/s`, `PASS`).

| Wave | Req ID | Kind | HTTP | Finish | Tokens (P/C) | TTFT (ms) | Total (ms) | Decode (t/s) |
|---|---|---|---:|---|---:|---:|---:|---:|
| W1 | `t01` | `tool` | 200 | `length` | 1442/384 | 4306.54 | 18442.28 | 27.09 |
| W2 | `t01` | `tool` | 200 | `length` | 1442/384 | 652.93 | 14829.15 | 27.02 |

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
