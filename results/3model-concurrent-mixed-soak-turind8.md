# Full-Box `6× B70` 3-Model Concurrent Mixed Soak & TCP-RST Isolation (`steve-TURIND8-2L2T`)

- **Wave:** `b70-3model-concurrent-mixed-soak-turind8`
- **HEAD commit:** `276c78ec2b55c75d76845c7cd21edf4cee396a58`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**Card-4 pre-Wave-2/3 binary — protocol/correctness only, NO vision speed claims**)
- **Result:** **PASS** — **`213/213` (`100.00%`) normal PASS**, **`6/6` abrupt mid-stream `SO_LINGER(1,0)` TCP-RST aborts cleanly isolated (`2` per model)**, **`0` cross-model errors**, **`0.000 GiB` VRAM drift post-warmup on ALL 6 cards (`165.256 → 165.256 GiB`)**, **`same_engine_pids=True`**, **`in_flight=0` on all 3 slots**, and **full-stack `b70d` `SIGTERM` in `1.816 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## Synchronized `Barrier(4)` Mixed Soak (`soak_wall_s=67.88 s`, `total_process_elapsed_s=130.63 s`)

| Model Slot (Cards) | Normal Pass | TCP-RST Aborts | Key Metrics |
|---|---:|---:|---|
| `dsv41` EP4 (`0..3`, `64K FP4`, DSpark `k=5`) | **`3/3`** | `2/2` | T1 cold `6,437.70 ms` (`53.04 t/s`) → T2 warm `5,996.74 ms` (`1.07×`, `56.22 t/s`, `x-arcane-prefix-restored=0` disclosed) → 2× RST → T3 DSML `create_ticket` **`65.08 t/s`** (`tool_calls`, exact args) |
| `omni` (`4`, pre-Wave-2/3 correctness only) | **`94/94` WS + `94/94` SSE** | `2/2` | WS `101` p50/p95/max `73.1` / `74.0` / `265.2 ms`; SSE p50/p95/max `74.4` / `75.2` / `81.5 ms` |
| `muse` (`5`, `--slots 8`, sticky sessions) | **`22/22`** | `2/2` | 3 bursts: `139.45` → `103.49` (w/ 2× RST) → **`133.30 t/s`** recovery |

### Muse Card-5 Sticky-Session Bursts

| Burst | Normal Pass | TCP-RST | Wall (s) | Goodput (t/s) | E2E In (t/s) |
|---|---:|---:|---:|---:|---:|
| `m_b1` | 8/8 | 0/0 | 20.846 | **139.45** | 497.07 |
| `m_b2` | 6/6 | 2/2 | 21.625 | **103.49** | 372.99 |
| `m_b3` | 8/8 | 0/0 | 21.905 | **133.30** | 473.04 |

## VRAM Drift (`0.000 GiB` Across All 6 Cards), PIDs & Teardown

- **Warmup `fdinfo` (`GiB`):** `r0=30.919`, `r1=30.961`, `r2=30.963`, `r3=31.007`, `r4=24.043`, `r5=17.363` (**`165.256 GiB`**).
- **Post-soak `fdinfo` (`GiB`):** `r0=30.919`, `r1=30.961`, `r2=30.963`, `r3=31.007`, `r4=24.043`, `r5=17.363` (**`165.256 GiB`**, drift **`+0.000 GiB`**).
- **PIDs (unchanged):** `{'dsv41': 1719143, 'omni': 1719319, 'muse': 1719411}` (`same_engine_pids=True`). Post-soak `in_flight=0` on `dsv41`, `omni`, `muse`.
- **`MemAvailable`:** before `6305.9` → min `1689.4` → after `7444.1 MiB`.
- **Full `b70d` `SIGTERM` teardown:** `sigterm_to_exit_s=1.816 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
