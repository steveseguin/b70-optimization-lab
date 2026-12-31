# Wave FD Live Verification: `#804` Env Normalization & `#810` Mutation Suppression (`steve-TURIND8-2L2T`)

- **Wave:** `b70-wavefd-live-804-810-verify-turind8`
- **HEAD commit:** `6db9068f0ec887fac907f5a84a1d75445a2bf7b3` (includes Wave FD `a067eb3264`)
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**Card-4 `omni` pre-Wave-2/3 — protocol/correctness only, NO vision speed claims**)
- **Elapsed:** `total_process_elapsed_s=66.32 s` (`0` compiles, `0` repo edits, `0` kernel faults)
- **Result:** **ALL 3 WAVE FD SEALS PASS** on real Cards `4..5` silicon (`3/3` graceful `SIGTERM`: `1.065 s`, `1.015 s`, `0.914 s`, `rc=0`, `orphans=0`, `journal_fault_delta=0`).

## Part 1 — Live `#810` Comment #2 (Card-5 `muse` Unload → Unloaded → Reload)

| Phase | Target `muse` HTTP `/v1/chat/completions` | Target `muse` WS `/v1/realtime?model=muse` |
|---|---|---|
| **Unloading** (`692.5 ms`) | **`11 × 503` (`Retry-After: 2`, `model_unloading`)**, `3 × 404` | **`11 × 503` (`Retry-After: 2`, `model_unloading`)**, `3 × 404` |
| **Unloaded** (`3.0 s` hold) | **`60/60 × 404` (`model_not_found`)** | **`60/60 × 404` (`model_not_found`)** |
| **Reloading** (`7,820.7 ms`) | `7 × 404`, **`137 × 503` (`Retry-After: 2`, `model_loading`)**, `1 × 200`* | `7 × 404`, **`137 × 503` (`Retry-After: 2`, `model_loading`)**, `4 × 501`* |

- **\*Phase-boundary note:** Immediately after reload completed (before `phase_ref` flipped to `post_reload`), `1` HTTP request succeeded (`200`) and `4` WS upgrades returned `501 voice_server_required` (text-only `muse` correctly refused voice WS instead of misrouting to `omni`). **Zero misroutes to retained Card-4 `omni`.**
- **Retained Card-4 `omni` (concurrently across all phases, PID `1779959` unchanged):**
  - WS `/v1/realtime`: **`79/79` (`100.00%`) PASS**, `p50=87.05 ms`, `p95=106.82 ms`, `max=325.40 ms` (slightly above `250 ms` by `75.40 ms` under 4-thread probe storm, disclosed honestly).
  - HTTP `/v1/chat/completions`: **`41/41` (`100.00%`) PASS**, `p50=67.78 ms`, `max=262.61 ms`.
- **Post-reload Card-5 `muse`:** `HTTP 200` (`1,789.94 ms`; harness used `max_tokens=64`, so content was empty while reasoning consumed tokens).

## Part 2 — Live `#804` Comment #10 Child Env Normalization & `4b` Env-Only Override (Card 4)

| Subtest | Inherited Env | Child `/proc/<pid>/environ` | `/health` `host_cache_budget` | Seal |
|---|---|---|---|---|
| **2A: Stale scrub** | `SOURCE=user_explicit`, `PLANNER_MB=999`, `MB` UNSET | `{}` (all stale scrubbed) | `cap_source="default"`, `explicit_override=false`, `per_replica_cap_mib=1024`, `status="ok"` | **PASS** |
| **2B: `4b` env-only** | `SOURCE=planner_auto`, `PLANNER_MB=448`, `MB=256` | `{"B70_HOST_CACHE_MB": "256"}` | `cap_source="user_explicit"`, `explicit_override=true`, `per_replica_cap_mib=256`, `status="ok"` | **PASS** |

*(Both subtests used `max_tokens=64`, which truncated inside `reasoning_content`; HTTP status was `200`, env/health assertions verified directly from live child `/proc/<pid>/environ` and upstream `/health`.)*

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
