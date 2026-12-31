# Wave FG Live Verification: `#804` #11 `strtoll`/Env Lockstep & `#810` #3 Tombstone/Auto-Switch (`steve-TURIND8-2L2T`)

- **Wave:** `b70-wavefg-live-804-810-verify-turind8`
- **HEAD commit:** `ca5a2ca32fa8b894054174f2993db07291d09502` (includes Wave FG `97d43d4aca`)
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**Card-4 `omni` pre-Wave-2/3 — protocol/correctness only, NO vision speed claims**)
- **Hygiene:** `0` compiles, `0` repo edits, `LOCAL_LAB_DIRTY=0`, `orphans=0`, graceful `SIGTERM` **`0.564 s` (`rc=0`, `journal_fault_delta=0`, `dmesg_fault_delta=null`)**.
- **Post-wave memory:** `MemAvailable=4,061.6 MiB` (`3.97 GiB`), `SwapFree=21,899.5 MiB` (`21.39 GiB`).

## Part 1 — `#804` #11 Live C++ `strtoll` & Canonical Env Lockstep (Card 4 Muse)

| Case | Inherited Env | Child `/proc/<pid>/environ` | `/health` | Engine Log | HTTP | Pass |
|---|---|---|---|---|---:|---|
| **1A** | `MB="  +256"` | `{"B70_HOST_CACHE_MB": "  +256"}` | `cap=256`, `user_explicit`, `ovr=true`, `status=ok` | `budget=256 MiB` | `200` | **PASS** |
| **1B** | `MB="-1"` | `{"B70_HOST_CACHE_MB": "-1"}` | `cap=0`, `user_explicit`, `ovr=true`, `status=disabled` | *(none; disabled)* | `200` | **PASS** |
| **1C** | `SOURCE=planner_auto`, `MB="256"` (no `PLANNER_MB`) | `{"B70_HOST_CACHE_MB": "256"}` *(stale scrubbed)* | `cap=256`, `user_explicit`, `ovr=true`, `status=ok` | `budget=256 MiB` | `200` | **PASS** |

## Part 2 — `#810` #3 Tombstone & `auto_switch=True` (Cards 4..5)

- **2A (`unload_all` tombstone, `auto_switch=False`): PASS**
  - `POST /admin/models/unload {"all": true}`: HTTP `200` (`700.17 ms`) → load sole `omni` (Card 4).
  - Retired `muse`: HTTP **`404 model_not_found`**, WS **`404 model_not_found`** (tombstone preserved!).
  - Sole `omni`: HTTP **`200`** (`254.55 ms`).
- **2B (`auto_switch=True` reload): Core reload PASS + real UX caveat disclosed**
  - Unload `muse`: HTTP `200` (`692.88 ms`).
  - Explicit request for retired `muse`: **auto-reloaded `muse` cleanly (HTTP `200`, `10,786.44 ms`, zero misroute to `omni`)**.
  - **Honest UX caveat:** `auto_switch=True` uses single-slot replacement (`keep_existing=False`, default `card 0`, `LOSSLESS`), so it unloaded Card-4 `omni` (`PID 1808758 → None`) and placed `muse-glimmer-1.5-30b` on `card 0 LOSSLESS`; the follow-up `omni` request auto-switched back to `minicpm-o-5.5` on `card 0 LOSSLESS` (without `--omni`, HTTP `200`, `13,283.29 ms`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
