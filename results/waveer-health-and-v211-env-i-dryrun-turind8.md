# Wave ER (`4af5f691f2`) `/health` Proof & Zero-oneAPI `env -i` `v2.11` Release Tarball Dry-Run (`TurinD8`)

- **Wave:** `b70-waveer-health-and-v211-env-i-dryrun-turind8`
- **Host:** `steve-TURIND8-2L2T` (Card `4` `0000:a3:00.0` + Cards `4,5` for `1a`; zero-compile track)
- **HEAD commit:** `856f9250` (includes Wave ER `4af5f691f2`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(pre-Wave-2/3 binary disclosed — **packaging/protocol/functional dry-run only; NO vision speed claims**)*
- **Dry-run tarball:** `arcane-v2.11-dryrun-bmg_g31-ubuntu2404-x86_64.tar.gz` (`91 MiB`, `sha256: 1bb78f1de275010531c30897e48461ca2ee82cd571a37d053e7b0f1c4716056b`; zero git tags created; all `/tmp/v211-*` artifacts removed)

---

## Executive Summary

1. **Part 1 — Live Wave ER (`4af5f691f2`) `/health` Telemetry (`PASS` across all 3 `cap_source` modes + dynamic refresh):**
   - `1a` (`cli/b70`, UNSET): `budget_scope='startup_plan'`, `cap_source='planner_auto'`, `explicit_override=False`, `evaluated_at_utc='2026-12-31T01:32:07Z'`.
   - `1b` (`universal_server.py`, `B70_HOST_CACHE_MB=256`): `budget_scope='startup_plan'`, `cap_source='user_explicit'`, `explicit_override=True`, `evaluated_at_utc='2026-12-31T01:32:22Z'`.
   - `1c` (`env -i` default, UNSET): `budget_scope='startup_plan'`, `cap_source='default'`, `explicit_override=False`, `evaluated_at_utc='2026-12-31T01:32:43Z'`; holding a `192 MiB` touched ballast dropped **`live_mem_available_mib`: `5043 → 4855` (`-188 MiB`)** while preserving startup **`mem_available_mib=5255 == 5255`**!
2. **Part 2 — Zero-oneAPI Strict `env -i` Release Tarball Card-4 Dry-Run (`PASS` via `on-card.sh`):**
   - `make-release.sh` exited `0`; `env -i` `smoke-test.sh` **PASS**; `ldd -r` across all **11** binaries/`.so` files reported **`0` missing, `0` undefined symbols, `0` host oneAPI leaks**.
   - Runtime `/proc/<pid>/environ` and `/proc/<pid>/maps`: **`[]` (zero host oneAPI leaks!)**.
   - Under strict `env -i PATH=/usr/bin:/bin HOME=<empty_home>` (`--on-card <pkg>/scripts/on-card.sh`, Card `4` `MiniCPM-o-5.5 --omni`):
     - `GET /health`: HTTP `200` `ready`, `native_omni=True`, `r4=23.962 GiB` (`r0..r3,r5=0.002 GiB` idle), `resets=0/0`.
     - `POST /v1/chat/completions` SSE: HTTP `200`, **`'ENV_I_SSE_OK'`**, `ttft=164.05 ms`, `total=246.49 ms`, `stop`, **`PASS`**.
     - `WS /v1/realtime`: **`HTTP/1.1 101 Switching Protocols`**, **`'ENV_I_WS_OK'`**, `ttft=89.02 ms`, `completed`, **`PASS`**.
3. **Three Pre-Wave-8 Findings Disclosed Honestly** (see below, including **`journal_fault_delta=+2`** on Card-4 `SIGTERM` teardown!).

---

## Part 1 — Wave ER (`4af5f691f2`) Live `/health` Matrix

| Check | Launch | `budget_scope` | `cap_source` | `explicit_override` | `evaluated_at_utc` | Cap (MiB) | Startup `mem_avail` | `live_mem_available_mib` |
|---|---|---|---|---|---|---:|---:|---:|
| `1a` | `cli/b70` `2× TP1` Muse (UNSET) | `startup_plan` | **`planner_auto`** | `False` | `2026-12-31T01:32:07Z` | `448` (`896` agg) | `3425` | `2892` |
| `1b` | `universal_server.py` Card 4 (`=256`) | `startup_plan` | **`user_explicit`** | `True` | `2026-12-31T01:32:22Z` | `256` | `3402` | `2916` |
| `1c` (pre) | `env -i` Card 4 Omni (UNSET) | `startup_plan` | **`default`** | `False` | `2026-12-31T01:32:43Z` | `1024` | `5255` | **`5043`** |
| `1c` (+192 MiB) | `env -i` Card 4 Omni (ballast) | `startup_plan` | **`default`** | `False` | `2026-12-31T01:32:43Z` | `1024` | **`5255`** *(unchanged!)* | **`4855`** *(`-188` MiB!)* |

---

## Part 2 & Pre-Wave-8 Findings

1. **`--on-card ''` under strict `env -i` fails `rc=127` (medium UX finding):**
   - `bin/arcane: error while loading shared libraries: libsycl.so.9: cannot open shared object file: No such file or directory`.
   - Cause: `universal_server.py` prepends bundled `../lib` to `LD_LIBRARY_PATH` for standalone video binaries (`line 14570`), **not** for `EngineWorker`/`bin/arcane`.
   - Passing `--on-card <pkg>/scripts/on-card.sh` sets `LD_LIBRARY_PATH=<pkg>/lib` and works cleanly under strict `env -i`.
2. **Studio example config warning during `make-release.sh` (low finding):**
   - `[residency] WARNING ignoring unknown top-level settings: voice_server`.
3. **Card-4 `SIGTERM` teardown kernel fault/reset (`journal_fault_delta=+2`, `14 → 16`, NOT `0`):**
   - At `2026-12-30 20:32:58` (immediately during `SIGTERM` teardown after all `/health`, `SSE`, and `WS 101` tests had already passed with `resets=0/0`), Card 4 (`0000:a3:00.0`) logged:
     - `ASID: 2838, Faulted Address: 0x000083ac387e0000, EngineClass: 3 bcs, Fault response: Unsuccessful -EINVAL`
     - `Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=6, state=0x289`
   - Card 4 (`renderD129`) remained online with no wedge, ban, or reset-failed; `0` engine orphans remain.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; zero git tags created; `LOCAL_LAB_DIRTY=0`.
- All `/tmp/v211-*` artifacts removed (`CLEAN`); `0` orphaned engine processes (`NO_ENGINE_PROCS`).
- `journalctl -k --after-cursor` fault delta: **`+2`** (`14 → 16`, Card 4 `bcs` `SIGTERM` teardown event above — updated post-wave cursor recorded in JSON).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `5,357 MiB`; `SwapFree`: `21,866 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
