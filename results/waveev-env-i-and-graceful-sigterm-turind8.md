# Wave EV (`c034b27154`) Strict `env -i` Tarball, Graceful `SIGTERM`, & `#804` Verification (`steve-TURIND8-2L2T`)

- **Wave:** `b70-waveev-env-i-and-graceful-sigterm-turind8`
- **HEAD commit:** `c034b27154225e673eecb582cd44233816b112d9`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**pre-Wave-2/3 binary; packaging/protocol/correctness only — NO vision speed claims**)
- **Tarball:** `arcane-v2.11-waveev-dryrun-bmg_g31-ubuntu2404-x86_64.tar.gz` (`91 MiB`, `sha256: b772ecb54e2fed047640846bfdb8d4d7263fdf3189cf4c337d0ac07134e66dda`, `make-release.sh rc=0`, `env -i smoke-test.sh rc=0`, staging dirs cleaned)
- **Result:** **4/4 Wave EV Fixes Verified PASS** (with 1 documented env-only nuance on Fix #4) — **`journal_fault_delta=0` across all tests including active Card-4 `SIGTERM` teardown!**

## Verification Matrix

| # | Wave EV Fix | Result | Key Evidence |
|---:|---|---|---|
| 1 | Direct `env -i` `universal_server.py --on-card ""` (`_prepend_bundled_lib_dir`) | **PASS** | `ldd -r` `12/12` clean; `0` oneAPI env/maps leaks; Card-4 `MiniCPM-o-5.5 --omni` `native_omni=True` (`r4=23.962 GiB`); SSE `'ENV_I_SSE_OK'` (`259.29 ms`, `stop`); WS `101` `'ENV_I_WS_OK'` (`86.23 ms`, `completed`) |
| 2 | Zero `residency` / `voice_server` warnings | **PASS** | `make-release.sh`: `0` warnings; `b70 doctor` (`rc=0`): `0` warnings |
| 3 | Graceful `SIGTERM` (`Q\n` + stdin-close drain) on active Card-4 engine | **PASS** | `MiniCPM-o-5.5 --omni`: `sigterm_to_exit_s=0.614 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**; `Muse`: `0.664 s`, `rc=0`, `orphans=0`, **`delta=0`** |
| 4 | `#804` comment #6 (`cap_source='user_explicit'` over inherited `B70_HOST_CACHE_SOURCE=planner_auto`) | **PASS** (`4a`) / nuance (`4b`) | **`4a` (`POST /admin/models/load` `host_cache_mb: 256`, `daemon.py:352-357`):** HTTP `200`, `cap_source="user_explicit"`, `explicit_override=True`, `per_replica_cap_mib=256`, `aggregate_cap_mib=256` (`startup_mem=4441`, `live_mem=3839`). **`4b` (env-only nuance):** see below |

### Fix #4b Env-Only Nuance Note

When `B70_HOST_CACHE_MB=256` and `B70_HOST_CACHE_SOURCE=planner_auto` were both passed purely via process environment (without a `host_cache_mb` field in `POST /admin/models/load`), both direct `universal_server.py` and `cli/b70 serve` preserved `cap_source="planner_auto"` and `explicit_override=False` (`per_replica_cap_mib=256`). `cli/b70_cli/daemon.py:357` rewrites `plan.env["B70_HOST_CACHE_SOURCE"] = "user_explicit"` specifically when `payload.get("host_cache_mb") is not None`. Worth knowing if a caller overrides via env vars alone.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`; `/tmp/v211-waveev-*` cleaned.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-omni-`SIGTERM` `16`, post-wave `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- `MemAvailable post=4446.6 MiB`, `SwapFree post=21843.3 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
