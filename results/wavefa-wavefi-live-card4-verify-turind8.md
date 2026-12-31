# Wave FA + Wave FI Live Card-4 Verification (`steve-TURIND8-2L2T`)

- **Wave:** `b70-wavefa-wavefi-live-card4-verify-turind8`
- **HEAD commit:** `553d564a6d43e3e4d00957357b305c7fcbd93e8a` (includes Wave FA `b94778ea15` & Wave FI `c162bec44`)
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**pre-Wave-2/3 binary — protocol/correctness only, NO vision speed claims**)
- **Result:** **ALL PASS** — **Wave FA `4/4` policies PASS** (`SIGTERM 1.365 s`, `delta=0`) + **Wave FI `3/3` clean-machine checks PASS** (`SIGTERM 0.815 s`, `delta=0`).
- **Post-wave memory:** `MemAvailable=3,956.2 MiB` (`3.86 GiB`), `SwapFree=21,899.5 MiB` (`21.39 GiB`).

## Part 1 — Wave FA (`b94778ea15`) Live Card-4 `minicpm-o-5.5 --omni` Video Policies

| Case | Result | Key Evidence |
|---|---|---|
| **1a: Default `full` (HTTP)** | **PASS** | `HTTP 200` (`304.98 ms`), `X-Arcane-Vision-Policy: full`, `X-Arcane-Max-Slice-Nums: 9`, `vision_meta.vision_policy="full"`, `slice_cache_hits=null` |
| **1a: Default `full` (WS)** | **PASS** | `HTTP 101`, `appended`: `policy="full"`, `scope_label="fresh_full_detail"`, `is_fresh_full_detail=true`, `max_slice_nums=9`, `response.status="completed"` |
| **1b: `exact_slice_cache`** | **PASS** | `HTTP 101`, `policy="exact_slice_cache"`, `slice_cache_hits=null`, `slice_cache_misses=null` (clean pre-Wave-7 degradation, 0 fabricated hits) |
| **1c: `adaptive_overview` + `request_hd`** | **PASS** | `HTTP 101`, frames 1–2: `adaptive_overview_ms1` (`max_slice_nums=1`) → `hd_requested=true` → frame 3: `adaptive_ondemand_hd_ms9` (`max_slice_nums=9`, `is_hd_frame=true`, `hd_reason="user_zoom"`, `is_fresh_full_detail=false`) |
| **1d: Invalid `?video_policy=bogus`** | **PASS** | Fail-closed **`HTTP/1.1 400 Bad Request`** before WS upgrade |

## Part 2 — Wave FI (`c162bec44`) Clean-Machine Standalone `install-b70.sh` & `env -i` Zero-oneAPI Tarball

- **Packaged tarball:** `arcane-v2.11-wavefi-check-bmg_g31-ubuntu2404-x86_64.tar.gz` (`95,245,270` B, `make-release.sh rc=0`, smoke-test + zero-oneAPI check passed). All git checkouts deleted before checks.
- **2a (`env -i python3 -I -B _load_host_ram_module()`):** **PASS** — resolved directly to `extracted/serve/host_ram.py` (0 git repo path refs).
- **2b (`env -i b70 doctor`):** **PASS** — `rc=0`, `B70 Runtime: OK (extracted)`, `6/6` Arc Pro B70 detected free.
- **2c (`env -i` live Card-4 `muse` serve):** **PASS** — loaded in `8,023.1 ms`, `/health` `cap_source="user_explicit"`, `per_replica_cap_mib=256`, `explicit_override=true`, `status="ok"`, chat HTTP `200` (**`ENV_I_CLEAN_OK`**, `2,932.9 ms`), graceful `SIGTERM` **`0.815 s`** (`rc=0`, `orphans=0`, `journal_fault_delta=0`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
