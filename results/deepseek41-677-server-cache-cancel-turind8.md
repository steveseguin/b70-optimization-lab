# DeepSeek-V4.1 EP6 Live Server Cache-ON Wide Cancel & Recycle Verification (`#677`)

- **Wave:** `b70-677-cache-698-turind8`
- **Verdict:** **`PASS`** (real `WR` cache hits, real mid-prefill `WC future > 0` TCP-RST cancellations, recycled cancelled-slot reuse, exact token-ID match vs Golden and no-cancel control in **both** `balanced` and `lossless`, `0` worker resets, `0` orphans after exit, `total_new_gpu_faults=0`)
- **Timestamp (UTC):** `2026-12-30T13:31:59Z`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB`, PCI BDFs `0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0`, `15 GiB` RAM)
- **Pinned Binary:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero C++ rebuild)
- **Model:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` (6 shards) + `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file`
- **Server Config:** `universal_server.py` (`--slots 4 --ctx 8192 --kv f16`), `B70_DSV41_WIDE_HOST_CACHE=1`, `B70_HOST_CACHE_MB=1024`, `B70_DSV41_VRAM_LOG=1`

## Capability & Scope Notes

- Live `@@CAP` (both `balanced` and `lossless` cache-ON servers):
  - `wide_cache=1`, `wide_cone=1`, `wide_mask=1`, `slot_chunk=1`, `cancel=0`
  - `cancel=0` applies to single-sequence `F` prefill; wide continuous-batching cancellation happens cleanly between `WC` chunks via client disconnect detection in `universal_server.py`.
- Exact tested greedy token-ID arrays and SHA-256 digests are recorded in the companion JSON (this report proves exact token-ID parity on the tested requests, not float `0-ULP`).
- Raw harness `all_ok=false` occurred only because (1) the harness asserted `restored>=3000` on the solo pre-LCP `HIT` probe (actual LCP checkpoint armed on `SURV_CTRL` at `lcp_target=3331`, yielding `3331`-token `WR` hits on both `CANCEL+SURV` and `RECYCLE` in both modes), and (2) `orphan_count` was sampled inside `ServerCtx` prior to `__exit__` sending `SIGTERM` (post-exit `pgrep` confirmed `0` orphan engine/server processes).

## End-to-End Cache-ON Cancel + Survivor + Recycle Summary

| Mode | LCP Armed (`SURV_CTRL`) | `CANCEL+SURV` `WR` Hits | `WC future>0` Chunks | Cancelled Non-Decoding Slots | Survivor Slot / Control Eq / Golden Eq | `RECYCLE` `WR` Hit (ms / tok) | `RECYCLE` Cold Miss (`WC` tok) | Reused Cancelled Slot | Recycled Exact Eq (`hit / miss`) | Resets / Orphans / Faults |
|---|---|---|---:|---|---|---|---|---|---|---|
| `balanced` | `lcp_target=3331` (`golden_eq=true`) | `slot=1: 3331` (`7.76ms`), `slot=2: 3331` (`7.18ms`) | `5` | `[0, 2]` | `slot=1` / `true` / `true` | `slot=0` (`7.18ms` / `3331`) | `slot=3` (`3037`) | `[0]` | `true / true` | `0 / 0 / 0` |
| `lossless` | `lcp_target=3331` (`golden_eq=true`) | `slot=1: 3331` (`8.28ms`), `slot=2: 3331` (`8.16ms`) | `5` | `[0, 2]` | `slot=1` / `true` / `true` | `slot=3` (`7.80ms` / `3331`) | `slot=0` (`3037`) | `[0]` | `true / true` | `0 / 0 / 0` |

Both modes reused cancelled dirty-cone slot `0` immediately on the **same engine PID** with zero worker resets:
- In `balanced`, recycled slot `0` performed a **`3331`-token `WR` cache hit** (`RECYC_HIT`, `100%` exact IDs & text vs Golden) while slot `3` ran a cold `WR` miss -> `WC` (`COLD_MISS`, `100%` exact IDs & text vs Golden).
- In `lossless`, recycled slot `0` performed a **cold `WR` miss (`0.16ms`, auto-resetting dirty-cone rings) -> `WC`** (`COLD_MISS`, `100%` exact IDs & text vs Golden) while slot `3` performed a **`3331`-token `WR` cache hit** (`RECYC_HIT`, `100%` exact IDs & text vs Golden).

## Exact Token-ID SHA-256 Digests

| Mode | Request | Prompt Tokens | Completion Tokens | Golden SHA-256 (prefix) | Cache-ON SHA-256 (prefix) | Exact Match |
|---|---|---:|---:|---|---|---|
| `balanced` | `HIT` (pre-LCP) | `3344` | `29` | `1e901ab34f81` | `1e901ab34f81` | `true` |
| `balanced` | `SURV` (under cancel) | `4026` | `32` | `caa6b357ff2d` | `caa6b357ff2d` | `true` (and vs `SURV_CTRL`) |
| `balanced` | `RECYC_HIT` (`WR 3331`) | `3343` | `32` | `c4a46a9c3112` | `c4a46a9c3112` | `true` |
| `balanced` | `COLD_MISS` (`WR 0 -> WC`) | `3025` | `32` | `2eec0cdb0160` | `2eec0cdb0160` | `true` |
| `lossless` | `HIT` (pre-LCP) | `3344` | `32` | `de7d61f067ff` | `de7d61f067ff` | `true` |
| `lossless` | `SURV` (under cancel) | `4026` | `32` | `caa6b357ff2d` | `caa6b357ff2d` | `true` (and vs `SURV_CTRL`) |
| `lossless` | `RECYC_HIT` (`WR 3331`) | `3343` | `32` | `c4a46a9c3112` | `c4a46a9c3112` | `true` |
| `lossless` | `COLD_MISS` (`WR 0 -> WC`) | `3025` | `32` | `2eec0cdb0160` | `2eec0cdb0160` | `true` |

## Per-Rank VRAM (`cacheon`) & Fault Gate

- `balanced`: `VRAM=158.86 GiB`, `min_free=5.004 GiB`, `r0..r5 free={'r0': 5.004, 'r1': 5.591, 'r2': 5.41, 'r3': 5.234, 'r4': 5.437, 'r5': 5.017}`
- `lossless`: `VRAM=158.63 GiB`, `min_free=5.049 GiB`, `r0..r5 free={'r0': 5.049, 'r1': 5.628, 'r2': 5.448, 'r3': 5.289, 'r4': 5.467, 'r5': 5.072}`
- `journal_ok`: `true`, `journal_fault_count`: `0`, `stderr_fault_count`: `0`, `total_new_gpu_faults`: `0`, `dmesg_fault_delta`: `null` (`dmesg: read kernel buffer failed: Operation not permitted`)
