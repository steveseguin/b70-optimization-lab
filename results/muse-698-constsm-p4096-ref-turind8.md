# Muse Glimmer W2AG `ConstSM=1` vs `0` vs `XMX=0` `P2048` + `P4096` Lossless Reference (`#698`)

- **Wave:** `b70-677-cache-698-turind8`
- **Verdict:** **`QUALIFIED_PASS`** (all `3` configs × `2` cold prompt lengths passed with `100%` exact `256`-token-ID parity, including the missing `P4096` `ConstSM=0 XMX=0` reference cell; `post_reset_journal_fault_count=0`)
- **Timestamp (UTC):** `2026-12-30T13:04:08Z`
- **Host / Card:** `steve-TURIND8-2L2T`, Card `4` (`0000:a3:00.0`)
- **Pinned Binary:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero C++ rebuild)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`GGUF v3`, `731` tensors: `418 Q4_K`, `313 F32`)
  - Exact model file SHA-256: `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`
- **Config:** `--ctx 5120 --mode lossless --kv f16 --slots 1`, `B70_HOST_CACHE_MB=0` (cold `restored=0` verified on every cell), `256` greedy tokens

## Matrix Results (Cold `restored=0`, Exact 256-Token ID Parity)

| Config | VNNI / `const s/m` | VRAM (GiB) | Load (s) | `P2048` Prefill (tok/s / ms / eval) | `P2048` Decode (tok/s) | `P2048` SHA-256 | `P4096` Prefill (tok/s / ms / eval) | `P4096` Decode (tok/s) | `P4096` SHA-256 |
|---|---|---|---:|---|---|---|---|---|---|
| `constsm1_xmx1` (`1 / 1`) | `417 / 0` | `14.33` | `5.68` | `762.37` / `2686.37` / `2048` | `35.01` | `d3cdc2173b43` | `757.46` / `5407.55` / `4096` | `34.58` | `ff12a10da844` |
| `constsm0_xmx1` (`0 / 1`) | `417 / 0` | `14.33` | `5.75` | `763.35` / `2682.91` / `2048` | `34.97` | `d3cdc2173b43` | `759.48` / `5393.16` / `4096` | `34.54` | `ff12a10da844` |
| `constsm0_xmx0` (`0 / 0`) | `0 / 0` | `15.1` | `2.96` | `475.76` / `4304.73` / `2048` | `33.22` | `d3cdc2173b43` | `474.42` / `8633.77` / `4096` | `32.87` | `ff12a10da844` |

- **`P2048` 3-way exact 256-token-ID parity:** **`true`** (`d3cdc2173b436ca012a07088c28118539a8ea2c1bf300cbacedb7e15e0ea5758`)
- **`P4096` 3-way exact 256-token-ID parity:** **`true`** (`ff12a10da844f7eeec685412776c0269aff5a8765fdd01bbb2bff88e78d63a12`)
- Full `256`-token ID arrays for every config and length are saved in `muse-698-constsm-p4096-ref-turind8.json`.

## Scope Qualification & Earlier Aborted-Harness Incident

- **Uniform Q4_K weights (`const s/m: 0`):** On TurinD8's `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, all `417` packed matrices are uniform (`const s/m: 0` in all 3 banners). Thus this run verifies exact 3-way parity including the missing `P4096` `ConstSM=0 XMX=0` reference cell, while non-uniform `const s/m` block packing remains untested on this GGUF.
- **Cold-prefill fix:** An initial post-reset pass shared the first `2048` prompt tokens between `P2048` and `P4096` with host cache enabled, accidentally hitting the `2048`-tok prefix cache on `P4096`; that pass was replaced by the `B70_HOST_CACHE_MB=0` cold run reported above (`restored=0` verified on every `@@FED` line).
- **Aborted attempt incident (disclosed honestly):** An earlier draft harness threw on `@@FED` regex parsing and called abrupt `proc.kill()` (`SIGKILL`) in `finally:`, triggering an Xe BCS page fault (`0x000083ac387e0000`) / CAT error `[18]` at `07:54:22` local and a BCS engine reset + devcoredump at `07:56:28` local on Card 4 (`0000:a3:00.0`). `sycl-ls` confirmed all `6` B70 cards remained healthy (not wedged). After changing teardown to graceful `Q -> SIGTERM`, the clean post-reset cold run recorded **`0` stderr faults** and **`0` new kernel journal faults**.
- **Fault Gate:** `post_reset_journal_fault_count=0`, `stderr_fault_count=0`, `total_new_gpu_faults_clean_run=0`, `dmesg_fault_delta=null` (`dmesg: read kernel buffer failed: Operation not permitted`).
