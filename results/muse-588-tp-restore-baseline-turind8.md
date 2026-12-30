# Issue #588 — Muse Glimmer Live Multi-Rank Host-Cache Restore Baseline (TurinD8)

- **Wave:** `b70-644-588-turind8` | **Status:** `QUALIFIED_PASS`
- **Host:** `steve-TURIND8-2L2T` | **Topology:** `TP1` (`a3`), `TP2` (`03,23`), `TP4` (`03,23,43,83`)
- **Engine binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero rebuild)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`
- **Config:** `--ctx 33280 --kv f16 --mode balanced --slots 1`, warm `B70_HOST_CACHE_MB=2048`, `suffix=16 tok`, `G 64`
- **Exact KV snapshot formula verified against `[Muse-HC] req_done: used_bytes`:** `52` layers (`39` SWA `w=2048`, `13` global), `n_kv_heads=2`, `head_dim=128`, FP16 K+V (`TP1/TP2 P4096`: `136,314,880 B` exact match; `TP4 P4096`: `272,629,760 B` exact match due to `kv_rep=2` replication across 4 ranks).
- **Note on `rep2`:** `rep1` restores `L` (`eval=16`) and then `finish_request()` saves `L+16`, so `rep2` restores all `L+16` tokens (`eval=0`). Bandwidth below uses the exact `restored_tokens` byte count.

## Restore Latency & Aggregate Bandwidth (`stage=0` direct vs `stage=1` rank-0 pinned staging)

| TP | Prompt | Rep | `restored` | `eval` | Exact Total Bytes | Cold `pf_ms` | `stage=0` `restore_ms` (GB/s) | `stage=1` `restore_ms` (GB/s) | `s1/s0` Speedup | Cold / `s0` Total Fed |
|---|---|---|---|---|---|---|---|---|---|---|
| `TP1` | `P4096` | 1 | 4096 | 16 | 136,314,880 | 2273.83 | 34.15 (3.99) | 24.88 (5.48) | 1.37× | 17.2× |
| `TP1` | `P4096` | 2 | 4112 | 0 | 136,527,872 | 2273.83 | 22.33 (6.11) | 25.21 (5.42) | 0.89× | 101.8× |
| `TP1` | `P16384` | 1 | 16384 | 16 | 299,892,736 | 9387.44 | 51.09 (5.87) | 50.30 (5.96) | 1.02× | 43.6× |
| `TP1` | `P16384` | 2 | 16400 | 0 | 300,105,728 | 9387.44 | 41.35 (7.26) | 50.69 (5.92) | 0.82× | 226.9× |
| `TP1` | `P32768` | 1 | 32768 | 16 | 517,996,544 | 20099.58 | 76.67 (6.76) | 84.48 (6.13) | 0.91× | 59.8× |
| `TP1` | `P32768` | 2 | 32784 | 0 | 518,209,536 | 20099.58 | 72.57 (7.14) | 84.41 (6.14) | 0.86× | 276.8× |
| `TP2` | `P4096` | 1 | 4096 | 16 | 136,314,880 | 1617.71 | 35.71 (3.82) | 31.40 (4.34) | 1.14× | 12.8× |
| `TP2` | `P4096` | 2 | 4112 | 0 | 136,527,872 | 1617.71 | 22.82 (5.98) | 24.98 (5.46) | 0.91× | 70.9× |
| `TP2` | `P16384` | 1 | 16384 | 16 | 299,892,736 | 6648.44 | 52.77 (5.68) | 52.52 (5.71) | 1.00× | 31.2× |
| `TP2` | `P16384` | 2 | 16400 | 0 | 300,105,728 | 6648.44 | 42.55 (7.05) | 47.26 (6.35) | 0.90× | 156.1× |
| `TP2` | `P32768` | 1 | 32768 | 16 | 517,996,544 | 14313.00 | 82.86 (6.25) | 84.32 (6.14) | 0.98× | 41.5× |
| `TP2` | `P32768` | 2 | 32784 | 0 | 518,209,536 | 14313.00 | 68.69 (7.54) | 77.87 (6.66) | 0.88× | 208.2× |
| `TP4` | `P4096` | 1 | 4096 | 16 | 272,629,760 | 2162.12 | 70.92 (3.84) | 66.67 (4.09) | 1.06× | 10.4× |
| `TP4` | `P4096` | 2 | 4112 | 0 | 273,055,744 | 2162.12 | 45.51 (6.00) | 47.83 (5.71) | 0.95× | 47.5× |
| `TP4` | `P16384` | 1 | 16384 | 16 | 599,785,472 | 8818.65 | 105.66 (5.68) | 105.79 (5.67) | 1.00× | 18.9× |
| `TP4` | `P16384` | 2 | 16400 | 0 | 600,211,456 | 8818.65 | 84.82 (7.08) | 91.40 (6.57) | 0.93× | 103.9× |
| `TP4` | `P32768` | 1 | 32768 | 16 | 1,035,993,088 | 18455.82 | 164.79 (6.29) | 166.25 (6.23) | 0.99× | 30.9× |
| `TP4` | `P32768` | 2 | 32784 | 0 | 1,036,419,072 | 18455.82 | 137.19 (7.55) | 146.45 (7.08) | 0.94× | 134.5× |

## Save (`keep_ms`) at `P4096` Seed (`[Muse-HC] req_done:`)

| TP | `used_bytes` | `stage=0` `keep_ms` | `stage=1` `keep_ms` | `s1/s0` Ratio |
|---|---|---|---|---|
| `TP1` | 136,314,880 | 44.24 | 53.79 | 1.22× (slower) |
| `TP2` | 136,314,880 | 45.89 | 57.29 | 1.25× (slower) |
| `TP4` | 272,629,760 | 95.33 | 112.63 | 1.18× (slower) |

## 64-Token Greedy Parity

| Length | TP | Intra-TP (`cold == s0_r1 == s0_r2 == s1_r1 == s1_r2`) | Cross-TP Match | SHA-256[:12] |
|---|---|---|---|---|
| `P4096` | `TP1` | `True` | YES | `6028959b9ad1` |
| `P4096` | `TP2` | `True` | YES | `6028959b9ad1` |
| `P4096` | `TP4` | `True` | YES | `6028959b9ad1` |
| `P16384` | `TP1` | `True` | YES | `fe7d3d1f8801` |
| `P16384` | `TP2` | `True` | YES | `fe7d3d1f8801` |
| `P16384` | `TP4` | `True` | YES | `fe7d3d1f8801` |
| `P32768` | `TP1` | `True` | TP1==TP2 only | `266331721538` |
| `P32768` | `TP2` | `True` | TP1==TP2 only | `266331721538` |
| `P32768` | `TP4` | `True` | DIFF vs TP1/TP2 (idx 4/64) | `50ba7d450a99` |

## Key Findings & Caveats

- **Aggregate host→device bandwidth ceiling (~6.0–7.6 GB/s across all TP counts):** warm `rep2` hits `~6.0–6.1 GB/s` at `P4096`, `~7.1–7.3 GB/s` at `P16384`, and `~7.1–7.6 GB/s` at `P32768` across `TP1`, `TP2`, and `TP4` — showing serialized host-memory/`q.memcpy` throughput dominates rather than per-card PCIe.
- **`TP4` replication penalty:** `n_kv_heads=2` forces `kv_rep=2` on `TP4`, doubling total snapshot size (`1.04 GB` vs `518 MB` at `P32768`) and doubling restore latency (`137.19 ms` vs `68.69–72.57 ms` at `stage=0 rep2`).
- **Keep `B70_MUSE_HC_PINNED_STAGE=0` as default:** `stage=1` (rank 0 only) improved cold-touch `P4096 rep1` (`TP1`: `34.15→24.88 ms`, `TP2`: `35.71→31.40 ms`, `TP4`: `70.92→66.67 ms`) but was **9–18% slower** on every warm `rep2` restore and **15–20% slower** on `P4096` save `keep_ms`, because staging adds a pageable→pinned CPU copy overhead that exceeds any DMA gain once snapshots are hot in DRAM/L3.
- **`TP4` `P32768` cross-TP drift (honest qualification):** `cold`, `stage=0`, and `stage=1` all matched identically inside `TP4` (`50ba7d450a99`), confirming zero cache-restore corruption; `TP4` diverged from `TP1/TP2` (`266331721538`) at token index `4/64` (`TP1=[18647, 373, 262, ...]`, `TP4=[6105, 262, 1936, ...]`) under `balanced` mode.
- **Fault hygiene:** `dmesg_fault_delta: null` (`dmesg` restricted); `total_new_gpu_faults: 0`, `stderr_fault_count: 0`, `skips_oversize: 0`. `TP4 P32768` recorded `evictions=5` cleanly inside `B70_HOST_CACHE_MB=2048` (`hits=6, misses=3`). 0 new GPU faults/hangs/resets/CAT errors/coredump creations after wave start cursor. One unrelated cleanup info line matched the broad regex: 'kernel: xe 0000:a3:00.0: [drm] Xe device coredump has been deleted.' at 08:57:31 (auto-expiry of an older prior-wave Card 4 dump).
