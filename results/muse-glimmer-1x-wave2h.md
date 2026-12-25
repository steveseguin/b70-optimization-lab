# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2H Receipt

- **Binary:** `0a5fbb3990f1ef9e210927ec57cfa978819d13aea70b35f8c171d77067fa1340` (baseline Wave-2G `c23905339406...`)
- **Scope:** `muse_tu.o` ONLY (`muse_glimmer_{q8p_int8,kq_int8,tree,graph}.hpp`, `test_muse_2h_mixed_qkv_hybrid_kv_gpu.cpp`)
- **Build & Spill Audits:** `6/8` cached TUs reused (`muse_tu.o` + upstream Wave-29I `mla_moe_tu.o`), `images=63`, `kernels=5695 (+10)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`, raw `audit.py {'kernels': 601, 'bad': 0}`.

## Key Changes
1. **Hybrid KV (`B70_MUSE_HYBRID_KV=0|1`, default `0`, requires `--kv q8_0`):** Keeps 39 SWA-2048 layers in `f16` (`312 MiB`, unlocking `qk_prep`, `gqa16_xmx`, and `fa2_128` on 75% of layers!) and 13 global layers in `q8_0` (`6.91 GiB` @ `1M`). Under `--kv f16`, warns and ignores so Lossless stays 100% all-`f16` `0-ULP`. Preserves 7-field `MuseLayerKvDesc` & `launch_compact_muse_kv_path<Q8>` ABI (`CompactMuseKvPathHybridKernel` added separately; `hc_key` bit `1` encodes `hybrid_kv_`).
   - **Full `1M` context (`ctx=1048576`) `UD-Q5_K_XL` + DFlash-2 on 1× 32 GiB B70:** **`VRAM = 29.44 GiB`**, `17*23=391` PASS (`rc=0`, `0` faults)!
   - **Hybrid vs all-`q8_0` @ `8K`:** `math` **`152.28 → 171.77 tok/s (+12.8%)`**, `P2048` **`1,716.6 → 1,970.5 tok/s (+14.8%)`**, `attention` **`5.884 → 2.863 ms/step (2.06×!)`**, `qk_norm_rope_kv` **`0.978 → 0.622 ms (234 → 78 lnch)`**, `wall` **`54.969 → 52.755 ms`**, `B70_HOST_CACHE=1` prefix-hit roundtrip **`restored2=182` (`16205f7a629c == 16205f7a629c`)**.
2. **Empirical Mixed `QkvGate` (`B70_MUSE_KQ_MIXED_QKV=1|0`, default `1`):** Cold-DRAM sweep (incl. asymmetric `WKA:WKB`) proved `(Q8_0_P, Q6_K)` (`0.992×` max) and `(Q8_0_P, Q5_K)` (`0.985×` max) are slower fused — disabled via `mixed_ks` + `if constexpr` so `Q80` mixed kernels are not instantiated. Enabled **`(Q6_K, Q5_K) WK=3:3` (`94.6 → 91.8 us`, `478.4 GB/s`, `1.031×` cold-DRAM win)** → live `qkv_gate` **`117.0 → 109.0` launches (`-8`)**, `5.876 → 5.827 ms` (`458.0 → 461.8 GB/s`; vs `ablation_off` `5.857 ms`).
3. **`Q8_0_P wo WK=1` (`K <= 4096`) + `Q5_K head WN=4` (`B70_MUSE_KQ_HEAD_WN=0|1|2|4`):** Cold-DRAM `Q8_0_P wo`: `66.7 → 65.1 us` (`+2.5%`, live `wo` `2.604 → 2.581 ms`, `461.4 → 465.5 GB/s`); `Q5_K head WN=4`: `M=16` `1845.8 → 1838.0 us` (`1.004×`, bitwise exact, 0 SLM, live `head` `1.815 → 1.812 ms`, `510.3 GB/s`).

## Audits (0 P0s)
- **Carbon Pro (`5c8a9712`):** **`SHIP`** (`0 P0 / 0 P1 / 5 P2`) — zero missed `quality_.q8_kv` sites, Lossless `0-ULP` guarantee verified even with `B70_MUSE_HYBRID_KV=1`.
- **Codex Astra 6.3 `high`:** `FIX-FIRST` (`0 P0 / 2 conservative P1 / 3 P2` — P1s note non-Lossless INT8 FP32 reduction order; `relL2 <= 9.69e-8` verified).
- **All clean P2s folded:** explicit pair dispatch returning `false` on unmatched/disabled in `try_mixed_int8`, `ma.n[3] == 0` + `int64_t` width sum in `mixed_qkv_ok`, arg/grid overflow guards + `<limits>/<stdexcept>` in `launch_compact_muse_kv_path_hybrid`, checked `size_t` math in `kv_pair_bytes`/`kv_bytes`/`rank_snapshot_bytes`.
- **Post-fix standalone `final2`:** **`GPU_MUSE_2H PASS checks=679 failures=0`**, `audit.py {'kernels': 622, 'bad': 0}`, `syn.sh bmg rc=0 errors=0 warnings=0`, `lpg rc=0 errors=0`, `NEW_GPU_FAULTS=0`.

## Live Card-0 Results (`UD-Q5_K_XL` + `dflash-Q4_K_M`, `effort=low`, `gen=256`, `TOTAL_NEW_GPU_FAULTS=0`)
| Arm | Ctx / KV | Mean tok/s | Code | Math | Prose | P2048 | P4096 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `plain_ll` | `8K / f16` | `25.257` | `25.264` | `25.261` | `25.245` | `465.2` | `451.7` | 3/3 golden SHAs + P2048/P4096 exact |
| `plain_ll` (`HYB=1`) | `8K / f16` | `25.237` | `25.211` | `25.249` | `25.251` | — | — | Warning logged; 3/3 golden SHAs |
| `df2_ll` (`spec=3`) | `8K / f16` | `49.707` | `49.728` | `59.836` | `39.556` | — | — | 3/3 golden SHAs |
| `df2_bal` (auto) | `8K / f16` | `104.470` | `96.121` | `157.139` | `60.150` | `2,073.2` | `2,014.6` | Default `p256` |
| **`df2_spd` (auto)** | `8K / f16` | **`124.416`** | **`113.572`** | **`194.284`** | **`65.391`** | `2,077.1` | **`2,020.6`** | **`wall=47.912 ms`, `524.0 lnch` (ATH)** |
| `df2_spd` (`q8_0`) | `8K / q8_0` | — | — | `152.277` | — | `1,716.6` | — | `attn 5.884 ms`, `839 lnch` |
| **`df2_spd` (`HYB=1`)** | `8K / q8_0` | — | — | **`171.772`** | — | **`1,970.5`** | — | **`attn 2.863 ms`, `683 lnch`, `22.58 GiB`** |
| **`df2_spd` (`HYB=1`)** | **`1M / q8_0`** | — | — | — | — | — | — | **`VRAM=29.44 GiB`, `17*23=391` PASS** |

*(Note: `df2_spd` `124.416` vs Wave-2G `120.376` combines real `-0.049 ms/step` kernel savings with speculative acceptance shift on `code`/`prose` from changed FP32 reduction order.)*

- **Safety:** `O mode 1→0→2→0` (`14e42e803951` ×5), `mid_seq_err == "@@ERR bad_option"`, `code64 == 874876ba89b7`, CLI `17*23=391` PASS, `TOTAL_NEW_GPU_FAULTS=0`.
