# Wave-26L Code-Swarm, INT8 XMX XeBit4 MoE Prefill, Wide `f16` KV Unlock & Burst-Coalesce Report

- **Base commit:** `8b3be8e133` (`Wave-26K`)
- **Unified binary:** `arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`
  - **SHA-256:** `a45eef9bdd0fed2d89720e55e8bc24e06a78edffa3135401a9c84c25c0f39d15` (`215 MiB`)
  - **Incremental build:** `W26L_BUILD_SEC=809`, **`7/8` TUs reused (`qwen4_tu.o` ONLY)**, `0` edits under `arcane/include/`, `-DB70_XE_LPG` syntax `rc=0`
  - **ELF `.ze_info` vs W26K:** `images=61 (+0)`, **`kernels=5114 (+0)`**, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, **`new_or_changed=[]`**
- **Kernel faults (`journalctl -k --since "2026-12-23 00:32:43"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — INT8 XMX `XbPf` Routed MoE Prefill + Wide `f16` KV Unlock (`Claude Opus 5.6 high` + `Carbon Pro fc085a0f`)

- **Files:** `arcane/src/models/qwen4_xebit4_prefill_fast.hpp`, `arcane/src/models/qwen4_graph.hpp`, `arcane/tests/test_w25i_qwen4_wide_decode_cpu.cpp`, `arcane/tests/test_w25j_qwen4_wide_b32_cpu.cpp`
- **Audit (`Carbon Pro fc085a0f`):** **`GO-WITH-FIXES`** (`0 P0`, P2 hardenings applied: `[-127, 127]` clamp in `XbPfGateUp`, `int64_t(M)` multiply, `wide_rot_consumer(lw.w_gate_exps)` check on `reuse_rot`).
- **A1 (INT8 XMX `XbPfGateUp` + `XbPfDown`):** Card-4 (`0000:a3:00.0`) median of 40 runs: `M=2048 top-8` `gate_up 767→630 us (1.22×)`, `down 462→427 us (1.08×)`, total `1,493→1,330 us (1.12× even / 1.14× skewed / 1.15× sys)`; `M=512..1024`: `1.02–1.08×`; `grf=128 spill=0 fill=0 priv=0 scratch=0 tb=False`; synthetic rel-L2 vs FP64 `1.4%` (`0.99980` min cos, `0` NaN/Inf). Kill-switches: `B70_QWEN4_XEBIT4_PREFILL_FAST=0` and `B70_XEBIT4_INT8_PREFILL=0`.
- **A2 (remove stale `&& q8_kv` on `MoeBatch::fast_hc`/`grouped`):** `test_w25i` **`270,336` cases PASS**, `test_w25j` **`228,096` cases PASS**.

### 1.1 Live Card-0 Verification (`run_neo2644.sh`)
- **Lossless `0-ULP` `f16` parity:** **`3/3 EXACT=True`** (`xeb` flat P2048, `q4g` flat P2048, `xeb` wide `s16`).
- **Paired `4K`/`8K` quality & coherence (INT8 `XbPf` flat `q8_0`/`f16` + A2 16-slot wide `f16`):** **`9/9 PASS` (`0 new_only_fail`, `0 coherence_bad`, `8/9 same=True`)**.

### 1.2 Live Card-0 Unprofiled (`B70_PROF=0`) Warm-PLE ABBA (`0 → 1 → 1 → 0`, median of 3 after 2 warms)

| Config | Off / Prior (ms / tok/s) | Wave-26L (ms / tok/s) | Speedup |
|---|---:|---:|---:|
| **`xeb_p4096_spd_q8`** | `519.57 ms` (`7,883.5`) | **`399.31 ms` (`10,257.6`)** | **`1.301×`** (`-16.2 ms` vs W26K `415.52`!) |
| **`xeb_p4096_bal_q8`** | `572.54 ms` (`7,154.0`) | **`415.62 ms` (`9,855.2`)** | **`1.378×`** (`-21.4 ms` vs W26K `436.98`!) |
| **`xeb_p8192_bal_q8`** | `1,192.39 ms` (`6,870.2`) | **`876.33 ms` (`9,348.1`)** | **`1.361×`** (`-45.6 ms` vs W26K `921.93`!) |
| **`A2 xeb_s16_8k_f16`** | `24.60 ms` (`650.4`, W26J) | **`16.812 ms` (`951.7`)** | **`1.463×` (`+46.3%`, beats `q4g 17.25 ms`!)** |
| **`q4g_p4096_bal_q8`** *(cold-PLE)* | `620.53 ms` (`6,600.8`) | `621.37 ms` (`6,591.9`) | `0.999×` (zero regression) |

### 1.3 Live `B70_PROF=1` Bucket Proof (`XeBit4 P4096 Bal q8_0`, EOF Exit)
- **`gpu_busy`:** `216.140` (W26K) → **`205.451 ms/step` (`-10.69 ms/step`, `-21.4 ms` per P4096!)**.
  - `moe_gate_up`: `32.556` (W26K FP16) → **`24.131 ms/step` (`474.5 GB/s`, `1.349×`!)**
  - `moe_down`: `24.960` (W26K FP16) → **`21.789 ms/step` (`265.6 GB/s`, `1.146×`!)**
  - *(Note: single `ple_host_gather` NVMe page-in spike added `134.26 ms/step` idle gap on that one cold-cache process; warm-PLE unprofiled ABBA confirmed `415.62 ms`!)*
- **Top remaining `P4096` prefill buckets (`gpu_busy=205.451 ms/step`):** `hc_combine` `26.890 ms` (`546.6 GB/s`), `moe_gate_up` `24.131 ms` (`474.5 GB/s`), `qsa_attn` `23.375 ms` (`1,466 GB/s`), **`moe_down` `21.789 ms` (`265.6 GB/s`)**, `gdn_qkv_gate` `15.973 ms`, `hc_up` `14.455 ms`, `gdn_step` `12.772 ms`, `hc_down_inject` `11.557 ms`.

---

## 2. Live `8K` HTTP `6×1` Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Cell | Out tok/s (vs W26K) | Steady tok/s | Prefill tok/s (vs W26K) | Hit % | Req/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_6x1_shared` `C=96`** | **`1,950.2` (`+10.2%`!)** | **`2,516.7`** | **`102,323.0` (`+17.0%`!)** | **`76.3%`** (`+1.8pp`) | **`457.1`** | **`4,726 / 5,935`** (`-12.8%` p95) | **`23.3 / 99.3`** | `23.296 GiB` |
| **`xeb_6x1_indep` `C=48`** | **`747.9` (`+0.2%`)** | `1,344.3` | **`32,582.2` (`+0.8%`)** | `0.0%` | **`175.3`** | **`9,925 / 10,829`** | `20.8 / 23.5` | `22.332 GiB` |
| `q4g_6x1_shared` `C=96` | `1,602.3` (`-0.8%`) | `2,029.8` | `76,869.5` (`-0.8%`) | `74.5%` | `375.5` | `5,728 / 7,575` | `25.1 / 108.1` | `27.046 GiB` |
| `q4g_6x1_indep` `C=48` | `613.6` (`-4.2%`) | `1,055.7` | `25,000.5` (`-5.1%`) | `0.0%` | `143.8` | `11,895 / 13,801` | `21.4 / 25.2` | `26.108 GiB` |

### 2.1 `#602` `replica_timing` Burst-Coalesce Impact
- **`xeb_6x1_shared` `C=96` spread:** `J: +38.6%` → `K: +30.0%` → **`L: +17.3%` (`10,743..12,599 ms`)**!
  - **5-for-5 cold replicas (`R1..R5`) hit `88,046` (`14/16`, ZERO racing peer misses!)** — `R0` (primed) `94,335` (`10,744 ms`), `R1–R5` `88,046` (`12,243–12,599 ms`).
- **`q4g_6x1_shared` `C=96` spread:** `L: 11,539..15,334 ms (+32.9%)` (`R0=94,335`, `R2/R3/R5=88,046`, `R1/R4=81,765–81,767` — **Wave-26M lead:** deterministic single-flight leader `WR` hold while `leader.lcp_target > leader.pos` eliminates even those last 2 racing peers!).

---

## 3. Track B — Cold-Replica Burst-Coalesce Window (`Kimi K3.2 Flash high`, `Carbon Pro 0a7b3f64` `GO`)

- `arcane/serve/universal_server.py`: `B70_WIDE_BURST_COALESCE_MS` (default `4.0`, clamped `0–50`), `B70_WIDE_BURST_COALESCE_PEERS` (default `4`, clamped `1–32`), `_eligible_lcp_peer_count` (with `len >= _BURST_LCP_MIN_PREFIX` P2 tightening), `_has_started_active_slot`, `notify_all()` on all 5 wake paths.
- `arcane/serve/test_universal_server.py`: `BurstCoalesceWindowTest` (**`190/190` tests OK**).
- PR `#581`: already merged via `2cf7579011`, skipped cleanly without reverting newer `#453`/`#454` notes in `sources.md`.
