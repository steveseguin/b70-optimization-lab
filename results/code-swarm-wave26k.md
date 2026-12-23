# Wave-26K Code-Swarm, XeBit4 INT8 XMX Prefill & Consensus LCP Report

- **Base commit:** `dc0f3c9281` (`Wave-26J`)
- **Unified binary:** `arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`
  - **SHA-256:** `5a888ec1a97d780e1a4d65668130a5f477dd939e0e4bcd94e24d5ae7e2d6d0f6` (`215 MiB`)
  - **Incremental build:** `qwen4_tu.o` ONLY (`7/8` TUs reused at compile, `8/8` reused at link; `W26K_LINK_SEC=559`, `0` warnings; `arcane/scripts/build.sh` updated with opt-in `B70_MIN_MEM_GB` override, default unchanged at `5`, plus `new_jobs >= 1` clamp)
  - **ELF `.ze_info` vs W26J:** `images=61 (+0)`, **`kernels=5114 (+6 exact)`**, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, **`new_or_changed=[]`**
- **Kernel faults (`journalctl -k --since "2026-12-22 23:41:53"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — XeBit4 W4A8 INT8 XMX Dense Prefill Fast Path (`Claude Opus 5.6 high` + `Carbon Pro 9c74efc0`)

- **Files:** NEW `arcane/src/models/qwen4_xb_prefill_fast.hpp`, EDIT `arcane/src/models/qwen4_graph.hpp` (strictly 1-TU `qwen4_tu.o`, `0` edits under `arcane/include/`)
- **Independent Audit (`Carbon Pro 9c74efc0`):** **`GO-WITH-FIXES`** — all 4 fixes applied prior to build (`M >= 1024` guard on fused `shexp_gate_up`, `xb_rotation_same` across `wq/wk/wv` + `wide_rot_consumer(w)`, stale bit-identity comment fix, `aligned_hc(a.scale)` check).
- **Card-4 (`0000:a3:00.0`) standalone:** `M=2048` aggregate `45.50 → 36.23 ms/step` (**`1.256×`**, saves `9.27 ms/step`), `M=1024` `23.27 → 18.40 ms` (`1.265×`), `M=512` `11.80 → 9.15 ms` (`1.290×`), `6/6` new kernels `grf=128 spill=0 priv=0 scratch=0 tb=False`, `CLEAN_LPG_SYNTAX_RC=0`.

### 1.1 Live Card-0 Verification (`run_neo2644.sh`, `B70_QWEN4_XB_PREFILL_FAST=0` vs `1`)
- **Lossless `0-ULP` `f16` parity:** **`3/3 EXACT=True`** (`xeb` flat P2048, `q4g` flat P2048, `xeb` wide).
- **Paired chat-templated `4K`/`8K` quality (`XeBit4`, `q8_0` & `f16`):** **`8/8 PASS` (`0 new_only_fail`, `0 coherence_bad`, `7/8 same=True`)**.

### 1.2 Live Card-0 Unprofiled (`B70_PROF=0`) ABBA (`0 → 1 → 1 → 0`, **5-for-5 Wins**)

| Config | XB_PF=0 (ms / tok/s) | XB_PF=1 (ms / tok/s) | Speedup | Notes |
|---|---:|---:|---:|---|
| **`xeb_p4096_bal_q8`** | `601.34 ms` (`6,811.5`) | **`436.71 ms` (`9,379.3`)** | **`1.377×`** | Cold first run `749.85 ms` |
| **`xeb_p4096_bal_q8` (warmed 2×512)** | `452.39 ms` (`9,054.1`) | **`436.98 ms` (`9,373.4`)** | **`1.035×`** | Steady `runs=[(0,452.2),(1,437.88),(1,436.08),(0,452.58)]` |
| **`xeb_p8192_bal_q8`** | `1,008.80 ms` (`8,120.5`) | **`921.93 ms` (`8,885.7`)** | **`1.094×`** | Steady `954.43 → 921.93 ms` (`1.035×`) |
| **`xeb_p4096_spd_q8`** | `521.15 ms` (`7,859.5`) | **`415.52 ms` (`9,857.4`)** | **`1.254×`** | **`-105.6 ms` saved (`runs=532/415/416/510`)!** |
| **`xeb_p4096_bal_f16`** | `476.31 ms` (`8,599.4`) | **`428.11 ms` (`9,567.7`)** | **`1.113×`** | **`-48.2 ms` saved (`runs=465/428/428/487`)!** |
| **`q4g_p4096_bal_q8`** | `576.09 ms` (`7,110.1`) | **`570.69 ms` (`7,177.2`)** | **`1.009×`** | Zero regression |

### 1.3 Live `B70_PROF=1` Prefill Bucket Proof (`XeBit4 P4096 Bal q8_0`, EOF Exit)
- **`wall`:** `225.951 → 218.609 ms/step` (**`-7.342 ms/step`**, `gpu_busy 98.5% → 98.9%`), **`launches/step`: `1,433.5 → 1,313.5` (`-120` launches/step)**, **`idle_gaps`: `3.361 → 2.336 ms/step` (`-1.025 ms/step`)**.
- **All 5 targeted `qwen4_xb` sites + `shexp_down`:**
  - `gdn_qkv_gate`: `18.774 → 15.705 ms/step` (**`-3.069 ms`, `1.195×`**)
  - `gdn_out`: `6.063 → 3.993 ms/step` (**`-2.070 ms`, `1.518×`, `60 → 30 lnch`**)
  - `qsa_qkv`: `5.263 → 4.170 ms/step` (**`-1.093 ms`, `1.262×`**)
  - `qsa_gate_out`: `3.681 → 2.854 ms/step` (**`-0.827 ms`, `1.290×`, `30 → 20 lnch`**)
  - `shexp_down`: `3.229 → 2.670 ms/step` (**`-0.559 ms`, `1.209×`, `80 → 40 lnch`**)
  - `shexp_gate_up`: `3.189 → 2.974 ms/step` (**`-0.215 ms`, `1.072×`, `120 → 80 lnch`**)
- **Top remaining `P4096` prefill buckets (Wave-26L leads):** `moe_gate_up` `32.556 ms` (`14.89%`, `351.7 GB/s`), `hc_combine` `26.839 ms` (`12.28%`, `547.6 GB/s`), `moe_down` `24.960 ms` (`11.42%`, **`231.9 GB/s`**), `qsa_attn` `23.333 ms` (`10.67%`, `1,469 GB/s`), `hc_up` `14.467 ms` (`6.62%`, `337.1 GB/s`), `gdn_step` `12.742 ms` (`5.83%`), `hc_down_inject` `11.491 ms` (`5.26%`, `249.5 GB/s`).

---

## 2. Live `8K` HTTP `6×1` Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Cell | Out tok/s (vs W26J) | Steady tok/s | Prefill tok/s (vs W26J) | Hit % | Req/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_6x1_shared` `C=96`** | **`1,770.1` (`+7.4%`!)** | **`2,245.7`** | **`87,482.9` (`+12.4%`!)** | **`74.5%`** (`+1.8pp`) | **`414.9`** | **`5,158 / 6,805`** (`-14.3%` p95) | `23.4 / 102.7` | `23.290 GiB` |
| **`xeb_6x1_indep` `C=48`** | **`746.7` (`+7.2%`!)** | **`1,380.2`** | **`32,333.4` (`+10.6%`!)** | `0.0%` | **`175.0`** | **`10,022 / 11,232`** | `20.8 / 22.8` | `22.318 GiB` |
| **`q4g_6x1_shared` `C=96`** | **`1,614.8` (`+16.8%`!)** | **`2,056.3`** | **`77,472.1` (`+27.5%`!)** | **`74.5%`** (`+1.8pp`) | **`378.5`** | **`5,587 / 7,626`** (`-22.4%` p95) | **`24.9 / 109.8`** | `27.048 GiB` |
| **`q4g_6x1_indep` `C=48`** | **`640.6` (`+4.9%`!)** | **`1,105.1`** | **`26,333.6` (`+6.4%`!)** | `0.0%` | **`150.1`** | **`12,035 / 13,659`** | `21.4 / 24.8` | `26.107 GiB` |

### 2.1 `#602` `replica_timing` Consensus LCP Impact (and Exact Wave-26L Lead!)
- **`xeb_6x1_shared` `C=96` spread:** `J: 10,757..14,904 ms (+38.6%)` → **`K: 10,677..13,881 ms (+30.0%)`**.
  - R0 `94,335` (`48 chunks`, `10,677 ms`), R1/R2/R4 `88,046` (`65–66 chunks`, `12,704–12,811 ms`), R3/R5 `81,757–81,766` (`79 chunks`, `13,378–13,881 ms`).
- **`q4g_6x1_shared` `C=96` spread:** `J: 11,815..17,774 ms (+50.4%)` → **`K: 12,014..15,216 ms (+26.6%, -2.56 s!)`**.
  - R0 `94,335` (`55 chunks`, `12,014 ms`), R1/R2/R3 `88,046` (`63–65 chunks`, `13,481–13,899 ms`), R4/R5 `81,764–81,767` (`77 chunks`, `15,184–15,216 ms`).
- **Remaining Wave-26L single-flight leader lock win:** `R0` is primed (`15/16` hits = `94,335`), while `R1..R5` still take `1` cold leader miss (`88,046`) or `1` racing peer miss (`81,766`) before the leader checkpoints `6,289`. Holding peer arrival briefly until the leader commits its prefix checkpoint projects **all 6 replicas to `94,335`**, lifting `XeBit4 6×1 shared C=96` past **`2,100–2,300+ out tok/s` / `100,000+ prefill tok/s`**!

---

## 3. Track B — Consensus LCP + Open Draft PRs `#605` & `#607` (`Kimi K3.2 Flash high`, `Carbon Pro 50b458e9` `GO`)

- `arcane/serve/universal_server.py`: gain-optimal consensus `_compute_burst_lcp_hint` = `argmax_L (L * count(peer_lcp >= L))`
- `arcane/src/models/qwen4_graph.hpp:5676`: consensus LCP clamp `target = (target >= floor) ? std::min(target, hint) : hint;`
- `arcane/serve/test_universal_server.py`: `BurstLcpConsensusTest` (`185/185 OK`)
- PR `#605`: `docs/windows-port-and-validation-plan.md`
- PR `#607`: `data/arcane-live-benchmarks.json`, `tools/sync_arcane_site_data.py`, `tools/test_arcane_site_freshness.py` (`29/29 OK`)
