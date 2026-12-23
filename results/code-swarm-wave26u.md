# Wave-26U: `UD-Q4_K_XL` Parallel Route Plan (`KqPlan`, **100% Bit-Identical**, `+0.6–0.95%` Prefill), Opt-In Byte Slots (`V2=2`, **`737.0` out / `31,733.9` PF ATH!**), & `#606` Offline Prefill-Fusion Guards

- **Base commit:** `0b01cf21fd` (Wave-26T)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `b28ec53ebdb2416ae2f6ad0c6ac86738dd48f66818f1d6afb6c8b6ca6d82d057` (`217 MiB`, `824 s`, **1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `INCLUDE_DIFF=0`, `COLON_PATHS_COUNT=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26T (`6d082dc3...`):** `images=61 (+0)`, **`kernels=5147 (+3 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 09:53:48"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — `KqPlan` Parallel Route Planner + Opt-In `moe_down` Byte Slots (`B70_QWEN4_KQ_FAST_V2`)
- **Author:** Claude Opus 5.6 `high` (**31-for-31**, `11m34s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`6a26be61`) — **`GO`** (`0` P0, `0` P1, `5` minor non-blocking P2 notes)
- **Files:** `arcane/src/models/qwen4_kq_prefill_fast.hpp` (`+133/-17`), `arcane/src/models/qwen4_graph.hpp` (`+12/-4`), `INCLUDE_DIFF=0`.
- **Env toggle:** `B70_QWEN4_KQ_FAST_V2`:
  - `0` = Wave-26N baseline
  - **`1` (default)** = new parallel SLM route planner (`KqPlan`, wired into both INT8 layers and the 24 `Q6_K`-down FP16 MoE layers; **100% bit-identical end-to-end**, strictly excluded from `--mode lossless` and `verify_mode_on()`)
  - **`2` (opt-in)** = also INT8 byte slots in `KqDown<13, true>` / `KqReduce` (halves `d_hc_gate` slot traffic, deterministic, NaN-safe; kept opt-in in Wave-26U pending broader quality evaluation).
- **Card-4 (`0000:a3:00.0`) standalone cold-DRAM zipf top-8:**
  - `KqPlan`: `49→7 µs` (`M=512`), `59→11 µs` (`M=1024`), `78→18 µs` (`M=1839`), `84→21 µs` (`M=2048`).
  - `Q4_K`/`Q5_K` `moe_gate_up`: **`1.061–1.087×`** at `V2=1`, **`1.068–1.103×`** at `V2=2`; `moe_down`: **`1.042–1.135×`** at `V2=2`.
  - All kernels `grf=128, spill=0, priv=0, tb=0`, `20/20` determinism at `M=1839`.

## 2. Track B — `#606` Offline Prefill-Fusion Dispatch Guard Suite
- **Author:** Kimi K3.2 Flash `high` + Carbon Pro Auditor B (`b73d055e`, **`GO-WITH-FIXES`**) + follow-up Kimi hardening closing every verified false pass and tight character-window slice (`ALL_OLD_PATTERNS_GONE`).
- **File:** `arcane/tests/test_w26i_prefill_fusion_guards.py` (**`33/33` tests PASS in `0.706s`**).
- **Coverage:** AST-parsed `prefill_fuse_ok` clauses & 144-way matrix, balanced `#ifndef B70_XE_LPG` / `#elif` / `#if defined` checks, non-tautological `d_router_logits` lifetime check, immediate-block `ScopedProfSink` + `prof_emit(launch_int8_add)` checks, parsed `BetaGArgs` field order, brace-matched fallback chains, and source-bound boundary math replicas. Qualifies `#606` dispatch-guard logic offline (minor latent note `qwen4_graph.hpp:9997-10005` `xb_rotation_ok` queued for Wave-26V).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat` `v0==v1==v2`, `xeb_flat`, `q4g_wide_s16`).
- **Paired Quality Gate (`UD-Q4_K_XL`, `25` rows: `flat Bal/q8`, `flat Spd/q8`, `flat Bal/f16`, `WC Bal/q8`, `WC Spd/q8` with `B70_WIDE_SLOT_CTX=12288`):**
  - **`V2=0 vs 1`:** **`all_same=True`** (`exact_hash=15/15`, `text same=10/10` — **100% live bit-identity!**).
  - **`V2=0 vs 2`:** `exact_hash=0/15`, `text same=1/10`, `coh_bad=1` (same baseline `coh_bad=1`).
- **Chat-Templated `#619` JSON Gate (`12` rows: `flat`/`WC` × `Bal`/`Spd` × `json_4k`, `json_8k`, `needle_8k_late`):**
  - **`V2=0 vs 1`:** `retrieval 12->12`, `new_only_fail=0`, `legacy_only_fail=0`, **`exact_hash=12/12`**.
  - **`V2=0 vs 2`:** `retrieval 12->12`, `new_only_fail=0`, `legacy_only_fail=0`, `exact_hash=8/12` (4 spacing diffs).
  - *(Note: the 6 `flat` rows showed a duplicated opening `{"` from the test script prepending `nt` before `G 96`; all 6 `WC` rows passed strict JSON verbatim.)*

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`8/8` Wins!)
| Cell | `L` | `V2=0` ms | **`V2=1` (default, bit-identical)** | **`V2=2` (opt-in byte slots)** |
|---|---:|---:|---:|---:|
| **`q4g_p4k_bal_q8`** | `3,676` | `391.24 / 391.56` | **`388.77` (`9,455.4 tok/s`, `1.0063×`)** | **`387.51` (`9,486.2 tok/s`, `1.0105×`)** |
| **`q4g_p4k_spd_q8`** | `3,676` | `391.48 / 391.08` | **`388.63` (`9,458.8 tok/s`, `1.0073×`)** | **`387.27` (`9,492.0 tok/s`, `1.0098×`)** |
| **`q4g_wc8k_bal_q8`** | `7,352` | `879.72 / 879.82` | **`871.43` (`8,436.7 tok/s`, `1.0095×`)** | **`868.38` (`8,466.3 tok/s`, `1.0132×`)** |
| **`q4g_wc8k_spd_q8`** | `7,352` | `821.29 / 821.14` | **`814.78` (`9,023.3 tok/s`, `1.0080×`)** | **`809.39` (`9,083.3 tok/s`, `1.0145×`)** |

### 3.2 Full EOF `B70_PROF=1` (`q4g_p4k_bal_q8`, `3,676` tok, `steps=2`, `33` lines each)
*(Note: closed `stdin` directly — both `R` and `Q` call `eng.reset()`, wiping `prof_prefill` before `~Qwen4Graph()`.)*

| Mode | `wall` ms/step | `moe_gate_up` ms/step (`GB/s`) | `moe_down` ms/step (`GB/s`) | `gdn_qkv_gate` | `gdn_out` (`lnch`) | `gpu_busy` |
|---|---:|---:|---:|---:|---:|---:|
| `V2=0` | `192.486` | `38.079` (`345.4`) | `26.615` (`309.5`) | `19.134` | `7.751` (`60`) | `99.3%` |
| **`V2=1` (default)** | **`191.342` (`-1.144`)** | **`36.303` (`362.3`, `1.049×`)** | `26.659` (`309.0`) | `19.058` | `7.814` (`60`) | `99.1%` |
| **`V2=2` (opt-in)** | **`190.456` (`-2.030`)** | **`36.202` (`363.3`, `1.052×`)** | **`25.987` (`317.0`, `1.024×`)** | `19.120` | `7.794` (`60`) | `99.1%` |

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`qwen4-q4kxl`, `--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Wave-26T Baseline | **Wave-26U `V2=1` (default)** | **Wave-26U `V2=2` (opt-in)** |
|---|---|---|---|
| **`q4g_6x1_shared C=96`** | `1,787.5` out / `92,685.6` PF / `5,003/6,422` TTFT / `25.1/79.8` ITL | `1,757.0` out / `90,940.3` PF / `5,439/6,397` TTFT / `25.2/87.7` ITL | `1,778.8` out / `92,424.5` PF / **`4,765/6,143` TTFT (ATH!) / `25.0/68.1` ITL (`-11.7 ms`!)** |
| **`q4g_6x1_indep C=48`** | `724.1` out / `30,953.6` PF / `9,954/11,360` TTFT / `21.4/24.6` ITL | `717.1` out / `30,551.7` PF / `10,345/11,623` TTFT / `21.3/24.4` ITL | **`737.0` out (ATH! `+1.8%`) / `31,733.9` PF (ATH! `+2.5%`) / `10,114/11,049` TTFT (`-311 ms` p95!)** |

---

## 5. Next Wave (Wave-26V) Profile-Guided Targets
1. **Track A (`qwen4_tu.o`, `31.7 ms/step = 16.6%` of `UD-Q4_K_XL` prefill wall at only `34–42 GB/s` + `14.3+ ms` on `XeBit4`):** diagnose and optimize `gdn_qkv_gate` (`19.06 ms` Q4G / `14.28 ms` XeBit4, `60` lnch), `gdn_out` (`7.81 ms`, `60` lnch vs `30` on XeBit4), and `qsa_qkv` (`4.81 ms`, `40` lnch), plus fold in the small `xb_rotation_ok` guard at `qwen4_graph.hpp:9997-10005`.
2. **Track B (`#611`, `deepseek41_graph.hpp` + CPU regression test):** prevent DeepSeek V4.1 from striping an admitted mixed-format `MXFP4` down bank (e.g., `Q4_K` gate/up + `MXFP4` down) that takes the scalar path.
