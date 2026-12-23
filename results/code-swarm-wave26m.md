# Wave-26M Code-Swarm, INT8 XMX `Q8_0_P` Dense Prefill, Coalesce `6 ms / 6 Peers` & `#608` Report

- **Base commit:** `24aae416b5` (`Wave-26L`)
- **Unified binary:** `arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`
  - **SHA-256:** `7e3dd160b1b0f6ea12435910d0b10c286d71e765903ca4ddca4d00afbf316edc` (`215 MiB`)
  - **Incremental build:** `W26M_BUILD_SEC=808`, **`7/8` TUs reused (`qwen4_tu.o` ONLY)**, `0` edits under `arcane/include/`, `bmg_g31 -Werror` & `-DB70_XE_LPG` both `rc=0`
  - **ELF `.ze_info` vs W26L:** `images=61 (+0)`, **`kernels=5120 (+6 exact)`**, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, **`new_or_changed=[]`**
- **Kernel faults (`journalctl -k --since "2026-12-23 01:28:39"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — INT8 XMX DPAS Dense `Q8_0_P` Prefill (`Claude Opus 5.6 high` + `Carbon Pro 0fed620a` `GO`)

- **Files:** `arcane/src/models/qwen4_q8p_prefill_fast.hpp`, `arcane/src/models/qwen4_graph.hpp` (incl. P2 `wide || wide_mtp` fix at `:9895`)
- **Card-4 (`0000:a3:00.0`) standalone ABBA (quantization included):** **`1.473×`** (`M=512`), **`1.412×`** (`M=1024`), **`1.415×` (`M=2048`, `65.3 → 46.1 ms/step`)** — `gdn_qkv 1.48×`, `gdn_out 1.32×`, `qsa_q 1.47×`, `qsa_kv 1.71×`, `qsa_wo 1.31×`, `shexp_gu 1.21×`, `shexp_dn 1.36×`. `6/6` new kernels `grf=128 spill=0 fill=0 priv=0 scratch=0 tb=False`.
- **Technique:** `1.5 × 2^23` float-accumulation trick (`0x4b400000`) with exact `Q8_0_P` `int8_t` weights and alternating-sign bias cancellation, fused `shexp_down + gated add` INT8 path, reused XMX scratch (no extra persistent VRAM). Kill-switches: `B70_QWEN4_Q8P_INT8_PREFILL=0` (back to FP16 `qwen4_q8p`) and `B70_QWEN4_Q8P_PREFILL_FAST=0`.

### 1.1 Live Card-0 Verification (`run_neo2644.sh`, `B70_QWEN4_Q8P_INT8_PREFILL=0` vs `1`)
- **Lossless `0-ULP` `f16` parity:** **`3/3 EXACT=True`** (`q4g` flat P2048, `xeb` flat P2048, `q4g` wide `s16`).
- **Paired `UD-Q4_K_XL` `4K`/`8K` quality & coherence (`q8_0` & `f16`):** **`8/8 PASS` (`0 new_only_fail`, `0 coherence_bad`, `8/8 same=True` bit-identical tokens!)**.

### 1.2 Live Card-0 Warm-PLE Unprofiled (`B70_PROF=0`) ABBA (`0 → 1 → 1 → 0`, median of 3 after 2 warms)

| Config | Q8P_I8=0 (ms / tok/s) | Q8P_I8=1 (ms / tok/s) | Speedup |
|---|---:|---:|---:|
| **`q4g_p4096_bal_q8`** | `582.78 ms` (`7,028.4`) | **`545.86 ms` (`7,503.8`)** | **`1.068×`** (`-36.9 ms`!) |
| **`q4g_p4096_spd_q8`** | `550.46 ms` (`7,441.0`) | **`512.24 ms` (`7,996.3`)** | **`1.075×`** (`-38.2 ms`!) |
| **`q4g_p8192_bal_q8`** | `1,208.88 ms` (`6,776.5`) | **`1,135.38 ms` (`7,215.2`)** | **`1.065×`** (`-73.5 ms`!) |
| **`q4g_p4096_bal_f16`** | `575.67 ms` (`7,115.1`) | **`538.10 ms` (`7,612.0`)** | **`1.070×`** (`-37.6 ms`!) |
| **`xeb_p4096_bal_q8`** | `416.07 ms` (`9,844.5`) | `416.23 ms` (`9,840.7`) | `1.000×` (zero regression) |

### 1.3 Live Warm-PLE `B70_PROF=1` Bucket Proof (`UD-Q4_K_XL P4096 Bal q8_0`, EOF Exit)
- **`wall`:** `284.249 →` **`265.514 ms/step` (`-18.735 ms/step`, `-37.47 ms` per P4096!)**; `gpu_busy 282.173 → 263.028 ms/step` (`99.2%` of span); `launches/step 2,601.5 → 2,561.5` (`-40 lnch/step`).
- `gdn_qkv_gate`: `28.905 →` **`19.928 ms/step` (`1.450×`, `-8.977 ms`!)**
- `gdn_out`: `11.524 →` **`8.467 ms/step` (`1.361×`, `120 → 60 lnch`, `-3.057 ms`!)**
- `qsa_qkv`: `7.438 →` **`4.951 ms/step` (`1.502×`, `-2.487 ms`!)**
- `qsa_gate_out`: `5.667 →` **`4.645 ms/step` (`1.220×`, `50 → 30 lnch`, `-1.022 ms`!)**
- **Wave-26N top lead on `UD-Q4_K_XL`:** `mtp_eh` **`13.117 ms/step` (`1,050` launches!)** + `mtp_layer` `4.622 ms/step` (`360` launches) = **`17.74 ms/step`** vs `XeBit4` `3.13 ms`!

---

## 2. Live `8K` HTTP `6×1` Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Cell | Out tok/s (vs W26L) | Steady tok/s | Prefill tok/s (vs W26L) | Hit % | Req/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q4g_6x1_shared` `C=96`** | **`1,751.3` (`+9.3%`!)** | **`2,269.2`** | **`89,665.1` (`+16.6%`!)** | **`77.2%`** (`+2.7pp`) | **`410.5`** | **`5,337 / 6,798`** | **`25.1 / 79.0`** (`-26.9%`!) | `27.048 GiB` |
| **`q4g_6x1_indep` `C=48`** | **`661.4` (`+7.8%`!)** | **`1,192.7`** | **`27,558.1` (`+10.2%`!)** | `0.0%` | **`155.0`** | **`11,445 / 12,568`** | `21.4 / 23.9` | `26.183 GiB` |
| **`xeb_6x1_shared` `C=96`** | **`1,968.6` (`+0.9%`)** | **`2,555.4`** | **`104,241.7` (`+1.9%`)** | **`76.3%`** | **`461.4`** | `4,769 / 5,987` | **`23.4 / 83.1`** (`-16.3%`!) | `23.295 GiB` |
| **`xeb_6x1_indep` `C=48`** | **`755.1` (`+1.0%`)** | `1,292.8` | **`32,977.5` (`+1.2%`)** | `0.0%` | **`177.0`** | **`9,563 / 10,708`** | `20.9 / 24.5` | `22.345 GiB` |

### 2.1 `#602` `replica_timing` Spread (ZERO Racing Peer Misses on BOTH Models!)
- **`q4g_6x1_shared` `C=96`:** `L: 11,539..15,334 ms (+32.9%)` → **`M: 11,750..14,030 ms (+19.4%, -1.30 s!)`** — `R0=94,335, R1=94,335, R2=88,057, R3=88,046, R4=88,046, R5=88,046`.
- **`xeb_6x1_shared` `C=96`:** `L: 10,743..12,599 ms (+17.3%)` → **`M: 10,773..12,481 ms (+15.9%)`** — `R0=94,335, R1..R5=88,046..88,057`.

---

## 3. Track B — Coalesce `6.0 ms / 6 Peers` & Security Fix `#608` (`Kimi K3.2 Flash high` + `Carbon Pro 78688697`)

- `arcane/serve/universal_server.py` + `test_universal_server.py`: `B70_WIDE_BURST_COALESCE_MS` default `4.0 → 6.0`, `PEERS` default `4 → 6` (`191/191 OK`).
- `arcane/benchmarks/qualify_wide_tasks.py` + `test_qualify_wide_tasks.py`: **`#608`** `_is_secret_env_name()` (split `[^A-Z0-9]+`, expanded segments) + `_is_secret_env_value()` (URL userinfo / bearer) scrubbing `inherited_engine_env` before `save()` (`39/39 OK`).
