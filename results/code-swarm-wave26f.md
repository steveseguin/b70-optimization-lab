# Wave-26F Report — Qwen4 `XeBit4` 32-Row-Tile FP16 Grouped-MoE Prefill (**`P4096 Bal q8_0 7,936.6 tok/s [1.241× vs W26E / 1.951× vs W26D]`**, **`P8192 7,674.6 tok/s [2.272× vs W26D]`**, **`F16 Bal 8,043.6 tok/s [1.663×]`**, **`6×1 8K indep` PF `+16.3%` / out `+10.3%`**, **`shared` `1,441.8 tok/s` / `65,603.2` PF**) + 5 Draft PRs Landed (`#569`, `#572`, `#574`, `#575`, `#582`) (`TOTAL_NEW_GPU_FAULTS=0`)

- **Date:** 2026-12-22
- **Base Commit:** `99d60cea85` (Wave-26E)
- **Tracked Source, Test & CI Files (8 files, strict 1-TU `qwen4_tu.o` rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_xebit4_prefill_fast.hpp` (new), `arcane/src/models/qwen4_qsa_sparse_q8.hpp` (default flip `B70_QSA_SPARSE_F16_FAST=1`), `arcane/src/models/qwen4_graph.hpp` (`+32/-1`)
  - Track B (host Python/CI only): `arcane/serve/universal_server.py`, `arcane/serve/test_single_slot_stall_565.py`, `arcane/benchmarks/qualify_wide_tasks.py`, `arcane/benchmarks/test_qualify_wide_tasks.py`, `.github/workflows/repository-hygiene.yml`
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `e1debff4544be12f2bc47e2adda12b71bcd3717f2836ebb7638bf5d68a2ec316` (`213 MiB`, `W26F_BUILD_SEC=560`, **`7/8` TUs reused**)
  - `.ze_info` vs W26E: **`images=61 kernels=5068 (+3 vs W26E 5065) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=[]`**
  - `CLEAN_LPG_SYNTAX_RC=0`: `intel_gpu_lnl_m -DB70_XE_LPG` `-fsyntax-only` `rc=0` (with `-Wno-unused-command-line-argument -Wno-unused-parameter` for pre-existing `xe2_ops.hpp:2682`).
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`bacada79`): **`GO-WITH-FIXES`** (`0 P0 / 0 P1`, 3 `[P2]`s + `[P3]`s) — applied non-finite guard in `xb_pf_mul` + pre-FWHT scaling & `FLT_MAX/128` guard (prevents `128×` butterfly overflow), sequential `v *= d; v *= mul;` in `XbPfDown`, `xebit4_u_offset(N, K)`, `int64_t` + `kg % 64 == 0` checks.
  - Track B (`873603ca`): **`GO-WITH-FIXES`** (`0 P0 / 0 P1`, 3 `[P2]`s + `[P3]`s) — applied `ring_replay` 64-hex/`stop_ids`/`output_ids` checks, 3-position & unknown-key guards in `check_native()` (`getattr(args, "smoke", False)`), `KeyError`-free `save()` coverage dict, `remaining = None` in `_PipeWriter._run`, strict `prompt_tokens` int check.
- **Host Hygiene & Safety:**
  - `tools/analyze_arcane_tu_coupling.py --check`: `0` violations; `21/21` coupling tests; `2/2` decoupling; `lint-do-not-repeat.py OK`
  - ASan/UBSan: `test_pack_abi_cpu.cpp` `PASS (256 B, 134 checks)`, `test_w25c_inkling_wide_chunk_cpu.cpp` `PASS (25401/0)`, `test_w25z_inkling_q4_kv_cpu.cpp` `PASS (bmg & xe_lpg)`
  - Python/CI: `arcane/serve/` full discovery `595/595 OK (skipped=5)`, post-fix `test_windows_pipe_serving + test_single_slot_stall_565` `30/30 OK (skipped=5)`, `test_qualify_wide_tasks` `29/29 OK`, `YAML OK 2` (`146` hygiene steps, `0` dups, W26E `test_w25z` preserved)
  - **Live Kernel Fault Audit (`journalctl -k --since "2026-12-22 16:57:39"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — `XeBit4` 32-Row-Tile FP16 Grouped-MoE Prefill + `F16` Sparse Default Flip (`Claude Opus 5.6 high`, **17-for-17**, Card `4` `0000:a3:00.0`)

Replaces `launch_moe_ffn_xebit4_xmx` from `3,072` routes upward (`M >= 384` top-8, `M >= 512` top-6) with `XbPfGateUp`, `XbPfDown`, and `XbPfReduce` (`B70_QWEN4_XEBIT4_PREFILL_FAST=1`, default ON outside Lossless, `wide`, `tp > 1`, `B70_XE_LPG`). Decodes each `XeBit4` expert tile once per 32 rows into FP16 with SLM-staged activations and FP32 row/slot multipliers (`XbPfAux`). Also flips `B70_QSA_SPARSE_F16_FAST` default to **`true`** outside Lossless/tree/wide/LPG.

- **Card-4 Standalone (`0000:a3:00.0`, `0` faults, `GRF=128`, `0 B` spill/priv/scr/tb, Zipf routes, NEO 26.44 / System L0):**
  - `M=2048 top-8`: **`2.095× / 2.041×`** (`hot`: **`2.326×` NEO**); `M=2048 top-6`: **`1.964× / 1.900×`**
  - `M=1024 top-8`: **`1.734× / 1.694×`**; `M=1024 top-6`: **`1.621× / 1.607×`**
  - `M=512 top-8/6`: **`1.460×/1.451×` / `1.447×/1.435×`**; `M=384 top-8`: **`1.434× / 1.417×`**
  - Accuracy: `43/43 PASS` on both drivers (`cos 0.9999999, rel 4.2e-4, 0 NaN/Inf`; beats legacy on extreme overflow: `0.9999999` vs `0.78–0.80`).

### 1.1 Live Card-0 Parity, Coherence & `PROF=0` ABBA (`restored=0`, NEO 26.44)
- **`0-ULP` Lossless Parity (`3/3 EXACT=True`):** `xeb_df2_ll` (`48` tok, `next=471`), `xeb_p4096_ll` (`32` tok, `next=12391`), `q4g_spec0_ll` (`48` tok, `next=471`).
- **Coherence (`3/3 bad=False, uniq=47`):** `xeb_p4096_bal_q8`, `xeb_p4096_bal_f16`, `xeb_p4096_spd_q8` (all identical clean code continuation).

| Test (`XeBit4`, `--dflash DBlaze-FT --spec 7`) | W26E ms (`tok/s`) | Off (`X0`/`F0`) ms (`tok/s`) | **W26F Default ms (`tok/s`)** | Speedup vs Off / W26E |
|---|---:|---:|---:|---:|
| **`P4096 Bal q8_0`** | `640.3` (`6,396.8`) | `638.4` (`6,416.5`) | **`516.1` (`7,936.6`)** | **`1.237×` / `1.241×`** (`1.951×` vs W26D!) |
| **`P8192 Bal q8_0`** | `1,309.6` (`6,255.1`) | `1,307.7` (`6,264.3`) | **`1,067.4` (`7,674.6`)** | **`1.225×` / `1.227×`** (`2.272×` vs W26D!) |
| **`P4096 Spd q8_0`** | `640.5` (`6,394.5`) | `641.2` (`6,387.9`) | **`518.2` (`7,904.4`)** | **`1.237×` / `1.236×`** |
| **`P4096 Bal f16` (`F16` default flip + `XEPF`)** | `846.8` (`4,837.1`) | `724.0` (`5,657.1`) | **`509.2` (`8,043.6`)** | **`1.422×` / `1.663×`!** |

- **Wide `s32` Decode Non-Regression (`EXACT_ROWS=True` on both):**
  - `xeb_s32_bal_q8`: `16.56 → 16.55 ms` (`1,931.8 → 1,934.1 tok/s`)
  - `q4g_s32_bal_q8`: `17.94 → 17.73 ms` (`1,784.2 → 1,804.3 tok/s`)

### 1.2 Live `[B70_PROF:prefill]` (`XeBit4 P4096 Bal q8_0`, `2,048` tok/step, `XEPF=0 → XEPF=1`)
- `wall`: **`321.769 → 259.956 ms/step` (`-61.81 ms/step`, `1.238×`, `1,621.5 → 1,541.5` lnch `[-80]`)**
- `moe_gate_up`: **`72.656 → 29.594 ms/step` (`2.455×`, `157.6 → 386.9 GB/s`, `160 → 80` lnch)**
- `moe_down`: **`41.778 → 23.595 ms/step` (`1.771×`, `138.5 → 245.3 GB/s`)**
- **Total routed MoE:** **`114.434 → 53.189 ms/step` (`2.151×` — `20 ms/step` faster than `UD-Q4_K_XL`'s `73.22 ms`!)**
- **Next Wave-26G prefill targets:** `hc_combine` `36.46 ms` (`14.02%`, `546.7 GB/s`) + `hc_down_inject` `24.03 ms` (`9.24%`, `162.5` lnch) + `hc_up` `19.72 ms` (`7.59%`, `383.5 GB/s`) = **`80.21 ms` (`30.85%`)**; `gdn_*` = **`51.04 ms` (`19.63%`)**.

### 1.3 Live `8K` HTTP Code-Swarm Showcase (`XeBit4 6×1`, NEO 26.44, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)
| Workload (`ctx`) | Prompt | C | N | W26E Out / PF / TTFT p50 | **W26F Out / Steady / PF / TTFT p50/p95** | Gain vs W26E | Hit % | ITL p50/p95 ms | Tasks/min | Peak VRAM/card |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`shared_prefix` (`10240`)** | `7301` | 96 | 96/96 | `1,417.7` / `63,443.0` / `6,635` | **`1,441.8` / `1,769.7` / `65,603.2` / `5,636/9,310`** | **`+1.7%` out / `+3.4%` PF / `-15.1%` TTFT!** | `71.8%` | `25.6 / 112.4` | **`337.9`** | `23.302 GiB` |
| **`independent` (`12288`)** | `7615` | 48 | 48/48 | `594.2` / `24,014.0` / `13,340` | **`655.6` / `1,173.7` / `27,936.6` / `11,236/12,366`** | **`+10.3%` out / `+16.3%` PF / `-15.8%` TTFT!** | `0.0%` | `22.3 / 25.0` | **`153.7`** | `22.395 GiB` |

---

## 2. Track B — 5 Open Draft PRs Landed (`Kimi K3.2 Flash high`, `omp/19.8.10`, **`1m 45s`**, Host Python/CI ONLY)

- **B1 (`#572` + `#569`):** Windows single-slot `_PipeWriter` deadline enforcement in `universal_server.py`, expanded `test_single_slot_stall_565.py`, and Windows CI extraction + run of `test_windows_pipe_serving test_single_slot_stall_565`.
- **B2 (`#574` + `#575` + `#582`):** Ring visible-answer judging & 3-position coverage, strict SSE finish/usage/`cached_tokens` receipt validation, native `output_ids`/hex-digest exact-qualification gates in `qualify_wide_tasks.py` & `test_qualify_wide_tasks.py`, registered once in `jobs.hygiene.steps` (`test_w25z` preserved).
