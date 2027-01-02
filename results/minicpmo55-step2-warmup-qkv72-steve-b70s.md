# Wave `[steve-b70s-step2-warmup-qkv72]` — Load-Time Prefill Warmup + `prof_prefill_first_` Split + MiniCPM-o ViT `QkvPrepack72Kernel` (`steve-b70s`)

- **Verdict:** **`PASS`** (strictly 2-TU rebuild: `qwen35_tu.o` + `qwen4_tu.o`; zero shared-header edits; `0` new spills/private/thread_buffer; `0` new GPU faults; `100%` bit-exact parity)
- **models:** `opus=5.6(high,scout-b+impl) kimi=none(k3.2-flash-scout-timeout) astra=6.3-xhigh(task-b:PASS-0/0/0,task-a-v4:PASS-0/0/0) carbon=none(28h-conservation)`
- **Host / GPU:** `steve-b70s`, `Intel Arc Pro B70 (BMG-G31, card 0)`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Base Commit:** `d502c7272d` (`v2.12-universal`; both Linux `bmg_g31` SHA `9ae5d718...` and `bmg_g21` SHA `609b352e...` zero-oneAPI tarballs built & verified in Step 1)
- **Dual-Installed Binary SHA-256:** `c7e64267e0d2e9c85b3787c140b9e2912ac99b0eadaa4990b7b00bc52110d6fa` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`)
- **`.ze_info` Gate (`--baseline /tmp/v212_rel/zeinfo_base.json`):** `images 76 -> 76 (+0)`, `kernels 6604 -> 6603 (-1)`, `spills 19 -> 19 (+0)`, `private_kernels 17 -> 17 (+0)`, `thread_buffer_kernels 42 -> 42 (+0)`, `new_or_changed=[]`, `spill_kernels_delta=set()`, `QkvPrepack72_in_spills=[]` (**`PASS`**)
- **`dmesg` GPU Fault Delta:** `27 -> 27` (**`DIFF=0`**, `TOTAL_NEW_GPU_FAULTS=0`)

## 1. Changes (Disjoint 2-TU Scope)

- **`arcane/src/models/qwen35_graph.hpp` (Task A):**
  - Added `prof_prefill_first_` (`"qwen35_prefill_first"`) + `prof_prefill_first_done_` routing inside `ProfStep` (skips warmup, marks done only on clean `collect()`, reports before `prof_prefill_` & `prof_decode_` at teardown).
  - Added `warmup_prefill_kernels()` (`B70_PREFILL_WARMUP`, default ON, `=0` opts out; `PREFILL_WARMUP_ROWS=128`) invoked in `set_serve_mode()` (the engine's last load call, after `--mode`, `--draft`, and `--vision` are finalized). Calls `require_valid_weight_layout()` and `wait_and_throw()` across all `devs` *before* the recoverable `try` block, runs one throwaway chunk, drains queues, and calls `reset()` unconditionally so slot 0, KV, conv/SSM state, MTP, HC, and M-RoPE are pristine.
- **`arcane/src/models/qwen4_graph.hpp` (Task A):**
  - Added `prof_prefill_first` (`"prefill_first"`) + `prof_prefill_first_done` (reported at teardown, cleared in `reset_for_layout()`).
  - Added `warmup_prefill_kernels()` (respecting `B70_PREFILL_WARMUP` and legacy `B70_PREWARM`; skips `--slots > 1`) + `rewarm_prefill_kernels()` in `set_serve_mode()` for non-Lossless / DFlash-2 / PLE-in-VRAM. Hardened per Astra audits: pre-warmup & post-failure `wait_and_throw()` + `vr->check_async_err()`, `sync_and_release_bcs_pipe(bool interrupted)` (5s bounded `api.cl_sync` on `cl_bcs[r]`/`cl_ccs[r]`; `std::_Exit(1)` if incomplete so live DMA buffers are never freed; rethrows `warmup_err` on interrupted BCS), and `ActiveProfGuard` snapshotting `host_rows` via local `next_prof` *before* assigning `active_prof`.
- **`arcane/src/models/minicpmo_vision.hpp` (Task B):**
  - Added `detail::QkvPrepack72Kernel` + `launch_qkv_prepack72()` inside `minicpmo_vision.hpp` (`qwen35_tu.o` only; zero edit to shared `xe2_vit_ops.hpp`). Computes on 108 contiguous 32-channel slots instead of 144 (eliminating the 32+32+8 per-72-ch-head wasted tail slot and the in-loop `if (r == 0 || second)` branch), splitting into Q/K/V head-aligned packed tiles in the epilogue (`128 GRF`, `0` SLM, `0` barriers, default cache hints, `qb < q_blocks` guard, zeroed rows past `n_chunk`). Swapped Balanced dispatch at `minicpmo_vision.hpp:2086` only; Lossless path, tile layout, stride, and scratch size untouched.
- **Tests:** `arcane/tests/test_prefill_warmup_and_prof_cpu.py` (`5/5 OK`), `arcane/tests/test_minicpmo_w75m5l_contracts_cpu.py` (`4/4 OK`, added `B70_PREFILL_WARMUP` to frozen env allowlist).

## 2. Task (A) Live Card-0 Proof (`MiniCPM-o-5_5-Q4_K_M.gguf`, `M=602`, Balanced, `B70_HOST_CACHE=0`)

| Run | Load (ms) | Warmup Log | Req 1 (ms) | Req 2–5 Med (ms) | `gdn_core` (first / steady) | `attn` (first / steady) | `gdn_qkv_z` (first / steady) | `embed` (first) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Unprofiled `WARMUP=0` | 18,668.4 | — | **200.194** | 114.189 | — | — | — | — |
| Unprofiled `WARMUP=1` | 17,690.2 | `128 rows, 121.7 ms` | **115.903** (`-84.29 ms`) | 113.927 | — | — | — | — |
| `B70_PROF=1 WARMUP=0` | 17,955.2 | — | **208.156** | 118.439 | `54.590 / 6.469` | `35.185 / 11.148` | `26.047 / 17.388` | `1.140` |
| `B70_PROF=1 WARMUP=1` | 18,366.1 | `128 rows, 133.7 ms` | **120.712** (`-87.44 ms`) | 118.323 | `6.488 / 6.476` | `11.063 / 11.120` | `17.738 / 17.584` | `0.117` |

- **Non-empty 16-token greedy parity (`WARMUP=0` vs `WARMUP=1`):** **`BIT-EXACT`** (`n=16`, `sha=8b439547fecc317e`, `pf1: 200.041 -> 116.459 ms`).
- **Availability note:** `qwen3.6-27b-mtp-gguf` symlink target is unmounted (`QWEN36_NOT_MOUNTED`) and no local Qwen4 GGUF is present on disk (`NO_QWEN4_GGUF_FOUND`); Qwen4 is verified by compile (`qwen4_tu.o`), Astra v4 `PASS 0/0/0`, and `test_prefill_warmup_and_prof_cpu.py`.

## 3. Task (B) Standalone GPU Microbench (`/tmp/v212_rel/bench_qkv72`, Card 0)

- `.ze_info`: `images=3 kernels=13 spills=0 private=0 thread_buffer=0`

| Shape (`n_chunk × batch`) | Old (ms / TF/s) | New (ms / TF/s) | Speedup | Parity |
|---|---:|---:|---:|---|
| `1024 × 4` | `0.8422` (`38.7 TF/s`) | `0.4283` (`76.1 TF/s`) | **`1.966×`** | `BIT-EXACT` |
| `1056 × 1` | `0.2369` (`35.5 TF/s`) | `0.2086` (`40.3 TF/s`) | `1.135×` | `BIT-EXACT` |
| `256 × 4` | `0.1871` (`43.6 TF/s`) | `0.1881` (`43.3 TF/s`) | `0.994×` | `BIT-EXACT` |
| `264 × 1` | `0.0766` (`27.5 TF/s`) | `0.0705` (`29.8 TF/s`) | `1.086×` | `BIT-EXACT` |
| `252 × 2` | `0.1165` (`34.5 TF/s`) | `0.0882` (`45.5 TF/s`) | `1.320×` | `BIT-EXACT` |

- Additional parity cases (`no-bias`, `clamped`, `subnormal`, and every tail `241..273 × 1`): **`BIT-EXACT`**.

## 4. Task (B) Live Card-0 ABBA Proof (`MiniCPM-o-5_5-Q4_K_M.gguf` + `MiniCPM-o-5_5-vision-F16.gguf`, `B70_HOST_CACHE=0`, `B70_PREFILL_WARMUP=1`)

| Case | Mode | ViT (ms) `OLD -> NEW` | PF (ms) `OLD -> NEW` | RawE2E (ms) `OLD -> NEW` | FPS `OLD -> NEW` | Non-Empty 16-Tok Parity |
|---|---|---:|---:|---:|---:|---|
| `vis_1080p_ocr_cap9` | balanced | `93.50 -> 88.00` (`-5.50`) | `115.34 -> 115.59` | `208.72 -> 203.59` | **`4.79 -> 4.91`** | `BIT-EXACT` (`sha=5ded66bd17ae1555`) |
| `vis_1080p_photo_cap9` | balanced | `93.00 -> 87.00` (`-6.00`) | `115.47 -> 115.43` | `208.51 -> 202.62` | **`4.80 -> 4.93`** | `BIT-EXACT` (`sha=5ded66bd17ae1555`) |
| `vis_720p_ocr_cap9` | balanced | `77.50 -> 71.00` (`-6.50`) | `90.19 -> 90.62` | `167.83 -> 161.64` | **`5.96 -> 6.19`** | `BIT-EXACT` (`sha=5ded66bd17ae1555`) |
| `vis_448_ocr_cap9` | balanced | `11.00 -> 11.00` (`+0.00`) | `38.88 -> 39.05` | `49.88 -> 50.05` | `20.05 -> 19.98` | `BIT-EXACT` (`sha=5ded66bd17ae1555`) |
| `vis_1080p_ocr_cap9` (steady anchor) | lossless | `172.00 -> 173.00` | `196.98 -> 197.88` | `368.98 -> 370.88` | `2.71 -> 2.70` | `BIT-EXACT` (`sha=bd8d9173ccaaa529`) |

- **`B70_PROF=1` `vit_gpu_ms` (`1080p ocr cap=9`, Balanced):** steady-state **`91.375 -> 85.611 ms` (`-5.764 ms` / `-6.3%`)**; first encode **`109.077 -> 90.067 ms` (`-19.01 ms`)**.
- **Follow-up lever noted (not edited in this 2-TU wave):** `arcane/include/kernels/dpas/xe2_vit_ops.hpp:932` caps the smaller-tile `narrow` path at `n <= 256 && rows <= 1152`, causing the 264-row overview chunk to miss `narrow` for `o` and `mlp.down` — potential follow-up to push fresh full-detail 1080p across `5.0+ FPS` (currently `~3.5 ms` shy at `4.91–4.93 FPS`).
