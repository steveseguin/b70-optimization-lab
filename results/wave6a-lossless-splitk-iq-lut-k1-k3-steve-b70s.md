# Wave 6A Receipt — `steve-b70s` (4× Arc Pro B70)

- **Wave ID:** `[steve-b70s-wave6a-lossless-splitk-iq-lut-k1-k3]`
- **Date:** 2027-01-02 (UTC)
- **Host:** `steve-b70s` (4× Intel Arc Pro B70, `BMG-G31`, `devId=0xe223`, `115 GiB` RAM, `icpx 2026.3.0`, `ocloc 26.44.40734.11`)
- **Base Commit:** `6db478aa61`
- **models:** `opus=claude-opus-5-6(high,6b-wire+6c+k1-p1+fix1) kimi=k3.1-pro(high,6b-lossless-kernel)+k3.2-flash(high,6d-6e-cli+fix2+fix2b+fix3) astra=gpt-6.3-astra(xhigh,ro-audit-v1..v5:PASS-0/0/0) carbon=gemini-4-carbon-pro(3x-ro-scout+3x-ro-audit)`
- **Binary SHA-256** (`arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`):
  `0ced8454a030bccccc4cadec1eefdbebdda98f9184480c516cb5ca1104c6f910` (`290M`)

## Summary of Tracks

1. **Track 6B — Strict-FP32 Lossless Wide Split-K GQA (`xe2_wide_splitk_gqa.hpp`, `gemma4_graph.hpp`, `dense_graph.hpp`, `test_wide_splitk_gqa_gpu.cpp`):**
   - Strict-FP32 `q_reg = Q * scale`, IEEE `sycl::exp`, per-row `row_splits` independent of batch companions, full `-inf`/`+inf` guards, aligned `std::memcpy` `load8()` (zero strict-aliasing UB, recovered `14.58×` / `224.1 GB/s`), `size_t` device indexing, combined KV+score SLM assert.
   - Removed `kMinSeq=64` from `wide_splitk_lossless_plan`; added upfront `reserve_lossless_min()`, atomic dual-buffer provisional `ensure()` checking peak simultaneous VRAM (`used + bytes_p + bytes_l <= vram_limit_`), rank-level max-layer reservation + lifetime latch (`RankState::wide_splitk_lossless_state` & `Gemma4Graph::wide_splitk_lossless_state`), and chunked `M > kMaxRows` halving down to `1`.
   - Default **`ARC_WIDE_SPLITK_LOSSLESS=false`** (opt-in `=1`) pending full-model exactness gate; `ARC_WIDE_SPLITK=0` remains master kill switch.
   - **Standalone Card-0 (`test_wide_splitk_gqa_gpu`, `DMESG 0->0`):** `spills=0, wsk_res=0`, **`127/127` FP64 oracle PASS (`global_max_abs=1.005e-06` vs `1e-5` tol)**, **`923/923` batch-independence `std::memcmp` checks `bit_diffs=0`** (incl. `63/64`, `9/500`, `M=65` chunked, tight-VRAM `chunk_m=1`, and exact 32-head `HD=512` `1,064,960 B` counterexample).
   - **Bandwidth (`std::memcpy` `load8()`):**
     - `LOSSLESS LINEAR FP16 HD=512 G=4 KVH=2 M=4 seq=32509`: `2376.5 us` (**`224.1 GB/s`, `14.58×`** vs `34649.1 us`)
     - `LOSSLESS LINEAR FP16 HD=512 G=4 KVH=2 M=4 seq=7917`: `618.3 us` (**`209.8 GB/s`, `13.77×`** vs `8512.0 us`)
     - `LOSSLESS LINEAR FP16 HD=128 G=4 KVH=8 M=32 seq=1024`: `675.4 us` (**`198.7 GB/s`, `3.72×`** vs `2513.6 us`)
     - `LOSSLESS LINEAR FP16 HD=128 G=4 KVH=8 M=4 seq=7917`: `705.5 us` (**`183.9 GB/s`, `3.04×`** vs `2146.9 us`)
     - `LOSSLESS LINEAR_SWA FP16 HD=256 G=4 KVH=2 M=4 seq=7917`: `111.5 us` (**`75.2 GB/s`, `3.07×`** vs `342.0 us`)
     - `Balanced LINEAR FP16 HD=128 G=4 KVH=8 M=32 seq=1024`: `538.0 us` (**`249.5 GB/s`, `4.58×`** vs `2462.7 us`)
   - **Live Card-0 E2E ABBA (`Qwen3-4B-Q4_K_M.gguf`, `--mode lossless --kv f16 --slots 4`, `4×2048` prompt, `gen=128`, `DMESG 0->0`):**
     - `A1 (ARC_WIDE_SPLITK_LOSSLESS=1)`: `234.77 agg tok/s (17.04 ms/step)`
     - `B1 (ARC_WIDE_SPLITK_LOSSLESS=0)`: `115.84 agg tok/s (34.53 ms/step)`
     - `B2 (ARC_WIDE_SPLITK_LOSSLESS=0)`: `115.98 agg tok/s (34.49 ms/step)`
     - `A2 (ARC_WIDE_SPLITK_LOSSLESS=1)`: `235.50 agg tok/s (16.99 ms/step)`
     - **`SPEEDUP: 2.0286× (+102.86%)` (`235.13` vs `115.91 agg tok/s`), `GREEDY_EXACT: A1==B1=True A1==A2=True B1==B2=True` (512/512 identical tokens!)**

2. **Track 6C — Agent-Venus `IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` Mixed Gate/Up LUT (`qwen4_graph.hpp`, `test_qwen4_mixed_gu_cpu.cpp`, `test_qwen4_mixed_gu_iq_gpu.cpp`):**
   - Strictly **`+8` new `StageIqKernel<WType, UP_SILU>` kernels** (`28 -> 36`), `StageKernel` byte-identical, zero duplicated LUT tables (reuses `b70::iquant_detail` in `ggml_types.hpp`).
   - `IQ3_S` `uint32_t[512]` SLM copy + cooperative load + `sycl::group_barrier` strictly before early returns; checked `size_t` launch dims; `B70_QWEN4_MIXED_GU_IQ_ONLY` guard for fast decoupled builds (`12.4s`).
   - **Standalone Card-0 (`test_qwen4_mixed_gu_iq_gpu`, pinned `ikc_iq_lut` SHA-256):** **`112/112` runs PASS**, **`spills=0, resource_kernels=[], private_kernels=0, thread_buffer_kernels=0`**, `DMESG 0->0`, `std::_Exit(1)` on unconfirmed queue drain.
   - **CPU (`test_qwen4_mixed_gu_cpu.cpp`):** **`682/682 PASS`** under `-std=c++17` and `-std=c++20 -O2 -Wall -Wextra -Werror` (zero `namespace std` UB).

3. **Track 6D — K1 Phase 1 (`gemma4_graph.hpp`) + K1/K12 Foundations (`pro_kv_keepl0.hpp`, `prefill_slice_scheduler.hpp`, `test_k1_k12_integration_cpu.cpp`):**
   - `B70_PREFILL_LAYER_SLICE` (default `0`, ASCII digits only, `<= 12 MiB` overflow-safe stash, `fuse_next=false` boundary guard, `!has_ple && !Image && tp==1 && !verify_mode_on()`, zero default VRAM overhead, released before vision snapshot in `attach_vision()`).
   - `pro_kv_keepl0.hpp`: host+device C++17 (zero `double` on device), hybrid `full_attn_interval` guard (pins `l=3` for 3:1 GDN+Attn; recurrent layers return 0 KV bytes), checked integer byte/ratio math, `total_checked` rejects `!ok`, production FP32 Q8 reciprocal (`{1.0f, 0.49999f} -> 63`), `std::round`, preflight `isfinite`.
   - `prefill_slice_scheduler.hpp`: hard `12 MiB` cap, widened checked math, `plan -> begin_slice_execution [conservative gdn_dirty + pre-reserve] -> noexcept transactional ack_slice_executed`, model identity binding.
   - **CPU (`test_k1_k12_integration_cpu.cpp`):** **`43/43 PASS`** under both ASan+UBSan and `-O2 -Wall -Wextra -Werror`.

4. **Track 6E — K3 Win11 `CmdBatcher` Prep (`l0_cmd_batcher.hpp`, `test_l0_cmd_batcher_cpu.cpp`) + CLI `--lora` Auto-MTP Fix (`cli/b70_cli/planner.py`, `cli/test_ajax9b_catalog.py`):**
   - Zero-collision private `b70::l0_batch::win32_abi` (verified `AbiQueueDesc==40`, `AbiListDesc==24`, `kResultErrorUnknown==0x7FFFFFFE`, `LoadLibraryA` RAII `ZeLoaderModulePin`, element-wise copy, dynamic capacity growth beyond 320, `Ops::complete()` requiring `sync_queue`, immediate reject in `record_append`, sticky `shutdown_failed_`, `sync()` drains `tracked_` on pending close fail).
   - **CPU (`test_l0_cmd_batcher_cpu.cpp`):** **`40/40 PASS`** under both ASan+UBSan and `-O2 -Wall -Wextra -Werror` + all 4 include-order checks + `_WIN32` mock DLL pin/fail checks.
   - `cli/b70_cli/planner.py:3278`: 1-line `and not lora_specs` skips auto-MTP when LoRA is attached (`--no-lora` and explicit `--mtp` preserved). Verified live: `./cli/b70 plan ajax-9b --cards 0 --ctx 4096 --engine ~/.local/bin/b70_engine` auto-attaches `--lora` and omits `--mtp`.

5. **Track 6F — Live Ajax-9B `DENSE_DPAS` ABBA (`OQOl4W0MpTHZSE_2`, `DMESG 0->0`):**
   - Verified **`6db478aa61` already fixes v2.12 Dell T2 regression** (left `qwen35_graph.hpp` untouched):
     - `auto1` (unset): `16 kept/120 skipped, lm_head raw, gdn_stack=24, warmup=129.9ms, PF=1428.3 tok/s, DC=58.32 tok/s`
     - `=0`: `gdn_stack=24, warmup=131.0ms, PF=1440.8 tok/s, DC=60.11 tok/s`
     - `=1` (reproduces v2.12): `136 kept/0 skipped, lm_head kept, gdn_stack=0, warmup=214.0ms, PF=746.8 tok/s, DC=53.28 tok/s`
     - `auto2` (unset): `gdn_stack=24, warmup=130.0ms, PF=1422.7 tok/s, DC=58.24 tok/s`

## Gates & Audits
- **`.ze_info` vs `/tmp/v212_rel/zeinfo_base.json`:** `images=76 (+0)`, **`kernels=6728 (+26)`**, `spills=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, **`new_or_changed=[]`**.
- **Pytest Suites:** `36 passed, 39 subtests passed in 27.30s` (`test_gemma4_wide_mtp_cpu.py`, `test_qwen35_dense_dpas_and_m2_cpu.py`, `test_r6_cli_server_m2_cpu.py`, `cli/test_ajax9b_catalog.py`).
- **Carbon Pro Read-Only Audits (3×):** 6C `PASS 0/0/4`; 6B+K1 `0/3/4` -> fixed; 6D+6E+CLI `0/3/6` -> fixed.
- **Codex Astra 6.3 (`xhigh`, read-only):** v1 `0/8/21` -> v2 `0/6/16` -> v3 `0/4/7` -> v4 `0/1/0` -> **v5 `VERDICT: PASS P0=0 P1=0 P2=0`**.
- **Hygiene Guards:** `ZERO_FORBIDDEN_FILES_TOUCHED`, PR #539 `0dd155e26657060e MATCH: True`, `CLEAN_HOST_ONLY`, `COLON_PATHS_COUNT=0`, `/` `64G` free.
- **Wave 7 Prep:** `Devstral-Small-2-24B-Instruct-2512-UD-Q4_K_XL.gguf` (`13.5 GiB`) downloaded to RW `/mnt/raid-models/models/`.
