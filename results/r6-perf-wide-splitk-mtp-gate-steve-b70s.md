# Wave 5 Receipt: `[steve-b70s-r6-perf-wide-splitk-mtp-gate]`

- **Date:** 2027-01-02 (UTC)
- **Host:** `steve-b70s` (4× Intel Arc Pro B70 `devId=0xe223`, `BMG-G31`, `128 GiB` VRAM total; `icpx 2026.3.0`, `ocloc 26.44.40734.11`)
- **Base commit:** `b64a87099d`
- **models:** `opus=claude-opus-5-6(high,t1+wide-splitk-wire+p1-fixes) kimi=k3.2-flash(high,t2+t4+p1-fixes)+k3.1-pro(high,t3-wide-splitk-kernel) astra=gpt-6.3-astra(xhigh,ro-audit-v1+v2+v3+v4+v5) carbon=gemini-4-carbon-pro(4x-ro-audit)`
- **Binary (atomic dual-install):**
  - `/tmp/b70-engine-build/b70_engine` == `arcane/build/b70_engine` == `~/.local/bin/b70_engine`
  - SHA256: `d028438bbf3094b129546200bc01a266777149c35d63b4dc3e7acb130c7c7c2a` (`290M`)
- **`.ze_info` vs `/tmp/v212_rel/zeinfo_base.json`:** `images=76`, `kernels=6702`, `spills=19(+0)`, `spill_kernels=19(+0)`, `private_kernels=17(+0)`, `thread_buffer_kernels=42(+0)`, **`new_or_changed=0`**

## Summary of 5 Tracks

1. **Track 1 — Qwen3.5 Dense DPAS Fail-Closed + M2 Bartowski MiniCPM-o 5.5 (`qwen35_graph.hpp`, `test_qwen35_dense_dpas_and_m2_cpu.py`)**
   - Dense DPAS fail-closed policy (`launches_per_proj(M=256/512) <= 2` via `select_cfg()`, `B70_QWEN35_DENSE_DPAS=0/1/auto`).
   - M2 beta-first fused `ssm_beta_alpha.weight` (`[0,H_v)` beta, `[H_v,2*H_v)` alpha), `q35_match_dims`, mixed MoE routed-expert `Q4_K`/`Q5_K` 2-stage dispatch (`gguf_fast_esimd=false` under Lossless), universal `require_launch_dims()` (`head_dim <= 512 && %16 == 0`, `S <= 256 && %16 == 0`, `rope_dim` even and `<= head_dim`, 64-bit products), RAII repack scratch cleanup.
2. **Track 2 — Gemma-4 Wide MTP Adaptive Batch Gate (`gemma4_graph.hpp`, `dense_graph.hpp`, `test_gemma4_wide_mtp_cpu.py`)**
   - `parse_wide_mtp_max_batch` (`std::strtol` + `ERANGE`, default `2`, `0` = off, clamp `[1,64]`).
   - For `B > wide_mtp_max_batch_`: `Lossless` clamps `k_cap = 0` on the guarded serial-equivalent `WM` path; `Balanced`/`Speed` delegates to batched `forward_wide_batch_masked` using `WideHostDmaGuard`-owned `h_wide_mtp_{tok,slot,pos,target,ple}_` staging buffers (`wide_dma_guarded_ = true`, no stack-pointer DMA).
   - Tri-state `supports_host_cache()` (`1`/`0`), `--ctx` clamp warnings.
3. **Track 3 — Wide Split-K GQA Attention (`xe2_wide_splitk_gqa.hpp`, `test_wide_splitk_gqa_gpu.cpp`, wired in `gemma4_graph.hpp` + `dense_graph.hpp`)**
   - Golden call-site gate: `!swa_ring && quality_mode != QualityMode::Lossless` (`gemma4_graph.hpp`) and `quality_mode_ != QualityMode::Lossless` (`dense_graph.hpp`). Rollback: `ARC_WIDE_SPLITK=0`.
   - `WideSplitKWorkspace` tracks VRAM growth peak against `vram_limit` (deducting `vmm_physical_bytes()` on `Gemma4Graph`), commits replacement pointer before freeing old buffer, quarantines on failed queue waits, and debits tracked VRAM only when `sycl::free()` succeeds without throwing. Rejects misaligned K/V pointers (`%16` FP16, `%8` Q8_0).
4. **Track 4 — R6 CLI/Server Guards, Per-Rank Uncommitted VMM Hook, M2 Aliases & LCO Reject (`b70_engine.cpp`, `other_models_tu.cpp`, `model_factories.hpp`, `model_graph.hpp`, `qwen35_kv_growth.hpp`, `lfm3_graph.hpp`, `qwen4_graph.hpp`, `inkling2_graph.hpp`, `engine.hpp`, `gguf.hpp`, `tokenizer.hpp`, `universal_server.py`, `test_r6_cli_server_m2_cpu.py`)**
   - `b70_engine.cpp` remains `CLEAN_HOST_ONLY` (zero `device.hpp` / `sycl/`).
   - Portable `B70_VRAM_CAP_MIB` -> `ZES_ENABLE_SYSMAN=1` hoisted before `--pci-cards` across all platforms; load-time guard runs on both `UniversalEngine` and `CliInklingEngine` (before `image_test`/`run_loaded`), fails closed when dynamic-pack weak hook is missing OR `ext_intel_free_memory` is unavailable.
   - `ModelGraphBase::min_uncommitted_kv_bytes_per_rank(size_t rank = 0)` appended after `supports_host_cache()` (vtable ABI safe). Implemented in `DenseGraph` (`0`), `Gemma4Graph`, `Qwen35Graph` (via `q35_kv::Growth::min_uncommitted_bytes` summing all attached banks incl. rank-0 drafter: `68 MiB` rank 0 / `64 MiB` rank 1), `Lfm3Graph`, `Qwen4Graph` (deducting `free_pool_bytes()`), `Inkling2Graph` (`Inkling2Rank::full_buffers`); fallback rounds each K/V plane separately to `2 MiB` and classifies `qwen4`/`qwen3next`/`lfm2`/`lfm2moe`/`lfm3`/`inkling2` as VMM-lazy.
   - Explicit `--mode lossless --kv q8_0` fails closed (`rc=2`); `--kv q8_0` NOTICE deferred until after native Inkling resolves; `--ctx` clamp warnings emitted at `engine.hpp` before graph construction.
   - `gguf.hpp` rejects `LCO-*` (`les.moe.layout == "moe.expert_major_packed_v1"` or `*.moe_exps_packed.weight`); `minicpmo5_5`/`zyxt` aliases wired in C++ and Python (`QWEN35_FAMILY_ARCHS`).
   - `universal_server.py` Gemma-4 preflight mirrors `gemma4_swa_kv_ring.hpp` eligibility and `parse_ring_on()` reading `proc_env`; `_is_swa_layer` accepts `list` only (no guessed `%6` or scalar ints); strict unsigned decimal `B70_MEM_RESERVE_MB` (whitespace-only raises `ValueError`); `check_vram_budget` reads `est["mem_reserve_gib"]` directly.
5. **Track 5 — Standalone 4× Arc Pro B70 Dual-BCS Baseline (non-repo `/tmp/hc_allreduce_ph0`, DM'd `1UP-sAbDxXTbliTH`)**
   - All 4 GPUs: `qgroup[0]` (`0x7`) `numQueues=1`, `qgroup[1]` (BCS, `0x2`) `numQueues=1`, full `4×4` P2P `CanAccessPeer=1`, `DMESG_FAULT: 0 -> 0`.
   - Pinned vs Pageable D2H/H2D: `128 KiB` `8.56/8.08` vs `0.44/0.45 GB/s` (`19.5×`), `256 KiB` `13.76/13.83` vs `0.87/0.89 GB/s` (`15.8×`), `1 MiB` `22.69/22.85` vs `2.91/3.07 GB/s` (`7.8×`), `16 MiB` `28.12/28.25` vs `9.44/12.71 GB/s` (`3.0×`).
   - 1-BCS vs 2-BCS bidir GPU[0]: `28.29 vs 28.28 GB/s` @ `16 MiB`. All-4-GPU concurrent pinned bidir: `21.63 GB/s` agg (`48.5 us`) @ `128 KiB` -> **`44.22 GB/s` agg** (`11.06/GPU`) @ `16 MiB`.

## Verification & Benchmarks

### Standalone Wide Split-K GQA (Card 0)
- **Correctness & `.ze_info` (v3):** `222/222 PASS`, `global_max_abs=1.625e-03` (tol `2.0e-03`), `non_finite=0`, `guards=ok`, `kernels=61, spills=0, wsk_resource=0`, `DMESG_FAULT: 256 -> 256 DELTA=0`.
- **True-baseline kernel speedups (vs prod 16/8-stripe & real ring):**
  - E4B `4×7.9K` HD=512: FP16 **`11.72×`** (`8.66 ms -> 738.9 us`, `175.5 GB/s`), Q8 **`9.92×`** (`7.62 ms -> 767.7 us`)
  - E4B `4×32.5K` HD=512: FP16 **`12.02×`** (`35.47 ms -> 2.95 ms`, `180.4 GB/s`), Q8 **`10.10×`** (`31.19 ms -> 3.09 ms`)
  - Q3-8B `4×7.9K` HD=128: FP16 **`3.56×`** (`2.39 ms -> 670.5 us`, `193.5 GB/s`), Q8 **`3.54×`** (`2.17 ms -> 613.8 us`)
  - E4B `4×7.9K` HD=256 `LIN_SWA`: FP16 **`9.29×`**, Q8 **`8.26×`**; Q3-8B `32×1K` FP16 **`4.57×`** (`248.6 GB/s`)
  - `RING` HD=256 FP16 was `0.64–0.91×` (excluded by `!swa_ring` gate).

### Live Card-0 End-to-End Verification (`d028438bbf3094b1...`, `DMESG_FAULT: 256 -> 256 DELTA=0`)
- **`Qwen3-4B-Q4_K_M` (`DenseGraph`) contract checks:**
  - `--mode lossless --kv q8_0`: **`RC=2`** (fail-closed error message).
  - `--ctx 999999 --mode balanced --slots 2 --serve`: **`[b70_engine] WARN: --ctx 999999 clamped to model context_length=40960`** and **`@@CAP ... host_cache=1 ...`**.
  - `--tokenize-only --chat "What is 2+2?"`: `--think` (`...,151667,198`) != `--no-think` (`...,151667,271,151668,271`).
- **`Qwen3-4B-Q4_K_M` Wide Split-K ABBA (`--mode balanced --slots 4 --ctx 4096 --wide-bench 4 --gen 256`):**
  - `A1 (ARC_WIDE_SPLITK=1)`: `3021.56 ms | 338.90 agg tok/s | 84.72 tok/s/slot | 11.80 ms/step`
  - `B1 (ARC_WIDE_SPLITK=0)`: `3285.52 ms | 311.67 agg tok/s | 77.92 tok/s/slot | 12.83 ms/step`
  - `B2 (ARC_WIDE_SPLITK=0)`: `3290.95 ms | 311.16 agg tok/s | 77.79 tok/s/slot | 12.86 ms/step`
  - `A2 (ARC_WIDE_SPLITK=1)`: `3021.55 ms | 338.90 agg tok/s | 84.72 tok/s/slot | 11.80 ms/step`
  - Mean speedup: **`+8.8%` end-to-end** (`338.90 vs 311.42 agg tok/s`, `-1.04 ms/step`, `0.01 ms` jitter).
- **`Qwen3.5-9B-Q8_0` (`Qwen35Graph`) `--mode balanced --ctx 4096 --chat "What is the capital of France? One word." --gen 24`:**
  - `Q35_RC=0`, `VRAM=9.08 GiB`, `prefill warmup: 128 rows, 183.0 ms`, `PREFILL 22 tok in 45.22 ms (486.5 tok/s)`, `DECODE 2 tok in 24.32 ms (41.13 tok/s)`, `TEXT Paris`.

### CPU Tests & Audits
- **CPU suites (100% green):**
  - `arcane/serve/test_universal_server.py`: **`216/216 OK`**
  - `arcane/tests/test_r6_cli_server_m2_cpu.py`: **`17/17 OK`** (incl. PR #539 hash `0dd155e26657060e`)
  - `arcane/tests/test_gemma4_wide_mtp_cpu.py` (`CPU_WIDE_MTP_HARNESS_PASS checks=82207`), `test_qwen35_dense_dpas_and_m2_cpu.py`, `test_gemma4_p02_wcb_batch_cpu.py`: **`31/31 OK`** (post-v3)
  - `arcane/tests/test_llama_server_dropin.py` & `test_minicpmo_w75m5l_contracts_cpu.py`: **OK** (in `43/43` pre-v3 batch; unchanged by v3/v4 fixes)
  - `q35_kv::Growth::min_uncommitted_bytes` standalone C++ probe: **`Q35_GROWTH_MIN_KV_OK r0=68MiB r1=64MiB`**
- **Audits:**
  - 4× Carbon Pro read-only (`d1bfee6e` `0/0/6`, `4703474a` `0/0/5`, `4be03dd7` `0/0/6`, `f44484be` `0/0/4`).
  - Codex Astra 6.3 (`xhigh`, read-only): v1 `FAIL P0=0 P1=8 P2=8` -> v2 `FAIL P0=0 P1=5 P2=4` -> v3 `FAIL P0=0 P1=2 P2=1` -> v4 `FAIL P0=1 P1=1 P2=1` -> **v5 `VERDICT: PASS P0=0 P1=0 P2=0`**.
- **Guards:** `ZERO_FORBIDDEN_FILES_TOUCHED`, `CLEAN_HOST_ONLY` (`b70_engine.cpp`), `COLON_PATHS_COUNT=0`, PR #539 hash `0dd155e26657060e` `MATCH: True`.

## Deferred Follow-Ups
- **Strict FP32-accum Lossless Wide Split-K GQA** variant (currently Lossless keeps existing FP32-accum path).
- **Agent-Venus `IQ2_S` mixed gate/up LUT kernels** (pure C99 reference & FP64 oracle parked from coordinator: `ikc_iq_lut_ref.tar.gz`).
- **Devstral Small 2 24B (`mistral3`)** & `b70 pull/run ajax-9b` (`b38c7a37c8`) on RW `/mnt/raid-models` (`3.1T` free).
