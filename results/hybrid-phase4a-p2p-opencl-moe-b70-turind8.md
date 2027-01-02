# Hybrid Phase 4A — Live P2P Bridge, OpenCL B70 Speed Upgrade & IKME Mode 3 MoE

- **Dispatch:** `S6fVy0FYdHfp8Ksy` | **Base commit:** `7b73b8d7567416858d556a9a43e6d48552cc16c1`
- **Host / GPU:** `steve-TURIND8-2L2T` / `Intel(R) Arc(TM) Pro B70 Graphics` (`32,530,182,144` B, OpenCL 3.0 NEO via `dlopen`)
- **models:** `opus=paused kimi=phase4a astra=phase4a carbon=phase4a`
- **Safety / Hygiene:** `journalctl_xe_fault_delta: 0`, `dmesg_fault_delta: null`, `opencl_standalone_half_tokens: 0`, `temp_ggufs_deleted: true`
- **Dual Audits:** Carbon Pro v1 & v2 delta **`VERDICT: PASS — 0 P0, 0 P1`** | Codex `gpt-6.3-astra` v3 **`VERDICT: PASS — 0 P0, 0 P1`**

## Deliverable 1 — Live 2-Stage Hybrid B70 + CPU behind `tools/arcane_p2p_bridge.py` (`--zero-archive`)
- `/health 200`, `/v1/models 200`, non-stream `'The capital of France is Paris.'`, SSE `8` chunks exact match + `[DONE]`.
- `archive_residue_count=0`, `xe_fault_delta=0`, `hybrid_rc=0`, `provider_rc=0`, `proxy_rc=0`.

## Deliverable 2 — OpenCL B70 Subgroup / Vectorized Kernel Upgrade (`-O3`, `XE_DELTA=0`)

| Model | Baseline | Phase 4A (`gpu lm_head_v1`) | Speedup vs Baseline | `--host-lm-head` A/B | 2-Stage Parity |
|---|---|---|---|---|---|
| `Qwen3-8B-Q4_K_M` (`36+0`) | `9.38` tok/s (`106.60` ms = `92.37` + `14.19`) | **`37.33` tok/s** (`26.79` ms = `22.10` + `4.66`) | **`3.979×`** | `3.48` tok/s (`same_ids=True`, `10.72×`) | `32+4`: `8/8` exact (`lm_host=8/8`, `max_rel_L2=0.000210`) |
| `Qwen3-1.7B-Q4_K_M` (`28+0`) | `17.25` tok/s (Phase 3C) | **`108.60` tok/s** (`9.21` ms = `6.89` + `2.33`) | **`6.297×`** | `6.45` tok/s (`same_ids=True`, `16.83×`) | `14+14`: `12/12` exact (`lm_host=12/12`, `max_rel_L2=0.001235`) |
| `Qwen2.5-0.5B-Instruct-Q4_K_M` (`24+0`, `ASan+LSan`) | `60.90` tok/s (Phase 3C `-O3`) | **`156.18` tok/s** (`6.40` ms) | **`2.56×`** | — | `102 B / 3 allocs` unchanged LSan baseline |

- `Qwen3-8B-Q4_K_M` (`36+0`, `ASan+UBSan`): `37.66` tok/s, `unloaded=1`, `teardown_ok=1`, `pass=1`, 0 sanitizer findings.
- `Qwen3-1.7B-Q4_K_M` (`28+0`, v2 recheck after audit fixes): `108.70` tok/s (`9.20` ms), `pass=1`.
- HTTP `--serve`: `--serve --verify-single-stage` rejected (`rc=1`); `Qwen3-1.7B` `28+0 -O3` passed `/health 200`, `/v1/models 200`, non-stream `200`, SSE `17` chunks exact match + `[DONE]`, `sigterm_rc=0`.

## Deliverable 3 — Hybrid MoE (`IKME` Mode 3) across All 4 ABI Plugins
- Added `arcane/plugins/hybrid/ikc_moe_common.h` (`64 B` POD, `IKC_STAGE_MODE_MOE_TF=3`, SplitMix64 fixture generators, strict manifest validator) + `ARCANE_CAP_MOE_STAGE` across `ref_ikc_cpu_plugin.c`, `ikc_opencl_plugin.c`, `ikc_cuda_plugin.cu`, and `ikc_hip_plugin.cpp`.
- Live B70 OpenCL + CPU `test_hybrid_moe_b70_opencl_live` (`ASan+UBSan`, `[4,2]` split, `MOE_RC=0`, `XE_DELTA=0`):
  - `Q4_K`/`BF16` `renorm=0`: `worst_rel_L2=2.691792e-04`, `kv_equiv=0`, `rollback=1`
  - `Q4_K`/`BF16` `renorm=1`: `worst_rel_L2=2.427244e-06`, `kv_equiv=0`, `rollback=1`
  - `Q6_K`/`FP16` `renorm=0`: `worst_rel_L2=6.813401e-06`, `kv_equiv=0`, `rollback=1`
  - `Q6_K`/`FP16` `renorm=1`: `worst_rel_L2=1.520349e-05`, `kv_equiv=0`, `rollback=1`
  - Negative checks, tie-break (`0,1`), and NaN rejection/propagation all pass; Phase 2C regression (`test_tf_live_san`) passes (`Q6_K byte_exact=true`).

## Audit Trail & Fixes
- Fixed Codex v1/v2 `P1-1` in `tests/hybrid/test_hybrid_moe_b70_opencl_live.cpp`: `PluginLib::quarantined` skips `dlclose`, heap-owned DMA transfer buffers drained via `v.synchronize()` before unwinding/release, `stage_close` failure skips `kv_pool_destroy`, failed child release skips `close(dev)`, and `expect_pool_invalid`/`expect_stage_invalid`/`check_moe_caps`/`run_negative_checks` all propagate `PluginLib&`.
- Also fixed `P2-1` (CPU `2u * norm_bytes`), `P2-2` (CUDA/HIP `SetDevice` ordering), `P2-6` (OpenCL `clReleaseProgram` quarantine), `P2-7` (`arcane_hybrid_run.cpp` per-device `dev_clean`), `P2-11` (NaN propagation `c!=17`), `P2-12` (prefix overwrite rollback), `P2-13` (slot-1 initial snapshot restore).
- Deferred non-blocking P2s: `P2-3`, `P2-4`, `P2-5`, `P2-8`, `P2-9`, `P2-10`, `P2-14`.
