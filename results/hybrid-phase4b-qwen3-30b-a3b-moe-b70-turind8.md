# Hybrid Phase 4B — Real Flagship `Qwen3-30B-A3B` MoE (`IKRW v4`) & TITAN RTX Staging

- **Dispatch:** `EFOtFzRELArC3XPy` | **Base commit:** `466f8d6ca386d28745d0da7bc56ef2d5bfeb2cd3`
- **Host / GPU:** `steve-TURIND8-2L2T` / `Intel(R) Arc(TM) Pro B70 Graphics` (`32,530,182,144` B, OpenCL 3.0 NEO via `dlopen`)
- **models:** `opus=paused kimi=phase4b astra=phase4b carbon=phase4b`
- **Safety / Hygiene:** `journalctl_xe_fault_delta: 0`, `dmesg_fault_delta: null`, `opencl_standalone_half_tokens: 0`, `temp_ggufs_deleted: true`
- **Dual Audits:** Carbon Pro **`VERDICT: PASS — 0 P0, 0 P1`** (4 P2) | Codex `gpt-6.3-astra` **`VERDICT: PASS — 0 P0, 0 P1`** (8 P2)

## Live `Qwen3-30B-A3B-Q4_K_M` (`17.28 GiB`, `qwen3moe`, `48` layers, `128` experts, `top_k=8`, `q_dim=4096`)

| Check | Result |
|---|---|
| `48+0 -O3` GPU `lm_head_v1` | **`25.67` tok/s** (`38.95` ms = `36.60` ms GPU + `2.33` ms `lm_head`), `pass=True` |
| `48+0 -O3` `--host-lm-head` A/B | `5.44` tok/s (`183.77` ms), **`same_ids=True`**, **`4.72×`** faster with GPU `lm_head_v1` |
| `44+4` 2-stage Hybrid (B70 OpenCL + CPU) | **`8/8` exact token match**, `lm_head_host=8/8`, `rel_L2=1.838e-05`, `max_rel_L2=0.000107`, `pass=True` |
| `48+0 -O3` HTTP `--serve` (64 tok) | `/health 200`, `/v1/models 200`, non-stream `200`, SSE `65` chunks exact match + `[DONE]`, `sigterm_rc=0`, coherent `"Paris is the capital"` |
| `48+0` `ASan+UBSan` (6 tok) | `26.21` tok/s (`38.15` ms), `0` sanitizer errors, `pass=True` |

## Regressions & Cross-Vendor Readiness
- **`Qwen3-8B-Q4_K_M` dense regression (`36+0 -O3`):** **`37.24` tok/s** (`26.86` ms, vs Phase 4A `37.33 tok/s`), `pass=True`.
- **Synthetic regressions:** `test_moe_live_san` `PASS`, `test_tf_live_san` `PASS` (`XE_DELTA=0`).
- **Real `nvcc -O3 -arch=sm_75` (`CUDA 12.0.140`):** `ikc_cuda_plugin.cu` compiled exit `0`, `0` warnings, `0` spills on all 7 new expert matvecs (`100%` CUDA↔HIP symmetry).
- **NVIDIA TITAN RTX (`e1:00.0`, `10de:1e02`) bringup:** `nvidia-dkms-580` (`580.196.11`) + `nvidia-cuda-toolkit` installed (`0` removals) and staged in `initrd`; ready for live `56 GiB` 2-vendor Intel B70 + NVIDIA TITAN RTX hybrid on next reboot.

## Deferred Non-Blocking P2s
Recorded cleanly in JSON (`deferred_p2s`) — loader `reset()` MoE clearing, explicit `feed_forward_length == 0`, 3D axis validation pre-flatten, MoE planner `active_bytes_per_token`/workspace reserve, OpenCL `q_dim`/`rope_neox` parity + `j < 16u` clamp + active-row pointer calc, `n_layers` pool/stage check, and dense GPU MoE scratch gating.
