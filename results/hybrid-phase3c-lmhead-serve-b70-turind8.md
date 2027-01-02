# Hybrid Phase 3C Receipt — On-Device `lm_head_v1` + Loopback OpenAI HTTP `--serve` (B70 `turind8`)

- **Dispatch:** `ZNSEmX4RCVdukXSx`
- **Base commit:** `3bdc6b2d4510708faa847bc34caf04ec2d2247df`
- **Host / GPU:** `steve-TURIND8-2L2T` / `Intel(R) Arc(TM) Pro B70 Graphics` (`32,530,182,144` B, OpenCL 1.2 via `dlopen`)
- **Models stamp:** `models: opus=paused kimi=phase3c astra=phase3c carbon=paused`
- **Codex audit (`gpt-6.3-astra`, `high`, read-only):** **`VERDICT: PASS — 0 P0, 0 P1`** (v5; 2 residual P2 notes below)
- **GPU fault delta:** `dmesg_fault_delta: null` (`journalctl -k` `xe` fault delta = `0`)
- **Temp GGUFs:** deleted (`temp_ggufs_deleted: true`)
- **OpenCL `half` tokens:** `0` | **Path leaks:** `0`

## Live B70 Results

### `Qwen3-1.7B-Q4_K_M` (`qwen3`, `qk_norm=1`)
- **`28+0` `-O3` A/B (`same_token_ids=true`):**
  - Host `lm_head`: `168.51 ms/tok` (**`5.93 tok/s`**, `lm_head=114.24 ms`)
  - **On-device B70 `lm_head_v1`:** **`57.98 ms/tok` (`17.25 tok/s`, `lm_head=12.92 ms`)**
  - **Speedup:** **`2.906×` e2e** / **`8.85×` `lm_head`**
- **`14+14` `-O3` parity (`ref=OpenCL`):** **`12/12` exact**, **`lm_head_host=12/12`**, `rel_L2=0.0014207`, `ring=0.056 ms`, `pass=true`
- **`28+0` `ASan+UBSan` (`8 tok`):** `pass=true`, `teardown_ok=true`, `unloaded=true`

### `Qwen2.5-0.5B-Instruct-Q4_K_M` (`qwen2`, `Q5_0` + bias)
- **`24+0` `-O3` A/B (`same_token_ids=true`):**
  - Host `lm_head`: `26.97 ms/tok` (**`37.08 tok/s`**, `lm_head=11.79 ms`)
  - **On-device B70 `lm_head_v1`:** **`16.42 ms/tok` (`60.90 tok/s`, `lm_head=1.37 ms`)**
  - **Speedup:** **`1.643×` e2e** / **`8.58×` `lm_head`**
- **`12+12` `ASan+UBSan` (`--ignore-eos`, `ref=OpenCL`):** **`12/12` exact**, **`lm_head_host=12/12`**, `rel_L2=0.000387538`, `ring=0.066 ms`, `pass=true`

### Additional Gates
- **IKRW v3 + `lm_head_v1` version/overflow gate:** CPU & OpenCL-B70 pass `lm_head_v1` (`16 B`), `v2` (old & v3 size) → `ARC_INVALID`, `v3` → `ARC_OK`, tie-break `id=17`, `128×1e19f` RMSNorm overflow → `ARC_INVALID`, `NaN` → `ARC_INVALID`.
- **Phase 2C `IKCM` regression (`test_tf_live_san`):** `pass=true`, `golden_q6k_pass=true`, `unmatched_pin_endpoint_pass=true`.
- **LSan (`24+0` `Qwen2.5-0.5B-Q4_K_M`):** exact baseline `102 B` / `3 allocs` (`48 + 48 + 6`, zero new leaks).
- **Loopback HTTP `--serve`:** `--host 0.0.0.0` rejected (`rc=1`); both `Qwen3-1.7B 28+0 O3` and `Qwen2.5-0.5B 12+12 ASan+UBSan` passed `/health`, `/v1/models`, `404`/`405`/`400` (bad JSON, empty messages, duplicate JSON keys, fractional/exponent `max_tokens`), non-stream, SSE exact content match + `[DONE]`, and `SIGTERM rc=0`.
- **CUDA / HIP:** source review + Clang host/device stub syntax checks passed (no native CUDA/HIP SDK on this host).

## Residual P2 Notes (Codex v5)
1. `tools/hybrid/arcane_hybrid_run.cpp:567`: restore clean-guard before device `close()` after failed child `stage_close()`.
2. `tools/hybrid/arcane_hybrid_run.cpp:2148-2149`: reject combining `--serve` with `--verify-single-stage` explicitly.
