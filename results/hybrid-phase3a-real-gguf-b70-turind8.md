# Hybrid Phase 3A — First Real End-to-End GGUF Generation Across 2 `dlopen` Plugins

- **Host:** `steve-TURIND8-2L2T`
- **Base commit:** `88a40b88045bfb3e1bf72ce561f4ff6d2f739739`
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` — `qwen2.5-0.5b-instruct-q8_0.gguf` (`675,710,816` B, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`, `Q8_0: 170`, `F32: 121`, `24` layers, `hidden=896`, `ffn=4864`, `14h/2kv`, `head_dim=64`, `rope_theta=1e6`, `rope_neox=true`, `rms_eps=1e-6`, GPT-2 byte-level BPE)
- **Temporary GGUF cleanup:** Deleted immediately after Codex v3 audit passed (`temp_gguf_deleted=true`).
- **Stage 0 (OpenCL via `dlopen("libOpenCL.so.1")`):** `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:03:00.0`), layers `[0, 12)`
- **Boundary Transport:** `DoubleBufferedBoundaryRing` (FP32 wire activations)
- **Stage 1 (CPU plugin):** `Ref-IKC-CPU`, layers `[12, 24)`
- **Models used:** `kimi-code/k3.2-flash` (`high`) + `codex gpt-6.3-astra` (`high`, read-only audit) — `0` Carbon Pro, `0` `icpx`/`ocloc`

## New & Modified Files (7 files)
- `arcane/plugins/hybrid/ikc_real_weights_common.h` (new — `IKRW` `0x57524B49` real-weights manifest contract, `F32`/`F16`/`Q8_0`/`Q4_K`/`Q6_K` overflow-safe validators)
- `arcane/plugins/hybrid/ref_ikc_cpu_plugin.c` (modified — deep-copied `IKRW` mode-2 real GGUF execution, QKV bias, NeoX/Llama RoPE, runtime `rms_eps`/`rope_theta`/`ffn_dim`, 10-buffer scratch accounting, `LOCK()`-protected manifest detection)
- `arcane/plugins/hybrid/ikc_opencl_plugin.c` (modified — CL1.2 `IKRW` mode-2 kernels via `dlopen("libOpenCL.so.1")`, `UINT32_MAX` guard, `size_t` RoPE offsets, `LOCK()`-protected manifest detection, zero `half` keyword collisions)
- `arcane/include/hybrid/arcane_gguf_hybrid_loader.hpp` (new — RAII `mmap` GGUF v2/v3 parser, `ModelProfile` builder for `arcane_pp_planner.hpp`, exact Unicode 15.0 scalar-aware Qwen2 GPT-2 byte-level BPE tokenizer, ChatML formatter, host embed/RMSNorm/thread-parallel `lm_head_argmax`)
- `tools/hybrid/arcane_hybrid_run.cpp` (new — 2-stage CLI runner with planner wiring, `--verify-single-stage` token-for-token parity, strict handle creation temps, async stream drain & quarantine, strict RFC 8259 JSON)
- `results/hybrid-phase3a-real-gguf-b70-turind8.{json,md}` (new)

## Live End-to-End Physical B70 Result (`ASan+UBSan`, `detect_leaks=0:halt_on_error=1`)
- **ChatML prompt (35 real GPT-2 BPE tokens):** `"In one sentence, what is the capital of France and why is it famous?"`
- **Generated text (18 tokens, stopped cleanly at EOS `151645`):**
  > `Paris is the capital of France and is famous for its iconic Eiffel Tower.`
- **Generated token IDs:** `[59604, 374, 279, 6722, 315, 9625, 323, 374, 11245, 369, 1181, 26277, 468, 3092, 301, 21938, 13, 151645]`
- **Single-stage `[0, 24)` CPU reference verification:**
  - **`matched_tokens`:** **`18 / 18`** (**`exact_token_match=true`**)
  - Final hidden state (reference-norm): `rel_L2=0.002561`, `max_abs=0.114767`, `max_rel_L2=0.005716`
- **Planner (`plan_asymmetric_pp`):** `ok=true`, `stages=2`, `est_decode_ms=0.857`, `est_transport_ms=0.015` (planned `[0,11)` + `[11,24)`, overridden via `--split-layers 12` to place `[0,12)` on B70 OpenCL).
- **Timings (under `ASan+UBSan`, unoptimized `-O1 -g`):**
  - **Prefill (`35` tokens):** total `18,315.56 ms` (Stage 0 B70 OpenCL `81.18 ms` | ring `0.070 ms` | Stage 1 CPU `18,206.90 ms`)
  - **Decode median:** `574.61 ms/tok` (Stage 0 B70 OpenCL `25.09 ms` | ring `0.061 ms` | Stage 1 CPU `521.97 ms` | host `lm_head` `26.47 ms`)
- **Lifecycle & Safety:** `live_rc=0`, `phase_2c_ikcm_regression_rc=0`, `journal_fault_delta=0`, `dmesg_fault_delta=null` (unprivileged `dmesg` restricted), `quarantined=false`, `teardown_ok=true`, `unloaded=true`, `pass=true`.

## Sanitizers & Tokenizer Verification
- **`ASan+UBSan`:** `exit_code=0`, `0` plugin or runner errors.
- **`LSan` (`detect_leaks=1`):** Identical `102` bytes in `3` allocations (`48` direct + `48` + `6` indirect) from `<unknown module>` under `PluginRegistry::load_plugin` (`0` new leaks vs Phases 2A–2C).
- **Qwen2 tokenizer:** Differential check across `23,052` strings vs Perl Unicode regex + HF BPE reference reported `0` mismatches (`".\n"` → `[624]`, `"_a"` → `[4306]`); Codex independently verified Unicode 15.0 L/N tables exhaustively (`0` differences).
- **Evidence SHA-256:**
  - `live_results.json`: `d782ba1ecc0e57a8fb5c1fa37b515a694a8115596694ca587e7afebf5fc3dae1`
  - `live_lsan_stderr.log`: `709c33a68dc1f7de375f781ae288acc7ab68d62388b0aa526cb9fe5de50f7e74`

## Codex `gpt-6.3-astra` Read-Only Audit Trail
- **v1 (`high`):** `FAIL (0 P0, 6 P1)` — partial-copy ownership, unsynchronized manifest detection, partial stage init RAII, failed-async drain/quarantine, Qwen2 pre-tokenizer, nonfinite rejection.
- **v2 (`high`):** `FAIL (0 P0, 2 P1)` — 4/6 P1s + all 6 P2s + exhaustive Unicode 15.0 tables PASS; remaining 2 failure-path items: temp-handle creation before `ARC_OK`, skip `kv_pool_destroy` after failed `stage_close` & block reference run after quarantined main teardown.
- **v3 (`high`):** **`VERDICT: PASS — 0 P0, 0 P1`**.
