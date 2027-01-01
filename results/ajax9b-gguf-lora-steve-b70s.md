# Ajax-9B + Native GGUF `--lora <path>[:scale]` Support (`steve-b70s`)

- **models:** `opus=claude-opus-5-6(high,impl+fixes) kimi=k3.2-flash(high,server+tests+fixes) astra=gpt-6.3-astra(xhigh,ro-audit-v1+v2+v3:PASS-with-notes-0/0/1) carbon=none(28h-conservation)`
- **Base commit:** `98db822a3a` (`v2.12-universal`)
- **Host:** `steve-b70s` — Intel Arc Pro B70 (`BMG-G31`, Card 0 `0000:23:00.0`), `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Dual-installed binary (`arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`):** `353eb43a041fd94edb38d756e0e6831985354da45926ae04b72ef38aaaf5a378`
- **`.ze_info` (v3, strictly 2-TU rebuild: `qwen35_tu.o` + `b70_engine_main.o`):** `76` images / `6607 (+2)` kernels / `19 (+0)` spills / `17 (+0)` private / `42 (+0)` thread_buffer / `lora_spills=[]`
- **GPU fault delta (`dmesg`):** `0 → 0 (+0)`

## Summary of Changes
1. **Runtime low-rank GGUF LoRA (`arcane/include/loaders/lora.hpp`):**
   - Repeatable `--lora <path>[:scale]` with runtime low-rank delta `y += eff_scale * (x @ A^T) @ B^T` (FP32 accumulation, `F32`/`F16`/`BF16` load conversion, chunked `M > max_m`, stacked-adapter support, `alpha == 0` unscaled `llama.cpp` convention, explicit `user_scale == 0` skip, `SumToHalfKernel` single-round FP32→FP16 accumulation for stacked half outputs).
   - Strict GGUF validation: `general.type == "adapter"`, `adapter.type == "lora"`, `general.architecture` match, `general.alignment` `KV_UINT32`, duplicate metadata key rejection, wrong-typed alpha rejection, `split.count > 1` & `adapter.alora.invocation_tokens` rejection, finite A/B element checks, F64 alpha precision preserved through `eff_scale`.
   - Lifetime & concurrency hardening: `std::optional<sycl::queue>` init-queue check + exclusive serial submission contract, `DmaQuarantine::global()` safe teardown + staging drain guard on exception, preflight claims/shapes/VRAM check before USM allocation, `std::invalid_argument` (`rc=2`) for bad adapter inputs vs `std::runtime_error` (`rc=1`) for device/VRAM errors.
2. **CLI & Graph Wiring (`arcane/tools/b70_cli_args.hpp`, `arcane/tools/b70_engine.cpp`, `arcane/src/models/qwen35_graph.hpp`, `arcane/src/models/qwen35_mtp.hpp`):**
   - Repeatable `--lora` parsing, `--help`, `--print-dispatch`, pre-load file/target checks (`rc=2` on bad syntax/missing file/TP>1/unsupported arch/Xe-LPG), dynamic-pack consumption acknowledgement (`kSpecsEnv` cleared by `Qwen35Graph`).
   - All 12 `qwen35` projections wired (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`), including `w_gdn_stacked`, prefill team, `run_gdn`, fused gate/up & PTQ1 pair bypass, residual input safety, claim validation, and zero-scale parity.
   - **`q35_match_dims` trailing-singleton-dims fix** (`qwen35_mtp.hpp` + `qwen35_graph.hpp`, zero `gguf.hpp` edit): accepts GGUF tensors padded with trailing singleton `ne[d] == 1` dims (all 442 tensors in `pewdsiepie/Ajax-9B-GGUF` `ajax-base-Q4_K_M.gguf` have `n_dims=4 [..., 1, 1]`), while rejecting insufficient rank, `n_dims > 4`, and non-singleton trailing dims.
3. **Server Wiring (`arcane/serve/universal_server.py`):**
   - Repeatable `--lora PATH[:SCALE]` forwarded in order; added `"lora"` to `_SINGLE_MODEL_FLAGS` (Studio mode rejects `--lora` before startup); tightened `_parse_lora_spec` to ASCII regex, decimal-nonzero check, exact `struct.pack('<f', ...)` float32 overflow/underflow, no control chars, no leading `-`.
   - **PR #539 no-touch zone (`L5764–6230`): verified 0 edits** (first diff hunk starts at `L8379`).
4. **Tests:**
   - `arcane/tests/test_lora_gguf_cpu.cpp` (new)
   - `arcane/tests/test_lora_cli_server_cpu.py` (new)
   - `arcane/tests/test_lora_gpu.cpp` (new, decoupled SYCL oracle)
   - `arcane/tests/test_b70_engine_cli_flags.py` (allowlist update)
   - `arcane/tests/test_minicpmo55_stage2_cpu.py` & `arcane/tests/test_qwen35_gpu_mtp_and_router.py` (updated extraction harnesses with `q35_match_dims` / `add_lora` stub + singleton acceptance/non-singleton rejection assertions)

## Verification Results
- **Models tested (SHA-256 verified against HF `SHA256SUMS`):** `ajax-base-Q4_K_M.gguf` (`5.4G`), `mmproj-ajax-f16.gguf` (`876M`), `ajax-adapter-f32.gguf` (`331M`, `rank=32`, `alpha=64.0`, `496` F32 tensors / `248` projections, `330.2 MiB` VRAM).
- **CPU tests:**
  - `test_lora_gguf_cpu`: **`13/13` tests, `0` failed, `4,199` checks, `0` warnings** (ASan+UBSan clean).
  - `test_lora_cli_server_cpu.py`: **`9/9` OK**.
  - `test_qwen35_gpu_mtp_and_router.py`: **PASS**.
  - `test_minicpmo55_stage2_cpu.py` `shape`: **PASS** *(2 pre-existing unrelated failures on `origin/main` left untouched: `warmup_prefill_kernels`/`launch_moe_expert_major`/`try_launch_conv1d_silu_split_l2norm_128` in `prof`, and `test_tap_header_is_small_and_host_only` 216 lines vs 120)*.
- **Standalone GPU Oracle (`test_lora_gpu`, Card 0):**
  - **`LORA_GPU_PASS checks=36445395`** (finite-guarded on every element)
  - `f32->f32` / `f16->f32`: `max_abs_err <= 2.39e-7` (tol `1e-4`)
  - `f32->f16` / `f16->f16`: `max_abs_err <= 2.44e-4` (tol `2e-3`)
  - `scale=0.0`: `0.000e+00` bit-identical (`memcmp`)
  - `.ze_info`: **`2` images / `5` kernels (incl. `SumToHalfKernel`) / `0` spills / `0` private / `0` thread_buffer**
- **CLI negative checks (`--print-dispatch`):** `5/5` rejected with `rc=2`; valid prints `lora=/tmp/ajax9b/ajax-adapter-f32.gguf:1`.
- **Live Card-0 Ajax-9B (`ChatML`, greedy 64 tokens, `dmesg 0 → 0`):**

| Config (binary v3 unless noted) | LoRA VRAM | Prefill (25 tok) | Decode (64 tok) | Parity / Output |
|---|---:|---:|---:|---|
| Base only | — | `47.53 ms` | **`84.08 tok/s`** | Reference |
| Base + `--lora ...:0.0` | `0.0 MiB` | `48.47 ms` | **`84.46 tok/s`** | **`V3_LORA_ZERO_BIT_EXACT=PASS`** (64/64 tok) |
| Base + `--lora ...:0.5` *(v1)* | `330.2 MiB` | `54.19 ms` | **`61.09 tok/s`** | Smooth divergence from base |
| Base + `--lora ...:1.0` (`eff_scale=2.0`) | `330.2 MiB` | `54.76 ms` | **`61.17 tok/s`** | **`V3_LORA_ONE_DIFF_CONFIRMED=PASS`** |

- **Live Vision & `universal_server.py` smoke (`256×256` PNG red square on blue background, `dmesg 0 → 0`):**
  - `base+vision` *(v1)*: `/health 200`, text `'The capital of France is Paris.'`, vision `' A red square in the center of a blue background.'` (`prompt_tokens=95, completion_tokens=11`).
  - `base+vision+lora` *(v1 & v2)*: `/health 200`, text `'The capital of France is Paris.'`, vision `' A red square in the center of a blue background.'` (`prompt_tokens=95, completion_tokens=11`).

## Codex Astra 6.3 Read-Only Audit Trail
- **v1 (`--effort xhigh`):** `FAIL — 0 P0, 4 P1, 8 P2` (PR #539 PASS, all 12 graph hooks PASS).
- **v2 (`--effort xhigh`):** `FAIL — 0 P0, 1 P1, 3 P2` (all 4 v1 P1s resolved; caught CI extraction tests + `general.alignment` + F64 alpha + Python float32 edge).
- **v3 (`--effort xhigh`):** **`VERDICT: PASS-with-notes — 0 P0, 0 P1, 1 residual P2`** (residual note: rare binary64→binary32 double-rounding mismatches in Python `_parse_lora_spec` at exact float32 rounding boundaries `3.4028235677973366e38` / `7.006492321624086e-46`; PR #539 `L5764–6230` verified 0 changes; `git diff --check` clean).
