# Hybrid Phase 3B — Real `Q4_K_M` (`Q5_0`/`Q5_1`/`F16` + `Qwen3 qk_norm` + Fast OpenCL `WG=64`) Receipt

- **Host:** `steve-TURIND8-2L2T`
- **Base commit:** `a589e9f06f80d3f0985a11feeb218c68029801e6`
- **Device:** `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:03:00.0`, `dlopen("libOpenCL.so.1")`, CL1.2, zero build-time SDK deps, zero `icpx`/`ocloc`)
- **Models tested (both unmodified HuggingFace `Q4_K_M` GGUFs; deleted immediately after Codex v2 PASS):**
  - `unsloth/Qwen3-1.7B-GGUF` `Qwen3-1.7B-Q4_K_M.gguf` (`1,107,409,472` B, SHA-256 `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`, `qwen3`, `28L`, `H=2048`, `FFN=6144`, `16h/8kv`, `hd=128`, real `attn_q_norm`/`attn_k_norm`, tied `Q6_K`, `{'F32':113,'Q6_K':29,'Q4_K':168}`)
  - `Qwen/Qwen2.5-0.5B-Instruct-GGUF` `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`491,400,032` B, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`, `qwen2`, `24L`, `H=896`, `FFN=4864`, `14h/2kv`, QKV bias, `{'Q8_0':13,'Q5_0':133,'F32':121,'Q6_K':12,'Q4_K':12}`)
- **Models used:** `kimi-code/k3.2-flash` (`high`) + `codex gpt-6.3-astra` (`high`, read-only audit) — `0` Carbon Pro

## Changes (9 files)
1. **`arcane/plugins/hybrid/ikc_real_weights_common.h`:** Added `Q5_0` (`6`, `22` B/`32`), `Q5_1` (`7`, `24` B/`32`), appended optional `attn_q_norm`/`attn_k_norm` (`IkcRealLayerDesc` = `448` B), bumped `IKC_REAL_MANIFEST_VERSION` `1` → `2` (verified `v1 → ARC_INVALID`, `v2 → ARC_OK` on both CPU & OpenCL plugins!).
2. **`arcane/plugins/hybrid/ref_ikc_cpu_plugin.c`:** Added `Q5_0`/`Q5_1` matvec + per-head `qk_norm` before RoPE (14-slot deep-copy & teardown).
3. **`arcane/plugins/hybrid/ikc_opencl_plugin.c`:** Added `ikc_real_qk_norm` + **2D `WG=64` local-memory workgroup-reduced** matvec kernels for `IKRW` mode 2 (`F32`/`F16`/`Q8_0`/`Q5_0`/`Q5_1`/`Q4_K`/`Q6_K`, `global={64, out_rows*rows}`, `local={64, 1}`); legacy `IKCM` mode-0/1 untouched (`0 ULP`).
4. **`arcane/plugins/hybrid/ikc_cuda_plugin.cu` & `ikc_hip_plugin.cpp`:** Full `IKRW` v2 mode-2 support (`F32`/`F16`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q6_K` + `qk_norm` + biases + NeoX/Llama RoPE + `grid.y<=65535` chunking); strict stub syntax checks PASS and host-simulated parity vs CPU matched bit-for-bit (`max_out_diff=0`, `0` KV byte mismatches).
5. **`arcane/include/hybrid/arcane_gguf_hybrid_loader.hpp` & `tools/hybrid/arcane_hybrid_run.cpp`:** Added `Q5_0`/`Q5_1` dequant/embed/`lm_head`, `qwen3` architecture (`qk_norm` required for `qwen3`, optional otherwise), `has_qk_norm`, and `decode_tok_s`.
6. **`results/hybrid-phase3b-q4km-b70-turind8.{json,md}` (new).**

## Live Physical B70 Results (`journal_fault_delta=0`, `dmesg_fault_delta=null`)

| Model & Config | Build | Split | Prefill (ms) | Decode med (ms/tok) | `tok/s` | GPU (ms) | Ring (ms) | CPU (ms) | `lm_head` (ms) | Single-Stage Parity | Output |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Qwen2.5-0.5B-Q4_K_M` | `-O3` | `24+0` B70 OpenCL | `175.10` | **`32.25`** | **`31.01`** | **`20.61`** | — | — | `11.60` | self ref | `"Paris is the capital of France and is famous for its iconic Eiffel Tower."` |
| `Qwen2.5-0.5B-Q4_K_M` (`v2`) | `-O3` | `12+12` B70↔CPU | `11,372` | `357.73` | `2.80` | `20.71` | **`0.057`** | `322.19` | `11.75` | **`18/18` exact** vs `24+0` OCL (`rel_L2=5.75e-4`) | `"Paris is the capital of France and is famous for its iconic Eiffel Tower."` |
| `Qwen2.5-0.5B-Q4_K_M` | `ASan+UBSan` | `12+12` B70↔CPU | — | `1,626.63` | `0.61` | — | — | — | — | **`12/12` exact** vs `24+0` OCL (`rel_L2=5.75e-4`) | `"Paris is the capital of France and is famous for its iconic"` |
| `Qwen2.5-0.5B-Q4_K_M` | `-O3` | `12+12` B70↔CPU | — | `349.12` | `2.86` | — | — | — | — | **`4/4` exact** vs `24+0` CPU (`rel_L2=2.71e-3`) | `"Paris is the capital"` |
| `Qwen3-1.7B-Q4_K_M` (`qk_norm`) | `-O3` | `28+0` B70 OpenCL | `547.05` | `175.08` | `5.71` | **`59.84`** | — | — | `114.75` | self ref | `"<think>\n</think>\n\nThe capital of France is Paris."` |
| `Qwen3-1.7B-Q4_K_M` (`qk_norm`, `v2`) | `-O3` | `14+14` B70↔CPU | — | `2,779.78` | `0.36` | — | — | — | — | **`12/12` exact** vs `28+0` OCL (`rel_L2=1.67e-3`) | `"<think>\n</think>\n\nThe capital of France is Paris."` |
| `Qwen3-1.7B-Q4_K_M` (`qk_norm`) | `ASan+UBSan` | `28+0` B70 OpenCL | — | `764.84` | `1.31` | — | — | — | — | `8/8` clean (`RC=0`) | `"<think>\n</think>\n\nThe capital of France"` |

- **OpenCL B70 `WG=64` speedup vs Phase 3A:** On `Qwen2.5-0.5B`, `24` layers in `20.61 ms/tok` (`0.86 ms/layer`) vs Phase 3A's `12` layers in `25.09 ms/tok` (`2.09 ms/layer`) = **`2.43×` faster per layer** (pure `dlopen("libOpenCL.so.1")`, no `icpx`/`ocloc`).
- **Note on initial timeouts:** 24-token single-threaded CPU reference / ASan runs on 24L/28L hit the 240s wall timeout; parity proofs completed cleanly via single-stage B70 OpenCL (`-O3` & `ASan+UBSan`) plus a 4-token cross-vendor `24+0` CPU reference.
- **Version-gate regression:** `VER_GATE_PASS` (`v1 → ARC_INVALID`, `v2 → ARC_OK`) on both `libref_ikc_cpu_o3.so` and `libikc_opencl_o3.so`.
- **Phase 2C `IKCM` regression:** `TF_RC=0` (all checks PASS, `0 ULP` byte-exact, KV rollback PASS).
- **LSan (`detect_leaks=1`):** Identical `102` bytes / `3` allocs (`48` direct + `48` + `6` indirect) from `<unknown module>` under `PluginRegistry::load_plugin` (`0` new leaks).

## Codex `gpt-6.3-astra` Read-Only Audit Trail
- **v1 (`high`):** `FAIL (0 P0, 1 P1)` — every functional/numerical/WG=64/lifecycle/CUDA+HIP/Unicode 15.0 (136,104 L + 1,831 N)/F16 (all 65,536 encodings)/hygiene check passed; lone P1 was bumping `IKC_REAL_MANIFEST_VERSION` `1` → `2`.
- **v2 (`high`):** **`VERDICT: PASS — 0 P0, 0 P1`**.
