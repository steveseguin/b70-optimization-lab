# Wave-IKC2B — Phase 4 Local Pinned `llama.cpp` SYCL Tier A Adapter (`steve-b70s`, `0000:43:00.0`)

- **models:** `opus=task-26327 kimi=none(ikc2a+ikc2c) carbon=b3ba091a astra=task-26411`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md)`
- **Core baseline:** `2afd494a60` (`git diff 2afd494a60 -- tools/ikc/*.py` empty)
- **External worktree (zero `llama.cpp` code copied into Arcane; no upstream PR):** `/home/steve/src/llama.cpp-ikc-3e9bf4a132b4` (tag `b13808`, commit `3e9bf4a132b462e7400ad94fc9e012d27633d1df`), adapter bundle SHA-256 `172ba2c1c29a8f269cecaa42fee067c4cd18ab580656ef8654e66610b87336e8`.
- **Changes in `ggml/src/ggml-sycl/`:** `CMakeLists.txt` (`+7`), `ggml-sycl.cpp` (`+48`), new `ikc_q8p_adapter.hpp` (`33` lines, C++17), `ikc_q8p_adapter.cpp` (`518` lines, C++20 `-fp-model=precise -ffp-contract=off`).
- **Env controls:** `GGML_SYCL_IKC_Q8P=0` default (untouched native rollback), `GGML_SYCL_IKC_STATS=1` (per-bucket migrated/fallback counters), `GGML_SYCL_IKC_MIN_M`/`MAX_M` (default `1..8`).
- **Read-only GGUF SHA-256 unchanged:** `Qwen3.5-9B-Q8_0.gguf` = `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4`.
- **GPU faults:** `TOTAL_NEW_GPU_FAULTS=0`.

## 1. Correctness, Parity & Anti-Gaming Stats (Post-P1-Fix Build `r2`)

- **`test-backend-ops test -b SYCL0 -o MUL_MAT -p type_a=q8_0` (`IKC_Q8P=1`):** **`174/174` PASSED**, `migrated_dispatches`: `m1=21, m2_4=17, m5_8=19` (`57` total), `cache_packs=56 == cache_invalidations=56`, `cache_bytes=0`, `cache_peak_bytes=17.8 MB`, `pack_ms=46.1 ms`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Real-token generation (`Qwen3.5-9B-Q8_0.gguf`, `-ngl 99 -c 4096 -fa off -ctk f16 -ctv f16 --temp 0 -n 64 -s 42`):**
  - Arm 0 (`IKC_Q8P=0`): `migrated=0, disabled=16185`, SHA-256 `e31857715d7234a3c46333d64fe0b98c8b88da6819b799d2ab572d78201e7c92`.
  - Arm 1 (`IKC_Q8P=1`): **`migrated: m1=15697, m2_4=244, native_fallback=0`** (`m_too_large=244`), `cache_packs=249 == cache_invalidations=249`, `cache_bytes=0`, `cache_peak_bytes=8,431,599,616 B (7.85 GiB)`, `pack_ms=8,702.5 ms`, **identical SHA-256 `e31857715d7234a3c46333d64fe0b98c8b88da6819b799d2ab572d78201e7c92`**.
  - *VRAM caveat:* default `-c 262144` OOMs with `9.5 GB` weights + `7.85 GiB` shadow planar cache + 256K FP16 KV on 32 GiB B70; `-c 4096` fits cleanly.

## 2. Paired ABBA `exp(log_LCB95)` Verdicts (`0→1→1→0`, `B70_PROF=0`)

*Timing note:* ABBA ran on pre-P1-fix build (`r2` added only safety/invalidation/exception hardening with identical math and `174/174` + SHA-identical output).

### `llama-bench` (`Qwen3.5-9B-Q8_0.gguf`, `-ngl 99 -fa 0 -ctk f16 -ctv f16 -p 512 -n 128 -r 3`)

| Metric | Arm 0 (`=0`) | Arm 1 (`=1`) | Geo Mean | `exp(log_LCB95)` (2blk / 6rep) | Verdict |
|---|---:|---:|---:|---:|---|
| `pp512` (unmodified `m_too_large`) | `3378.97 / 3399.99` | `3396.29 / 3394.68` | `1.0018×` | `0.9809 / 0.9975` | unmodified bucket |
| `tg128` (`M=1` E2E, `95,885` migrated/run) | `62.90 / 62.90` | `60.44 / 60.48` | **`0.9612×`** | `0.9590 / 0.9605` | **`native_fallback`** (`M=1` kernel + GLU unfusion) |

### `test-backend-ops perf -b SYCL0 -o MUL_MAT -p type_a=q8_0` (51 Shapes)

| Shape / Bucket (`m=4096, k=14336`) | Arm 0 (µs) | Arm 1 (µs) | Geo Mean | `exp(log_LCB95)` | Verdict |
|---|---:|---:|---:|---:|---|
| `n=1` (`M=1`) | `106.16 / 106.11` | `109.25 / 109.16` | `0.9719×` | `0.9708` | **`native_fallback`** |
| `n=2` (`M=2..4`) | `112.93 / 112.86` | `109.26 / 109.38` | **`1.0327×`** | **`1.0271`** | **`pass`** |
| `n=3` (`M=2..4`) | `111.98 / 111.99` | `110.36 / 110.45` | **`1.0143×`** | **`1.0120`** | **`pass`** |
| `n=4` (`M=2..4`) | `112.62 / 112.60` | `111.20 / 111.07` | **`1.0133×`** | **`1.0101`** | **`pass`** |
| `n=5` (`M=5..8`) | `116.58 / 116.56` | `110.71 / 110.71` | **`1.0529×`** | **`1.0524`** | **`pass`** |
| `n=8` (`M=5..8`) | `116.87 / 116.84` | `111.15 / 111.13` | **`1.0514×`** | **`1.0512`** | **`pass`** |

- **Critical cross-bucket discovery (`M>8`):** `18/51` shapes (`n=32..256` reusing tensors from `n=1..8`) regressed `<0.98×` (worst: `MUL_MAT(type_a=q8_0,k=2048,n=32)` `10.97 → 25.84 µs`, **`0.427×`**). Intercepting `n=1..8` via an out-of-place shadow copy prevented `llama.cpp`'s `opt_for_reorder()` from reordering the shared `src0` tensor for subsequent `n=32..256` calls. **Future v2 should run directly on `llama.cpp`'s native reorder layout (`0 B` extra VRAM, `0 pack_ms`, zero reorder starvation).**

## 3. Dual Audits & Resolution

- **Carbon Pro R1 (`b3ba091a`):** `FAIL (P0=0, P1=5, P2=6)` — zero math/orientation/rollback P0s.
- **Codex Astra 6.3 `high` R1 (`task-26411`):** `FAIL (P0=0, P1=4, P2=5)` — zero math/orientation/rollback P0s.
- **All P1s resolved in `r2`:** RAII `device_guard` + `safe_sycl_free`, `sycl::exception` guards across `align_src1`/`launch`/`free_scratch`/`invalidate_range`, overflow/zero-length-safe `overlaps()`, write-path invalidations (`set_tensor`, `cpy_tensor`, `clear`, `memset_tensor`), cross-device check, `ggml_sycl_src1_f16_ok`, `ikc_q8p_is_enabled()` fast rollback, `min_m > max_m` guard, non-sticky host OOM, and FWHT claim skip.
- Raw JSON receipt: [`results/ikc-phase4-llamacpp-sycl-adapter-steve-b70s.json`](ikc-phase4-llamacpp-sycl-adapter-steve-b70s.json).
