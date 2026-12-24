# Wave-28D: Codex Astra 6.3 Catch-Up Audit (`3ff20da684..5e59139626`) & Qwen4 P1 Hardening

- **Binary:** `arcane/build/b70_engine` & `~/.local/bin/b70_engine` SHA-256 `5ed2b6f9b7da0f0cc8efa57a7555f6c8370edb81466954e66c677eab5af46994` (`846 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `220 MiB`, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-28C (`f330aaa7...`):** `images=62`, **`kernels=5219 (+0)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Hygiene:** `arcane/include/**` & `model_factories.hpp` untouched, `COLON_PATHS_COUNT=0`, **`TOTAL_NEW_GPU_FAULTS=0`** across every run.

---

## 1. Catch-Up Audit Summary (`3ff20da684..5e59139626`, 31 Files, `-s read-only`)
| Slice | Effort | Scope | P0 | P1 | P2 | Disposition |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **1** | `high` | `deepseek41` / `muse` / `inkling2` (7 files) | `0` | `0` | `3` | Queued for Wave-28E (`deepseek41_q8p_int8_fast.hpp` padding scale zero, `wo_b` `m32_b` gate, `HostCacheKey` clamped width) |
| **2** | `xhigh` | Qwen4 prefill GDN/HC/QSA/fusion (10 files + `qwen4_graph.hpp`) | `0` | **`3`** | `4` | All 3 P1s + P2 #5 fixed in Wave-28D |
| **3** | `xhigh` | Qwen4 MoE/dense/wide (13 files + `qwen4_graph.hpp`) | `0` | **`1`** | `3` | P1 + P2 #3 fixed in Wave-28D |

- **Zero new default `--mode lossless` `0-ULP` leaks** across all 31 files.

## 2. Surgical Fixes Landed (`+99/-81`, 11 `arcane/src/models/qwen4_*.hpp` Files)
- **Author:** Codex Astra 6.3 (`high`, `3m55s`) + **Independent Auditor:** Gemini 4 Carbon Pro (`579b548f`, **`GO`**, `0` P0 / `0` P1 / `3` minor P2 notes).
- **Syntax:** Sequential `qwen4_tu.cpp -fsyntax-only`: `BMG_RC=0` (0 warnings), `XELPG_RC=0` (2 pre-existing warnings in `xe2_ops.hpp`).
1. **P1 (`qwen4_gdn_prefill_fast.hpp`):** Replaced divergent role-branched work-group barriers with one uniform interval loop and converged `es::barrier()` outside role branches.
2. **P1 (`qwen4_qsa_sparse_q8.hpp`):** Masked invalid V rows and scales with `v.valid` before `smax`, rescale, and DPAS reductions (prevents `0 * Inf -> NaN` and future-token scale pollution).
3. **P1 (`qwen4_hc_int8_prefill_fast.hpp`, `qwen4_hc_swap_fast.hpp`, `qwen4_hc_res_fp16.hpp`, `qwen4_prefill_fusion_fast.hpp`, `qwen4_qsa_dense_int8.hpp`):** Added explicit `es::alignment<4>` (scalar) and `es::alignment<8>` (pair / top-6) on sub-16B ESIMD stores.
4. **P1 (`qwen4_wide_verify_fast.hpp`):** Replaced early inactive-thread barrier+return in `SplitK` with one unconditional work-group barrier before returning inactive threads.
5. **P2 (`qwen4_wide_verify_p3.hpp`):** Constructed Q8 scale pointer `d` strictly inside `if constexpr (GU)` to avoid past-the-end pointer formation on BF16 routers.
6. **P2 (`qwen4_graph.hpp`, `qwen4_qsa_sparse_q8.hpp`, `qwen4_qsa_sparse_int8.hpp`):** Enforced `B70_QSA_SPARSE_Q8_FAST=0` across both Q8 sparse fast paths and preserved `B70_XMX_SPARSE_ATTN`/`B70_XMX_PREFILL` precedence for FP16 dispatch.

## 3. Live Card-0 Verification (`level_zero:2`, `TOTAL_NEW_GPU_FAULTS=0`)
| Model | Lossless `0-ULP` (`s0 == df2`) | `Balanced` `P4096` (`qsa=on`) | `Balanced` `P4096` (`B70_QSA_SPARSE_Q8_FAST=0`) | `dec=128` (`on` / `off`) |
| --- | :---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-XeBit4` + `DBlaze-FT` | **`exact=True`** (`128` tok) | **`450.43 ms` (`9,081 tok/s`)** | `726.92 ms` (`5,630 tok/s`, `-38%`) | `218.6` / `219.5 tok/s` |
| `Qwen4-35B-A3B-UD-Q4_K_XL` + `DBlaze-FT` | **`exact=True`** (`128` tok) | **`382.86 ms` (`10,680 tok/s`)** | `799.36 ms` (`5,120 tok/s`, `-52%`) | `186.6` / `190.0 tok/s` |

- **`qwen4-xebit4 1×1 slots=8 balanced kv=q8_0`** (`bench_code_swarm.py`, `prompt=975`, `C=8`, `N=8/8`): **`234.9 out / 281.9 steady / 4,602.3 PF`**, `TTFT p50=1,191 ms`, `err=0`, `faults=0`.
- `B70_QSA_SPARSE_Q8_FAST=0` confirmed live: disabling it drops `XeBit4` `P4096` `1.61×` and `UD-Q4_K_XL` `P4096` `2.09×`.
