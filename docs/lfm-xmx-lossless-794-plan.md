# LFM2 / LFM2.5 / LFM3 Non-MoE XMX Prefill & Verify Qualification Blueprint (`#794`)

- **Status:** Post-`arcane-v2.11-universal` qualification & gating blueprint (ready for `steve-b70s` Card 0 silicon execution after Wave 8 closes).
- **Issue:** `#794` — Qualify LFM2/LFM3 non-MoE XMX prefill under Lossless mode and verify.
- **CPU Golden Oracle:** [arcane/tests/test_lfm_xmx_lossless_794_cpu.cpp](../arcane/tests/test_lfm_xmx_lossless_794_cpu.cpp).
- **Static Host Dispatch Audit:** [arcane/tests/test_lfm3_nonmoe_xmx_dispatch_794_cpu.py](../arcane/tests/test_lfm3_nonmoe_xmx_dispatch_794_cpu.py).
- **Pre-B70 Intel Xe-LPG Q8_0 Receipt (Windows 11):** [results/lfm2-794-xelpg-precheck-ai5090.md](../results/lfm2-794-xelpg-precheck-ai5090.md) ([JSON](../results/lfm2-794-xelpg-precheck-ai5090.json)) — strictly scoped to `B70_XE_LPG` (`8086:7D67`, where Xe2 XMX DPAS is compiled out; NOT B70 certification or LFM3 coverage).

---

## 1. Audited Non-MoE Projection & Dispatch Surface

All LFM2, LFM2.5, and LFM3 models execute through `Lfm3Graph` ([arcane/src/models/lfm3_graph.hpp](../arcane/src/models/lfm3_graph.hpp)):

| Projection Group | Source Lines (`lfm3_graph.hpp`) | Weights | Current Wrapper Call |
|---|---|---|---|
| Wrapper | `L1279–1284` | All non-MoE matrices | `Lfm3Graph::launch_gemm(...)` calls `::b70::launch_gemm(..., reuse_p=false, wide_fp32=false, fp16_policy=std::nullopt, kernel_plan::gemv_runtime_plan(), drafter_mode_on())` |
| ShortConv | `L1756–1761` | `wconv_in` (`3E x E`), `wconv_out` (`E x E`) | Unconditional `launch_gemm` (no `quality_mode_` passed) |
| Attention | `L1764–1766`, `L1859–1871` | `wq`, `wk`, `wv`, `w_head_gate`, `wo` | Unconditional `launch_gemm` (HD=64 attention separately enforces `Hd64Route::Exact` in Lossless/verify at `lfm3_attn_hd64.hpp:101`) |
| MoE Router | `L1885–1886` | `w_router` (`n_experts x E`) | Excluded from planar repacking; `prefer_simd_wide` cutoff at `M <= 32` vs XMX small-N at `M >= 33` |
| Dense FFN | `L1919–1932` | `wgate`, `wup` (`FF x E`), `wdown` (`E x FF`) | Fused `launch_gemv_q8p_gate_up_r2` for `M ∈ {1, 2}` on `Q8_0_P`; `launch_gemm` otherwise |
| Output Head | `forward_rows` & `draft_dspark` | `lm_head` (`vocab x E`) | Unconditional `launch_gemm` |

### Core `#794` Gaps Identified
1. **Missing `quality_mode_` / `fp16_policy` gate on `Lfm3Graph::launch_gemm`:**
   - Unlike MoE experts (`q8p_moe_dpas()` and `lfm3_raw_moe_exact_fp32`), `Lfm3Graph::launch_gemm` passes `fp16_policy = std::nullopt`.
   - In `xe2_gemv.hpp` (`L2724–2799`, `L9713–9731`), `fp16_policy = std::nullopt` permits `GGML_IQ3_S` and `GGML_IQ4_XS` to enter **1-part clamped FP16 XMX (`PARTS = 1`)** at `Md >= 64` even in `QualityMode::Lossless`!
   - `Q8_0(_P)`, `Q4_K(_P)`, `Q5_K(_P)`, `Q6_K(_P)`, `F16`, and `BF16` enter **2-part BF16 XMX (`PARTS = 2`, `bf16_split2`)** at `Md >= 8` during `Lossless` prefill (`B70_XMX_PREFILL=1`, the default) — explaining the `Track1a` `shortconv` (`105.8 → 27.6 ms`), `attention` (`7.36 → 4.60 ms`), and `dense_ffn` (`6.40 → 2.18 ms`) delta.
2. **Balanced `M = 8` Speculative Verify Boundary Asymmetry:**
   - `VerifyScope` in `forward_rows` activates `plan.verify = true` (`Md = 1`) only when `outer_verify || (verifying && quality_mode_ == Lossless) || M == 1`.
   - In `Balanced` verify with `M = 8` (`kVerifyChunkMax`), `plan.verify = false` so `Md = 8` flips onto XMX DPAS while `M = 2..7` stay on GEMV (`Md < 8`).
3. **Unused Fast Normed-Input XMX (`Balanced` Opportunity Only):**
   - `launch_gemm_normed_xmx` (`M >= 33, N >= 128`, 1-part FP16 / `reuse_p`) is never called by `lfm3_graph.hpp`; if ever enabled in `Balanced` prefill, it MUST explicitly guard `quality_mode_ != Lossless && !verifying && !verify_mode_on()` because it checks raw `M >= 33` rather than `plan.family_rows(M)`.

---

## 2. Precision Hierarchy & Scaled-Residual FTZ-Safe Contract

| XMX Path | Split Representation | Effective Mantissa | Subnormal FTZ Risk | Lossless Allowed? | Verify (`M=2..8`) Allowed? |
|---|---|---:|---|---|---|
| **1P FP16 (`PARTS=1`)** | `h0 = clamp(x, ±65504)` (`sycl::half`) | `11` bits | High (`|x| < 2^-14`) | **NEVER** (even for `IQ3_S`/`IQ4_XS`) | **NEVER** |
| **2P BF16 (`bf16_split2`)** | `b0 = bf16(x); b1 = bf16(x - b0)` | `~15–16` bits | Low (FP32 exp range) | Only if exact/bounded contract explicitly proven & isolated | **NO** unless `M=1..8` 0-ULP proven |
| **2P Scaled-Residual FP16 (FTZ-safe)** | `h0 = fp16(x); h1 = fp16(2^11 * (x - h0))`, unscale by `2^-11` | `~21–22` bits for `|x| >= 2^-3` (overflow-free for `|x| <= 65504`) | **Reduced by `2^11x`**, NOT eliminated near `|x| ~ 2^-14`: residuals with `|r| < 2^-25` (e.g. `x = 2^-14 + 3*2^-27`, `r*2048 = 3*2^-16 < 2^-14`, `rel = 3/8195 ≈ 3.66e-4`) still FTZ-flush (near min-normal rel err up to `~2^-11 ≈ 4.88e-4`, consistent with abs `2^-25` floor) | Candidate for `Balanced` / high-precision prefill; still differs from FP32 serial by DPAS reduction order and residual FTZ floor | **NO** unless `M=1..8` 0-ULP proven |
| **3P BF16 (`bf16_split3`)** | `b0 + b1 + b2 == x` (exact normal FP32 bit-for-bit within safe finite range `2^-110 <= |x| <= 3.38953139e38` [max finite BF16 `0x7F7F0000`]; above `0x7F7F8000` BF16 RNE rounds to `±Inf` causing `x - b0 = ∓Inf/NaN`, so finite extremes and subnormals route to explicit serial FP32 fallback) | `24` bits (safe normal FP32) | None on safe normal FP32 (`2^-110 <= |x| <= 3.38953139e38`); finite extremes & subnormals handled via serial fallback | Exact safe-normal activation representation; differs from serial GEMV only by K-block reduction order | Keep serial GEMV (`Md = 1`) for 0-ULP verify |
| **Serial / Exact GEMV (`Md = 1`)** | Native FP32 `X` + exact quant unpack | `24` bits | None | **Canonical Lossless reference** | **Canonical `M = 1..8` verify path** |

### Declared Gating Policy to Implement on `steve-b70s` (Post-v2.11)
1. **Pass `quality_mode_` explicitly into `Lfm3Graph::launch_gemm`:**
   - In `QualityMode::Lossless`: pass `fp16_policy = false` unconditionally (sealing the `IQ3_S` / `IQ4_XS` 1P FP16 bypass immediately!).
   - Decide & seal the Lossless non-MoE `B70_XMX_PREFILL` contract on B70 silicon:
     - **Option A (Strict Exact Lossless):** Block XMX prefill in `QualityMode::Lossless` (route to serial/exact GEMV or 3P exact once verified 0-ULP), keeping 2P/1P XMX strictly in `Balanced` / `Speed`.
     - **Option B (Explicitly Qualified 2P/3P Lossless):** Only retain 2P/3P XMX in `Lossless` if full-logit, conv-state, KV-byte, and greedy-ID parity passes across all dense & hybrid layers AND any `B70_XMX_PREFILL=1` override is encoded into `hc_key()` so overridden snapshots never alias default Lossless cache entries.
2. **Unify `VerifyScope` for `M = 1..8`:** Ensure speculative verify (`verifying == true`) uses serial-equivalent GEMV (`Md = 1`) consistently across `M = 1..8` (and preserves `lw.verify_window` shortconv state bit-exactness) so `M = 8` never diverges from `M = 1..7`.
3. **Latched Rollback:** Respect `B70_XMX_PREFILL=0` (already latched in `kernel_plan::gemv_plan()`) with zero per-step `getenv()` calls.

---

## 3. Single-B70 Qualification Steps (for `steve-b70s` Post-v2.11)

On a single pinned Arc Pro B70 (`Card 0`) with **zero code modifications between arms**:
1. **Checkpoints:**
   - Pinned `LFM2.5-24B-A2B-Q8_0.gguf` (hybrid shortconv + GQA + MoE)
   - Representative dense/non-MoE model (`LFM2-2.6B-Q8_0` or `LFM2-VL-1.6B-Q8_0` text-only, plus a `Q4_K` / `Q6_K` dense checkpoint)
2. **Dispatch & State Capture Matrix (`M ∈ {1, 8, 32, 33, 64, 102}`):**
   - Toggles: `B70_XMX_PREFILL` unset (default), `0`, `1` × `Lossless` and `Balanced` × `verifying ∈ {false, true}` × `outer_verify ∈ {false, true}`.
   - Record actual raw full logits (`max_abs`, `rel_l2`, top-1/top-2 margin on near-tie prompts), raw `conv_state` bytes SHA-256, raw KV bytes SHA-256, and selected token IDs!
3. **Cache Isolation Proof:** Cold + warm prefix reuse in same-mode (`restored > 0`) and cross-mode (`Balanced → Lossless`, `B70_XMX_PREFILL=1 → 0`, `restored == 0`).
4. **Performance & Hygiene:** Unprofiled ABBA prefill/decode latency, `.ze_info` resource delta (`0/0/0` added spills/private/thread_buffer), and broad kernel fault delta (`0` new faults).
