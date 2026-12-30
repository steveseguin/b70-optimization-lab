# Stage 1 Audit: Muse Glimmer 1.5 Drafter-Only W4A8 Integer XMX (`#591`)

- **Date:** 2026-12-30
- **Issue:** `#591` — Audit Arcane's actual Muse Glimmer 1.5 DFlash-2 implementation (`../arcane/src/models/muse_glimmer_dflash.hpp`, `../arcane/src/models/muse_glimmer_graph.hpp`, `../arcane/src/models/muse_glimmer_int8_fast.hpp`, `../arcane/src/models/muse_glimmer_bf16_fast.hpp`, `../arcane/src/models/muse_glimmer_df2_fast.hpp`) to document what activation/weight precision DFlash-2 **already** runs in Lossless, Balanced, and Speed today, quantify any remaining drafter-only W4A8 gap on an unchanged target verifier, and issue an honest Stage 1 verdict.
- **Verdict:** **`ALREADY_COVERED`** for the core Q4_K DFlash-2 trunk & shared LM head (W4A8 `s8 × s8 -> s32` integer XMX DPAS is **already shipped and ON by default** in **Lossless**, **Balanced**, and **Speed** while keeping the target verifier 100% unchanged Lossless!). Residual gaps (drafter-only `p256` decoupling in Lossless/Balanced and the 11 BF16 `conv_proj`/`selector_hidden` matrices) are small (`~0.2–0.4 ms`/draft step) → **`DEFER`** behind higher-ROI work.

---

## 1. Exact Precision Matrix Shipped Today in Arcane

Direct inspection of `sync_assistant_quality()` (`../arcane/src/models/muse_glimmer_graph.hpp` L955–964, L990–993, L1339–1341, L2294–2301, L3309–3314, L3381–3388, L4731–4739) and `Assistant::set_quality()` (`../arcane/src/models/muse_glimmer_dflash.hpp` L1808–1820) shows:

- **`B70_MUSE_INT8_DPAS` (`i8fast::Config int8_`, Wave-1B):** Defaults to **ON (`auto`)**. Uses `PackedUniformQ4KTile16x256` weights (`4-bit` codes `0..15` unpacked as valid `s8` in VNNI layout, zero second weight copy!) × **`s8` quantized activations → `s32` XMX DPAS** (`W4A8` integer XMX!).
- **`B70_MUSE_DF2_FAST_DRAFT` (`df2_fast_draft_`, `env_auto_switch`):** Defaults to **ON (`auto`)**! When the target is in **`QualityMode::Lossless`**, `Assistant::set_quality(..., fast_draft=true)` (`muse_glimmer_dflash.hpp:1810`) **automatically promotes the drafter alone to `QualityMode::Balanced`**, turning ON the full W4A8 `i8fast` pipeline for DFlash-2 while keeping **every target verification kernel 100% exact Lossless**!
- **`B70_MUSE_DF2_HEAD_FAST_LL` (`df2_head_fast_ll_`):** Defaults to **`1` (ON)** (`muse_glimmer_graph.hpp:1341`), allowing the drafter's shared LM head (`Q5_K`/`Q8_0_P`/`IQ4_XS`) to run `kq_int8` / `kq_head_topk` in Lossless while target verification stays 0-ULP exact.

| DFlash-2 Component | Weight Type (Official GGUF) | **Lossless (Default: `DF2_FAST_DRAFT=auto`)** | **Lossless (`DF2_FAST_DRAFT=0`)** | **Balanced (Default)** | **Speed (Default)** |
| --- | --- | --- | --- | --- | --- |
| **Target Verifier (unchanged)** | Uniform `Q4_K` / `Q5_K` / `Q6_K` | **Exact FP32 / SIMT (0-ULP)** | Exact FP32 / SIMT | `i8fast` W4A8 (`p32`) | `i8fast` W4A8 (`p256`) |
| **Drafter `fc` (`6656 × 33280`)** | Uniform `Q4_K` (VNNI) | **W4A8 INT8 DPAS (`p32`, `M ≥ 2`)** | Exact SIMT `q4k_muse_vnni` | **W4A8 INT8 DPAS (`p32`)** | **W4A8 INT8 DPAS (`p256`)** |
| **Drafter `wq/wk/wv` (5 layers, `qkv3_`)** | Uniform `Q4_K` (VNNI) | **Fused W4A8 INT8 DPAS (`p32`) + `Df2ConvQuantKernel`** | Separate exact SIMT | **Fused W4A8 (`p32`)** | **Fused W4A8 (`p256`)** |
| **Drafter `wo` (5 layers)** | Uniform `Q4_K` (VNNI) | **W4A8 INT8 DPAS (`p32`)** | Exact SIMT | **W4A8 (`p32`)** | **W4A8 (`p256`)** |
| **Drafter `ffn_gate/up` (5 layers, fused SiLU)** | Uniform `Q4_K` (VNNI) | **Fused W4A8 INT8 DPAS (`p32`) + `Df2ConvQuantKernel`** | Fused exact SIMT | **Fused W4A8 (`p32`)** | **Fused W4A8 (`p256`)** |
| **Drafter `ffn_down` (5 layers)** | Uniform `Q4_K` (VNNI) | **W4A8 INT8 DPAS (`p32`)** | Exact SIMT | **W4A8 (`p32`)** | **W4A8 (`p256`)** |
| **Drafter `commit_fused` (10× K/V)** | Uniform `Q4_K` (VNNI) | **Batched `4+4+2` W4A8 (`p32`) + `RowNorm→ToRecords`** | Exact SIMT | **Batched W4A8 (`p32`)** | **Batched W4A8 (`p256`)** |
| **Drafter Attention (5 layers)** | FP16 KV ring | **`EsimdDf2Attn` XMX (`attn_xmx_`, 1-card)** | Exact `df2_attn` | **XMX (`attn_xmx_`)** | **XMX (`attn_xmx_`)** |
| **Drafter Shared LM Head (`202048 × 6656`)** | Target `Q5_K` / `Q8_0_P` / `Q4_K` | **`kq_int8` / `kq_head_topk` (`DF2_HEAD_FAST_LL=1`)** | Exact `kq_head` / SIMT | **`kq_int8` / `kq_head_topk`** | **`kq_int8` / `kq_head_topk`** |
| **Drafter `conv_proj` (10× `1664 × 6656`)** | `GGML_BF16` | **BF16 XMX DPAS (`bf16fast`, `PARTS=2`)** | `launch_gemm(BF16)` | **BF16 XMX (`PARTS=2`)** | **BF16 XMX (`PARTS=2`)** |
| **Drafter `selector_hidden` (`256 × 6656`)** | `GGML_BF16` | **BF16 XMX DPAS (`bf16fast`, `PARTS=2`)** | `launch_gemm(BF16)` | **BF16 XMX (`PARTS=2`)** | **BF16 XMX (`PARTS=2`)** |
| **Drafter `selector_pred/succ` (`202048 × 256`)** | `GGML_BF16` | Gather-only (`16` cand/slot; tiny) | Gather-only | Gather-only | Gather-only |

*Key insight:* Because DFlash-2's forward pass always runs `M = n_draft + 1 >= 2` rows (typically `M = 8..16`), it **always** clears `i8fast::kMinRows = 2`! Thus **100% of the uniform Q4_K drafter trunk and commit projections ALREADY execute W4A8 integer XMX DPAS in Lossless, Balanced, and Speed today.**

---

## 2. Quantified Remaining Gaps (What Is NOT W4A8 Today)

Only three narrow residual areas remain outside W4A8 in DFlash-2:

1. **Drafter `p32` vs `p256` Coupling in Lossless & Balanced:**
   - Today `Assistant::set_quality(...)` receives the target's `i8fast::Config int8_`, which maps `Balanced` (and `Lossless` via `df2_fast_draft_`) to `i8fast::Mode::p32` (1 scale per `32` K, `2,368 B` per 8×256 activation record, per-32K debias) and `Speed` to `i8fast::Mode::p256` (1 scale per `256` K, `2,112 B` per record, single convert per 256 K).
   - **Opportunity:** Allowing drafter-only `p256` in Lossless/Balanced (`B70_MUSE_DF2_INT8_MODE=p256`) while keeping target Lossless/Balanced untouched would trim `~11%` activation-record traffic and debias ALU inside the 5-layer drafter — likely **`< 0.1–0.2 ms`/draft step**, with a small risk of slightly lower acceptance rate (needs ABBA measurement).
2. **The 11 `GGML_BF16` Micro-Projections (`conv_proj` × 10 + `selector_hidden` × 1):**
   - Exact weight bytes: `10 × (1664 × 6656 × 2 B) = 221.5 MiB` + `(256 × 6656 × 2 B) = 3.4 MiB` = **`224.9 MiB` BF16** read per draft proposal.
   - Measured Card-0 cost recorded in `../arcane/src/models/muse_glimmer_bf16_fast.hpp` L36–38: `conv_proj` takes **`459–465 µs`** (`483 GB/s`, already saturating B70 HBM/GDDR bandwidth!) and `selector_hidden` takes **`171–183 µs`** (total **`~0.64 ms`/draft step**).
   - Quantizing those 11 BF16 matrices at load time to **W8A8** (`112.5 MiB`) or **W4A8** (`~56.2 MiB`) could save at most **`~0.23–0.35 ms`/draft step** (theoretical upper bound at `483 GB/s`, minus launch/dequant overhead, and requires new load-time quantization + acceptance-rate validation on dynamic conv weights).
3. **Non-Uniform / Non-Q4_K Drafter Checkpoints (`Q2_0` / generic `Q4_K`):**
   - Already handled by `uniform_const_sm_rows` (`B70_MUSE_DFLASH_CONST_SM=1`, Wave-2B) for constant-`(s,m)` Q4_K blocks, leaving only genuinely non-uniform or `Q2_0` experimental drafters outside `i8fast`.

---

## 3. Honest Stage 1 Verdict

- **Verdict:** **`ALREADY_COVERED`** (do **not** build a duplicate W4A8 drafter kernel stack!).
- **Rationale:**
  1. Arcane **already ships** full W4A8 `s8 × s8 -> s32` integer XMX DPAS (`muse_glimmer_int8_fast.hpp`, `muse_glimmer_df2_fast.hpp`, `B70_MUSE_DF2_FAST_DRAFT=auto`, `B70_MUSE_DF2_HEAD_FAST_LL=1`) across **all 5 DFlash-2 Q4_K blocks (`fc`, fused `qkv3`, `wo`, fused `gate+up+SiLU`, `down`, fused 10-matrix K/V commit) and the shared LM head**, active **by default in Lossless, Balanced, and Speed** with 100% unchanged exact target verification.
  2. The only non-W4A8 projections left (`10 × conv_proj + selector_hidden`, already running `bf16fast` at `483 GB/s`, `~0.64 ms` total) and drafter-only `p256` decoupling together represent **`≤ 0.3–0.5 ms`/draft step** — far smaller than target verify cost and **`#589`** multi-GPU exchange savings.
- **Recommendation:** Close/mark core `#591` as **`ALREADY_COVERED`** by Wave-1B/1D/1G/2W (`B70_MUSE_INT8_DPAS` + `B70_MUSE_DF2_FAST_DRAFT` + `B70_MUSE_DF2_HEAD_FAST_LL`), and **`DEFER`** optional drafter-only `p256` decoupling / `conv_proj` W4A8 load-time packing unless a live `B70_PROF=1` trace later shows `df2_conv_proj` exceeding `5%` of end-to-end step time.
