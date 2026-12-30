# Issue #586 — Draw-Informed Speculative Candidate Ranking (Stage 1 Oracle & Screen)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 stdlib CPU oracle)  
**Scope:** Stage 1 default-OFF CPU oracle, 5-tuple counter PRNG, exact target marginal verification, and deterministic multi-step tree-acceptance screen (zero GPU kernel changes, zero extra VRAM).  
**Oracle header:** [`arcane/include/runtime/draw_informed_spec_ranker.hpp`](../arcane/include/runtime/draw_informed_spec_ranker.hpp) (`B70_DRAW_INFORMED_SPEC_RANK=0` default-OFF; core math reads zero env vars).  
**Test harness:** [`arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp`](../arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp) (`65/65 PASS` under GCC ASan+UBSan, Clang ASan+UBSan with `detect_leaks=1`, and GCC TSan with `setarch -R`).

---

## 1. Design & Invariants (Zero Extra VRAM, Strict 5-Tuple Keying)

Inspired by Zero Entropy Speculation (`arXiv:2612.25280`) and DICE (`arXiv:2611.27891v2`) for sampled (`T > 0`) speculative decoding:

1. **Strict 5-tuple stateless counter PRNG (never bare `(slot, token_id)`):**
   Every uniform draw $u \in (0, 1)$ and Gumbel variate $g = -\ln(-\ln(u))$ is computed statelessly by `b70::spec::draw_u64(DrawKey)` keyed on ALL FIVE coordinates:
   `(request_seed, slot_id, abs_position, step_or_branch_id, token_id)`.
   - Verified in `test_5tuple_prng_sensitivity_and_finiteness()`: flipping any single bit of any coordinate independently decorrelates the 64-bit output; `50,000` draws confirm strict open-interval finiteness $u \in (0, 1)$ (53-bit midpoint `(bits + 0.5) * 2^-53`) and exact Gumbel(0, 1) mean ($\approx \gamma = 0.5772$) and variance ($\approx \pi^2/6 = 1.6449$).
   - **Zero extra VRAM:** No per-vocab or per-slot Gumbel tables are stored in KV cache or device RAM; draws are regenerated deterministically on demand from the 5-tuple.
2. **Exact target marginal preservation:**
   Given target distribution $p$ (after temperature $T > 0$, `top_k`, and `top_p`), draft distribution $q$, and shared 5-tuple Gumbel draws $g(v)$:
   - Draft ranks its top-$K$ tree candidates by $s_{\text{draft}}(v) = \log q(v) + g(v)$.
   - Verifier computes exact target winner $x^* = \arg\max_v (\log p(v) + g(v))$; if $x^* \in C_K$, the candidate is accepted; otherwise $x^*$ is emitted as the exact target sample.
   - Because the emitted token is **identically** $x^* = \arg\max_v (\log p(v) + g(v))$, the output marginal is **mathematically exact** $\Pr(\text{emit} = v) = p(v)$ for **any** draft $q$, candidate budget $K \ge 1$, temperature $T > 0$, `top_k`, and `top_p`.

---

## 2. Exact Target Marginal Parity (`100,000` Draws / Config, Deliberately Mismatched Draft $\sigma = 0.90$)

Measured in `test_exact_target_marginal_parity()` (`V = 16`, deliberately noisy draft $\sigma = 0.90$ to stress zero-bias guarantees under severe mismatch):

| Config | Verifier | $\chi^2$ | `df` | $L_1$ Error | Max Abs Error | Acceptance Rate | Zero-Mass Leak |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T = 0.6` full** | Gumbel-Max Coupled (`K = 4`) | `7.80` | `15` | `0.00503` | `0.00112` | `0.924` | `0` |
| | Standard Rejection + Residual (`K = 1`) | `7.52` | `15` | `0.00555` | `<0.002` | `0.543` | `0` |
| **`T = 0.8`, `top_k = 12`, `top_p = 0.95`** | Gumbel-Max Coupled (`K = 4`) | `11.50` | `11` | `0.00810` | `0.00187` | `0.873` | `0` |
| | Standard Rejection + Residual (`K = 1`) | `17.33` | `11` | `0.00946` | `<0.002` | `0.598` | `0` |
| **`T = 1.0`, `top_p = 0.92`** | Gumbel-Max Coupled (`K = 4`) | `6.23` | `12` | `0.00407` | `0.00095` | `0.833` | `0` |
| | Standard Rejection + Residual (`K = 1`) | `11.31` | `12` | `0.00776` | `<0.002` | `0.638` | `0` |

Every configuration sits squarely inside the theoretical $\chi^2(\text{df})$ null distribution ($\chi^2 \approx \text{df}$) with **0** zero-probability filtered tokens ever emitted.

---

## 3. Deterministic Tree-Acceptance Lift Screen (`V = 64`, $\gamma = 8$, `20,000` Trials)

Realistic DFlash2/DSpark draft-target divergence ($\sigma = 0.45$ logit noise; target nucleus `top_p = 0.95`, full-support draft softmax):

| Temp ($T$) | Mean $\text{KL}(p \| q)$ | Width ($K$) | Raw Top-$K$ Hit-0 | Draw-Informed Hit-0 | $\Delta$ Hit-0 | Raw Top-$K$ Toks/Block | Standard $K=1$ Rejection Toks/Block | Draw-Informed Toks/Block | Lift vs Raw Top-$K$ | Lift vs $K=1$ Rejection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.6` | `0.2443` | `1` | `0.3905` | `0.5857` | `+0.1952` | `1.734` | `3.607` | `3.038` | `1.752×` | **`0.842×`** *(do not use at K=1)* |
| `0.6` | `0.2443` | `2` | `0.4363` | `0.8072` | `+0.3710` | `1.998` | `3.607` | `5.441` | `2.723×` | **`1.509×`** |
| `0.6` | `0.2443` | `4` | `0.5294` | `0.9597` | `+0.4304` | `2.708` | `3.607` | `7.917` | `2.923×` | **`2.195×`** |
| `0.6` | `0.2443` | `8` | `0.7262` | `0.9981` | `+0.2719` | `4.128` | `3.607` | `8.890` | `2.154×` | **`2.465×`** |
| `0.8` | `0.1833` | `1` | `0.2319` | `0.6632` | `+0.4313` | `1.330` | `3.970` | `3.332` | `2.506×` | **`0.839×`** *(do not use at K=1)* |
| `0.8` | `0.1833` | `2` | `0.2798` | `0.8619` | `+0.5821` | `1.459` | `3.970` | `5.839` | `4.003×` | **`1.471×`** |
| `0.8` | `0.1833` | `4` | `0.3721` | `0.9721` | `+0.5999` | `1.766` | `3.970` | `8.112` | `4.593×` | **`2.043×`** |
| `0.8` | `0.1833` | `8` | `0.5558` | `0.9986` | `+0.4428` | `2.484` | `3.970` | `8.923` | `3.593×` | **`2.247×`** |
| `1.0` | `0.1425` | `1` | `0.1547` | `0.7192` | `+0.5645` | `1.193` | `4.396` | `3.686` | `3.089×` | **`0.839×`** *(do not use at K=1)* |
| `1.0` | `0.1425` | `2` | `0.1983` | `0.8966` | `+0.6982` | `1.274` | `4.396` | `6.366` | `4.997×` | **`1.448×`** |
| `1.0` | `0.1425` | `4` | `0.2828` | `0.9830` | `+0.7002` | `1.466` | `4.396` | `8.402` | `5.733×` | **`1.911×`** |
| `1.0` | `0.1425` | `8` | `0.4495` | `0.9995` | `+0.5501` | `1.916` | `4.396` | `8.958` | `4.675×` | **`2.038×`** |

*(Maximum possible emitted tokens per block of depth $\gamma = 8$ is $\gamma + 1 = 9.0$.)*

---

## 4. Honest Boundary Finding & Stage 1 Verdict

- **Verdict: STAGE 1 GO for `K >= 2` sampled (`T > 0`) tree speculation (default-OFF `B70_DRAW_INFORMED_SPEC_RANK=0`), DO NOT apply to `K = 1` linear chain speculation.**
- **Key findings:**
  1. **Why `K = 1` stays on standard rejection sampling:** For single-candidate chains (`K = 1`), standard rejection sampling achieves maximal total-variation coupling ($1 - \text{TV}(p, q)$), beating `K = 1` Gumbel-Max by `~16%` (`3.61–4.40` vs `3.04–3.69` tokens/block).
  2. **Why `K >= 2` trees win decisively:** As soon as a DFlash2 / DSpark tree verifies $K = 2\text{–}8$ candidates per step, draw-informed Gumbel-Max ranking reaches **`80.7%–99.95%`** single-step hit rate (`5.44–8.96` out of `9.0` tokens/block) — delivering **`1.45×–2.47×`** more tokens/block than `K = 1` standard rejection and **`2.15×–5.73×`** more than static raw top-$K$ ranking, with **0 extra VRAM** and **exact unbiased target marginals**.
  3. **Next (Stage 2):** Wire `draw_informed_spec_ranker.hpp` behind default-OFF `B70_DRAW_INFORMED_SPEC_RANK=1` into the DFlash2/DSpark sampled tree-draft/verify path on live B70 hardware, measuring real wall-clock tok/s vs tree-verify batch overhead (`K = 2, 4`) at `T = 0.6, 0.8, 1.0`.
