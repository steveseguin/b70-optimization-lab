# Issue #586 — Draw-Informed Speculative Candidate Ranking (Stage 1 Oracle & Fixed-Budget Tree Screen)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 host oracle with `-ffp-contract=off -DB70_SHARED_HOST_ONLY`)  
**Scope:** Stage 1 default-OFF CPU oracle directly reusing Arcane's production [`xe2_sampler.hpp`](../arcane/include/kernels/sampling/xe2_sampler.hpp) Philox4x32-10 Gumbel-Max law, exact `1,024`-position bit-for-bit parity check, `100,000`-draw marginal verification, and **fixed real verifier node-budget** (`B = 16, 32, 64` rows) tree screen (zero GPU kernel changes, zero extra VRAM).  
**Oracle header:** [`arcane/include/runtime/draw_informed_spec_ranker.hpp`](../arcane/include/runtime/draw_informed_spec_ranker.hpp) (`B70_DRAW_INFORMED_SPEC_RANK=0` default-OFF; core math reads zero env vars).  
**Test harness:** [`arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp`](../arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp) (`71/71 PASS` under GCC ASan+UBSan, Clang ASan+UBSan with `detect_leaks=1`, and GCC TSan with `setarch -R`).

---

## 1. Exact Production `xe2_sampler.hpp` Parity & Zero-VRAM Invariants

1. **Direct reuse of production [`xe2_sampler.hpp`](../arcane/include/kernels/sampling/xe2_sampler.hpp) (`L67-101`, `L181-183`, `L518-554`):**
   - Uses `b70::sampler::philox4x32_10` keyed strictly on `(seed, uint64_t abs_pos, uint32_t vocab_id)` (NEVER slot ID, branch ID, or traversal order, so canonical `abs_pos` stays invariant across tree traversal/recycling and seeded output is **100% bit-for-bit identical** to `spec=0` target-only decoding).
   - Uses `b70::sampler::uniform_from_bits(r)` (`(2 * (r >> 9) + 1) * 2^-24` in `[2^-24, 1 - 2^-24]`), guaranteeing `0` `+Inf`/`NaN` Gumbel scores at all extreme uint32 bit patterns including `r = 0xFFFFFFFFu` (`u = 16777215/16777216 < 1.0f`) and `r = 0u` (`u = 1/16777216 > 0.0f`).
   - Uses exact IEEE basic-op `det_logf`, `det_expf`, `gumbel_score`, `scored_better`, `sample_cpu_reference`, and `spec_accept_gumbel_tree`.
   - **Zero extra VRAM:** Gumbel variates are regenerated statelessly on demand from `(seed, abs_pos, vocab_id)`.

---

## 2. Exact `1,024`-Position Bit-for-Bit Parity vs `xe2_sampler.hpp` (`seed = 0x12345678`)

| Sampling Config (`pos = 0..1023`, `V = 64`) | Top-1 Ranker vs `sample_cpu_reference` | 16-Node Tree `emitted[0]` vs `spec=0` | Max-Bits `0xFFFFFFFFu` Finite |
| :--- | ---: | ---: | :---: |
| **`T = 0.6` full** | **`1024 / 1024`** | **`1024 / 1024`** | PASS |
| **`T = 0.8`, `top_k = 16`, `top_p = 0.95`** | **`1024 / 1024`** | **`1024 / 1024`** | PASS |
| **`T = 1.0`, `top_p = 0.92`, `min_p = 0.02`** | **`1024 / 1024`** | **`1024 / 1024`** | PASS |

---

## 3. Exact Target Marginal Parity (`100,000` Draws / Config, Noisy Draft $\sigma = 0.90$)

Verified directly through `b70::sampler::sample_cpu_reference` (`V = 16`):

| Config | $\chi^2$ | `df` | $L_1$ Error | Max Abs Error | Draw-Informed Top-4 Hit Rate | Zero-Mass Leak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T = 0.6` full** | `16.97` | `15` | `0.00936` | `0.00245` | `0.798` | `0` |
| **`T = 0.8`, `top_k = 12`, `top_p = 0.95`** | `9.39` | `11` | `0.00897` | `0.00169` | `0.834` | `0` |
| **`T = 1.0`, `top_p = 0.92`** | `8.39` | `13` | `0.00601` | `0.00137` | `0.892` | `0` |

---

## 4. Fixed Real Verifier Node-Budget Tree Screen (`B = 16, 32, 64` Total Verifier Rows)

Every candidate tree is an explicit flat tree of strictly **`n_nodes <= B`** rows (`node 0` = root, `nodes 1..B-1` = draft tokens allocated best-first up to `max_depth = 8`, max `9.0` emitted tokens/call) verified by `b70::sampler::spec_accept_gumbel_tree` (`V = 64`, `5,000` trials, draft noise $\sigma = 0.45$, target `top_p = 0.95`):
- **Chain (`9` rows):** `K = 1` Gumbel-Max chain (depth `8` + root = `9` verifier rows).
- **Raw Fixed-`B` Tree (`B` rows):** Best-first expansion by cumulative draft log-probability `sum log q(v)` up to `B` rows.
- **Draw-Informed Fixed-`B` Tree (`B` rows):** Best-first expansion by shared Philox4x32-10 Gumbel-advantage margin (`s_cand - s_best <= 0`, branching where the shared Gumbel race is close and going deep where top-1 wins decisively) up to `B` rows.

| Temp ($T$) | Verifier Budget (`B` rows) | `K=1` Chain (`9` rows) Toks | Raw Tree (`B` rows) Toks (Hit-0) | Draw-Informed Tree (`B` rows) Toks (Hit-0) | Lift vs Raw Tree (`B` rows) | Lift vs `K=1` Chain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.6` | `16` | `2.792` | `1.855` (`0.577`) | **`3.525`** (`0.747`) | **`1.901×`** | **`1.262×`** |
| `0.6` | `32` | `2.792` | `1.964` (`0.577`) | **`4.229`** (`0.817`) | **`2.153×`** | **`1.515×`** |
| `0.6` | `64` | `2.792` | `2.043` (`0.577`) | **`4.916`** (`0.870`) | **`2.406×`** | **`1.761×`** |
| `0.8` | `16` | `3.225` | `1.557` (`0.411`) | **`4.131`** (`0.839`) | **`2.654×`** | **`1.281×`** |
| `0.8` | `32` | `3.225` | `1.595` (`0.411`) | **`4.969`** (`0.892`) | **`3.116×`** | **`1.540×`** |
| `0.8` | `64` | `3.225` | `1.624` (`0.411`) | **`5.742`** (`0.932`) | **`3.535×`** | **`1.780×`** |
| `1.0` | `16` | `3.637` | `1.399` (`0.316`) | **`4.657`** (`0.882`) | **`3.328×`** | **`1.281×`** |
| `1.0` | `32` | `3.637` | `1.421` (`0.316`) | **`5.572`** (`0.927`) | **`3.920×`** | **`1.532×`** |
| `1.0` | `64` | `3.637` | `1.437` (`0.316`) | **`6.378`** (`0.958`) | **`4.437×`** | **`1.754×`** |

---

## 5. Stage 1 Verdict

- **Verdict: STAGE 1 GO for fixed-node-budget (`B = 16..64`) sampled (`T > 0`) speculative trees behind default-OFF `B70_DRAW_INFORMED_SPEC_RANK=0`.**
- Under identical verifier row budgets (`16`, `32`, `64` rows) and **100% bit-for-bit identical `xe2_sampler.hpp` output**, draw-informed Gumbel-advantage tree allocation yields **`1.90×–4.44×`** more emitted tokens per verify call than raw-probability fixed-`B` trees and **`1.26×–1.78×`** more than `K = 1` Gumbel chains, with **0 extra VRAM**.
- **Next (Stage 2 on live B70 hardware):** Wire `draw_informed_spec_ranker.hpp` behind default-OFF `B70_DRAW_INFORMED_SPEC_RANK=1` into the DFlash2/DSpark sampled tree-verify path and measure real end-to-end tok/s across `B = 16, 32` verify budgets (accounting for actual GPU verify latency vs `9`-row chain latency).
