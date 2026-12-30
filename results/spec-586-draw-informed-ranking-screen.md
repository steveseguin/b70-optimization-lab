# Issue #586 — Draw-Informed Speculative Candidate Ranking (Stage 1 Autoregressive Per-Node Oracle & Fixed-Budget Tree Screen)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 host oracle with `-ffp-contract=off -DB70_SHARED_HOST_ONLY`)  
**Scope:** Stage 1 default-OFF CPU oracle directly reusing Arcane's production [`xe2_sampler.hpp`](../arcane/include/kernels/sampling/xe2_sampler.hpp) Philox4x32-10 Gumbel-Max law with **full per-node prefix-dependent autoregressive logits**, strict fail-closed terminal/ragged validation, full multi-step sequence + EOS + rollback bit-exactness checks, `100,000`-draw marginal verification, and **fixed real verifier node-budget** (`B = 16, 32, 64` rows) tree screen (zero GPU kernel changes, zero extra VRAM).  
**Oracle header:** [`arcane/include/runtime/draw_informed_spec_ranker.hpp`](../arcane/include/runtime/draw_informed_spec_ranker.hpp) (`B70_DRAW_INFORMED_SPEC_RANK=0` default-OFF; core math reads zero env vars).  
**Test harness:** [`arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp`](../arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp) (`90/90 PASS` under GCC ASan+UBSan, Clang ASan+UBSan with `detect_leaks=1`, and GCC TSan with `setarch -R`).

> **Important scope note:** All synthetic screen lift ratios below measure **accepted / emitted tokens per verify call** (`tok/call`) on a synthetic prefix-dependent autoregressive model — **NOT** native B70 GPU wall-clock latency or end-to-end `tok/s`. Real GPU verify cost as a function of verifier row budget `B` (`16 / 32 / 64` vs `9`-row chain) MUST be measured in Stage 2 on live B70 hardware.

---

## 1. Exact Production `xe2_sampler.hpp` Parity & Fail-Closed Per-Node Invariants

1. **Direct reuse of production [`xe2_sampler.hpp`](../arcane/include/kernels/sampling/xe2_sampler.hpp) (`L67-101`, `L181-183`, `L518-554`):**
   - Uses `b70::sampler::philox4x32_10` keyed strictly on `(seed, uint64_t abs_pos, uint32_t vocab_id)` (NEVER slot ID, branch ID, or traversal order, so canonical `abs_pos` stays invariant across tree traversal/recycling and seeded output is **100% bit-for-bit identical** to serial `spec=0` target-only decoding).
   - Uses `b70::sampler::uniform_from_bits(r)` (`(2 * (r >> 9) + 1) * 2^-24` in `[2^-24, 1 - 2^-24]`), guaranteeing `0` `+Inf`/`NaN` Gumbel scores at all extreme uint32 bit patterns including `r = 0xFFFFFFFFu` (`u = 16777215/16777216 < 1.0f`) and `r = 0u` (`u = 1/16777216 > 0.0f`).
   - Uses exact IEEE basic-op `det_logf`, `det_expf`, `gumbel_score`, `scored_better`, `sample_cpu_reference`, and `spec_accept_gumbel_tree`.
   - **Zero extra VRAM:** Gumbel variates are regenerated statelessly on demand from `(seed, abs_pos, vocab_id)`.
2. **Full per-node prefix-dependent logits & strict fail-closed verification:**
   - Every tree node `i` carries its own concrete autoregressive prefix (`root_prefix + path_tokens(root -> i)`). Sibling nodes at identical depth receive **distinct** target and draft logits (NEVER shared by depth!).
   - `verify_fixed_budget_tree` validates topological parent/depth invariants and requires complete `V`-element target logit rows for **every** node `i in [0, n_nodes)` including every terminal/leaf/ragged node — failing closed (`std::invalid_argument`) if any row is missing or malformed, **never substituting token `0`**.

---

## 2. Exact `1,024`-Position & Full Multi-Step Sequence + EOS + Rollback Parity (`xe2_sampler.hpp`)

| Verification Suite | Configs / Scope | Exact Bit-for-Bit Match vs Serial `xe2_sampler.hpp` |
| :--- | :--- | ---: |
| **1,024-pos Top-1 & Per-Node Multi-Token Tree** (`seed = 0x12345678`, `T = 0.6 / 0.8+top_k+top_p / 1.0+top_p+min_p`) | `3 × 1,024` positions (`V = 64`) | **`1,024 / 1,024`** all 3 configs |
| **Full Multi-Step Autoregressive Sequence + EOS + Rollback** (`B = 16, 32, 64`; raw + draw-informed; `3` seeds × `3` sampler configs) | `54` full sequences (`54` EOS stops, `54` rollbacks exercised) | **`54 / 54`** exact sequence + EOS parity |
| **Screen Full-Sequence Cross-Check** (`T = 0.6, 0.8, 1.0` × `B = 16, 32, 64`, `120` seqs × `32` toks each) | `9 × 120 = 1,080` sequences (`34,560` emitted tokens) | **`1,080 / 1,080`** exact parity |
| **Extreme `uint32_t` Uniform Bounds (`0u .. 0xFFFFFFFFu`)** | All `8` boundary bit patterns | **`8 / 8`** strictly in `(0, 1)`, finite Gumbel |

---

## 3. Exact Target Marginal Parity (`100,000` Draws / Config, Noisy Draft $\sigma = 0.90$)

Verified directly through `b70::sampler::sample_cpu_reference` (`V = 16`):

| Config | $\chi^2$ | `df` | $L_1$ Error | Max Abs Error | Draw-Informed Top-4 Hit Rate | Zero-Mass Leak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T = 0.6` full** | `12.51` | `15` | `0.00702` | `0.00281` | `0.944` | `0` |
| **`T = 0.8`, `top_k = 12`, `top_p = 0.95`** | `9.84` | `11` | `0.00716` | `0.00164` | `0.942` | `0` |
| **`T = 1.0`, `top_p = 0.92`** | `5.51` | `12` | `0.00501` | `0.00122` | `0.949` | `0` |

---

## 4. Prefix-Dependent Autoregressive Fixed-Budget Tree Screen (`B = 16, 32, 64` Rows — Synthetic Tokens/Call)

Every verify call builds and verifies a real flat tree of strictly **`n_nodes <= B`** rows (`node 0` = root, `nodes 1..B-1` = draft tokens allocated best-first up to `max_depth = 8`, `max_branch = 4`) where EVERY node's draft and target logits depend on that node's full prefix (`V = 64`, `120` sequences × `32` tokens = `3,840` emitted tokens per row, draft noise $\sigma = 0.45$, target `top_p = 0.95`). Metrics below are **accepted/emitted tokens per verify call** (`tok/call`), NOT native GPU wall-clock latency:

| Temp ($T$) | Verifier Budget (`B` rows) | Serial Parity | `K=1` Chain (`9` rows) `tok/call` | Raw Tree (`B` rows) `tok/call` (Hit-0) | Draw-Informed Tree (`B` rows) `tok/call` (Hit-0) | Lift vs Raw Tree (`tok/call`) | Lift vs `K=1` Chain (`tok/call`) |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `0.6` | `16` | `120/120` | `2.870` | `2.186` (`0.698`) | **`3.510`** (`0.795`) | **`1.606×`** | **`1.223×`** |
| `0.6` | `32` | `120/120` | `2.870` | `2.390` (`0.704`) | **`4.063`** (`0.842`) | **`1.701×`** | **`1.416×`** |
| `0.6` | `64` | `120/120` | `2.870` | `2.546` (`0.704`) | **`4.593`** (`0.903`) | **`1.804×`** | **`1.600×`** |
| `0.8` | `16` | `120/120` | `3.254` | `1.719` (`0.508`) | **`4.046`** (`0.843`) | **`2.354×`** | **`1.243×`** |
| `0.8` | `32` | `120/120` | `3.254` | `1.796` (`0.508`) | **`4.683`** (`0.899`) | **`2.607×`** | **`1.439×`** |
| `0.8` | `64` | `120/120` | `3.254` | `1.844` (`0.506`) | **`5.348`** (`0.933`) | **`2.900×`** | **`1.643×`** |
| `1.0` | `16` | `120/120` | `3.494` | `1.488` (`0.379`) | **`4.389`** (`0.877`) | **`2.950×`** | **`1.256×`** |
| `1.0` | `32` | `120/120` | `3.494` | `1.525` (`0.380`) | **`5.134`** (`0.916`) | **`3.366×`** | **`1.469×`** |
| `1.0` | `64` | `120/120` | `3.494` | `1.543` (`0.378`) | **`5.664`** (`0.926`) | **`3.670×`** | **`1.621×`** |

---

## 5. Stage 1 Verdict

- **Verdict: STAGE 1 GO for fixed-node-budget (`B = 16..64`) sampled (`T > 0`) speculative trees behind default-OFF `B70_DRAW_INFORMED_SPEC_RANK=0`.**
- Under full per-node prefix-dependent autoregressive verification, strict fail-closed terminal row checks, and **100% bit-for-bit full-sequence + EOS + rollback equality** against serial `xe2_sampler.hpp`, draw-informed Gumbel-advantage tree allocation yields **`1.61×–3.67×`** more emitted tokens per verify call than raw-probability fixed-`B` trees and **`1.22×–1.64×`** more than `K = 1` Gumbel chains, with **0 extra VRAM**.
- **Next (Stage 2 on live B70 hardware):** Wire `draw_informed_spec_ranker.hpp` behind default-OFF `B70_DRAW_INFORMED_SPEC_RANK=1` into the DFlash2/DSpark sampled tree-verify path and measure real end-to-end GPU wall-clock latency & `tok/s` across `B = 16, 32` verify budgets vs `9`-row chains (since `tok/call` gains must exceed any per-call GPU verify latency increase).
