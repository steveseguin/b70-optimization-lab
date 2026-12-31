<!-- SPDX-License-Identifier: MIT-0 -->
# IKC Operator Blueprint: DeepSeek-V4 Multi-Head Latent Attention (`deepseek_v4_mla_v0`)

Status: Draft v0 (vendor-neutral contract blueprint for external runtime adoption).

## 1. Purpose

Defines the normative mathematical contract, latent-cache layout, matrix-absorption equivalence
requirement, numerical tolerances, and compiler resource invariants for Multi-Head Latent
Attention (MLA) in DeepSeek-V4-family models.

## 2. Weight & Cache Layout Bindings

| Tensor | Logical Shape | Storage / Quantization | Notes |
|---|---|---|---|
| Query down/up (`W_DQ`, `W_UQ`, `W_QR`) | `[r_q, H]`, `[n_h * d_nope, r_q]`, `[n_h * d_rope, r_q]` | `xetile16_v0` (`Q4_K`, `Q6_K`, `MXFP8`) or `ikc:layout/q8_0-planar@1` (`Q8_0`) | LoRA-compressed query path with RMSNorm between `W_DQ` and `W_UQ` |
| KV down (`W_DKV`, `W_KR`) | `[r_kv, H]`, `[d_rope, H]` | `xetile16_v0` or `ikc:layout/q8_0-planar@1` | Shared across all heads |
| KV up (`W_UK`, `W_UV`) | `[n_h * d_nope, r_kv]`, `[n_h * d_v, r_kv]` | `F16` / `BF16` / `Q8_0` / `MXFP8` | Absorbed into `q_nope` and `o_latent` during decode |
| Compressed KV cache (`c_KV`, `k_R`) | `[L, T, r_kv]`, `[L, T, d_rope]` | `F16` / `BF16` / optional `Q8_0` per-token | Single latent vector per token (`r_kv + d_rope`), not per-head |

## 3. Normative Operator Semantics

### 3.1 Materialized Prefill Path
For token hidden state $h_t$:
1. $c_{Q,t} = \text{RMSNorm}(W_{DQ} h_t)$; split up-projection into non-rotary $q^{\text{nope}}_{t,i} \in \mathbb{R}^{d_{\text{nope}}}$ and rotary $q^{\text{rope}}_{t,i} = \text{RoPE}(W_{QR,i} c_{Q,t}) \in \mathbb{R}^{d_{\text{rope}}}$.
2. $c_{KV,t} = \text{RMSNorm}(W_{DKV} h_t)$ and $k^R_t = \text{RoPE}(W_{KR} h_t)$; append $(c_{KV,t}, k^R_t)$ into the latent cache at slot $t$.
3. Materialize $k^{\text{nope}}_{s,i} = W_{UK,i} c_{KV,s}$ and $v_{s,i} = W_{UV,i} c_{KV,s}$ for all attended positions $s \le t$.
4. Compute scaled dot-product attention with scale $\gamma = (d_{\text{nope}} + d_{\text{rope}})^{-1/2}$ (plus YaRN attention-temperature factor when active) and FP32 softmax reduction:
   $$s_{t,s,i} = \gamma \left( \langle q^{\text{nope}}_{t,i}, k^{\text{nope}}_{s,i} \rangle + \langle q^{\text{rope}}_{t,i}, k^R_s \rangle \right)$$
   $$o_{t,i} = \sum_{s \le t} p_{t,s,i}\, v_{s,i}, \quad y_t = W_O\, \text{concat}_i(o_{t,i})$$

### 3.2 Matrix-Absorbed Decode Path (Equivalence Invariant)
To avoid materializing $[T, n_h, d_{\text{nope}}]$ and $[T, n_h, d_v]$ from memory during decode:
1. Absorb $W_{UK,i}^{\top}$ into the query: $\tilde{q}_{t,i} = W_{UK,i}^{\top} q^{\text{nope}}_{t,i} \in \mathbb{R}^{r_{kv}}$.
2. Score directly against cached latent tokens:
   $$s_{t,s,i} = \gamma \left( \langle \tilde{q}_{t,i}, c_{KV,s} \rangle + \langle q^{\text{rope}}_{t,i}, k^R_s \rangle \right)$$
3. Accumulate attention-weighted latent sum $u_{t,i} = \sum_{s \le t} p_{t,s,i}\, c_{KV,s} \in \mathbb{R}^{r_{kv}}$ in FP32.
4. Recover head output via absorbed projection $o_{t,i} = W_{UV,i} u_{t,i}$ and apply $W_O$.
5. **Normative equivalence:** For identical $(c_{KV}, k^R)$ cache entries, the absorbed decode path MUST match the materialized prefill path within `BOUNDED` tolerance across all context lengths and head counts.

### 3.3 Causal Masking, Split-KV & Numerical Safety
- Online softmax (running max $m$ and running denominator $\ell$) and split-KV reduction merges MUST stay in **FP32**.
- Attention scores for masked positions ($s > t$) MUST be set to $-\infty$ (never a small finite negative sentinel that leaks probability mass at long context).

## 4. Numerical Contract & Oracles

| Check | Contract Class | Limit (vs FP64 Reference) | Required Coverage |
|---|---|---|---|
| Absorbed decode vs materialized prefill parity | `BOUNDED` | `max_abs <= 1e-3`, `rel_l2 <= 5e-4` | $T \in \{1, 64, 512, 4096\}$, causal mask active |
| Split-KV ($P \in \{1, 4, 16\}$) reduction invariance | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` | Same cache, varying partition counts |
| Batched decode $M=1..8$ row invariance | `BOUNDED` | `max_abs <= 1e-4` | Identical prefix row across batch sizes |
| Latent cache quantization (`F16` vs `Q8_0`) | `BOUNDED` | Documented per-model perplexity & cosine gate | Explicit opt-in flag; `F16` default oracle |

## 5. Compilation & Resource Invariants

- **Zero register spills:** Offline `ikc scan` (binary metadata or raw compiler build log via `--log`) MUST report `spills == 0` for absorbed MLA decode, split-KV merge, and `W_UK`/`W_UV` projection kernels.
- **No silent fallback:** Switching between materialized prefill and absorbed decode MUST be deterministic from `(M, T)` policy thresholds and recorded in benchmark metadata.
- **Measurement gate:** Decode latency and bandwidth-utilization claims MUST be verified via `ikc plan` + `ikc verify` paired device-timestamp receipts.
