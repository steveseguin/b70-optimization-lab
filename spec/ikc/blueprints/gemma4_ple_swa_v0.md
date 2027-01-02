<!-- SPDX-License-Identifier: MIT-0 -->
# IKC Operator Blueprint: Gemma 4 Per-Layer Embeddings + Sliding-Window Attention (`gemma4_ple_swa_v0`)

Status: Draft v0 (vendor-neutral contract blueprint for external runtime adoption).

## 1. Purpose

Defines the normative mathematical contract, tensor layout bindings, cache invariants,
numerical tolerances, and compiler resource gates for Gemma 4 hybrid decoders combining
Per-Layer Embeddings (PLE), interleaved Sliding-Window Attention (SWA) and Global Attention
layers, Q/K normalization, dual rotary base frequencies, and dense or sparse MoE feed-forward blocks.

## 2. Weight & Cache Layout Bindings

| Tensor Group | Supported Layouts | Quantization Types | Alignment / Notes |
|---|---|---|---|
| Attention (`q`, `k`, `v`, `o`) & FFN/MoE (`gate_up`, `down`) | `xetile16_v0`, `ikc:layout/q8_0-planar@1` | `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`, `MXFP8` | `N % 16 == 0`, `K % 256 == 0` (`xetile16_v0`); `K % 64 == 0` (`q8_0-planar`) |
| Per-Layer Embedding table (`ple_embed_tokens`) | Row-major `[V, L * d_ple]` or `[L, V, d_ple]` | `Q8_0`, `Q4_0`, `F16`, `BF16` | Host-RAM or device LRU row cache indexed by `(token_id, layer_idx)` |
| SWA KV cache (`k_swa`, `v_swa`) | Ring buffer `[L_swa, W, n_kv, d_swa]` | `F16`, `BF16`, `Q8_0` | Fixed capacity `W` tokens per SWA layer (`slot = pos % W`) |
| Global KV cache (`k_full`, `v_full`) | Contiguous / paged `[L_full, T, n_kv, d_full]` | `F16`, `BF16`, `Q8_0` | Distinct head dimension `d_full` (e.g. `512`) vs `d_swa` (e.g. `256`) |

## 3. Normative Operator Semantics

### 3.1 Per-Layer Embeddings (PLE) & Row-Cache Invariance
For input token ID $u_t$ at layer $\ell \in \{0, \dots, L-1\}$:
1. Fetch per-layer token vector $e_{\ell, t} = \text{PLE}[\ell, u_t] \in \mathbb{R}^{d_{\text{ple}}}$ (scaled by $\sqrt{d_{\text{ple}}}$ when specified by model metadata) and combine with projected hidden state $p_{\ell, t} = \text{RMSNorm}(W_{\text{ple\_proj}, \ell}\, h_{\ell, t})$ in FP32.
2. Apply gated residual update at layer output in FP32:
   $$h_{\ell+1, t} = h_{\ell, t} + W_{\text{ple\_out}, \ell}\!\left(\text{GeLU}(W_{\text{ple\_gate}, \ell}\, h_{\ell, t}) \odot e_{\ell, t}\right)$$
3. **Cache transparency invariant:** A host-RAM or device LRU cache for PLE rows MUST return **bit-identical** (`0 ULP`) dequantized rows regardless of cache capacity, eviction history, or hit/miss status.

### 3.2 Interleaved Sliding-Window & Global Attention
Each layer $\ell$ declares `is_swa` (`true` for sliding window of width $W$, `false` for global full context) and its own rotary base frequency $\theta_{\ell}$ and head dimension $d_{\ell}$:
1. Apply per-head RMSNorm to $q_{\ell, t}$ and $k_{\ell, t}$ in FP32 before applying RoPE with layer frequency $\theta_{\ell}$.
2. For SWA layers, token $t$ attends strictly to positions $s \in [\max(0, t - W + 1), t]$; positions outside the window MUST be masked to $-\infty$ (never a small finite negative sentinel).
3. For global layers, token $t$ attends to all causal positions $s \in [0, t]$; when KV sharing across upper layers is enabled by model config, shared layers MUST reference the exact canonical donor KV tensor without re-quantizing.
4. Attention logit softcapping (when configured with cap $c > 0$): compute $c \cdot \tanh(s / c)$ in **FP32** before online softmax reduction.

### 3.3 SWA Tail Prefix-Cache Checkpoint / Restore
When snapshotting and restoring prefix state at position $T$:
- Global layers snapshot `[0, T)`; SWA layers MAY snapshot only the active tail `[max(0, T - W), T)` (tail-only mode) provided the restored ring indices map identically to live positions `[max(0, T - W), T)`.
- Restoring a prefix checkpoint at $T$ and decoding $k$ continuation tokens MUST match an uninterrupted cold prefill + decode run within `BOUNDED` tolerance (zero ring-index wraparound bugs at $T > W$).

### 3.4 Dense GeGLU & Sparse MoE Feed-Forward
- Dense layers compute $\text{GeLU}_{\text{tanh}}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$ followed by $W_{\text{down}}$ with FP32 accumulation.
- Sparse MoE variants (e.g. 128 routed experts, top-8 + shared dense path) compute router softmax in FP32 with deterministic tie-breaking (lower expert index wins) and preserve $M = 1..8$ per-token invariance.

## 4. Numerical Contract & Oracles

| Check | Contract Class | Limit (vs FP64 Reference) | Required Coverage |
|---|---|---|---|
| Packed weight GEMV (`Q4_K`, `Q6_K`, `Q4_0`, `MXFP8`, `Q8_0`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` | `ikc check-oracle` 1x1 & 2x2 tile bands |
| PLE row lookup (cache hit vs cold miss) | `EXACT` | `0 ULP` (bit-identical bytes) | Random token IDs across cache eviction boundary |
| SWA ring buffer vs dense masked attention ($T > 2W$) | `BOUNDED` | `max_abs <= 1e-3`, `rel_l2 <= 2e-4` | Ring wraparound at $T = W, W+1, 2W+17$ |
| SWA tail prefix restore vs cold prefill | `BOUNDED` | `max_abs <= 2e-3`, `rel_l2 <= 5e-4` | Multi-turn restore across $T > W$ |
| Batched $M=1..8$ row invariance | `BOUNDED` | `max_abs <= 1e-4` between $M=1$ and $M=8$ | Both SWA and global layers + MoE |

## 5. Compilation & Resource Invariants

- **Zero register spills:** Offline `ikc scan` (binary metadata or raw compiler build log via `--log`) MUST report `spills == 0` across PLE fusion, SWA/global attention, and packed GEMV/MoE kernels.
- **No silent precision downgrade:** Default KV cache and softcap/softmax reductions MUST honor declared precision mode (`lossless` vs opt-in `balanced`).
- **Measurement gate:** Warm prefix-cache speedups and decode throughput claims MUST be verified via `ikc plan` + `ikc verify` paired device-timestamp receipts.
