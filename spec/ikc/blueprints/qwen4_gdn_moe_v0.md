<!-- SPDX-License-Identifier: MIT-0 -->
# IKC Operator Blueprint: Qwen4 Gated DeltaNet + Sparse MoE (`qwen4_gdn_moe_v0`)

Status: Draft v0 (vendor-neutral contract blueprint for external runtime adoption).

## 1. Purpose

Defines the normative mathematical contract, tensor layout bindings, numerical tolerances,
and resource invariants for hybrid linear-recurrent Gated DeltaNet (GDN) layers paired with
sparse routed Mixture-of-Experts (MoE) feed-forward blocks in Qwen4-family decoders.

## 2. Weight Layout Bindings

| Tensor Group | Supported Layouts | Quantization Types | Alignment / Padding |
|---|---|---|---|
| GDN projections (`qkvz`, `ba`, `out`) | `xetile16_v0`, `ikc:layout/q8_0-planar@1` | `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`, `MXFP8` | `N % 16 == 0`, `K % 256 == 0` (`xetile16_v0`); `K % 64 == 0` (`q8_0-planar`) |
| MoE router (`gate`) | Dense FP32 / FP16 | `F32`, `F16` | Row-major `[E, H]` |
| MoE routed & shared experts (`gate_up`, `down`) | `xetile16_v0`, `ikc:layout/q8_0-planar@1` | `Q4_K`, `Q6_K`, `Q4_0`, `MXFP4`, `MXFP8`, `Q8_0` | Expert stride aligned to 64 B; contiguous per-expert packed bands |

## 3. Normative Operator Semantics

### 3.1 Short Causal Depthwise Conv1D (`conv_k = 4`)
For channel $c$ and step $t$ with ring state $h_{c,0..k-2}$:
1. Update the length-$k$ window $[h_{c,0}, \dots, h_{c,k-2}, x_{c,t}]$ in FP32.
2. Compute $y_{c,t} = \text{SiLU}\!\left(\sum_{j=0}^{k-1} w_{c,j}\, u_{c,j} + b_c\right)$ in FP32, then shift the ring state left by one slot.
3. Prefill chunked execution ($T > 1$) MUST match step-by-step recurrent execution ($T = 1$ repeated) within `BOUNDED` tolerance.

### 3.2 Gated DeltaNet Recurrent State Update
Per value head $h$ with key dim $d_k$ and value dim $d_v$, recurrent state $S_h \in \mathbb{R}^{d_v \times d_k}$ MUST be stored and updated in **FP32**:
1. Apply L2 normalization with $\epsilon = 10^{-6}$ to $q_{h,t}$ and $k_{h,t}$ in FP32; scale $q_{h,t} \leftarrow q_{h,t} / \sqrt{d_k}$.
2. Compute scalar decay $g_{h,t} = \exp(-\exp(A_h)\,\text{softplus}(\alpha_{h,t} + \text{dt\_bias}_h))$ and update gate $\beta_{h,t} = \sigma(b_{h,t})$ in FP32.
3. Decay state: $S_h \leftarrow g_{h,t}\, S_h$.
4. Delta correction: $v^{\text{pred}}_{h,t} = S_h k_{h,t}$; $\delta_{h,t} = \beta_{h,t}\,(v_{h,t} - v^{\text{pred}}_{h,t})$; $S_h \leftarrow S_h + \delta_{h,t} k_{h,t}^{\top}$.
5. Output readout: $o_{h,t} = S_h q_{h,t}$, followed by gated RMSNorm $\text{RMSNorm}(o_{h,t}) \odot \text{SiLU}(z_{h,t})$.

### 3.3 Sparse Routed MoE (`top_k` + Optional Shared Expert)
1. Compute router logits $r = W_{\text{gate}} x$ in FP32; apply softmax (or normalized sigmoid per model config) in FP32.
2. Select deterministic top-$k$ expert indices (tie-break: lower expert index wins); normalize selected weights when configured.
3. Dispatch expert `gate_up` -> SwiGLU -> `down` projections reading packed weight layouts directly, accumulating weighted expert outputs in FP32.
4. For grouped/batched tokens ($M > 1$), sorting tokens by expert ID MUST preserve per-token numerical invariance against $M = 1$.

## 4. Numerical Contract & Oracles

| Check | Contract Class | Limit (vs FP64 Reference) | Required Coverage |
|---|---|---|---|
| Packed weight GEMV (`Q4_K`, `Q6_K`, `Q4_0`, `MXFP8`, `Q8_0`) | `BOUNDED` | `max_abs <= 5e-4`, `rel_l2 <= 1e-4` | `ikc check-oracle` 1x1 & 2x2 tile bands |
| GDN single-step vs chunked prefill ($T \in \{1, 16, 64\}$) | `BOUNDED` | `max_abs <= 2e-3`, `rel_l2 <= 5e-4` | State $S_h$ and output $o_t$ |
| MoE batched $M=1..8$ row invariance | `BOUNDED` | `max_abs <= 1e-4` between $M=1$ and $M=8$ | Shared + routed top-$k$ path |
| Long-context state stability ($T \ge 4096$) | `BOUNDED` | Zero NaN/Inf; bounded state norm | No FP16 state downcast permitted |

## 5. Compilation & Resource Invariants

- **Zero register spills:** Offline `ikc scan` (binary metadata or raw compiler build log via `--log`) MUST report `spills == 0` across all GDN recurrence and MoE GEMV/GEMM kernels.
- **No implicit per-thread scratch:** Scratch-memory allocations trigger `warn` and require explicit justification in the preregistered benchmark plan (`ikc plan`).
- **Timing discipline:** Kernel speedups MUST be gated with `ikc plan` + `ikc verify` using device timestamps and ABBA/BAAB paired randomization.
