<!-- SPDX-License-Identifier: MIT-0 -->
# IKC Operator Blueprint: MiniCPM-o Vision Encoder & Bicubic Resampler (`minicpmo_vision_bicubic_v0`)

Status: Draft v0 (vendor-neutral contract blueprint for external runtime adoption).

## 1. Purpose

Defines the normative contract for dynamic-resolution vision preprocessing, 2D bicubic
position-embedding interpolation, 2D rotary encoding, cross-attention resampler projection,
and real-time multimodal slice framing used by MiniCPM-o omni models.

## 2. Input & Coordinate Conventions

- **Image normalization:** RGB pixels in $[0, 255]$ scaled to $[0, 1]$, normalized channel-wise in FP32 with configured `(mean, std)` before patchification.
- **Dynamic slicing:** High-resolution frames partition into a grid of $(G_h \times G_w)$ slices plus optional overview thumbnail, each padded or resized to a multiple of `patch_size` (typically `14`).
- **Half-pixel coordinate mapping (align_corners = false):** For source grid size $S$ and target grid size $D$, target index $d \in \{0, \dots, D-1\}$ maps to continuous source coordinate:
  $$u(d) = \frac{(d + 0.5)\, S}{D} - 0.5$$

## 3. Normative Operator Semantics

### 3.1 Separable 2D Bicubic Position-Embedding Interpolation
Given learned 2D position table $P \in \mathbb{R}^{H_0 \times W_0 \times C}$ and target patch grid $(H, W)$:
1. Evaluate Catmull-Rom cubic kernel ($a = -0.75$ matching standard `bicubic` interpolation) along width and height in **FP32**:
   - For $|t| \le 1$: $k(t) = (a + 2)|t|^3 - (a + 3)|t|^2 + 1$
   - For $1 < |t| < 2$: $k(t) = a|t|^3 - 5a|t|^2 + 8a|t| - 4a$
   - Otherwise: $k(t) = 0$
2. Clamp the 4 tap indices $\lfloor u \rfloor - 1, \lfloor u \rfloor, \lfloor u \rfloor + 1, \lfloor u \rfloor + 2$ to $[0, S - 1]$.
3. Normalize tap weights $w_i \leftarrow w_i / \sum_{j=0}^{3} w_j$ in FP32 before accumulation.
4. Horizontal-then-vertical and vertical-then-horizontal separable evaluations MUST agree within `BOUNDED` tolerance.

### 3.2 Patch Embedding, Vision Transformer & Resampler
1. Patch projection (`Conv2D` stride=`patch_size`) + interpolated position embedding added in FP32.
2. Vision attention blocks use FP32 softmax reduction and non-causal full attention within each slice (or packed sequence with explicit per-slice attention mask).
3. Cross-attention resampler compresses variable patch counts into a fixed per-slice query budget (`num_queries`) with 2D sinusoidal or rotary position embeddings; linear projections MAY bind to `xetile16_v0` or `ikc:layout/q8_0-planar@1` quantized layouts (`Q4_K`, `Q6_K`, `Q8_0`, `MXFP8`).

### 3.3 Streaming Omni Frame & Slice Framing Contract
1. Every video/audio turn carries a monotonic `prompt_id` (or session generation token); stale frames or audio chunks belonging to a cancelled turn MUST be dropped before decoder prefill.
2. Slice-embedding cache keys MUST include `(content_digest, slice_grid, patch_size, model_revision)` so identical frames reuse cached embeddings bit-identically without stale aliasing.

## 4. Numerical Contract & Oracles

| Check | Contract Class | Limit (vs FP64 Reference) | Required Coverage |
|---|---|---|---|
| 2D bicubic position interpolation | `BOUNDED` | `max_abs <= 1e-5`, `rel_l2 <= 1e-5` | Non-square target grids (e.g. `14x14 -> 24x32`, `32x18`) |
| Patchify + ViT single-slice vs packed multi-slice | `BOUNDED` | `max_abs <= 1e-3`, `rel_l2 <= 2e-4` | Zero cross-slice attention leakage |
| Resampler output vs FP64 reference | `BOUNDED` | `max_abs <= 2e-3`, `rel_l2 <= 5e-4` | Fixed query count across varying resolutions |
| Cached vs recomputed slice embedding | `EXACT` | `0 ULP` (bit-identical bytes) | Repeated identical frame digest |

## 5. Compilation & Resource Invariants

- **Zero register spills:** Offline `ikc scan` (binary metadata or `--log`) MUST report `spills == 0` for bicubic interpolation, vision attention, and resampler projection kernels.
- **Deterministic host-side preprocessing:** Resize/normalization kernels MUST avoid unseeded rounding or undefined float-to-int overflow.
- **Latency verification:** End-to-end slice-encode and prefill-overlap claims MUST be verified via `ikc plan` + `ikc verify` paired receipts.
