# Host-Backed Muse Global KV Layer-Once Staging Screen (#670 Stage 1)

Read-only capacity, scratch-sizing, and PCIe traffic screen for staging host-backed Muse Glimmer 1.5 global KV cache layers once per layer into a single reusable per-card GPU scratch buffer during long-context prefill/decode.

> [!NOTE]
> This is an **analytical screen + Stage 1 CPU-only scratch oracle** (`arcane/include/runtime/host_kv_layer_stage.hpp`). No changes were made to `arcane/src/models/muse_glimmer_graph.hpp` or GPU TUs, and **no speedup over VRAM-resident FP16 KV is claimed**. This design is strictly conditional on host-backed KV already being admitted for contexts that cannot fit all 13 global KV layers in device VRAM.

## 1. Audited Muse Glimmer 1.5 Global KV Geometry

Audited read-only sources in `arcane/src/models/muse_glimmer_graph.hpp`:
- `L337-342` (`validate_config`): 52 transformer layers = **39 SWA** (`swa_window = 2048`, bounded ring independent of `--ctx`) + **13 Global Full-Attention** layers, `n_kv_heads = 2`, `head_dim = 128` (`kv_dim = 256`).
- `L499-504` (`kv_pair_bytes`):
  - **FP16 (`--kv f16`):** `2 * (elems * 2 B)` -> `2 * 256 * 2` = **`1,024 B / token / global layer`** (**`1.00 KiB / tok / layer`**; **`13.00 KiB / tok`** across all 13 global layers).
  - **Q8_0 (`--kv q8_0`):** `2 * (elems + (elems / 32) * 2 B)` -> `2 * (256 + 16)` = **`544 B / token / global layer`** (**`0.53125 KiB / tok / layer`**; **`6.90625 KiB / tok`** across all 13 global layers).
- `L67-75`: Prefill query block width is `kPrefill = 512` (INT8/DPAS on B70) and `kPrefillBf16 = 256` (BF16/Lossless).

## 2. Exact Per-Layer vs All-13-Layer Global KV Footprint (`128K`–`1M`)

### Single Card (`TP=1`, `kv_dim_loc = 256`)

| Context Length (`--ctx`) | FP16 / Global Layer (Reusable Scratch) | FP16 All 13 Global Layers | VRAM Saved (`12/13 = 92.3%`) | Q8_0 / Global Layer (Reusable Scratch) | Q8_0 All 13 Global Layers | Q8_0 VRAM Saved (`92.3%`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **128K** (`131,072`) | **128.00 MiB** | 1,664.00 MiB (1.63 GiB) | 1,536.00 MiB (1.50 GiB) | **68.00 MiB** | 884.00 MiB (0.86 GiB) | 816.00 MiB (0.80 GiB) |
| **256K** (`262,144`) | **256.00 MiB** | 3,328.00 MiB (3.25 GiB) | 3,072.00 MiB (3.00 GiB) | **136.00 MiB** | 1,768.00 MiB (1.73 GiB) | 1,632.00 MiB (1.59 GiB) |
| **512K** (`524,288`) | **512.00 MiB** | 6,656.00 MiB (6.50 GiB) | 6,144.00 MiB (6.00 GiB) | **272.00 MiB** | 3,536.00 MiB (3.45 GiB) | 3,264.00 MiB (3.19 GiB) |
| **1M** (`1,048,576`) | **1,024.00 MiB (1.00 GiB)** | 13,312.00 MiB (13.00 GiB) | 12,288.00 MiB (12.00 GiB) | **544.00 MiB** | 7,072.00 MiB (6.91 GiB) | 6,528.00 MiB (6.38 GiB) |

### Symmetric `TP=2` (`kv_dim_loc = 128`, 1 KV head per card)

Every per-card figure halves cleanly:
- **FP16 per-card scratch:** `64 MiB` @ 128K, `128 MiB` @ 256K, `256 MiB` @ 512K, `512 MiB` @ 1M (saving `768 MiB` to `6.00 GiB` per card).
- **Q8_0 per-card scratch:** `34 MiB` @ 128K, `68 MiB` @ 256K, `136 MiB` @ 512K, `272 MiB` @ 1M (saving `408 MiB` to `3.19 GiB` per card).

Note: The 39 SWA layers remain permanently VRAM-resident (`<= ~100 MiB` FP16 total, independent of `--ctx`) and are never moved to host RAM.

## 3. Repeat PCIe H2D Traffic Across Prefill Query Blocks (Why Layer-Once Staging Matters)

Suppose a prompt suffix of $Q_{\text{new}}$ tokens is processed against an existing host-backed prefix of $P$ tokens in query chunks of size $C \in \{256, 512\}$ ($B = \lceil Q_{\text{new}} / C \rceil$ query blocks):

- **Naive per-query-block host streaming:** Every query block $b \in [0, B)$ re-reads the entire host-backed prefix $P$ over PCIe for each of the 13 global layers, generating **$B \times \text{KV}_{\text{all\_13}}(P)$** PCIe H2D bytes.
- **Layer-once reusable device scratch (`host_kv_layer_stage.hpp`):** Stages each global layer's authoritative host KV **once** into the single reusable GPU scratch buffer (`<= max_scratch_bytes`), then serves all $B$ query blocks directly out of GPU VRAM (**$1 \times \text{KV}_{\text{all\_13}}(P)$** PCIe H2D bytes — an exact **$B\times$ PCIe traffic reduction**!).

### Example: `8K` (`8,192` tok) Follow-Up Prompt Over Host-Backed Prefix ($B = 16$ at `C=512`, $B = 32$ at `C=256`)

| Prefix Length $P$ | Format | Layer-Once H2D (All 13 Layers) | Naive Per-Block H2D (`C=512`, 16x) | Naive Per-Block H2D (`C=256`, 32x) | Layer-Once PCIe Time @ Gen4 x16 (24 GB/s) | Naive `C=512` PCIe Time @ 24 GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **128K** | FP16 | 1.625 GiB | 26.00 GiB | 52.00 GiB | ~73 ms | ~1,163 ms |
| **256K** | FP16 | 3.250 GiB | 52.00 GiB | 104.00 GiB | ~145 ms | ~2,326 ms |
| **512K** | FP16 | 6.500 GiB | 104.00 GiB | 208.00 GiB | ~291 ms | ~4,653 ms |
| **1M** | FP16 | 13.000 GiB | 208.00 GiB | 416.00 GiB | ~582 ms | ~9,306 ms |
| **256K** | Q8_0 | 1.727 GiB | 27.63 GiB | 55.25 GiB | ~77 ms | ~1,236 ms |
| **512K** | Q8_0 | 3.453 GiB | 55.25 GiB | 110.50 GiB | ~154 ms | ~2,472 ms |
| **1M** | Q8_0 | 6.906 GiB | 110.50 GiB | 221.00 GiB | ~309 ms | ~4,944 ms |

For a full cold prefill of length $L$ chunked into $B = L / C$ blocks, causal triangle repeat traffic without layer-once staging scales as $\frac{B}{2}\times$ (e.g. `128x` at 128K with `C=512`, or `~214 GiB` vs `1.625 GiB`).

### Decode Reality Check (`M = 1`, Single Token per Step)

- During `M = 1` decode, each global layer is visited once per token; there are no repeat query blocks within a step, so decode is strictly **PCIe-bandwidth-bound**:
  - 128K FP16 (`1.625 GiB`): **~73 ms/step** @ 24 GB/s (Gen4 x16) / **~36 ms/step** @ 48 GB/s (Gen5 x16).
  - 512K Q8_0 (`3.453 GiB`): **~154 ms/step** @ 24 GB/s / **~77 ms/step** @ 48 GB/s.
  - 1M FP16 (`13.000 GiB`): **~582 ms/step** @ 24 GB/s / **~291 ms/step** @ 48 GB/s (`~1.7–3.4 tok/s` ceiling before compute!).
- **Therefore:** Layer-once staging NEVER beats VRAM-resident FP16 decode; it is strictly a **capacity-admitted fallback** that makes multi-block prefill over host-backed KV `16x–128x` less PCIe-bound than naive per-block host streaming.

## 4. Honest GO / NO-GO Decision

| Criterion | Verdict | Rationale |
| --- | --- | --- |
| Replacing VRAM-resident FP16/Q8_0 KV when it fits | **NO-GO** | Resident VRAM bandwidth (~456 GB/s on B70) beats PCIe Gen4/5 by `10x–20x`. Never claim a speedup over resident KV. |
| Default-ON activation | **NO-GO** | Keep strictly default-OFF (`B70_HOST_KV_LAYER_STAGE=0`) unless host-backed KV is explicitly admitted. |
| Opt-in layer-once staging when host-backed KV is admitted (`#670`) | **CONDITIONAL GO** | Saves **92.3% (`12/13`) of global KV VRAM** (`1.5–12.0 GiB` FP16 / `0.8–6.4 GiB` Q8_0) with one reusable scratch buffer (`68–1,024 MiB`) while cutting multi-block prefill PCIe traffic by `16x–128x` vs per-block streaming. |

### Stage 1 Invariants Enforced in `arcane/include/runtime/host_kv_layer_stage.hpp`
1. **Strictly host-authoritative:** Any KV append, rollback, reset, or epoch bump immediately invalidates any matching/all staged GPU scratch state; stale reads are impossible.
2. **Single reusable per-card scratch (`<= max_scratch_bytes`):** Oversize layers fail closed (`LayerOversize`) before touching fences or DMA.
3. **Explicit producer/consumer fences:** Staging a new/invalidated layer MUST wait on `WaitComputeDoneFn` before overwriting GPU scratch; consuming a newly staged layer MUST wait on `WaitBcsCopyDoneFn` before handing out a pinned RAII `LayerStageLease`.
4. **Same-layer multi-block reuse:** Repeated acquires for the same unmutated `(layer_id, host_kv_handle, kv_epoch, layer_version, token_count, bytes)` hit directly in GPU scratch with **0 extra PCIe H2D copies**.
