# Muse Glimmer 1.5 Vision Weight Streaming Capacity Screen (#671 Stage 1)

Read-only capacity, ring-sizing, and PCIe transfer screen for streaming Muse Glimmer 1.5 vision encoder/projector weights through a bounded GPU double-buffer scratch ring instead of keeping all vision weights permanently VRAM-resident on rank 0.

> [!NOTE]
> This is an **analytical capacity screen + Stage 1 CPU-only ring oracle** (`arcane/include/runtime/vision_weight_stream_ring.hpp`). No changes were made to `arcane/src/models/muse_glimmer_graph.hpp`, and **no 1x B70 runtime speedup is claimed** — weight streaming trades per-image PCIe H2D bandwidth for rank-0 VRAM capacity.

## 1. Audited Code & Ground-Truth Tensor Inventory

Audited read-only sources:
- `arcane/src/models/muse_glimmer_graph.hpp`:
  - `L337-342` (`validate_config`): 52 text layers = **39 SWA** (`swa_window = 2048`, fixed ring) + **13 Global Full-Attention** layers, `n_kv_heads = 2`, `head_dim = 128` (`kv_dim = 256`).
  - `L1480-1505` (`DevRollback` / `init_df2_shadow`): DFlash-2 shadow head competes for the same rank-0 VRAM pool (`bytes + 64 MiB` spare).
  - `L1715-1735` (`hc_stage_[2]` / `vision_epoch_`): existing `2 x 32 MiB` pinned staging pattern on rank 0.
  - `L2406`, `L2921`, `L3242-3244`: `vision_reserve_ = muse::vision::estimate_vram_bytes(vision_path)` is subtracted directly from rank-0 available VRAM before `--ctx` / KV reservation.
- `arcane/src/models/muse_glimmer_vision_host.hpp` & `arcane/src/models/muse_glimmer_vision.hpp`:
  - `MuseVisionConfig`: `block_count = 50`, `embedding_length = 1536`, `feed_forward_length = 8960`, `head_count = 16` (`head_dim = 96`), `patch_size = 14`, `image_size = 896`, `spatial_merge_size = 2`, `projection_dim = 6656`.
  - `projector_weight_bytes()` sums all 810 GGUF tensors except `v.patch_embd.weight.1` (3.45 MiB, summed into `v.patch_embd.weight` on CPU) and `v.position_embd.weight` (6.00 MiB, kept in host `pos_table`), leaving **808 GPU-resident weight tensors**.
  - Verified directly against staged `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1,664,293,760` B, GGUF v3, 810 tensors, `general.size_label = 1.9B`).

### Tensor Class Breakdown (Exact Element Counts)

| Tensor Class | Count | Shape (GGML) | Elements Total | Notes |
| --- | ---: | --- | ---: | --- |
| ViT `attn_{q,k,v,out}.weight` (50 blocks x 4) | 200 | `[1536, 1536]` | `471,859,200` | `2,359,296` elems/matrix |
| ViT `ffn_up.weight` (50 blocks) | 50 | `[1536, 8960]` | `688,128,000` | `13,762,560` elems/matrix |
| ViT `ffn_down.weight` (50 blocks) | 50 | `[8960, 1536]` | `688,128,000` | `13,762,560` elems/matrix |
| Projector `mm.0.weight` | 1 | `[6144, 4096]` | `25,165,824` | Unpacked `gemm` |
| Projector `mm.1.weight` | 1 | `[4096, 4096]` | `16,777,216` | Unpacked `gemm` |
| Projector `mm.2.weight` (**largest linear**) | 1 | `[4096, 6656]` | `27,262,976` | Unpacked `gemm` |
| Small FP32 tensors (`patch_embd` + `pre/post_ln` + 50x norms/biases) | 505 | 1D / 4D | `2,048,512` | **`8,194,048` B (`7.81 MiB`)** — keep permanently resident |
| **Total GPU-resident weights (`projector_weight_bytes`)** | **808** | — | **`1,919,369,728` total elements** (not resident bytes; see Section 2 for exact byte totals per dtype) | Excludes `patch_embd.weight.1` + `position_embd.weight` |

Additionally, `MuseVisionEncoder` allocates non-weight activation scratch & index metadata:
- Initial activation scratch (`4,096` patches = 896x896 = 1,024 tokens): `4096 * 19,840 * 4` = **`325,058,560` B (`310.00 MiB`)** (grows lazily up to `1,240.00 MiB` at `max_tokens = 4,096` / `16,384` patches).
- Index metadata (`16,384` max patches): **`524,300` B (`0.50 MiB`)**.

## 2. Exact Resident Weight Footprint Across Projector Variants

Note: `MuseProjectorHeader` (`muse_glimmer_vision_host.hpp:121`) currently supports `F32`, `BF16`, `Q8_0` (`34 B / 32 elems`), and `Q4_1` (`20 B / 32 elems`); `F16` is included below for capacity parity (identical `2 B/elem` footprint to `BF16`).

| Projector Variant | ViT 50-Block Linear Bytes | `mm.0/1/2` Linear Bytes | Resident Small FP32 | Total `projector_weight_bytes` | Largest ViT Matrix (`ffn_up`/`down`) | Largest Overall Matrix (`mm.2.weight`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 / F16** (all linear 2 B/elem) | 3,525.00 MiB | 132.00 MiB | 7.81 MiB | **3,664.81 MiB (3.58 GiB)** | 26.25 MiB | **52.00 MiB** |
| **Q8_0 ViT + BF16 `mm.*`** | 1,872.66 MiB | 132.00 MiB | 7.81 MiB | **2,012.47 MiB (1.97 GiB)** | 13.95 MiB | **52.00 MiB** |
| **Q8_0 all-linear** | 1,872.66 MiB | 70.125 MiB | 7.81 MiB | **1,950.60 MiB (1.90 GiB)** | 13.95 MiB | 27.625 MiB |
| **Published INT4 mixed** (measured GGUF: Q4_1 `q/k/o/up`, Q8_0 `v/down`, BF16 `mm.*`) | 1,437.89 MiB | 132.00 MiB | 7.81 MiB | **1,577.71 MiB (1.54 GiB)** | 13.95 MiB | **52.00 MiB** |
| **Pure Q4_1** (theoretical floor) | 1,101.56 MiB | 41.25 MiB | 7.81 MiB | **1,150.63 MiB (1.12 GiB)** | 8.20 MiB | 16.25 MiB |

## 3. Largest Single Linear Matrix vs Bounded 52–64 MiB GPU Double-Buffer Ring

A 2-slot double buffer with total GPU scratch budget `<= 52–64 MiB` provides **`26.00–32.00 MiB` per slot**:

- **All 300 ViT block linear matrices (`50 x 6`) fit unsplit inside `2 x 28 MiB = 56 MiB` (or `2 x 32 MiB = 64 MiB`) across EVERY precision**, including full BF16 (`max = 26.25 MiB <= 32.00 MiB`), Q8_0 (`13.95 MiB`), and published INT4 (`13.95 MiB`).
- **Critical finding on `mm.0/1/2` (BF16):** In BF16 (including the published INT4 mmproj!), `mm.0.weight` is **`48.00 MiB`**, `mm.1.weight` is **`32.00 MiB`**, and **`mm.2.weight` is `52.00 MiB`**. Therefore `mm.0` and `mm.2` **exceed** a single `26–32 MiB` slot in a 64 MiB 2-slot ring!
- **Three clean resolution options (no silent overflow — ring refuses `layer_bytes > slot_bytes` fail-closed):**
  1. **Row-strip tiling `mm.0` & `mm.2` into 2 halves (`N/2` output rows each):** `mm.0` splits into `2 x 24.00 MiB` and `mm.2` splits into `2 x 26.00 MiB`. Every slab is `<= 32.00 MiB`, fits strictly inside a **`2 x 32 MiB = 64 MiB`** (or `2 x 28 MiB = 56 MiB`) double-buffer ring with **zero precision loss** and full overlap between half 0 and half 1.
  2. **All-Q8_0 / Q4_1 `mm.*` projectors:** `mm.2.weight` drops to `27.625 MiB` (Q8_0) or `16.25 MiB` (Q4_1), fitting unsplit inside `2 x 32 MiB = 64 MiB`.
  3. **Unsplit BF16 `mm.2` ring (`2 x 52 MiB = 104 MiB` or `2 x 56 MiB = 112 MiB`):** Still frees `1,466–3,553 MiB` if row-strip tiling is deferred.

## 4. VRAM Freed for Text KV Capacity vs PCIe Gen4/5 Streaming Latency

In Muse Glimmer 1.5 30B (`muse_glimmer_graph.hpp:337-342`), only the **13 global attention layers** scale with `--ctx` (`kv_dim = 2 * 128 = 256`):
- **FP16 KV (`--kv f16`):** `13 * 2 * 256 * 2 B` = **`13,312 B / token` (`13.00 KiB / token`)**.
- **Q8_0 KV (`--kv q8_0`):** `13 * 2 * (256/32) * 34 B` = **`7,072 B / token` (`6.90625 KiB / token`)**.

Assuming a **`64 MiB` (`2 x 32 MiB`) GPU double-buffer ring** + **`7.81 MiB` permanently resident FP32 norms/biases/patch** (`71.81 MiB` total GPU weight footprint, keeping the `310 MiB` initial / `1,240 MiB` peak activation scratch unchanged), the exact integer `floor(freed_bytes / kv_bytes_per_token)` theoretical ceilings (before activation scratch growth and host pinned reserve) are:

| Projector Variant | Streamed Bytes / Image | Rank-0 VRAM Freed | Extra FP16 Text KV Tokens (`floor`) | Extra Q8_0 Text KV Tokens (`floor`) | Unoverlapped PCIe Gen4 x16 (~24 GB/s) | Unoverlapped PCIe Gen5 x16 (~48 GB/s) | Constrained Gen4 x8 (~11 GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 / F16** | 3,657.00 MiB (3.835 GB) | **3,593.00 MiB (3.51 GiB)** | **+283,017** | **+532,739** | ~160 ms | ~80 ms | ~349 ms |
| **Q8_0 ViT + BF16 `mm.*`** | 2,004.66 MiB (2.102 GB) | **1,940.66 MiB (1.90 GiB)** | **+152,864** | **+287,744** | ~88 ms | ~44 ms | ~191 ms |
| **Q8_0 all-linear** | 1,942.78 MiB (2.037 GB) | **1,878.78 MiB (1.83 GiB)** | **+147,990** | **+278,569** | ~85 ms | ~42 ms | ~185 ms |
| **Published INT4 mixed** | 1,569.89 MiB (1.646 GB) | **1,505.89 MiB (1.47 GiB)** | **+118,617** | **+223,280** | ~69 ms | ~34 ms | ~150 ms |
| **Pure Q4_1** | 1,142.81 MiB (1.198 GB) | **1,078.81 MiB (1.05 GiB)** | **+84,977** | **+159,957** | ~50 ms | ~25 ms | ~109 ms |

> [!NOTE]
> The extra KV token counts above (`+118,617` FP16 / `+223,280` Q8_0 for Published INT4 mixed, exact `floor(1,579,040,768 / 13,312)` and `floor(1,579,040,768 / 7,072)`) are **theoretical upper ceilings** from weight-only VRAM reclamation, before the `310 MiB` initial / `1,240 MiB` peak vision activation scratch and the `1.1–3.6 GiB` host pinned RAM reserve.

Latency caveats:
- **Text-only turns pay `0 ms`** (the vision encoder is not invoked; freed VRAM remains permanently available to text KV and DFlash-2 shadow head).
- **Double-buffering overlap:** On large images (`896x896` = 4,096 patches), BCS H2D copy of matrix `i+1` overlaps with GPU compute of matrix `i`, hiding a substantial share of the raw H2D time above. On small images (`224x224` = 256 patches), per-matrix compute is short and streaming becomes PCIe-wire-bound (`exposed overhead ≈ raw H2D`).
- **Packed VNNI layouts:** Quantized `Q4_1` / `Q8_0` matrices must be pre-packed into `PackedQ4_1Tile16x32` / `PackedQ8_0Tile16x32` once at load time into the pinned host slabs (`pack_vnni_tile16` preserves exact byte size `t.nbytes`, zero runtime CPU repacking!).

## 5. Honest GO / NO-GO Decision

| Criterion | Verdict | Rationale |
| --- | --- | --- |
| Throughput / latency speedup on 1x B70 | **NO-GO** | Weight streaming over PCIe cannot beat VRAM-resident ViT weights; never claim a speedup. |
| Default-ON behavior | **NO-GO** | Adds `25–349 ms` raw H2D ceiling per uncached image and requires `1.1–3.6 GiB` pinned host RAM. Keep strictly default-OFF (`B70_VISION_WEIGHT_STREAM_RING=0`). |
| Opt-in rank-0 VRAM capacity unlock (`#671`) | **CONDITIONAL GO** | Frees **`1.47 GiB` (INT4) to `3.51 GiB` (BF16)** of rank-0 VRAM (`+118K` to `+283K` FP16 KV tokens) with `0 ms` penalty on text turns, unlocking higher `--ctx` or DFlash-2 shadow-head headroom on tight 32 GiB B70 configs. |

### Stage 2 Wiring Prerequisites (Before Any `muse_glimmer_graph.hpp` / `muse_glimmer_vision.hpp` Integration)
1. Stage 1 ring oracle (`arcane/include/runtime/vision_weight_stream_ring.hpp`) passes GCC ASan+UBSan, Clang ASan+UBSan, and GCC TSan with strict producer/consumer BCS+compute fences and fail-closed oversize/H2D/free retention.
2. Row-strip tiling of `mm.0` / `mm.2` into `<= 32 MiB` halves (or explicit `112 MiB` ring override for unsplit BF16 `mm.2`).
3. Hardware B70 qualification measuring real 1x B70 pinned BCS overlap vs resident baseline on 256-patch and 4,096-patch images, plus bit-exact output parity (`0` diff vs VRAM-resident encode).
