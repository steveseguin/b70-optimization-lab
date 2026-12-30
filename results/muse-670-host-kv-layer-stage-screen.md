# Host-Backed Muse Global KV Layer-Once Staging Screen (#670 Stage 1)

Read-only architectural, capacity, scratch-sizing, scheduler-prerequisite, and PCIe traffic screen for staging host-backed Muse Glimmer 1.5 global KV cache layers into a single reusable per-card GPU scratch buffer during long-context prefill/decode.

> [!NOTE]
> This is an **analytical screen + Stage 1 CPU-only scratch oracle** (`arcane/include/runtime/host_kv_layer_stage.hpp`). No changes were made to `arcane/src/models/muse_glimmer_graph.hpp` or GPU TUs, and **no speedup over VRAM-resident FP16 KV is claimed**. This design is strictly conditional on host-backed KV already being admitted for contexts that cannot fit all 13 global KV layers in device VRAM **AND** on a prerequisite **layer-major prefill scheduler** (Section 3 below).

## 1. Audited Muse Glimmer 1.5 Geometry & Current Chunk-Major Scheduler

Audited read-only sources in `arcane/src/models/muse_glimmer_graph.hpp`:
- `L337-342` (`validate_config`): 52 transformer layers = **39 SWA** (`swa_window = 2048`, bounded ring independent of `--ctx`) + **13 Global Full-Attention** layers, `n_embd = 6656`, `n_kv_heads = 2`, `head_dim = 128` (`kv_dim = 256`).
- `L499-504` (`kv_pair_bytes`):
  - **FP16 (`--kv f16`):** `2 * (elems * 2 B)` -> `2 * 256 * 2` = **`1,024 B / token / global layer`** (**`1.00 KiB / tok / layer`**; **`13.00 KiB / tok`** across all 13 global layers).
  - **Q8_0 (`--kv q8_0`):** `2 * (elems + (elems / 32) * 2 B)` -> `2 * (256 + 16)` = **`544 B / token / global layer`** (**`0.53125 KiB / tok / layer`**; **`6.90625 KiB / tok`** across all 13 global layers).
- `L67-75`: Prefill query chunk width is `kPrefill = 512` (INT8/DPAS on B70) and `kPrefillBf16 = 256` (BF16/Lossless).
- **`L3502-3520` (`prefill_tokens`) & `L5742-5756` (`forward_chunk`) — CRITICAL ARCHITECTURAL FACT:**
  - `prefill_tokens` loops over chunks of `eff_chunk` (`256` or `512` tokens) and calls `forward_chunk(tokens + off, chunk, is_last)` for each chunk.
  - Inside `forward_chunk`, the engine loops over **all 52 layers** (`for (int il = 0; il < cfg_.n_layers; ++il)`) before returning to the next chunk.
  - **Consequence:** Under the **unchanged chunk-major scheduler**, a single reusable GPU global-KV scratch buffer is overwritten by the very next global layer within the same chunk (`13` distinct global layers per chunk) — achieving **`1×` reuse (ZERO `B×` PCIe H2D reduction)**!

## 2. Exact Per-Layer vs All-13-Layer Global KV Footprint (`128K`–`1M`) & Host RAM Boundary

### Single Card (`TP=1`, `kv_dim_loc = 256`)

| Context Length (`P + Q`) | FP16 / Global Layer (Reusable Scratch) | FP16 All 13 Global Layers (Host KV) | VRAM Saved (`12/13 = 92.3%`) | Q8_0 / Global Layer (Reusable Scratch) | Q8_0 All 13 Global Layers (Host KV) | Q8_0 VRAM Saved (`92.3%`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **128K** (`131,072`) | **128.00 MiB** | 1,664.00 MiB (1.63 GiB) | 1,536.00 MiB (1.50 GiB) | **68.00 MiB** | 884.00 MiB (0.86 GiB) | 816.00 MiB (0.80 GiB) |
| **256K** (`262,144`) | **256.00 MiB** | 3,328.00 MiB (3.25 GiB) | 3,072.00 MiB (3.00 GiB) | **136.00 MiB** | 1,768.00 MiB (1.73 GiB) | 1,632.00 MiB (1.59 GiB) |
| **512K** (`524,288`) | **512.00 MiB** | 6,656.00 MiB (6.50 GiB) | 6,144.00 MiB (6.00 GiB) | **272.00 MiB** | 3,536.00 MiB (3.45 GiB) | 3,264.00 MiB (3.19 GiB) |
| **1M** (`1,048,576`) | **1,024.00 MiB (1.00 GiB)** | 13,312.00 MiB (13.00 GiB) | 12,288.00 MiB (12.00 GiB) | **544.00 MiB** | 7,072.00 MiB (6.91 GiB) | 6,528.00 MiB (6.38 GiB) |

> [!WARNING]
> **15 GiB Host RAM Boundary on the 6-Card Lab Host (`TurinD8`, `6× B70`; distinct from `steve-b70s` which is a 1-card `117 GiB` RAM host):**
> A `1M`-token FP16 host-backed global KV store requires **`13.00 GiB` of pinned host RAM** for the KV buffer alone — BEFORE Linux kernel/driver overhead, Level Zero page tables, runtime allocations, and model loader buffers. On **`TurinD8`** (`15 GiB` host RAM), `1M` FP16 host KV is **OUT OF BUDGET / OOM-RISK** and MUST NOT be allocated or tested there! Even `512K` FP16 (`6.50 GiB`) or `1M` Q8_0 (`6.91 GiB`) consumes nearly half of `TurinD8`'s total host RAM and must be gated against explicit host-RAM admission limits (e.g., `<= 50%` of available host RAM after pinning headroom).

### Symmetric `TP=2` (`kv_dim_loc = 128`, 1 KV head per card)

Every per-card scratch figure halves (`64/128/256/512 MiB` FP16; `34/68/136/272 MiB` Q8_0), while **aggregate host RAM across both ranks remains identical** (`1.63–13.00 GiB` FP16 / `0.86–6.91 GiB` Q8_0). The 39 SWA layers remain permanently VRAM-resident with mirrored ring buffers (`gemma4_swa_kv_ring.hpp:45-53`, `muse_glimmer_graph.hpp:332-333, 2817`: `cap = next_pow2(2048 + 256) = 4096`, physical mirrored rows = `2 * cap = 8192` -> **`312.00 MiB` aggregate FP16 / `156.00 MiB/rank` in TP2**; `165.75 MiB` aggregate Q8_0 / `82.875 MiB/rank`, independent of `--ctx`).

## 3. Real Current Chunk-Major Schedule vs Prerequisite Layer-Major Schedule

Suppose a prompt suffix of $Q$ new tokens is processed against an existing host-backed prefix of $P$ tokens in query chunks of size $C \in \{256, 512\}$ ($B = \lceil Q / C \rceil$ query chunks):

1. **Unchanged current chunk-major scheduler (`prefill_tokens` -> `forward_chunk` across all 52 layers):**
   - Each chunk `b` walks global layers `0 -> 1 -> ... -> 12`, evicting/overwriting the single reusable GPU scratch buffer 13 times per chunk!
   - **Reuse factor = `1×` (NO `B×` reduction).** Total H2D traffic is **$B \times \text{KV}_{\text{all\_13}}(P)$** (plus newly appended suffix KV within each block). For an `8K` suffix, unchanged chunk-major still performs **`16×` (`C=512`) or `32×` (`C=256`)** full H2D copies of every global layer!
2. **Prerequisite layer-major prefill scheduler (Stage 2 rewrite required to unlock `B×` reuse):**
   - Must execute all $B$ query chunks (`Q` tokens total) through layer `il` **before** advancing to layer `il + 1` (at least across global-layer segments, or across a bounded super-batch window `Q_win <= Q`).
   - Only THEN does `host_kv_layer_stage.hpp` stage each global layer's authoritative host KV **once** (`1×` H2D) and serve all $B$ query chunks out of GPU scratch (**$B\times$ H2D reduction**)!

### Example: `8K` (`8,192` tok) Follow-Up Suffix Over Host-Backed Prefix ($B = 16$ @ `C=512`, $B = 32$ @ `C=256`)

| Prefix $P$ | Format | Current Chunk-Major H2D (`C=512`, `16×`, `1×` reuse) | Current Chunk-Major H2D (`C=256`, `32×`, `1×` reuse) | Prerequisite Layer-Major H2D (`1×` per layer, `B×` reuse) | Appended Suffix KV D2H (`8K` tok, all 13 layers) | Layer-Major H2D+D2H @ 24 GB/s | Current Chunk-Major `C=512` @ 24 GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **128K** | FP16 | 26.00 GiB | 52.00 GiB | **1.625 GiB** | +0.102 GiB (`104 MiB`) | ~77 ms | ~1,168 ms |
| **256K** | FP16 | 52.00 GiB | 104.00 GiB | **3.250 GiB** | +0.102 GiB (`104 MiB`) | ~150 ms | ~2,331 ms |
| **512K** | FP16 | 104.00 GiB | 208.00 GiB | **6.500 GiB** | +0.102 GiB (`104 MiB`) | ~295 ms | ~4,658 ms |
| **1M** *(>15 GiB host only!)* | FP16 | 208.00 GiB | 416.00 GiB | **13.000 GiB** | +0.102 GiB (`104 MiB`) | ~586 ms | ~9,311 ms |
| **256K** | Q8_0 | 27.63 GiB | 55.25 GiB | **1.727 GiB** | +0.054 GiB (`55.25 MiB`) | ~80 ms | ~1,238 ms |
| **512K** | Q8_0 | 55.25 GiB | 110.50 GiB | **3.453 GiB** | +0.054 GiB (`55.25 MiB`) | ~157 ms | ~2,474 ms |
| **1M** | Q8_0 | 110.50 GiB | 221.00 GiB | **6.906 GiB** | +0.054 GiB (`55.25 MiB`) | ~311 ms | ~4,946 ms |

## 4. Exact Memory, D2H, SWA, and Cancellation Costs of the Prerequisite Layer-Major Scheduler

Running all $Q$ tokens (or a bounded super-batch window $Q_{\text{win}}$) through layer `il` before advancing to `il + 1` requires holding the full FP32 hidden-state activation tensor `[Q, E]` (`E = 6,656`, `4 B` FP32 -> `26,624 B/tok`) **per rank** across layers, sizing the global KV scratch for **`P + Q`** tokens (not just `P`), writing back the newly generated KV for all `Q` tokens to host RAM (D2H), and preserving SWA ring and cancellation semantics:

| Super-Batch / Suffix Length $Q$ | Chunks (`C=512` / `C=256`) | Layer-Major FP32 Hidden `[Q, 6656]` / Rank | Appended Global KV D2H (FP16, 13 layers) | Appended Global KV D2H (Q8_0, 13 layers) | Extra Scratch Needed for `P + Q` (1 layer, FP16 / Q8_0) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **2K** (`2,048`) | `4` / `8` | **52.00 MiB** (0.051 GiB) | 26.00 MiB | 13.81 MiB | +2.00 MiB / +1.06 MiB |
| **4K** (`4,096`) | `8` / `16` | **104.00 MiB** (0.102 GiB) | 52.00 MiB | 27.62 MiB | +4.00 MiB / +2.13 MiB |
| **8K** (`8,192`) | `16` / `32` | **208.00 MiB** (0.203 GiB) | 104.00 MiB | 55.25 MiB | +8.00 MiB / +4.25 MiB |
| **16K** (`16,384`) | `32` / `64` | **416.00 MiB** (0.406 GiB) | 208.00 MiB | 110.50 MiB | +16.00 MiB / +8.50 MiB |
| **32K** (`32,768`) | `64` / `128` | **832.00 MiB** (0.812 GiB) | 416.00 MiB | 221.00 MiB | +32.00 MiB / +17.00 MiB |
| **128K** (`131,072`) | `256` / `512` | **3,328.00 MiB (3.250 GiB)** | 1,664.00 MiB | 884.00 MiB | +128.00 MiB / +68.00 MiB |

### Additional Layer-Major Engineering Constraints (Must Be Resolved Before Stage 2)
1. **Bounded super-batch window (`Q_win <= 8K`–`16K`):** Materializing full `Q = 128K` hidden state costs **`3.25 GiB` VRAM per rank** — defeating the VRAM savings of host KV staging! A practical Stage 2 layer-major scheduler must cap `Q_win` (e.g., `8K` = `208 MiB`/rank -> `16×`/`32×` reuse, or `16K` = `416 MiB`/rank -> `32×`/`64×` reuse) so hidden activation memory stays bounded well below the saved global KV VRAM.
2. **`P + Q_win` scratch sizing & appended KV D2H:** Each global layer's GPU scratch buffer must hold `P + Q_win` tokens (existing prefix `P` staged H2D + newly appended `Q_win` KV written during the chunks of layer `il`), and the newly appended `Q_win` slice must be copied back to authoritative host RAM (D2H) before the scratch is reused for layer `il + 1`.
3. **SWA mirrored ring persistence & wrap-around corruption risk:** Each of the 39 SWA layers owns a mirrored ring buffer of `cap = next_pow2(2048 + 256) = 4096` logical slots (`2 * cap = 8192` physical rows, storing every position `p` in both `p mod 4096` and `p mod 4096 + 4096` -> `312.00 MiB` aggregate FP16 / `156.00 MiB/rank` in TP2). Under layer-major execution of a super-batch `Q_win`, each SWA layer `il` advances through all `Q_win / C` chunks before layer `il + 1` runs.
4. **Atomic cancellation & SWA rollback semantics (CRITICAL — deferred `pos` commit alone is NOT sufficient!):** Under chunk-major execution, cancelling between chunks leaves all 52 layers aligned at the same committed position `pos`. Under layer-major execution, cancelling at layer `il < 51` leaves layers `0..il` at `pos + Q_win` and layers `il+1..51` at `pos` — AND **simply deferring `pos += Q_win` until layer `51` finishes CANNOT discard SWA side effects** whenever `Q_win` overwrites live ring slots (and especially whenever `Q_win >= cap = 4096`, which wraps mod `4096` and overwrites BOTH source `[0, 4096)` and mirror `[4096, 8192)` physical rows of prior committed history while logical `pos` stays old!). Therefore, Stage 2 MUST implement explicit transactional SWA rollback via either:
   - **(a) Pre-super-batch SWA ring snapshot & dual-half restore:** save the live pre-super-batch SWA window bytes before entering layer `0` and restore BOTH source (`p mod 4096`) and mirror (`p mod 4096 + 4096`) rows on cancellation alongside reverting host KV `token_count` to `pos`; OR
   - **(b) Copy-on-write / double-buffered staged SWA rings (`+312 MiB` aggregate FP16 / `+156 MiB/rank` TP2):** write layer-major SWA updates into staged shadow rings and atomically swap buffer pointers + commit `pos += Q_win` ONLY after layer `51` completes without cancellation.

### Decode Reality Check (`M = 1`, Single Token per Step)

During `M = 1` decode, each global layer is visited once per token (`B = 1`, zero repeat query blocks), so decode is strictly **PCIe-bandwidth-bound**:
- `128K` FP16 (`1.625 GiB`): **~73 ms/step** @ 24 GB/s (Gen4 x16) / **~36 ms/step** @ 48 GB/s (Gen5 x16).
- `512K` Q8_0 (`3.453 GiB`): **~154 ms/step** @ 24 GB/s / **~77 ms/step** @ 48 GB/s.
- `1M` FP16 (`13.000 GiB`, >15 GiB hosts only): **~582 ms/step** @ 24 GB/s / **~291 ms/step** @ 48 GB/s (`~1.7–3.4 tok/s` ceiling before compute).

## 5. Honest GO / NO-GO Decision

| Criterion | Verdict | Rationale |
| --- | --- | --- |
| Replacing VRAM-resident FP16/Q8_0 KV when it fits | **NO-GO** | Resident VRAM bandwidth (~456–597 GB/s on B70) beats PCIe Gen4/5 by `10×–20×`. Never claim a speedup over resident KV. |
| Default-ON activation | **NO-GO** | Keep strictly default-OFF (`B70_HOST_KV_LAYER_STAGE=0`) unless host-backed KV is explicitly admitted. |
| Staging under **unchanged chunk-major `forward_chunk`** | **NO-GO for prefill reuse** | Current `prefill_tokens` (`L3502-3520`) -> `forward_chunk` (`L5742-5756`) overwrites the reusable scratch 13 times per chunk (`1×` reuse, zero `B×` H2D savings). |
| `1M` FP16 host KV on `TurinD8` (`15 GiB` 6-card lab host) | **NO-GO (OOM)** | `13.00 GiB` pinned host KV exceeds safe RAM headroom on `TurinD8` (`15 GiB` host RAM; `steve-b70s` is a separate 1-card `117 GiB` RAM host); cap host KV admission to available RAM. |
| Opt-in layer-once staging **paired with bounded `Q_win` (`8K`–`16K`) layer-major scheduler** (`#670`) | **CONDITIONAL GO** | Saves **92.3% (`12/13`) of global KV VRAM** (`1.5–12.0 GiB` FP16 / `0.8–6.4 GiB` Q8_0) with `208–416 MiB`/rank hidden buffer and `16×–64×` prefill H2D reduction vs chunk-major host streaming, contingent on Stage 2 atomic cancel/restore & host-RAM admission gating. |

### Stage 1 Invariants Enforced in `arcane/include/runtime/host_kv_layer_stage.hpp`
1. **Strictly host-authoritative:** Any KV append, rollback, reset, or epoch bump immediately invalidates any matching/all staged GPU scratch state; stale reads are impossible.
2. **Single reusable per-card scratch (`<= max_scratch_bytes`, sized for `P + Q_win`):** Oversize layers fail closed (`LayerOversize`) before touching fences or DMA.
3. **Explicit producer/consumer fences & partial-BCS quarantine:** Staging a new/invalidated layer waits on `WaitComputeDoneFn` before overwriting GPU scratch; partial BCS transfer failures quarantine scratch until drained; consuming a newly staged layer waits on `WaitBcsCopyDoneFn` before handing out a pinned RAII `LayerStageLease`.
4. **Same-layer multi-block reuse:** Repeated acquires for the same unmutated `(layer_id, host_kv_handle, kv_epoch, layer_version, token_count, bytes)` hit directly in GPU scratch with **0 extra PCIe H2D copies** (exercised once Stage 2 adds the bounded layer-major super-batch scheduler).
