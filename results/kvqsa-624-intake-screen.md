# Stage 1 Intake Screen: Learned Global KVQSA for Muse 1.5 & Inkling-2-Mini (`#624`)

- **Date:** 2026-12-30
- **Issue:** `#624` — Zero-download Stage 1 screen of learned global KV Query-Sparse Attention (KVQSA) for `Muse-Glimmer-1.5-30B` and `Inkling-2-Mini`, grounded in local scout notes (`../suggestions/findings/sources.md` L124) and Arcane's existing KV compression / parking infrastructure (`../arcane/src/models/muse_glimmer_fp4_kv.hpp`, `../arcane/include/runtime/lazy_session_parking.hpp`).
- **Method:** Zero weight downloads, zero remote code execution, exact KV-memory & decode-bandwidth arithmetic vs Arcane's already-shipped paths.
- **Verdict:** **`STAGE 1 DEFER`** — Approximate target attention violates Arcane's `--quality lossless` invariance boundary, requires external learned selector weights with unverified license/HF-card status and high long-context needle-recall regression risk, and overlaps with Arcane's already-shipped training-free **`B70_MUSE_GLOBAL_KV_FP4`** (`~3.56×–3.76×` global KV compression) and **`#635` lazy session parking**.

---

## 1. External Lead Context (`suggestions/findings/sources.md` L124)

- **Muse 1.5:** B-Line v1.5.1 reports `1M` single-slot and `8× 120K` multi-slot Muse runs combining **INT4 KV + learned global KVQSA + a distinct drafter** (`DBlaze-P8` / `P7` comparators; note `sources.md` flags HF model card was not directly readable and no compatibility or weight license approval exists).
- **Inkling-2-Mini:** Native global block-selector sparse attention reported at `256K` context.
- **Key distinction:** Learned KVQSA is **two separable mechanisms**:
  1. **Decode attention bandwidth reduction:** A learned lightweight query/key block-selector scores global KV blocks and attends only to the top-`K` selected blocks (e.g. `4K–16K` out of `256K–1M` tokens), cutting per-token global-layer KV reads by **`16×–64×`** at `256K–1M` context.
  2. **VRAM capacity reduction:** **Learned KVQSA alone does NOT reduce resident KV VRAM** (all global KV blocks must still be stored in VRAM or host RAM to remain selectable!). B-Line's `1M` / `8× 120K` Muse capacity comes primarily from **4-bit global KV quantization** (which Arcane **already ships** in `../arcane/src/models/muse_glimmer_fp4_kv.hpp`!) plus host/tiered KV paging (`#635` / `#670`), NOT from KVQSA selection alone.

---

## 2. Exact KV Footprint & Bandwidth Comparison on Arcane Today

### Muse-Glimmer-1.5-30B (`13` global layers × `1,024 B/tok/layer` FP16 = `13.0 KiB/tok` global; `39` SWA layers = fixed `312 MiB` mirrored ring)

| Context / Multi-Slot Load | FP16 Global KV (Lossless Exact) | Arcane Existing `B70_MUSE_GLOBAL_KV_FP4` (`E2M1`, Training-Free) | Learned Global KVQSA (Storage Alone) | Global KV Read / Decode Token (`FP16` vs `FP4` vs `KVQSA top-8K`) |
| --- | ---: | ---: | ---: | --- |
| **`32K`** (`1` slot) | `0.406 GiB` | `~0.11 GiB` | Unchanged (`0.406` FP16 / `0.11` FP4) | `416 MiB` (`0.9 ms`) / `114 MiB` (`0.25 ms`) / `104 MiB` |
| **`128K`** (`1` slot) | `1.625 GiB` | `~0.44 GiB` | Unchanged (`1.625` FP16 / `0.44` FP4) | `1.63 GiB` (`3.6 ms`) / `456 MiB` (`1.0 ms`) / `104 MiB` (`0.23 ms`) |
| **`256K`** (`1` slot) | `3.250 GiB` | `~0.88 GiB` | Unchanged | `3.25 GiB` (`7.2 ms`) / `912 MiB` (`2.0 ms`) / `104 MiB` (`0.23 ms`) |
| **`1M`** (`1` slot) | `13.000 GiB` | **`~3.55 GiB`** (`3.66×` smaller!) | Unchanged (still needs FP4 or host tier!) | `13.0 GiB` (`28.9 ms`) / `3.55 GiB` (`7.9 ms`) / `104 MiB` (`0.23 ms`) |
| **`8 × 120K`** (`960K` agg) | `12.188 GiB` | **`~3.33 GiB`** (`3.66×` smaller!) | Unchanged (per-slot `120K` read only) | Per-active-slot read is `120K`, not `960K` |

*(Decode read times estimated at `450 GB/s` sustained GDDR6 bandwidth on `1× B70`. On `2× B70` TP2, per-rank storage and read times halve.)*

**Takeaway:**
- Up to **`128K`**, Arcane's already-shipped training-free **`B70_MUSE_GLOBAL_KV_FP4`** already reduces global KV read time to **`~1.0 ms`/token** (`~0.5 ms` on TP2) and VRAM to **`0.44 GiB`**, leaving **`< 0.8 ms`/token** of upside for learned KVQSA!
- Learned KVQSA only delivers meaningful decode wall-clock wins (`> 2–7 ms`/token) at **`256K–1M` active-slot contexts** (where even FP4 global KV reads take `2.0–7.9 ms`/token on `1× B70`).

---

## 3. Quality, Retraining, Calibration, and Lossless Invariance Risks

1. **Strict `--quality lossless` Invariance Boundary:**
   - Learned KVQSA drops non-selected KV blocks from global full-attention layers, **altering target attention probabilities and output tokens**.
   - Therefore, KVQSA can **NEVER** run in `--quality lossless` (nor become a default headline configuration); it is strictly **opt-in approximate target attention** (Balanced/Speed only, behind an explicit default-OFF flag).
2. **External Checkpoint, License, and Calibration/Retraining Risk:**
   - Learned selectors require **model- and checkpoint-specific trained weights** (not transferable across models or checkpoints, and as noted in `../suggestions/findings/sources.md` L124, B-Line's companion model card / weight license has not been audited or approved).
   - Training or calibrating our own selector per model (Muse 1.5 and Inkling-2-Mini) introduces a full ML training/distillation pipeline plus mandatory long-context **needle-in-a-haystack / RULER / multi-turn retrieval** accuracy gates — sparse block dropping is high-risk for exact single-needle recall at `256K–1M`.
3. **Interaction with Speculative Verification (DFlash-2):**
   - Running approximate KVQSA inside the target verifier shifts the verified distribution; while DFlash-2 remains consistent with the approximate verifier, any selector miss on a needle or code symbol degrades both output quality and acceptance stability.

---

## 4. Honest Stage 1 Verdict

- **Verdict:** **`STAGE 1 DEFER`**
- **Rationale:**
  1. For **`≤ 128K`** and **`8× 120K`** multi-slot Muse capacity, Arcane's training-free, zero-license-risk **`B70_MUSE_GLOBAL_KV_FP4`** (`../arcane/src/models/muse_glimmer_fp4_kv.hpp`) + **`#635` lazy session parking** already captures the VRAM win (`3.66×` global KV reduction) and trims `128K` global KV reads to `~1.0 ms` (`~0.5 ms` TP2).
  2. Learned global KVQSA violates `--quality lossless`, carries unverified external checkpoint/license status, and requires long-context needle/RULER quality gates to avoid silent retrieval regressions.
  3. **Re-open trigger:** Revisit `#624` only when (a) **`≥ 256K–1M` single-slot decode speed** becomes an explicit target priority for Muse 1.5 or Inkling-2-Mini, AND (b) an OSI-licensed learned selector checkpoint (or reproducible training-free block-max/QSA-style exact-bound selector) passes a pinned `256K` RULER/needle quality gate behind an opt-in default-OFF flag.
