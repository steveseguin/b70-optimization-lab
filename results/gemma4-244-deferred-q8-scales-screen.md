# Stage 1 Audit & Oracle: Gemma-4 Wide Q8 KV Deferred Scale-Plane Residency (`#244`)

- **Date:** 2026-12-30
- **Issue:** `#244` — Audit current `../arcane/src/models/gemma4_graph.hpp` to verify whether VMM paged Q8_0 KV still eagerly allocates FP16 scale planes across all configured wide slots, quantify exact static allocation estimates across Gemma-4-E4B / 26B-A4B / 31B, compare packed per-slot scale extents against per-plane bundled VMM pages, and deliver a default-OFF deferred scale-page residency oracle (`../arcane/include/runtime/vmm_deferred_scale_policy.hpp`, `../arcane/tests/test_vmm_deferred_scale_244_cpu.cpp`).
- **Audit Finding:** **STILL EAGER ON CURRENT `main`!**

---

## 1. Exact Codebase Audit (`gemma4_graph.hpp`)

Direct inspection of `../arcane/src/models/gemma4_graph.hpp` confirms:

1. `init_vmm_kv()` (L2800–2851) reserves on-demand `VmmKvPool` virtual memory **ONLY** for `lw.k_q8` and `lw.v_q8` (`0 MiB` physical at startup).
2. Immediately afterward during layer loading (**L912–918**):
   ```cpp
   size_t sc_elems = kv_pos * (kv_dim / 32);
   if (!lw.k_q8) lw.k_q8 = d.alloc_dev<int8_t>(kv_elems);
   lw.k_sc = d.alloc_dev<sycl::half>(sc_elems);
   if (!lw.v_q8) lw.v_q8 = d.alloc_dev<int8_t>(kv_elems);
   lw.v_sc = d.alloc_dev<sycl::half>(sc_elems);
   ```
   `lw.k_sc` and `lw.v_sc` are **unconditionally eagerly allocated via `d.alloc_dev<sycl::half>(sc_elems)` for every `wide_slots × slot_ctx` row**, even when VMM paged KV is active and idle slots hold `0` tokens.
3. **SWA Ring Scope:** When `#242` SWA ring is active, sliding-window scale rings are small and fixed-size — **leave SWA scale rings resident** and defer only the long-context global full-attention scale planes!

---

## 2. Eager Allocation Estimates & Packed vs Per-Plane Bundled VMM Comparison

All figures below are **exact analytical allocation estimates** derived from pinned official Hugging Face `config.json` geometries (`google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`; not live B70 RSS measurements). FP16 scale bytes per token per KV-owning layer = `2 (K+V) × (kv_dim / 32) × 2 B = kv_dim / 8 B`:

| Model (Exact KV-Owning Geometry) | Global Scale Bytes/Tok (`#242` SWA ring resident) | Eager Global Est. @ `16× 128K` (`4 / 8 / 16` slots) | Eager All-Owner Est. if SWA ring OFF (`16× 128K`) | 1 Active `4K` Slot: **Packed Extent** (`2 MiB`-aligned) | 1 Active `4K` Slot: **Per-Plane Bundled** (`2×L×2 MiB`) | Full Occupancy (`16/16` Slots @ `128K`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4-E4B** (`42L`, `18` shared → `4` global `kv_dim=1024`) | `512 B/tok` | `256 / 512 / 1,024 MiB` (**`1.00 GiB`**) | `3.50 GiB` | **`2 MiB`** (`1` page) | `16 MiB` (`8` pages; `8×` rounding at `4K`) | `1.00 GiB` (= eager) |
| **Gemma-4-26B-A4B** (`30L`, `0` shared → `5` global `kv_dim=1024`) | `640 B/tok` | `320 / 640 / 1,280 MiB` (**`1.25 GiB`**) | `13.75 GiB` | **`4 MiB`** (`2` pages; `2.5 MiB` raw) | `20 MiB` (`10` pages; `5×` rounding at `4K`) | `1.25 GiB` (= eager) |
| **Gemma-4-31B** (`60L`, `0` shared → `10` global `kv_dim=2048`) | `2,560 B/tok` | **`1.25 / 2.50 / 5.00 GiB`** | **`55.00 GiB`** | **`10 MiB`** (`5` pages) | `40 MiB` (`20` pages; `4×` rounding at `4K`) | `5.00 GiB` (= eager) |

**Key Design Takeaways:**
1. **Idle / Sparse-Slot Allocation Estimate:** Leaving SWA ring scales resident and deferring global scale planes reduces startup idle-slot global scale allocation from an estimated **`1.00–5.00 GiB`** (`16× 128K`) down to **`0 MiB`** (`3.50–55.00 GiB` if SWA ring were off).
2. **Packed Per-Slot Extent vs Per-Plane Bundled VMM:** Because each global scale plane is narrow (`64–128 B/tok`), rounding each `(layer, K/V)` plane independently to `2 MiB` commits `16–40 MiB` for a single `4K` slot, whereas a **packed per-slot extent** (all global layers' K+V scales for a row block sharing one `2 MiB`-aligned VMM pool) commits only **`2 MiB` (E4B) / `4 MiB` (26B) / `10 MiB` (31B)** at `4K` (`4×–8×` tighter short-prompt granularity!). Stage 2 can choose packed per-slot extents if kernel indexing is updated, or per-plane `VmmGroup` for minimal kernel diff.
3. **Full Occupancy:** At `16/16` active slots at full `128K` context, physical scale residency equals eager (`1.00 / 1.25 / 5.00 GiB`) — deferred residency strictly recovers idle, sparse-slot, and short-prompt allocation overhead, not peak 100%-occupancy VRAM.

---

## 3. Deliverable & Memory-Safety Verification

- **Policy & Oracle Header (default-OFF):** `../arcane/include/runtime/vmm_deferred_scale_policy.hpp` (`B70_GEMMA4_VMM_DEFERRED_SCALES=0` default-OFF):
  - Enforces **VA `(slot, page_idx)` exclusivity** (`page_quarantined[page_idx]`): refuses remapping, conflicting reads, or slot reuse on any quarantined `(slot, page_idx)` until `drain_quarantine()` succeeds.
  - Uses **private per-transaction quarantine nodes** (`std::list<QuarantineEntry>`) and working vectors pre-allocated outside `mu_` BEFORE mutating any state or charging budget + immutable `const ScaleVmmCallbacks cb_` — all rollback and quarantine splices after mutation are strictly `0`-alloc `noexcept` with zero shared spare-pool contention and zero swallowed tracking losses.
  - Charges `pending_failed_free_vram_bytes` strictly against `vram_budget_bytes` and fails closed on null callbacks or blank `wait_fence_fn`.
- **CPU Sanitizer Test:** `../arcane/tests/test_vmm_deferred_scale_244_cpu.cpp` verifies default-OFF, E4B/31B packed vs bundled geometry, exact partial-rollback unmap-failure VA exclusivity retry-refuse-then-drain-then-succeed flow (checked in BOTH oracle and fake backend), budget charging, ABA tokens, RAII `SlotReadLease`, and 4-thread TSan stress; registered in `../.github/workflows/repository-hygiene.yml`.
- **Stage 1 Verdict:** **`STAGE 1 GO`** — Confirmed eager global scale allocation on `main` (`1.00–5.00 GiB` estimated idle-slot allocation at `16× 128K` with SWA ring resident); ready for Stage 2 integration behind `B70_GEMMA4_VMM_DEFERRED_SCALES=1`.
