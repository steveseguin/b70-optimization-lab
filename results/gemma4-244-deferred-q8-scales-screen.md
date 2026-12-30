# Stage 1 Audit & Oracle: Gemma-4 Wide Q8 KV Deferred Scale-Plane Residency (`#244`)

- **Date:** 2026-12-30
- **Issue:** `#244` — Audit current `../arcane/src/models/gemma4_graph.hpp` to verify whether VMM paged Q8_0 KV still eagerly allocates FP16 scale planes across all configured wide slots, quantify exact wasted VRAM across Gemma-4-E4B / 26B-A4B / 31B, and deliver a default-OFF deferred scale-page residency oracle (`../arcane/include/runtime/vmm_deferred_scale_policy.hpp`, `../arcane/tests/test_vmm_deferred_scale_244_cpu.cpp`).
- **Audit Finding:** **STILL EAGER ON CURRENT `main`!**

---

## 1. Exact Codebase Audit (`gemma4_graph.hpp`)

Direct inspection of `../arcane/src/models/gemma4_graph.hpp` confirms:

1. `init_vmm_kv()` (L2800–2851) reserves on-demand `VmmKvPool` virtual memory **ONLY** for `lw.k_q8` and `lw.v_q8` (`0 MiB` physical at startup!).
2. Immediately afterward during layer loading (**L912–918**):
   ```cpp
   size_t sc_elems = kv_pos * (kv_dim / 32);
   if (!lw.k_q8) lw.k_q8 = d.alloc_dev<int8_t>(kv_elems);
   lw.k_sc = d.alloc_dev<sycl::half>(sc_elems);
   if (!lw.v_q8) lw.v_q8 = d.alloc_dev<int8_t>(kv_elems);
   lw.v_sc = d.alloc_dev<sycl::half>(sc_elems);
   ```
   `lw.k_sc` and `lw.v_sc` are **unconditionally eagerly allocated via `d.alloc_dev<sycl::half>(sc_elems)` for every `wide_slots × slot_ctx` row**, even when VMM paged KV is active and idle slots hold `0` tokens!

---

## 2. Exact Quantified Eager Scale-Plane VRAM Waste (`slots = 4 / 8 / 16`, `ctx = 32K / 128K`)

From pinned official Hugging Face `config.json` geometries (`google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`); FP16 scale bytes per token per KV-owning layer = `2 (K+V) × (kv_dim / 32) × 2 B = kv_dim / 8 B`:

| Model (Exact KV-Owning Geometry) | Global Scale Bytes/Tok (`#242` SWA ring ON) | Linear All-Owner Scale Bytes/Tok (SWA ring OFF) | `32K` Global Eager (`4 / 8 / 16` slots) | `128K` Global Eager (`4 / 8 / 16` slots) | `128K` All-Owner Eager if SWA ring OFF (`4 / 8 / 16` slots) |
| --- | ---: | ---: | --- | --- | --- |
| **Gemma-4-E4B** (`42L`, `18` shared → `4` global `2×512=1024` + `20` SWA `2×256=512`) | `512 B/tok` | `1,792 B/tok` | `64 / 128 / 256 MiB` | `256 / 512 / 1,024 MiB` (**`1.00 GiB`**) | `0.88 / 1.75 / 3.50 GiB` |
| **Gemma-4-26B-A4B** (`30L`, `0` shared → `5` global `2×512=1024` + `25` SWA `8×256=2048`) | `640 B/tok` | `7,040 B/tok` | `80 / 160 / 320 MiB` | `320 / 640 / 1,280 MiB` (**`1.25 GiB`**) | `3.44 / 6.88 / 13.75 GiB` |
| **Gemma-4-31B** (`60L`, `0` shared → `10` global `4×512=2048` + `50` SWA `16×256=4096`) | `2,560 B/tok` | `28,160 B/tok` | `320 / 640 / 1,280 MiB` | **`1.25 / 2.50 / 5.00 GiB`** | **`13.75 / 27.50 / 55.00 GiB`** |

With deferred per-slot VMM scale commitment (`2 MiB` page granularity):
- **Startup physical scale VRAM:** **`0 MiB`** across all idle wide slots (saving **`1.00–5.00 GiB`** even with `#242` SWA ring active, and **`3.50–55.00 GiB`** without SWA ring!).
- **1 active `4K`-token slot on Gemma-4-31B (`16× 128K` configured):** commits **`40 MiB`** (`2 × 10 × 2 MiB`) instead of **`5.00 GiB`** (**`99.2%` VRAM saved**!).

---

## 3. Deliverable & Verification

- **Policy & Oracle Header (default-OFF):** `../arcane/include/runtime/vmm_deferred_scale_policy.hpp` (`B70_GEMMA4_VMM_DEFERRED_SCALES=0` default-OFF; page-aligned per-slot VA strides, monotonic `SlotToken` ABA guards, RAII `SlotReadLease`, 0-alloc `std::list` quarantine splice for partial-alloc rollback / failed unmap / failed physical free, strict `pending_failed_free_vram_bytes` budget charging).
- **CPU Sanitizer Test:** `../arcane/tests/test_vmm_deferred_scale_244_cpu.cpp` verified under GCC ASan+UBSan, Clang ASan+UBSan (`detect_leaks=1`), and GCC TSan (`setarch -R`), registered in `../.github/workflows/repository-hygiene.yml`.
- **Stage 1 Verdict:** **`STAGE 1 GO`** — Real `1.00–5.00 GiB` (global) / up to `55 GiB` (non-ring) eager VRAM waste confirmed live on `main`; Stage 2 can wire `k_sc`/`v_sc` into a companion `VmmGroup` inside `gemma4_graph.hpp` behind `B70_GEMMA4_VMM_DEFERRED_SCALES=1`.
