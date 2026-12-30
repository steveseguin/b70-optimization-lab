# Stage 1 Audit & Oracle: Qwen4 Paged KV Wide-Slot Over-Commitment (`#219`)

- **Date:** 2026-12-30
- **Issue:** `#219` — Audit current `../arcane/src/models/qwen4_graph.hpp` VMM paged KV pool setup (`init_vmm_kv`, `ensure_vmm_kv_rank`, `release_slot`), quantify exact page-rounded flat over-commit vs per-slot committed vs live useful bytes across `Qwen4-35B-A3B` wide `slots = 4 / 8 / 16 / 32`, and deliver a default-OFF per-width `VmmGroup` + page-aligned `slot_stride_rows` policy/oracle (`../arcane/include/runtime/qwen4_paged_kv_slot_policy.hpp`, `../arcane/tests/test_qwen4_paged_kv_slot_219_cpu.cpp`).
- **Audit Finding:** **STILL PRESENT ON CURRENT `main` UNDER TWO CONCRETE CONDITIONS!**

---

## 1. Exact Codebase Audit (`qwen4_graph.hpp`)

Direct inspection of `../arcane/src/models/qwen4_graph.hpp` confirms:

1. **Pool Construction (`L2671–2698`):**
   ```cpp
   const size_t stride = qwen4_wide_ctx::extent(1, slot_ctx, max_row);
   const bool same_width = std::all_of(vmm_row_bytes.begin(), vmm_row_bytes.end(),
                                        [max_row](size_t row) { return row == max_row; });
   ...
   if (wide_slots > 1 && same_width && stride % vmm_detail::min_page == 0) {
       rk.vmm_kv = make_pool(wide_slots);
       if (rk.vmm_kv->slot_va_size() == stride) rk.vmm_slots_per_buffer = wide_slots;
       else rk.vmm_kv.reset();
   }
   if (!rk.vmm_kv) rk.vmm_kv = make_pool(1);
   ```
2. **Flat-Reservation Over-Commit on `vmm_slots_per_buffer == 1` (`ensure_vmm_kv_rank`, `L11632–11648`):**
   ```cpp
   const int n = rk.vmm_slots_per_buffer;
   const size_t start = n == 1 ? static_cast<size_t>(slot) * slot_ctx : 0;
   ...
   const size_t needed = (start + end_pos) * row;
   const size_t k_bytes = rk.vmm_kv->ensure_committed(k, needed, true);
   const size_t v_bytes = rk.vmm_kv->ensure_committed(k + n, needed, true);
   ```
3. **Permanent Pinning Until Whole-Graph Reset (`L13148–13155`):**
   ```cpp
   // A flat reservation spans all slots. Its pages stay mapped until whole-graph reset.
   if (!rk.vmm_kv || n == 1) continue;
   ```
4. **Companion Eager Q8 Scales (`alloc_layer_kv`, `L2768–2773`):** Same as `#244`, `lw.k_sc` and `lw.v_sc` are also statically allocated across all `wide_slots × slot_ctx` rows under `--kv q8_0`.

### Exact Triggers That Drop Qwen4 Into `n == 1` Flat Over-Commit Today
- **Trigger A (`!same_width`):** Whenever `tp > 1 && tp_local_mtp`, `layer_kv_heads(l)` (`L2635`) returns `cfg.n_kv_heads` (`2`) for the replicated MTP layer `blk.40` vs `kv_local` (`1` on TP2) for the `10` sharded trunk QSA layers — so **`same_width` is ALWAYS `false` on TP2 Qwen4 with MTP!**
- **Trigger B (`stride % 2 MiB != 0`):** Note that `1× B70` at power-of-two `slot_ctx = 131,072` is **already `2 MiB`-aligned** (`1,024 B × 131,072 = 128 MiB` for FP16; `512 B × 131,072 = 64 MiB` for Q8) — and by default `qwen4_wide_ctx` uses `min(ctx, top_k=2048)` unless overridden via **`B70_WIDE_SLOT_CTX`**! Trigger B fires specifically when `B70_WIDE_SLOT_CTX` (or `ctx`) yields an unaligned `slot_ctx` such as **`slot_ctx = 131,071`** (`131,071 × 1,024 B = 134,216,704 B`, not a multiple of `2 MiB`)!

---

## 2. Exact Page-Rounded Over-Commit Waste on `Qwen4-35B-A3B` (`10` Trunk QSA + `1` MTP = `11` Layers)

- **Distinguishing the 3 memory quantities (all exact analytical allocation estimates at `2 MiB` VMM page granularity):**
  1. **Live useful payload bytes** (`1K` active request): `12 MiB/rank` on TP2+MTP (`22 MiB` on `1× B70`) while active, **`0 MiB` after `release_slot()`**.
  2. **Per-slot physically committed bytes** (`n == S` per-width VMM groups): `22` planes × `2 MiB` = **`44 MiB/rank`** mapped & physically committed while active, **`0 MiB` after `release_slot()`**.
  3. **Legacy flat `n == 1` physically committed bytes** when `1` short `1K`-token request lands in the highest slot `slot = S - 1`: commits `align_up((slot * slot_ctx + 1024) * row, 2 MiB)` on all `22` planes and **stays mapped & physically committed even after the request finishes/trims until whole-graph `reset()`!**

| `Qwen4-35B-A3B` Config (`1` active `1K`-tok request in slot `S - 1`) | Live Useful / Per-Slot Commit (Active → Released) | Flat `n == 1` Commit (`slots = 4`) | Flat `n == 1` Commit (`slots = 8`) | Flat `n == 1` Commit (`slots = 16`) | Flat `n == 1` Commit (`slots = 32`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP2 + MTP (`512 B×10 + 1024 B×1`, `slot_ctx = 32,768` via `B70_WIDE_SLOT_CTX`)** | `12 MiB` / `44 MiB` → **`0 MiB`** | **`1,196 MiB`** (`1.16797 GiB`) | **`2,732 MiB`** (`2.66797 GiB`) | **`5,804 MiB`** (`5.66797 GiB`) | **`11,948 MiB`** (`11.66797 GiB`) |
| **TP2 + MTP (`slot_ctx = 65,536` via `B70_WIDE_SLOT_CTX`)** | `12 MiB` / `44 MiB` → **`0 MiB`** | **`2,348 MiB`** (`2.29297 GiB`) | **`5,420 MiB`** (`5.29297 GiB`) | **`11,564 MiB`** (`11.29297 GiB`) | **`23,852 MiB`** (`23.29297 GiB`) |
| **TP2 + MTP (`slot_ctx = 131,072` via `B70_WIDE_SLOT_CTX`)** | `12 MiB` / `44 MiB` → **`0 MiB`** | **`4,652 MiB`** (`4.54297 GiB`) | **`10,796 MiB`** (`10.54297 GiB`) | **`23,084 MiB`** (`22.54297 GiB`) | **`47,660 MiB`** (`46.54297 GiB`) |
| **1× B70 Unaligned `slot_ctx = 131,071` (`1024 B×11`, Trigger B counterfactual)** | `22 MiB` / `44 MiB` → **`0 MiB`** | **`8,492 MiB`** (`8.29297 GiB`) | **`19,756 MiB`** (`19.29297 GiB`) | **`42,284 MiB`** (`41.29297 GiB`) | **`87,340 MiB`** (`85.29297 GiB`) |

---

## 3. Deliverable & Stage 2 Integration Plan

- **Policy & Oracle Header (default-OFF):** `../arcane/include/runtime/qwen4_paged_kv_slot_policy.hpp` (`B70_QWEN4_VMM_PER_WIDTH_GROUPS=0` default-OFF):
  - Groups layers by exact `row_bytes` (`512 B × 10` trunk + `1024 B × 1` MTP on TP2+MTP) and computes page-aligned `slot_stride_rows = align_up(slot_ctx * row_bytes, 2 MiB) / row_bytes` (padding `slot_ctx = 131,071 → 131,072` rows = exact `128 MiB` VA stride).
  - Enforces strict VA `(group_idx, slot, page_idx)` exclusivity, immutable callbacks, private per-transaction 0-alloc quarantine nodes, RAII `SlotReadLease`, monotonic ABA `SlotToken`, and strict `pending_failed_free_vram_bytes` budget charging.
- **CPU Sanitizer Test:** `../arcane/tests/test_qwen4_paged_kv_slot_219_cpu.cpp` verifies exact `1,196 MiB` / `47,660 MiB` / `19,756 MiB` flat over-commit math vs `44 MiB` per-slot commit (`0 MiB` after release), cross-group partial-alloc rollback + VA exclusivity retry-refuse-then-drain-then-succeed, unaligned `slot_ctx = 131,071`, and 4-thread TSan stress; registered in `../.github/workflows/repository-hygiene.yml`.
- **Stage 2 Wiring:** Replace single `vmm_kv` in `qwen4_graph.hpp` with `std::map<size_t, VmmGroup>` + `slot_stride_rows` behind `B70_QWEN4_VMM_PER_WIDTH_GROUPS=1`.
- **Stage 1 Verdict:** **`STAGE 1 GO`**.
