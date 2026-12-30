# Stage 1 Audit: Qwen4 Paged KV Wide-Slot Over-Commitment (`#219`)

- **Date:** 2026-12-30
- **Issue:** `#219` — Audit current `../arcane/src/models/qwen4_graph.hpp` VMM paged KV pool setup (`init_vmm_kv`, `ensure_vmm_kv_rank`, `release_slot`) to verify whether `(slot * slot_ctx + end_pos) * row_bytes` still over-commits idle slots when KV row widths disagree or slot stride is not 2 MiB page-aligned, quantify exact waste across `Qwen4-35B-A3B` wide `slots = 4 / 8 / 16 / 32` at `ctx = 32K / 64K / 128K`, and document the minimal fix.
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
4. **Companion Eager Q8 Scales (`alloc_layer_kv`, `L2768–2773`):** Same as `#244`, `lw.k_sc` and `lw.v_sc` are also statically allocated for all `wide_slots × slot_ctx` rows under `--kv q8_0`!

### Exact Triggers That Drop Qwen4 Into `n == 1` Flat Over-Commit Today
- **Trigger A (`!same_width`):** Whenever `tp > 1 && tp_local_mtp`, `layer_kv_heads(l)` (`L2635`) returns `cfg.n_kv_heads` (`2`) for the replicated MTP layer `blk.40` vs `kv_local` (`1` on TP2) for the `10` sharded trunk QSA layers — so **`same_width` is ALWAYS `false` on TP2 Qwen4 with MTP!**
- **Trigger B (`stride % 2 MiB != 0`):** Any `slot_ctx` whose byte stride `slot_ctx * max_row` is not a multiple of `2 MiB` (e.g. non-power-of-two `B70_WIDE_SLOT_CTX`, or `Q8_0` with `row = 512 B` / `256 B` at small `slot_ctx`) drops immediately into `n == 1`!

---

## 2. Exact Over-Commit Waste on `Qwen4-35B-A3B` (`10` Trunk QSA + `1` MTP = `11` Attention Layers)

- **Qwen4-35B-A3B attention KV geometry:** `n_kv_heads = 2`, `head_dim = 256` (`kv_dim = 512`):
  - **FP16 KV (`1× B70`):** `row = 1,024 B/plane` → `2 × 11 × 1,024 = 22.0 KiB/tok` total (`1×` rank: `20.0 KiB/tok` trunk + `2.0 KiB/tok` MTP).
  - **FP16 KV (`TP2` per rank with `tp_local_mtp`, Trigger A ALWAYS active!):** `10` trunk layers × `512 B/plane` + `1` MTP layer × `1,024 B/plane` → `2 × (5,120 + 1,024) = 12.0 KiB/tok/rank` (`24.0 KiB/tok` aggregate across 2 cards).
- **Worst-case over-commit** when `1` short request (`1K` tokens) lands in the highest slot `slot = S - 1` under `n == 1` flat reservation (committing all `S - 1` preceding idle slots `0 .. S-2` permanently until whole-graph `reset()`!):

| `Qwen4-35B-A3B` Config (`1` active `1K`-tok request in slot `S - 1`) | Per-Slot Live Commit (`n == S`, Ideal) | Flat Over-Commit (`n == 1`, `slots = 4`) | Flat Over-Commit (`n == 1`, `slots = 8`) | Flat Over-Commit (`n == 1`, `slots = 16`) | Flat Over-Commit (`n == 1`, `slots = 32`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP2 + MTP (`12 KiB/tok/rank`, `ctx = 32K`)** | `44 MiB/rank` | **`1.13 GiB/rank`** (`26×`) | **`2.63 GiB/rank`** (`61×`) | **`5.63 GiB/rank`** (`131×`) | **`11.63 GiB/rank`** (`270×`!) |
| **TP2 + MTP (`12 KiB/tok/rank`, `ctx = 64K`)** | `44 MiB/rank` | **`2.25 GiB/rank`** (`52×`) | **`5.25 GiB/rank`** (`122×`) | **`11.25 GiB/rank`** (`262×`) | **`23.25 GiB/rank`** (OOM!) |
| **TP2 + MTP (`12 KiB/tok/rank`, `ctx = 128K`)** | `44 MiB/rank` | **`4.50 GiB/rank`** (`105×`) | **`10.50 GiB/rank`** (`244×`) | **`22.50 GiB/rank`** (OOM!) | **`46.50 GiB/rank`** (OOM!) |
| **1× B70 Unaligned Stride (`22 KiB/tok`, `ctx = 128K`)** | `44 MiB` | **`8.25 GiB`** (`192×`) | **`19.25 GiB`** (OOM!) | **`41.25 GiB`** (OOM!) | **`85.25 GiB`** (OOM!) |

---

## 3. Exact Minimal Fix Plan (Stage 2)

1. **Group VMM Pools by `row_bytes` (eliminates Trigger A `!same_width` completely):**
   - Replace single `std::unique_ptr<VmmKvPool> vmm_kv` with `std::map<size_t, VmmGroup>` (identical to `../arcane/src/models/gemma4_graph.hpp` L2800!). On TP2 + MTP, the `10` trunk layers (`row = 512 B`) and `1` MTP layer (`row = 1024 B`) each form their own `same_width == true` per-slot VMM group — restoring independent per-slot `ensure_committed` and `release_slot` on every TP2+MTP run!
2. **Page-Align Per-Slot Virtual Stride (`slot_stride_rows`, eliminates Trigger B completely):**
   - Compute `slot_va_bytes = align_up(slot_ctx * row, page_size)` and expose `slot_stride_rows = slot_va_bytes / row` (exact integer since `page_size = 2 MiB` is divisible by every power-of-two `row ∈ {256, 512, 1024, 2048}`). Pass `slot_stride_rows` instead of `slot_ctx` to wide K/V slot indexing kernels so `vmm_slots_per_buffer == wide_slots` holds unconditionally for every `slot_ctx`!
3. **Optional follow-up (`#244` pattern):** Move `k_sc`/`v_sc` Q8 scale planes into a companion `VmmGroup` for `--kv q8_0`.

- **Stage 1 Verdict:** **`STAGE 1 GO`** — Real `1.13–46.5 GiB/rank` over-commit confirmed live on `main` for every `TP2 + MTP` wide Qwen4 run and any non-2MiB-aligned `slot_ctx`, with a clean ~40-LOC Stage 2 fix (`std::map<size_t, VmmGroup>` + `slot_stride_rows`).
