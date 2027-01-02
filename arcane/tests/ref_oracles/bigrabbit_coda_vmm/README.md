# BigRabbit (`arXiv:2612.22935v2`) & Coda (`arXiv:2612.22688`) — Pure ISO C99 VMM Pool & Lossless KV Offload Reference Kit

Pure **ISO C99** (MIT-0, zero external dependencies, **zero heap allocations** inside the library) reference oracle and analytical simulator covering two post-Wave-6 Arcane backlog items:

- **`K2b` — `BigRabbit` (`arXiv:2612.22935v2`)**: Zero-copy VMM `KV <-> Expert` pool resizing + 2-parameter right-sized MoE batching policy with closed-form `2×2` online forgetting RLS learner.
- **`K12b` — `Coda` (`arXiv:2612.22688`)**: Lossless sparse-draft / full-verify hierarchical KV offload, segment-aligned to **hybrid 3:1 `GDN` recurrent blocks** (`[GDN, GDN, GDN, FA]`) + `SWA` active tail ring protection, deterministic **FNV-1a64** + **ABA generation** integrity verification, bit-exact (`0`-ULP, `memcmp == 0`) full-verify equivalence vs un-offloaded attention, and fail-closed rollback.

Files in this directory:
- [`vmm_pool_coda.h`](../../../include/runtime/vmm_pool_coda.h) — Public ABI, topology descriptors, fail-closed status codes, invariant/teardown reports, 2-parameter MoE policy, and Coda store/verify/simulator API.
- [`vmm_pool_coda.c`](./vmm_pool_coda.c) — Zero-malloc pure C99 implementation (`-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic` + ASan/UBSan clean).
- [`test_vmm_pool_coda.c`](./test_vmm_pool_coda.c) — 8-suite verification harness (conservation, fail-closed atomicity digests, zero-copy slab transfer, `4,800` randomized ops across `12/16/24/32 GiB`, 2-param policy monotonicity & RLS convergence, hybrid 3:1 GDN alignment, `FP32`/`FP64` `memcmp == 0` full-verify equivalence, and corruption/truncation/ABA/NaN/GDN-tamper rollback).

---

## 1. Verified Paper Claims (Verbatim from Local Research Snapshot)

Source read verbatim: `research/swarm_tech_innovations_jan02_2027.md` (Jan 2, 2027). All paper numbers below are **author-reported on their own hardware** — **never** mixed with Arcane native Intel Xe2 silicon receipts (`Lossless` vs `Balanced`, `T=0` vs `T>0`).

| Paper | Venue / Date | Verbatim Verified Claims (`swarm_tech_innovations_jan02_2027.md`) | Honesty / Caveat |
| :--- | :--- | :--- | :--- |
| **`BigRabbit`** (`arXiv:2612.22935v2`, Nengneng Yu et al.) | Dec 14/18, 2026 | Offloaded MoE decode throughput peaks at a **unique interior batch size** that shrinks as context grows — **serial loses up to `6.35×`** and **naive continuous batching loses up to `1.86×`**. Combines: (1) **2-parameter expert-miss performance model**, (2) **online learner** tracking the optimal batch size (**within `1.4%` of an offline clairvoyant schedule**), and (3) **VMM pool** repurposing VRAM pages between request KV state and MoE expert cache **with zero copy** (pausing surplus requests to host RAM instead of recomputing). Author-reported (`35B–320B` MoEs, 3 consumer GPUs): up to **`1.75×` decode throughput vs Strata**, multi-agent build **`1.13×` faster than tuned Strata / `6.58×` vs other local engines**. | Exact closed-form paper formula is not printed in our local summary; the concrete 2-parameter formula and synthetic constants here are tagged **`[MODEL_ASSUMPTION]`**. |
| **`Coda`** (`arXiv:2612.22688`, Yikang Yue et al., UIUC / IBM) | Dec 14, 2026 | Drafts tokens using a **small sparse KV subset resident in VRAM**, then loads the **full host-RAM KV cache once per verify pass** — achieving **lossless** quality while amortizing PCIe H2D traffic across multiple tokens. Explicitly supports **GDN** (GPU KV segment = 1 recurrent state block) + **SWA** (fixed ring segments) + full attention. Three systems pillars: (1) **log-structured large DMA segments with small logical draft pages**, (2) **bandwidth-aware mixed draft+verify batch scheduler**, (3) **layer-pipelined H2D KV prefetch**. Author-reported: **`1.30–2.79×`** on PCIe H100 NVL and **`2.16–3.44×`** on GH200 over vLLM; **`+23–48%`** over prior SOTA lossless offloading (`VeriCache`). | H100/GH200 bandwidth ratios differ sharply from consumer PCIe Xe2; all simulator figures here are tagged **`[MODEL_ASSUMPTION]`**. |

---

## 2. Explicit `[MODEL_ASSUMPTION]` Audit

Everything below is synthetic offline modeling — **not** measured native `B580`/`B50`/`B60`/`B70` silicon receipts (`bmg_g21` `B580`/`B50`/`B60` remain `N/A` until real silicon receipts land):

| Component | Parameter / Model | Value / Formula | Source / Tag |
| :--- | :--- | :--- | :--- |
| GPU Profiles (`br_get_gpu_profile`) | Physical VRAM / `K2` RED headroom | `B580`: `12 GiB` / `640 MiB`; `B50`: `16 GiB` / `640 MiB`; `B60`: `24 GiB` / `1536 MiB`; `1× B70`: `32 GiB` / `1536 MiB` | SKUs & `K2` thresholds from `BACKLOG_2027.md`; slab mapping is `[MODEL_ASSUMPTION]` |
| VMM Slab Geometry | `page_bytes`, `usable_pages`, `pcie_h2d_gbps` | `4 MiB` slab (`2912 / 3936 / 5760 / 7808` usable; `3072 / 4096 / 6144 / 8192` raw); `24 / 24 / 24 / 28 GB/s` | `[MODEL_ASSUMPTION]` (`4 MiB` aligns w/ Trap #2 `2–4 MiB` slab rule) |
| 2-Param MoE Batching Policy | `T_step(B, ctx)` | `U(B) = E·(1 - (1 - k/E)^B)`, `cold = clamp(1 - (total - ceil(B·ctx·kv_pp))/total_ex, 0, 1)`, `T_step = beta_step + alpha_miss · cold · U(B)` | `[MODEL_ASSUMPTION]` (synthetic `E=128, k=8, kv_pp=0.015625, alpha=1.2..1.6 ms, beta=5.2..6.0 ms`) |
| Coda Draft Scorer | Importance proxy | `max_{t in page, h} (Q[h] · K[t,h] / sqrt(D))`, optional pinned sink page `0` & recent tail page | `[MODEL_ASSUMPTION]` (any subset preserves `0`-ULP verify because full-verify merges in canonical page order `0..P-1`) |
| Coda Pillars 2–3 Simulator | Bandwidth & batch heuristic | `256 MiB` host KV, `12.5%` VRAM subset, `4 tok/verify`, `24 GB/s` PCIe, `2 ms` draft / `4 ms` verify, queue-util cutoff `0.80`, overlap cutoff `0.25` | `[MODEL_ASSUMPTION]` |

---

## 3. Hard Mathematical & Security Invariants Enforced

1. **Unified budget conservation:** `kv_quota + expert_quota <= total_pages` and `kv_pages + expert_pages + free_count == total_pages` verified bijectively at every audit and at teardown (`BR_ERR_LEAK_DETECTED` if any page/range leaks).
2. **Level Zero Trap #2 (`offset = 0`):** Every `br_phys_page_t` enforces `map_offset_bytes == 0` (modeling 1 `zePhysicalMemCreate` object per `2–4 MiB` slab mapped at `offset = 0`).
3. **Zero overlap & zero physical fragmentation:** Disjoint VA arenas (`kv_va_base` vs `expert_va_base`), pairwise non-overlapping active `br_va_range_t` spans (`BR_ERR_VA_OVERLAP`), scattered physical slabs mapped behind contiguous VA spans (`total_vram_bytes_copied == 0`).
4. **Fail-closed atomicity & ABA guards:** Every mutating pool API validates all preconditions before mutating a single byte (verified in tests via `br_pool_state_digest`). Stale page/range generations fail with `BR_ERR_ABA_MISMATCH`; pinned pages/ranges refuse eviction with `BR_ERR_PINNED_EVICTION`.
5. **Hybrid 3:1 `GDN` & `SWA` alignment:** `coda_layer_kind_3to1` classifies `[GDN, GDN, GDN, FA]`. GDN layers reject KV registration and offload (`CODA_ERR_GDN_EVICT_FORBIDDEN`). Partial or unaligned DMA segment offloads fail closed (`CODA_ERR_UNALIGNED_GDN_SEGMENT`). Active SWA tail ring and pinned pages fail closed (`CODA_ERR_SWA_RING_PINNED`). On-device GDN recurrent state buffers are integrity-checked via FNV-1a64 before and after attention verification (`CODA_ERR_GDN_STATE_CORRUPTED`).
6. **Bit-exact (`0`-ULP, `memcmp == 0`) full-verify equivalence:** `coda_full_verify_attention` reuses VRAM-resident draft mirrors, fetches all host-offloaded pages verifying `magic`, metadata/ABA (`seq_id`, `layer_idx`, `segment_idx`, `page_idx`, `generation`, `dtype`, `num_kv_heads`, `head_dim`, `token_count`), exact payload length / wire length (truncation guard), `FNV-1a64` over canonical little-endian metadata + payload, and finiteness — merges into canonical ascending page order `0..num_pages-1`, runs canonical attention into staging, and commits to `out_attn` only if every single check passes. Any error leaves `out_attn` 100% untouched (`rolled_back = 1`).

---

## 4. `steve-b70s` Post-Wave-6 Integration Checklist (`K2b` + `K12b`)

- [ ] **Honor Level Zero Trap #2 (`offset = 0`) & Trap #6 (IPC isolation):** Allocate one `zePhysicalMemCreate` object per `2–4 MiB` slab and always call `zeVirtualMemMap(..., offset = 0)`. Never attach BigRabbit expandable VMM segments to IPC `AllReduce` graphs (`HyperQwen#163`).
- [ ] **Keep `K2` `Never-OOM` headroom & `running == 0` rule above the VMM pool:** Subtract `640 MiB` (`≤16 GiB`: `B580`/`B50`) or `1536 MiB` (`>16 GiB`: `B60`/`B70`) before exposing `total_pages` to `BigRabbit`. Pause unpinned KV pages to host RAM (`host_backup_tag`) rather than dropping/recomputing, and always admit request #1 when `running == 0`.
- [ ] **Measure real `bmg_g21` & `1× B70` MoE parameters for the 2-param policy:** Replace `[MODEL_ASSUMPTION]` `alpha_miss`, `beta_step`, `kv_pages_per_token`, and `total_expert_pages` with live telemetry on `Qwen4-35B-A3B` / `NemoChonk-Nano-95B` (`B580` 12 GiB, `B50` 16 GiB, `B60` 24 GiB, `1× B70` 32 GiB — keep `N/A` until real silicon receipts land!). Cross-check against `K8b` (`unique_experts(tree, B)` from `arXiv:2612.32635`).
- [ ] **Enforce hybrid 3:1 `GDN` segment boundaries in `Coda` offload:** Never partially evict a `GDN` macro-block, and keep `GDN`/`KDA` recurrent state in FP32/FP16 on-device (`DAMP` `arXiv:2608.27513`, Trap #19). Keep `SWA` active tail ring pinned in VRAM.
- [ ] **Compose `Coda` with `K11` (`LoomKV`) and `K12` (`PRO-KV` + `KeepL0`):** `Coda` reduces *PCIe H2D reads per token*; `LoomKV` compresses *bytes per read* (`0.71×` lossless BF16 DRAM/SSD); `KeepL0` keeps Layer-0 keys FP16. Validate `Lossless` (`FP16`/`FP32` canonical order) separately from `Balanced`.
- [ ] **Check Xe2 `FP32`/`DPAS` ordering (`arXiv:2612.37941`, Trap #17):** Keep softmax `m/l`, RMSNorm, and GDN `log_alpha` in FP32; when targeting bit-exact `0`-ULP full-verify parity on GPU, guarantee canonical page-index reduction order `0..P-1` (independent of draft-subset arrival order) and pass `-ffp-contract=off` on GCC FMA targets for CPU oracle builds.
- [ ] **Wire `FNV-1a64` (or `SHA-256` / `BLAKE3` for multi-host/untrusted storage) + ABA generation checks + rollback:** Ensure corrupted/truncated/stale-generation host KV pages fail closed and roll back without mutating output logits or committed sequence length. Note: `FNV-1a64` guards against accidental bit flips/DMA corruption; use cryptographic `SHA-256`/`BLAKE3` for untrusted remote peers or disk caches.
- [ ] **Test mixed `Coda` + `BigRabbit` AB/BA on real Win11 WDDM (`<50 ms` spin cap):** Compare (a) static VRAM split, (b) `BigRabbit` VMM pool resizing + 2-param batching, (c) `Coda` sparse-draft / full-verify with layer-pipelined H2D prefetch, keeping `T=0` separate from `T>0` and native `Lossless` vs `Balanced` unmixed.

---

## 5. Build & Verification Commands

```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    vmm_pool_coda.c test_vmm_pool_coda.c -lm -o test_vmm_pool_coda
./test_vmm_pool_coda

# Strict ISO pedantic check (and optional -ffp-contract=off for FMA targets):
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -fsanitize=address,undefined vmm_pool_coda.c test_vmm_pool_coda.c -lm -o test_vmm_pool_coda
./test_vmm_pool_coda
rm -f test_vmm_pool_coda
```

## 6. Verified Offline Test Results (`gcc 13.3.0`, ASan + UBSan + `-Wpedantic`)

- **Command:** `gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined vmm_pool_coda.c test_vmm_pool_coda.c -lm -o test_vmm_pool_coda && ./test_vmm_pool_coda`
- **Outcome:** **`PASS` | `8/8` suites | `3,460` assertions | `0` failures | `0` compiler warnings | `0` ASan/UBSan/LSan errors | `0` heap allocations in `vmm_pool_coda.c`**.
- **Randomized VMM stress:** `4,800` ops (`1,200` × 4 usable-page profiles: `B580 2912`, `B50 3936`, `B60 5760`, `1× B70 7808` pages @ `4 MiB` `[MODEL_ASSUMPTION]`), `0` overlaps, `0` non-zero `map_offset_bytes`, `0` VRAM bytes copied, `0` leaked pages at teardown.
- **Bit-exact Coda verify:** Both `CODA_DTYPE_FP32` and `CODA_DTYPE_FP64` verified **`memcmp == 0` (`0` ULP)** across full host offload and mixed VRAM-mirror + host offload (`draft_k ∈ {1, 4, 8}`), while sparse draft differed (`memcmp != 0`) and corruption/truncation/ABA-mismatch/NaN/GDN-tamper all rolled back leaving output buffers 100% untouched.
- **Synthetic `[MODEL_ASSUMPTION]` simulator highlights (NOT silicon receipts & NOT paper figures):**
  - `BigRabbit` (`16 GiB`, `ctx=8192`, `total_ex=4096`): dynamic `B*=5` (**`350.3 tok/s`**) vs serial `B=1` (`149.8 tok/s`), naive max `B=28` (`227.0 tok/s`), static 50/50 split (`270.3 tok/s`), static 25/75 split (`324.2 tok/s`).
  - Near-cliff insight (`total_ex=4096`, `ctx=8192`): `TPS(B*)` rises monotonically (`203.8 → 350.3 → 2166.7 → 4833.3 tok/s`), while `B*` is non-monotonic at the fit cliff (`12 GiB B*=7` amortizes already-cold misses vs `16 GiB B*=5` protecting nearly-hot experts). In the deeply offloaded `64 GiB`-expert regime (`total_ex=16384`), both `B*` (`20 → 28 → 43 → 59`) and `TPS(B*)` (`174.0 → 212.7 → 291.0 → 383.5 tok/s`) rise strictly.
  - `Coda` (`256 MiB` host KV, `12.5%` VRAM subset, `4 tok/verify`, `24 GB/s` PCIe, `0%` overlap): **`4.57×`** H2D traffic reduction, **`2.79×`** simulated speedup (higher with layer-pipelined prefetch).
