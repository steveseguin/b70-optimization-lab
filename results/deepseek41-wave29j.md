# Wave-29J — DeepSeek-V4.1-Flash-1214 `0-ULP` 256-B Subgroup-Block P2P Combine (`B70_DSV41_EP_VEC8_COMBINE=1`) + `B70_DSV41_EP_OWNER_READY_FIRST=1`

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `4f1b249d8d850c8ee172ea5fdd31a0b147fc4e977bfa3d776d5c445ffb9061b3` (`239 MiB`, baseline W29I `eb6cd02af9760e1c82afea12c1eda8c99cfa4e47faa16cf89af87c31248f5783`, backup `/tmp/w29i_b70_engine.bak`)
- **Build:** `7/8` `.o` reused (`mla_moe_tu.o` only), `images=63`, `kernels=5672 (+12)`, `spills=6`, `priv=21`, `tb=33`, **`new_or_changed=[]`**
- **Syntax:** `BMG rc=0` (`0` warnings), `XELPG rc=0` (`0` errors, `0` Wave-29J warnings)
- **Flags (`0-ULP`, `0` new `HostCacheKey` bits, next free stays `23`, `0 B` extra VRAM):**
  - `B70_DSV41_EP_VEC8_COMBINE=1` (default ON, exact-`"0"` disables; also gated by `B70_DSV41_EP_VEC4_COMBINE`)
  - `B70_DSV41_EP_OWNER_READY_FIRST=1` (default ON, exact-`"0"` disables; guarded by `owner_meta_pinned` for NEO 26.44 safety)
  - `B70_DSV41_DUAL_QKV_M256=0` (**NO-GO, default OFF**; `"1"` enables)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity** (`4/4` Lossless + `6/6` Balanced across ALL 6 arms), **`0` WARN** across all runs, **`C=20` coherence `20/20 OK`**, **`Peak VRAM/card=27.544 GiB` (`165.98 LL / 166.21 Bal`, `0 B` extra)**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **Decision:** **KEEP `VEC8_COMBINE=1`, `OWNER_READY_FIRST=1`, and `DUAL_QKV_M256=0`.**

## Shipped Levers & Rejected Lead

1. **`B70_DSV41_EP_VEC8_COMBINE=1` (`dsv41_ep.hpp` — GO, HUGE WIN):** Naive 16 B/lane scatter loads lost `0.59–0.79×` on Card 4; Opus 5.6 replaced them with a **256-byte contiguous subgroup-block load/store** (`sycl::ext::oneapi::experimental::group_load`/`group_store` with `data_placement_striped`, `contiguous_memory`, `full_group`, `alignment<16>`, `D >= 128 && D % 128 == 0`, `HalfWire == true`, exact left-to-right FP32 `k` order -> `0-ULP`). Card-4 cold-DRAM: **`1.392×` `M=32` inline (`10.3→7.4 µs`), `1.193×` `M=32` ptr (`8.9→7.5 µs`), `1.048×` `M=128`, `1.015×` `M=512`**.
2. **`B70_DSV41_EP_OWNER_READY_FIRST=1` (`dsv41_ep.hpp` — GO, neutral-positive):** Starts `owner_ready()` (`shared()`) before `prepare_rank(owner_rank)` inside `parallel` `owner_work`, strictly gated by `owner_meta_pinned` (preventing NEO 26.44 pageable `d_meta` copy behind running kernels).
3. **`B70_DSV41_DUAL_QKV_M256=0` (`deepseek41_{q8p,q6k5k}_int8_fast.hpp` — NO-GO, default OFF):** `TeamKernel<8, 2, float>` at `M=129..256` measured `0.990–0.999×` (`Q8_0_P`) and `0.956–0.968×` (`Q6_K`; `SK128` `0.981–1.010×`) on Card-4 cold DRAM.

## Dual Audits & Fixes

- **Gemini 4 Carbon Pro (`f7eff38a`):** `GO` (`0 P0 / 0 P1 / 5 P2`).
- **Codex Astra 6.3 `high` (`task-114967`):** `FIX-FIRST` (`0 P0 / 1 P1 / 4 P2`) — zero production bugs!
- Folded before build: `dsv41_ep.hpp:2153` default `allow_vec8` also checks `B70_DSV41_EP_VEC4_COMBINE`; `test_w29j_dsv41_gpu.cpp` added `q.wait_and_throw()` before pageable `dmap` uploads (P1), `sycl::bit_cast` (strict aliasing), distinct `0x11`/`0x22` payload fill bytes, and unknown-mode guard.
- Re-verified: Card-4 `test_w29j_dsv41_gpu gate` **`OK w29j: 1673 cases, 0 failed`** (`combine: 1658`, `dual_qkv: 15`, `0` faults), `test_w29h_ep_cpu` + 4 related EP CPU/ASan tests PASS, `BMG 0w`, `XELPG 0` new warnings.

## Live `6× B70 EP=6` `slots=1` 4-Way Ablation (`10/10` Exact `0-ULP`)

| Metric | `off (0,0)` ABBA | `vec8_only (1,0)` | `orf_only (0,1)` | `on (1,1)` ABBA | Delta (`on` vs `off`) |
|---|---:|---:|---:|---:|---:|
| **Lossless `P2048`** | `338.69` (`6046.9 ms`) | — | — | `339.01` (`6041.0 ms`) | `+0.09%` (`4/4 0-ULP`) |
| Balanced `canon_mean` | `100.45` | `100.49` | `100.42` | **`100.50`** | `+0.04%` |
| **Balanced `P2048`** | `1,807.81` (`1132.9 ms`) | `1,841.98` | `1,805.60` | **`1,844.40` (`1110.4 ms`, ATH!)** | **`+2.02%` (`-22.5 ms`)** |
| **Balanced `P4096`** | `1,972.64` (`2076.4 ms`) | **`2,009.41`** | `1,972.12` | **`2,006.78` (`2041.1 ms`, >2K ATH!)** | **`+1.73%` (`-35.3 ms`)** |
| **Balanced `P8192`** | `2,268.18` (`3611.7 ms`) | **`2,310.25`** | `2,271.34` | **`2,306.76` (`3551.3 ms`, >2.3K ATH!)** | **`+1.70%` (`-60.4 ms`)** |
| **`ep_prof_P4096`** | `1,863.67` (`d2h 1.291s`, `enq 0.615s`) | **`1,893.11` (`d2h 1.256s`, `enq 0.601s`)** | — | `1,892.31` (`d2h 1.293s`, `enq 0.626s`) | **`+1.54%`** |

## Live `6× B70 EP=6` `1×6 s32` `shared_prefix C=32` 4-Way Ablation

| Arm `(vec8,orf)` | Wall (s) | Out | Steady | PF | Hit | RPM | TTFT p50/p95 (ms) | ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `off_a (0,0)` | `18.129` | `441.3` | `462.6` | `6,989.9` | `5,846.9` | `105.9` | `3613/6218` | `46.0/179.9` |
| `off_a2 (0,0)` | `18.089` | `443.3` | `465.2` | `7,005.5` | `5,859.9` | `106.1` | `3616/6197` | `46.0/177.2` |
| `vec8_only (1,0)` | `17.950` | **`450.9`** | **`472.8`** | `7,084.0` | `5,925.6` | `107.0` | `3561/6135` | `45.7/175.2` |
| `orf_only (0,1)` | `18.074` | `438.3` | `459.9` | `7,013.2` | `5,866.4` | `106.2` | `3589/6196` | `45.9/179.3` |
| **`on_b1 (1,1)`** | `17.946` | `449.8` | `471.8` | `7,105.7` | `5,943.8` | `107.0` | `3559/6117` | `45.7/`**`174.1`** |
| **`on_b2 (1,1)`** | **`17.825`** | `445.1` | `467.2` | **`7,192.4`** | **`6,016.2`** | **`107.7`** | **`3476/6039`** | **`45.6`**/174.4 |
| *`on` vs `off` ABBA* | **`-223.5 ms (-1.23%)`** | **`+5.2 (+1.17%)`** | **`+5.6 (+1.21%)`** | **`+151.4 (+2.16%)`** | **`+126.6 (+2.16%)`** | **`+1.35 (+1.27%)`** | **`-97/-130 ms`** | **`-0.35/-4.3 ms`** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29I (`16,944` tok) | W29J (`17,091` tok) | Delta (W29J vs W29I) |
|---|---:|---:|---:|
| **`ep_moe_s`** | `9.606834 s` | **`9.489255 s`** | **`-117.6 ms (-1.22%, -573.8 ms / -5.70% vs W29G!)`** |
| `wo_ab_s` | `2.455699 s` | `2.453043 s` | `-2.7 ms` |
| `shexp_s` | `2.056844 s` | `2.050733 s` | `-6.1 ms` |
| `qkv_proj_s` | `1.997157 s` | `2.000094 s` | `+2.9 ms` |
| `mla_attn_s` | `1.980167 s` | `1.988649 s` | `+8.5 ms` |
| `hc_norm_s` | `1.428159 s` | `1.445902 s` | `+17.7 ms` |
| `handoff_engram_s` | `0.913828 s` | `0.912727 s` | `-1.1 ms` |
| `router_top6_s` | `0.468397 s` | `0.467843 s` | `-0.6 ms` |
| `head_s` | `0.436372 s` | `0.438349 s` | `+2.0 ms` |
| `select_topk_s` | `0.421438 s` | `0.422756 s` | `+1.3 ms` |
| `commit_src_s` | `0.111418 s` | `0.110689 s` | `-0.7 ms` |
| **`wall_s` / `PF` / `RPM`** | `19.678` / `6,774.0` / `97.6` | **`19.577` / `6,854.1` / `98.1`** | **`-101 ms` (`+80.1 PF`, `+0.5 rpm`)** |
