# Issue #669 Stage 1 — CPU-Only DeepSeek-V4.1 Uncommitted FP16 KV → Offloaded Expert Cache 2 MiB VMM Lending Screen

- **Date (UTC):** `2026-12-30`
- **Audited files (read-only):** [xe2_vmm_kv.hpp](../arcane/include/runtime/xe2_vmm_kv.hpp), [dsv41_expert_tier.hpp](../arcane/include/runtime/dsv41_expert_tier.hpp), [dsv41_ep_types.hpp](../arcane/include/runtime/dsv41_ep_types.hpp), [dsv41_ep.hpp](../arcane/include/runtime/dsv41_ep.hpp), [deepseek41_graph.hpp](../arcane/src/models/deepseek41_graph.hpp)
- **Stage 1 Oracle & Gate:** [dsv41_vmm_lending_governor.hpp](../arcane/include/runtime/dsv41_vmm_lending_governor.hpp) · [test_dsv41_vmm_lending_669_cpu.cpp](../arcane/tests/test_dsv41_vmm_lending_669_cpu.cpp)
- **Status / Modeling Scope:** **Modeled Stage-1 opportunity screen only.** Current [deepseek41_graph.hpp](../arcane/src/models/deepseek41_graph.hpp) eagerly allocates full `max_ctx` compressed KV source and mirror buffers (it does **not** yet call `VmmKvPool` from [xe2_vmm_kv.hpp](../arcane/include/runtime/xe2_vmm_kv.hpp)). All headroom figures below model the opportunity **if** compressed KV slabs are migrated onto 2 MiB VMM backing in a later stage.
- **Verdict:** **CONDITIONAL GO (4-card offloaded at 128K–256K or wide multi-slot ONLY; strict NO-OP / NO-GO on 6-card fully resident control and 4K single-slot!)**

## 1. Exact Per-Rank DeepSeek-V4.1 Geometry & Byte Math

Verified directly from source constants:
- **Model dimensions ([dsv41_ep_types.hpp](../arcane/include/runtime/dsv41_ep_types.hpp#L17-L28), [deepseek41_graph.hpp](../arcane/src/models/deepseek41_graph.hpp#L553-L561)):**
  - `kLayers = 40`, `kExperts = 384`, `kTopK = 6`, `kEmbd = 5120`, `kFf = 2304`.
  - Compressed FP16 KV row width: `kCompRowHalfs = 640` (`512` latent + `128` index K in FP16) = **`1,280` B/compressed-row**.
  - Compressed KV sources ([dsv41_ep.hpp](../arcane/include/runtime/dsv41_ep.hpp#L894-L895)): `kCompressedKvSources = {2, 8, 14, 20}` (assuming compression `ratio = 2` → `1,280 / 2 = 640` B/token per source; `kKvMirrorSource = 20` mirrored on trailing ranks). Note that current `deepseek41_graph.hpp` eagerly allocates full `max_ctx` source and mirror buffers without `VmmKvPool`, so the 2 MiB uncommitted-page headroom below is strictly modeled.
  - VMM page granularity ([xe2_vmm_kv.hpp](../arcane/include/runtime/xe2_vmm_kv.hpp#L21)): **`2 MiB` (`2,097,152` B)**.
- **Complete routed expert slot size (`gate + up + down` = `3 × 5120 × 2304 = 35,389,440` weights = `138,240` blocks of `256` weights per single expert per layer, [ggml_types.hpp](../arcane/include/loaders/ggml_types.hpp#L115-L156)):**
  - **Pure `IQ2_XXS` (`66` B / 256 weights):** `138,240 × 66` = **`9,123,840` B (`8.701 MiB`)** per single-layer expert → **`5` × 2 MiB VMM pages (`10 MiB`)** per independent per-layer expert slot (`40 × 5 = 200` pages = **`400 MiB`** across 40 independent layers; or **`175` pages = `350 MiB`** if packed continuously across all 40 layers).
  - **Mixed UD-IQ2_XXS (`IQ2_XXS` gate/up + `IQ3_XXS` `98` B/256 down):** `46,080 × (66 + 66 + 98)` = **`10,598,400` B (`10.107 MiB`)** per single-layer expert → **`6` × 2 MiB VMM pages (`12 MiB`)** per independent per-layer expert slot (`40 × 6 = 240` pages = **`480 MiB`** across 40 independent layers; or **`203` pages = `406 MiB`** if packed continuously across all 40 layers).
  - **Mixed high-precision down (`IQ2_XXS` gate/up + `Q4_K` `144` B/256 down):** `46,080 × (66 + 66 + 144)` = **`12,718,080` B (`12.129 MiB`)** per single-layer expert → **`7` × 2 MiB VMM pages (`14 MiB`)** per independent per-layer expert slot (`40 × 7 = 280` pages = **`560 MiB`** across 40 independent layers; or **`243` pages = `486 MiB`** if packed continuously across all 40 layers).

## 2. Uncommitted FP16 KV Headroom & Whole Extra Expert Slots (After 2 MiB Rounding + 8 MiB Reserve)

Assuming active prompt/decode length is short (`<= 2K` tokens = `1` committed 2 MiB page per KV source) plus a `4`-page (`8 MiB`) emergency KV + grow-hysteresis reserve (never lent; live KV, staging banks, live DSpark draft state, and permanent Tier-0 hot-expert floor are strictly excluded):

| Configured Context | FP16 KV Slab / Source (`ratio=2`, 2 MiB rounded) | Lendable Pages (`W=1`, 1 src/rank) | Extra Single-Layer Experts (`IQ2_XXS` 5p / Mixed 6p) | Lendable Pages (`W=1`, 2 src/rank) | Extra Single-Layer Experts (`IQ2_XXS` 5p / Mixed 6p) | Lendable Pages (`W=8` wide, 1 src/rank) | Extra Single-Layer Experts (`IQ2_XXS` 5p / Mixed 6p) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4K`** | `2.50 MiB` (`2` pages) | `0` (`0 MiB`) | **`0` / `0`** | `0` (`0 MiB`) | **`0` / `0`** | `4` (`8 MiB`) | **`0` / `0`** |
| **`32K`** | `20.00 MiB` (`10` pages) | `5` (`10 MiB`) | **`1` / `0`** | `14` (`28 MiB`) | **`2` / `2`** | `68` (`136 MiB`) | **`13` / `11`** |
| **`128K`** | `80.00 MiB` (`40` pages) | `35` (`70 MiB`) | **`7` / `5`** | `74` (`148 MiB`) | **`14` / `12`** | `308` (`616 MiB`) | **`61` / `51`** |
| **`256K`** | `160.00 MiB` (`80` pages) | `75` (`150 MiB`) | **`15` / `12`** | `154` (`308 MiB`) | **`30` / `25`** | `628` (`1,256 MiB`) | **`125` / `104`** |

## 3. Clear Lane Separation: 4-Card Offloaded vs 6-Card Resident Control

| Deployment Lane | Expert Residency (`deepseek41_graph.hpp:3870-3877`) | VMM KV Lending Benefit | Stage 1 Policy |
|---|---|---|---|
| **6-card fully resident control (`6× B70`, 64 experts/rank)** | `any_offload == false` — 100% of routed experts already permanent in Tier-0 VRAM | **`0` extra slots** (no offload pool exists) | **Strictly bypassed / NO-OP** |
| **4-card offloaded UD-IQ2_XXS (`4× B70`, 96 experts/rank)** @ `4K` | Offloaded (`Tier-0` hot floor + `Tier-1/2` stream) | **`0` whole slots** (insufficient headroom after 2 MiB rounding + reserve) | **No lending (`OutOfHeadroom`)** |
| **4-card offloaded UD-IQ2_XXS (`4× B70`, 96 experts/rank)** @ `32K` (`W=1`) | Offloaded | `0–2` single-layer slots (marginal at `W=1`; `11–13` at `W=8`) | **Opt-in only (`W>=8` or hotspot layers)** |
| **4-card offloaded UD-IQ2_XXS (`4× B70`, 96 experts/rank)** @ `128K–256K` | Offloaded | **`5–30` single-layer slots (`W=1`)**; **`51–125` single-layer slots (`W=8`)** | **GO for Stage 1 ownership oracle** |

## 4. Stage 1 Fake VMM Ownership Oracle Scope

Before touching Level Zero VMM or `deepseek41_graph.hpp`, Stage 1 implements and stress-tests the pure-C++20 rank-local ownership state machine [dsv41_vmm_lending_governor.hpp](../arcane/include/runtime/dsv41_vmm_lending_governor.hpp) with [test_dsv41_vmm_lending_669_cpu.cpp](../arcane/tests/test_dsv41_vmm_lending_669_cpu.cpp), proving:
- Explicit 2 MiB page transitions (`Free → Lent → Loaded → Published → Removing → Free → KvCommitted`) with zero-on-alloc for reclaimed `KvCommitted` pages;
- Permanent hot-expert floor and protected exclusions (live KV, staging banks, live draft state, emergency reserve);
- Batch pinning of all routed expert IDs + **BOTH compute and BCS producer fence verification** before revocation/unmap + quiescent committed batch boundary enforcement;
- Grow/reclaim hysteresis, monotonic page/VA epochs defeating stale addresses & publications, foreign-governor handle rejection, and fail-closed atomic rollback on partial map/unmap/reload/import failure.
