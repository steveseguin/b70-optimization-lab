# Wave-29F — DeepSeek-V4.1-Flash-1214 `0-ULP` `tok_rows_300` + `EP_SLOTMAP192` Default On

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `d29df7642771cd9ec7263e3b0c0d9c764926bd2f1b710228a2207efcdc4b205b` (`236 MiB`, baseline W29E `86dd1c9992f00038113ef5f5a1b43a5479d57088d380a2dd21136a95ad51294b`)
- **Build:** `6/8` `.o` reused (`mla_moe_tu.o` + rebased `muse_tu.o` from `871e350ec6`), `images=63`, `kernels=5571`, `spills=6`, `priv=21`, `tb=37 (+4 from rebased muse_tu.o)`, **`dsv41` `new_or_changed=[]`**, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 79s`, `XELPG rc=0 56s` (`0` warnings each)
- **Flags:** `B70_DSV41_TOK_ROWS_300=1` (`0-ULP`, `0` new `HostCacheKey` bits, exact-`"0"` disables), `B70_DSV41_EP_SLOTMAP192=1` (flipped `false→true`, `0-ULP`, `0` new `HostCacheKey` bits, exact-`"0"` disables)
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity (`4/4` Lossless + `6/6` Balanced)**, `0` WARN, `C=20` coherence **`20/20 OK`**, **`TOTAL_NEW_GPU_FAULTS=0`**.

## Shipped Levers (`0-ULP`, `0 B` VRAM)

1. **`B70_DSV41_TOK_ROWS_300=1` (`deepseek41_moe_int8_fast.hpp`, `deepseek41_graph.hpp`):** Adds `GateUpWideKernel<WT, TOK>` (`ExactClamp = TOK`) so `IQ1_S` `M=129..300` reads 8-bit `TokRows` with exact `GateUpKernel` clamp/NaN semantics (`1.036–1.053×` standalone, `1.013–1.026×` at `M=24/32`), and extends `IQ2_S` token rows to `300` (`0.975–0.996×` standalone before the `3,840 B/row` PCIe P2P saving). Eliminates `3.17 GB` PCIe P2P + `4,250` `QuantKernel` launches on `s32`.
2. **`B70_DSV41_EP_SLOTMAP192=1` (`dsv41_ep.hpp`):** Flips default `false→true` so `97..192` slots (`M=17..32`) ride the inline 192-slot kernel-arg table instead of a pageable `host_slot_map_` upload & wait. Preserves `EP_LARGE_DIRECT_COMBINE=0`, `EP_VEC4_COMBINE=0`, and `M=32` fused EP+HC eligibility (incl. Lossless). Zero-code live probe hit **`shared C=32 435.3→439.1 out (+0.87%) / 456.2→460.3 steady (+0.90%)`**.

## Cleanly Rejected & Reverted on Card 4 (Do Not Repeat)

- `L2=uncached` routed weights (`s/uc`): `0.73–0.83×` (intra-layer weight reuse needs L2).
- `L1=uncached` routed weights (`uc/c`): `0.98–1.00×`.
- `{8, 25, 43}` packed SLM LUT (`32-bit` `0.95–0.99×`, `16-bit` `0.65–0.84×`).
- `WideTileKernel` on `dual_qkv` (`0.56–0.73×`), `wqb_rope` (`0.90–0.97×`), `engram_kv` (`0.85–0.91×`).
- *Bonus Wave-29G lead:* lossy K-split `IQ1_S` at `M=194` measured **`1.080–1.081×`** (`HostCacheKey` bit `21` candidate for Balanced/Speed!).

## Dual Audits & Gates

- **Carbon Pro `27bc0fee`:** `GO` (`0/0/4`).
- **Codex Astra 6.3 `high` (`task-114114`, `174s`):** `FIX-FIRST` (`0/2/3`) — folded both P1s + P2s (`allow_direct_size`/`vec4_combine_`/`M==32` HC guard in `dsv41_ep.hpp:3611-3618`, `ExactClamp` NaN/`-Inf` parity + `tok_tile` signed `block_load<int32_t>` in `deepseek41_moe_int8_fast.hpp`, `if constexpr (TALL)` cleanup, stale `:37` comment).
- **Post-fix Verification (`TOTAL_NEW_GPU_FAULTS=0`):** `W25J_SLOTMAP192_CPU_PASS checks=516`, `w28t`/`w21a`/`w25r` CPU PASS, `moe_skip` `SKIPPED`, `moe_v2` Card 4 **`OK token rows: 880 checks, 0 failed`** (`arcane_zeinfo`: `spills=0 priv=0`).

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W29F=0 | W29F=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | **`4/4` exact** | `0-ULP` (`VRAM=165.98 GiB`) |
| Balanced parity (`code/math/prose/P2048/P4096/P8192`) | — | **`6/6` exact** | `0-ULP` (`VRAM=166.21 GiB`) |
| `canon_mean` (Balanced ABBA) | `99.78` | `99.67` | `-0.11%` |
| `P2048` (Balanced ABBA) | `1,787.80` | `1,768.59` | `-1.07%` (`b2` outlier) |
| `P4096` (Balanced ABBA) | `1,945.97` | **`1,951.88`** | **`+0.30%`** (peak **`1,955.08` ATH**) |
| `P8192` (Balanced ABBA) | `2,240.64` | `2,240.10` | `-0.02%` (peak **`2,246.03` ATH**) |
| `ep_prof_P4096` (`experts_wait` / `router_d2h`) | `1,818.75` (`0.828` / `1.287 s`) | **`1,839.03`** (**`0.819` / `1.282 s`**) | **`+1.11%` (`-9 ms` / `-5 ms`)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29f_s32_off` vs `w29f_s32_on`)

| Workload | C | Off / On Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On TTFT p50/p95 (ms) | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `29.592 / `**`29.583`** | `138.4 / `**`138.5`** | `211.0 / 210.9` | `1,582.7 / 1,582.4` | `32.4 / `**`32.5`** | `16633/17816 / 16643/17900` | `45.9/47.4 / 45.9/47.3` |
| `independent` | 32 | `48.467 / 48.543` | `169.0 / 168.8` | `278.9 / 275.5` | `1,583.8 / 1,580.8` | `39.6 / 39.5` | `33517/36262 / 33584/36331` | `47.3/188.2 / 47.4/192.8` |
| `shared_prefix` | 16 | `15.232 / `**`15.170`** | `268.9 / `**`270.0 (ATH)** | `286.1 / `**`287.5 (ATH)** | `6,802.0 / `**`6,961.5 (ATH)** | `63.0 / `**`63.3 (ATH)** | `2274/3550 / `**`2260/3477 (ATH)** | `45.6/47.1 / 45.7/47.1` |
| `shared_prefix` | 32 | `18.363 / `**`18.345`** | `436.0 / 432.8` | `457.4 / 453.7` | `6,910.6 / `**`6,959.8 (ATH)** | `104.6 / `**`104.7 (ATH)** | `3713/6295 / `**`3661/6230 (ATH)** | `46.9/179.2 / `**`46.9/178.5 (ATH)** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29E (`17,113` tok) | W29F (`17,127` tok) | Delta |
|---|---:|---:|---:|
| **`ep_moe_s`** | `10.163989 s` | **`10.094379 s`** | **`-69.6 ms (-0.68%)`** |
| **`shexp_s`** | `2.039575 s` | **`2.010841 s`** | **`-28.7 ms`** |
| **`head_s`** | `0.446179 s` | **`0.437674 s`** | **`-8.5 ms`** |
| `mla_attn_s` | `2.090780 s` | `2.087435 s` | `-3.3 ms` |
| `qkv_proj_s` | `2.002198 s` | `1.999086 s` | `-3.1 ms` |
| `wo_ab_s` | `2.454814 s` | `2.453227 s` | `-1.6 ms` |
| `select_topk_s` | `0.425172 s` | `0.423432 s` | `-1.7 ms` |
| `hc_norm_s` | `1.426910 s` | `1.431673 s` | `+4.8 ms` |
| `handoff_engram_s` | `0.896472 s` | `0.913243 s` | `+16.8 ms` |
| `router_top6_s` | `0.469727 s` | `0.469621 s` | `-0.1 ms` |
| `commit_src_s` | `0.111459 s` | `0.111133 s` | `-0.3 ms` |
| **`wall_s` / `Out` / `Steady` / `PF`** | `19.8993 s` / `406.10` / `424.36` / `6,667.0` | **`19.8740 s` / `407.37` / `425.61` / `6,716.1`** | **`-25.3 ms`** |
