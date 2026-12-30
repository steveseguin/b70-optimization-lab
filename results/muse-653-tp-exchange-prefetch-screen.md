# Muse TP Exchange-Window Weight Prefetch Screen (#653 Stage 1)

Read-only bandwidth, L2-residency, and exchange-window screen for issuing bounded next-layer weight prefetches during Muse Glimmer 1.5 `TP=2` / `TP=4` allreduce exchange idle windows on Intel Arc Pro B70 (`BMG-G31`).

> [!NOTE]
> This is an **analytical screen + Stage 1 CPU-only pacer oracle** (`arcane/include/runtime/tp_exchange_prefetch_pacer.hpp`). No GPU kernels or model graphs were edited, and **no B70 runtime speedup is claimed** prior to live hardware ABBA qualification.

## 1. B70 (`BMG-G31`) vs B-Line 4x B60 (`BMG-G21`) Hardware Distinction

Calibrated B70 parameters from [`playbook/hardware/intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) vs B-Line 4x B60 reference:

| Parameter | B-Line 4x Arc Pro B60 (`BMG-G21`) | Arc Pro B70 (`BMG-G31`, calibrated) | Prefetch Pacer Consequence |
| --- | --- | --- | --- |
| Sustained GDDR6 read ceiling | ~`456 GB/s` | **`596.90 GB/s`** (`ro_default`) / `593.98 GB/s` (`ro_streaming`) | `~1.31×` higher DRAM fill rate (`~0.597 MiB/µs` vs `~0.456 MiB/µs`); unpaced prefetch fills L2 `1.31×` faster |
| L2 cache capacity | `18 MiB` | **`18–24 MiB`** plateau (`6.8–7.1 TB/s` RO; `32 MiB` partial spill) | Hard conservative prefetch cap remains **`<= 18 MiB`** (practical hot slice **`<= 8–12 MiB`**) so prefetched weights do not evict live activations/KV or self-evict |
| Topology & exchange cost | 4-card allreduce | `TP=2` or `TP=4` (`26.0 KiB` at `M=1`; `416 KiB` at `M=16`) | B-Line 4x B60 pacing rates & wait budgets **MUST NOT** be copied blindly to B70 `TP=2`/`TP=4`; calibrate per host (`steve-b70s` vs `steve-TURIND8`) |
| Empty submit + wait floor | Host-dependent | `5.91–6.28 µs` (`TURIND8`) / `24.48 µs` (`steve-b70s`) | On low-latency P2P `TURIND8` `TP=2`, exchange window may be short (`~15–45 µs`), bounding useful prefetch tightly |

## 2. Exchange Idle Window vs Bounded L2 Prefetch Budget on B70

Each Muse Glimmer 1.5 layer executes two TP allreduces (`post-wo` and `post-ffn_down`) over `E = 6,656` FP32 channels (`26.00 KiB` per row at `M=1`, `416.00 KiB` at `M=16` DFlash-2 verify).

At B70's `596.90 GB/s` (`0.569 MiB/µs` binary MiB) sustained read rate, the maximum bytes readable during an exchange idle window vs BMG's `18 MiB` conservative L2 ceiling:

| Exchange Idle Window | Max Uncapped B70 Read | Bounded Safe Prefetch Slice (`<= 12 MiB` / `<= 18 MiB` L2 Cap) | Risk Without Pacer Ceiling |
| --- | ---: | ---: | --- |
| `15 µs` (fast `TP=2` P2P) | `8.54 MiB` | `<= 8.0 MiB` | Low L2 spill risk, but launch overhead can dominate if unbatched |
| `30 µs` (`TP=2` P2P / `TP=4` fast) | `17.08 MiB` | `<= 12.0 MiB` | Approaching `18 MiB` conservative L2 edge; activations begin competing |
| `60 µs` (host-staged `TP=2` / `TP=4`) | `34.16 MiB` | `<= 12.0–16.0 MiB` | **Exceeds `24 MiB` B70 L2** — uncapped prefetch self-evicts early lines before compute starts! |
| `120 µs` (slow host-staged `TP=4`) | `68.31 MiB` | `<= 12.0–16.0 MiB` | Severe L2 thrash + DRAM contention with concurrent allreduce buffers |

### Muse Glimmer 1.5 Per-Card Next-Layer Weight Footprint (`Q4_K`, `144 B / 256 elems`)

| Next-Layer Target (`Q4_K`) | `TP=2` Per-Card Size | `TP=4` Per-Card Size | Fits Inside `18 MiB` L2? |
| --- | ---: | ---: | --- |
| `Q + K + V` (`16Q+1K+1V` @ TP2) | **`8.62 MiB`** | `4.31 MiB` (`TP=4` if 4 KV heads; Muse has 2 KV heads -> `TP=2` max) | **YES** (entire `QKV` shard fits cleanly inside `12–18 MiB` L2!) |
| `gate` or `up` alone (`9,984 × 6,656` @ TP2) | `37.35 MiB` | `18.68 MiB` | **NO** unsplit — requires leading-slice cap (`<= 12 MiB`)! |
| `gate + up` combined | `74.70 MiB` | `37.35 MiB` | **NO** — must cap strictly to bounded L2 slice! |

## 3. Honest Conditional GO / NO-GO Decision

| Criterion | Verdict | Rationale |
| --- | --- | --- |
| Copying B-Line 4x B60 constants directly to B70 | **NO-GO** | Different DRAM BW (`596.9` vs `456 GB/s`), L2 (`18–24` vs `18 MiB`), and `TP=2` exchange latency (`15–45 µs` on `TURIND8`). |
| Default-ON activation | **NO-GO** | Uncalibrated prefetch risks L2 eviction or stalled compute queues; keep strictly default-OFF (`B70_TP_EXCHANGE_PREFETCH_PACER=0`). |
| Opt-in bounded prefetch pacer (`#653`) | **CONDITIONAL GO** | Viable strictly when (1) exchange idle window >= `20 µs`, (2) prefetch slice is strictly bounded `<= 12–18 MiB` (`QKV` shard at `8.62 MiB` is the cleanest TP2 target), (3) B-Line v1.5.9 `#134` 64-bit overflow/ceiling/layer-format guards are enforced, and (4) live B70 `TP=2` ABBA confirms net decode win with `0` regressions. |
