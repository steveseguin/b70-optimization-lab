# Issue #579 — External Lead Screen: Hybrid Output-Row-Lent Resident Layer-Split (`inferzero #360`) on Multi-B70

**Date:** 2026-12-30  
**Host / Scope:** Stage 1 zero-code / zero-weight-download analytical comparison grounded in measured Intel Arc Pro B70 (`BMG-G31`) hardware calibration ([`playbook/hardware/intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md)) and live Arcane receipts ([`results/nemochonk-1x-wave10.md`](nemochonk-1x-wave10.md), [`results/nemochonk-723-gate1-steve-b70s.md`](nemochonk-723-gate1-steve-b70s.md), [`results/deepseek41-wave31-fp4-668-turind8.md`](deepseek41-wave31-fp4-668-turind8.md), [`results/deepseek41-wave46-speed-705-turind8.md`](deepseek41-wave46-speed-705-turind8.md)).  
**External Lead Evaluated:** `inferzero #360` (`205773d1`, Dec 30 2026) — resident layer-split lending selected dense decode output rows to idle helper cards (`30.8 → 49.2 tok/s`, `+59.7%` on heterogeneous `1× B60 + 4× B50`, duplicating `3.67 GiB` of NemoChonk dense weights).  
**Invariance Contract:** Unchanged model weights, unchanged `--kv f16` lossless contract, strict `> 10%` net decode speedup gate over the **best feasible native multi-GPU topology** on identical hardware.

---

## 1. Measured B70 Hardware Constants Used

| Hardware Parameter (`BMG-G31` Arc Pro B70 `32 GiB`) | Measured Value | Source |
| :--- | ---: | :--- |
| Physical GDDR6 read ceiling (`ro_default`, incompressible PRNG) | **`596.90 GB/s`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §2 |
| Realistic sustained dense `M=1` GEMV read rate | **`~420–480 GB/s`** | Tuned Arcane Q8/FP4 GEMV vs `596.9` ceiling |
| Pinned PCIe Gen4 x16 H2D / D2H (`256 MiB`) | **`28.66 / 27.81 GB/s`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Single-peer P2P read / 5-peer fan-in P2P read | **`~20.4 GB/s` / `28.68 GB/s`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Small pinned PCIe transfer latency floor (`4 KiB`) | **`~26.3 µs`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Multi-GPU `SYCL_ESIMD_KERNEL` launch skew (`WG <= 8`) | **`6.46 µs`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Effective peer broadcast+gather RTT per lent dense phase | **`~35–45 µs`** | `~26.3 µs` floor + `6.46 µs` skew + sync |

---

## 2. Why `inferzero #360` Won Big on `1× B60 + 4× B50` — And Why Homogeneous B70 Pools Differ

On a **heterogeneous `1× B60 (24 GiB, ~456 GB/s) + 4× B50 (16 GiB, ~224 GB/s)`** pool (`88 GiB` aggregate VRAM):
- Uniform Tensor Parallelism (`TP5`) is **architecturally awkward / bottlenecked** by the `16 GiB` / `224 GB/s` B50s (non-power-of-two head counts and mismatched card sizes).
- Plain resident layer-split (pipeline parallelism) puts `NemoChonk` resident across all `5` cards, **but at `B=1` decode only 1 card executes at a time** (mostly at `224 GB/s` B50 speed → `30.8 tok/s`), leaving `4` cards (`~900–1,128 GB/s`) completely idle!
- Duplicating `3.67 GiB` of dense decode rows onto the `4` idle helpers turns `1`-card dense read (`224–456 GB/s`) into `5`-card parallel dense read (`~1,352 GB/s`), lifting decode from `30.8 → 49.2 tok/s` (`+59.7%`).

On Arcane's **homogeneous `2×/4×/6× B70` (`32 GiB`, `596.9 GB/s` each)** pools, however, the baseline is **NOT** single-card-active layer-split — the baseline is **native `TP/EP`** where **every card is already active in parallel with zero duplicated weights**!

---

## 3. Workload A: `NemoChonk-Nano-95B-A7B-Preview` (`UD-Q4_K_XL`, FP16 KV)

**Exact model accounting (`40` blocks, `28` MoE layers × `512` experts, top-`10`):**
- Routed MXFP4 experts: `14,336 × 3.1875 MiB = 44.625 GiB` ([`nemochonk_ops.hpp`](../arcane/src/models/nemochonk_ops.hpp#L101-L115)).
- Non-expert dense trunk + embed/head + KV/scratch: `~5.36 GiB` (`~3.67–4.0 GiB` dense decode weights read every `M=1` step; [`nemochonk-723-gate1-steve-b70s.md`](nemochonk-723-gate1-steve-b70s.md)).
- Active routed experts per `M=1` step: `28 × 10 × 3.1875 MiB = 892.5 MiB/step` (`~1.8–2.0 ms` VRAM read on 1 B70).
- Measured `1× B70` baseline (`long_p1024`, `PREWARM=ram`, `FP16 KV`): **`53.48 tok/s` (`18.70 ms/step`) plain** (`89.8%` expert VRAM hit, `~3.3 ms` PCIe miss + `~8.5 ms` dense + `~1.8 ms` VRAM MoE + `~5.1 ms` MQA/GDP/launch), rising to **`63.97–70.73 tok/s`** with `MqaV2 + MTP-3` ([`nemochonk-1x-wave10.md`](nemochonk-1x-wave10.md)).
- Total resident model (`44.63 + 5.36 = ~50.0 GiB`) fits **100% resident in VRAM** on `2× B70` (`64 GiB`) and `4× B70` (`128 GiB`) with **`0` host PCIe expert misses**.

### Analytical Topology Comparison (`NemoChonk`, `M=1` Plain Decode, Unchanged Weights / FP16 KV)

| Pool | Topology | Exposed Dense Read (`ms`) | Exposed MoE Read (`ms`) | Added Peer RTTs (`ms`) | Misc MQA/GDP (`ms`) | Est. Step (`ms` / `tok/s`) | Duplicated Weights | Lost Expert Slots | Delta vs Best Native |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× B70`** | Native `1×` (VRAM+RAM cache, measured) | `8.5` | `5.1` (`1.8` VRAM + `3.3` PCIe) | `0.0` | `5.1` | **`18.70 ms` / `53.5`** | `0 GiB` | `0` | baseline (`0` helpers) |
| **`2× B70`** | **(a) Native `TP2 / EP2`** (best native) | **`4.3`** | **`1.0`** (`100%` VRAM) | `1.6` (`~40` AR) | `3.2` | **`10.1 ms` / `~99`** | **`0.00 GiB`** | **`0`** | **baseline (best)** |
| **`2× B70`** | (b) Plain resident layer-split (`20/20`) | `8.5` | `1.9` (`100%` VRAM) | `0.04` (`1` hop) | `4.1` | `14.5 ms` / `~69` | `0.00 GiB` | `0` | `-30.3%` vs TP2/EP2 |
| **`2× B70`** | (c) Hybrid row-lent layer-split (`2×`) | `4.4` | `1.9` (`100%` VRAM) | `2.4` (`~60` lend RTT) | `4.1` | `12.8 ms` / `~78` | `+1.84 GiB/card` (`3.67` agg) | `0` (`5.1 GiB` free) | **`-21.2%` vs TP2/EP2** (`+13%` vs plain LS) |
| **`4× B70`** | **(a) Native `TP4 / EP4`** (best native) | **`2.2`** | **`0.6`** (`100%` VRAM) | `2.4` (`~40` AR) | `2.4` | **`7.6 ms` / `~132`** | **`0.00 GiB`** | **`0`** | **baseline (best)** |
| **`4× B70`** | (b) Plain resident layer-split (`10×4`) | `8.5` | `1.9` (`100%` VRAM) | `0.12` (`3` hops) | `4.1` | `14.6 ms` / `~68` | `0.00 GiB` | `0` | `-48.5%` vs TP4/EP4 |
| **`4× B70`** | (c) Hybrid row-lent layer-split (`4×`) | `2.3` | `1.9` (`100%` VRAM) | `3.2` (`~80` lend RTT) | `4.1` | `11.5 ms` / `~87` | `+0.92 GiB/card` (`2.75` agg) | `0` (`17+ GiB` free) | **`-34.1%` vs TP4/EP4** (`+28%` vs plain LS) |

**Key takeaway (`NemoChonk`):** On homogeneous `2×/4× B70`, hybrid row-lent layer-split improves substantially over plain layer-split (`+13%–28%`), **but still loses to native `TP/EP` by `-21%` to `-34%`** because native `TP/EP` parallelizes **both** dense AND MoE (and attention/GDP heads) across all cards simultaneously with zero weight duplication and fewer peer synchronizations. *(Note: if `2× B70` were VRAM-constrained below `50 GiB` — e.g., on `2× 24 GiB` cards — duplicating `1.84 GiB/card` would directly evict `~590` resident experts/card, triggering PCIe misses that wipe out the dense speedup!)*

---

## 4. Workload B: `DeepSeek-V4.1-Flash-1214` (`748B-A16B`, `6× B70 EP6`, FP16 KV)

**Exact measured `6× B70` architecture & headroom ([`model_factories.hpp`](../arcane/src/models/model_factories.hpp#L105-L108), [`deepseek41-wave31-fp4-668-turind8.md`](deepseek41-wave31-fp4-668-turind8.md)):**
- **Already hybrid EP6 + contiguous block owners:** Routed MoE (`64` experts/card × `40` layers) ALREADY runs **EP6 in parallel across all 6 cards**; contiguous block owners (`0-7 / 8-13 / 14-19 / 20-27 / 28-31 / 32-39`) run each layer's MLA + shared experts + dense FFN on one owner card while `5` peers wait.
- **Measured VRAM headroom (`UD-IQ2_XXS`, `--kv f16`, `spec=5`):** `166.69–168.00 GiB` used across `6× 32 GiB`; tightest rank `r5` has **`2.899–3.192 GiB` free** at `16K–256K` (`r0..r4`: `3.61–4.20 GiB` free).
- **Measured live throughput (`spec=5` DSpark, `4.7–5.5 tok/step`):** `120–153 tok/s` (`~35–42 ms/step` at `M=6` verify rows; `~20–24 ms/step` plain `M=1`).
- **Exposed single-owner dense decode weights (excluding MLA KV reads & EP6 routed MoE):** `~4.5–5.5 GiB` across `40` layers (`~6.0–7.0 ms` at `~450 GB/s` sustained single-card GEMV; MLA KV cache stays pinned on the block owner unless KV is also sharded/replicated).

### Analytical Topology Comparison (`DeepSeek-V4.1`, `6× B70`, Unchanged Weights / FP16 KV)

| Topology (`6× B70`) | Exposed Dense Read (`ms`) | Added Peer RTTs (`ms`) | Duplicated Weights (`agg` / `per-rank`) | Headroom Impact on Tightest Rank (`r5`: `2.90 GiB` free) | Est. Net Decode Delta (`M=1` / `spec=5`) | Clears `> 10%` Gate? |
| :--- | ---: | ---: | ---: | :--- | ---: | :---: |
| **(a) Current Native `EP6` + Contiguous Owners** | `~6.5 ms` | `0.0 ms` (baseline) | `0.00 GiB` | `0` (`2.90 GiB` free at `256K`) | baseline | — |
| (b) Plain resident layer-split (no EP6) | — | — | — | **Infeasible** (experts already require EP6; dropping EP6 regresses MoE `~5×`) | severe regression | **NO** |
| (c) **Hybrid Row-Lent Dense on `EP6` (`5` helpers)** | `~1.3 ms` (`-5.2 ms` gross) | **`+3.5–4.5 ms`** (`~80` lend RTTs × `44–56 µs`) | **`+4.17 GiB` agg (`+0.69 GiB/rank`)** | Eats `24%` of `r5` free VRAM (caps multi-slot / `256K` headroom; if VRAM-tight, costs `~47` experts/card) | **`+3%–7%` (`M=1`) / `+2%–4%` (`spec=5`)** | **NO (`< 10%`)** |
| (d) True TP-sharded dense (`QKV/O/shared`) on `EP6` | `~1.3 ms` (`-5.2 ms` gross) | `+3.2–4.2 ms` (`~80` AR) | **`0.00 GiB`** | `0` duplication | `+4%–8%` (`M=1`) / `+2%–5%` (`spec=5`) | **NO (`< 10%`)** |

**Key takeaway (`DeepSeek-V4.1` `6× B70`):**
1. Because `EP6` already parallelizes routed MoE across all `6` cards and `DSpark spec=5` amortizes dense weight reads across `M=6` verify rows (`~4.8–5.5 tok/step`), the gross exposed dense-read win from lending rows across `5` helpers is only `~5.2 ms/step`.
2. Adding `~80` cross-card PCIe Gen4 broadcast+gather round-trips (`~3.5–4.5 ms` at `~26.3 µs` small-transfer floor + sync/launch skew) consumes **`67%–87%`** of the gross dense-read savings!
3. Net speedup is only **`+2%–7%`**, strictly **below the `> 10%` gate**, while burning **`+4.17 GiB` (`+0.69 GiB/rank`)** of precious VRAM headroom on `r5`.

---

## 5. Stage 1 Verdict

- **Verdict: `NO-GO` for homogeneous multi-B70 pools (`NemoChonk 1×/2×/4× B70` and `DeepSeek-V4.1 6× B70`).**
  - On `2×/4× B70` `NemoChonk`, native `TP/EP` strictly outperforms hybrid row-lent layer-split by **`+18%–34%`** with **0 GiB duplicated weights**.
  - On `6× B70` `DeepSeek-V4.1`, `EP6` already parallelizes MoE and `DSpark spec=5` amortizes dense reads; row-lending dense projections yields only **`+2%–7%`** net (`< 10%` gate) after PCIe Gen4 RTT taxes while costing `+0.69 GiB/rank` VRAM.
- **Conditional `NICHE GO` ONLY for heterogeneous mixed-VRAM / mixed-BW pools** (e.g. `1× B70 + N× B50/B60`, matching `inferzero #360`'s `1× B60 + 4× B50` setup) where uniform `TP/EP` cannot run and plain layer-split leaves `N` helper cards idle during `B=1` decode.
