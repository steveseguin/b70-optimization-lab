# Issue #579 — External Lead Screen: Hybrid Output-Row-Lent Resident Layer-Split (`inferzero #360`) on Multi-B70

**Date:** 2026-12-30  
**Host / Scope:** Stage 1 zero-code / zero-weight-download analytical comparison grounded in measured Intel Arc Pro B70 (`BMG-G31`) hardware calibration ([`playbook/hardware/intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md)), current Arcane loader constraints ([`arcane/src/models/nemochonk_tu.cpp`](../arcane/src/models/nemochonk_tu.cpp#L45-L49)), and live Arcane receipts ([`results/nemochonk-1x-wave10.md`](nemochonk-1x-wave10.md), [`results/nemochonk-723-gate1-steve-b70s.md`](nemochonk-723-gate1-steve-b70s.md), [`results/deepseek41-wave31-fp4-668-turind8.md`](deepseek41-wave31-fp4-668-turind8.md), [`results/deepseek41-wave46-speed-705-turind8.md`](deepseek41-wave46-speed-705-turind8.md)).  
**External Lead Evaluated:** `inferzero #360` (`205773d1`, Dec 30 2026) — resident layer-split lending selected dense decode output rows to idle helper cards (`30.8 → 49.2 tok/s`, `+59.7%` on heterogeneous `1× B60 + 4× B50`, duplicating `3.67 GiB` of NemoChonk dense weights).  
**Invariance Contract:** Unchanged model weights, unchanged `--kv f16` lossless contract, strict `> 10%` net decode speedup gate over the **best feasible native multi-GPU topology** on identical hardware.

---

## 1. Measured B70 Hardware Constants Used

| Hardware Parameter (`BMG-G31` Arc Pro B70 `32 GiB`) | Measured Value | Source |
| :--- | ---: | :--- |
| Physical GDDR6 read ceiling (`ro_default`, incompressible PRNG) | **`596.90 GB/s`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §2 |
| Realistic sustained dense `M=1` GEMV read rate | **`~420–480 GB/s`** (`~450 GB/s` nominal) | Tuned Arcane Q8/FP4 GEMV vs `596.9` ceiling |
| Pinned PCIe Gen4 x16 H2D / D2H (`256 MiB`) | **`28.66 / 27.81 GB/s`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Single-peer P2P read / 5-peer fan-in P2P read | **`~20.4 GB/s` / `28.68 GB/s`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Small pinned PCIe transfer latency floor (`4 KiB`) | **`~26.3 µs`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Multi-GPU `SYCL_ESIMD_KERNEL` launch skew (`WG <= 8`) | **`6.46 µs`** | [`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md) §5 |
| Effective peer broadcast+gather RTT per lent dense phase | **`~35–45 µs`** | `~26.3 µs` floor + `6.46 µs` skew + sync |

---

## 2. Why `inferzero #360` Won Big on `1× B60 + 4× B50` — And Why Homogeneous B70 Pools Differ

On a **heterogeneous `1× B60 (24 GiB, ~456 GB/s) + 4× B50 (16 GiB, ~224 GB/s)`** pool (`88 GiB` aggregate VRAM):
- Uniform Tensor Parallelism (`TP5`) is **architecturally awkward / bottlenecked** by the `16 GiB` / `224 GB/s` B50s (non-power-of-two head counts and mismatched card sizes).
- Plain resident layer-split (pipeline parallelism) puts `NemoChonk` resident across all `5` cards, **but at `B=1` decode only 1 card executes at a time** (mostly at `224 GB/s` B50 speed → `30.8 tok/s`), leaving `4` cards (`~900–1,128 GB/s`) completely idle.
- Duplicating `3.67 GiB` of dense decode rows onto the `4` idle helpers turns `1`-card dense read (`224–456 GB/s`) into `5`-card parallel dense read (`~1,352 GB/s`), lifting decode from `30.8 → 49.2 tok/s` (`+59.7%`).

On Arcane's **homogeneous `2×/4×/6× B70` (`32 GiB`, `596.9 GB/s` each)** pools, however, when multi-GPU is built for homogeneous B70s, **native `TP/EP`** parallelizes **all** cards simultaneously with zero duplicated weights (instead of leaving `N-1` cards idle as in plain pipeline layer-split).

---

## 3. Workload A: `NemoChonk-Nano-95B-A7B-Preview` (`UD-Q4_K_XL`, FP16 KV)

**Current Arcane support boundary (critical factual note):**
- [`arcane/src/models/nemochonk_tu.cpp`](../arcane/src/models/nemochonk_tu.cpp#L45-L49) **currently refuses `cards.size() != 1 || num_slots != 1`** (`throw std::invalid_argument("nemochonk requires exactly one GPU and one sequence slot")`).
- Therefore, **`2×/4× B70` NemoChonk native `TP/EP` does NOT exist yet in Arcane**! The `~99` / `~132 tok/s` `TP/EP` rows below are **hypothetical target-architecture projections** for choosing which multi-GPU design to build if NemoChonk multi-GPU is funded, compared alongside the **measured supported `1× B70` baseline**.

**Exact model accounting (`40` blocks, `28` MoE layers × `512` experts, top-`10`):**
- Routed MXFP4 experts: `14,336 × 3.1875 MiB = 44.625 GiB` ([`nemochonk_ops.hpp`](../arcane/src/models/nemochonk_ops.hpp#L101-L115)).
- Non-expert dense trunk + embed/head + KV/scratch: `~5.36 GiB` (`~3.67–4.0 GiB` dense decode weights read every `M=1` step; [`nemochonk-723-gate1-steve-b70s.md`](nemochonk-723-gate1-steve-b70s.md)).
- Active routed experts per `M=1` step: `28 × 10 × 3.1875 MiB = 892.5 MiB/step` (`~1.8–2.0 ms` VRAM read on 1 B70).
- **Measured supported `1× B70` baseline** (`long_p1024`, `PREWARM=ram`, `FP16 KV`): **`53.48 tok/s` (`18.70 ms/step`) plain** (`89.8%` expert VRAM hit, `~3.3 ms` PCIe miss + `~8.5 ms` dense + `~1.8 ms` VRAM MoE + `~5.1 ms` MQA/GDP/launch), rising to **`63.97–70.73 tok/s`** with `MqaV2 + MTP-3` ([`nemochonk-1x-wave10.md`](nemochonk-1x-wave10.md)).
- Total resident model (`44.63 + 5.36 = ~50.0 GiB`) fits **100% resident in VRAM** on `2× B70` (`64 GiB`) and `4× B70` (`128 GiB`) with **`0` host PCIe expert misses**.

**Exact `3.67 GiB` Lent-Row Duplication Accounting (Distinguishing Total Distributed vs Added Extra Copies):**
- If `3.67 GiB` of dense decode projections are split evenly across `N` cards:
  - **`2× B70`:** `3.67 / 2 = 1.84 GiB/card` (`3.67 GiB` total distributed copies across 2 cards). If each card keeps its own `1/2` of its owned layers and duplicates only the remote `1/2` onto the helper card (`(N-1)/N = 1/2`), **added extra copies = `1.84 GiB` aggregate (`0.92 GiB/card`)**; if the full `3.67 GiB` lent slice is duplicated onto both cards, **total duplicated copies = `3.67 GiB` (`1.84 GiB/card`)**.
  - **`4× B70`:** `3.67 / 4 = 0.92 GiB/card` (`4 × 0.9175 = 3.67 GiB` total distributed copies across 4 cards — **not** `2.75 GiB`!). Distinguishing added extra copies: if each owner retains its own `1/4` without duplicating it and sends only the other `3/4` to the 3 helper cards, **added extra copies = `3/4 × 3.67 = 2.75 GiB` aggregate (`0.69 GiB/card`)**, while **total duplicated/distributed copies across all 4 cards = `3.67 GiB` (`0.92 GiB/card`)**.

### Analytical Topology Comparison (`NemoChonk`, `M=1` Plain Decode, Unchanged Weights / FP16 KV)

| Pool | Topology | Exposed Dense Read (`ms`) | Exposed MoE Read (`ms`) | Added Peer RTTs (`ms`) | Misc MQA/GDP (`ms`) | Est. Step (`ms` / `tok/s`) | Lent-Row Footprint (`total distributed` / `added extra`) | Delta vs Measured `1× B70` / Projected `TP/EP` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`1× B70`** | **Supported native `1×` (measured)** | `8.5` | `5.1` (`1.8` VRAM + `3.3` PCIe) | `0.0` | `5.1` | **`18.70 ms` / `53.5`** | `0 GiB` | **measured baseline** |
| **`2× B70`** | *(a) Projected `TP2 / EP2` (not yet implemented)* | **`4.3`** | **`1.0`** (`100%` VRAM) | `1.6` (`~40` AR) | `3.2` | *`~10.1 ms` / `~99` (proj.)* | **`0.00 GiB` / `0.00 GiB`** | `+85%` vs `1×` (best projected target) |
| **`2× B70`** | (b) Plain resident layer-split (`20/20`, proj.) | `8.5` | `1.9` (`100%` VRAM) | `0.04` (`1` hop) | `4.1` | `~14.5 ms` / `~69` | `0.00 GiB` / `0.00 GiB` | `+29%` vs `1×` · `-30.3%` vs proj. TP2/EP2 |
| **`2× B70`** | (c) Hybrid row-lent layer-split (`2×`, proj.) | `4.4` | `1.9` (`100%` VRAM) | `2.4` (`~60` lend RTT) | `4.1` | `~12.8 ms` / `~78` | `3.67 GiB` (`1.84/card`) / `1.84 GiB` extra | `+46%` vs `1×` · **`-21.2%` vs proj. TP2/EP2** |
| **`4× B70`** | *(a) Projected `TP4 / EP4` (not yet implemented)* | **`2.2`** | **`0.6`** (`100%` VRAM) | `2.4` (`~40` AR) | `2.4` | *`~7.6 ms` / `~132` (proj.)* | **`0.00 GiB` / `0.00 GiB`** | `+147%` vs `1×` (best projected target) |
| **`4× B70`** | (b) Plain resident layer-split (`10×4`, proj.) | `8.5` | `1.9` (`100%` VRAM) | `0.12` (`3` hops) | `4.1` | `~14.6 ms` / `~68` | `0.00 GiB` / `0.00 GiB` | `+27%` vs `1×` · `-48.5%` vs proj. TP4/EP4 |
| **`4× B70`** | (c) Hybrid row-lent layer-split (`4×`, proj.) | `2.3` | `1.9` (`100%` VRAM) | `3.2` (`~80` lend RTT) | `4.1` | `~11.5 ms` / `~87` | `3.67 GiB` (`0.92/card`) / `2.75 GiB` extra | `+63%` vs `1×` · **`-34.1%` vs proj. TP4/EP4** |

**Key takeaway (`NemoChonk`):** Because `nemochonk_tu.cpp` is currently `1× B70`-only, any multi-GPU work for NemoChonk on homogeneous `2×/4× B70` should target **native `TP/EP`** (`~99–132 tok/s` projected, `0` duplicated weights) rather than building hybrid row-lent layer-split (`~78–87 tok/s` projected, `-21%` to `-34%` slower than native `TP/EP`).

---

## 4. Workload B: `DeepSeek-V4.1-Flash-1214` (`748B-A16B`, `6× B70 EP6`, FP16 KV)

**Exact measured `6× B70` architecture & headroom ([`model_factories.hpp`](../arcane/src/models/model_factories.hpp#L105-L108), [`deepseek41-wave31-fp4-668-turind8.md`](deepseek41-wave31-fp4-668-turind8.md)):**
- **Already hybrid EP6 + contiguous block owners:** Routed MoE (`64` experts/card × `40` layers) ALREADY runs **EP6 in parallel across all 6 cards**; contiguous block owners (`0-7 / 8-13 / 14-19 / 20-27 / 28-31 / 32-39`) run each layer's MLA + shared experts + dense FFN on one owner card while `5` peers wait.
- **Measured VRAM headroom (`UD-IQ2_XXS`, `--kv f16`, `spec=5`):** `166.69–168.00 GiB` used across `6× 32 GiB`; tightest rank `r5` has **`2.899–3.192 GiB` free** at `16K–256K` (`r0..r4`: `3.61–4.20 GiB` free).
- **Measured live throughput (`spec=5` DSpark, `4.7–5.5 tok/step`):** `120–153 tok/s` (`~35–42 ms/step` at `M=6` verify rows; `~20–24 ms/step` plain `M=1`).
- **Corrected Dense-Read Arithmetic (`1 GiB = 1.073741824 GB` at `450 GB/s` sustained single-card GEMV):**
  - **`2.72 GiB`** exposed single-owner dense weights → `2.72 × 1.07374 / 450 =` **`6.49 ms`** (`~6.5 ms`)!
  - **`4.5–5.5 GiB`** exposed single-owner dense weights → `4.5 × 1.07374 / 450 =` **`10.74 ms`** up to `5.5 × 1.07374 / 450 =` **`13.12 ms`** (NOT `6–7 ms`!).
  - This arithmetic correction is **decision-critical**: whether row-lending or TP-sharding dense projections clears the `> 10%` net decode gate on `6× B70` depends directly on the **actual profiled exposed single-owner dense-projection bytes/ms** in a live `B70_PROF=1` trace!

### Conditional Sensitivity Matrix (`DeepSeek-V4.1`, `6× B70`, Unchanged Weights / FP16 KV)

| Regime (Profiled Exposed Dense Bytes on `6× B70`) | Exposed Dense Read (`1` card @ `450 GB/s`) | 6-Card Parallel Dense Read (`ms`) | Gross Saving (`ms`) | Added Peer RTTs (`~80` lend RTTs) | Net Saving (`ms`) | Est. Net Delta (`M=1` `22 ms` / `spec=5` `38 ms`) | Clears `> 10%` Gate? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| **Lower regime (`~2.72 GiB` exposed)** | `6.5 ms` | `1.1 ms` | `5.4 ms` | `3.5–4.5 ms` | `+0.9–1.9 ms` | **`+4%–9%` (`M=1`) / `+2%–5%` (`spec=5`)** | **NO (`< 10%`)** |
| **Upper regime (`4.5–5.5 GiB` exposed)** | **`10.74–13.12 ms`** | `1.8–2.2 ms` | **`8.9–10.9 ms`** | `3.5–4.5 ms` | **`+4.4–7.4 ms`** | **`+20%–34%` (`M=1`) / `+12%–19%` (`spec=5`)** | **YES (conditional on trace!)** |

*VRAM caveat on `r5` (`2.90 GiB` free at `256K`):* Duplicating `5/6` of `4.5–5.5 GiB` (`+3.75–4.58 GiB` added extra = `+0.63–0.76 GiB/rank`) eats `22%–26%` of `r5`'s remaining VRAM headroom. By contrast, **true TP-sharding of dense projections (`0 GiB` duplication)** captures the exact same gross dense-read speedup (`8.9–10.9 ms` in the upper regime) with **zero VRAM penalty on `r5`** and slightly lower sync overhead!

---

## 5. Honest Stage 1 Verdict

- **NemoChonk (`2×/4× B70`):** **`NO-GO` for hybrid row-lent layer-split on homogeneous B70 pools.** `nemochonk_tu.cpp` currently supports `1× B70` only; if multi-GPU NemoChonk is built for homogeneous `2×/4× B70`, build **native `TP/EP`** (`~99–132 tok/s` projected, `0` duplicated weights) rather than row-lent layer-split (`-21%` to `-34%` behind native `TP/EP`).
- **DeepSeek-V4.1 (`6× B70 EP6`):** **`CONDITIONAL` (NOT unconditional `NO-GO`) — gated on a single live `B70_PROF=1` trace of actual exposed single-owner dense-projection bytes/time.**
  - If actual exposed single-owner dense read time is `~6.5 ms` (`~2.72 GiB`), net gain after `3.5–4.5 ms` PCIe RTT is `< 10%` → **`NO-GO`**.
  - If actual exposed single-owner dense read time is **`10.74–13.12 ms`** (`4.5–5.5 GiB`), net gain reaches `+12%–19%` (`spec=5`) / `+20%–34%` (`M=1`) → **prefer zero-duplication TP-sharded dense projections over row-lent weight duplication** to protect `r5`'s `2.90 GiB` headroom!
- **Heterogeneous mixed-VRAM / mixed-BW pools** (e.g. `1× B70 + N× B50/B60`, matching `inferzero #360`): **`NICHE GO`** where uniform `TP/EP` is infeasible and plain layer-split leaves helper cards idle during `B=1` decode.
