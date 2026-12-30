# Hardware Reference: Intel Arc Pro B70 (Xe2, BMG-G31)

Curated silicon and toolchain ceilings for Intel Battlemage G31 (`BMG-G31`, AOT target `intel_gpu_bmg_g31`). Load this file (or its successor `playbook/hardware/<arch>.md`) alongside the hardware-agnostic `playbook/PATTERNS.md` and `playbook/ANTI-PATTERNS.md` before designing or auditing kernels.

## 1. Identity, Topology & Operating Point

- **Device:** Intel(R) Arc(TM) Pro B70 (`PCI 8086:e223`, subsys `8086:1701`), single card on `steve-b70s` (`0000:43:00.0`, `/dev/dri/card2`, `renderD128`, `xpu-smi` device `0`; `card1` on that host is an unrelated display device — always match PCI BDF, not card index).
- **Compute / memory geometry:** `256` CUs (`32` Xe2 cores), `32,656 MiB` (~`32 GiB`) global GDDR6 memory, up to `128 KiB` SLM per work-group (shared per Xe-core budget — see SLM occupancy law).
- **Software stack (measured node):** Linux `7.0.0-56-generic`, kernel driver `xe`, oneAPI Level-Zero `20.2.0 [1.18.40734+11]` (Unified Runtime over L0 V2), OpenCL `26.44.40734.11`, SYCL compiler `icpx 2026.3.0`, AOT assembler `ocloc 26.44.40734.11`.
- **Clocks & power:** idle `1200 MHz` → locked boost **`2800 MHz`** (`rp0=2800`, `rpe/rpn=400`, power profile `base`/`power_saving`); power cap `power1_cap = 230 W`; measured peak **`206.08 W` card** (`146.03 W` package) at `55 °C` package / `52 °C` VRAM during load. Peak `206.08 W` is a sampled maximum over a short run — the card never hit the `230 W` cap (`0` clock throttling).
- **PCIe link reporting trap:** sysfs `current_link_speed` / `current_link_width` on the GPU endpoint reports **`2.5 GT/s x1`** (virtual bridge/dummy leaf artifact). Real pinned transfers prove **PCIe Gen4 x16** (~`31.5 GB/s` raw, `28.66 GB/s` measured H2D). Never size transfer plans from sysfs link width on this host; measure H2D/D2H.

## 2. Sustained DRAM & Copy Bandwidth (`b70_hw_calib`, 512 MiB, 5 warmup + 20 reps)

Measured on idle card with **incompressible high-entropy PRNG fill** (`murmur/xorshift` `uint32_t`). Physical ceilings for kernel roofline math:

| Operation (`512 MiB` working set) | Median GB/s | Max GB/s | Interpretation |
| --- | ---: | ---: | --- |
| `ro_default` (read-only, default hint) | **596.90** | 599.44 | **Physical GDDR6 read ceiling** (`256 MiB`: `595.35 GB/s`) |
| `ro_streaming` (L1 streaming + L2 uncached) | **593.98** | 597.56 | Best non-default streaming read; `L1H` streaming hint |
| `wo_streaming` (write-only streaming) | **435.21** | 440.40 | **True DRAM write streaming ceiling** (`256 MiB`: `433.29`) |
| `wo_default` (write-only default hint) | 758.66 | 777.25 | **Artifact — write-combining / L2 dirty-line coalescing; NOT a DRAM ceiling** |
| `copy_default` (1R + 1W, default) | **506.03** | 510.57 | Combined read+write throughput (`256 MiB`: `511.53`) |
| `copy_streaming` (1R + 1W, streaming) | 368.48 | 381.85 | Streaming-hint copy pays extra uncached/L1 streaming overhead |
| `triad_streaming` (2R + 1W, streaming) | 351.08 | 355.94 | Streaming triad |
| `sycl_memcpy_d2d` (runtime D2D copy) | **528.46** | 532.60 | Fastest device-to-device copy path (`256 MiB`: `531.20`) |

**Mandatory bandwidth rules:**
- **FlatCCS lossless compression:** repeating or uniform fills (e.g. `seed + gid` patterns) compress ~`2:1` in hardware and report `1,045–1,174 GB/s` — fake `2x` DRAM bandwidth. Always initialize microbenchmark buffers with high-entropy PRNG and treat `596.90 GB/s` read as the physical wall.
- **`wo_default` caveat:** `758.66 GB/s` exceeds physical write capability via write-combining and dirty-line coalescing inside L2. Never use `wo_default` as a write floor; use `wo_streaming` (`435.21 GB/s`) or D2D copy (`528.46 GB/s`).
- **Protocol separation:** an earlier control sweep measured `574.42 GB/s` read and `517.99 GB/s` copy on the same card. Treat protocols separately and do not average them into a single "spec" number.

## 3. Cache Hierarchy & SLM Bandwidth

Measured with cache-sized working sets (read-only vs read-write medians, GB/s unless noted):

| Working set | Regime | Read-only | Read-write / write-only |
| --- | --- | ---: | ---: |
| `4–32 KiB` | **L1 / L0** plateau | `7,903–8,110` (**~`8.1 TB/s`**) | `13,148–13,152` (**~`13.15 TB/s`**) |
| `64 KiB – 16 MiB` | **L2** plateau | `6,901–7,150` | `11,335–11,661` |
| `18–24 MiB` | **L2 upper edge** (**~`24 MiB`** capacity) | `6,823–6,870` | `11,136–11,215` (**~`11.5 TB/s`**) |
| `32 MiB` | Partial L2 spill | `6,122.0` | `10,243.9` |
| `64 MiB` | Partial L2 hit (cyclic reuse) | `5,335.4` | `7,666.7` |
| `128 MiB` | Mostly DRAM | `2,905.7` | `3,377.2` |
| `256 MiB` | Approaching GDDR6 steady state | `731.9` | `1,161.4` (approaching DRAM limits) |
| **SLM** (per-WG `32 KiB`, rotating `256 B` offsets) | Shared local memory | **~`21.14 TB/s`** (read) | **~`9.89 TB/s`** (write-only) |

- **Effective L2 target:** keep hot activation/working tiles `<= 24 MiB` (practically `< 16–24 MiB`) to stay on the `~6.8–7.15 TB/s` read / `~11.3–11.6 TB/s` RW L2 plateau. Cyclic-reuse curves extend partial L2 hits to `64 MiB`, but cold single-pass streaming drops to DRAM (`596.9 GB/s` read).
- **SLM occupancy cliff (proven):** `128 KiB` SLM is the per-Xe-core budget, so keeping SLM `<= 32 KiB/WG` allows 4 resident WGs (`32` SGs/Xe-core at 256-GRF-equivalent, `64` SGs at 128-GRF). Crossing `38.5–85 KiB` SLM/WG drops occupancy and produced a **`4x` slowdown** (`13.36 ms → 52–58 ms`). **Exception for `TH=64` GRF-128 WGs:** one `TH=64` WG already fills all `64` hardware threads per Xe-core at `grf_size<128>` regardless of SLM (up to `128 KiB`), so shrinking SLM to `32 KiB` cannot increase occupancy (Wave-45 `RaggedH64V2Kernel`: `0.66-0.70x` from duplicated K/V packing; `2x`/`4x` groups gave `0.94-1.00x`).
- **SLM barrier cost:** work-group `barrier()` inside a GEMM `K`-loop slows kernels even at tiny SLM footprints (`1.40 → 2.22 ms`, `-37%` on grouped MoE with `64–256` barriers). Use SLM barriers only in epilogues (e.g., SG-split SwiGLU with 2 barriers per M8 tile was `+8.4%` net).

## 4. Compute Peaks & Realistic GEMM/GEMV Sustained Rates

In-register compute peaks at locked `2800 MHz` (`b70_hw_calib`, runtime `b_val`/`c_val` args + device seed loads to defeat constant folding):

| Compute engine / type | Peak rate | Context |
| --- | ---: | --- |
| **XMX DPAS BF16** | **`183.42 TF/s`** | Dense matrix-unit peak |
| **XMX DPAS FP16** | **`183.42 TF/s`** | Dense matrix-unit peak |
| **XMX DPAS INT8** | **`366.84 TOP/s`** | `2x` FP16/BF16 rate |
| **Vector FMA FP32** | **`22.93 TF/s`** | SIMT vector pipe |
| **Vector FMA FP16** | **`40.74 TF/s`** | SIMT vector pipe |

- **Unoptimized memory-backed BF16 XMX GEMM baseline** (`MT=2, NT=2`, no SLM staging — lower bound for naive tile kernels, not tuned Arcane kernels):
  - `2048×2048`: `M=16` `7.04`, `M=256` `64.83`, `M=512` `81.25`, `M=4096` `47.65 TF/s`.
  - `4096×4096`: `M=16` `6.38`, `M=256` `37.71`, `M=512` `41.46`, `M=4096` `51.31 TF/s`.
  - `14336×4096`: `M=512` `40.96`, `M=4096` `51.34 TF/s`; `16384×6656`: `M=16` `9.17`, `M=512` `39.06`, `M=4096` `51.87 TF/s`.
  - **Takeaway:** unstaged XMX tops out near `~40–65 TF/s` on large shapes (roughly `25–35%` of the `183.42 TF/s` XMX ceiling) because global operand loads starve DPAS. Tuned SLM-staged Arcane kernels reach `76–145 TF/s` (`Q8_0_P`/BF16).
- **Naive `M=1` GEMV trap** (`16384×6656`, 1 thread per row issuing `64 B` loads): BF16 `290.4 GB/s` (`750.9 µs`), FP16 `290.1 GB/s`, INT8 `144.6 GB/s` — all **latency/MLP-bound at `~750 µs`**, less than half the `596.90 GB/s` DRAM ceiling. Do not conclude a GEMV is "at hardware limit" from a naive one-thread-per-row baseline.

### Narrow-Head-Dim (`HD=64`) Attention Datapoint (`--kv f16` / Q8 KV, Card 0, Wave-LFM2)

All 8 production kernels (`ExactHd64`, `EsimdFa2Hd64`, `DecodeHd64Split`, `Reduce<true/false>` in both FP16-KV and Q8-KV instantiations) compile at **`grf=128, spill=0, priv=0, ptmb=0`** with whole-image `new_or_changed=[]` and **`0 B` extra graph VRAM** (split partials reuse a dead existing buffer). Standalone cold numbers flush L2; warm numbers reuse cache state.

| Kernel route | Precision / KV contract | Workload | Baseline → new latency | Speedup |
| --- | --- | --- | ---: | ---: |
| `ExactHd64` (striped `group_load`) | **`0-ULP`** vs verbatim `launch_gqa_attn_kernel` | Cold prefill @ 8K / cold decode @ 32K | — | **`11.29×`** cold prefill / **`7.24×`** cold decode |
| `EsimdFa2Hd64<false,32>` (DPAS prefill, `denorm_allow`) | Non-lossless reduction order (FP16 K/V) | Prefill @ 8K | `115.28 → 0.7724 ms` cold; `115.15 → 0.5971 ms` warm | **`149.25×` cold / `192.84×` warm** |
| `DecodeSplit[64]` (`DecodeHd64Split` + `Reduce`) | Non-lossless reduction order, `M`-invariant row bits (Q8 KV) | Decode @ 32K | `7666.86 → 279.56 µs` cold; `7620.65 → 269.25 µs` warm | **`27.43×` cold / `28.30×` warm** |

- **Live 24B (`LFM2.5-24B-A2B-Q8_0`, `--kv f16`, `B70_PROF=1`):** prefill attention `154.338 → 4.2165 ms/step` (`36.60×`, `~30.7% → 1.19%` of wall); decode attention `6.9905 → 2.656 ms/step` (`2.63×`, `~37.1% → 14.3%` of wall). Unprofiled Lossless `P2048` rose `1101.45 → 2593.3 tok/s` (`2.3544×`) prefill and `78.53 → 119.325 tok/s` (`1.5195×`) decode at exact golden SHA parity (`results/lfm25-1x-wave2.md`).

## 5. Launch, Synchronization & PCIe Transfer Costs

| Metric | Measured value | Notes |
| --- | ---: | --- |
| Single empty `submit + wait()` (median) | **`24.48 µs`** (`steve-b70s`) / **`5.91–6.28 µs`** (`steve-TURIND8-2L2T`) | `steve-b70s`: min `21.97`, p90 `24.86`, max `71.21` (`n=200`, `icpx 2026.3.0`, `1.18.40734+11`). `steve-TURIND8-2L2T` Card 4 (`icpx 2026.1.1`): `xe_calib` `5.910 / 6.075 µs` (`26.22` imm/reg), `6.035 / 6.275 µs` (`26.44.40734.8` imm/reg) (`results/ikc-phase0c-wave71.json`) |
| `event.wait()` | **`4.68 µs`** | min `2.45`, p90 `4.96` (`n=100`, `steve-b70s`) — prefer event deps over full queue waits |
| `ext_oneapi_submit_barrier().wait()` | `22.81 µs` | In-order barrier cost ≈ single submit+wait (`steve-b70s`) |
| In-order burst `N=500` host cost | **`2.57 µs/k`** prof-off / **`19.83 µs/k`** prof-on (`steve-b70s`) / **`2.04–2.15 µs/k`** (`steve-TURIND8-2L2T`) | `steve-b70s` (`icpx 2026.3.0`, `1.18.40734+11`, `results/ikc-neo40734-launch-steve-b70s.md`): `19.751 µs/k` anomaly **solved** — `sycl_prof_off` is **`2.566`** (`v2_imm`) / **`1.689 µs/k`** (`v1_reg`), raw L0 is **`1.981`** (`l0_imm`) / **`0.404 µs/k`** (`l0_reg`, `+0.34–0.39 µs/k` prof-on); `sycl_prof_on` and `sycl_prof_on_no_store` both jump to `19.83–19.86 µs/k` (`v2_imm`) / `22.54–22.83 µs/k` (`v1_reg`), matching `zeDeviceGetGlobalTimestamps` = `16.13–16.71 µs/call`. Always measure clean speed with `B70_PROF=0`. `steve-TURIND8-2L2T` (`icpx 2026.1.1`, `results/ikc-phase0c-wave71.md`): `xe_calib` `2.041–2.147 µs/k` |
| GPU inter-kernel gap (queued burst) | **`19.06 µs`** (`steve-b70s`) / **`1.35–1.46 µs`** (`steve-TURIND8-2L2T`) | `steve-b70s` `19.063 µs` vs `steve-TURIND8-2L2T` `xe_calib`/`v2_imm` `1.354–1.458 µs` (`probe_neo40734_launch` also measured `0.208 µs` on `v1_reg` and `0.833–0.938 µs` on `l0_imm`/`l0_reg`) — **do not add burst `µs/k` and GPU gap** (overlapped) |
| Pinned PCIe H2D / D2H (`256 MiB`) | **`28.66 / 27.81 GB/s`** | Near Gen4 x16 practical limit; `64 MiB`: `28.44 / 28.25` |
| Pinned bidirectional aggregate (`256 MiB`, 2 queues) | **`28.24 GB/s`** | `64 MiB` bidir `28.06 GB/s` — full-duplex overlap does **not** give 2× PCIe here |
| Single-peer P2P read — measured 2-card, 1 remote card (hypothesis: `MRd -> CplD`) | **`~20.4 GB/s`** | Real measured W45 Track B timings (`ZE_AFFINITY_MASK=3,5`): FP32 `load_ep_hit<true>` **`20.422 GB/s`**, FP32 `vec4_block` **`20.419 GB/s`**, FP16 `vec8` **`20.345 GB/s`** (`71.4%` of `28.57 GB/s` DMA). Historical W45 single-peer `vec4_block` NO-GO stands |
| 5-peer fan-in P2P read — measured isolated 6-card probe (W46 Probe 46P) | **`28.675 GB/s`** FP32 useful payload | Real measured 6-card 5-peer fan-in (`ZE_AFFINITY_MASK=0,1,2,3,4,5`, `M=512 D=5120 hits=3072 remote=2560`), known remote useful bytes / measured duration: FP32 `load_ep_hit<true>` `1.8284 ms` (`28.675 GB/s`), FP32 `vec4_block` `1.8285 ms` (`28.674 GB/s`, `0.99996x` — permanently closed), FP16 `direct_combine_vec8` `0.9187 ms` (`28.535 GB/s`), MXFP8 `0.5172 ms` (`26.135 GB/s` useful payload; `1.776x` faster from moving fewer wire bytes, not a higher physical PCIe rate) |
| Live `combine` ratio — derived estimate, Balanced (W44 replay) | **`26.61 GB/s`** (**derived estimate**) | Effective return-payload rate estimate under the even-5/6 routing assumption from W44 replay source counters (`b095947ca93c26d7`): `exchangeMiB × 2^20 × (5/6) / combine_s / 10^9` (`8557.7 × 2^20 × (5/6) / 0.281 / 10^9 = 26.61150 GB/s`). NOT independently measured 5-peer PCIe throughput or DMA utilization |
| Live `combine` ratio — derived estimate, Lossless (W44 replay) | **`18.11 GB/s`** (**derived estimate**) | Same derived estimate under the even-5/6 routing assumption from W44 source counters (`16619.4 × 2^20 × (5/6) / 0.802 / 10^9 = 18.10755 GB/s`), NOT independently measured 5-peer PCIe throughput or a measured per-lane `load_ep_hit<true>` drop |
| Pageable PCIe H2D / D2H (`256 MiB`) | `21.36 / 11.35 GB/s` | `64 MiB` D2H pageable `11.55 GB/s`; pageable D2H is half pinned speed |
| Small pinned transfer latency floor | `~26 µs` at `4 KiB` | `4 KiB` `0.156 GB/s` (`26.3 µs`), `256 KiB` `7.89 GB/s` (`33.2 µs`), `1 MiB` `17.1 GB/s` |

- **P2P rate separation & open causal hypotheses (#701):** The measured 2-card 1-peer rows, the measured W46 isolated 5-peer Probe 46P row, and the two derived W44 live `combine` estimates above are different evidence classes — none of them is the separate directed-link DMA calibration (`28.56-28.57 GB/s` symmetric across 30/30 links, or pinned H2D `28.66 GB/s`). In the W44 counters, `ep exchange` accounts all plan hits (including local outputs; actual remote fraction varies by owner/rank) and excludes pulls, while `combine` includes local reads/arithmetic/stores and warmup + timed diagnostic samples (and can be synchronous wall duration or deferred GPU event time). Both the single-responder PCIe Non-Posted `MRd -> CplD` read completion-cap mechanism (~`20.4 GB/s` cap per responder) for the 1-peer plateau and the contention/overlap explanation for why live Lossless combine trails isolated Probe 46P are **unconfirmed hypotheses** pending per-owner/per-peer dtype-exact remote-byte counters (excluding local/shared rows and pulls) or PCIe transfer traces. All historical W45 single-peer and `TH=64` SLM NO-GO conclusions remain intact.
- **6-card host Card-0 clock observation (`0000:03:00.0`):** Observed `cur_freq=2400 MHz` (`max_freq=2800 MHz`, `275 W` cap, `24 C`) vs `2800 MHz` on Cards 1-5 (`vectorTF=17.06` vs `22.22 TF/s`). Do not modify sysfs automatically; account for Card 0 when interpreting EP6 skew.

- **Design implications:** with profiling OFF (`B70_PROF=0`), a standalone decode step with `100` serialized small kernels pays `~0.17–0.26 ms` host submit overhead in SYCL (`v1_reg` `1.689 µs/k` / `v2_imm` `2.566 µs/k`) or `~0.04–0.20 ms` in raw Level Zero (`l0_reg` `0.404 µs/k` / `l0_imm` `1.981 µs/k`). Only with `B70_PROF=1` does per-event `zeDeviceGetGlobalTimestamps` (`16.1–16.7 µs/call`) inflate `100` SYCL kernels to `~1.98–2.28 ms` (see `results/ikc-neo40734-launch-steve-b70s.md`) — still fuse aggressively on single card, but never size launch floors from `B70_PROF=1` numbers. Pin host staging buffers and batch transfers `>= 16 MiB` (`>= 27.4 GB/s`); avoid pageable D2H on hot paths and budget `~26 µs` fixed latency per tiny PCIe round trip.
- **TP > 1 multi-GPU launch skew:** NEO IOH `pthread_rwlock_wrlock` inside `SYCL_ESIMD_KERNEL` launch scales badly with work-group size: `WG=8` → `6.46 µs` skew, `16` → `13.15 µs`, `32` → `45.31 µs`, `64` → **`157.46 µs`** (`24.4×` cliff). **Rule:** all hot decode ESIMD launches on TP > 1 must use **`WG <= 8`** (`docs/XE2_BMG_HARDWARE_LAWS.md`).

### `xe` Driver / Reclaim Incident & Kernel Self-Recovery: `kcompactd0` userptr Compaction + GuC `g2h_read` Lockup (Linux `7.0.0-56-generic`, 2026-12-28)

Measured host incident on `steve-b70s` (Card 0 `0000:43:00.0`, Linux `7.0.0-56-generic`, `xe` driver, oneAPI Level-Zero `20.2.0` / `1.18.40734+11`) during NemoChonk `warm_os_cache` (`B70_NEMOCHONK_PREWARM=0`) qualification; full wave receipt: [`results/nemochonk-1x-wave4.md`](../../results/nemochonk-1x-wave4.md).

- **Trigger context — distinguish `MemFree` from `MemAvailable`:** the engine memory-maps **`44.62 GiB`** of MXFP4 experts from file-backed storage plus repeated page faults during a multi-prompt `warm_os_cache` run. At fault time `MemFree` (`free` RAM) read only **`1.4–2.6 GiB`**, while **`MemAvailable` was still `~109–111 GiB`** — the OS page cache held **~`109 GiB`** of reclaimable model-file pages. The host was **not** short of reclaimable memory (`MemAvailable` ~109–111 GiB on a ~117 GiB host), but low free watermark alongside ~`109 GiB` of page cache drove aggressive **`kcompactd0`** compaction/migration of pages backing GPU userptr mappings during active GPU execution. This signature differs from the older idle/GuC-only lockups: reclaim MMU-notifier invalidation collided with GuC command/pagefault transport and BCS DMA.
- **Observed hang & fault chain:**
  - Reclaim/compaction stack: `kcompactd0` → `try_to_migrate_one` → `__mmu_notifier_invalidate_range_start` → **`vma_userptr_invalidate`** → **`xe_vm_range_tilemask_tlb_inval`** (`[xe]`). A `b70_engine` thread was left stuck in uninterruptible sleep (`Dl`) inside `vma_userptr_invalidate` waiting on `xe` VM/TLB lock progress.
  - Copy-engine page fault (`06:12:01` kernel log): `xe 0000:43:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -EFAULT` with **`EngineClass: 3 bcs`** (`EngineInstance: 0`, `FaultLevel: 1`) — BCS copy-engine access to a userptr/file-mapped address invalidated or unmapped during the window.
  - CPU hard lockup: `watchdog: BUG: hard lockup` on a CPU inside **`xe_guc_ct_fast_path` → `g2h_read` → `memcpy_fromio`** (MMIO reads spinning on the GuC G2H buffer with IRQs/preemption disabled), with `xe_guc_pagefault_handler` activity on the stack — consistent with GuC pagefault/command handling contending with the stalled userptr TLB invalidation. During peak wedge, `systemd` (`PID 1`) was reported blocked in `synchronize_rcu`.
  - **Campaign fail-fast worked:** the runner's kernel-journal guard detected new GPU fault lines, stopped all new launches immediately and aborted (`WAVE_NC4_PASS=0`, `runs=20/28`; `TOTAL_NEW_GPU_FAULTS=None` in that aborted file only because the journal query itself stalled). All 20 completed runs before the abort had exact token SHA parity — this was a driver/reclaim event, not a model arithmetic divergence.
- **Self-recovery at `06:12:01` (no reboot required, taint persists):** contrary to an early assumption that the `Dl`/`synchronize_rcu` hang always forces an immediate reboot, the `xe` driver **completed its own fault recovery at `06:12:01`** (~10 minutes after the initial `06:01:57` stall and shortly after the last pre-recovery check): the driver **deleted its own device coredump**, all `D`/`Z` processes cleared, host load average dropped to `0.12`, and SSH/compute returned. The kernel stayed tainted with **`taint=16384`** (`TAINT_SOFTLOCKUP`) for the remainder of that boot. Never manually delete a device coredump before evidence is saved (`AGENTS.md` rule); here cleanup was performed by the driver itself. A future incident whose `D`/`Z` tasks and `PID 1` wedge do *not* clear on a bounded observation window still requires the documented escalation path and an owner-authorized reboot rather than blind retries.
- **Post-recovery gate & bounded verification before resuming:** follow `AGENTS.md` and [`docs/host-stability-and-fault-diagnosis.md`](../../docs/host-stability-and-fault-diagnosis.md) (one fault does not end the session; run one bounded health probe, save evidence, never loop retries) and [`docs/local-ops.md`](../../docs/local-ops.md). On this boot the bounded probe confirmed `sycl-ls` Level-Zero (`level_zero:0`) and OpenCL (`opencl:0`) online and standalone GPU tests passing — including `test_nemochonk_mtp_gpu` **`275/275`** with **`0`** new GPU faults. Only after that probe passed did the clean campaign rerun, which completed **`warm_os_cache` `28/28` with `TOTAL_NEW_GPU_FAULTS=0`** and **`PREWARM=ram` smokes 3/3 (13/13 checks) with `0` faults and `0` MiB swap growth**. The kernel remained tainted `16384` (cosmetic flag until an owner-authorized reboot; no reboot was required for correctness).
- **Validated software mitigations applied (no sysctl or driver-parameter writes):**
  1. **Eliminate direct file-backed F32 H2D (`Loader::floats()` staged upload):** all F32 graph tensors upload through `DeviceContext::upload_bytes_staged` (`arcane/include/runtime/device.hpp`) in bounded **`16 MiB`** anonymous host staging chunks — `memcpy` into staging → `q.memcpy` → **`q.wait()`** → `release_pages` — with zero direct GGUF file-mapping F32 DMA left in `nemochonk_graph.hpp`. Armed `DrainOnError` guards keep host staging vectors alive until all queued copies complete, even if construction throws. Expert/drafter packing likewise stages through host memory (`pack_mtp_experts`) and synchronizes before buffer reuse.
  2. **Bounded staging + warm page faults outside timed steps (`--stage-mb 64`):** pass `--stage-mb 64` (`B70_NEMOCHONK_STAGE_MB=64`, validated integer `8..4096`, recorded and cross-checked in receipt/record env) and run **untimed, fault-checked per-OOD-prompt warmups** before timed `warm_os_cache` ABBA blocks so initial file-backed page faults happen outside timed candidate runs. Record `MemAvailable` per run (clean runs here started with ~`110.8 GiB` available).
  3. **Separate regimes & keep owner gates intact:** keep `PREWARM=ram` (anonymous RAM + `POSIX_FADV_DONTNEED` + `direct_dma=1`) separate from `PREWARM=0` OS-page-cache regimes — never average them or treat a `PREWARM=ram` DMA qualification as permission for `direct_dma=1` on file-backed `mmap`. Do **not** change `vm.min_free_kbytes`, `vm.watermark_scale_factor`, `vm.compaction_proactiveness`, `kernel.hardlockup_panic` or `/sys/module/xe/parameters/*` without explicit owner approval; any future kernel/driver mitigation is one lever per boot, measured after a clean baseline.

## 6. Toolchain Ceilings & Compiler Laws (`icpx 2026.3.0` / `ocloc 26.44.40734.11`)

Verified against oneAPI `2026.3` ESIMD headers (`memory.hpp`, `math.hpp`) and AOT builds on BMG-G31.

### Canonical compile flags
- SYCL AOT production / calibration flags: `-fsycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31` (`arcane/scripts/build.sh`, `b70_hw_calib`). Zero C++ warnings (`-Wall -Wextra`) is a hard merge gate.

### GRF and work-group ceilings
- **`grf_size<256>` is capped at `128` on ESIMD — NOT an `ocloc`/IGC-wide cap:**
  - **`icpx 2026.3.0` ESIMD:** `SYCL_ESIMD_KERNEL` ignores `sycl::ext::intel::experimental::grf_size<256>` and compiles at **`grf_count: 128`** (`8,192 B` GRF space per thread; verified side-by-side control `esimd_grf256.so`: `grf_count: 128`, `2,624 B` spill + `PTMB scratch 2,624 B`). Live state above 128 GRFs spills to private memory or per-thread buffers.
  - **Direct OpenCL C via `ocloc 26.44.40734.11` (GO):** compiling register-heavy `M=64, N=128, K=128` FP16 XMX DPAS (`dpas_m64.cl`, `144+` GRFs live) directly with `-cl-intel-256-GRF-per-thread`, `-cl-intel-256-GRF-per-thread -ze-opt-large-register-file`, OR `-cl-intel-enable-auto-large-GRF-mode` **all emit `grf_count: 256`** (`4` EU threads, **`0 B` spill, `0` private, `PTMB=false`**), versus default / `-cl-intel-128-GRF-per-thread` (`grf_count: 128`, `5,504 B` spill, `PTMB scratch 8,192 B`). *(Automation subtlety: `ocloc` emits spill warnings on **stdout**, with stderr empty!)*
  - Prefer `grf_size<128>` for memory-bound ESIMD kernels (`64` threads/Xe-core gives ~`2×` latency hiding vs `32` at 256 GRFs); reserve direct OpenCL C `256-GRF` for compute-bound XMX DPAS kernels that spill at 128 GRFs.
  - Audit rule: ESIMD spills do **not** always appear under `spill_mem_size` in `.ze_info`. Check `ocloc` **stdout + stderr** (`Spill memory used` / `spilled around`), `.ze_info` (`spill_mem_size`, `private_mem_size`, `scratch_size`) **and** raw ELF YAML `per_thread_memory_buffers` (`ptmb=False`). Shipping bar: `0` spills, `0` priv, `ptmb=False` (`grf=128` for ESIMD; `256` allowed for direct OpenCL C when proven faster).
- **ESIMD `WG <= 64` work-items:** BMG-G31 runtime rejects ESIMD work-groups above `64` work-items (`Total number of work-items in a work-group cannot exceed 64 for this kernel`) — `WG=128` compiles with `0` spills but fails at launch. Always `static_assert(WG <= 64)` (or enforce in host dispatch).
- **ESIMD `gather` max legal `VS <= 8` (`d32x8`):** The oneAPI front-end accepts `es::gather<float, 256, 16>` (`VS=16`), passing SPIR-V, but IGC dies in `GenXLoadStoreLegalization` (`lsc_load.ugm (M1, 16) d32x16`: SLM/UGM only supports vector sizes `1, 2, 3, 4, and 8`, max `8` registers per message). Max legal SIMD16 FP32 gather on BMG-G31 is **`es::gather<float, 128, 8>`** (`d32x8`, `8` GRFs, `32 B`/lane; confirmed Wave-46B).

### `es::reduce` operator restriction
- `esimd::reduce<T0>(v, op)` in `math.hpp` implements **only `std::plus<>` and `std::multiplies<>`**. For any other functor (`std::minimum`, `std::maximum`, custom lambdas) the `if constexpr` chain has no `else`: `retv` is left uninitialized and execution falls off the end without a return (undefined behavior).
- Use `es::hmin` / `es::hmax` for min/max reductions, or explicit pairwise scalar/SIMD folds with a fixed tree order.

### `lsc_load_2d` / `lsc_store_2d` alignment, block & surface bounds
Verified from `check_lsc_block_2d_restrictions` (`memory.hpp`, oneAPI 2026.3):
- **Width & row alignment:** block width in bytes `sizeof(T) * BlockWidth` must be a multiple of **4 bytes** (DWORD). For standard loads, row block span `BlockWidth * NBlocks * sizeof(T) <= 64 B` (`64` bytes per block row).
- **Block height & NBlocks (non-transposed load):** `BlockHeight <= 32`; `NBlocks` power of two `<= (sizeof(T) == 1 ? 4 : 8 / sizeof(T))`; total requested block bytes `GRFByteSize = BlockWidth*BlockHeight*NBlocks*sizeof(T) <= 2048 B`. GRF row pitch is padded up to next power of two and block pitch to a `64 B` multiple — prefer power-of-two `BlockWidth` so vector lane count matches intuition.
- **Store (`lsc_store_2d`):** `NBlocks == 1` only, `BlockHeight <= 8`, total store payload `<= 512 B`.
- **Transposed (`Transposed=true`):** `u32`/`u64` elements only, `NBlocks == 1`, cannot combine `Transposed` with `Transformed`; `u32` height `1..32`, `u64` height `== 8`, width limits per VISA 2D block transpose.
- **Transformed (VNNI):** `u8` or `u16` only; `NBlocks` power of two `<= 4`; `BlockHeight * sizeof(T) >= 4` and `BlockHeight <= 32`; `BlockWidth * sizeof(T)` in `[4, 16] B` and `BlockWidth * NBlocks * sizeof(T) <= 64 B`.
- **Runtime surface descriptor is MINUS-1 encoded:** `SurfaceWidth` = row width in **bytes minus 1**, `SurfaceHeight` = height in **rows minus 1**, `SurfacePitch` = pitch in **bytes minus 1** (e.g. `width = K*2u - 1u, height = Mpad - 1u` in `muse_glimmer_exact_team.hpp`). Passing unpadded `height` instead of `height-1` unbounds row clipping and reads/faults past narrow tail panels (see Wave-39 `height=15` bounded-panel fix). Out-of-range surface columns are zero-filled, not arbitrary padded lanes.
- **Multi-block X stepping:** with `NBlocks > 1` (e.g. `<uint32_t, 8, 8, 2>`), `lsc_load_2d` steps the second block along `X` by the block span — guard `K` divisibility so the second block stays inside the row (`NBlocks=2` 8×u32 requires `K%32 == 0` in `ExactTeam`, `K%256 == 0` on unaligned sub-tiles as implemented).

### IGC arithmetic, NaN & memory-promotion traps
- **IGC `mad` quiet-NaN commutativity:** IGC `mad` only accepts the accumulator in its fixed operand slot and swaps multiplicative/additive operands or commutes multiplicands to place it there. When two NaNs collide, the surviving quiet-NaN **sign/payload** (`0x7fc00000` vs `0xffc00000`) can flip. Finite, Inf and signed-zero values are unaffected. Do not assert `memcmp` equality on unconstrained NaN payloads across different `mad` operand orders; test finite/Inf/signed-zero bitwise and count NaN-payload diffs separately.
- **Signed zero:** FMA/SIMD cancellation or subnormal underflow can emit `-0.0f` where a reference `acc + (+0.0f)` bias yields `+0.0f`. Canonicalize FP32 outputs with unconditional `+ 0.0f` on **every** output path (never `if constexpr (Mode != 0)` gated) when matching a canonicalized reference; conversely, preserve `-0.0f` when matching an uncanonicalized reference (`acc * inv`).
- **ESIMD VC contraction, denormals & scalar SLM alignment:** VC can contract separate `mul` and `add` into `mad` even under `-ffp-contract=off` (breaking `0-ULP` vs SPMD `mul+add`) — emit inline vISA `mul (M1, 16)` for rounded-once products. ESIMD flushes denormals unless decorated with `[[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", fp_mode::round_to_nearest | fp_mode::denorm_allow)]]`. `es::slm_block_store<float, 1>` defaults to **16 B alignment** (`OperandSize::OWORD`); always pass `es::properties{es::alignment<4>}` for 4-byte-strided scalar SLM stores.
- **`joint_matrix` in `struct`:** wrapping `sycl::ext::oneapi::experimental::matrix::joint_matrix` inside a `struct` fails IGC compilation with `__spirv_AccessChain call 1st argument must be pointer to target extension type`. Declare `MatA`/`MatB`/`MatC` as direct local variables accessed via `if constexpr` lambdas.
- **Runtime-indexed local arrays:** indexing `float acc[8]` with a runtime variable promotes the whole array to `__private` memory (thousands of bytes scratch per thread). Use compile-time `if constexpr` / `integral_constant` indices or `simd<float, N>` with compile-time `.select<>`.
- **DPAS `xmx::dpas<8,8>` input width:** BF16 DPAS `<8,8>` consumes `256` `bf16` weights and `128` `bf16` activations per fragment; pack weights VNNI-style (`lsc_load_2d` VNNI transform or pre-repacked VNNI tiles) and keep FP16-cast `Q` clamped in sparse attention so outlier logits cannot overflow FP16 before DPAS.
- **SPIR-V subgroup shuffle/broadcast suppresses IGC `RetryManager` across the device image:** On `icpx 2026.3.0 / ocloc 26.44.40734.11` with `-fsycl-device-code-split=per_source`, calling `sycl::select_from_group`, `sycl::group_broadcast`, or `sycl::shift_group_left` in **any one kernel** suppresses IGC `RetryManager` recompilation/private-memory promotion for **other kernels in the same SPIR-V image** — observed as `1152 B` (`Lfm3RopeQkRegKernel<16,4>`), `8192 B` (`<32,8>`) and `2048/5376 B` (`Lfm3SwaRing512GqaAttnKernel`) spills on source-unchanged kernels. `sycl::reduce_over_group` (`plus`/`maximum`) and `sycl::exp` do **not** trigger it. Use uniform SLM or L1-cached global reads instead, and gate on whole-image `.ze_info --baseline` (`new_or_changed == []`, unchanged `spills`/`private_kernels`/`thread_buffer_kernels`), not just the new kernel's metrics. (See *Re-open when* in `playbook/ANTI-PATTERNS.md`.)
- **Intel NEO `1.18.40734` per-process `< 32 MiB` BO retention on `urUSMFree` / `urContextRelease`:** On `libze_intel_gpu.so.1.18.40734`, freeing USM allocations `>= 32 MiB` returns VRAM immediately to Xe KMD (Wave-H1B Qwen3-4B `PARK`: KV cache `-2,238 MiB` freed immediately, `4,869 → 2,631 MiB`), whereas freed `< 32 MiB` allocations (per-layer `2–14 MiB` weight tensors) stay `drm-resident-vram0` in the process's DRM BO reuse cache until process exit — **even with `485/485` `urUSMFree`, `1/1` `urContextRelease`, `UR_L0_DISABLE_USM_ALLOCATOR=1`, `EnableDeviceUsmAllocationPool=0`, and `ExperimentalUSMAllocationReuseCleaner=0`**. Memory stays flat across repeated park/unpark cycles (`2,631/2,634/2,632 MiB` parked; `44 MiB` on exit), confirming no leak, and remains resident across co-resident processes (`A_parked+B_loaded=7455`, `after_B_exit=2631`). To reclaim parked weight VRAM within a live process, pack weights into contiguous `>= 64 MiB` device slabs.
- **Mesa `25.2.8` ANV Vulkan on BMG-G31 (`0000:43:00.0`, `vendor=0x8086`, `device=0xe223`, API `1.4.318`, driver `0x6402008`, `timestampPeriod=52.0833 ns`):**
  - `VK_KHR_pipeline_executable_properties` exposes 12 `UINT64` stats including **`Spill Count`**, **`Fill Count`** (instruction counts), and **`Scratch Memory Size`**, with **no spill-bytes statistic** — never map `Spill Count` or `Scratch Memory Size` to `spill_bytes`; report `spill_bytes: null/unsupported` honestly.
  - Querying `VK_EXT_pci_bus_info` requires instance `apiVersion >= 1.1` and `VK_KHR_get_physical_device_properties2` enabled (otherwise ANV reports `0000:00:00.0`).
  - Spec-compliant pipeline stats capture requires chaining `VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR { .pipelineExecutableInfo = VK_TRUE }` on `VkDeviceCreateInfo.pNext` and setting `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` on `VkComputePipelineCreateInfo.flags`.
- **ESIMD free-function `.ze_info` ABI & `sycl-post-link` split (`icpx 2026.3.0` + `ocloc 26.44.40734.11`, Wave-IKC1C):**
  - Without `-fsycl-device-code-split=off`, `sycl-post-link` splits ESIMD free-function kernels into separate `.spv`/`.zebin` images grouped by `work_group_size<1, WK>` (plus a separate image for any pulled-in Tier A functor kernels). Pass `-fsycl-device-code-split=off` to emit all free-function kernels into a single `.zebin` (`all48.zebin`: 82/82 kernels `0` spill/priv/ptmb).
  - Observed `.ze_info` payload layout differs from older v0 ESIMD free-function images: **1 implicit arg** (`private_base_stateless` at offset `0`, `8 B`; NO `local_size`), explicit args starting at offset `8`, `required_work_group_size: null` (SPIR-V still encodes `(WK, 1, 1)`). Always verify `.ze_info` payload offsets against real `ocloc` output rather than reusing synthetic mocks from another kernel family.
  - Small-K (`K=256, 512`) `lsc_load_2d` Q8P scale surfaces (`16 B`/`32 B` pitch) executed bit-exactly (`max_abs=0.0`, `rel_l2=0.0`, `0` faults) on BMG-G31 silicon in Wave-IKC1C; cross-driver/future-gen qualification still applies.

## 7. Sources & Cross-References

- Primary hardware calibration receipts: `data/inference-results/hardware/intel-b70-230w-20261227/README.md` and `b70_hw_calib.json` (committed via `fe1ec3ef8d`, Dec 27 PRNG protocol; matching raw validation notes at `/home/steve/.gemini/antigravity/scratch/mlb-b70-validation/results_pkg/NOTES.md`).
- Model-based profiling budgets, 84 link probes and EP6 stage gaps: `data/inference-results/README.md` (`fe1ec3ef8d`).
- Compiler/IGC laws and multi-GPU launch skew: `docs/XE2_BMG_HARDWARE_LAWS.md`; production flags: `arcane/scripts/build.sh`.
- Live kernel evidence: `results/muse-glimmer-1x-wave2ad.md`, `results/muse-glimmer-1x-wave2ae.md`, `results/qwen4-wave40.md`, `results/qwen4-wave41.md`, `results/qwen4-wave42.md`, `results/lfm25-1x-wave2.md`.
- Portable playbook: `playbook/PATTERNS.md` and `playbook/ANTI-PATTERNS.md` (link to this file via `playbook/hardware/intel-bmg-g31.md` for all silicon numbers).
