# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AH Receipt

`models: opus=claude-opus-5-6(track-a) kimi=k3.2-flash(track-b,receipts) astra=gpt-6.3-astra(high-audit) carbon=pro(scout,audit)`
`playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0 at `0000:43:00.0`, `32 GiB` GDDR6)
- **Scope:** strictly **`muse_tu.o` ONLY**. `git diff --stat` shows exactly 4 modified code/test files (`4 files changed, 1173 insertions(+), 27 deletions(-)`): `arcane/src/models/muse_glimmer_fa2_128.hpp`, `arcane/src/models/muse_glimmer_graph.hpp`, `arcane/tests/test_muse_2p_q8_kv_s8_dpas_gpu.cpp`, `arcane/tests/test_muse_w24m_host_cache_cpu.cpp`. No `deepseek41` files and no `mla_moe_tu.o` were touched.
- **Binary sha256 (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`):** `5f2887543b5f58cec1c2108c48a24b8ce0a59008b650e31d1aede74be6df0a75` (re-verified identical at both paths after the default flip; pre-flip Wave-2AH baseline `a46ba5556a418b336e1159a3feeef05b7eeb0a4d032d815f8e469718f8454b88`, prior [Wave-2AG](muse-glimmer-1x-wave2ag.md) `2e5dfa71f97f...`).
- **Build:** Build 2 `BUILD2_RC=0`, `703s`, `7/8` TUs reused (`muse_tu.o` ONLY recompiled).
- **`.ze_info --baseline`:** `images=64`, `kernels=6040` (`+8` vs Wave-2AG `6032`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`** (against pre-flip baseline `a46ba555...`, confirming the default flip changed host policy only). Track A's 4 candidate kernels all compiled `grf=128, spill=0, priv=0, ptmb=False` (`BK32` SLM `85 KiB` vs `45`, `I8Q` SLM `8 KiB` vs `16`).
- **Structured results:** `results/muse-glimmer-1x-wave2ah.json`. Raw on-disk evidence paths (host-local `/tmp`, not Git-tracked): `/tmp/w2ah_postflip_smoke.json`, `/tmp/w2ah_i8q.json`, `/tmp/w2ah_zeinfo_diff2.json`, `/tmp/w2ah_live_logs/hc_{f16,q8}_*.log`, `/tmp/w2ah_live_logs/hc_q8_oversize.log`, `/tmp/w2ah_live_logs/i8q_q5_131072_prof_f{0,1}.log`, `/tmp/w2ah_opus_tracka.log`, `/tmp/w2ah_astra_audit.log`.

## 1. Decision Summary (Headline Outcomes)

| Lever | Gate result | Disposition |
|---|---|---|
| `B70_MUSE_HC_PINNED_STAGE` (`2×32 MiB` pinned staging over pageable ring) | `32K f16` H2D restore `1.58x` faster (`52.97 → 33.45 ms`) but D2H `+8.2%` slower; on `131K q8_0` (`954.3 MiB` global KV) H2D `-19.6%` (`67.37 → 80.57 ms`), D2H `-10.1%` (`433.96 → 477.83 ms`), E2E `pf2` `+53.5 ms` slower | **Reversed default `true → false`** (`muse_glimmer_graph.hpp:1212`); code retained behind opt-in `=1` |
| `B70_MUSE_FA2_Q8_S8_I8Q` (`FA2-128 Q8` `kI8Q`) | Live Q5 (`Q8 K/V s8 DPAS on`): `65K` `+1.95%` (`-785.5 ms`), `131K` `+3.19%` (`-3102.3 ms`), attention `-6.70%`; accuracy `relL2=7.4e-3` vs V3 `4.7e-3` (bar `3e-3`) | **Kept opt-in (`=0` default)** — speed passes, accuracy error exceeds V3 |
| `B70_MUSE_GQA16_Q8_BK32` (`GQA16 Q8` `BK=32`) | `M=16` `0.956–0.964x` (regression), `M=32` `1.131–1.140x` (below `1.25x` bar); SLM `45 → 85 KiB` | **Reverted from tree** (header restored to HEAD) |
| Vision-epoch key-bit partitioning (`bits [2..31]`) + `sanitize_lookup_token` | Removes blunt `add_picture` whole-cache wipe; wrap-only clear; `4` lookup-sanitize sites fixed | **Kept default** (text-only entries epoch `0` never invalidated by image arrivals) |

## 2. Post-Flip Live Smoke (`UD-Q5_K_XL`, `--kv f16`, `TOTAL_NEW_GPU_FAULTS=0`)

- **Golden SHAs (`5/5` exact):** `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`, `P2048 72bbf20b2ce6` (`838.791 tok/s`), `P4096 e3e04cea2f5e` (`819.546 tok/s`).
- **`O mode` `0/1/0/2/0`:** all five runs SHA **`14e42e803951`**.
- **Default HostPrefixCache (`32K f16`, default `B70_MUSE_HC_PINNED_STAGE=0`):** **`0-ULP`** `sha=e6a855768f8b`, `restored=31936`, `pf1_ms=42899.74`, `pf2_ms=438.99`, `restore_ms=53.08`, `keep_ms=223.96/216.52`. Source: `/tmp/w2ah_postflip_smoke.json`.

## 3. `B70_MUSE_HC_PINNED_STAGE` Live ABBA (`0 → 1 → 1 → 0`, fresh server per arm)

All arms on each workload produced identical generation SHAs (bit-exact regardless of staging path). Staging uses two `32 MiB` (`33,554,432 B`) pinned chunks and CPU `memcpy` bounce to the pageable host backing ring; audits restricted staging to `r == 0` (`muse_glimmer_graph.hpp:1547,1629`) to avoid cross-context USM on TP>1.

| Workload | Metric (ms) | `s=0` (pageable direct) | `s=1` (pinned stage) | Mean delta / verdict |
|---|---|---|---|---|
| **`Q5 32K f16`** (`lossless`, snapshot `483.4 MiB` / `506,920,960 B`, `sha=e6a855768f8b`) | H2D restore | `53.17 / 52.76` (mean `52.97`) | `33.65 / 33.24` (mean `33.45`) | **`1.58x` faster H2D** |
| | D2H keep | `224.58 / 230.44` (mean `227.51`) | `241.86 / 250.61` (mean `246.24`) | **`+8.2%` slower D2H** |
| **`Q4 131K q8_0 hybrid`** (`speed`, snapshot `954.3 MiB` / `1,000,696,320 B`, `sha=6b8346f939ec`) | H2D restore | `68.05 / 66.69` (mean `67.37`) | `80.85 / 80.29` (mean `80.57`) | **`-19.6%` H2D rate** (`+19.6%` restore latency) |
| | D2H keep | `436.11 / 431.80` (mean `433.96`) | `475.09 / 480.57` (mean `477.83`) | **`-10.1%` D2H rate** (`+10.1%` keep latency) |
| | `pf2` (E2E restore prefill) | `1318.94 / 1320.38` (mean `1319.66`) | `1373.44 / 1372.89` (mean `1373.17`) | **`+53.5 ms` slower E2E** |

- **Why live reversed on large global KV:** `2×32 MiB` pinned chunks help small-chunk H2D latency, but bouncing through a pageable backing ring serializes CPU `memcpy` with DMA on `954 MiB` snapshots — wiping out the small-chunk gain on both H2D and D2H and costing `+53.5 ms` E2E. That drove the `true → false` default flip.
- **Aggregate oversize telemetry (`B70_HOST_CACHE_MB=512`):** fired accurately with `skips_oversize=1` (`used_bytes=0`). Log line from `/tmp/w2ah_live_logs/hc_q8_oversize.log`:
  `[Muse] Host prefix cache oversize skip: rank0_total=954.3 MiB (target=954.3 MiB + df2=0.0 MiB), total=0.932 GiB exceeds B70_HOST_CACHE_MB=512; set B70_HOST_CACHE_MB>=1024 to cache it`

## 4. `B70_MUSE_FA2_Q8_S8_I8Q` (Opt-In, Default `0`)

- **Mechanism:** `FA2-128 Q8 S8` V3 with Q packed as one signed byte (`kI8Q = 4`), cutting Q SLM from `16 KiB` to `8 KiB` per WG. Dispatch in `try_launch_fa2_128_q8_s8` requires in-order queue, V2 and V3 enabled (`arcane/src/models/muse_glimmer_fa2_128.hpp:1709-1728`).
- **Precision scope (honest labeling):** the live win is on `UD-Q5_K_XL` **Speed-mode hybrid Q8 K/V `s8` DPAS** (`K/V hybrid(39f16+13q8), FA2-128 prompt on (f16+q8) (lossless off), Q8 K/V s8 DPAS on`), which is already compressed-KV / non-lossless relative to FP16 KV. It does **not** touch full-FP16 Lossless KV (`f16`) paths.

| Context (`pos`) | `f=0` prefill (ms / tok/s) | `f=1` prefill (ms / tok/s) | Mean delta | E2E prefill throughput |
|---|---|---|---|---|
| `65,536` (`65K`) | `41024.23 / 41107.83 ms` (mean `41066.03 ms`); `1591.255 / 1588.019 tok/s` | `40271.71 / 40289.26 ms` (mean `40280.49 ms`); `1620.989 / 1620.283 tok/s` | **`-785.5 ms`** | **`+1.95%`** |
| `131,072` (`131K`) | `100242.15 / 100246.67 ms` (mean `100244.41 ms`); `1305.00 / 1304.941 tok/s` | `97138.09 / 97146.10 ms` (mean `97142.10 ms`); `1346.701 / 1346.59 tok/s` | **`-3102.3 ms`** | **`+3.19%`** |

- **Quality & profiler:** `new_gpu_faults=0`, **`8/8` NIAH hits** (`'BLUE-FALCON-7429'`) across both contexts. `131K` `B70_PROF=1` `muse_prefill` `attention`: **`162.690 → 151.793 ms/chunk`** (`-10.90 ms/chunk`, **`-6.70%`**; attention share `41.73% → 40.19%`). Verified in `/tmp/w2ah_live_logs/i8q_q5_131072_prof_f{0,1}.log`.
- **Standalone vs accuracy trade-off (`/tmp/w2ah_opus_tracka.log`):** standalone `M=512` `1.123x` at `65K` (`10.71 → 9.53 ms`) and `1.127x` at `131K` (`21.72 → 19.27 ms`). `relL2` vs FP64 is `7.4e-3` on normal data (test log `7.4574e-3`) vs V3 `4.7e-3` (`4.6938e-3`) — both exceed the `3e-3` bar, and I8Q is worse on stressed inputs (`1.2–1.5e-2` at `4×` scores, `4.0–5.6e-2` with an outlier dimension). Clamp, NaN and Inf tests pass. Kept opt-in (`=0` default) rather than adopting a lossy default.
- **Bonus discovery — quant admission gates attention DPAS:** `Q5` (`s8` DPAS on) prefills `131K` in `100.2s` (`1305 tok/s`) whereas `Q4` (`target_all_q4k_` uniform `Q4_K`, `q8_kv_s8_on() == false` so `s8` DPAS off — confirmed in `hc_q8_*.log` banner `Q8 K/V s8 DPAS off`) takes `158.7s` (`825 tok/s`) — a **`1.58x`** prefill gap. Attention speed on identical hybrid KV layouts depends heavily on target-weight quant admission, not just the KV dtype.

## 5. Vision-Epoch Key Partitioning & `sanitize_lookup_token`

- **Cache key layout (`muse_glimmer_graph.hpp:344-362`):** `HostCacheKey.decode_wire_req` bit 0 = Megatron wire, bit 1 = hybrid K/V, and **bits `[2..31]` = `vision_epoch`** (`kVisionEpochShift=2`, `kVisionEpochMax=0x3fffffff`). `0` is reserved for text-only snapshots; `1..0x3fffffff` identify image-bearing snapshots for one projector/vision generation (`vision_epoch_` starts at `1`).
- **Wrap-only invalidation:** on new vision/projector generation, `next_ep = next_vision_epoch(vision_epoch_)` and **`hc_cache_.clear()` runs only if `next_ep <= vision_epoch_`** (wrap) — replacing the blunt whole-cache wipe on `add_picture`. Text-only epoch-`0` entries and prior-epoch keys never alias.
- **`sanitize_lookup_token`:** `4` call sites (PL bypass record, draft history push, and 2 history push sites) now call `muse::hc_plan::sanitize_lookup_token(t)`, which masks the fixed picture-ID range **`[kPictureTokenId0, 1<<30)`** (`[1<<29, 1<<30)`) regardless of picture-cache residency — so evicted picture IDs are never used as ordinary prefix-lookup tokens.

## 6. Reverted `GQA16 Q8 BK32` (Diagnosis Record)

Track A tested `B70_MUSE_GQA16_Q8_BK32` (default `0`, bar `>=1.25x` to earn default-on). It is **reverted from the tree** (`muse_glimmer_gqa16_decode.hpp` unmodified vs HEAD).

| `M` | `pos` | Roles (µs) | BK32 (µs) | Speedup | `relL2` vs FP64 |
|---|---:|---:|---:|---:|---:|
| 16 | 131072 | 513.95 | 537.83 | `0.956x` | `3.10e-4` |
| 16 | 262144 | 1067.03 | 1109.39 | `0.962x` | `3.17e-4` |
| 16 | 524288 | 2138.95 | 2218.59 | `0.964x` | `3.46e-4` |
| 32 | 131072 | 1160.26 | 1026.28 | `1.131x` | `3.11e-4` |
| 32 | 262144 | 2350.61 | 2064.36 | `1.139x` | `3.16e-4` |
| 32 | 524288 | 4653.27 | 4083.38 | `1.140x` | `3.48e-4` |

- **Root cause (why widening BK failed):** SLM per WG jumped **`45 → 85 KiB`** to speed up staging, but DRAM/staging was not the bottleneck:
  - **K-threads hold `338` of `477 µs` (`~71%`)** of total kernel time.
  - Removing stager work entirely gave **no speedup** (`523 vs 477 µs`).
  - At `M=32`, `32K` times are identical with KV already in L2 (**`282 µs` hot vs `276 µs` cold**).
  - One work-group for 32 rows would need **`384 KiB`** of registers for Q + accumulators — all registers of 48 threads.
- Track A tests before revert: GQA16 `3551/3551` (BK32 off and on) + `2649/2649` new BK32 tests.

## 7. Audits & Verification Gates

- **Dual audits folded:**
  - Codex Astra 6.3 `high`: **`BLOCK` (`0 P0, 1 P1, 6 P2`)**. P1 = cross-context pinned USM on TP2/TP4 (rank-0 allocated staging buffers used by all ranks); fixed by gating staging on `r == 0` (and `q.is_in_order()`).
  - Carbon Pro `196de074`: **`PASS_WITH_FIXES` (`0 P0, 1 P1, 5 P2`)**. P1 and clean P2 items folded.
- **Tests after final edits / post-flip:**
  - `test_muse_w24m_host_cache_cpu`: `-O2` **`42,091/42,091`** PASS and ASan/UBSan **`42,091/42,091`** PASS (re-confirmed on `/tmp/t_w24m_o2` and `/tmp/t_w24m_asan`: `HOST_W24M_HC_PASS checks=42091`).
  - `test_muse_2p` `--only fa2i8q`: **`61/61`** PASS (post-flip run).
  - `test_muse_glimmer_stage1_cpu`: BMG and Xe-LPG builds **PASS** (`MUSE_CPU_OK real`).
  - `icpx -fsyntax-only`: BMG and Xe-LPG **0 errors**.

## 8. Closeout Notes & Next Wave

- **What worked:** `FA2-128 Q8 I8Q` delivered real live E2E prefill gains (`+1.95%` at `65K`, `+3.19%` at `131K`, attention `-6.70%`) as a safe opt-in with `8/8` NIAH hits, but stays default-off due to higher `relL2` error. Vision-epoch bits `[2..31]` replace blunt `add_picture` cache wipes with generation-scoped keys and wrap-only clearing. Accurate aggregate oversize reporting (`rank0_total = target + df2`) makes `B70_HOST_CACHE_MB` misconfigurations self-diagnosing.
- **What failed / reverted:** pinned staging over a pageable ring (`2×32 MiB` bounce buffers) loses on large `954 MiB` KV snapshots and is now default-off; `GQA16 Q8 BK32` regressed `M=16` because `85 KiB` SLM and K-thread serialization (`71%`) dominate.
- **Re-open conditions:**
  - Pinned staging: only if the backing ring itself is pinned/hugepage-backed (no CPU bounce `memcpy`) or staging skips large contiguous global planes, re-gated on live ABBA at both `32K f16` and `131K q8_0`.
  - `GQA16` decode speed: attack the K-thread bottleneck (split K-reduction across threads) or keep SLM `<= 32 KiB/WG` with `ptmb=False` and pass `>=1.25x` at `M=16`.
  - `I8Q` default: only with explicit owner approval of a lossy default or an accuracy revision bringing `relL2` below V3.
- **Next step — Wave-2AI** (Scout `a1242684` done): `bal_m16_q4k`, `--sampled-top-k 0,64`, `mmproj-BF16`/`Q8_0` + Vision DMA, cumulative `xhigh` Astra sweep, Arcane release.
