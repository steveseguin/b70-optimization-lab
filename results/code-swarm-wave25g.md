# Code-Swarm Benchmark Report — Wave-25G (Inkling-2-Mini Wide `Q8_0` KV + `s32` + `_MAX_LEADER_STREAK=24`)

- **Model:** `Inkling-2-Mini-UD-IQ4_XS` (`6×` Intel Arc Pro B70, `ctx=16384`, `B70_WIDE_PREFILL_CHUNK=512`, `B70_HOST_CACHE=1`, `B70_HOST_CACHE_LCP=1`, `B70_INK_WIDE_HOST_CACHE=1`)
- **Installed Binary SHA-256:** `ca140180ac45dba3ad0cfa3d82ba23b6ebd2c703948d0f5bfe87e06fcb52e7c5` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine`)
- **ELF `.ze_info` Audit:** `images=61`, `kernels=4840` (`+38` new zero-spill `swa_relpe_q8` kernels), `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33`, `new_or_changed=[]`
- **Track B Commit:** `e919df437c` (`_MAX_LEADER_STREAK=24` + strict-prefix cache protection in `inkling2_wide.hpp::save_slot_snapshot`)
- **Build Hygiene:** `model_factories.hpp` kept untouched (Q8 KV passed via `B70_INK_WIDE_Q8_KV`), keeping the build isolated to `inkling2_tu.o` + `b70_engine_main.o` (`7/8` TUs reused).
- **Machine-Readable Data:** [`results/code-swarm-wave25g.json`](code-swarm-wave25g.json)

---

## 1. Headline 6× B70 Results (`W25A → W25C → W25F → W25G`)

| Config (`6×1`, `ctx=16384`) | Workload | C | Peak VRAM/card | Out tok/s | Steady tok/s | Prefill tok/s | Cache Hit % | Hit tok/s | Tasks/min | TTFT p50/p95 ms | ITL p50/p95 ms | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s32` Balanced/Speed `q8_0`** | `shared_prefix` 2K | 96 | **`29.40 GiB`** | **`1371.0`** | **`1769.4`** | **`28412.1`** | **`76.1%`** | **`21626.0`** | **`321.3`** | **`6624/8414`** | 37.3/39.7 | 0 | 0 |
| **`s32` Balanced/Speed `q8_0`** | `shared_prefix` 2K | 48 | `29.40 GiB` | `929.0` | `1122.0` | `14081.0` | `57.6%` | `8110.2` | `217.7` | `4093/6773` | 25.0/27.2 | 0 | 0 |
| **`s32` Balanced/Speed `q8_0`** | `independent` 2K | 96 | `29.40 GiB` | `796.3` | `1472.2` | `9956.5` | `0.0%` | `0.0` | `186.6` | `18809/20749` | 39.0/41.1 | 0 | 0 |
| **`s32` Balanced/Speed `q8_0`** | `independent` 2K | 48 | `29.40 GiB` | `702.3` | `1002.5` | `9888.5` | `0.0%` | `0.0` | `164.6` | `9781/10689` | 26.5/28.0 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `shared_prefix` 2K | 96 | **`23.66 GiB`** | **`1133.0`** | `1488.6` | **`19884.4`** | **`66.6%`** | `13245.0` | `265.5` | `8391/11545` | 37.7/40.1 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `shared_prefix` 2K | 48 | `23.66 GiB` | **`996.6`** | `1226.8` | `16257.0` | `63.2%` | `10267.5` | `233.6` | `3738/5900` | 24.9/27.4 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `shared_prefix` 2K | 16 | `23.66 GiB` | `596.8` | `794.1` | `11653.0` | `27.8%` | `3236.2` | `139.9` | `2544/2656` | 16.1/17.0 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `independent` 2K | 96 | `23.66 GiB` | `807.3` | `1497.5` | `10128.2` | `0.0%` | `0.0` | `189.2` | `18822/20581` | 38.8/40.9 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `independent` 2K | 48 | `23.66 GiB` | `716.4` | `1066.2` | `10021.1` | `0.0%` | `0.0` | `167.9` | `9622/10547` | 26.4/27.8 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `independent` 2K | 16 | `23.66 GiB` | `495.2` | `691.3` | `8553.1` | `0.0%` | `0.0` | `116.1` | `3731/4131` | 16.1/17.0 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `shared_prefix` 8K | 48 | **`23.66 GiB`** | **`462.4`** | `723.3` | **`20112.2`** | **`59.0%`** | `11859.3` | `108.4` | **`14512/17837`** | 27.4/29.8 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `shared_prefix` 8K | 16 | `23.66 GiB` | `257.8` | `440.5` | `11902.4` | `26.8%` | `3194.7` | `60.4` | `7702/11514` | 17.0/17.9 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `independent` 8K | 48 | `23.66 GiB` | `234.4` | `664.3` | `9830.2` | `0.0%` | `0.0` | `54.9` | `41643/45206` | 28.4/30.1 | 0 | 0 |
| **`s16` Balanced/Speed `q8_0`** | `independent` 8K | 16 | `23.66 GiB` | `195.0` | `354.9` | `8778.7` | `0.0%` | `0.0` | `45.7` | `14799/16703` | 16.8/17.6 | 0 | 0 |
| **`s32` Balanced/Speed `q8_0`**† | `shared_prefix` 8K | 48 | `29.40 GiB` | `304.7` | `638.8` | `11809.6` | `28.6%` | `3376.4` | `71.4` | `24180/30325` | 27.4/29.9 | 0 | 0 |
| **`s16` Lossless `f16`**†‡ | `shared_prefix` 2K | 96 | `30.07 GiB` | `657.4` | `706.5` | `9551.2` | `35.2%` | `3362.8` | `154.1` | `21286/24592` | 47.5/51.0 | 0 | 3‡ |
| **`s16` Lossless `f16`**†‡ | `shared_prefix` 2K | 48 | `30.07 GiB` | `628.5` | `1059.9` | `8016.2` | `29.7%` | `2382.7` | `147.3` | `9455/11545` | 30.6/33.1 | 0 | 0 |

† Run with `B70_HOST_CACHE_MB=256` (holds `1` full 8K Q8 or `1` full 2K FP16 snapshot per replica, or `2` full 2K Q8 snapshots = `226.4 MiB`).
‡ 1 transient Card-4 (`0000:a3:00.0`) BCS `guc_exec_queue_timedout_job` reset at `08:08:07` during 6× parallel `30.07 GiB` FP16 load under low free host RAM (`1.6 GiB` available). Zero errors and zero faults on all 4 Q8_0 6× configs and all Card-0 gates.

### Wave-over-Wave Progression (Best Matching Cell)
- **`s32 bal/speed q8_0 2K shared C=96`:** **`1371.0 tok/s`** (**`+57.0%`** vs W25F `s16 bal 873.2`, **`+44.9%`** vs W25F `s16 speed 946.0`, **`9.23×`** vs W25A `s16 LL 148.5`!).
- **`s16 bal/speed q8_0 2K shared C=96`:** **`1133.0 tok/s`** (**`+29.8%`** vs W25F `873.2`), cache hit **`33.7% → 66.6%`**, peak VRAM **`28.90 → 23.66 GiB/card` (`-5.24 GiB`)**.
- **`s16 bal/speed q8_0 8K shared C=48`:** **`462.4 tok/s`** (**`+62.0%`** vs W25F `285.4`, **`3.10×`** vs W25C `149.3`), cache hit **`29.1% → 59.0%`**, TTFT p50 **`28.9 s → 14.51 s` (`2.0×` faster)**.
- **`s16 bal/speed q8_0 2K indep C=96`:** **`807.3 tok/s`** (**`+4.2%`** vs W25F `774.7`).

---

## 2. Card-0 `B70_PROF=1` Breakdown (`ctx=16384`, `pos=2048`, `B=slots`)

| Config (1× B70) | VRAM | Decode med ms | Agg tok/s/card | `wall` ms/step | GPU busy | `attention` ms | `nvfp4 experts` ms | `dense proj` ms | `tail experts` ms | `output head` ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s16` Balanced `f16` | `28.59 GiB` | `35.150` | `455.2` | `29.539` | `99.3%` | `9.029` (30.6%) | `10.390` (35.2%) | `2.693` | `1.920` | `1.797` |
| **`s16` Balanced `q8_0`** | **`23.35 GiB`** | **`32.290`** | **`495.5` (+8.9%)** | **`26.584` (1.11×)** | `99.2%` | **`6.029` (1.50×)** | `10.338` (38.9%) | `2.703` | `1.930` | `1.810` |
| **`s32` Balanced `q8_0`** | **`29.08 GiB`** | **`46.120`** | **`693.8` (1.52×)** | **`40.165`** | `99.5%` | **`11.026`** (27.5%) | `14.084` (35.1%) | `3.970` | `2.932` | `2.884` |

---

## 3. Card-0 Live Gates (`dmesg` baseline `1790` → after Card-0 `1783`, `0` new faults)

- **Gate 0:** `--mode lossless --kv q8_0 --print-dispatch` → exited `2` (`ERROR: Inkling-2 --mode lossless requires --kv f16`).
- **Gate 1 (`s16 ctx=16384`, Lossless `f16`):** `@@READY ... kv=f16 ... mode=lossless`, `wr2=@@WROK 1600 1664 12.93`, `wc2_ms=86.49`, `gen32_match=32/32`, `VRAM=29.76 GiB` (`22.61s`).
- **Gate 2 (`s16 ctx=16384`, Balanced `q8_0`):** `@@READY ... kv=q8_0 ... mode=balanced`, `cold_wc_ms=974.12`, `wr2=@@WROK 1600 1664 8.52`, `wc2_ms=67.86`, `gen32_match=32/32`, `VRAM=23.35 GiB` (`18.21s`).
- **Gate 3 (`s32 ctx=16384`, Balanced `q8_0` + coding prompt coherence):** `@@READY ... kv=q8_0 ... slots=32 ... mode=balanced`, `cold_wc_ms=983.53`, `wr2=@@WROK 1600 1664 8.48`, `wc2_ms=67.90`, `gen32_match=32/32`, `VRAM=29.08 GiB` (`18.46s`); real coding prompt `rc=0`, `DECODE 80 tok in 769.46 ms (102.67 tok/s)`, coherent Python output.

### Exact Q8_0 Host Snapshot Sizes (`1.90×` smaller than FP16)
- `1,600` tok: `118,726,872 B` (`113.2 MiB`, **3 fit in `448 MiB`** / **2 fit in `256 MiB`**)
- `4,096` tok: `160,899,288 B` (`153.4 MiB`, **2 fit in `448 MiB`**)
- `6,000` tok: `193,069,272 B` (`184.1 MiB`, **2 fit in `448 MiB`**)

---

## 4. Operational Notes & Wave-25H Follow-Ups
1. **`balanced` vs `speed` on `Inkling2WideGraph`:** Both modes execute identical kernels and `Q8_0` KV (`1,371.0 tok/s` applies to both); separate `speed` duplicates were skipped after `language_server` grew to `6.38 GiB` RSS on this 15 GiB host.
2. **Host RAM & 6-Replica Startup:** `earlyoom` fired under `448 MiB`/replica when `language_server` held `6.38 GiB` on 15 GiB host RAM (`mem avail 1000–1227 MiB < 1228 MiB` threshold). `B70_HOST_CACHE_MB=256` resolved `s32 8K` cleanly; **Wave-25H Track C** will add staggered replica startup (`B70_REPLICA_LOAD_WORKERS`) auto-capped to `2` when `MemAvailable < 10 GiB`.
3. **Transient Card-4 BCS Reset (`s16_lossless_2k` run 1):** Single `guc_exec_queue_timedout_job` BCS reset on `0000:a3:00.0` at `08:08:07` during 6× parallel `30.07 GiB` FP16 Lossless load under `1.6 GiB` free host RAM (0 faults on all Q8_0 6× configs and Card-0 gates).
4. **Cosmetic CLI Print (`b70_engine.cpp:2037,2045,2053`):** Single-prompt CLI `DECODE [kv=...]` prints `eng.kv_name()` (`f16`) instead of `eng.q8_kv ? "q8_0" : "f16"`. `@@READY`, load banner, and `universal_server.py` all correctly report `kv=q8_0`. Queued for Wave-25H Track C.
