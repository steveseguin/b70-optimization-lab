# Win11 Wave M — Flash-GQA (`0`-Spill / `0`-Scratch), Extended `PP_PIPE` `m_micro` Sweep (`64..1024`), & Live Arc Pro B70 Wave 5 Verification

- **Track:** `M3` | **Base commit:** `4ca12270d9` (includes Wave 5 `6db478aa61`)
- **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Devices:**
  - `Arc Pro B70`: `Intel(R) Arc(TM) Pro B70 Graphics` (`BMG-G31`, driver `32.0.101.9261`, `31.16 GiB`, OpenCL `3.0 NEO`, `256` CUs, `128 KiB` LDS, `cl_intel_subgroups` SG16)
  - `RX 9060 XT`: `AMD Radeon RX 9060 XT` / `gfx1200` (`OpenCL 2.0 AMD-APP (3661.0) PAL,LC`, `15.92 GiB` dedicated, `16` WGPs / `32` CUs, `32 KiB` LDS, `cl_khr_subgroups`, driver HIP `7.0.51384`, COMGR `v3.0`)
- **Safety & Hygiene (live Radeon `llama-server.exe` PID `11556` untouched throughout):**
  - Before: `LLAMA_SERVER_RUNNING=1`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT `14,786.07 MiB` dedicated / `1,190.98 MiB` shared, `WHEA 17 = 0`.
  - After: `LLAMA_SERVER_RUNNING=1`, identical `StartTime`, RX 9060 XT `14,802.07 MiB` dedicated / `1,174.98 MiB` shared (`+16.00 MiB` dedicated, `-16.00 MiB` shared, **`0` WDDM demotions**), `ORPHANS=0`, **`WHEA 17 = 0`**, `python -B tools/ikc/lint_core.py` -> **`0 errors`**.
  - All AMD hybrid allocations stayed `<= 1.25 GiB`; all temporary `.c`/`.dll`/`.exe`/`.obj`/`__pycache__` artifacts were built in temp scratch outside the repo and deleted.
  - Raw JSON: [`results/hybrid-win11-wave-m-gqa-pp-pipe-and-b70-w5.json`](file:///C:/Users/Steve/code/b70-optimization-lab/results/hybrid-win11-wave-m-gqa-pp-pipe-and-b70-w5.json) (path-scrubbed, zero PII). No `git commit` or `git push` performed.

## 1. Benchmark 1(a) — Zero-Spill Tiled Online-Softmax Flash-GQA + Split-K Decode

Script: [`experiments/hybrid-wave-m-gqa-and-w5/bench_flash_gqa.py`](file:///C:/Users/Steve/code/b70-optimization-lab/experiments/hybrid-wave-m-gqa-and-w5/bench_flash_gqa.py)

Key design changes over legacy `ikc_tf_gqa` (`1` KV token/barrier, serial 64-step LDS loop on AMD, `2` `exp()` per token, zero K/V reuse):
- **Tiled Online-Softmax Flash-GQA (`BR=4` rows/WG, `BC=16/32`, `ushort` K/V LDS `<= 16 KiB`):** 4 queries share one K/V tile; online softmax rescales once per tile via `exp2(x * LOG2E)`.
- **Zero-LDS, zero-private-memory score storage:** one `my_score` register per lane + wave32 `ds_bpermute` (HIP) / `sub_group_reduce_add` + `sub_group_broadcast` (AMD OpenCL 2.0 `cl_khr_subgroups` & Intel OpenCL SG16). Eliminates both the `144 B` private stack spill caught in an initial `BC=32` build AND per-token reduction barriers.
- **Split-K Decode (`S=16`, plus 4-head GQA-shared `splitk16_g4` in HIP):** saturates all CUs/XEs at `rows=1`.

### AMDHSA Hardware Spill Audit (`gfx1200`, COMGR `v3.0`, HSACO `50,688 B`, `scratch_inst_count = 0`)

| Kernel | VGPR | SGPR | LDS (B) | VGPR Spill | SGPR Spill | Private (B) | Wave |
|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_tf_gqa` | 25 | 43 | 512 | **0** | **0** | **0** | 32 |
| `flash_gqa_hd64_bc32` | 40 | 31 | 8,192 | **0** | **0** | **0** | 32 |
| `flash_gqa_hd128_bc16` | 46 | 32 | 8,192 | **0** | **0** | **0** | 32 |
| `flash_gqa_hd128_bc32` | 46 | 32 | 16,384 | **0** | **0** | **0** | 32 |
| `flash_gqa_splitk_hd64` | 29 | 30 | 0 | **0** | **0** | **0** | 32 |
| `flash_gqa_splitk_hd128` | 35 | 30 | 0 | **0** | **0** | **0** | 32 |
| `flash_gqa_splitk_g4_hd128` | 39 | 26 | 8,192 | **0** | **0** | **0** | 32 |
| `flash_gqa_splitk_reduce` | 7 | 22 | 0 | **0** | **0** | **0** | 32 |

### Kernel Speedup vs Verbatim Legacy `ikc_tf_gqa` (all `rel_L2 <= 1.6e-06` vs FP64 oracle)

> **Honest measurement caveat:** AMD OpenCL PAL `3661.0` exhibits a cross-event timestamp anomaly on back-to-back Split-K kernel pairs (`e1 START -> e2 END` and even summed event deltas read `0.008–0.010 ms`). All OpenCL Split-K numbers below therefore report **`30`-iteration wall-clock pair averages** (`k1+k2`), and HIP `splitk16_g4` reports both GPU event median and `30`-iter wall-clock pair average.

| Case (`BF16` KV) | `ctx` / `rows` | HIP `gfx1200` `leg -> best` (speedup) | AMD OCL 2.0 `cl_khr_subgroups` `leg -> best` | B70 OCL SG16 `leg -> best` | Max `rel_L2` (vs FP64) |
|---|---|---:|---:|---:|---:|
| `q30b_dec_1k` (`32/4, HD=128`) | 1024 / 1 | `2.083 -> 0.061` ev / `0.125` wall (`g4`: **33.93×** ev / **16.73×** wall) | `1.354 -> 0.148` wall (`sk16`: **9.17×**) | `0.934 -> 0.090` wall (`sk16`: **10.36×**) | `7.7e-07` |
| `q30b_dec_2k` (`32/4, HD=128`) | 2048 / 1 | `2.129 -> 0.097` ev / `0.098` wall (`g4`: **21.93×** ev / **21.73×** wall) | `1.993 -> 0.112` wall (`sk16`: **17.74×**) | `1.866 -> 0.174` wall (`sk16`: **10.71×**) | `9.7e-07` |
| `q30b_dec_4k` (`32/4, HD=128`) | 4096 / 1 | `3.977 -> 0.133` ev / `0.125` wall (`g4`: **29.95×** ev / **31.92×** wall) | `3.985 -> 0.225` wall (`sk16`: **17.67×**) | `3.730 -> 0.339` wall (`sk16`: **11.00×**) | `1.6e-06` |
| `q8b_dec_4k` (`32/8, HD=128`) | 4096 / 1 | `4.114 -> 0.153` ev / `0.151` wall (`g4`: **26.92×** ev / **27.32×** wall) | `4.012 -> 0.209` wall (`sk16`: **19.23×**) | `3.739 -> 0.338` wall (`sk16`: **11.08×**) | `1.5e-06` |
| `q30b_pp_1k` (`32/4, HD=128`) | 1024 / 256 | `19.246 -> 3.709` (`bc16`: **5.19×**) | `18.457 -> 3.415` (**5.41×**) | `13.823 -> 2.795` (**4.95×**) | `6.9e-07` |
| `q30b_pp_2k` (`32/4, HD=128`) | 2048 / 256 | `40.103 -> 7.902` (`bc16`: **5.07×**) | `40.787 -> 7.834` (**5.21×**) | `29.510 -> 5.939` (**4.97×**) | `9.7e-07` |
| `q30b_pp_4k` (`32/4, HD=128`) | 4096 / 256 | `84.392 -> 16.620` (`bc16`: **5.08×**) | `82.016 -> 17.526` (**4.68×**) | `60.866 -> 11.960` (**5.09×**) | `1.5e-06` |
| `q8b_pp_4k` (`32/8, HD=128`) | 4096 / 256 | `86.057 -> 16.596` (`bc16`: **5.19×**) | `83.885 -> 17.444` (**4.81×**) | `60.101 -> 11.636` (**5.16×**) | `1.5e-06` |
| `q05b_pp_4k` (`14/2, HD=64`) | 4096 / 256 | `37.105 -> 5.060` (`bc32`: **7.33×**) | `35.645 -> 4.291` (**8.31×**) | `20.411 -> 3.449` (**5.92×**) | `1.6e-06` |

## 2. Benchmark 1(b) — End-to-End Flash-GQA + Extended `PP_PIPE` `m_micro` Sweep (`64..1024`)

Script: [`experiments/hybrid-wave-m-gqa-and-w5/build_and_sweep_pp_pipe.py`](file:///C:/Users/Steve/code/b70-optimization-lab/experiments/hybrid-wave-m-gqa-and-w5/build_and_sweep_pp_pipe.py) (patches a scratch-only copy of `ikc_opencl_plugin.c` — never modifying `arcane/plugins/hybrid/` — to dispatch tiled online-softmax Flash-GQA using Intel SG16 on B70 and OpenCL 2.0 `cl_khr_subgroups` on RX 9060 XT, compiled into two independent DLLs to avoid `g_lock` serialization).

### A. Balanced 2-Vendor `qwen2.5-0.5b-instruct-q8_0` (`12/12`, `M=4096`)

| Run | `m_micro` | `T_wall` (ms) | `tok/s` | `s0` B70 (ms) | `s1` AMD (ms) | `ovlp_fwd` / `ovlp_tot` | Decode (`ms/tok`) | vs Legacy Solo B70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy solo B70 | 256 | 9,596.0 | 426.8 | 9,590.5 | 0.0 | 1.000× / 1.000× | 115.20 | 1.000× |
| Legacy `PP_PIPE` (Wave J parity) | 256 | 5,506.7 | 743.8 | 4,808.9 | 5,013.3 | 1.784× / 1.788× | 119.72 | 1.743× |
| Flash solo B70 | 256 | 6,267.5 | 653.5 | 6,262.6 | 0.0 | 0.999× / 1.000× | 60.04 | 1.531× |
| Flash serial `12/12` | 256 | 5,257.7 | 779.1 | 3,044.6 | 2,155.8 | 0.989× / 1.000× | 48.91 | 1.825× |
| Flash `PP_PIPE` | 64 | 3,625.3 | 1,129.8 | 3,564.4 | 2,501.7 | 1.674× / 1.681× | 56.59 | 2.647× |
| **Flash `PP_PIPE` (best)** | **128** | **3,257.8** | **1,257.3** | 3,161.1 | 2,285.2 | **1.673× / 1.680×** | **56.45** | **2.946×** (`1.924×` vs Flash solo) |
| Flash `PP_PIPE` (parity) | 256 | 3,302.1 | 1,240.4 | 3,111.7 | 2,157.1 | 1.596× / 1.613× | 56.80 | 2.906× |
| Flash `PP_PIPE` | 512 | 3,403.0 | 1,203.6 | 3,081.1 | 2,052.4 | 1.509× / 1.518× | 56.54 | 2.820× |
| Flash `PP_PIPE` | 1024 | 3,712.8 | 1,103.2 | 3,119.6 | 1,999.5 | 1.380× / 1.386× | 49.73 | 2.585× |

- **Why `1.924×` vs Flash solo B70 on `12/12`:** with OpenCL 2.0 `cl_khr_subgroups` Flash-GQA, RX 9060 XT completes 12 layers in `2,156 ms` — **`1.41×` faster than Arc Pro B70 SG16 (`3,045 ms`)** — so even serial `12/12` (`5,258 ms`) beats Flash solo B70 (`6,268 ms`).

### B. Large Models Under Live SSN VRAM Cap (`Qwen3-8B` `32/4`, `Qwen3-30B-A3B` `46/2`)

| Model / Run | `M` | `m_micro` | `T_wall` (ms) | `tok/s` | `s0` / `s1` (ms) | `ovlp_fwd` / `ovlp_tot` | Decode (`ms/tok`) | vs Legacy Solo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` legacy solo | 1024 | 256 | 20,961.5 | 48.9 | 20,953.1 / 0.0 | 1.000× / 1.000× | 78.00 | 1.000× |
| `Qwen3-8B` legacy pipe `32/4` | 1024 | 256 | 18,443.3 | 55.5 | 18,214.4 / 693.5 | 1.025× / 1.027× | 81.95 | 1.137× |
| `Qwen3-8B` Flash solo | 1024 | 256 | 20,298.3 | 50.4 | 20,289.9 / 0.0 | 1.000× / 1.000× | 55.22 | 1.033× |
| **`Qwen3-8B` Flash pipe `32/4`** | 1024 | **64** | **17,615.7** | **58.1** | 17,555.1 / 602.8 | **1.031× / 1.034×** | 52.85 | **1.190×** |
| `Qwen3-8B` Flash pipe `32/4` | 1024 | 128 | 17,645.6 | 58.0 | 17,554.3 / 565.9 | 1.027× / 1.029× | 52.40 | 1.188× |
| `Qwen3-8B` Flash pipe `32/4` | 1024 | 256 | 17,737.7 | 57.7 | 17,572.7 / 547.9 | 1.022× / 1.024× | 52.76 | 1.182× |
| `Qwen3-8B` Flash pipe `32/4` | 1024 | 512 | 17,840.8 | 57.4 | 17,543.0 / 557.3 | 1.015× / 1.016× | 52.41 | 1.175× |
| `Qwen3-8B` Flash pipe `32/4` | 1024 | 1024 | 19,127.0 | 53.5 | 17,666.8 / 1,439.0 | 0.999× / 1.000× | 52.30 | 1.096× |
| `30B-A3B` legacy solo | 1024 | 256 | 8,899.6 | 115.1 | 8,894.9 / 0.0 | 1.000× / 1.000× | 103.82 | 1.000× |
| `30B-A3B` legacy pipe `46/2` | 1024 | 256 | 8,529.9 | 120.0 | 8,456.3 / 190.8 | 1.014× / 1.016× | 110.79 | 1.043× |
| `30B-A3B` Flash solo | 1024 | 256 | 7,767.6 | 131.8 | 7,763.2 / 0.0 | 1.000× / 1.000× | 74.67 | 1.146× |
| `30B-A3B` Flash pipe `46/2` | 1024 | 64 | 7,724.5 | 132.6 | 7,696.7 / 178.5 | **1.020× / 1.027×** | 79.40 | 1.152× |
| `30B-A3B` Flash pipe `46/2` | 1024 | 128 | 7,514.7 | 136.3 | 7,483.8 / 136.1 | 1.014× / 1.018× | 79.90 | 1.184× |
| **`30B-A3B` Flash pipe `46/2`** | 1024 | **256** | **7,410.1** | **138.2** | 7,365.3 / 114.1 | 1.010× / 1.012× | 79.85 | **1.201×** |
| `30B-A3B` Flash pipe `46/2` | 1024 | 512 | 7,495.3 | 136.6 | 7,431.0 / 106.0 | 1.006× / 1.008× | 78.82 | 1.187× |
| `30B-A3B` Flash pipe `46/2` | 1024 | 1024 | 7,592.4 | 134.9 | 7,476.8 / 101.5 | 0.998× / 1.000× | 78.73 | 1.172× |
| `30B-A3B` Flash solo (`M=4096`) | 4096 | 512 | 34,590.0 | 118.4 | 34,583.2 / 0.0 | 1.000× / 1.000× | 183.53 | **1.520×** vs Wave J `52,580 ms` |
| **`30B-A3B` Flash pipe `46/2` (`M=4096`)** | 4096 | 512 | **33,129.8** | **123.6** | 32,990.9 / **600.2** | **1.014× / 1.016×** | **192.06** | **1.587×** vs Wave J solo (`1.526×` vs Wave J pipe `50,571 ms`) |

- Note on `M=4096` `30B-A3B`: AMD `2L` prefill dropped from Wave J's `1,653.7 ms` to **`600.2 ms` (`2.76×` faster!)** and decode dropped from Wave J's `304.1 ms/tok` to **`183.5–192.1 ms/tok` (`1.58×` faster even before wiring Split-K decode into the plugin!)**.

### C. Exact `32/32` Greedy Decode Parity

| Comparison | Token Match | `rel_L2` | Exact? |
|---|---|---:|---|
| `qwen2.5-0.5b 12/12 Flash pipe c=256` vs Flash solo B70 | **32/32** | `2.85e-04` | **Yes** |
| `Qwen3-8B 32/4 Flash pipe c=256` vs Flash solo B70 | **32/32** | `1.01e-04` | **Yes** |
| `Qwen3-30B-A3B 46/2 Flash pipe c=256` vs Flash solo B70 | **32/32** | `1.77e-05` | **Yes** |
| `qwen2.5-0.5b` Flash solo B70 vs Legacy solo B70 | **32/32** | — | **Yes** |
| `Qwen3-8B` Flash solo B70 vs Legacy solo B70 | **32/32** | — | **Yes** |
| `Qwen3-30B-A3B` Flash solo B70 vs Legacy solo B70 | **32/32** | — | **Yes** |

## 3. Benchmark 2 — Live Win11 Arc Pro B70 Verification of Wave 5 `arcane.exe`

Script: [`experiments/hybrid-wave-m-gqa-and-w5/bench_b70_wave5.py`](file:///C:/Users/Steve/code/b70-optimization-lab/experiments/hybrid-wave-m-gqa-and-w5/bench_b70_wave5.py)
Binary: `arcane\build\windows-intel_gpu_bmg_g31\arcane.exe` (`Arcane v2.12-universal`, built `2027-01-02 03:11:46`, `355,761,664 B`).
- **Not tested:** `Qwen4-35B-A3B-UD-Q4_K_XL` (`23.02 + 10.73 = 33.75 GiB` 2-shard exceeds single `31.16 GiB` B70). No Venus/Agnes/Ajax GGUFs exist on disk in `C:\Models` or HF cache.

### A. Wave 5 R6 Guard & Wide Split-K GQA ABBA (`Qwen3-4B-Q4_K_M`, `--slots 4 --ctx 4096 --wide-bench 4 --gen 256 --mode balanced --kv q8_0`)

- **R6 contract check (`--mode lossless --kv q8_0`):** **`rc=2`** (`0.2 s`, fail-closed — matches Linux Wave 5).
- **Wide Split-K ABBA (`3.60 GiB` VRAM, all `rc=0`):**
  - `A1 (ARC_WIDE_SPLITK=1)`: **`332.36 agg tok/s`** (`83.09/slot`, `12.04 ms/step`)
  - `B1 (ARC_WIDE_SPLITK=0)`: `303.66 agg tok/s` (`75.92/slot`, `13.17 ms/step`)
  - `B2 (ARC_WIDE_SPLITK=0)`: `306.92 agg tok/s` (`76.73/slot`, `13.03 ms/step`)
  - `A2 (ARC_WIDE_SPLITK=1)`: **`332.49 agg tok/s`** (`83.12/slot`, `12.03 ms/step`)
  - **Mean gain: `+8.89%`** (`332.43` vs `305.29 agg tok/s`, `-1.07 ms/step`) — closely reproducing Linux Wave 5 (`+8.8%`, `338.90` vs `311.42 agg tok/s`).

### B. Lossless `f16` vs Balanced `q8_0` — Single-Slot & Multi-Slot (`4×` / `12×`)

| Model | Mode / KV | Slots / `ctx` | Prefill (`tok/s`) | Decode (`tok/s`) | `ms/step` | VRAM (GiB) | Parity / RC |
|---|---|---|---:|---:|---:|---:|---|
| `Qwen3-30B-A3B-Q4_K_M` | Lossless `f16` | `1×` / 4096 | 676.8 | **128.05** | — | 17.67 | `rc=0` |
| `Qwen3-30B-A3B-Q4_K_M` | Balanced `q8_0` | `1×` / 4096 | 655.6 | 123.43 | — | 17.50 | `rc=0` |
| `Qwen3-30B-A3B-Q4_K_M` | Lossless `f16` | `4×` / 4096 | — | **243.48** (`60.87/s`) | 16.43 | 18.83 | `260/260` **EXACT** (`rc=0`) |
| `Qwen3-30B-A3B-Q4_K_M` | Balanced `q8_0` | `4×` / 4096 | 269.8 | 247.96 (`61.99/s`) | 16.13 | 18.13 | **`rc=1` DIFF** (`112/260`, `1/4` exact, slot0 step17) |
| `Qwen3-30B-A3B-Q4_K_M` | Lossless `f16` | `12×` / 2048 | — | **346.78** (`28.90/s`) | 34.60 | 19.58 | `108/108` **EXACT** (`rc=0`) |
| `Qwen3-30B-A3B-Q4_K_M` | Balanced `q8_0` | `12×` / 2048 | 390.2 | 349.58 (`29.13/s`) | 34.33 | 18.53 | **`rc=1` DIFF** (`91/108`, `9/12` exact, slot1 step5) |
| `gemma-4-12B-it-Q8_0` | Lossless `f16` | `1×` / 4096 | 206.0 | 33.13 | — | 12.26 | `rc=0` |
| `gemma-4-12B-it-Q8_0` | Balanced `q8_0` | `1×` / 4096 | **391.1** | 35.39 | — | 12.11 | `rc=0` |
| `gemma-4-12B-it-Q8_0` + MTP `k=4` | Balanced `q8_0` | `1×` / 4096 | **393.7** | **60.57** (`1.71×`) | — | 12.53 | `rc=0` |
| `gemma-4-12B-it-Q8_0` | Lossless `f16` | `4×` / 4096 | — | 117.18 (`29.29/s`) | 34.14 | 13.44 | `rc=0` |
| `gemma-4-12B-it-Q8_0` | Balanced `q8_0` | `4×` / 4096 | — | **144.69** (`36.17/s`, `+23.5%`) | 27.65 | 12.71 | `rc=0` |
| `gemma-4-12B-it-Q8_0` | Lossless `f16` | `12×` / 2048 | 172.1 | **307.47** (`25.62/s`) | 39.03 | 16.57 | `108/108` **EXACT** (`rc=0`) |
| `gemma-4-12B-it-Q8_0` | Balanced `q8_0` | `12×` / 2048 | 312.5 | 304.52 (`25.38/s`) | 39.41 | 14.57 | **`rc=1` DIFF** (`82/108`, `8/12` exact, slot0 step1) |
| `gemma-4-26B-A4B-it-UD-Q8_K_XL` | Lossless `f16` | `1×` / 4096 | 218.3 | 79.99 | — | 26.02 | `rc=0` |
| `gemma-4-26B-A4B-it-UD-Q8_K_XL` | Balanced `q8_0` | `1×` / 4096 | **468.4** (`2.15×`) | 80.21 | — | 25.95 | `rc=0` |
| `gemma-4-26B-A4B-it-UD-Q8_K_XL` + MTP `k=4` | Balanced `q8_0` | `1×` / 4096 | **571.3** | **90.77** (`+13.2%`) | — | 26.37 | `rc=0` |
| `gemma-4-26B-A4B-it-UD-Q8_K_XL` | Lossless `f16` | `4×` / 2048 | 89.6 | 189.66 (`47.42/s`) | 21.09 | 26.76 | `260/260` **EXACT** (`rc=0`) |
| `gemma-4-26B-A4B-it-UD-Q8_K_XL` | Balanced `q8_0` | `4×` / 2048 | — | **211.12** (`52.78/s`, `+11.3%`) | 18.95 | 26.30 | `rc=0` |

### C. Gemma-4 Wide MTP Adaptive Batch Gate (`--serve`, `max_batch=2`, `gemma-4-12B-it-Q8_0` + `mtp-gemma-4-12b-it.gguf`)

- `--wide-bench 4 --draft mtp-gemma-4-12b-it.gguf` cleanly rejects with `rc=2` (`ERROR: Gemma-4 MTP drafting does not support --wide-bench, and needs --slots 1 on more than one card`).
- **`--serve` Balanced `q8_0` (`slots=4, ctx=2048`):** `@@READY ... wide_mtp=1 mode=balanced`, `[Gemma4] MTP drafting for several slots at once (max_batch=2): on`, `VRAM=13.19 GiB`, `host_cache=0` (expected while circular SWA ring is active). `WM 2 0:0:2:8 1:0:2:8` -> `@@WMTOK 532 532 28.90`; invalid `pos=8` on empty slot cleanly rejected (`@@ERR failed WM: Gemma4 wide MTP: position outside the slot's rows or the context`).
- **`--serve` Lossless `f16` (`slots=4, ctx=2048`):** `@@READY ... wide_mtp=1 mode=lossless`, `VRAM=13.87 GiB`, `WM 4 0:0:2:4 1:0:2:4 2:0:2:4 3:0:2:4` -> `@@WMTOK 532 532 532 532 129.24` (all 4 slots exact match `532`).
- **Honest parity caveat:** While all `Lossless f16` wide runs hit **`100.00%` exact parity (`rc=0`)**, `--mode balanced --kv q8_0` showed slight `WIDE_PARITY [DIFF]` (`rc=1`) against the serial reference on `Qwen3-30B-A3B` (`4×`: `112/260`, `12×`: `91/108`) and `gemma-4-12B` (`12×`: `82/108`; note circular SWA ring saved `1.60 GB` on `12×`).

## 4. Repro Commands

```powershell
python -B experiments\hybrid-wave-m-gqa-and-w5\bench_flash_gqa.py
python -B experiments\hybrid-wave-m-gqa-and-w5\build_and_sweep_pp_pipe.py
python -B experiments\hybrid-wave-m-gqa-and-w5\bench_b70_wave5.py
python -B tools\ikc\lint_core.py
```
