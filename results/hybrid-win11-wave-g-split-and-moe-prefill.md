# Win11 Cross-Vendor Hybrid — Safe Split Sweep & `M>1` Batched MoE Prefill (`gfx1200`)

- **Track:** `G1` | **Base commit:** `e877668627`
- **Host / OS:** `ai5090` / Windows 11 x86_64
- **Devices:**
  - `device[0]`: `Intel(R) Graphics` (iGPU, unused)
  - `device[1]`: `Intel(R) Arc(TM) Pro B70 Graphics` (`driver 32.0.101.9261`, `31.16 GiB`, SG16 path untouched)
  - `device[2]`: `AMD Radeon RX 9060 XT` / `gfx1200` (`OpenCL PAL,LC`, `15.92 GiB` dedicated, `max_alloc=13.53 GiB`)
- **VRAM Safety (active `llama-server.exe` PID `11556` untouched):**
  - Initial RX 9060 XT dedicated VRAM: `14,726.55 MiB` used / **`1,577.45 MiB` free** (`shared=1,094.27 MiB`).
  - Every split checked free dedicated VRAM before launch; `40/8..16/32` on `Qwen3-30B-A3B` (`3.08–12.27 GiB` on AMD) were **skipped live** to preserve PID `11556`.
  - During `Qwen3-8B` `28/8` (`~1.38 GiB` alloc), WDDM shifted `984.5 MiB` of PID `11556` from dedicated to shared system memory (`13,742.05` ded + `2,078.77` shr = `15,820.82 MiB` unchanged; PID `11556` stayed alive with original start time). All subsequent runs capped AMD allocations `<= 1.2 GiB`.

## 1. Live Safe Split Sweep — `Qwen3-30B-A3B-Q4_K_M` (`M=5`, `ctx=128`, `s=24`, `--ignore-eos`)

| Split | AMD Weights (MiB) | `prefill` (ms) | `stage0` (ms) | `bnd` (ms) | `stage1` (ms) | `lm_head` (ms) | Decode (ms/tok) | `decode_tok_s` | vs Solo B70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `48/0 (solo B70)` | 0.00 | 65.54 | 36.067 | 0.000 | 0.000 | 2.566 | **38.694** | **25.84** | **1.000x** |
| `47/1 + AMD lm` | 628.33 | 66.34 | 35.369 | 0.134 | 1.004 | 1.964 | **38.601** | **25.91** | **1.002x** |
| `46/2 + AMD lm` | 1013.23 | 71.47 | 34.581 | 0.131 | 1.537 | 1.986 | **38.256** | **26.14** | **1.012x** |
| `45/3 + AMD lm` | 1398.13 | 69.41 | 33.829 | 0.126 | 1.954 | 1.111 | **37.349** | **26.77** | **1.036x** |
| `AMD[0,2)+B70[2,48)+lm` | 769.80 | 71.48 | 1.561 | 0.254 | 34.518 | 2.589 | **39.046** | **25.61** | **0.991x** |
| `AMD[0,3)+B70[3,48)+lm` | 1154.70 | 71.24 | 2.010 | 0.221 | 33.763 | 2.557 | **38.695** | **25.84** | **1.000x** |

- **Measured marginal decode slopes (`Qwen3-30B-A3B`):** B70 **`0.7459 ms/L`** vs AMD RX 9060 XT **`0.4749 ms/L`** tail (`0.4493 ms/L` head) — RX 9060 XT is **`1.57x` faster per MoE layer** than B70.
- **`45/3` (`1,398.13 MiB` AMD)** reached **`26.77 tok/s`** (`1.036x` vs solo B70's `25.84 tok/s`).

### Analytical Projection — `Qwen3-30B-A3B-Q4_K_M` When RX 9060 XT Is Idle (`15.92 GiB` Free)

> **Not measured live** — `40/8..8/40` were skipped to preserve active `llama-server.exe` PID `11556`. Linearly extrapolated from live measured slopes (`B70=0.7459 ms/L`, `AMD=0.4749 ms/L`, `amd_lm=1.975 ms`, `bnd=0.131 ms`).

| Projected Split | AMD Weights (GiB) | Fits `15.92 GiB` / Single `13.53 GiB` Arena? | Est. `stage0` B70 (ms) | Est. `stage1` AMD (ms) | Est. Serial Decode (ms) | Est. Serial `tok/s` | vs Solo B70 | Ideal 2-Stream PP Bound (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `40/8` | 3.24 | Yes / Yes | 30.10 | 4.33 | 36.53 | 27.37 | 1.059x | 30.10 |
| `32/16` | 6.25 | Yes / Yes | 24.13 | 8.13 | 34.37 | 29.10 | 1.126x | 24.13 |
| `24/24` | 9.26 | Yes / Yes | 18.16 | 11.93 | 32.20 | 31.06 | 1.202x | 18.16 |
| `16/32` | 12.27 | Yes / Yes | 12.20 | 15.73 | 30.03 | 33.30 | 1.288x | 17.70 |
| `12/36` | 13.77 | Yes / Split arena | 9.21 | 17.63 | 28.95 | 34.55 | 1.337x | 19.60 |
| `8/40` | 15.27 | Yes / Split arena | 6.23 | 19.53 | 27.86 | 35.89 | 1.389x | 21.50 |

- Because RX 9060 XT is faster per layer than B70 (`0.475` vs `0.746 ms/L`), moving more layers to AMD monotonically improves **single-request serial** decode latency up to RX 9060 XT's VRAM limit (`16/32` = `12.27 GiB` fits in a single `13.53 GiB` PAL arena; `12/36`+ exceeds `13.53 GiB` and would require multi-arena splitting). For **overlapped multi-slot PP**, the balanced point is near `16/32–20/28` where `stage0` (~`12–15 ms`) matches `stage1 + lm` (~`15–17 ms`).

## 2. Live Multi-Layer Split Sweep — `Qwen3-8B-Q4_K_M` (`M=5`, `ctx=128`, `s=24`, `--ignore-eos`)

| Split | AMD Weights (MiB) | `prefill` (ms) | `stage0` (ms) | `bnd` (ms) | `stage1` (ms) | `lm_head` (ms) | Decode (ms/tok) | `decode_tok_s` | vs Solo B70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `36/0 (solo B70)` | 0.00 | 99.93 | 22.404 | 0.000 | 0.000 | 5.280 | **27.625** | **36.20** | **1.000x** |
| `35/1 + AMD lm` | 603.79 | 105.50 | 22.020 | 0.114 | 1.655 | 2.023 | **26.361** | **37.94** | **1.048x** |
| `34/2 + AMD lm` | 707.33 | 103.55 | 21.223 | 0.143 | 2.234 | 1.944 | **26.059** | **38.38** | **1.060x** |
| `32/4 + AMD lm` | 914.39 | 104.50 | 19.780 | 0.140 | 3.259 | 1.937 | **25.333** | **39.47** | **1.091x** |
| `30/6 + AMD lm` | 1121.45 | 101.35 | 18.244 | 0.098 | 4.679 | 1.919 | **25.072** | **39.88** | **1.102x** |
| `28/8 + AMD lm` | 1328.52 | 101.15 | 17.143 | 0.113 | 5.654 | 1.893 | **25.097** | **39.84** | **1.101x** |
| `AMD[0,8)+B70[8,36)+lm` | 841.66 | 104.91 | 5.783 | 0.347 | 17.483 | 5.319 | **28.941** | **34.55** | **0.955x** |
| `AMD[0,10)+B70[10,36)+lm` | 1048.73 | 105.70 | 6.614 | 0.293 | 15.975 | 5.216 | **28.464** | **35.13** | **0.971x** |

- Proves live multi-layer scaling up to **`8` tail layers (`28/8`, `39.85 tok/s`)** and **`10` head layers (`AMD[0,10)`, `35.13 tok/s`)** on AMD alongside B70, with **`30/6`** peaking at **`39.88 tok/s` (`1.102x` vs solo B70's `36.20 tok/s`)**.
- Measured marginal slopes (`Qwen3-8B`): B70 `0.6577 ms/L` vs AMD `0.5713 ms/L` tail (`0.4154 ms/L` head).

## 3. `M>1` Batched MoE & Dense `Q4_K`/`Q6_K` Prefill Optimization (`ikc_opencl_plugin.c`)

- **Pure OpenCL 1.2 `IKC_HAVE_WAVE32_LDS` (zero `cl_khr_subgroups`, Intel SG16 untouched):**
  1. **Measured real expert reuse (`Qwen3-30B-A3B` `L46–47`, `E=128, top_k=8`):**
     - `M=5` (`P=40`): `26–27` unique experts (`1.48–1.54x` reuse, max `4` tokens/expert)
     - `M=16` (`P=128`): `40` unique experts (`3.20x` reuse, max `15`)
     - `M=32` (`P=256`): `41–43` unique experts (`5.95–6.24x` reuse, max `31`)
     - `M=64` (`P=512`): `49–52` unique experts (**`9.85–10.45x` reuse**, max **`61/64` tokens** hitting one expert!)
  2. **Expert-grouped `M>1` batched MoE kernels (zero host sync, exact `j=0..top_k-1` order):**
     - `ikc_real_moe_group_experts` (`local=128`, `atomic_inc` histogram, splits active experts into chunks `<= 8` tokens, proven bound `n_chunks <= min(P, E + P/8)`).
     - `ikc_real_moe_gu_swiglu_q4_k_batched` (`WG=128`, `2` output rows x up to `8` tokens sharing `v0..v7` in registers, 1-barrier `8 KiB` LDS reduction, `uint` clamped offsets, `cnt<=4`/`cnt>4` uniform fast paths, `private=0`).
     - `ikc_real_moe_down_q4_k_batched` (`WG=128`, `private=0`, compiled/validated; not executed live on `Qwen3-30B-A3B`) & `ikc_real_moe_down_q6_k_batched` (`WG=256`, `2` rows x `8` tokens, 1-barrier `8 KiB` LDS, `private=0`).
     - `ikc_real_moe_down_ordered_reduce`: sums `sel_w[r*top_k+j] * dn_tmp[(r*top_k+j)*H+n]` in exact `j=0..top_k-1` order.
     - Pre-allocates `min(max_rows, 64) * top_k` batched scratch (~`4.01 MiB` for `Qwen3-30B-A3B`) in `stage_open` when headroom allows, eliminating `clCreateBuffer` stalls inside timed prefill.
  3. **Batched `M>1` dense `Q4_K`/`Q6_K` GEMM (`wq/wk/wv/wo`):**
     - `ikc_real_gemm_q4_k_m8` (`WG=128`, `private=0`) & `ikc_real_gemm_q6_k_m8` (`WG=256`, `private=0`): `2` output rows x up to `8` tokens sharing `v0..v7` in registers (isolated `4096x2048 M=64` micro-benchmark jumped **`4.50x`**: `1,544.3 -> 342.9 us`).

### `N=3` Interleaved Before/After Live Prefill (`Qwen3-30B-A3B-Q4_K_M`, `ctx=128`, `s=24`)

| Config | `M` | AMD Prefill Base med (min–max, ms) | AMD Prefill Opt med (min–max, ms) | Speedup | Total Prefill Base → Opt (ms) | Decode Base → Opt (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|
| `47_1` | 5 | 5.17 (5.00–5.51) | **5.89** (5.51–138.50) | **0.88x** | 72.00 → 73.47 | 38.486 → 38.431 |
| `47_1` | 16 | 8.41 (8.25–8.90) | **6.49** (5.60–6.71) | **1.30x** | 145.02 → 143.51 | 39.181 → 39.260 |
| `47_1` | 32 | 11.57 (10.61–12.18) | **8.34** (5.98–8.52) | **1.39x** | 250.73 → 247.84 | 40.168 → 40.258 |
| `47_1` | 64 | 13.39 (12.85–15.00) | **8.41** (8.27–8.64) | **1.59x** | 458.86 → 453.94 | 42.135 → 42.398 |
| `46_2` | 5 | 7.47 (7.22–7.61) | **7.62** (7.55–7.83) | **0.98x** | 72.68 → 72.95 | 38.090 → 37.946 |
| `46_2` | 16 | 11.18 (10.82–11.74) | **7.45** (7.41–9.59) | **1.50x** | 144.48 → 141.32 | 38.916 → 39.095 |
| `46_2` | 32 | 15.80 (15.30–16.25) | **9.49** (9.43–11.60) | **1.67x** | 249.12 → 243.05 | 40.597 → 39.966 |
| `46_2` | 64 | 20.65 (20.32–21.17) | **12.28** (11.91–14.62) | **1.68x** | 455.42 → 446.45 | 41.952 → 41.736 |
| `amd2_46` | 5 | 5.93 (5.75–6.63) | **6.25** (5.99–6.25) | **0.95x** | 72.04 → 72.12 | 39.103 → 39.121 |
| `amd2_46` | 16 | 8.89 (8.58–12.13) | **6.99** (6.67–7.50) | **1.27x** | 144.33 → 143.02 | 39.896 → 39.992 |
| `amd2_46` | 32 | 12.97 (12.37–15.43) | **10.46** (8.60–10.84) | **1.24x** | 248.23 → 246.50 | 40.932 → 40.868 |
| `amd2_46` | 64 | 20.83 (20.70–23.53) | **11.82** (11.49–12.34) | **1.76x** | 458.23 → 450.33 | 43.043 → 43.081 |

- **Solo B70 reference prefill (`48/0`):** `M=5` `62.45 ms` (`1.30 ms/L`), `M=16` `134.28 ms` (`2.80 ms/L`), `M=32` `239.42 ms` (`4.99 ms/L`), `M=64` `448.96 ms` (`9.35 ms/L`).
- **Marginal AMD `M=64` layer cost (`46/2 − 47/1`):** dropped from `7.26 ms/L` to **`3.87 ms/L` (`1.88x` faster, `2.42x` faster than B70's `9.35 ms/L`)**.

### Isolated GPU Kernel Profiling (`46/2` `M=64`, `CL_QUEUE_PROFILING_ENABLE`, `us`)

| Kernel | Base (`us`) | Step A (grouped) | Step B (1-bar+u32+GEMM) | Step C (2r final) | Speedup vs Base |
|---|---:|---:|---:|---:|---:|
| `qkv` (`Q4_K`/`Q6_K`) | 4041.3 | 3904.2 | 1720.2 | **1526.8** | **2.65x** |
| `wo` (`Q4_K`) | 2430.4 | 2309.3 | 1001.7 | **756.4** | **3.21x** |
| `gu_swiglu` (`Q4_K`) | 7015.9 | 3663.6 | 3039.0 | **2652.7** | **2.64x** |
| `down` (`Q6_K`) | 4182.3 | 4320.8 | 2391.8 | **2613.6** | **1.60x** |
| `gqa` | 501.2 | 511.0 | 504.8 | **526.4** | **0.95x** |
| `router_logits` | 104.2 | 108.1 | 106.9 | **121.2** | **0.86x** |
| `group_experts` | 0.0 | 1.2 | 1.2 | **1.2** | — |
| `down_ordered_reduce` | 0.0 | 24.0 | 23.8 | **24.2** | — |
| **Total GPU tracked** | 18275.3 | 14842.3 | 8789.4 | **8222.5** | **2.22x** |

- **`46/2` `M=32` GPU tracked:** `13,608.4 → 6,620.7 us` (**`2.06x`**). **`AMD[0,2)` `M=32`:** `10,508.8 → 4,917.3 us` (**`2.14x`**); `M=64`: `20,082.5 → 10,902.0 us` (**`1.84x`**).

## 4. Exact Parity vs Single-Stage Intel Arc Pro B70

| Run | Token Match | `rel_L2` | `max_abs` | `max_rel_L2` | `lm_head_host` | Teardown / Unload | Pass |
|---|---|---:|---:|---:|---|---|---|
| `Qwen3-30B-A3B 47/1 M=5 s=24` | **24/24** (exact) | `1.258e-06` | `1.526e-05` | `5.596e-06` | **24/24** | `td=True, unl=True` | `True` |
| `Qwen3-30B-A3B 46/2 M=5 s=24` | **24/24** (exact) | `1.466e-05` | `1.831e-04` | `4.159e-05` | **24/24** | `td=True, unl=True` | `True` |
| `Qwen3-30B-A3B 46/2 M=5 s=32` | **32/32** (exact) | `1.466e-05` | `1.831e-04` | `4.159e-05` | **32/32** | `td=True, unl=True` | `True` |
| `Qwen3-30B-A3B 46/2 M=32 s=32` | **32/32** (exact) | `7.304e-06` | `2.289e-04` | `4.060e-05` | **32/32** | `td=True, unl=True` | `True` |
| `Qwen3-30B-A3B 46/2 M=64 s=32` | **32/32** (exact) | `8.111e-05` | `1.180e-03` | `2.135e-04` | **32/32** | `td=True, unl=True` | `True` |
| `Qwen3-30B-A3B AMD[0,2) M=5 s=24` | **4/24** (near-tie) | `5.036e-04` | `1.208e-02` | `1.154e+00` | **24/24** | `td=True, unl=True` | `False` |
| `Qwen3-8B 34/2 M=5 s=24` | **24/24** (exact) | `8.409e-06` | `2.708e-04` | `2.806e-05` | **24/24** | `td=True, unl=True` | `True` |
| `Qwen3-8B 30/6 M=5 s=24` | **24/24** (exact) | `2.428e-05` | `9.155e-04` | `2.279e-04` | **24/24** | `td=True, unl=True` | `True` |
| `qwen2.5-0.5b 20/4 M=5 s=24` | **24/24** (exact) | `5.579e-07` | `2.670e-05` | `2.861e-04` | **24/24** | `td=True, unl=True` | `True` |

- **`Qwen3-8B` `30/6` `M=5` regression:** AMD prefill improved `20.20 → 14.94 ms` (**`1.35x`**) via batched `Q4_K`/`Q6_K` GEMM with `24/24` exact match (`rel_L2=2.428e-5`).
- **`AMD[0,2)` `M=5` note:** Propagating 2 AMD layers through 46 B70 MoE layers hits the same near-tied logit after `" Paris."` seen in F2 (`4/24`, `rel_L2=5.036e-4`, `lm_head_host=24/24`; baseline F2 was `4/24`, `rel_L2=4.946e-4`).

## 5. Builds & Hygiene

- **Win11 MSVC:** `cl /O2 /fp:precise /LD /std:c11 /W3` exit `0` (`0` new warnings; 3 pre-existing `C4244`).
- **WSL GCC `-Werror`:** `gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared` exit `0` (`0` warnings/errors).
- **Hygiene:** `PII_CHECK=CLEAN`, `LLAMA_SERVER_RUNNING=1` (PID `11556` untouched, `StartTime=01/01/2027 22:20:00`, RX 9060 XT back at `14,710.55 MiB` dedicated / `1,110.27 MiB` shared / `1,593.45 MiB` free), `ORPHANS=0`, `C:` free space `21.16 GiB`.
