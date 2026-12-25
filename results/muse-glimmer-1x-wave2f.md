# Muse-1x Wave-2F (`steve-b70s`, Fused `gate_up → ToScratch32` + `P32 down` + `WK` Tuning)

- **Host / GPU:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB` VRAM)
- **TU Scope:** `muse_tu.o` ONLY (`muse_glimmer_{kq_int8,q8p_int8,graph}.hpp`, `test_muse_2f_gu_down_p32_gpu.cpp`; zero `arcane/include/**` edits, zero `deepseek41_*.hpp` includes)
- **Engine SHA-256:** `4e45f8694c8b8d6e1cd261afac778d8dfb9550eff1d6cd2fb1ac847b3a4af833` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **Startup Log:** `[Muse] KQ XMX tiles: 285 (Q5_K=117 Q6_K=168), int8 min_M=5, fuse_gu_down=1 (lossless exact)` + `[Muse] Q8_0_P XMX: 124 matrices (skipping token_embd), int8 min_M=5, prefill_512=1 (lossless 256)`
- **`.ze_info` vs Wave-2E (`238ebba0ea74`):** `images=63`, `kernels=5655 (+6)`, **`spills=19 (+0)`**, `private_kernels=19 (+0)`, **`thread_buffer_kernels=44 (+0)`**, **`new_or_changed=[]`**, raw `per_thread_memory_buffers` audit: **`{'kernels': 566, 'bad': 0}`**, `TOTAL_NEW_GPU_FAULTS=0`.
- **Changes:**
  1. **Fused `gate_up → ToScratch32` (`WN=2, WK=1, WM=1`, `M<=16`) + `P32=true` `down`** (`kq::SplitKernel` & `Q8SplitKernel`, `B70_MUSE_KQ_FUSE_GU_DOWN=1`, `=0` fallback, strictly OFF in Lossless/`gather_`/`M>16`): writes `p32` int8+scales directly into `a.ff_gate` (disjoint from `s.prefill_packed`, **`0 B` extra VRAM**), eliminates **`52` `QuantKernel` launches/step**, frees `16 GRF` in `down` (`t[]`/`dsum` gone), and cuts `relL2` quantization error **`1.50–1.60×` (plain) / `2.01–2.32×` (heavy-tailed)** vs `p256` across `Q5_K`/`Q6_K`/`Q8_0_P`.
  2. **`WK` divisibility & occupancy tuning:** `kq::kUnevenKs<Q6_K> = 3` (`down` `78` tiles, `Q6_K` `qkv/gate` `26` tiles), widened `Q8SplitKernel` to `WK in {1,2,3,4,6,8}` with `SLM <= 64*1024`, and updated `q8p::split_ks(width, K) = K > 6656 ? 4 : 2` (`qkv M=16`: `45.2→31.9 us [1.417×]`, `qkv+gate M=16`: `70.1→56.7 us [1.236×]`, `wo M=16`: `25.8→24.7 us [1.043×]`; `down p256` keeps `4`).
  3. **Startup log fix:** `prefill_512=%d (lossless 256)` + `fuse_gu_down=%d`.
- **Standalone & Audits:** `base` `802/802 PASS` (`81+81` byte-exact cells incl. `644K` NaN, `128K` Inf, `2.85M` zeros, `135K` subnormals, `audit.py {'kernels': 470, 'bad': 0}`, `NEW_GPU_FAULTS=0`); `s5/s6/s8/t6/t8` sweeps ALL `PASS` (`audit.py bad=0`). `bmg` `0e/0w`; `lpg` `0e` (0 Muse warnings). **Codex Astra 6.3 `high` (`task-3378`): `GO` (`0/0/5`)**; **Carbon Pro `39fc39e3`: `FIX-FIRST` (`0/1/3`)** — folded P1 `gate_up_p32_ok()` `!same` `y[0]` vs `x` overlap check + all clean P2s (`store_p32` zero-init `y` + `rows>8` quant guard, `int8_p32_ok` `count==1`, `q8p::int8_p32_ok` explicit `spans_ok`, `kq_p32_room` explicit `w.ff_gate.N==F && w.up.N==F`, `q8p::split_ks` `K>6656?4:2`, `fuse_gu_down` log).

## Live Card-0 Benchmark Table (`effort=low`, `ctx=8192`, `kv=f16`, `gen=256`, `B70_HOST_CACHE=0`, `TOTAL_NEW_GPU_FAULTS=0`)
| Run | Mode | VRAM GiB | Code | Math | Prose | Mean tok/s | P2048 | P4096 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `plain_ll` | `lossless` | `20.81` | `25.26` | `25.26` | `25.24` | **`25.254`** | **`464.3`** | **`451.5`** |
| `df2_ll` (`spec=3`) | `lossless` | `22.63` | `49.73` | `59.87` | `39.65` | **`49.749`** | `-` | `-` |
| `df2_bal` (auto) | `balanced` | `22.63` | **`101.72`** | `155.90` | `65.64` | **`107.752`** | **`2,078.4`** | **`2,017.4`** |
| `df2_spd_nogudown` (`FUSE=0`) | `speed` | `22.63` | `107.24` | **`192.20`** | `64.29` | `121.244` | `2,085.6` | `2,020.8` |
| `df2_spd` (auto) | `speed` | `22.63` | **`113.42`** | `174.98` | **`70.88`** | **`119.757`** | **`2,084.3`** | **`2,020.2`** |

- **Lossless `0-ULP` parity:** `plain_ll` & `df2_ll` both match **`3/3` golden oracle** (`dfddca5525e4`/`6b8fa94bc693`/`2876ef1b54c0`). `P2048` (`72bbf20b2ce6`) & `P4096` (`e3e04cea2f5e`) match across all arms.
- **Gains vs Wave-2E:** `df2_bal` **`99.177 → 107.752 (+8.65%, code +20.6%!)`**, `df2_spd` **`115.106 → 119.757 (+4.04%, code +15.9%!, prose +9.4%!)`**, `P4096 2,017.2→2,020.2`, **`0 B` extra VRAM**.
- **Ablation (`B70_MUSE_KQ_FUSE_GU_DOWN=0`):** `FUSE=1` (`p32`, `1.5–2.3×` lower `relL2` error) beats `FUSE=0` on `code` (`113.42 vs 107.24, +5.75%`) and `prose` (`70.88 vs 64.29, +10.25%`); `FUSE=0` happened to get a luckier greedy trajectory on `math` (`28` vs `31` steps → `192.20 vs 174.98`), driving the slightly higher 3-prompt mean (`121.24 vs 119.76`). Hardware `down` is unequivocally **`1.103×` faster (`-1.100 ms/step`)** with `FUSE=1`.

## `B70_PROF=1` Comparison (`df2_spd`, `math 256`, `ms/step`, `31` steps / `255` tok, `8.23 tok/step`)
| Bucket | Wave-2E | Wave-2F | Speedup / Δ | Launches | GB/s |
|---|---:|---:|---:|---:|---:|
| **`wall/step`** | `49.075` | **`48.105`** | **`-0.970 ms`** *(w/ `+0.344 ms` attn)* | **`534.8 (-49.2)`** | **`98.7% busy`** |
| `gate_up` | `18.061` | `18.086` | `1.00×` | `53.7` | **`548.8`** |
| **`down`** | `11.753` | **`10.653`** | **`1.103× (-1.100 ms!)`** | **`52.0 (-52.0!)`** | **`524.4`** |
| `qkv_gate` | `6.005` | `5.991` | `-0.014 ms` | `117.7` | `449.2` |
| `wo` | `2.614` | `2.582` | `-0.032 ms` | `52.0` | `465.2` |
| `head` | `1.812` | `1.803` | `1.00×` | `2.0` | `512.7` |
| `df2_draft` | `5.509` | `5.325` | `-0.184 ms` | `1.0` | `ffn 2.031, head 1.758` |
| `attention` | `1.077` | `1.421` | `+0.344 ms` (step/ctx) | `52.0` | — |

## Safety Checks
- `O mode 1→0→2→0` + `17*23=391`: ALL 5 runs (`ll0/bal1/ll_rt1/spd2/ll_rt2`) identical (`14e42e803951`).
- Coherence CLI: `17 * 23` → **`391`** (`rc=0`).
- Mid-seq `pos_>0` `O mode 99` rejected (`@@ERR bad_option`).
- `code64_ll_rt`: `874876ba89b7`.
- `TOTAL_NEW_GPU_FAULTS=0`.
