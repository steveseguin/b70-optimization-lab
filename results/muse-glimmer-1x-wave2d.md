# Muse-1x Wave-2D (`steve-b70s`, `Q8_0_P` Planar INT8 DPAS + `prefill_rows()=512`)

- **Host / GPU:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB` VRAM)
- **TU Scope:** `muse_tu.o` ONLY (`muse_glimmer_q8p_int8.hpp`, `muse_glimmer_graph.hpp`, `test_muse_2d_q8p_int8_gpu.cpp`; zero `arcane/include/**` edits, zero `deepseek41_*.hpp` includes)
- **Engine SHA-256:** `00886f5280fa7e19cc79af3358e30fddd5fbe9c04e1544103c78b251bd2999cb` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **Startup Log:** `[Muse] Q8_0_P XMX: 124 matrices (skipping token_embd), int8 min_M=5, prefill_512=0` (Lossless) / `1` (Bal/Spd) + `KQ XMX tiles: 285 (Q5_K=117 Q6_K=168)` + `VNNI=36, const s/m=36`
- **`.ze_info` vs Wave-2C (`3ea85efd9bb1`):** `images=63`, `kernels=5641 (+75)`, **`spills=19 (+0)`**, `private_kernels=19 (+0)`, `thread_buffer_kernels=48 (+0)`, **`new_or_changed=[]`**, `TOTAL_NEW_GPU_FAULTS=0`
- **Standalone & Audits:** `GPU_MUSE_2D_PARTIAL PASS checks=2641 failures=0` (`repack 403/403`, `exact 2376/2376 0-ULP` incl. Codex's `(-3,+3)`/`(+3,-3)` adversarial FMA trap, `accuracy 2640/2640` incl. `blk.20/23.ffn_down` heavy, `K=1024`, `K=33*256`, `M=33/129/257`, `Q5_K` sharing, NaN/Inf/zero; `0` bad `q8p::` kernels; `NEW_GPU_FAULTS=0`); **Carbon Pro `4152426d` (`GO 0/0`)** + **Codex Astra 6.3 `xhigh` cumulative `task-2897` (`FIX-FIRST` -> both P1s & P2/P3 folded & re-verified `0-ULP`)**.

## Live Card-0 Benchmark Table (`effort=low`, `ctx=8192`, `kv=f16`, `gen=256`, `B70_HOST_CACHE=0`, `TOTAL_NEW_GPU_FAULTS=0`)
| Run | Mode | VRAM GiB | Code | Math | Prose | Mean tok/s | P2048 | P4096 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `plain_ll_q8off` | `lossless` | `20.81` | `24.31` | `-` | `-` | `24.311` | `467.1` | `453.0` |
| `plain_ll` | `lossless` | `20.81` | `25.27` | `25.26` | `25.24` | **`25.258`** | **`464.6`** | **`451.3`** |
| `df2_ll` (`spec=3`) | `lossless` | `22.63` | `49.71` | `59.85` | `39.63` | **`49.731`** | **`425.8`** | **`426.1`** |
| `df2_bal` (auto) | `balanced` | `22.63` | `75.39` | `134.42` | `53.36` | **`87.724`** | **`2,066.1`** | **`2,005.0`** |
| `df2_spd_q8off` | `speed` | `22.63` | `80.34` | `122.36` | `42.82` | `81.840` | `1,561.8` | `1,528.7` |
| `df2_spd_p256` | `speed` | `22.63` | `-` | `-` | `-` | `-` | `1,837.2` | `1,780.1` |
| `df2_spd` (auto) | `speed` | `22.63` | `98.45` | `140.00` | `57.40` | **`98.615`** | **`2,079.8`** | **`2,002.3`** |

- **Lossless `0-ULP` parity:** `plain_ll` & `df2_ll` both match **`3/3` golden oracle** (`dfddca5525e4`/`6b8fa94bc693`/`2876ef1b54c0`). `P2048` (`72bbf20b2ce6`) & `P4096` (`e3e04cea2f5e`) are **bit-identical** between `Q8P_XMX=1` and `Q8P_XMX=0`.
- **Gains vs Wave-2C:** `plain_ll` **`24.898 → 25.258 (+1.45%, 95.7% of 26.4 DRAM floor!)`**, `df2_bal` **`76.957 → 87.724 (+14.0%, math 134.42!)`**, `df2_spd` **`81.809 → 98.615 (+20.5%, code 98.45, math 140.00!)`**, **`P2048` `1,380.4 → 2,079.8 (+50.7%!)`**, **`P4096` `1,348.0 → 2,002.3 (+48.5%!)`**, **`0 B` extra permanent VRAM**.
- **Clean ablations:** `Q8_0_P` contributes **`+16.78 tok/s` decode (`+20.5%`) + `+276..280 tok/s` prefill**; `prefill_rows()=512` contributes **`+222..243 tok/s` prefill (`+13.2%`)**.

## `B70_PROF=1` Comparison (`df2_spd`, `math 256`, `ms/step`)
| Bucket | Wave-2C | Wave-2D | Speedup | GB/s |
|---|---:|---:|---:|---:|
| **`wall/step`** | `75.340` | **`56.159`** | **`1.34× (4.06× vs W2B!)`** | **`98.8% busy`** |
| `idle_gaps` | `3.719` | **`0.695`** | **`5.35× lower`** | — |
| `launches/step` | `966.4` | **`783.1`** | **`-183.3/step`** | — |
| `gate_up` (**Wave-2E #1!**) | `24.805` | **`24.417`** | `1.02×` | `406.5` (`43.5%` wall) |
| `down` | `16.922` | **`11.959`** | **`1.41×`** | **`467.1`** |
| `qkv_gate` | `15.387` | **`6.289`** | **`2.45×`** | **`427.8`** (`163.3 lnch`) |
| `wo` | `4.598` | **`2.895`** | **`1.59×`** | **`414.9`** |
| `head` / `df2_head` | `1.805 / 1.807` | `1.809 / 1.807` | `1.00×` | `511.1` |
| `df2_draft` total | `5.461` | `5.472` | `1.00×` | `3.32× vs W2A` |

## `B70_PROF=1` `plain_ll` (`code 64`, `0-ULP`, `40.223 ms/step`, `99.1%` busy)
`gate_up=17.609 ms (563.7 GB/s)`, `down=10.109 ms (552.6 GB/s)`, `qkv_gate=5.361 ms (502.0 GB/s)`, `wo=2.264 ms (530.6 GB/s)`, `attention=2.035 ms`, `head=1.582 ms (584.6 GB/s)`.

## Safety Checks
- `O mode 1→0→2→0` + `17*23=391`: ALL 5 runs (`ll0/bal1/ll_rt1/spd2/ll_rt2`) identical (`14e42e803951`).
- Mid-seq `pos_>0` `O mode 99` rejected (`@@ERR bad_option`).
- `code64_ll_rt`: `874876ba89b7` (exact match with `plain_ll_q8off` & Wave-2C).
- `TOTAL_NEW_GPU_FAULTS=0`.

## Controls
- `B70_MUSE_Q8P_XMX=0` (reverts 124 non-emb `Q8_0` matrices to raw layout)
- `B70_MUSE_Q8P_MIN_M=5` (crossover verified optimal across `qkv`, `wo`, `attn_gate`)
- `B70_MUSE_KQ_PREFILL_512=0` (reverts Bal/Spd prompt chunking to `256`)

## Next: **Wave-2E**
Design Scout (`213501f0`) evaluating: `gate_up` (`43.48%` wall, `406.5` vs `563.7 GB/s` plain_ll) + `ToKqScratch` fused norm/gate quant (`-156` launches/step), `Wide-DDTree M=32` unlock on `UD-Q5_K_XL`, and optional Hybrid KV (`39× f16 SWA + 13× q8_0 global` for `1M` ctx in Bal/Spd).
