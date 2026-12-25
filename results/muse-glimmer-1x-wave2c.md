# Muse-1x Wave-2C (`steve-b70s`, `Q5_K`/`Q6_K` In-Place Xe2 XMX + INT8 DPAS + `0-ULP` `SimtXmx`)

- **Host / GPU:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB` VRAM)
- **TU Scope:** `muse_tu.o` ONLY (`muse_glimmer_kq_int8.hpp`, `muse_glimmer_graph.hpp`, `muse_glimmer_dflash.hpp`, `test_muse_2c_kq_int8_gpu.cpp`; zero `arcane/include/**` edits, zero `deepseek41_*.hpp` includes)
- **Engine SHA-256:** `3ea85efd9bb130b6066502314a4005ac4f3dd473afd770fb3271ee4d8d53607a` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **Startup Log:** `[Muse] KQ XMX tiles: 285 (Q5_K=117 Q6_K=168), int8 min_M=5 (lossless exact)` + `DFlash-2: ... VNNI=36, const s/m=36`
- **`.ze_info` vs Wave-2B (`7a404ea396fe`):** `images=63`, `kernels=5566 (+82)`, **`spills=19 (+0)`**, `private_kernels=19 (+0)`, **`new_or_changed=[]`**, `TOTAL_NEW_GPU_FAULTS=0`
- **Standalone & Audits:** `GPU_MUSE_2C PASS checks=1068 failures=0` (`315/315` `Q5_K` + `315/315` `Q6_K` `SimtXmx` `0-ULP`; `55/55` + `55/55` `ExactPrefill` `0-ULP`; post-audit `GPU_MUSE_2C_PARTIAL PASS checks=1068 failures=0`); **Carbon Pro `998b784a` (`GO 0/0`)** + **Codex Astra 6.3 `high` `task-2634` (`FIX-FIRST` -> all P1/P2/P3 folded)**.

## Live Card-0 Benchmark Table (`effort=low`, `ctx=8192`, `kv=f16`, `gen=256`, `TOTAL_NEW_GPU_FAULTS=0`)
| Run | Mode | VRAM GiB | Load | Code | Math | Prose | Mean tok/s | P2048 | P4096 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_ll_off` | `lossless` | `20.81` | `32.8s` | `20.59` | `-` | `-` | **`20.590`** | **`346.4`** | **`338.6`** |
| `plain_ll` | `lossless` | `20.81` | `31.5s` | `24.73` | `24.98` | `24.99` | **`24.898`** | **`463.8`** | **`450.0`** |
| `df2_ll` | `lossless` | `22.63` | `34.2s` | `49.20` | `60.36` | `39.89` | **`49.816`** | **`427.2`** | **`426.7`** |
| `df2_bal` | `balanced` | `22.63` | `34.2s` | `64.91` | `117.84` | `48.12` | **`76.957`** | **`1380.4`** | **`1347.2`** |
| `df2_spd_off` | `speed` | `22.63` | `34.3s` | `20.54` | `39.82` | `14.19` | **`24.849`** | **`358.1`** | **`356.8`** |
| `df2_spd` | `speed` | `22.63` | `34.2s` | `80.40` | `122.21` | `42.82` | **`81.809`** | **`1380.4`** | **`1348.0`** |

- **Lossless `0-ULP` parity:** `plain_ll` & `df2_ll` both match **`3/3` golden oracle** (`dfddca5525e4`/`6b8fa94bc693`/`2876ef1b54c0`). Long-prompt `P2048` (`6023be782a7f`) & `P4096` (`877f1c43fef1`) are **bit-identical** between `KQ_XMX=1` and `KQ_XMX=0`!
- **Gains vs Wave-2A:** `plain_ll` **`20.474 → 24.898 (+21.6%, 94.3% of 26.4 DRAM floor!)`**, `df2_ll` **`35.642 → 49.816 (+39.8%)`**, `df2_bal` **`31.446 → 76.957 (2.45×!)`**, `df2_spd` **`23.771 → 81.809 (3.44×!)`**, **`P2048` `354.8 → 1,380.4 (3.89×!)`**, **`P4096` `355.6 → 1,348.0 (3.79×!)`**, **`0 B` extra VRAM**, load `34.2s` (faster than Wave-2A `35.6s`).

## `B70_PROF=1` Comparison (`df2_spd`, `math 256`, `ms/step`)
| Bucket | Wave-2B | Wave-2C | Speedup | GB/s |
|---|---:|---:|---:|---:|
| **`wall/step`** | `228.194` | **`75.340`** | **`3.03×`** | `95.1% busy` |
| `gate_up` | `91.438` | **`24.805`** | **`3.69×`** | **`400.2`** |
| `down` | `77.479` | **`16.922`** | **`4.58×`** | **`330.1`** |
| `qkv_gate` (**Wave-2D #1!**) | `26.812` | **`15.387`** | `1.74×` | `174.9` (36× `Q8_0`!) |
| `wo` | `11.662` | **`4.598`** | **`2.54×`** | `261.3` (8× `Q8_0`!) |
| `head` | `7.950` | **`1.805`** | **`4.40×`** | **`512.1`** |
| `df2_head` | `4.886` | **`1.807`** | **`2.70×`** | — |
| `df2_draft` total | `8.633` | **`5.461`** | `3.33× vs W2A` | — |

## `B70_PROF=1` `plain_ll` (`code 64`, `0-ULP`, `42.018 ms/step`)
`gate_up=17.601 ms (564.0 GB/s)`, `down=10.194 ms (548.0 GB/s)`, `qkv_gate=5.646 ms (476.6 GB/s)`, `wo=2.298 ms (522.7 GB/s)`, `attention=2.039 ms`, `head=1.584 ms (583.8 GB/s)`.

## Safety Checks
- `O mode 1→0→2→0` + `17*23=391`: ALL 5 runs (`ll0/bal1/ll_rt1/spd2/ll_rt2`) identical (`e01b88299295`).
- Mid-seq `pos_>0` `O mode 1` rejected (`@@ERR bad_option`).
- `code64_ll_rt`: `874876ba89b7` (exact match with `plain_ll_off` & Wave-2A).
- `TOTAL_NEW_GPU_FAULTS=0`.

## Next: **Wave-2D**
1. **`Q8_0 → Q8_0_P` in-place repack + INT8 DPAS** for the 124 non-emb `Q8_0` matrices (`qkv_gate 15.39 ms [20.4%!]`, `8× wo`, `4× down`, `4× attn_gate`).
2. **Unlock `kPrefill=512`** (`prefill_rows()` currently caps mixed `UD-Q5_K_XL` at `256`!) to hit `M=512` `5.1–7.1×` (`P2048 1,380 → ~1,800–2,100 tok/s`).
3. Optional **Hybrid KV (`39× f16 SWA + 13× q8_0 global`)** for full `1M` ctx in Balanced/Speed.
