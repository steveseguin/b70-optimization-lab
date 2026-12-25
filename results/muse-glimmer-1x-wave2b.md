# Muse-1x Wave-2B (`steve-b70s`, Unsloth `dflash-Q4_K_M` Constant-`s/m` `VNNI=36` Unlock)

- **Host / GPU:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB` VRAM)
- **TU Scope:** `muse_tu.o` ONLY (`muse_glimmer_dflash.hpp`, `muse_glimmer_graph.hpp`, `test_muse_glimmer_stage1_cpu.cpp`; zero `arcane/include/**` edits)
- **Engine SHA-256:** `7a404ea396fe716ce9bb13516b24076c4f3b972a3a82ff08a788a4e96ae80e49` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **Startup Verification:**
  - `[Muse] DFlash-2: 5 blocks, window=2048, Q4_K=uniform (verified), VNNI=36, const s/m=36`
  - `[Muse] DFlash-2 int8 DPAS: on, prefill uniform (lossless off)`
  - **`VRAM`: `22.71 → 22.63 GiB (-0.08 GiB = -80 MB)`**
- **`.ze_info` vs Wave-2A (`8a1cfbcdacd9`):** `images=62`, `kernels=5484 (+5 Wave-29C)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`, `TOTAL_NEW_GPU_FAULTS=0`
- **Audits & Tests:** Carbon Pro (`d004034d`, `GO 0/0`) + Codex Astra 6.3 `high` (`task-2408`, folded P1 `finite_f16()` + `-(dmin*m)` order, P2 test pointer-bounds UB, P3 comment); `stage1_cpu` `-O2` & ASan+UBSan PASS (`MUSE_CONST_SM_OK 36 matrices 9984000 blocks 0 unit`, `MUSE_CPU_OK real`; Wave-2B Claude Opus also verified `2,555,904,000` values `0` differ vs `ggml dequantize_row_q4_K`).

## Golden Lossless Oracle Verification (`effort=low`, `spec=3`, `kv=f16`, `gen=256`)
| Prompt | Wave-2A tok/s | Wave-2B tok/s | Delta | SHA-256 | Match |
|---|---:|---:|---:|---|---|
| `code` | `35.69` | **`36.74`** | `+2.94%` | `dfddca5525e4` | EXACT |
| `math` | `42.81` | **`44.05`** | `+2.90%` | `6b8fa94bc693` | EXACT |
| `prose` | `28.43` | **`29.01`** | `+2.04%` | `2876ef1b54c0` | EXACT |
| **Mean** | `35.642` | **`36.600`** | **`+2.69%`** | `3/3` | **EXACT `0-ULP`** |

## ABBA Live Benchmark (`effort=xhigh` default `--chat`, `ctx=8192`, `kv=f16`, `gen=256`, `3/3` identical SHAs `81afe9`/`d17037`/`12797f`)
| Run | Mode | Spec | `CONST_SM` | VRAM | Code | Math | Prose | Mean tok/s | P2048 | P4096 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `df2_ll_off` | `lossless` | `3` | `0` | `22.71` | `35.82` | `45.85` | `34.26` | **`38.642`** | `337.8` | `335.0` |
| `df2_ll` | `lossless` | `3` | `1` | `22.63` | `36.64` | `46.96` | `35.12` | **`39.574`** | `327.6` | `329.7` |
| `df2_bal` | `balanced` | `0` | `1` | `22.63` | `34.24` | `50.48` | `28.27` | **`37.662`** | `354.1` | `355.1` |
| `df2_spd_off` | `speed` | `0` | `0` | `22.71` | `21.60` | `48.30` | `20.40` | **`30.099`** | `350.6` | `353.3` |
| `df2_spd` | `speed` | `0` | `1` | `22.63` | `22.39` | `50.25` | `21.58` | **`31.405`** | `354.1` | `354.6` |

*(Lossless `df2_ll` `P2048` shifted `337.8 → 327.6 [-3.02%]`, `P4096` `335.0 → 329.7 [-1.58%]`, well inside the 5% gate.)*

## `B70_PROF=1` Drafter Speedup (`df2_spd`, `math 256`, `ms/step`)
| Bucket | Wave-2A (`VNNI=0`) | Wave-2B (`VNNI=36`) | Speedup |
|---|---:|---:|---:|
| `df2_qkv` | `3.193` | **`0.296`** | **`10.79×`** |
| `df2_commit` | `2.444` | **`0.357`** | **`6.85×`** |
| `df2_ffn` | `8.469` | **`2.128`** | **`3.98×`** |
| `df2_wo` | `0.685` | **`0.230`** | **`2.98×`** |
| **Non-head drafter total** | `13.413` | **`3.747`** | **`3.58×`** |
| `df2_head` (target `Q5_K`, **Wave-2C**) | `4.774` | `4.886` | `deferred` |
| **`df2_draft` total** | `18.187` | **`8.633`** | **`2.11×`** |

## Safety Checks
- `O mode 1→0→2→0` roundtrip + `17*23=391`: ALL 5 runs (`ll0/bal1/ll_rt1/spd2/ll_rt2`) identical (`e01b88299295`).
- Mid-seq `pos_>0` `O mode 1` rejected (`@@ERR bad_option`).
- `code64_ll_rt`: `874876ba89b7` (exact match with Wave-2A `prof_plain_ll`).
- `TOTAL_NEW_GPU_FAULTS=0`.

## Next: **Wave-2C** (`muse_glimmer_kq_int8.hpp`)
In-place Xe2 `Q5_K`/`Q6_K` XMX tile repack + INT8-activation DPAS + `0-ULP` `SimtXmxQ5K/Q6K` covering **`~206.7 ms/step` (`84.7%` of `df2_spd` wall + `df2_head 4.89 ms`)**, `0 B` extra weight/scratch VRAM.
