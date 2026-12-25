# Muse-1x Wave-2A (`steve-b70s`, `UD-Q5_K_XL` + `dflash-Q4_K_M` Enablement & Baseline)

- **Host / GPU:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB` VRAM, `117 GiB` RAM)
- **TU Scope:** `muse_tu.o` ONLY (`muse_glimmer_graph.hpp`, `muse_glimmer_dflash.hpp`, `test_muse_glimmer_stage1_cpu.cpp`; zero `arcane/include/**` edits)
- **Engine SHA-256:** `8a1cfbcdacd9add4260e1bd1aa6de471f635092bbe50861c676fdc4270472e86` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **Primary Model:** `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf` (`21.78 GB` / `20.27 GiB` tensors, `731` tensors: `Q5_K=125, Q6_K=168, Q8_0=125, F32=313`; all 731 encode `n_dims==4` with singleton `ne[2:]==1`)
- **Primary Drafter:** `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.88 GB`, `81` tensors: `Q4_K=36, BF16=13, F32=32`)
- **Golden Lossless SHA-256 (`UD-Q5_K_XL`):** `code=dfddca5525e4`, `math=6b8fa94bc693`, `prose=2876ef1b54c0` (`3/3` exact across ALL 6 runs)
- **`.ze_info` vs Wave-1I (`9988543d4a91`):** `images=62`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`, `TOTAL_NEW_GPU_FAULTS=0`
- **Audits & Tests:** Carbon Pro (`cf936d80`) + Codex Astra 6.3 `high` (`task-2230`, `CODEX_RC=0`) — all P1/P2 folded; `stage1_cpu` `MUSE_CPU_OK real` on both `UD-Q5_K_XL` and Meta `INT4-Q4_K`; `tu.sh rc=0 0w`, `lpg.sh rc=0 0e`.
- **Disk cleanup:** Deleted Meta `INT4-Q4_K` GGUFs (`~17.6 GB`) after regression smoke passed `3/3` old golden oracle (`6c48b26035f1`/`99a6573e921d`/`8696824e2324`); `/` now has `108G` free. (`Q4_K` code path preserved.)

## Baseline Benchmark Table (`ctx=8192`, `kv=f16`, `gen=256`, `TOTAL_NEW_GPU_FAULTS=0`)

| Run | Mode | Spec | VRAM GiB | Code | Math | Prose | Mean tok/s | f100 Mean | P2048 | P4096 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_ll` | `lossless` | `0` | `20.81` | `20.52` | `20.53` | `20.37` | **`20.474`** | `20.65` | `346.4` | `338.9` |
| `plain_bal` | `balanced` | `0` | `20.81` | `20.64` | `20.59` | `20.48` | **`20.572`** | `20.76` | `358.8` | `356.9` |
| `plain_spd` | `speed` | `0` | `20.81` | `20.61` | `20.47` | `20.39` | **`20.492`** | `20.69` | `358.4` | `356.6` |
| `df2_ll` | `lossless` | `3` | `22.71` | `35.69` | `42.81` | `28.43` | **`35.642`** | `39.21` | `341.6` | `336.9` |
| `df2_bal` | `balanced` | `0` | `22.71` | `29.24` | `43.33` | `21.77` | **`31.446`** | `33.15` | `355.0` | `355.6` |
| `df2_spd` | `speed` | `0` | `22.71` | `19.42` | `38.20` | `13.69` | **`23.771`** | `28.13` | `354.8` | `355.6` |
| `meta_plain_ll` | `lossless` | `0` | `14.37` | `36.07` | `36.08` | `36.10` | **`36.081`** | `36.27` | `-` | `-` |
| `meta_df2_ll` | `lossless` | `3` | `16.19` | `60.67` | `68.27` | `46.48` | **`58.472`** | `62.69` | `-` | `-` |

## `B70_PROF=1` Breakdown

### `df2_spd` `math` 256-tok (`27` steps, `9.44 tok/step`, `wall=244.093 ms/step`, `gpu_busy=99.6%`, `launches=1195.0/step`)
| Bucket | ms/step | % wall | lnch/stp | GB/s |
|---|---:|---:|---:|---:|
| `gate_up` | `93.662` | `38.37%` | `260.0` | `106.0` |
| `down` | `79.108` | `32.41%` | `104.0` | `70.6` |
| `qkv_gate` | `27.284` | `11.18%` | `416.0` | `98.6` |
| `df2_draft` | `18.187` | `7.45%` | `1.0` | `df2_ffn=8.47, df2_head=4.77, df2_qkv=3.19, df2_commit=2.44` |
| `wo` | `11.563` | `4.74%` | `104.0` | `103.9` |
| `head` | `8.119` | `3.33%` | `2.0` | `113.9` |
| `attention` | `1.427` | `0.58%` | `52.0` | - |

### `plain_ll` `code` 64-tok (`wall=47.732 ms/step`, `gpu_busy=98.9%`, `launches=734.0/step`)
| Bucket | ms/step | % wall | lnch/stp | GB/s |
|---|---:|---:|---:|---:|
| `gate_up` | `19.395` | `40.63%` | `156.0` | `511.8` |
| `down` | `13.473` | `28.23%` | `52.0` | `414.6` |
| `qkv_gate` | `6.460` | `13.53%` | `208.0` | `416.5` |
| `wo` | `3.058` | `6.41%` | `52.0` | `392.8` |
| `attention` | `2.222` | `4.66%` | `52.0` | - |
| `head` | `1.648` | `3.45%` | `1.0` | `561.0` |

## Wave-2B Key Discoveries
1. **`dflash-Q4_K_M` constant non-unit `s/m`:** Unsloth's drafter is 100% uniform (`non_eq_sc=0`), with constant non-unit `s`/`m` per block (e.g. `fc.weight`: `s=1, m=43`; `blk.0.attn_q`: `s=17, m=5`), causing `q4k_muse_vnni::uniform_rows` to reject it (`Q4_K=generic, VNNI=0`). Folding `d_eff = d*s, dm_eff = dm*m` unlocks `VNNI=36` + all Wave-1B–1H drafter kernels (`df2_draft 18.2 -> ~5 ms`).
2. **`UD-Q5_K_XL` `70.6–113.9 GB/s` → `~500 GB/s` XMX/INT8 headroom:** Target `gate_up`, `down`, `qkv_gate`, `wo`, `head` currently hit `dispatch_gemv_mr` (~4–5× below BMG-G31 peak). Native Xe2 `Q5_K`/`Q6_K`/`Q8_0` VNNI/XMX DPAS + INT8-activation kernels (following `deepseek41_q6k5k_int8_fast.hpp` / `deepseek41_q8p_int8_fast.hpp` templates inside `muse_tu.o`) offer **5–6×** speedup headroom on `DF2 Speed` and `P2048/P4096`.
