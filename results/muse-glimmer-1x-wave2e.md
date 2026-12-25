# Muse-1x Wave-2E (`steve-b70s`, De-Spilled `SplitKernel` `WK=1/4` + `ToKqScratch` Fusions)

- **Host / GPU:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB` VRAM)
- **TU Scope:** `muse_tu.o` ONLY (`muse_glimmer_{kq_int8,norm_fast,gqa16_decode,q8p_int8,graph}.hpp`, `test_muse_2e_kq_fuse_gpu.cpp`; zero `arcane/include/**` edits, zero `deepseek41_*.hpp` includes)
- **Engine SHA-256:** `238ebba0ea741d077157314c44a6cb3c50d610071a55901f7a101726dad9a493` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **`.ze_info` vs Wave-2D (`00886f5280fa`):** `images=63`, `kernels=5649 (+8)`, **`spills=19 (+0)`**, `private_kernels=19 (+0)`, **`thread_buffer_kernels=44 (48→44, -4!)`**, **`new_or_changed=[]`**, raw `per_thread_memory_buffers` audit: **`{'kernels': 560, 'bad': 0}`**, `TOTAL_NEW_GPU_FAULTS=0`.
- **Changes:**
  1. De-spilled `kq::SplitKernel<..., GU=true>` by running `g=0` (gate) then `g=1` (up) sequentially (`#pragma unroll 1`) via SLM (`1024 B` for `WK=1,WM=1`, `16384 B` for `WK=4,WM=2`, with `static_assert(SLM <= 64*1024)`), eliminating `192–1,536 B/thread` hidden `per_thread_memory_buffers` scratch. Tuned `gate_up` dispatch directly to `WK=1` (`M<=16`, `536–545 GB/s`, `1.29–1.37×` vs Wave-2C) and `WK=4` (`M=17..32`, `1.19–1.23×` vs Wave-2C); skipped `i==1` SLM/SwiGLU/store when `WK==1, GU==true, rows<=8`.
  2. Extracted `kq::ToScratch` and `kq::int8_ok()` + `q8p::int8_ok()`, and fused `PostNormKernel<ToScratch>`, `EsimdGqa16MergeGateQuantKernel<ToScratch>`, and `AttnGateKqQuantKernel` for `UD-Q5_K_XL` (`B70_MUSE_KQ_FUSE_QUANT=1` default, `=0` fallback; `B70_MUSE_KQ_{POST_NORM,ATTN_GATE,MERGE_GATE}_QUANT`), strictly gated off in Lossless.
- **Standalone & Audits:**
  - `p1` (`split` + ABBA bench): `GPU_MUSE_2E_PARTIAL PASS checks=768 failures=0` (`0-ULP` vs Wave-2C; `NEW_GPU_FAULTS=0`).
  - `p2` (`quant/norm/gate/merge/chain`): `GPU_MUSE_2E_PARTIAL PASS checks=1160 failures=0` (`13,578` rounded rows, `62,066` NaN, `27,159` zero scales, `audit.py {'kernels': 477, 'bad': 0}`; `NEW_GPU_FAULTS=0`).
  - Syntax: `bmg rc=0 errors=0 warnings=0`; `lpg rc=0 errors=0` (0 Muse warnings).
  - **Carbon Pro `a097bfed`:** **`GO`** (`0 P0 / 0 P1 / 5 P2`).
  - **Codex Astra 6.3 `high` (`task-3208`):** `FIX-FIRST` (`0 P0`, 2 Bal/Spd parity notes — kept `WK=1/4` for Bal/Spd since Lossless uses `try_exact()` bit-exact, and `0xffc00000` vs `0x7fc00000` qNaN sign in residual `x` is pre-existing from Wave-1E `PostNormKernel` on synthetic row 11; 4 P2s). Folded all clean P2s (`q8p::int8_ok()`, `is_in_order()` in `kq_ready()`, `SLM <= 64*1024`, `WK==1` `i==1` skip).

## Live Card-0 Benchmark Table (`effort=low`, `ctx=8192`, `kv=f16`, `gen=256`, `B70_HOST_CACHE=0`, `TOTAL_NEW_GPU_FAULTS=0`)
| Run | Mode | VRAM GiB | Code | Math | Prose | Mean tok/s | P2048 | P4096 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `plain_ll` | `lossless` | `20.81` | `25.26` | `25.26` | `25.25` | **`25.257`** | **`464.4`** | **`451.4`** |
| `df2_ll` (`spec=3`) | `lossless` | `22.63` | `49.73` | `59.88` | `39.66` | **`49.755`** | `-` | `-` |
| `df2_bal` (auto) | `balanced` | `22.63` | `84.31` | `148.99` | `64.23` | **`99.177`** | **`2,076.2`** | **`2,013.7`** |
| `df2_spd_nofuse` (`FUSE=0`) | `speed` | `22.63` | `96.60` | `180.33` | `63.98` | `113.637` | `2,071.1` | `2,001.8` |
| `df2_spd` (auto) | `speed` | `22.63` | `97.84` | **`182.68`** | `64.80` | **`115.106`** | **`2,086.5`** | **`2,017.2`** |

- **Lossless `0-ULP` parity:** `plain_ll` & `df2_ll` both match **`3/3` golden oracle** (`dfddca5525e4`/`6b8fa94bc693`/`2876ef1b54c0`). `P2048` (`72bbf20b2ce6`) & `P4096` (`e3e04cea2f5e`) match across all arms.
- **Gains vs Wave-2D:** `df2_bal` **`87.724 → 99.177 (+13.1%, prose +20.4%!)`**, `df2_spd` **`98.615 → 115.106 (+16.7%, math 140.00→182.68 [+30.5%]!)`**, `P2048 2,079.8→2,086.5`, `P4096 2,002.3→2,017.2`, **`0 B` extra VRAM**.
- **Clean ablation (`B70_MUSE_KQ_FUSE_QUANT=0`):** All 3 decode SHAs + `P2048`/`P4096` are **bit-identical** between `FUSE=1` and `FUSE=0`; `ToKqScratch` fusions add **`+1.47 tok/s (+1.29%)`** on top of de-spill + `WK=1` (`+15.02 tok/s, +15.2%`).

## `B70_PROF=1` Comparison (`df2_spd`, `math 256`, `ms/step`, `29` steps / `255` tok, `8.79 tok/step`)
| Bucket | Wave-2D | Wave-2E | Speedup / Δ | Launches | GB/s |
|---|---:|---:|---:|---:|---:|
| **`wall/step`** | `56.159` | **`49.075`** | **`1.144× (1.535× vs W2C!)`** | **`584.0 (-199.1)`** | **`98.7% busy`** |
| `idle_gaps` | `0.695` | **`0.616`** | `-0.079 ms` | — | — |
| `gate_up` | `24.417` | **`18.061`** | **`1.352× (-6.356 ms!)`** | `52.0` | **`549.6`** |
| `down` (**Wave-2F!**) | `11.959` | **`11.753`** | `1.018×` | **`104.0`** (`52` quant!) | `475.3` |
| `qkv_gate` | `6.289` | **`6.005`** | `1.047×` | `117.0 (-46.3)` | `448.1` |
| `wo` | `2.895` | **`2.614`** | `1.107×` | `52.0` | `459.5` |
| `attn_gate` | `52 lnch` | **`0 lnch`** | **eliminated** | **`0.0`** | — |
| `df2_draft` | `5.472` | `5.509` | `1.00×` | `1.0` | `ffn 2.104, head 1.815` |
| `head` | `1.809` | `1.812` | `1.00×` | `2.0` | `510.2` |
| `attention` | — | `1.077` | — | `52.0` | — |
| `post_norm_add` | — | `0.695` | — | `104.0` | — |
| `qk_norm_rope_kv` | — | `0.429` | — | `52.0` | — |

## Safety Checks
- `O mode 1→0→2→0` + `17*23=391`: ALL 5 runs (`ll0/bal1/ll_rt1/spd2/ll_rt2`) identical (`14e42e803951`).
- Coherence CLI: `17 * 23` → **`391`** (`rc=0`).
- Mid-seq `pos_>0` `O mode 99` rejected (`@@ERR bad_option`).
- `code64_ll_rt`: `874876ba89b7`.
- `TOTAL_NEW_GPU_FAULTS=0`.
