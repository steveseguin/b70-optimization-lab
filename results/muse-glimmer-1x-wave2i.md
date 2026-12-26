# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2I Receipt

- **Binary:** `3c1d604dfabcbaa0857bdc81f12d9d77b619a0682271550c8f1f5edf3bb7cffa` (baseline Wave-2H `0a5fbb3990f1ef9e210927ec57cfa978819d13aea70b35f8c171d77067fa1340`)
- **Scope:** `muse_tu.o` ONLY (`muse_glimmer_{kq_int8,q8p_int8,dflash,graph}.hpp`, `test_muse_2i_hints_head_embed_gpu.cpp`)
- **Build & Spill Audits:** `6/8` cached TUs reused (`mla_moe_tu.o` + `muse_tu.o` compiled), `images=63`, `kernels=5715 (+20)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`, raw `audit.py {'kernels': 609, 'bad': 0}`.

## Key Changes
1. **`Q5_K` Past-L2 Streaming Hints (`B70_MUSE_KQ_STREAM_L2=1|0`, `kPastL2`: `L1=streaming, L2=uncached`):** Enabled strictly for `Q5_K && M <= 16`. Cold-DRAM microbenchmarks show `Q5_K gate_up` **`337.4 → 325.5 us (561.5 GB/s, 1.037×)`** and `Q5_K head` **`1816.7 → 1742.1 us (530.7 GB/s, 1.043×)`**, while `Q6_K` (`0.379–0.414×`) and `Q8_0_P` (`0.225–0.279×`) catastrophically regress with `L2=uncached` and remain `L2=cached` / `Hint::none`. Skipped unused `slm_init<64>()` when `WK==1 && !GU`.
2. **Fused `HeadArgmax` (`B70_MUSE_KQ_HEAD_ARGMAX=1|0`) + Layer-51 `head_norm` Fuse (`B70_MUSE_KQ_FUSE_HEAD_NORM=1|0`):** `HeadArgmaxSplitKernel` + `HeadArgmaxFoldKernel` keep greedy picks in registers/partials (~1.5 MiB inside `logits_`, `0 B` extra VRAM) with exact `sycl::tanh` fold and `kHeadUnresolved` recompute fallback. Cold-DRAM `Q5_K head+pick M=16`: **`1919.5 → 1839.3 → 1768.6 us (522.8 GB/s, 1.085×!)`**. Live `head + pick + head_norm`: **`1.904 → 1.772 ms (-0.132 ms, 4 → 2 lnch, 509.5 → 521.7 GB/s)`**, `df2_head`: **`1.812 → 1.741 ms (-0.071 ms)`**.
3. **Host-RAM `token_embd` (`B70_MUSE_HOST_EMBED=0|1`, default `0`):** Keeps `token_embd.weight` (`1,428,883,456 B` / `1.331 GiB` `Q8_0`) in host RAM with ~3.62 MiB device staging (`tp_ > 1` warns+ignores; `dflash` `set_host_embed(cb)` hook). Lossless-safe `0-ULP` (`plain_ll_host_embed` hits `3/3` golden SHAs at `25.196` vs `25.252 tok/s`, **`-1.32 GiB` VRAM** `20.81 → 19.49 GiB`).
   - **Full `512K` (`524288`) `f16` KV + DFlash-2:** **`VRAM = 27.70 GiB`**, `rc=0`, `17*23=391` PASS!
   - **Full `1M` (`1048576`) Hybrid KV + DFlash-2:** **`VRAM = 28.11 GiB`** (down from `29.44 GiB`!), `rc=0`, `17*23=391` PASS!

## Audits & Standalone Verification (0 P0s)
- **Carbon Pro (`bc3335e4`):** **`SHIP`** (`0 P0 / 0 P1 / 3 P2`).
- **Codex Astra 6.3 `high`:** `FIX-FIRST` (`0 P0 / 3 P1 / 2 P2`) — caught `kTanhOne=9.01f < 9.010913f` FP32 `tanh` saturation boundary.
- **Fixes folded:** raised `kTanhOne` `9.01f → 10.0f`; `ids.template bit_cast_view<float>()` before `block_store<float, 8>`; tightened `softcap >= 1e-3f`; explicit `quality_.mode == QualityMode::Lossless ||` in `kq_head_ready()`; reset/cleared `host_embed_` state.
- **Post-fix `final3`:** **`GPU_MUSE_2I PASS checks=2211 failures=0`**, `audit.py {'kernels': 621, 'bad': 0}`, `syn.sh bmg rc=0 errors=0 warnings=0`, `lpg rc=0 errors=0`, `NEW_GPU_FAULTS=0`. Exhaustive `tanh` check over `557,842,434` floats (`near_tanh <= 2.38e-7`, `softcap <= 1.87e-7`); argmax edge suite hit `saturated=639, Inf=6/72, NaN=90, tied=1219`.

## Live Card-0 Results (`UD-Q5_K_XL` + `dflash-Q4_K_M`, `effort=low`, `gen=256`, `TOTAL_NEW_GPU_FAULTS=0`)
| Arm | Ctx / KV | Mean tok/s | Code | Math | Prose | P2048 | P4096 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `plain_ll` | `8K / f16` | `25.252` | `25.257` | `25.251` | `25.247` | `464.5` | `450.8` | 3/3 golden SHAs + P2048/P4096 exact (`20.81 GiB`) |
| `plain_ll` (`HOST_EMBED=1`) | `8K / f16` | `25.196` | `25.178` | `25.207` | `25.203` | — | — | 3/3 golden SHAs (`19.49 GiB`, `-1.33 GiB` VRAM) |
| `df2_ll` (`spec=3`) | `8K / f16` | `49.656` | `49.705` | `59.759` | `39.504` | — | — | 3/3 golden SHAs (`22.63 GiB`) |
| `df2_bal` (auto) | `8K / f16` | **`104.753`** | `96.374` | `157.631` | `60.253` | `2,070.6` | `2,011.6` | Up from `104.470` |
| **`df2_spd` (auto)** | `8K / f16` | **`124.995`** | **`114.054`** | **`195.226`** | **`65.704`** | `2,079.5` | `2,015.0` | **`wall=47.656 ms`, `522.0 lnch` (ATH!)** |
| **`df2_spd` (`HOST_EMBED=1`)** | **`512K / f16`** | — | — | — | — | — | — | **`VRAM=27.70 GiB`, `17*23=391` PASS** |
| **`df2_spd` (`HYB=1, HE=1`)** | **`1M / q8_0`** | — | — | — | — | — | — | **`VRAM=28.11 GiB`, `17*23=391` PASS** |

### `B70_PROF` Ablation (`df2_spd math`, identical SHA `137ea453dd44`, `28` steps, `9.11 tok/step`)
| Bucket | OFF (`ms/step`) | ON (`ms/step`) | Delta | Notes |
|---|---:|---:|---:|---|
| **`wall`** | `47.932` (`524 lnch`) | **`47.656` (`522 lnch`)** | **`-0.276 ms`** | `177.363 → 178.374 tok/s (+0.57%)` |
| **`gate_up`** | `18.130` (`547.5 GB/s`) | **`17.778` (`558.4 GB/s`)** | **`-0.352 ms`** | `91.8%` of `608 GB/s` GDDR6 peak |
| **`down`** | `10.671` (`523.5 GB/s`) | `10.973` (`509.1 GB/s`) | **`+0.302 ms`** | **Wave-2J target** (`12× Q5_K down p32` + `past L2`!) |
| **`head + pick + head_norm`** | `1.904` (`4 lnch`) | **`1.772` (`2 lnch`)** | **`-0.132 ms`** | `509.5 → 521.7 GB/s` |
| **`df2_head`** | `1.812` | **`1.741`** | **`-0.071 ms`** | `df2_draft 5.511 → 5.421 ms` |

- **Safety:** `O mode 1→0→2→0` (`14e42e803951` ×5), `mid_seq_err == "@@ERR bad_option"`, `code64 == 874876ba89b7`, CLI `17*23=391` PASS, zero stderr warnings/recomputes, `TOTAL_NEW_GPU_FAULTS=0`.
