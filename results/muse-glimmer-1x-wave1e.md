# Muse Glimmer 1.5 30B — Wave-1E (`1× Intel Arc Pro B70`, `muse_tu.o` ONLY)

- **Date:** 2026-12-25 (UTC)
- **Host / Card:** `steve-b70s`, `1× Intel Arc Pro B70` (`0000:43:00.0`, BMG-G31, 32 GiB VRAM, card 0)
- **Binary SHA-256:** `89779757ec2a8d025f7107013f54f0839141e55e6480a30eacdc43b275ce4c52` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **ZeInfo (`vs Wave-1D`):** `62` images, `5438` kernels (`+7`), `spills=19` (`+0`), **`new_or_changed=[]`**, **`0` new spills**, **`VRAM=16.19 GiB`** (`0 B` extra VRAM), **`TOTAL_NEW_GPU_FAULTS=0`**
- **TU Isolation:** `muse_tu.o` only (`muse_glimmer_{graph,int8_fast,norm_fast}.hpp` + `test_muse_1x_w1{d,e}_gpu.cpp`; zero `arcane/include/**` or `deepseek41_*` edits; 7/8 TUs reused on build)

## Summary of Wins

| Mode | Metric | `=0` (Wave-1D) | Wave-1E Default | Delta | vs Wave-1A |
|---|---|---:|---:|---:|---:|
| Plain Lossless (`0-ULP`) | Mean Decode | `33.76 tok/s` | **`36.11 tok/s`** | **`+7.0%`** (`3/3` exact) | **`+11.5%`** |
| DF2 Lossless (`spec=3`, `0-ULP`) | Mean Decode | `56.45` *(W1D)* | **`58.36 tok/s`** | **`+3.4%`** (`3/3` exact) | **`+5.9%`** |
| DF2 Balanced (`auto k=6..15`) | Mean Decode | `121.57 tok/s` | **`129.21 tok/s`** | **`+6.3%`** (`+12.6%` vs W1D, exact W1C SHAs!) | **`+42.7%`** (`90.6 → 129.2`) |
| DF2 Balanced | `P2048` / `P4096` | `1,863.4` / `1,789.7` | **`1,891.4`** / **`1,819.9`** | **`+1.5%`** / **`+1.7%`** | **`2.73×`** / **`2.75×`** |
| DF2 Speed (`auto k=15`) | Mean Decode | `151.32 tok/s` | **`160.32 tok/s`** | **`+6.0%`** (`math 240.4 / f100 342.3!`, exact W1D SHAs!) | **`+33.9%`** (`119.8 → 160.3`) |
| DF2 Speed | `P2048` / `P4096` | `2,710.8` / `2,557.2` | **`2,778.7`** / **`2,630.7`** | **`+2.5%`** / **`+2.9%`** | **`3.13×`** / **`3.14×`** |

- **Exact `0-ULP` Parity Across ALL Modes:**
  - `Plain LL` (`off` & `on`, `3/3`) and `DF2 LL` (`spec=3`, `3/3`) match Wave-1A golden oracle SHA-256 exactly (`6c48b26035f1`, `99a6573e921d`, `8696824e2324`).
  - `DF2 Balanced` restored **exact Wave-1C SHAs** (`197d5f2f3995`, `157d97cfe953`, `64f344cdf1ca`) via `p32` `KP=1` `pair32 x 256` (`114.77 → 129.21 tok/s`, **`+12.6%`!**).
  - `DF2 Speed` preserved **exact Wave-1D SHAs** (`ee7c589d3a71`, `7ceca87da58d`, `50bd07f44988`) while breaking **`160+ tok/s`** (`151.32 → 160.32 tok/s`, `f100 = 201.98 tok/s`!).
  - Live `O mode 1→0→2→0` round-trip (`R` before each switch): `init=2d15072c8789 → m1=2d15072c8789 → m0a=2d15072c8789 → m2=2d15072c8789 → m0b=2d15072c8789` (`tree_steps` toggled off/on/off/on in stderr log).
  - Coherence: Speed answered `17 * 23` → **`391`**.

## Standalone Card-0 Test & Audits

- **Exhaustive `2^32` FP32 proofs:** `es::rsqrt == sycl::rsqrt` (`0` differ), `sigmoid` (`0` differ), `x / E` (`0` differ). Runtime-zero XOR (`uint32_t(M) >> 31`) blocks ESIMD auto-FMA contraction so `PostNormKernel` matches `PostAddRmsnormKernel` bit-for-bit.
- `arcane/tests/test_muse_1x_w1e_gpu.cpp`:
  - Claude initial full suite: **`GPU_MUSE_W1E PASS checks=588 failures=0`**, `78` Muse kernels `0` spills / `0` private / `0` thread_buffer, `0` faults.
  - Post-audit re-verify (`task-1047`): **`GPU_MUSE_W1E_PARTIAL PASS checks=812 failures=0`** (added `M=25,56,57,127,128,129,257,511`, `uintptr_t` arithmetic, ABBA input reset, `gate_quant_pays()` arm), **`W1D_SYNTAX_OK`**, `FAULTS=0`.
  - Cold-DRAM ABBA (`p32`): standalone norm **`3.32×` `M=3` / `2.96×` `M=16` / `1.46×` `M=188` / `1.19×` `M=512`**; fused norm+quant **`3.12×` `M=3` (`38.5→12.3 us`) / `2.76×` `M=16` / `1.50×` `M=188` / `1.48×` `M=512`**; fused gate+quant **`1.13×` `M=3` / `1.32×` `M=16` / `1.07×` `M=188` / `1.08×` `M=512`**; `down p32 M=512` `pair32 x 256` (`KP=1`) **`1,319.1 us (1.177×)`** vs `nc16 x 256` `1,391.1 us` vs `TeamKernel` `1,552.2 us` (bit-exact vs `TeamKernel`).
- **Dual Read-Only Audits:**
  - **Carbon Pro (`8ec81772`):** **`GO (0 P0, 0 P1, 0 P2, 5 P3)`** — P3-1 barrier comment folded.
  - **Codex Astra 6.3 `high` (`task-993`):** **`0` production defects**, all production kernels & handoffs **`GO`** (enumerated all `1,022` supported `M/mode` record-write combinations); `FIX-FIRST (0 P0, 1 P1, 3 P2, 1 P3)` test-only fixes folded & re-verified (`test_muse_1x_w1d_gpu.cpp:418` `std::all_of` OOB fix + stale `pair32-k2` label + `test_muse_1x_w1e_gpu.cpp` cleanups).

## Fresh `B70_PROF=1` Profile (`Wave-1E`, Speed)

- **`launches/step`:** `727.0 →` **`572.0` (`-155` launches/step!)**
- **`post_norm_add`:** `2.297 ms/step (5.50%) →` **`0.418 ms/step (1.06%)` (`5.50×`!)**; `P2048` `11.051 →` **`7.383 ms/chunk`** (`44.20 → 29.53 ms` total).
- **`wo`:** `1.751 (430.2 GB/s) →` **`1.560 ms (482.7 GB/s)`** (`104 → 52` launches).
- **`qkv_gate`:** `3.307 (483.9 GB/s) →` **`3.183 ms (502.8 GB/s)`** (`104 → 53` launches).
- **`gate_up`:** `14.373 (510.9 GB/s) →` **`14.208 ms (516.8 GB/s)`** (`104 → 52` launches).
- **`wall`:** `41.756 →` **`39.572 ms/step` (`-2.184 ms/step`, broke `<40 ms/step`!)**.
- **`P2048`:** `186.696 →` **`182.156 ms/chunk` (`746.8 → 728.6 ms`, `99.8%` GPU busy)**.
- **`prof_spd_g64`:** `166.46 →` **`177.96 tok/s` (`+6.9%`)**; **`prof_spd_g256`:** `124.15 →` **`133.73 tok/s` (`+7.7%`)**.

## Env Controls

- `B70_MUSE_POST_NORM_FAST=auto|1|0` (default on in **all modes** incl. Lossless; `0-ULP` bit-exact; independent of `POST_NORM_QUANT`)
- `B70_MUSE_POST_NORM_QUANT=auto|1|0` (default on in Balanced/Speed, off in Lossless; `0-ULP` vs separate launches)
- `B70_MUSE_ATTN_GATE_QUANT=auto|1|0` (default on in Balanced/Speed, off in Lossless; `0-ULP` vs separate launches)
