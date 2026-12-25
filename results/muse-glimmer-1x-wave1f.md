# Muse Glimmer 1.5 30B — Wave-1F (`1× Intel Arc Pro B70`, `muse_tu.o` ONLY)

- **Date:** 2026-12-25 (UTC)
- **Host / Card:** `steve-b70s`, `1× Intel Arc Pro B70` (`0000:43:00.0`, BMG-G31, 32 GiB VRAM, card 0)
- **Binary SHA-256:** `3ad6e449debdbe156c93cce8a62289ed96392df3bf5a533a1a651a6612f572e9` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **ZeInfo (`vs Wave-1E`):** `62` images, `5450` kernels (`+12`), `spills=19` (`+0`), **`new_or_changed=[]`**, **`0` new spills**, **`VRAM=16.19 GiB`** (`0 B` extra VRAM), **`TOTAL_NEW_GPU_FAULTS=0`**
- **TU Isolation:** `muse_tu.o` only (`muse_glimmer_{fa2_128,gqa16_decode,graph,int8_fast}.hpp` + `test_muse_1x_w1f_gpu.cpp`; zero `arcane/include/**` or `deepseek41_*` edits; 7/8 TUs reused)

## Summary of Wins

| Mode | Metric | `=0` (Wave-1E) | Wave-1F Default | Delta | vs Wave-1A |
|---|---|---:|---:|---:|---:|
| Plain Lossless (`0-ULP`) | Mean Decode | `36.11 tok/s` | **`36.16 tok/s`** | `0.0%` (`3/3` exact) | **`+11.7%`** |
| DF2 Lossless (`spec=3`, `0-ULP`) | Mean Decode | `58.36 tok/s` | **`58.51 tok/s`** | `+0.3%` (`3/3` exact) | **`+6.2%`** |
| DF2 Balanced (`auto k=6..15`) | Mean Decode | `129.27 tok/s` | **`130.54 tok/s`** | **`+1.0%`** (`code` exact oracle!) | **`+44.2%`** (`90.6 → 130.5`) |
| DF2 Balanced | `P2048` / `P4096` | `1,892.0` / `1,817.3` | **`1,893.3`** / **`1,819.0`** | `+0.1%` / `+0.1%` | **`2.74×`** / **`2.75×`** |
| DF2 Speed (`auto k=15`) | Mean Decode | `160.21 tok/s` | **`163.23 tok/s`** | **`+1.9%`** (`prose` exact oracle!) | **`+36.3%`** (`119.8 → 163.2`) |
| DF2 Speed | `P2048` / `P4096` | `2,785.3` / `2,631.1` | **`2,774.6`** / **`2,628.1`** | `-0.4%` / `-0.1%` | **`3.13×`** / **`3.13×`** |
| **Speed `pos=2048 gen=128`** | **Decode / `f100`** | `113.81` / `120.03` | **`141.46` / `151.03`** | **`+24.3%` / `+25.8%` (SAME SHA `bf268f251eab`!)** | — |

- **Why `B70_MUSE_INT8_BW_TUNE` is opt-in (default OFF):**
  Live 1-knob isolation on the pre-flip build (`c68bd0425b05`) proved conclusively that `BW_TUNE` (`gate_up nc32 x 512`, `ks=6/3`) shifted trajectories and regressed `P2048`:
  - Balanced: `off 129.32`, `xmx_only 130.51`, `bw_only 125.48`, `both 128.75`.
  - Speed: `off 160.32`, `xmx_only 163.38`, `bw_only 156.39 (P2048 2,769)`, `both 163.10 (P2048 2,761)`.
  - `pos=2048 gen=128` Speed: `off 113.91`, `xmx_only 139.46 (+22.4%, same SHA!)`, `both 99.22 (-28.9% vs xmx_only!)`.
  So `B70_MUSE_GQA16_XMX` ships default ON (`auto|1|0`, strictly OFF in Lossless) and `B70_MUSE_INT8_BW_TUNE` ships opt-in (`env_flag(..., false)`).
- **Parity & Safety Checks:**
  - `Plain LL` (`3/3`) and `DF2 LL` (`spec=3`, `3/3`) match Wave-1A golden oracle SHA-256 exactly.
  - `O mode 1→0→2→0` round-trip (`R` before each switch): `init=2d15072c8789 → m1=2d15072c8789 → m0a=2d15072c8789 → m2=2d15072c8789 → m0b=2d15072c8789`.
  - Coherence: Speed answered `17 * 23` → **`391`**.
  - `DMESG_FAULTS=0`.

## Standalone Card-0 Test & Audits

- `arcane/tests/test_muse_1x_w1f_gpu.cpp`:
  - `tu rc=0 errors=0 warnings=0`; `.ze_info`: `437` kernels, **`bad=0` (`0` spills / `0` private / `0` thread_buffer)**.
  - Post-audit `v2` attention re-verify (`task-1254`): **`GPU_MUSE_W1F_PARTIAL PASS checks=10442 failures=0`** (worst outlier `relL2 = 5.96e-4`), `FA2 relL2 <= 6.5e-5`, `split 4268/4268 PASS`, `team 3932/3932 PASS`, `0` faults.
  - Cold-DRAM ABBA (`52L` equiv vs Wave-1E `wide`): `linear M=16 pos=316`: `2.204 → 1.023 ms (2.15× / 2.91× vs serial)`; `tree M=16 pos=316`: `2.197 → 1.023 ms (2.15× / 2.89×)`; `tree M=3 pos=2048`: `3.053 → 1.675 ms (1.82× / 2.37×)`; **`tree M=16 pos=2048`: `11.790 → 1.971 ms (5.98× / 7.23×, -9.82 ms!)`**.
- **Dual Read-Only Audits:**
  - **Carbon Pro (`bcc2c78f`):** **`GO (0 P0, 0 P1, 2 P2, 6 P3)`**.
  - **Codex Astra 6.3 `high` (`task-1165`):** **`0` P0**, independently enumerated **`327,680` ring/SWA/width combinations (all fit!)**, verified 2D loads, masks, scratch (`2,063,360 < 2,097,152` floats), softmax, FA2, INT8, Lossless isolation; `FIX-FIRST (0/2/4/2)`.
  - Folded fixes: DFS parent-branch check, IEEE-754 `v != v` NaN-safe normalization, 64B scratch alignment check in `try_launch_muse_gqa16_xmx`, `quality_.xmx && (meta || !verify_mode_on() || muse_verify_chunk_cap(M) == M)` guard, `gate_up_ready` passing `split_ks(...)`, `tp_ == 1` log, `Buffer::put().wait_and_throw()`.

## Fresh `B70_PROF=1` Profile (`Wave-1F`, Speed)

- **`attention` (`code gen=256`, `M=16`):** `2.596 →` **`0.955 ms/step` (`2.72×`, `-1.641 ms/step`!)**
- **`wall` (`code gen=256`):** `39.572 →` **`37.878 ms/step` (`-1.694 ms/step`, `98.3%` GPU busy)**
- **`P2048` steady-state `M=3` (`pre-flip`):** `attention 3.869 → 1.599 ms/step (2.42×)`.
- **Next (Wave-1G, all `0-ULP`!):** `df2_commit` batching + `KvPrep5`, `df2_conv_proj` `Conv+rmsnorm`/`Conv+Quant` + `df2_qkv` `qk_norm+rope`, and Balanced `p32` direct-record `gate_up → down`. *(Plus cumulative `Codex Astra 6.3 xhigh` sweep across Waves 1E+1F+1G!)*

## Env Controls

- `B70_MUSE_GQA16_XMX=auto|1|0` (default ON in Balanced/Speed FP16 KV; strictly OFF in Lossless)
- `B70_MUSE_INT8_BW_TUNE=1|0` (opt-in, default OFF)
