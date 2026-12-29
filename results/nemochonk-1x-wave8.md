# Wave-NC8 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` Double-Buffered H2D Pipelining, `gdp_rec_v2` Profiling, `HC_FUSE` Attribution & 3 Deferred Astra P2 Fixes (`68.54 tok/s` `PREWARM=ram` / `68.62` `pipe=0`, `0-ULP` Exact, Dual Audit `PASS`, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `Linux 7.0.0-56-generic` (`xe`)
- **Base / Binary SHA-256:** base `10170fd03d` (Phase-3B, rebased over Wave-73C `6040586077`) · dual-installed `b70_engine` SHA-256 `bca3875959593276394987ba5a878125dc813f1fd1d5f716dac7837b861421a7` (previous `762729616df091e724ece11e35c7dda56be6663dc4b673d37c18196d44f73a4d`)
- **Result JSON:** [results/nemochonk-1x-wave8.json](nemochonk-1x-wave8.json) · Prior wave: [results/nemochonk-1x-wave7.md](nemochonk-1x-wave7.md)
- **Scope / Disjointness:** strictly 4 files (`arcane/src/models/nemochonk_ops.hpp`, `arcane/src/models/nemochonk_graph.hpp`, `arcane/tests/test_nemochonk_nc8_cpu.cpp`, `arcane/tests/bench_nemochonk_nc8_abba.py`) — **zero edits** to `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, or `b70_engine.cpp`.
- models: opus=impl(nemochonk_ops+nemochonk_graph)+r2-fix kimi=trackB(test_nemochonk_nc8_cpu+bench_nemochonk_nc8_abba) astra=r1-xhigh(0/1/2)+r2-xhigh(0/0/0 PASS) carbon=audit(0/0/1 PASS)
- playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)

## Headline Results (Regimes Strictly Separate)

1. **`HC_FUSE` Mystery Resolved — Keep `HC_FUSE=1, HC_V2=1` Defaults:**
   Wave-NC7 noted `hc` bucket busy ms rose `2.608 → 2.853 ms/step`. Matched `warm_os_cache` `B70_PROF=1` traces prove `HC_FUSE=1, HC_V2=1` eliminates `hc -> hc` inter-kernel idle gaps and **wins net total time**:

   | Arm | Launches/step | `hc` busy (`ms/step`) | `hc -> hc` gap (`ms/step`) | **Total (`ms/step`)** |
   |---|---:|---:|---:|---:|
   | `nc7_fused` (`HC_FUSE=1, HC_V2=1`) | `74.0` | `2.834` | `~0.000` | **`2.834`** |
   | `hc_v1_fused` (`HC_FUSE=1, HC_V2=0`) | `113.0` | `2.584` | `0.452` | `3.036` |
   | `hc_unfused` (`HC_FUSE=0, HC_V2=0`) | `173.0` | `2.484` | `0.706` | `3.190` |

2. **`gdp_rec_v2` Profiling Gap Closed:**
   Conditional `sycl::event rec_ev` (allocated only inside `if (prof && gdp_v2_active())`) eliminates Wave-NC7's `2.655 ms/step` unprofiled gap: `gdp_prep_rec` now reads **`3.026 ms/step` (`96.0/step`)** in `R2` (`3.007 ms/step` in `R3`) vs NC7's `0.367` profiled + `2.655` unprofiled gap = `3.022 ms/step`.

3. **Intra-Layer `B70_NEMOCHONK_H2D_PIPELINED=1` (`CopyLog[2]` + `SettleOnUnwind`) Verified & Honest Physics:**
   - Clean-host `PREWARM=ram` `gen=128` A/B (`direct_dma=1`, `hit_rate=85.02%`, `pcie_h2d_MiB=17451.6`, exact full-line SHA `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`):
     - `R4_pipe0_gen128` (`pipe=0`): prefill `326.29 ms (18.4 tok/s)`, decode **`1850.77 ms (68.62 tok/s)`**, `NEW_GPU_FAULTS=0`.
     - `R5_pipe1_gen128` (`pipe=1`): prefill `333.60 ms (18.0 tok/s)`, decode **`1852.92 ms (68.54 tok/s)`** (`-0.12%`, pure noise), `NEW_GPU_FAULTS=0`.
   - **Why `M=4` decode is flat:** With `stage_mb=192` → `half_slots=30` experts/half, `M=4` (`mtp=3`) decode averages only `26.8` `h2d_submit` calls across `28` MoE layers (`< 1` miss batch/layer), so intra-layer batch `k+1` (`end < p.experts`) rarely fires during steady-state decode. `h2d_wait` remains **`26.395–29.248 ms/step`** (~52% of wall), pointing directly to Wave-NC9 (prefill-pollution protection in `ExpertSlru`, cross-layer speculative prefetch, transfer-aware MTP depth).
   - **Default decision:** Keep `B70_NEMOCHONK_H2D_PIPELINED=1` default (formally verified race-free across `135,005,184` schedules, `0` spills, `0 B` extra VRAM, `0-ULP`, and active on `> 30`-miss prefill/cold layers).

## `PREWARM=ram` Runs (`--mode lossless --kv f16 --ctx 4096 --spec 3`)

| Run | `PIPE` | `PROF` | `GEN` | Host State | Prefill (`ms` / `tok/s`) | Decode (`ms` / `tok/s`) | `h2d_wait` / `gpu_busy` (`ms/step`) | Full-line SHA-256 | Faults |
|---|---:|---:|---:|---|---|---|---:|---|---:|
| `R0_pipe0_gen128` | `0` | `0` | `128` | ext. 4-model review (~15% CPU) | `395.80` / `15.2` | `2056.57` / `61.75` | — | `46ccaa37…3e1f` | `0` |
| `R1_pipe1_gen128` | `1` | `0` | `128` | ext. 4-model review (~15% CPU) | `336.87` / `17.8` | `1939.42` / `65.48` | — | `46ccaa37…3e1f` | `0` |
| `R2_pipe1_prof32` | `1` | `1` | `32` | clean | `357.78` / `16.8` | `785.08` / `39.49` | `29.248` / `28.403` | `c5ed0c68…a73` | `0` |
| `R3_pipe0_prof32` | `0` | `1` | `32` | clean | `341.39` / `17.6` | `741.37` / `41.81` | `26.395` / `28.347` | `c5ed0c68…a73` | `0` |
| `R4_pipe0_gen128` | `0` | `0` | `128` | clean | `326.29` / `18.4` | **`1850.77` / `68.62`** | — | `46ccaa37…3e1f` | `0` |
| `R5_pipe1_gen128` | `1` | `0` | `128` | clean | `333.60` / `18.0` | **`1852.92` / `68.54`** | — | `46ccaa37…3e1f` | `0` |

## Five `warm_os_cache` Rollback Smokes (`golden_france`, `gen=32`, `--mode lossless --kv f16`)

All 5 passed `RC=0`, `NEW_GPU_FAULTS=0`, and exact full-line golden SHA `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`:

| Smoke | Override | Load (`s`) | Decode (`tok/s`) | Note |
|---|---|---:|---:|---|
| `rb_h2d_pipe0` | `B70_NEMOCHONK_H2D_PIPELINED=0` | `6.78` | `0.44` | Cold OS page cache after `PREWARM=ram` `fadvise DONTNEED` (`mmap` page faults) |
| `rb_hc_fuse0` | `B70_NEMOCHONK_HC_FUSE=0` | `6.15` | `32.08` | Also forces `hc_v2=0` |
| `rb_hc_v2_0` | `B70_NEMOCHONK_HC_V2=0` | `6.20` | `32.66` | `hc_fuse=1, hc_v2=0` |
| `rb_gdp_v2_0` | `B70_NEMOCHONK_GDP_V2=0` | `6.18` | `32.02` | `gdp_fuse=1, gdp_v2=0` |
| `rb_q8_v2_0` | `B70_NEMOCHONK_Q8_V2=0` | `6.11` | `32.50` | `q8_fast=1, q8_v2=0` |

Partial `/tmp/nc8/nc8_warm_abba.json` note: all 9 completed runs had `0` GPU faults and exact golden/OOD SHA parity (`golden_france` `c5ed0c68…`, `ood_code` `90eef278…`, `ood_math` `85f41ce0…`, `ood_prose` `c5d3e3eb…`); run 10 hit `timeout 900` mid-step (expected 4 engine-reset faults at `14:25:20`) and is excluded from speed claims.

## Deferred Astra P2 Fixes, Gates, `.ze_info` & Audits

- **Deferred NC7 P2s fixed (`nemochonk_ops.hpp`):** P2-3 `size_t` pitches; P2-4 `gdp_snap_stride_ok` byte overflow guard (`if (M <= 1) return true;`); P2-5 `validate_gdp_rec_gate_norm_args` checking `out` against all 7 buffers + slot-by-slot `snap` via `uintptr_t` integer range math (zero out-of-object pointer arithmetic UB). `hc_ranges_overlap`, `gdp_snap_stride_ok`, and `validate_gdp_rec_gate_norm_args` hoisted above `#ifndef B70_SHARED_HOST_ONLY`.
- **Static & CPU gates:** `test_nemochonk_nc8_cpu` **`347/347 PASS`** · `test_nemochonk_ops_cpu` **`1,493,877/1,493,877 PASS`** · `bench_nemochonk_nc8_abba.py --self-test` **`PASS checks=176 failures=0 mutations_tested=48`** · `arcane_kernel_gate.py env-check --no-allowlist` **`ok: true` (`65/0/0/0/0`)**.
- **`.ze_info --baseline`:** `images=71, kernels=6423, spills=19, private_kernels=17, thread_buffer_kernels=42, new_or_changed=[]` (`+0/+0/+0`).
- **Dual read-only audits:** **Carbon Pro (`a00ce009`)** `P0=0 P1=0 P2=1 VERDICT: PASS` (sole P2 `uintptr_t` overlap math fixed post-audit) · **Codex Astra 6.3 `xhigh`** R1 `0/1/2` (verified `135,005,184` batch schedules / `768,084,464` transitions zero races) → all 3 fixed → **R2 (`task-24691`) `P0=0 P1=0 P2=0 VERDICT: PASS`**.
