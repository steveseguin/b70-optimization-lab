# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2L Receipt

`models: opus=graph+reuse_p+thresholds kimi=k3.1-pro(team-kernels)+k3.2-flash(harness+receipts) astra=high-audit carbon=scout+audit`

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0
- **Title:** Tier 2A Lossless `0-ULP` Prefill (`ExactTeamKernel` `NB=3` SLM BF16 VNNI Teams + `qkv/gate` `ExactPTag` Split Reuse + `ExactPrefillKernel` `grf_size<128>`)
- **Binary:** `de845820ed53a2fc5b2162aaba06bc5b25486974ac41684bb0c47922f7ff1735` (`243M`, dual-installed to `arcane/build/b70_engine` and `~/.local/bin/b70_engine`; baseline Wave-2K `42fcc16c94ba4ba8ccead64a26e072f947c33dbd04efe1891c4d56e064040be6`, `HEAD = f08c00b07f`)
- **Scope (`muse_tu.o` ONLY):**
  - `arcane/src/models/muse_glimmer_exact_team.hpp` (new, Kimi K3.1 Pro + Opus + audit folds)
  - `arcane/src/models/muse_glimmer_kq_int8.hpp`
  - `arcane/src/models/muse_glimmer_q8p_int8.hpp`
  - `arcane/src/models/muse_glimmer_graph.hpp`
  - `arcane/tests/test_muse_2l_exact_prefill_gpu.cpp` (new, decoupled Kimi K3.2 Flash harness, 11s compile, 10 kernels)
  - Zero `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane_zeinfo.py`, or `MuseLayerKvDesc` edits.
- **Build & Spill Audits:** `build.sh` `rc=0` in `774s` (`243M`, `muse_tu.o` + `mla_moe_tu.o` rebuilt, `6/8` reused); `arcane_zeinfo.py --baseline` `images=62`, `kernels=5751 (+25)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`; raw `audit.py` on `b70_engine`: `{'kernels': 625, 'bad': 0}`; `syn.sh bmg` `rc=0, 76s, 0e/0w`, `syn.sh lpg` `rc=0, 47s, 0e` (4 pre-existing `xe2_ops.hpp:2682` warnings).

## Env Rollback Switches
- `B70_MUSE_EXACT_TEAM_PREFILL` (auto/`1`; `=0` falls back to `ExactPrefillKernel` / `launch_gemm`; active at `M >= 32`, `M >= 65` when `width > 16384`).
- `B70_MUSE_EXACT_REUSE_P` (auto/`1`; `=0` disables `ExactPTag` `qkv/gate` BF16 split reuse; active at `M >= 8`).

## Toolchain Ceiling & Kernel Shapes
`icpx 2026.3 / ocloc 26.44` caps ESIMD `grf_size<256>` at `grf_count: 128` (`total muse grf>128: 0`). Updated `ExactPrefillKernel` explicitly to `grf_size<128>`. `ExactTeamKernel` uses `grf_size<128>`, `NB=3` `split_barrier`, `Shape B PAIR (MT=2,NT=2,WM=16,WN=1) KC=64` (`SLM=13.5 KiB`, `2x` occupancy) for `Q5_K`/`Q6_K` wide (and `Q8_0_P` `M>256`), `KC=128` for `Q8_0_P` `M<=256`, and narrow `MT=2/NT=1/WN=1` for `width<=512`. Short-chunk crossover gates (`M >= 32`, `65` for `width > 16384`) were folded before audits to protect short prompts / tail chunks (`gate_up` `ExactPrefillKernel` wins at `M<=64`).

## Dual Read-Only Audits & Folded Fixes (0 P0s)
- **Carbon Pro (`7f5d6033`):** `SHIP` (`0 P0 / 0 P1 / 1 P2 / 6 P3`) — P2: `q8p::try_exact` `Mpad` aligned to `MT=2` (avoids extra `split_x` on `M=33..48`, `65..80`); P3.1: hoisted `ds`/`dm` SLM loads (`down_q6k M=256: 1512.89->1433.72 us [2.121x]` in initial re-run, `M=512: 4723.95->4524.87 us`); P3.2: ESIMD includes moved to top under `!B70_XE_LPG && !B70_SHARED_HOST_ONLY`.
- **Codex Astra 6.3 `high` (`task-5090`):** `FIX-FIRST` (`0 P0 / 2 P1 / 2 P2 / 2 P3`) — P1#1: `q8p_team_ok()` now rejects `N<=256 && K<=2048` matching `gemm_tiles()` (plus test assertions for `(256,1024) M=32` & `(256,2048) M=33`); P1#2 verified safe (`xmx_scratch_pool().acquire()` at `xe2_gemv.hpp:2733-2756` is non-shrinking and preserves `P`/`sx` when capacity suffices; comment corrected); P3#5: widened `pad_rows()` to `int64_t`; P3#6: startup log prints separate `M>=32, 65 wide` and `M>=8` thresholds.

## Standalone Card-0 Verification (`t2l_prod`, `-fp-model=precise -ffp-contract=off`, `11s` compile, `audit {'kernels': 10, 'bad': 0}`)
- **`GPU_MUSE_2L PASS checks=563 failures=0`** (`accepted=321, refused_checked=61, elapsed=8.5s`; `edge 3` NaN/Inf: `1,608,448` values, `1,608,014` NaN in both, `2,221` QNaN sign bit `0x7fc00000` vs `0xffc00000`, every other value bit-for-bit).
- **Real-weight `M=256` kernel-vs-base ratios** (from `t2l_prod` final run; decoupled baseline includes `split_x`): `gate_up 2.341x (1239.23 us)`, `gate_up2 2.355x (2416.01 us)`, `down_q5k 1.997x (1541.44 us)`, `down_q6k 2.002x (1519.25 us)`, `qkv_gate 2.183x (411.42 us)`, `wo_q6k 1.658x (316.67 us)`, `wo_q8p 1.906x (307.42 us)`.
- **Wired paths vs real `launch_gemm`** (team & reuse on/off, `M=8..256`, Opus pre-fold check): **`448/448 PASS, 0 failures`**.

## Live Card-0 ABBA (`B70_PROF=1`, `TOTAL_NEW_GPU_FAULTS=0`, ALL Lossless SHAs `0-ULP` EXACT)

| Arm | Workload | Baseline / OFF (`tok/s`, `ms`) | Wave-2L ON (`tok/s`, `ms`) | Speedup / Delta | SHA (`12`) |
|---|---|---|---|---|---|
| `plain_ll` | `P2048` | `ALL_OFF 444.20 (4610.57)` / `TEAM_OFF 447.27 (4578.88)` / `REUSE_OFF 722.09 (2836.21)` | **`726.42` (`2819.29`)** | **`1.635x` E2E, `-1,791.28 ms`** | `72bbf20b2ce6` |
| `plain_ll` | `P4096` | `TEAM_OFF 439.28 (9324.39)` | **`704.46` (`5814.38`)** | **`1.604x` E2E, `-3,510.01 ms`** | `e3e04cea2f5e` |
| `plain_ll` | `code` | — | `630.62 P / 22.49 D` | `0-ULP` | `dfddca5525e4` |
| `plain_ll` | `math` | — | `689.10 P / 22.49 D` | `0-ULP` | `6b8fa94bc693` |
| `plain_ll` | `prose` | — | `627.88 P / 22.47 D` | `0-ULP` | `2876ef1b54c0` |
| `df2_ll_s3` | `code` (`spec=3`) | — | `554.36 P / 46.59 D` | `0-ULP` | `dfddca5525e4` |
| `df2_ll_s3` | `math` (`spec=3`) | — | `607.54 P / 56.28 D` | `0-ULP` | `6b8fa94bc693` |
| `df2_ll_s3` | `prose` (`spec=3`) | — | `558.23 P / 37.14 D` | `0-ULP` | `2876ef1b54c0` |
| `df2_spd` | `P2048` / `math` / `code` / `prose` (`B70_PROF=1`) | Wave-2K `P2048 2,089.1` (no-prof) | `P2048 2072.25` (`988.30 ms`), `math 1703.27 P / 172.92 D`, `code 1255.34 P / 94.70 D`, `prose 1547.99 P / 61.88 D` | Zero prefill regression (`-0.8%` under `B70_PROF=1`); decode reflects `B70_PROF=1` overhead | `72bbf20b2ce6` / `6b8fa94bc693` / `4eba0d386d7c` / `9e90791bb033` |

- **Safety:** `O mode 0/1/0/2/0` ×5 all `14e42e803951`, `code64=874876ba89b7`, CLI `17*23=391` PASS.
- **Post-Wave-2L Profile Shift:** `plain_ll_on` `B70_PROF` pushed `attention` to the #3 prefill bucket: `48.638 ms/step (14.04%)` on `P2048`, `67.485 ms/step (18.88%)` on `P4096` (behind `gate_up` and `down`).

## Next (Wave-2M — Scouted via Carbon Pro `ab0f48e1`)
1. **Rank #1 — `FA2-128 exact` (`EsimdFa2Attn128ExactKernel`):** `BK=32`, 2 D-slices, `sycl::exp` match, `0` WG barriers, `8 KiB/WG` private SLM, `grf_size<128>` → projects **`4–5.4×` faster attention** (`P2048: 726 → ~815–825 tok/s`, `P4096: 705 → ~825–835 tok/s`).
2. **Rank #2 — `df2_ll` fast speculative drafter:** `+0` kernels, `0-ULP` emitted tokens, behind `B70_MUSE_DF2_FAST_DRAFT` → `df2_draft 20.99→5.03 ms/st`, `df2_commit 26.32→1.76 ms` (`+10–12%` on `s3/s7/s15`), plus `0-LOC` `B70_MUSE_DDTREE=1` test.
3. **Rank #3 — `SimtXmx R=1 (MR=16)`:** `df2_ll` proved FP32-compute-bound at `6.29 TF` (`ExactPrefill` cannot match `GemvMRKernel` `0-ULP`).
