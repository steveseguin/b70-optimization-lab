# Wave-25R Report — Striped `MXFP4` (`+8.3%` Live `UD-Q3_K_XL` Decode, `1.14–2.98×` Kernel) + Zero-Alloc `Ep6RoutePlan` + Honesty-Gate Audits

- **Date:** 2026-12-21
- **Base Commit:** `15958beda0` (Wave-25Q); Track B commit `48ef2ef121` (+ honesty-gate default flip committed with this report).
- **Tracked Files (Wave-25R):** `arcane/include/kernels/moe/xe2_dsv41_mxfp4_moe.hpp` (`+351/-49`, Track A), `arcane/src/models/deepseek41_graph.hpp` (`+46`, Track A), `arcane/include/runtime/dsv41_ep.hpp` (Track B `48ef2ef121` + default flip), `arcane/include/kernels/attention/xe2_dsv41_mla_qtile.hpp` (`48ef2ef121`), `arcane/tests/test_w25r_ep6_parallel_dispatch_cpu.cpp` (`48ef2ef121`).
- **Final Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):** SHA-256 `2bca0fdcdc02cdef7d9a4ab8bb1b0b0127df357c6f1a0d5a17682d1458e6d7a5` (`216,069,504 B`, `207 MiB`, `+509,880 B` vs Wave-25Q).
- **Incremental Build:** **7/8 TUs reused** — ONLY `mla_moe_tu.o` recompiled.
- **ELF `.ze_info` Spill Audit:** `images=61 raw_entries=8251 thread_buffer_kernels=33` (`0` new spills/scratch vs Wave-25Q). All 25+ new `Mxfp4`/`Striped`/`Repack`/`OneHit`/`QTile` kernels verified `GRF=128`, `0 B` spill/private/scratch.
- **Independent Read-Only Audits (Carbon Pro):** Track A (`cd85c43b`) **`CLEAN`** (`0 P0 / 0 P1 / 7 P2`); Track B (`c9cf62ca`) **`CLEAN`** (`0 P0 / 0 P1 / 6 P2`).
- **Host & Card-4/5 Gates:** `W25R_EP6_CPU_PASS` (ASan/UBSan + Clang 22 TSan, `1,536` iterations, `max_ulp=0`, `plan_reallocations_after_warmup=0`), `test_tu_decoupling.py` (`2/2 OK`), `lint-do-not-repeat.py` (`OK`), `W22W_GPU_PASS` (`SOURCE_CONTRACT_OK`, `ZEINFO_PASS`, `TOTAL_NEW_GPU_FAULTS=0`), `w22t`/`w23f` `max_ulp=0`, `rt_{neo,sys}` round-trip `memcmp=0` on 7 shapes, `acc_{neo,sys}` `ACC_PASS fails=0` (regular, `edge135`, `edge`, `edge2`, misaligned raw).
- **Safety:** `TOTAL_NEW_GPU_FAULTS=0`, `0` errors, `0` `earlyoom` kills.

## 1. Headline Verdict

| Lever | Scope | Verdict | Result |
|---|---|---|---|
| 16-ch striped `MXFP4` (`1088 B` = 17 cache lines) + small-M kernel + in-place SLM repack (`0 B` VRAM) | `xe2_dsv41_mxfp4_moe.hpp` + `deepseek41_graph.hpp` (`B70_DSV41_MXFP4_STRIPED=1`, Balanced resident/promoted only) | **GO** | NEO 26.44 ABBA vs Wave-25Q `repo`: **`1.14–2.98×`** (`gateup M=1` **`2.978×`**, `M=32` **`1.557×`**, `M=512` **`1.455×`**; `down M=1` **`1.955×`**, `M=32` **`1.280×`**, `M=512` **`1.262×`**). Live `6× B70` `UD-Q3_K_XL`: **`+8.3%` decode** (`29.87 → 32.34 tok/s`), `Q3_BAL_MATCH=True`, `Q3_LOSSLESS_0ULP_PASS`, `VmRSS=1363.7 MiB`. |
| Zero-alloc `Ep6RoutePlan` reuse (`Ep6RoutePlanView`) | `dsv41_ep.hpp` (`48ef2ef121`) | **GO** | **`0` reallocations** across `5,120` full-skew + distributed calls (`2,560` snapshots, `new_calls=0`). |
| 2-wave `EpRankWorkerPool` in `Dsv41Ep6Comm` | `dsv41_ep.hpp` (`B70_DSV41_EP6_PARALLEL_DISPATCH`, **default flipped `1 → 0`**) | **DEFAULT NO-GO** (opt-in `=1`) | Profiled run hid sync overhead (`+2.3% / +4.3%`), but **unprofiled ABBA regressed `W32` `0.9904×` (`70.45 → 71.13 ms`, `+0.68 ms/step`)** and `+0.2–0.4 ms/step` ITL p50 across all 5 showcase cells (`WC512` `1.0047×`). Default flipped to `0`; final binary verified `70.39 ms / 454.6 tok/s`, `1,307.8 tok/s`. |
| `QM8_GATHER` / `QM16_GATHER` default switch | `xe2_dsv41_mla_qtile.hpp` (`48ef2ef121`, `B70_DSV41_MLA_QTILE_ARM`, kept `QM8_BLOCK` default) | **NO-GO (NEO 26.44)** | Beat `QM8_BLOCK` on system L0 (`1.089–1.094×`, `0` regressions), but **only `1.0026–1.0028×` with `5–7/16` regressions on NEO 26.44** (`QM16_GATHER`: `0.821–0.834×`). |

## 2. Track A: 16-Channel Striped `MXFP4` (`Claude Opus 5.6 high`, 3-for-3 strong/clean, Card 4)

- **`edge2` root cause fixed:** `s5` lacked Wave-25Q's `-FLT_MAX` gate sum clamp (`-inf / (1 + exp(inf)) = NaN`). Removing the clamp reproduced exactly `nonfinite=6686`; restoring it across raw, striped, and one-hit kernels passed `ACC_PASS fails=0` on regular, `edge135`, `edge`, `edge2`, and misaligned raw (both drivers, `==repo:1`, `inline==uploaded:1`).
- **Card-4 Cold-DRAM ABBA vs Wave-25Q `repo`:**
  - `gateup`: `M=1` `73.57 → 24.71 µs` (**`2.978×`** uploaded) / `57.10 → 24.57 µs` (**`2.324×`** inline); `M=6` **`1.234× / 1.140×`**; `M=32` `854.13 → 549.36 µs` (**`1.557×`**); `M=512` `2979.69 → 2042.26 µs` (**`1.455×`**).
  - `down`: `M=1` `25.80 → 13.20 µs` (**`1.955×`** uploaded) / `21.77 → 13.05 µs` (**`1.668×`** inline); `M=6` **`1.252× / 1.312×`**; `M=32` `364.98 → 285.38 µs` (**`1.280×`**); `M=512` `1023.61 → 810.21 µs` (**`1.262×`**).
  - Shared-expert hits (`dup_neo.log`): `1.06×–1.42×`, zero cases below `repo`.
- **0 B persistent & scratch VRAM repack:** `repack_/unpack_mxfp4_striped_inplace` permute inside one 16-row tile via SLM (`86–175 GB/s`, round-trip `memcmp=0` on 7 shapes incl. `2304×5120` & `5120×2304`). Staged Tier-1/2 banks stay raw (`ExpertBank::mxfp4_striped=false`); Lossless stays raw `0-ULP`.
- **Live `6× B70` `UD-Q3_K_XL` (`--moe-host-gb 1`):**
  - `Q3_ll_s0 / s1` (Lossless): `pf512` `81.2 / 86.6 tok/s`, `gen` `18.43 / 24.24 tok/s`, `VmRSS` `1223.4 / 1202.3 MiB` — **`Q3_LOSSLESS_0ULP_PASS len=32`**.
  - `Q3_bal_s0` (`striped=0`): `load=47.4 s`, `pf512=1.25 s (409.9 tok/s)`, `gen=32 tok` in `1.07 s` (**`29.87 tok/s`**), `VmRSS=1288.6 MiB`.
  - `Q3_bal_s1` (`striped=1`): `load=47.7 s`, `pf512=1.27 s (401.6 tok/s)`, `gen=32 tok` in **`0.99 s` (`32.34 tok/s`, `+8.3%`!)**, `VmRSS=1363.7 MiB` (`Q3_BAL_MATCH=True`).

## 3. Track B: Zero-Alloc `Ep6RoutePlan` + Parallel Dispatch Honesty Gate + `QM8_GATHER` (`Codex Astra 6.3 high`, `48ef2ef121`, Card 5 + CPU)

- **Profiled vs Unprofiled `6× EP6` Honesty Gate (`B70_DSV41_EP6_PARALLEL_DISPATCH`):**
  - Profiled `run_dsv41_gates.py` (`BLOCK_PROFILE=1` + `EP_PROFILE=1`): `W32` `518.8 → 530.7 tok/s` (`+2.3%`, `dispatch_enq 1.129 → 0.760 s`), `WC512` `1,162.7 → 1,213.2 tok/s` (`+4.3%`, `dispatch_enq 0.999 → 0.633 s`) — workers masked profiler sync overhead.
  - Unprofiled ABBA (`ep6_par_abba.py`):
    - `seq1 / seq2` (`PAR=0`): `W32_med` `70.46 / 70.44 ms` (`454.2 / 454.3 tok/s`), `WC512` `1,304.5 / 1,304.0 tok/s`.
    - `par1 / par2` (`PAR=1`): `W32_med` `71.17 / 71.09 ms` (`449.6 / 450.1 tok/s`), `WC512` `1,310.3 / 1,310.3 tok/s`.
    - **Result:** `W32` **`0.9904×` (`-1.0%`, `+0.68 ms/step`)**, `WC512` **`1.0047×` (`+0.47%`)**, `EXACT_DEC=True`, `EXACT_PF=True`.
  - **Showcase confirmation (`PAR=1` vs W25Q `PAR=0`, all 5 cells lost ITL p50):**
    - `2K indep C=32`: `114.35 → 114.2` (`ITL p50 85.95 → 86.3 ms`)
    - `2K indep C=64`: `112.52 → 112.4` (`ITL p50 85.98 → 86.3 ms`)
    - `2K shared C=32`: `257.18 → 254.4` (`ITL p50 85.22 → 85.4 ms`)
    - `2K shared C=64`: `264.00 → 263.2` (`ITL p50 85.32 → 85.7 ms`)
    - `8K shared C=32`: `110.30 → 110.1` (`ITL p50 88.63 → 89.0 ms`, `hit 75.8%`)
  - **Action taken:** Flipped `B70_DSV41_EP6_PARALLEL_DISPATCH` default to `0` (kept `=1` opt-in + zero-alloc `Ep6RoutePlan` reuse). Rebuilt final binary (`2bca0fdcdc02...`) verified live with zero manual env flags: **`W32_med=70.39 ms (454.6 tok/s)`**, **`WC512=6.264 s (1,307.8 tok/s)`**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **B2 (`QM8_GATHER` vs `QM8_BLOCK`, Card 5, 300 cases `0-ULP`):**
  - `k_sel=2048` / `512` NEO 26.44: `QM8_GATHER` **`1.0026×` (`5/16` reg.) / `1.0028×` (`7/16` reg.)**; `QM16_GATHER` **`0.8212×` / `0.8339×`**.
  - `k_sel=2048` / `512` System L0: `QM8_GATHER` `1.0892×` / `1.0937×` (`0` reg.).
  - Kept `QM8_BLOCK` default (`B70_DSV41_MLA_QTILE_ARM` opt-in).
