# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2AA Receipt

models: opus=fa2-q8-bq16-reverted+q8p-r4-reverted kimi=k3.1-pro(q8p-m8-0ulp+gqa16-reverted)+k3.2-flash(tests+runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** Track B1 Pivot `0-ULP` `SimtXmxQ80M8` for `M=6..8` (`B70_MUSE_Q8P_SIMTXMX_M8=1` default / `=0` rollback to `SimtXmxQ80Fast`, `AHEAD=0` or `FAST=0` disables both Col16 and M8) + `GemvMRKernel` signed-zero (`-0.0f → +0.0f`) parity fix on all 4 wide Q8P output paths + Track B2 hardened audit tests (closing Wave-2Z Astra `P1.3`, `P2.1`, `P2.7`, `P3#8`, `P3#9`) + Carbon Pro & Codex Astra 6.3 `high` audit fixes + 3 Zero-Sunk-Cost Reverts.
- **Base HEAD:** `a208e5a2d5` (`a208e5a2d5f868eca2dc56c888818a8d8a563783`, Wave-2Z commit `muse-glimmer(1x): Wave-2Z GQA16 Roles SLM V2 + 0-ULP Q8P Col16 + xhigh cumul audit`) on `main`. **1-TU rebuild: `muse_tu.o` ONLY.** Wave-2AA source/test changes remain **uncommitted** in the working tree.
- **Final binary:** sha256 `4ed07c6a1287e3c96e353b4b4a1722095cfa03d2ca5cb3848a3386e9e8b40a51` (`267,345,976` bytes, `255M` / `254.96 MiB`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths re-hashed identical via `sha256sum`). Baseline Wave-2Z binary sha256 `d5bcd92859dc82f5bc8fe859cde8177e66d0143cfe2cf71a3dce4de52f9c672c`.
- **Scope & Isolation:** **11 wave files total** — strictly **8 code/test files** (`muse_tu.o` header `arcane/src/models/muse_glimmer_q8p_int8.hpp` + 6 GPU tests `arcane/tests/test_muse_{2d_q8p_int8,2p_q8_kv_s8_dpas,2s_q8p_simtxmx,2x_gqa16_q8_slm,2z_q8p_ahead,2aa_fa2_bq16}_gpu.cpp` + 1 CPU test `arcane/tests/test_muse_2y_shortlist_cpu.py`) plus **3 receipt files** (`results/muse-glimmer-1x-wave2aa.{json,md}` and `CURRENT.md`). `git status -s` confirmed exactly the 7 modified (`M`) + 1 untracked (`??`, `test_muse_2aa_fa2_bq16_gpu.cpp`) code/test files; all 3 reverted-track files (`muse_glimmer_gqa16_decode.hpp`, `muse_glimmer_fa2_128.hpp`) are clean.
- **Zeinfo (`arcane_zeinfo.py --baseline`, `/tmp/w2aa_zeinfo.json`):** `images=64 (+0)`, `kernels=5961 (+1 vs Wave-2Z 5960, SimtXmxQ80M8)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`. **0 new spills.**
- **Structured receipt:** [muse-glimmer-1x-wave2aa.json](muse-glimmer-1x-wave2aa.json) (prior wave: [muse-glimmer-1x-wave2z.md](muse-glimmer-1x-wave2z.md) / [muse-glimmer-1x-wave2z.json](muse-glimmer-1x-wave2z.json)).

## Shipped Track B1 Pivot — `0-ULP` `SimtXmxQ80M8` (`B70_MUSE_Q8P_SIMTXMX_M8`, `arcane/src/models/muse_glimmer_q8p_int8.hpp`)

- **Kernel & dispatch:** `SimtXmxQ80M8` = `SimtXmxQ80Col16R4<8, 128, 3, 8, Hint::none, 2, true, true>` (Kimi K3.1 Pro) for **`M=6..8`** behind **`B70_MUSE_Q8P_SIMTXMX_M8=1`** (default `1`; `=0` rolls **only `M=6..8`** back to `SimtXmxQ80Fast`). **`B70_MUSE_Q8P_SIMTXMX_AHEAD=0` or `B70_MUSE_Q8P_SIMTXMX_FAST=0` disables both Col16 and M8.** `M=9..16` stays on `SimtXmxQ80Col16`; **`M=5` kept on `Fast`** (`wo` `0.993x`, even though `down` `M=5` reached `1.143x`). Pivot followed directly from the reverted Q8P 4-rows/thread `M=12..16` experiment. Template guards restrict M8 to `MR==8` and Col16 to `MR==16`; Astra clean checks confirmed geometry/rotation, triple buffering, convergent barriers, `K` bounds, env hierarchy and `13,824 B` SLM.

### Standalone Cold-DRAM ABBA vs `Fast` (verbatim ratios & `down` latencies)

| `M` | `wq` | `wq+gate` | `wo` | `down` speedup | `down` (`Fast → M8`) µs | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 6 | `1.102x` | `1.106x` | `1.108x` | **`1.215x`** | `564.3 → 464.4` | Ship on M8 |
| 7 | `1.221x` | `1.142x` | `1.138x` | **`1.285x`** | `624.0 → 485.4` | Ship on M8 |
| 8 | `1.105x` | `1.079x` | `1.100x` | **`1.298x`** | `638.5 → 492.0` | Ship on M8 |
| 5 | — | — | `0.993x` | `1.143x` | — | **Kept on `Fast`** |

## Audits Folded & Track B2 Hardened Tests

- **Audit verdicts:** Carbon Pro `0 P0 / 0 P1 / 1 P2 / 5 P3`; Codex Astra 6.3 `high` (`/tmp/w2aa_astra_audit.txt`, 157,638 tokens) `FIX FIRST — 0 P0, 2 P1, 4 P2, 3 P3`.
- **Astra P1.1 (signed-zero bit parity):** Added **`+ 0.0f` on `y`** at all **4 wide q8p output paths** (`SimtXmxQ80Fast`, `SimtXmxQ80Col16`, `SimtXmxQ80Col16R4`/M8, `SimtXmxQ80`) to match `GemvMRKernel<GGML_Q8_0>` (`tot + bv`, `bv=+0.0f` when bias is absent), turning `-0.0f` into `+0.0f`. Device-verified against **raw `GemvMRKernel`** with Astra's exact underflow counterexample (FP16 scale `0x0001` = `2^-24`, codes `-1,0`, `X=2^-126` → lane FMA rounds `-2^-150` to `-0.0f`) for **`M=6,7,8,11,16,22,23,24`** (default + `force_cols=2`).
- **Astra P1.2 / Carbon P2.1 (FA2-only build break):** Wrapped `B70_MUSE_GQA16_Q8_SLM=0` pin in `test_muse_2p_q8_kv_s8_dpas_gpu.cpp` inside `#ifndef B70_MUSE_2T_FA2_ONLY` (verified `-DB70_MUSE_2T_FA2_ONLY -fsyntax-only` OK).
- **Clean P2/P3 test fixes folded:** `extern char** environ` + M8 strip in `test_muse_2d`; explicit `!do_bench` error under `MUSE_2Z_SWEEP` in `test_muse_2z`; checked `std::strtoll` parsing + `cerrno` + `memcmp` + zero-mass comment tightening in `test_muse_2aa`; `std::fabs(sc)` + printf nit in `test_muse_2x`; `close_pos+1` bounds check in `test_muse_2y`.
- **Track B2 hardened audit tests (closing Wave-2Z Astra items):** `test_muse_2d` (`P1.3`), `test_muse_2y` (`P2.1`), `test_muse_2x` (`P2.7`), `test_muse_2s` (`P3#8`), `test_muse_2p` (`P3#9`).

## Standalone Verification & Spills (all post-fix where touched)

- **`test_muse_2d` (`-DQ8P_PART=1 --only exact`):** `GPU_MUSE_2D_PARTIAL PASS checks=1991 failures=0` (`/tmp/w2aa_2d_fix_exact.log`); **0 Muse spills** (3 unrelated shared-header spills in `MoeGroupedIQuantXmxFastKernel` / `GemvMRKernel<1014,7|8,2>` out of 2481 kernels).
- **`test_muse_2z_q8p_ahead_gpu.cpp --verify`:** `GPU_MUSE_2Z_Q8P_AHEAD PASS checks=23677 failures=0` (`0-ULP` phase `-0.0f=0`), zeinfo **753 kernels `0/0/0`**.
- **`test_muse_2x_gqa16_q8_slm_gpu.cpp --verify` (`V2=1` and `V2=0`):** `GPU_MUSE_2X_GQA_SLM PASS checks=3551 failures=0` on both, zeinfo **706 kernels `0/0/0`**.
- **`test_muse_2s_q8p_simtxmx_gpu.cpp --rounds 1`:** `GPU_MUSE_2S PASS checks=433 failures=0`, zeinfo **732 kernels `0/0/0`**.
- **`test_muse_2p_q8_kv_s8_dpas_gpu.cpp --no-bench`:** `GPU_MUSE_2P_Q8KV PASS checks=4522 failures=0`, zeinfo **704 kernels `0/0/0`**.
- **`test_muse_2y_shortlist_cpu.py --strict`:** `HEADER_CONTRACTS=PASS`, **16/16 mutations** caught, ASan/UBSan `checks=740 failures=0`.
- **`test_muse_2aa_fa2_bq16_gpu.cpp`:** **2403/2403 PASS**, `0/0/0` spills (753 default / 708 sweep kernels). **Honest note:** 2403/2403 PASS was Opus-verified **pre-nit**; after the final test-only P2/P3 nits only `-fsyntax-only` was run (**OK**), not a full GPU re-run.
- **`-DB70_XE_LPG -fsyntax-only`:** `SYN_OK` on `muse_glimmer_q8p_int8.hpp`, `muse_glimmer_graph.hpp`, `test_muse_2d`, `2x`, `2z`, `2aa` (pre-existing missing `B70_XE_LPG` stubs in `2p` and `2s` noted).

## Live Card-0 ABBA, Regression & Safety (`/tmp/wave2aa_live.json`, `/tmp/w2aa_live.log`)

Verdict **`WAVE2AA_LIVE_ALL_PASS`** (`all_pass=True`, `failures=[]`), `TOTAL_NEW_GPU_FAULTS=0` (`dmesg_fault_line_delta=0`). All **5 sections** ran (`q8p_m8_df2_ll_s7_ddtree`, `df2_ll_s15_ddtree`, `plain_ll`, `df2_spd_m16`, `safety`): 7 timed cases (4 ABBA runs + 3 regression runs) with **0 errors** and **0 nonempty `sha_mismatches`**, `load_s` `7.30–8.25 s` (plus 6 safety CLI checks). All Lossless cases ran `kv=f16` (default 16-bit KV untouched).

- **`q8p_m8_df2_ll_s7_ddtree` ABBA (`B70_MUSE_Q8P_SIMTXMX_M8` `0→1→1→0`, `AHEAD=1`, `FAST=1`):** `cross_arm_bit_identical=True` across all 4 ABBA runs (`zero_ulp_enforced=True`), all **3/3 golden Lossless SHAs** exact on every arm (`dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0`). `meanD` `54.795 → 55.042 tok/s` (**`meanD_ratio=1.0045`**, `+0.247 tok/s`; per-job ratios `code 1.0056`, `math 1.0042`, `prose 1.0037`); `wall_ms` `73.8442 → 73.5078 ms` (**`wall_ms_delta=-0.3364 ms/step`**, speedup `1.0046x`; per-job deltas `code -0.4215`, `math -0.3050`, `prose -0.2825 ms`); prefill `P_tok_s` `593.2917 → 595.7285` (`1.0041x`). Stage means (`M8=0 → M8=1`): `down_ms` `17.0097 → 16.744` (`1.0159x`), `wo_ms` `3.9065 → 3.8253` (`1.0212x`), `gate_up_ms` `29.374 → 29.3095` (`1.0022x`), `qkv_gate_ms` `10.859 → 10.9367` (`0.9929x`), `dec_attn_ms` `2.407 → 2.3997`. E2E `s7` wall gain is modest (`-0.34 ms/step`) because `down`/`wo` are only part of total step time.
- **Regression:** `df2_ll_s15_ddtree` `math_g128` SHA `41873888adcf` OK (`sha_ok=True`, `meanD=84.392`); `plain_ll` **5/5** golden SHAs (`dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0` / `72bbf20b2ce6` / `e3e04cea2f5e`); `df2_spd_m16` `meanD=109.8` (`code 94.633`, `math 172.867`, `prose 61.9`).
- **Safety:** `O mode` `0/1/0/2/0` ×5 all `14e42e803951`, `code64=874876ba89b7`, `cli_391=True`, `cli_17x23_ok=True`, `new_gpu_faults=0`.

## 3 Zero-Sunk-Cost Reverts & Key Hardware Findings (DO NOT RETRY)

1. **GQA16 Roles outlining/reordering** (Kimi K3.1 Pro, `muse_glimmer_gqa16_decode.hpp` — **reverted cleanly**, clean in `git status`): missed **`M=32 64K <= 540 us`** kill gate (`587.63–625.05 us`), even though `RolesC` hit `M=16 131K` **`501.41 us`** (`1.205x` W2Y). **Lesson:** outlining/reordering Roles does not close the convergent `M=32 64K` gap; do not retry.
2. **Q8P 4 rows/thread at `M=12..16`** (Opus 5.6, `muse_glimmer_q8p_int8.hpp` — **reverted cleanly**): missed **`>=1.10x`** kill gate (`4x8` `0.81–0.90x`, `4x16` `0.48–0.62x`, `4x4` `0.85–0.94x`; `down` `M=16` **`922.9` vs `798.3 us`**). This failure **led directly to the winning `SimtXmxQ80M8` discovery**. **Lesson:** do not retry 4 rows/thread at `M=12..16`.
3. **FA2-128 Q8 S8 V2 `BQ=16` / lean tile** (Opus 5.6, `muse_glimmer_fa2_128.hpp` — **reverted cleanly**, file clean; decoupled `test_muse_2aa_fa2_bq16_gpu.cpp` kept with rejected kernel behind `#ifdef MUSE_2AA_SWEEP`): existing `Q8 S8 V2` is already faster than FP16 (**`12.041` vs `13.101 ms`** @ 64K, **`24.250` vs `25.880 ms`** @ 131K). Lean tile reached only **`1.060x`** @ 64K and **failed accuracy** (`1.57e-3` vs `4.55e-4`); removing **all V loads** saved only **~3%** (`11.56 → 11.21 ms`). **Hardware finding:** the real FA2-128 bottleneck is **horizontal max/sum reductions (~500/1400 instrs/tile)**, not V-load traffic.

*Receipts pass edited only `results/muse-glimmer-1x-wave2aa.{json,md}` and prepended this wave's entry to `CURRENT.md` (Wave-2Z and all older entries untouched). It ran no GPU binary, compiler (`icpx`/`ocloc`), `build.sh`, or git `commit`/`push`/`rebase` commands.*
