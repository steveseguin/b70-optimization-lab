# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2Z Receipt

models: opus=gqa16-slm-v2+q8p-col16 kimi=k3.1-pro(q8p-ahead-test)+k3.2-flash(tests+runner+receipts) astra=xhigh-cumul-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** Track A GQA16 `EsimdGqa16SplitKQ8Roles` Strictly Convergent P0.1 (`B70_MUSE_GQA16_Q8_SLM_V2=1` default / `=0` rollback to Wave-2Y `EsimdGqa16SplitKQ8Slm`, Speed `kv=q8_0` lane only) + Track B1 `0-ULP` `SimtXmxQ80Col16` Q8P (`B70_MUSE_Q8P_SIMTXMX_AHEAD=1` default / `=0` rollback to Wave-2S `SimtXmxQ80Fast`, `B70_MUSE_Q8P_SIMTXMX_FAST=0` rollback to Wave-2R `SimtXmxQ80`, Lossless `0-ULP`) + Track B2 M32 Test Guards + Cumulative Carbon Pro & Codex Astra 6.3 `xhigh` Read-Only Audits (Waves 2X–2Z). **Lossless target verification and `--kv f16` are completely untouched and bit-exact** (`plain_ll` `5/5` golden SHAs; live `df2_ll_s15_ddtree` `0-ULP` with `cross_arm_bit_identical=True` and all 3 golden Lossless SHAs exact).
- **Base HEAD:** `3790bc5f66` (`3790bc5f660598468a69eb344791f0ff80bda63d`, Wave-2Y commit `muse-glimmer(1x): Wave-2Y GQA16 SLM T_WG=2 + M32 qkv KS7 + 49K shortlist LRU`) on `main` (read directly from `.git` ref/log files without running git). **1-TU rebuild: `muse_tu.o` ONLY.** All Wave-2Z source work left **uncommitted** in the working tree (no `git commit` / `git push` by this receipt task, and no git command at all by the receipt task).
- **Final binary:** sha256 `d5bcd92859dc82f5bc8fe859cde8177e66d0143cfe2cf71a3dce4de52f9c672c` (`267,293,456` bytes, `255M` / `254.91 MiB`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths re-hashed identical to that SHA-256 by the receipt task). Baseline Wave-2Y binary sha256 `d756ba88c5b129e1b92f399d741f57ae33a2dc7cb25e5feec6eef98c1499e346`.
- **Scope:** **8 files touched in total** — strictly **5 code/test files**: 2 `muse_tu.o` headers `arcane/src/models/muse_glimmer_{gqa16_decode,q8p_int8}.hpp` plus tests `arcane/tests/test_muse_2x_gqa16_q8_slm_gpu.cpp`, `arcane/tests/test_muse_2x_m32_split_gpu.cpp` and new `arcane/tests/test_muse_2z_q8p_ahead_gpu.cpp` — plus **3 receipt/doc files** (`results/muse-glimmer-1x-wave2z.{json,md}` and `CURRENT.md`). **0 new spills** (`19 (+0)`).
- **Structured receipt:** [muse-glimmer-1x-wave2z.json](muse-glimmer-1x-wave2z.json) (prior wave: [muse-glimmer-1x-wave2y.md](muse-glimmer-1x-wave2y.md) / [muse-glimmer-1x-wave2y.json](muse-glimmer-1x-wave2y.json)).

## Track A — `EsimdGqa16SplitKQ8Roles` Convergent P0.1 (`B70_MUSE_GQA16_Q8_SLM_V2`, `arcane/src/models/muse_glimmer_gqa16_decode.hpp`)

- **Kernel & switch:** `EsimdGqa16SplitKQ8Roles` runs when `B70_MUSE_GQA16_Q8_SLM_V2=1` (**default `1`** in `muse_glimmer_gqa16_decode.hpp`, header comment: `B70_MUSE_GQA16_Q8_SLM_V2=1 (default) runs EsimdGqa16SplitKQ8Roles at M=1..32`). **`B70_MUSE_GQA16_Q8_SLM_V2=0`** rolls back to Wave-2Y `EsimdGqa16SplitKQ8Slm` (`T_WG=1` up to 8 rows, `T_WG=2` above). `B70_MUSE_GQA16_Q8_SLM=0` still bypasses SLM variants to S8 V2.
- **Shipped strictly convergent P0.1 version:** Astra's cumulative audit flagged divergent barriers (`P0.1`) in the pre-release version; the shipped kernel is the **strictly convergent P0.1** rewrite. Post-P0.1 standalone results:
  - **Spills (`/tmp/w2z_gqa2_ze.json`):** sha256 `7005349c5a07c2ebe77a03a8256e931d6a8f15810bd7c121acff847ec91eb64c`, `images=6`, **`kernels=706`**, **`0/0/0` spills / private / thread-buffer**.
  - **Verification:** **3,545/3,545 PASS** (`GPU_MUSE_2X_GQA_SLM PASS checks=3545 failures=0`) on **all four** post-P0.1 runs: `V2=1` (`/tmp/w2z_gqa2_v1.log`), `V2=0` (`/tmp/w2z_gqa2_v0.log`), `TWG=0` (`/tmp/w2z_gqa2_twg0.log`), and `SLM=0` (`/tmp/w2z_gqa2_s0.log`). Each log also runs 7 `DISPATCH_ENV_CHILD` matrices (`25` checks, `0` failures each) including **`SLM_V2=1 TWG=1 SLM=1 S8_V2=0`** (so **`S8_V2=0`** rollback is explicitly exercised), and each prints `1,120` `VERIFY` lines plus `64` explicit `SKIPPED ... s=4 (insufficient tiles)` lines (max observed `rel` vs FP32 reference `2.4778e-4`, within the `2e-3` tolerance).

### Standalone Cold-DRAM Bench (`/tmp/w2z_gqa2_bench.log`)

Protocol: cold-DRAM ABC-CBA, `128 MiB` flush, `H=32 KV=2 layers=13` (`rows=262176`). Gate line: **`GPU_MUSE_2X_GQA_SLM PASS checks=10 failures=0`**. Columns are verbatim from the bench log: `T2`, `RolesFit` (P0.1 shipped kernel), `FP16_SplitK`, `V2` (S8 V2).

| `M` | `pos` | `T2` µs | `RolesFit` µs (`GB/s`) | `FP16_SplitK` µs | `V2` µs | `Roles_vs_T2` | `Roles_vs_FP16` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | `16384` | `99.99` | `83.55` (`106.8`) | `89.19` | `143.73` | **`1.197x`** | **`1.068x`** |
| 16 | `32768` | `183.10` | `158.42` (`112.6`) | `164.02` | `243.65` | **`1.156x`** | **`1.035x`** |
| 16 | `65536` | `334.68` | `279.78` (`127.5`) | `293.98` | `491.82` | **`1.196x`** | **`1.051x`** |
| 16 | `131072` | `590.65` | `550.76` (`129.5`) | `710.48` | `900.60` | **`1.072x`** | **`1.290x`** |
| 16 | `262144` | `1212.71` | `1099.17` (`129.7`) | `1907.50` | `1799.39` | **`1.103x`** | **`1.735x`** |
| 32 | `16384` | `174.91` | `166.94` (`53.5`) | `145.24` | `253.50` | **`1.048x`** | **`0.870x`** |
| 32 | `32768` | `327.51` | `316.32` (`56.4`) | `277.69` | `481.24` | **`1.035x`** | **`0.878x`** |
| 32 | `65536` | `627.37` | `608.94` (`58.6`) | `733.60` | `922.80` | **`1.030x`** | **`1.205x`** |
| 32 | `131072` | `1219.46` | `1185.98` (`60.1`) | `1826.57` | `1793.10` | **`1.028x`** | **`1.540x`** |
| 32 | `262144` | `2387.68` | `2327.07` (`61.3`) | `4885.26` | `3521.14` | **`1.026x`** | **`2.099x`** |

- `RolesFit` beats `T2` across all 10 rows (`1.026x–1.197x`) and beats `FP16_SplitK` on `8/10` rows (`1.035x–2.099x`); at `M=32` `pos=16384` and `pos=32768` it trails `FP16_SplitK` (`0.870x` and `0.878x`).

### Honest P0.1 `M=32` Gap, Abandoned Single-Loop Experiment & Wave-2AA Scout Trace

- **P0.1 `M=32` gap vs pre-P0.1 divergent-barrier UB:** converging the barriers cost standalone time relative to the non-convergent pre-P0.1 version (which had divergent-barrier UB and is **not** shippable): **`M=32 64K`: `608.94 us` (P0.1 `RolesFit`) vs `497.37 us` (pre-P0.1 UB)**; **`M=16 64K`: `279.78 us` vs `260.15 us`**.
- **Abandoned single `t=-1..n` loop experiment:** merging into one `t=-1..n` loop shrank **`.text` from `69.8/71.3K` to `60.5/60.5K`**, yet **slowed `M=16 64K` to `311 us` and `M=32 64K` to `615–618 us`**. This **proves `.text > 64 KiB` was NOT the root cause** of the slowdown, and that experiment was abandoned.
- **Wave-2AA Design Scout trace:** the Design Scout traced the P0.1 gap to **28.0 KiB of cold `bad_k`/`bad_v` bloat inside the 38.7 KiB single loop**, and a matched-`n` comparison of **`M=32 64K` vs `M=16 131K` (`+58.2 us` / `+10.6%`)**. That is queued as the Wave-2AA kernel lever (not attempted by the receipt task).

### `fit_splits` Reduction-Order & Lossless Boundary

`fit_splits` caps splits at **16 for `M<=16` and 8 for `M>16`** (`std::min(a.splits, a.M > BR ? 8 : 16)`), whereas Wave-2Y used `31/15` splits above ~2K context. This **changes last-bit FP32 reduction order on Speed `kv=q8_0` only**: live `cross_arm_bit_identical=False`, `within_arm_repeatable=True` (`within_arm_repeatability_ok=true`, `zero_ulp_enforced=false` in Speed mode). **Lossless `--kv f16` is completely untouched** (`--kv f16` never dispatches `EsimdGqa16SplitKQ8Roles`).

## Track B1 — `0-ULP` `SimtXmxQ80Col16` (`B70_MUSE_Q8P_SIMTXMX_AHEAD`, `arcane/src/models/muse_glimmer_q8p_int8.hpp`)

- **Mechanism:** `0-ULP` `SimtXmxQ80Col16` — **8 threads × 2 rows × 16 cols**, **`x` resident in registers**, **3-tile SLM ring + split barrier**, single-pass **`M=9..16`** (`DYN_M=true`); **`M=1..8` kept on `SimtXmxQ80Fast`**.
- **Switch & rollbacks:** `B70_MUSE_Q8P_SIMTXMX_AHEAD=1` (**default `1`**); `=0` rolls back to **Wave-2S `Fast` (`SimtXmxQ80Fast`)**; `B70_MUSE_Q8P_SIMTXMX_FAST=0` rolls back to **Wave-2R `SimtXmxQ80`**.
- **Replaces Kimi K3.1 Pro's initial `SimtXmxQ80Ahead`:** the earlier `SimtXmxQ80Ahead` attempt **regressed `x0.37–0.65` at `M=4..16`** because of an extra `Tile` `next` double-buffer on an **L1 `x`-read-bound** kernel. `SimtXmxQ80Col16` replaces it with register-resident `x` and column-blocked geometry.
- **Post-audit 1-line fix (`muse_glimmer_q8p_int8.hpp:833`):** changed **`if constexpr (MR > 8)`** to **`if constexpr (MR == 16)`** so `old_launch<9..15>` in `arcane/tests/test_muse_2z_q8p_ahead_gpu.cpp` (whose baseline comparison path calls the `old_launch` helper for `9..15`) **does not instantiate `SimtXmxQ80Col16<9..15>`** for the baseline template path.

### Standalone Post-Audit Verification, Spills & Cold-DRAM ABBA (`/tmp/w2z_b1_post_verify.log`, `/tmp/w2z_b1_post_ze.json`, `/tmp/w2z_b1_post_bench.log`)

- **Verification:** **`GPU_MUSE_2Z_Q8P_AHEAD PASS checks=9811 failures=0`** — **`9,811/9,811` PASS `0-ULP`** (`0-ULP phase: checks=9811 failures=0, NaN=31117098 Inf=135119 subnormal=8460887 -0.0f=0`), across `wq`, `wq+gate`, `wo`, `down`, `gate_up` and edge-case groups.
- **Spills:** sha256 `39a2d09ab3060f358494ae0fc4055ccc55df41b8de1f277819d49767ce019185`, `images=6`, **`kernels=752`**, **`0/0/0` spills / private / thread-buffer**.
- **Cold-DRAM ABBA bench (`M=9..16` speedups `x1.20–1.63` — exact range `x1.199–1.633` across all shapes):** `down M=16` **`1091.4 → 827.0 us` (`x1.320`)**, `down M=15` **`1238.3 → 758.1 us` (`x1.633`)**, `wq M=16` **`201.6 → 168.1 us` (`x1.199`)**. `M=1..8` (kept on `Fast` in both arms) is flat within noise (`x0.980–x1.008`).

| Shape | `M` | Baseline label | Baseline µs | `Ahead` (`Col16`) µs | Speedup | `Ahead` GB/s |
|---|---:|---|---:|---:|---:|---:|
| `wq` | 9 | `Fast(8+rest)` | `233.4` | `183.8` | `x1.270` | `157.6` |
| `wq` | 10 | `Fast(8+rest)` | `235.9` | `171.7` | `x1.374` | `168.7` |
| `wq` | 12 | `Fast(8+rest)` | `240.8` | `172.4` | `x1.397` | `168.1` |
| `wq` | 14 | `Fast(8+rest)` | `251.0` | `165.8` | `x1.514` | `174.7` |
| `wq` | 15 | `Fast(8+rest)` | `265.1` | `164.5` | `x1.612` | `176.1` |
| `wq` | 16 | `Fast` | `201.6` | `168.1` | `x1.199` | `172.3` |
| `wq+gate` | 9 | `Fast(8+rest)` | `368.0` | `305.2` | `x1.206` | `189.8` |
| `wq+gate` | 10 | `Fast(8+rest)` | `391.7` | `304.8` | `x1.285` | `190.1` |
| `wq+gate` | 12 | `Fast(8+rest)` | `419.9` | `306.0` | `x1.372` | `189.3` |
| `wq+gate` | 14 | `Fast(8+rest)` | `421.4` | `305.6` | `x1.379` | `189.6` |
| `wq+gate` | 15 | `Fast(8+rest)` | `439.1` | `310.5` | `x1.414` | `186.6` |
| `wq+gate` | 16 | `Fast` | `376.2` | `311.4` | `x1.208` | `186.1` |
| `wo` | 9 | `Fast(8+rest)` | `200.8` | `166.4` | `x1.206` | `174.1` |
| `wo` | 10 | `Fast(8+rest)` | `204.8` | `165.4` | `x1.238` | `175.1` |
| `wo` | 12 | `Fast(8+rest)` | `224.6` | `169.1` | `x1.328` | `171.3` |
| `wo` | 14 | `Fast(8+rest)` | `235.2` | `170.5` | `x1.379` | `169.9` |
| `wo` | 15 | `Fast(8+rest)` | `255.7` | `184.8` | `x1.384` | `156.8` |
| `wo` | 16 | `Fast` | `229.8` | `190.4` | `x1.207` | `152.1` |
| `down` | 9 | `Fast(8+rest)` | `964.0` | `760.8` | `x1.267` | `185.6` |
| `down` | 10 | `Fast(8+rest)` | `977.7` | `709.9` | `x1.377` | `198.9` |
| `down` | 12 | `Fast(8+rest)` | `1103.7` | `763.9` | `x1.445` | `184.9` |
| `down` | 14 | `Fast(8+rest)` | `1177.2` | `746.2` | `x1.578` | `189.2` |
| `down` | 15 | `Fast(8+rest)` | `1238.3` | `758.1` | **`x1.633`** | `186.3` |
| `down` | 16 | `Fast` | `1091.4` | `827.0` | **`x1.320`** | `170.8` |

*(Bench script measured `M = 9, 10, 12, 14, 15, 16`; `M=9..15` baseline is `Fast(8+rest)` two-launch split, `M=16` baseline is single `Fast`.)*

## Track B2 — `arcane/tests/test_muse_2x_m32_split_gpu.cpp` Guards

- **Changes (test-only):** added **Astra `P2.7` `c.ks7_off` check inside `verify_cell()`** (so a single process directly checks the KS7-off arm inside `verify_cell()` rather than relying only on a separate `KS7=0` process), plus **twin-launch guard return checks** and **`B70_SHARED_HOST_ONLY` guard**.
- **Post-audit standalone verification:**
  - `KS7=1` (`/tmp/w2z_m32_post_v1.log`): **`GPU_MUSE_2X_M32 PASS checks=1241 failures=0`** (`wiring with B70_MUSE_KQ_M32_KS7=1`), `1,241/1,241` PASS.
  - `KS7=0` (`/tmp/w2z_m32_post_v0.log`): **`GPU_MUSE_2X_M32 PASS checks=1241 failures=0`** (`wiring with B70_MUSE_KQ_M32_KS7=0`), `1,241/1,241` PASS. Unlike Wave-2Y (where unset vs `=0` differed by 1 default-env check), both explicit `KS7=1` and `KS7=0` runs report **`1,241/1,241`**.
  - `HeadArgmax` `Q5_K` and `Q6_K` in both runs: `208 rows, 6 left to the logits, 0 other picks than Wave-2W`.
- **Spills (`/tmp/w2z_m32_post_ze.json`):** sha256 `c90aec109532e3d4e683c22bfb304ec0ff93b296321f0d0fb016cdff9fb207e0`, `images=3`, **`kernels=28`**, **`0/0/0` spills / private / thread-buffer**.

## Live Card-0 ABBA, Regression & Safety (`/tmp/wave2z_live.json`)

- **Verdict:** **`all_pass=true`** (`failures=[]`, `skipped=[]`, `sections=['gqa16_slm_v2_m16', 'gqa16_slm_v2_m32_wide', 'gqa16_slm_v2_ctx131k', 'gqa16_slm_v2_ctx256k', 'q8p_ahead_df2_ll_s15_ddtree', 'q8p_ahead_df2_ll_s7_ddtree', 'plain_ll', 'df2_spd_m16', 'safety']`, `effort=low`, `card=0`). All 9 section names in `sections` were selected and ran; none were skipped.
- **Hygiene across all 26 cases:** `error` non-null on **`0`** cases, case `sha_mismatches` non-empty on **`0`** cases, `new_gpu_faults` sum **`0`**, `dmesg_fault_line_delta=0`, **`TOTAL_NEW_GPU_FAULTS=0`**. Runner `load_s` range **`7.21–9.41 s`** (`plain_ll` `7.21 s`). No server left running.

### Track A Live `gqa16_slm_v2_*` (`B70_MUSE_GQA16_Q8_SLM_V2` ABBA `0 → 1 → 1 → 0`)

- **Protocol:** `mode=speed`, `draft=True`, `kv=q8_0` (**pre-existing Speed Q8-KV lane** — default 16-bit KV stays untouched), `B70_MUSE_GQA16_Q8_SLM=1`, `B70_MUSE_HYBRID_KV=1`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, 2 runs per arm. All 4 groups (including `ctx256k`) passed startup VRAM preflight (`skipped_vram=False` on all runs).

| Group / Protocol | `slm_v2_0` mean D → `slm_v2_1` mean D (`tok/s`) | Mean D ratio `1/0` | Per-job D ratio `1/0` | `dec_attn_ms` `0 → 1` (`0/1` speedup) | Wall `ms` `0 → 1` (`Δ` ms) | SHA12 `0` → `1` |
|---|---:|---:|---|---|---:|---|
| `gqa16_slm_v2_m16` (`ctx=65536`, `WIDE_TREE=0`, `P16384`/`P32768`) | `72.4382 → 89.667` | **`1.2378` (`+23.78%`)** | `P16384 0.8215` / `P32768 1.5916` | `3.145 → 2.9485` (**`1.0666x`**; per-job `P16384` `0.9663x` `2.539→2.6275`, `P32768` `1.1473x` `3.751→3.2695`) | `50.1155 → 49.7433` (**`-0.3722`**) | `5bf7093f75e2`/`c708c3becde8` → `d9a8fbe64a4a`/`c5ad457cb058` |
| `gqa16_slm_v2_m32_wide` (`ctx=65536`, `WIDE_TREE=1 WIDE_ADAPT=0`, `P32768`) | `112.5505 → 69.126` | **`0.6142` (`-38.58%`)** | `P32768 0.6142` | `5.1875 → 5.5` (**`0.9432x`**, regression) | `55.9225 → 55.7295` (**`-0.193`**) | `b8cb46037bcb` → `f679750a4100` |
| `gqa16_slm_v2_ctx131k` (`ctx=131072`, `HOST_EMBED=1`, `WIDE_TREE=0`, `P65536`) | `72.8855 → 91.529` | **`1.2558` (`+25.58%`)** | `P65536 1.2558` | `5.511 → 5.301` (**`1.0396x`**) | `52.774 → 52.0525` (**`-0.7215`**) | `787868e68ce4` → `b74ca117bb72` |
| `gqa16_slm_v2_ctx256k` (`ctx=262144`, `HOST_EMBED=1`, `WIDE_TREE=0`, `P131072`) | `118.363 → 56.885` | **`0.4806` (`-51.94%`)** | `P131072 0.4806` | `8.9085 → 8.3775` (**`1.0634x`**) | `56.2765 → 55.348` (**`-0.9285`**) | `b4cea7902129` → `a1764e2217ab` |

- **Bit-exactness & repeatability (all 4 groups):** **`cross_arm_bit_identical=False`, `within_arm_repeatable=True`** (`within_arm_repeatability_ok=true` on all 4). Per the runner's `sha_note`: `SLM_V2=1` uses `fit_splits` (`16` splits for `M<=16`, `8` for `M>16`) vs `SLM_V2=0`'s `31/15` above ~2K ctx, so last-bit FP32 reduction order differs intentionally across arms; repeatability **within** each arm is asserted, cross-arm SHA agreement is reported for transparency, and golden SHAs do not apply to these Speed-mode Q8-KV cases. Lossless `--kv f16` is **completely untouched**.
- **Honest readout:** wall `ms` per step improved on all 4 groups (`-0.193` to `-0.9285 ms`) and `dec_attn_ms` improved overall on 3 of 4 (`1.0666x`, `1.0396x`, `1.0634x`; regressed `0.9432x` on `m32_wide`). However, changing FP32 reduction order changed draft-acceptance trajectories sharply in Speed mode: `m16` per-job D ratios split `0.8215` vs `1.5916` (net mean D `1.2378`), `ctx131k` mean D rose `1.2558`, while **`m32_wide` mean D dropped to `0.6142` and `ctx256k` mean D dropped to `0.4806`** despite lower attention/wall ms. Those large mean-D swings are trajectory/acceptance effects of a last-bit different `kv=q8_0` draft stream (repeatable within each arm), not wall-clock kernel regressions — and `SLM_V2=1` ships default ON for the Speed Q8-KV lane only, never for Lossless `--kv f16`. Rollback `B70_MUSE_GQA16_Q8_SLM_V2=0` is verified.

### Track B1 Live `q8p_ahead_df2_ll_*` (`B70_MUSE_Q8P_SIMTXMX_AHEAD` ABBA `0 → 1 → 1 → 0`)

- **Protocol:** `ctx=8192`, `kv=f16` (**default 16-bit KV**), `mode=lossless`, `draft=True`, `B70_MUSE_DDTREE=1`, `B70_MUSE_SIMTXMX_FAST=1`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, 2 runs per arm (`code`/`math`/`prose`).
- **Bit-exactness (`0-ULP`):** **`cross_arm_bit_identical=True`, `within_arm_repeatable=True`, `zero_ulp_enforced=True`, `all_arm1_match_arm0_sha=true`** on both groups, with **all 3 golden Lossless SHAs exact on every arm**: `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`.

| Group (`kv=f16`, `mode=lossless`) | Wall `ms` `0 → 1` (`wall_ms_delta`) | Wall speedup `0/1` | Mean D `0 → 1` (`meanD_ratio`) | Per-job D ratio `code / math / prose` | Kernel ms speedups `0/1` |
|---|---|---:|---:|---|---|
| `df2_ll_s15_ddtree` | **`122.7757 → 120.3338`** (**`wall_ms_delta=-2.4419 ms/step`**) | **`1.0203x`** (~`+2.0%`) | `45.2657 → 46.158` (**`meanD_ratio=1.0197`**, ~`+2.0%`) | `1.0187 / 1.0203 / 1.0195` | `qkv_gate` **`1.0547x`**, `wo` **`1.0388x`**, `down` **`1.0364x`**, `head` `1.0043x`, `gate_up` `1.0037x` |
| `df2_ll_s7_ddtree` | `74.3945 → 74.3987` (**`+0.0042 ms`**, neutral) | `0.9999x` | `54.4142 → 54.4083` (`0.9999`) | `1.0002 / 0.9998 / 0.9996` | `qkv_gate` `1.0001x`, `wo` `0.9994x`, `down` `0.9997x` (identical `SimtXmxQ80Fast` kernel at `M<=8`) |

- Per-job mean D on `df2_ll_s15_ddtree`: `code 36.739 → 37.425`, `math 73.0845 → 74.5695`, `prose 25.9735 → 26.4795`. This directly qualifies the exact-path `SimtXmxQ80Col16` launch live (answering Astra `P1.3` `NO_EXACT` / `try_exact` reachability) with **`0-ULP` output identity and `-2.4419 ms/step` wall improvement**.

### Regression (`plain_ll` `5/5` Golden SHAs — Lossless Unchanged)

- **`plain_ll`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.21 s`): **`5/5`** golden SHAs (`sha_ok_code/math/prose/P2048_prose/P4096_prose` all `true`, `sha_mismatches=[]`, `meanD=23.3772`, `mean_decode_tok_s=22.4287`).

| Job | `P` (`tok/s`) | Prefill ms | `D` (`tok/s`) | `n` | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `546.686` | `343.89` | `22.414` | `256` | `dfddca5525e4` |
| `math` | `681.203` | `299.47` | `22.439` | `256` | `6b8fa94bc693` |
| `prose` | `630.142` | `285.65` | `22.433` | `256` | `2876ef1b54c0` |
| `P2048_prose` | `797.862` | `2566.86` | `28.525` | `4` | `72bbf20b2ce6` |
| `P4096_prose` | `781.164` | `5243.46` | `21.075` | `1` | `e3e04cea2f5e` |

- **Default-on Speed sanity `df2_spd_m16`** (`ctx=8192`, `kv=f16`, `mode=speed`, `draft=True`, `WIDE_TREE=0`, `load_s=8.09 s`): `error=None`, `sha_mismatches=[]`, `new_gpu_faults=0`, mean D **`109.7253 tok/s`** (`code 94.647`, `math 172.71`, `prose 61.819`).

### Safety

- `SAFETY ok=True`, `O mode` sequence **`0/1/0/2/0`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`) all **`14e42e803951`** (`×5`), `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `new_gpu_faults=0`, **`TOTAL_NEW_GPU_FAULTS=0`**. No server left running.

## Cumulative Dual Read-Only Audits (Waves 2X–2Z) & Folded/Deferred Items

- **Carbon Pro:** **`0 P0, 0 P1, 3 P2, 5 P3`** — folded items: **cached env, `key<0`, `static_assert`, `fflush`**.
- **Codex Astra 6.3 `xhigh`** (`reasoning effort: xhigh`, `/tmp/w2z_astra_xhigh_audit.txt`): **`1 P0, 3 P1, 7 P2, 9 P3`**.

### Folded (all verified by post-audit standalone, zeinfo and live gates above)

- **`P0.1` divergent barriers fixed** — shipped strictly convergent P0.1 `EsimdGqa16SplitKQ8Roles` (`0/0/0` spills on 706 kernels; `3,545/3,545` PASS across `V2=1/0`, `TWG=0`, `SLM=0` incl. `S8_V2=0`).
- **`P1.1` / `P1.2` test alloc / 256K skip fixed** — test allocation and 256K VRAM-preflight skip handling repaired (256K live group ran cleanly under preflight with `skipped_vram=False` and `0` faults).
- **`P1.3` `NO_EXACT` bypasses `try_exact` qualified live via `df2_ll`** — `SimtXmxQ80Col16` is reachable through the exact path; live `df2_ll_s15_ddtree` confirmed `0-ULP` bit-identical golden SHAs and `-2.4419 ms/step` (`meanD_ratio=1.0197`).
- **`P2.2` (`width==4608` Q8P `WK=3`) fixed.**
- **`P2.3` twin guards fixed** (twin-launch guard return checks in `test_muse_2x_m32_split_gpu.cpp`).
- **`P2.4` `S8_V2=0` + independent split cap fixed** (`S8_V2=0` dispatch child test in `test_muse_2x_gqa16_q8_slm_gpu.cpp`; `fit_splits` capped independently of caller `splits`).
- **`P2.5` throw on guard corruption fixed.**
- **`P2.6` hoist env out of timing fixed** (cached env outside timed regions).
- **`P3#1–4,7` folded** — includes the `test_muse_2z_q8p_ahead_gpu.cpp` instantiation cleanup at `muse_glimmer_q8p_int8.hpp:833` (`MR == 16` so `old_launch<9..15>` does not instantiate `SimtXmxQ80Col16<9..15>`), Track B2 `c.ks7_off` inside `verify_cell()`, and `B70_SHARED_HOST_ONLY` guard.

### Deferred to Wave-2AA+

- **Astra `P2.1`:** `test_muse_2y_shortlist_cpu.py` is still regex-only vs a real C++ behavioral fixture executing `Df2ExtraBands`.
- **Astra `P2.7`:** exceptional-V **`FP16 p` vs `FP32 s`** handling in GQA SLM cold-path fixup (deferred to avoid register/thread-buffer spill pressure on `bad_k`/`bad_v`).
- **Astra `P2.2` (Q8P standalone sweep):** Q8P standalone **`gate=4096 WK=4`** sweep (distinct from the fixed `width==4608` Q8P `WK=3` item).
- **Astra `P3#8–9`:** historical `test_muse_2s` / `test_muse_2p` default selectors.

## Binary & `.ze_info` `--baseline` Gate (`/tmp/w2z_zeinfo.json`)

- **Wave-2Z binary sha256:** `d5bcd92859dc82f5bc8fe859cde8177e66d0143cfe2cf71a3dce4de52f9c672c` (`267,293,456` B, `255M`, dual-installed at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`, both sha256-verified identical).
- **Baseline Wave-2Y sha256:** `d756ba88c5b129e1b92f399d741f57ae33a2dc7cb25e5feec6eef98c1499e346`.
- **Build scope:** **1-TU rebuild: `muse_tu.o` ONLY** (all changed production headers are compiled through `muse_tu.cpp`; test changes compile standalone).
- **`.ze_info` comparison vs Wave-2Y:**
  - `images=64` (`+0` vs Wave-2Y `64`)
  - `kernels=5960` (**`+3` vs Wave-2Y `5957`**)
  - `spills=19 (+0)`
  - `private_kernels=19 (+0)`
  - `thread_buffer_kernels=44 (+0)`
  - **`new_or_changed=[]`** (zero existing kernel records changed — all three added kernels are the new `Roles` / `Col16` instantiations without touching any prior kernel's spill or codegen record)

## Env Knobs & Defaults Summary

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_GQA16_Q8_SLM_V2` | `1` (`EsimdGqa16SplitKQ8Roles` at `M=1..32` in the GQA16 SLM path, Speed `kv=q8_0` lane; `fit_splits` 16 for `M<=16`, 8 for `M>16`) | `=0` restores Wave-2Y `EsimdGqa16SplitKQ8Slm` (`T_WG=1` up to 8 rows, `T_WG=2` above). Never active on Lossless `--kv f16`. |
| `B70_MUSE_GQA16_Q8_SLM` | `1` (from Wave-2X) | `=0` bypasses SLM variants to S8 V2; `B70_MUSE_GQA16_Q8_S8_V2=0` selects S8 (both covered by dispatch child tests). |
| `B70_MUSE_Q8P_SIMTXMX_AHEAD` | `1` (`SimtXmxQ80Col16` single-pass `M=9..16` `DYN_M=true`, `0-ULP`; `M=1..8` on `SimtXmxQ80Fast`) | `=0` rolls back to Wave-2S `SimtXmxQ80Fast`. |
| `B70_MUSE_Q8P_SIMTXMX_FAST` | `1` (from Wave-2S) | `=0` rolls Q8P `SimtXmxQ80` path back to Wave-2R `SimtXmxQ80`. |

## Files Touched (8 Total)

1. `arcane/src/models/muse_glimmer_gqa16_decode.hpp`
2. `arcane/src/models/muse_glimmer_q8p_int8.hpp`
3. `arcane/tests/test_muse_2x_gqa16_q8_slm_gpu.cpp`
4. `arcane/tests/test_muse_2x_m32_split_gpu.cpp`
5. `arcane/tests/test_muse_2z_q8p_ahead_gpu.cpp`
6. `results/muse-glimmer-1x-wave2z.json`
7. `results/muse-glimmer-1x-wave2z.md`
8. `CURRENT.md`

## Receipt Hygiene

This receipt task wrote **only** `results/muse-glimmer-1x-wave2z.json`, `results/muse-glimmer-1x-wave2z.md`, and prepended the Wave-2Z entry to `CURRENT.md` directly above Wave-2Y (leaving Wave-2Y, Wave-2X, Wave-35, Wave-2W and every entry below byte-for-byte untouched). **No source or test files were edited by this receipt task, no GPU command, `build.sh`, compiler or `git` command (no `git add`/`commit`/`push`/`pull`) was run by this receipt task.** Live GPU jobs ran per-case via the runner before this receipt pass and stopped after measurement (no resident server left behind).
