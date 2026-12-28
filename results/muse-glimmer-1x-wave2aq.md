# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AQ Receipt

- **Date (UTC):** 2026-12-28
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0, `--kv f16` (full 16-bit KV)
- **Base commit (`origin/main`):** `c4f336dc485b885cb188419ba4807881334ecb00` ([Wave-2AP](muse-glimmer-1x-wave2ap.md))
- **Scope:** Four strictly disjoint `muse_tu.o` files: [`arcane/src/models/muse_glimmer_iq_strip_q8p.hpp`](../arcane/src/models/muse_glimmer_iq_strip_q8p.hpp), [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp), [`arcane/tests/test_muse_2aq_iq_strip_v2_gpu.cpp`](../arcane/tests/test_muse_2aq_iq_strip_v2_gpu.cpp), and [`arcane/tests/bench_muse_2aq_abba.py`](../arcane/tests/bench_muse_2aq_abba.py). Zero edits to `arcane/include/**`, `mla_moe_tu.o` (source), `AGENTS.md`, `pilot2_g0_manifest.json`, or `b70_engine.cpp`. Uncommitted on `main` per wave instructions; Step-6 close-out touched docs/playbook/receipts only (no commit, push, build, or GPU run).
- **Stamps:**
  - `models: opus=hybrid_b_track_a kimi=k3.1_pro_track_b_reverted+k3.2_flash_track_c_abba_audit_fixes_step6 astra=gpt-6.3-astra_high_audit carbon=scout+audit+delta_reaudit`
  - `playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`

## Headline Results

1. **Track A / Track C — Hybrid-B Single-Scale `p256` Integer DPAS + Cancellation-Safe `Q2_K` `mins` + `ActKey` `Quant` Reuse (`B70_MUSE_IQ_STRIP_V2=1` default, Balanced/Speed prefill only):**
   - **Live Card-0 ABBA (`GSQ-RCO-IQ3_XXS` Balanced `P2048`, `0→1→1→0` on `B70_MUSE_IQ_STRIP_V2`):** **`1,179.9275 → 1,362.619 tok/s` (`1.1548×`, `+15.48%` over Wave-2AP; `2.049×` over [Wave-2AO](muse-glimmer-1x-wave2ao.md) `665.10 tok/s`)** at **`12.29 → 12.29 GiB` VRAM (`0 B` extra VRAM at `0.01 GiB` log resolution)**.
   - Runs: `A0 (V2=0) = 1179.975 tok/s` (`disp=1140`, `1735.63 ms`), `B0 (V2=1) = 1364.269 tok/s` (`disp=1232`, `1501.17 ms`), `B1 (V2=1) = 1360.969 tok/s` (`disp=1232`, `1504.81 ms`), `A1 (V2=0) = 1179.880 tok/s` (`disp=1140`, `1735.77 ms`). Receipt `ratio = 1.154833`, `delta_pct = 15.4833`.
   - **`P32_ONLY` control (`Quant` reuse alone, `B70_MUSE_IQ_STRIP_V2=1, B70_MUSE_IQ_STRIP_P32=1`):** `1193.654 tok/s` (`disp=1140`, **`+1.16%`**, receipt `speedup_vs_a_mean = 1.011633`, exact `token_parity_vs_a=True`, `sha12=4a3fcd551a13`). Thus `Quant` reuse accounts for `~1.16%` and single-scale `p256` (`Q3_K` + `Q2_K`) for the remainder of the `+15.48%` end-to-end gain.
   - **Standalone `M=512 warm` (unweighted across tested types):** `Wave-2AP 1.67x → Hybrid-B 2.18x` of `DpasKernel` (**`1.30x` of Wave-2AP**).
2. **Reverted Track B — `MT=32` `0-ULP` Exact Prefill with Split-Barrier SLM `x` Staging (killed dead-end, cleanly reverted before build):**
   - `muse_glimmer_iq_exact_pf.hpp` (Kimi K3.1 Pro) achieved `.ze_info` `0/0/0` spills/priv/tb at `grf_size<128>`, but failed **`35` `IQ4_XS` `memcmp` checks (`checks=1844 failures=35 FAIL`)** and regressed **`0.73x–0.90x`** across `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`Q2_K`/`Q3_K`/`IQ1_S`/`Q2_0` (`MT=32` `acc` = 64 GRFs = half the 128-GRF register file + split-barrier SLM `x` staging loses to `MT=16`/`MT=8` `ExactKernel`).

## Policy, Exactness Contract & Rollbacks

- **Hybrid-B type policy (`muse_glimmer_iq_strip_q8p.hpp`):**
  - **`p256` ONLY on single-scale-per-256-K formats:** `Q3_K` (`Math::chain`, one `d` scale per 256 `K`, chained integer DPAS across the superblock before one FP32 scale flush) and `Q2_K` (`Math::mins`, one extra DPAS over 16× `16h+l` activation sums).
  - **I-quants and `Q2_0` stay `p32`:** applying `p256` with per-32-K `int32` factors (`Math::scaled`) regressed **`0.882x–0.952x` on `IQ2_S`** (`two_scales`, 83 tensors in `GSQ-RCO-IQ3_XXS`), tied `IQ3_S`/`IQ3_XXS` `gate_up`, and **doubled Gaussian-`x` `relL2` (`6.3e-3 → 1.22e-2`)**.
  - **Cancellation-safe `Q2_K` FP32 finish (post-audit `p_alt`):** `p_alt = fma(dot_f, d, prod2) + err2` where `prod2 = ms_f * low` and `err2 = fma(ms_f, low, -prod2)`. This eliminates naive `mins` cancellation error (`8.455e-4` → `0.000e+00` on Astra's directed severe-cancellation fixture) while avoiding the IGC quirk observed with double-`TwoProd` inside `StripQ8pTeamKernel`. Directed fixture after fix: `want 0.014662743 got 0.014662743 relL2 0.000e+00 max_abs 0.00e+00`.
- **Graph integration (`muse_glimmer_graph.hpp`):**
  - `B70_MUSE_IQ_STRIP_V2=1` default (`=0` rollback verified); `B70_MUSE_IQ_STRIP_P32=0` default (`=1` runs the `p32`-only control arm).
  - `q2k_permuted_matrices_` pre-permuted at load; `ActKey` `Quant` reuse across shared-`x` projection groups (`(Q, K, V, gate)` and `(ff_gate, up)`); `invalidate_iq_strip_act()` guarded with **`tp_ == 1`** to prevent parallel tensor-parallel worker races on `iq_strip_act_`.
  - `grf_size<128>`; `0` `getenv` calls in the strip header.
  - Eligibility unchanged from Wave-2AP: `slots_=1, tp_=1, !verify_mode_on(), !gather_, quality_.mode != Lossless, M >= min_m` (default `256`), `--kv f16` untouched.
  - **Honest precision label:** **lossy in `x` activation rounding only** (`int8` activation quantization; weights exact grid codes × unrounded FP32 scales). Never used in Lossless, verify, or multi-slot/TP paths. On this live `GSQ-RCO-IQ3_XXS` Balanced `code`/`math`/`prose` check, all three outputs were bit-identical to `V2=0` (`prefix_agr=1.0`, `jaccard=1.0`).

## Production Binary & `.ze_info --baseline`

- **Atomic dual-install:** `arcane/build/b70_engine` + `/home/steve/.local/bin/b70_engine` (`arcane -> b70_engine` symlink intact). Receipt `postflight_binary_sha_match=True`.
  - New SHA-256: `71d5662680d82716496aa773291056d6a8abb0b7255741c4daf1adba4520889c`
  - Baseline Wave-2AP SHA-256: `7559a84fc5fac453e0ba85242b812fe44acb8dab3e789365d44ac457093a23a4`
- **`.ze_info --baseline`:** `images=69 (+0), kernels=6338 (+4), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]`.
- **`env-check --strict-allowlist`:** `ok: true` (`scanned=88, violations=[], stale_allowlist=[]`).
- **Production Muse strip kernels `13 → 17` (`+4`):** `QuantKernel256`, `UnpackKernel<Q2_K>`, `StripQ8pTeamKernel<Math::chain, 1>`, `StripQ8pTeamKernel<Math::mins, 1>`.

## Standalone Card-0 Verification & Dual Audits

- **`test_iq_strip_v2` (post-audit `p_alt`):** `.ze_info` `images=3, kernels=29, spills=0, private_kernels=0, thread_buffer_kernels=0`.
  - `guards`: `8445/8445 PASS`
  - `exact`: `2742/2742 PASS` (incl. directed `Q2_K` severe-cancellation fixture `want 0.014662743 got 0.014662743 relL2 0.000e+00 max_abs 0.00e+00`)
  - `parity`: `1977/1977 PASS`
  - `bench`: `3378/3378 PASS`
  - **Total: `16,542/16,542 PASS`, `NEW_FAULTS=0`.**
- **Harness self-test:** `arcane/tests/bench_muse_2aq_abba.py` `SELF_TEST checks=225 failures=0`.
- **Standalone `M=512 warm` breakdown vs `DpasKernel` (and `p32`):**
  - `Q2_K` (`p256`, `Math::mins` w/ `p_alt`): `gate_up 1124.6 us` (`3.11x`, `158.1 TOPS`), `down 1404.1 us` (`2.74x`), `qkv_gate 253.5 us` (`3.01x`), `wo 261.0 us` (`2.98x` @ 16 MiB). Range across these `Q2_K` cells is ~`158–170 TOPS`.
  - `Q3_K` (`p256`, `Math::chain`, pre-`p_alt` run unaffected since `chain` branch is unchanged): `gate_up 1131.3 us` (`3.02x` vs `DpasKernel`, `1.370x` vs `p32`, **`199.6 TOPS`**), `down 1220.2 us` (`1.436x` vs `p32`), `qkv_gate 243.6 us` (`1.366x` vs `p32`), `wo 250.9 us` (`1.346x` vs `p32`).
- **Dual read-only audits:**
  - Codex Astra 6.3 (`high`): **`0` P0, `7` P1 folded** — `tp_ != 1` race guard on `iq_strip_act_`, `Q2_K` severe cancellation (`8.455e-4 → 0.000e+00`), 4 `bench_muse_2aq_abba.py` P1s, plus binary rebuilt.
  - Carbon Pro initial: `0` P0, `0` P1 C++, `1` P1 harness. Carbon Pro delta re-audit: **`VERDICT: PASS` (`0` P0 / `0` P1)**.

## Live Card-0 ABBA Details

Raw receipt: `/tmp/muse_2aq/abba_2aq/run_20261228_183419/receipt.json`.
Runner markers: `WAVE_2AQ_TRACK_C_PASS=1`, `ABBA_RC=0`. Receipt top level: `pass=True`, `overall_ok=True`, `TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`, `faults_ok=True`, `postflight_binary_sha_match=True`, `elapsed_s=264.3`.

### 1. `iq_prefill` (`pass=True`, Balanced `GSQ-RCO-IQ3_XXS P2048`, `--kv f16`)

| Arm | `V2` / `P32` env | `P2048` Prefill (`tok/s`) | Prefill `ms` | `iq_strip` dispatches | Greedy `sha12` | VRAM (`GiB`) |
|---|---|---|---|---|---|---|
| `A0` | `V2=0` (`p32`) | `1179.975` | `1735.63` | `1140` | `4a3fcd551a13` | `12.29` |
| `B0` | `V2=1` (`Hybrid-B`) | `1364.269` | `1501.17` | `1232` | `9e2a3636e172` | `12.29` |
| `B1` | `V2=1` (`Hybrid-B`) | `1360.969` | `1504.81` | `1232` | `9e2a3636e172` | `12.29` |
| `A1` | `V2=0` (`p32`) | `1179.880` | `1735.77` | `1140` | `4a3fcd551a13` | `12.29` |
| **ABBA mean** | — | **`1179.9275 → 1362.619`** (`1.1548×`, `+15.48%`) | — | `1140 → 1232` | — | `12.29 → 12.29` (`0 B` extra) |

- `P32_ONLY` arm (`V2=1, P32=1`): `1193.654 tok/s` (`disp=1140`, `+1.16%` over `mean0`, `sha12=4a3fcd551a13`, exact token parity vs A).
- `rb_equal=True` and `b0_eq_b1=True` (`0` differing tokens, SHA equal within each arm; `P2048` prompt SHA `7c4f28acbceae39a4ecde06f24e47a9f87785c2ce29d038d8d5c1f40e0cdfa93`). Cross-arm A↔B SHAs differ because `p256` changes `x` rounding grouping on `Q3_K`/`Q2_K`; Lossless mode never takes this path.

### 2. `B70_PROF=1` (`2461` tokens, `V2=0 → V2=1`)

Prefill throughput `1036.0 → 1163.5 tok/s` (`wall_ms_per_step 414.009 → 356.722`, 5 steps).

| Bucket | `V2=0` ms/step | `V2=1` ms/step | Ratio | Launches/step (`V2=0 → V2=1`) |
|---|---|---|---|---|
| `gate_up` | `202.612` | `172.070` | `1.178x` | `4060 → 4421` |
| `down` | `100.912` | `86.135` | `1.172x` | `1972 → 2120.8` |
| `qkv_gate` | `47.860` | `41.035` | `1.166x` | `1099 → 1124` |
| `wo` | `18.216` | `16.417` | `1.110x` | `453 → 461` |
| **4 GEMMs total** | **`369.600`** | **`315.657`** | **`1.171x` (`-53.94 ms/step`; `2.202x` vs Wave-2AO `694.983 ms/step`)** | — |

### 3. Quality, Lossless Parity, Golden & Rollback

- **`quality` (`GSQ-RCO-IQ3_XXS` Balanced `code`/`math`/`prose`, `v2_0 disp=570 → v2_1 disp=616`):** **ALL 3 `pass=True, diverged=False, prefix_agr=1.0, jaccard=1.0`**, `sha_v2_0 == sha_v2_1` for every prompt:
  - `code`: `4053c38add5b` (`4053c38add5b1b20b616b41ba2dc3db1367f358b48c9a9a6d8a1b5329aa88e27`)
  - `math`: `ac626418e183` (`ac626418e183ecdf44d9cf59ee9693315d4e583374cdce00df367dbc14af9d99`)
  - `prose`: `c3b6122b637a` (`c3b6122b637a25075ba22da11ba093cade7d065d9e727bcf3bac688d87d16756`)
- **`ll_parity`:** `pass=True`, `sha256_exact_match=True` (`long_prose` `9107b79e8909248e8dab8ea9116ffd5a6c6055b8be8b4209e30b201fe21f15e8` on both arms), `active=[0, 0]`, `disp=[0, 0]` (strip stays off in Lossless).
- **`golden`:** `pass=True` — `UD-Q5_K_XL pass=True shas_ok=True df2_sha_ok=True df2_parity=True`; `UD-Q4_K_XL pass=True shas_ok=True df2_sha_ok=True df2_parity=True`.
- **`rollback`:** `pass=True` — `iq_strip_q8p_0` rollback restores exact `a035bd5b990f` (`active=0`, `dispatches=0`), and `iq_strip_v2_0` rollback restores exact `4a3fcd551a13` (`parity_vs_a=True`, `dispatches=1140`).

## Playbook Curation

- Merged into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md): single-scale `p256` chained integer DPAS (`Q3_K` `Math::chain`, `Q2_K` `Math::mins`), cancellation-safe FP32 finish `fma(dot_f, d, prod2) + err2` + directed cancellation fixture, `ActKey` `Quant` reuse with `tp_ == 1` invalidation guard, and cross-referenced the Wave-2AP `Q2_K` exclusion note.
- Merged into [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md): `MT=32` `0-ULP` prefill with split-barrier SLM `x` staging at `grf_size<128>` (64-GRF `acc` register starvation), and `p256` activation quantization on multi-scale/`two_scales` I-quants (`Math::scaled`).
