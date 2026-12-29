# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AR Receipt

- **Date (UTC):** 2026-12-28
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0, `--kv f16` (full 16-bit KV)
- **Base commit (`origin/main`):** `35e50676363f87241516c4a36621ed91aa4c5cbe` ([Wave-2AQ](muse-glimmer-1x-wave2aq.md))
- **Scope:** Four strictly disjoint `muse_tu.o` files: [`arcane/src/models/muse_glimmer_iq_strip_q8p.hpp`](../arcane/src/models/muse_glimmer_iq_strip_q8p.hpp), [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp), [`arcane/tests/test_muse_2ar_iq_strip_v3_gpu.cpp`](../arcane/tests/test_muse_2ar_iq_strip_v3_gpu.cpp), and [`arcane/tests/bench_muse_2ar_abba.py`](../arcane/tests/bench_muse_2ar_abba.py). Zero edits to `arcane/include/**`, `mla_moe_tu.o` (source), `AGENTS.md`, or `b70_engine.cpp`. Uncommitted on `main` per wave instructions; Step-6 close-out touched docs/playbook/receipts only (no commit, push, build, or GPU benchmark).
- **Stamps:**
  - `models: opus=track_a_vnni_chain_all kimi=k3.2_flash_track_b_abba_niah_fixes_step6 astra=gpt-6.3-astra_high_audit carbon=scout+audit+delta_reaudit`
  - `playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`

## Headline Results

- **Transpose-Free Direct-VNNI Strip Packing + Per-256-K Uniform `int8` Weight Requant (`CHAIN_ALL`) on Chained Integer DPAS:** **`B70_MUSE_IQ_STRIP_CHAIN_ALL=1` default** (Balanced/Speed prefill only; Lossless excluded, `0-ULP` `ll_parity`/`golden`).
- **Live Card-0 ABBA (`GSQ-RCO-IQ3_XXS` Balanced `P2048`, `0→1→1→0` on `B70_MUSE_IQ_STRIP_CHAIN_ALL`):** **`1,393.5005 → 1,969.113 tok/s` (`1.413069×`, `+41.3069%` ≈ `+41.3%` over Wave-2AQ Hybrid-B)** at **`12.29 → 12.29 GiB` VRAM (`delta_bytes = 0` at `0.01 GiB` log resolution)** and **identical `1232` strip dispatches in every arm**.
  - Versus Wave-2AP `V2=0` reference (`1,195.556 tok/s`): **`1.6470×`**; versus the `Q8P=0` non-strip baseline (`665.098 tok/s` Wave-2AO/2AP reference): **`2.9606×`**.
- **Standalone Card-0:** `test_iq_strip_v3` **`29` kernels, `0/0/0` spills/private/thread-buffers**, **`23,010/23,010` checks PASS** (`guards 12,103` + `exact 3,293` + `parity 2,574` + `bench 5,040`), **`NEW_FAULTS=0`**.
  - `M=512 warm` unweighted mean: **`Hybrid-B 2.14x → chain_all 2.97x` of `DpasKernel`**, **`1.39x` vs Hybrid-B** (`M=512 cold`: `2.11x → 2.93x`, `1.38x` vs Hybrid-B).
  - `M=512 warm gate_up` examples: `IQ2_S` (`two_scales`) **`1984.3 → 953.1 us`** (`1.46x → 3.04x` of `DpasKernel`, **`201.2 TOPS`** GEMM); `IQ3_XXS` **`1390.7 → 992.5 us`** (`2.14x → 3.00x`, **`200.9 TOPS`**); `IQ4_XS` **`1527.5 → 1089.7 us`** (`2.38x → 3.34x`, **`195.3 TOPS`**).

## Mechanism, Exactness Contract & Rollbacks

1. **Transpose-Free Direct-VNNI Strip Packing (`[pad64(n)/16][K/32][512 B]`):**
   - Strip codes are written directly into the DPAS VNNI block order: outer `pad64(n)/16` row bands of 16 rows, then `K/32` blocks, each a contiguous `512 B` (`kCodeBlock`) block laid out as `[8][16 rows][4 K]` for DPAS (`code_at(K, band, block) = (band * (K/32) + block) * 512`).
   - Eliminates `transpose16`, the intermediate `out[512 hw]` buffer, `lsc_store_2d`, and `lsc_load_2d<Transposed=true>`. The strip bytes are **`0-ULP` bit-identical** to the previous transpose sequence — independently verified across **all 512 VNNI byte positions per block** and **2,146,304 (`2.14M`) band bounds cases** with zero violations. Padded/tail bands and codes are explicitly zero-filled.
2. **Per-256-K Uniform `int8` Weight Requant (`CHAIN_ALL`) onto `Math::chain`:**
   - Instead of raw `Math::scaled` (per-32-K `int32` weight factors on unrequantized I-quant weights, which Wave-2AQ proved regressed), `CHAIN_ALL` requantizes dequantized strip weights to **one uniform `int8` scale (`unit`) per 256-K superblock**. Multi-scale / `two_scales` I-quants (`IQ1_*`, `IQ2_*`, `IQ3_*`, `IQ4_XS`) and `Q2_0` then share the single `QuantKernel256` activation buffer and route onto the existing `StripQ8pTeamKernel<Math::chain, 1>` integer DPAS chain — **`0` new GEMM kernels** (`kernels=6338 (+0)`), and all matrices of a shared-`x` projection group share one rounded `x`.
   - **Anti-wraparound & exactness details:** `kTopCode = 126.5f` so `126.5 * (1 + 2^-11) = 126.56` stays ≤ `126.5625` in FP16 and rounds to at most `127` (never wrapping to `128`); FP32 `unit`/`step` rounded to 22-bit mantissa via `(sbits + 2u) & ~3u` (bypassing non-finite lanes, skipping `-0.0` via `step += 0.0f`) so GEMM bias multiplication is exact (verified across **4,475,763 (`4.47M`) scale combinations** with zero bias-rounding violations); **exact `inv = 1` / `step = 1` bypass** for single-`d` formats when integer products already fit (`safe_span <= 127.0f`).
   - **Non-finite hardening (post-audit):** `F16 d{};` zero-initialized for `Q2_0`; `safe_span` substitutes `1.0f` for zero/non-finite span **before** division; `raw_s` is zero-masked (`raw_s.merge(0.0f, inv == 0.0f)`) **before** multiplication so `Q2_0` never computes `Inf * 0`; invalid units/steps are canonicalized to canonical qNaN **`0x7fc00000u`** before bias-removal FMA (no `Inf - Inf`).
3. **Precision / Eligibility Contract (Honest Label):**
   - **Lossy in both `x` activation rounding and weight requantization** (for I-quants and `Q2_0`, weights are now rounded to `int8` per 256 K; `Q3_K`/`Q2_K` were already `p256` in Wave-2AQ). Gaussian-`x` `parity` `relL2` is `~1.2e-2–1.4e-2` for `chain_all` vs `~6.3e-3` for Hybrid-B (`DpasKernel` FP16 reference `~2.08e-4`); single-scale `Q2_K`/`Q3_K` `exact` fixtures stay near `~2e-8` on least-squares fixtures, while requantized I-quants carry expected `int8` weight-quant error.
   - **Balanced/Speed prefill only:** `iq_strip_chain_all_ = iq_strip_v2_ && !iq_strip_p32_ && env_flag("B70_MUSE_IQ_STRIP_CHAIN_ALL", true)` with graph-level eligibility `slots_=1, tp_=1, !verify_mode_on(), !gather_, quality_.mode != Lossless, M >= min_m` (default `256`). **Lossless and verify rows are excluded (`0-ULP` Lossless preserved)**; `--kv f16` untouched; `0` `getenv` calls in the strip header.
4. **Defaults & Verified Rollback / Precedence Ladder:**
   - `B70_MUSE_IQ_STRIP_CHAIN_ALL=1` **default**; **`CHAIN_ALL=0` → Wave-2AQ** Hybrid-B (`rb_equal` / `parity_vs_a=True`, `sha12=9e2a3636e172`).
   - **`V2=0` → Wave-2AP** `p32` (`chain_all` forced off even with `CHAIN_ALL=1`, `sha12=4a3fcd551a13`).
   - **`P32=1` → reuse-only `p32`** path (`P32=1` + `CHAIN_ALL=1` precedence verified: `chain_all=0` banner, `p32` parity).
   - **`Q8P=0` → strip off** entirely (production FP16 `DpasKernel` path, `active=0`, `dispatches=0`).

## Production Binary & `.ze_info --baseline`

- **Dual-installed:** `arcane/build/b70_engine` + `/home/steve/.local/bin/b70_engine` (`arcane -> b70_engine` symlink intact; re-verified SHA-256 on disk in Step-6 close-out). Receipt `postflight_binary_sha_match=True`.
  - Wave-2AR SHA-256: `bec0757cc69eb3290024ad5c814cf09e4a021995e72d92650398f3fa9d37609d`
  - Wave-2AQ baseline SHA-256: `71d5662680d82716496aa773291056d6a8abb0b7255741c4daf1adba4520889c`
- **`.ze_info --baseline` vs Wave-2AQ:** `images=69 (+0), kernels=6338 (+0), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]`.
  - Production image/kernel/spill totals independently re-verified on `arcane/build/b70_engine` in close-out via `arcane/tests/arcane_zeinfo.py` (`images=69, kernels=6338, spills=19, private_kernels=17, thread_buffer_kernels=42`). **`0` new GEMM kernels.**
- **Build scope (`/tmp/muse_2ar/build_2ar.log`):** strictly `muse_tu.o` recompiled among `b70_engine` translation units (all other `b70_engine` TUs logged `Reusing cached ...`; `build.sh` also linked its standard standalone `arcane_ltx25` / `arcane_minimax_h3` targets).

## Standalone Card-0 Verification, Harness Fix & Dual Audits

- **`test_iq_strip_v3`** (`arcane/tests/test_muse_2ar_iq_strip_v3_gpu.cpp`, binary `/tmp/muse_2ar/test_iq_strip_v3`, SHA-256 `52701bcb19927d9c86baaa5e7f40b01f98cf81ab873d208610afe5ece26d80cd`):
  - `.ze_info` (`arcane_zeinfo.py` re-run in close-out): `images=3, kernels=29, spills=0, private_kernels=0, thread_buffer_kernels=0`.
  - Logs (`v3_post_{guards,exact,parity,bench}.log` on disk):
    - `guards`: `12103 checks, 0 failures` → **`12,103/12,103 PASS`**
    - `exact`: `3293 checks, 0 failures` → **`3,293/3,293 PASS`**
    - `parity`: `2574 checks, 0 failures` → **`2,574/2,574 PASS`**
    - `bench`: `5040 checks, 0 failures` → **`5,040/5,040 PASS`**
    - **Total: `12,103 + 3,293 + 2,574 + 5,040 = 23,010/23,010 PASS`, `NEW_FAULTS=0`.**
- **Harness fixes & self-test (`arcane/tests/bench_muse_2ar_abba.py`):**
  - Fixed `gen_n == 1` decode gate: `ms_ok = (dec_line["ms"] >= 0) if gen_n == 1 else (dec_line["ms"] > 0)` — token #1 is generated during prefill, so `DECODE ms` is legitimately `0.0` (`0.0 >= 0` passes).
  - NIAH early-EOS handling: `allow_early_eos_jobs={"niah"}` accepts natural EOS once the needle is produced before `gen=64`, while still rejecting empty outputs and non-EOS short truncation (guarded by self-test cases).
  - Self-test re-run in close-out: **`SELF_TEST checks=237 failures=0`**.
- **Audits (all findings folded):**
  - **Carbon Pro initial audit:** **`0` P0 / `0` P1 on production headers**; caught the NIAH early-EOS allowlist requirement and the `kFill` sentinel collision.
  - **Codex Astra 6.3 (`high`) audit:** **`0` P0**; independently verified all **512** VNNI byte positions, **2,146,304** band bounds cases, and **4,475,763** scale combinations. Caught:
    - **P1 (production header):** non-finite arithmetic exposed pre-division/pre-multiplication (division before zero-span masking, `Q2_0` `Inf * 0`, `Inf - Inf` in bias removal) and non-canonical invalid units → fixed via `safe_span`/`raw_s` operand substitution before div/mul, `F16 d{};`, qNaN `0x7fc00000u` canonicalization, and `(sbits+2u)&~3u` non-finite skip.
    - **P1s (test/harness):** `0x47474747` (`kFill = 51015.27734375f`) float-collision sentinel trap in `test_muse_2ar_iq_strip_v3_gpu.cpp` (caused 3 false `IQ4_XS` exact flags at outputs legitimately equal to `0x47474747`; fixed with `kFillByte = 0x7e`), FP16 subnormal `Q2_0` test coverage, and 3 Python harness P1s — all folded.
  - **Carbon Pro delta re-audit:** **`VERDICT: PASS (0 P0 / 0 P1)`**.

## Live Card-0 ABBA Details

Raw receipt: `/tmp/muse_2ar/abba_2ar_clean/run_20261228_193648/receipt.json`; run log: `/tmp/muse_2ar/abba_2ar_clean_run.log`.
Runner marker: **`WAVE_2AR_TRACK_B_PASS=1`**. Receipt top level: `pass=True`, `overall_ok=True`, `TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`, `faults_ok=True`, `postflight_binary_sha_match=True`, `elapsed_s=305.4`. All 5 requested sections (`iq_prefill`, `quality`, `ll_parity`, `golden`, `rollback`) `pass=True`.

### 1. `iq_prefill` (`pass=True`, Balanced `GSQ-RCO-IQ3_XXS P2048`, `--kv f16`)

| Arm | `CHAIN_ALL` | `P2048` Prefill (`tok/s`) | Prefill `ms` | Decode `tok/s` | `iq_strip` dispatches | Greedy `sha12` | VRAM (`GiB`) |
|---|---|---|---|---|---|---|---|
| `A0` | `0` (Wave-2AQ) | `1393.216` | `1469.98` | `32.469` | `1232` | `9e2a3636e172` | `12.29` |
| `B0` | `1` (`CHAIN_ALL`) | `1974.509` | `1037.22` | `32.466` | `1232` | `a035bd5b990f` | `12.29` |
| `B1` | `1` (`CHAIN_ALL`) | `1963.717` | `1042.92` | `32.435` | `1232` | `a035bd5b990f` | `12.29` |
| `A1` | `0` (Wave-2AQ) | `1393.785` | `1469.38` | `32.429` | `1232` | `9e2a3636e172` | `12.29` |
| **ABBA mean** | — | **`1393.5005 → 1969.113`** (`1.413069×`, `+41.3069%`) | — | — | `1232 → 1232` | — | `12.29 → 12.29` (`0 B` delta) |

- `speed_gate_mean_b_gt_a=True`, `dispatches_positive_ok=True`, `rb_equal=True` (`A0 == A1`, `0` differing tokens, SHA equal), `b_rep_ok=True` (`B0 == B1`). `P2048` prompt SHA-256 `7c4f28acbceae39a4ecde06f24e47a9f87785c2ce29d038d8d5c1f40e0cdfa93`. B-arm greedy `sha12 = a035bd5b990f` also matches the `Q8P=0` FP16 `DpasKernel` greedy output on this `P2048, gen=16` job (Lossless never uses the strip path regardless).
- **`V2=0` reference arm (`Wave-2AP`):** `1195.556 tok/s` (`1713.01 ms`, `disp=1140`, `sha12=4a3fcd551a13`, `gate_ok=True`).

### 2. `B70_PROF=1` (`2461` tokens, `CHAIN_ALL=0 → CHAIN_ALL=1`)

Prefill `2075.48 → 1555.03 ms` (**`1185.7 → 1582.6 tok/s`**, `1.3347×`); `wall_ms_per_step` `350.063 → 249.192` (5 steps).

| Bucket | `CHAIN_ALL=0` ms/step | `CHAIN_ALL=1` ms/step | Effective GB/s (`0 → 1`) | Launches/step (`0 → 1`) |
|---|---|---|---|---|
| `gate_up` | `168.154` | `108.934` | `28.7 → 44.2` | `4421.0 → 4264.0` |
| `down` | `84.597` | `57.853` | `31.7 → 46.3` | `2120.8 → 2055.2` |
| `qkv_gate` | `40.104` | `27.717` | `27.7 → 40.1` | `1124.0 → 970.0` |
| `wo` | `16.055` | `12.090` | `37.0 → 49.2` | `461.0 → 461.0` |
| **4 GEMMs total** | **`308.910`** | **`206.594`** | **`1.495×` (`-102.316 ms/step`)** | — |

### 3. Quality, NIAH, Lossless Parity, Golden & Rollback

- **`quality` (`GSQ-RCO-IQ3_XXS` Balanced `code`/`math`/`prose`, `disp=616` in both arms):** **ALL 3 `pass=True, sha256_equal=True, diverged=False, prefix_agr=1.0, jaccard=1.0`** — `CHAIN_ALL=0` and `CHAIN_ALL=1` produce byte-identical 128-token greedy outputs:
  - `code`: `4053c38add5b` (`4053c38add5b1b20b616b41ba2dc3db1367f358b48c9a9a6d8a1b5329aa88e27`)
  - `math`: `ac626418e183` (`ac626418e183ecdf44d9cf59ee9693315d4e583374cdce00df367dbc14af9d99`)
  - `prose`: `c3b6122b637a` (`c3b6122b637a25075ba22da11ba093cade7d065d9e727bcf3bac688d87d16756`)
- **`NIAH` (`prompt_tokens=1790`, needle `ARCANE-KEY-7391-DELTA`):** `pass=True` on both arms (`niah_pass_chain_all_0=True`, `niah_pass_chain_all_1=True`), identical answer text SHA-256 `dab04a25f451bbff5a4e6de17b08a9650373820aac13dd6f7db8dde2afe47294` and generation SHA-256 `0a1579484a97c72ad8238adc3d5662c5fd960f08e2c5e2aaf5d56b9afad10e7d` (prompt SHA-256 `9d25ea8483cf15a6b03649ae2f61d544b86b9e9eab6290582d5a6f063c7026f6`).
- **`ll_parity` (Lossless):** `pass=True, sha256_exact_match=True`, `active=[0, 0]`, `disp=[0, 0]` (strip stays off; `long_prose` SHA-256 `9107b79e8909248e8dab8ea9116ffd5a6c6055b8be8b4209e30b201fe21f15e8` on both arms) — `0-ULP` Lossless preserved.
- **`golden` (Lossless):** `pass=True` — `UD-Q5_K_XL pass=True shas_ok=True df2_sha_ok=True df2_parity=True`; `UD-Q4_K_XL pass=True shas_ok=True df2_sha_ok=True df2_parity=True`.
- **`rollback` (`pass=True`, `total_new_gpu_faults=0`):**
  - `iq_strip_q8p_0_rollback`: `pass=True` (`Q8P=0`, strip off) → `663.666 tok/s`, `disp=0`, `sha12=a035bd5b990f` (`parity_vs_q8p0_ref=True`).
  - `iq_strip_v2_0_rollback`: `pass=True` (`V2=0` → Wave-2AP `p32`) → `1184.233 tok/s`, `disp=1140`, `sha12=4a3fcd551a13` (`parity_vs_v2_0_ref=True`).
  - `chain_all_0_rollback`: `pass=True` (`CHAIN_ALL=0` → Wave-2AQ) → `1380.668 tok/s`, `disp=1232`, `sha12=9e2a3636e172` (`parity_vs_a=True`).
  - `iq_strip_v2_0_chain_all_1_precedence`: `pass=True` (`V2=0, CHAIN_ALL=1` → Wave-2AP `p32` wins, banner `chain_all=0`) → `1184.815 tok/s`, `disp=1140`, `parity_vs_p32=True`.
  - `iq_strip_p32_1_chain_all_1_precedence`: `pass=True` (`P32=1, CHAIN_ALL=1` → reuse-only `p32` wins, banner `chain_all=0`) → `1191.73 tok/s`, `disp=1140`, `parity_vs_p32=True`.

## Playbook Curation

- Curated into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md) under Compute / Cache-Bound Prefill: Transpose-Free Direct-VNNI Strip Packing (`[pad64(n)/16][K/32][512 B]`) and Per-256-K Uniform `int8` Weight Requant (`CHAIN_ALL`) onto Chained Integer DPAS, plus cross-reference updates on the Wave-2AQ `Single-Scale p256` entry (raw `Math::scaled` remains invalid, while `CHAIN_ALL` supersedes the `p32` fallback for multi-scale I-quants).
- Refined [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md) `p256` Activation Quantization on Multi-Scale / `two_scales` I-Quants (`Math::scaled`): raw `Math::scaled` still fails; its Re-open condition (uniform per-256-K weight requant onto `Math::chain`) is now met by `CHAIN_ALL` for Balanced/Speed prefill only (with `0x47474747` sentinel-collision test note).
