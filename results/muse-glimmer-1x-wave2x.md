# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2X Receipt

models: opus=m32-split-qkv-wo-head kimi=k3.1-pro(gqa16-q8-slm)+k3.2-flash(runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** Track A `M=17..32` Single-Fold Split-K INT8 Projections (`B70_MUSE_KQ_M32_SPLIT=1` default / `=0` rollback to Wave-2W `WM=2`, Speed/Balanced only, Lossless excluded) + Track B Cooperative `Q8_0 -> FP16` SLM GQA16 Decode `EsimdGqa16SplitKQ8Slm` (`B70_MUSE_GQA16_Q8_SLM=1` default / `=0` rollback to Wave-2U V2) + Folded Carbon Pro & Codex Astra 6.3 `high` Audits. **Neither new path is bit-identical to its `=0` baseline in Speed mode** (FP32 sum-order change on Q5_K/Q6_K `MT=4`; FP16 dequant arithmetic on Track B); **Lossless target verification is unchanged (`plain_ll` `5/5` golden SHAs)**.
- **Base HEAD:** `11caa64e509d` (`11caa64e509d2c7e5ef02a199d4d535da36f434b`, Wave-2W commit, above DeepSeek Wave-34 `da63d822bc6f` and Wave-33 `268bf5906c`) on `main`. `mla_moe_tu.o` was rebased from upstream Wave-33/34 and rebuilt cleanly with **zero** edits from us. All Wave-2X source work left **uncommitted** in the working tree (no `git commit` / `git push`).
- **Final binary:** sha256 `7c74116d584232a4f1aa2efd89c6f1129a9634c49ca71dba9b6f60a51d3e4ff7` (`266,396,896` bytes, `255M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical). Baseline Wave-2W binary sha256 `b235e0b33a3b583c854addc0942ea0dbf55040b1849866cbcde90fe28c881beb`. Build (`/tmp/w2x_build.log`): `Built unified Arcane (/tmp/b70-engine-build/b70_engine) successfully`.
- **Scope:** strictly **6 code/test files** (4 modified `muse_tu.o` headers: `arcane/src/models/muse_glimmer_kq_int8.hpp`, `muse_glimmer_q8p_int8.hpp`, `muse_glimmer_graph.hpp`, `muse_glimmer_gqa16_decode.hpp` — tracked `git diff --stat` `4 files changed, 554 insertions(+), 72 deletions(-)` — plus 2 new untracked standalone tests `arcane/tests/test_muse_2x_m32_split_gpu.cpp` and `arcane/tests/test_muse_2x_gqa16_q8_slm_gpu.cpp`) + **3 receipt/doc files** (`results/muse-glimmer-1x-wave2x.{json,md}` and `CURRENT.md`). `0 B` extra default global VRAM and **0 new spills** (`19 (+0)`).
- **Structured receipt:** [muse-glimmer-1x-wave2x.json](muse-glimmer-1x-wave2x.json) (prior wave: [muse-glimmer-1x-wave2w.md](muse-glimmer-1x-wave2w.md) / [muse-glimmer-1x-wave2w.json](muse-glimmer-1x-wave2w.json)).

## Track A — `M=17..32` Single-Fold Split-K INT8 Projections (`B70_MUSE_KQ_M32_SPLIT=1` Default, Opus 5.6)

- **Design (`muse_glimmer_kq_int8.hpp`, `muse_glimmer_q8p_int8.hpp`, `muse_glimmer_graph.hpp`):**
  - **`MT=4, WM=1` `SplitKernel`:** for `17 <= M <= 32` (`m32_split(M)`), one thread holds all rows on **one load and fold of the weights**, instead of Wave-2W's `WM=2` two halves of 16 rows that load and fold every weight tile twice. Covers `qkv_gate`, `wo`, non-fused `down` and `head`. `Q5_K` streams past L2 via `past_l2_m32` where `B70_MUSE_KQ_STREAM_L2_*` enables it; `Q6_K` keeps its uneven `kUnevenKs` split (`split_ks<Q>(K) != 4`, e.g. `down` and `qkv_gate`, not `wo`).
  - **FP32 sum-order difference on Q5_K/Q6_K:** without `MT=2`'s spare registers for per-256-K sums beside a fold, `MT=4` scales every `32 K` on its own via `mac_p32` (`SplitKernel` and `MixedSplitKernel` non-`Q8_0_P` `MT=4`), so Q5_K/Q6_K `MT=4` bits differ from `MT=2` (`relL2` well below `1e-4` in standalone tests; see below). Within one `MT` and `WK` the bits do not depend on `M`.
  - **`HeadArgmaxSplitKernel<Q, 1, WN, L1C, 4>`:** `MT=4` partial sums match `submit_head()`'s `MT=4` sums exactly so the fallback from partial picks to full logits behind `kHeadUnresolved` stays consistent; partial stores are guarded by `rows` so nothing writes past `H`.
  - **`Q8SplitKernel` gating (`q8p_int8.hpp`):** `MT=4` allowed without `P32` (`static_assert(MT == 2 || (MT == 4 && WM == 1))`), keeps per-256-K block sums (`close_block<MT>`), and is selected **only** for `m32 && WK >= 2 && kq::wide_norm(width, a.K)`. Cold-DRAM ABBA showed `WK=1` (`qkv_ks1`/`wo_ahead`) regressed **20–27%** and `!wide_norm` `WK=2/4` regressed **1–6%** on `Q8+Q6`, so those stay on `WM=2`.
  - **Mixed-type `qkv_gate` (`MixedSplitKernel<A,B,WKA,WKB,4>` + `mixed_rows()`):** fused 3+1 `Q/K/V` + attention-gate launch widened from `M<=16` to `M<=32` (`mixed_rows()` returns `kSplitRows` when `m32_split_env()` else `16`); SLM bounded at `<=24 KiB` (`static_assert`). Graph `kq_qkv_mixed` sets the **non-reusable `kq_tag` sentinel** `a.kq_tag.set(s.use, nullptr, 0, 0)` before `try_mixed_int8` and restores both `a.kq_tag` and `s.use.int8` only on a clean refusal.
- **Switch & rollback:** `B70_MUSE_KQ_M32_SPLIT=1` **default** (`m32_split_env()`), `=0` restores Wave-2W `WM=2` launch paths and `mixed_rows()=16`. Startup stderr prints `m32_split=%d` on the KQ XMX line.
- **Lossless & scope:** Speed/Balanced INT8 only — `int8_.enabled(quality_.mode)` excludes Lossless, and no exact kernel reads `m32_split`. `0 B` extra default global VRAM.

### Standalone Cold-DRAM ABBA vs `split=0` (`/tmp/w2x_m32_bench_final.log`, `GPU_MUSE_2X_M32 PASS checks=56 failures=0`)

`split=0` vs `split=1` medians (µs) and speedup `x` (`split0/split1`):

| Shape | `M=24` `0 → 1` µs | `M=24` speedup | `M=32` `0 → 1` µs | `M=32` speedup |
|---|---:|---:|---:|---:|
| `qkv_gate Q5_K` | `146.2 → 122.4` (`272.4 → 325.4 GB/s`) | **`1.195x`** | `135.4 → 117.2` (`294.1 → 339.8 GB/s`) | **`1.155x`** |
| `qkv_gate Q6_K` | `137.0 → 105.5` (`346.9 → 450.3 GB/s`) | **`1.298x`** | `139.4 → 107.4` (`341.0 → 442.3 GB/s`) | **`1.297x`** |
| `qkv_gate Q8_0_P` (`wide_norm`) | `151.3 → 141.3` (`406.9 → 435.6 GB/s`) | **`1.070x`** | `150.4 → 143.3` (`409.2 → 429.6 GB/s`) | **`1.050x`** |
| `qkv_gate Q6_K+Q5_K` (fused pair) | `140.5 → 97.8` (`312.5 → 449.1 GB/s`) | **`1.437x`** | `147.8 → 100.3` (`297.1 → 437.9 GB/s`) | **`1.474x`** |
| `qkv_gate Q8_0_P+Q6_K` (`split=1` arm) | `135.1 → 134.6` (fused arm `135.9`, `0.994x`) | `1.004x` | `137.2 → 139.5` (fused arm `138.2`, `0.993x`) | `0.983x` |
| `qkv_gate Q8_0_P+Q5_K` (`split=1` arm) | `129.6 → 126.7` (fused arm `130.0`, `0.997x`) | `1.023x` | `132.2 → 129.9` (fused arm `132.4`, `0.998x`) | `1.018x` |
| `wo Q5_K` | `55.1 → 39.5` (`340.2 → 474.2 GB/s`) | **`1.394x`** | `57.2 → 40.7` (`328.0 → 460.0 GB/s`) | **`1.403x`** |
| `wo Q6_K` | `60.6 → 53.5` | **`1.132x`** | `63.4 → 54.8` | **`1.156x`** |
| `wo Q8_0_P` (stays `WM=2` unless `wide_norm`) | `68.6 → 68.6` | `1.001x` | `69.8 → 69.6` | `1.003x` |
| `head Q5_K` | `1997.6 → 1770.1` | **`1.129x`** | `2093.7 → 1819.6` | **`1.151x`** |
| `head Q6_K` | `2295.1 → 2347.7` | `0.978x` | `2380.8 → 2404.1` | `0.990x` |
| `HeadArgmax Q5_K` | `2274.2 → 1829.6` | **`1.243x`** | `2412.3 → 1869.9` | **`1.290x`** |
| `HeadArgmax Q6_K` | `2401.1 → 2326.1` | `1.032x` | `2492.4 → 2381.6` | `1.047x` |

`Q8_0_P+Q6_K` and `Q8_0_P+Q5_K` have no entry in `mixed_ks()`, so production runs them as separate launches (`split=1`); the `fused` third arm was benchmark-only and roughly neutral (`0.993x–0.998x` at `M=32`).

### Standalone Strict Verification, Spills & Syntax

- **Track A standalone verify:** **`GPU_MUSE_2X_M32 PASS checks=1058 failures=0`** run with both **`B70_MUSE_KQ_M32_SPLIT=1`** and **`=0`**, with **`0/0/0` spills/private/thread-buffer on 24 kernels** (post-fold verified gate supplied by the lane runner; this supersedes the pre-fold 12:42 `/tmp/w2x_m32_v1.log` which had 2 `M=33` wiring failures before the `M<=32` boundary was fixed — production `M=33` stays on the existing team path).
- **Syntax checks:** `muse_tu.cpp` G31 syntax (`/tmp/w2x_syn_g31_2.log`), `muse_tu.cpp` LPG syntax (`/tmp/w2x_syn_lpg_2.log`, warnings only) and test LPG syntax (`/tmp/w2x_syn_t_lpg.log`) all passed — **`SYN_G31_OK`**, **`SYN_LPG_OK`**, **`SYN_TEST_LPG_OK`**.

## Track B — Cooperative `Q8_0 -> FP16` SLM GQA16 Decode (`B70_MUSE_GQA16_Q8_SLM=1` Default, Kimi K3.1 Pro)

- **Kernel (`muse_glimmer_gqa16_decode.hpp`):** `EsimdGqa16SplitKQ8Slm<H_WG=16, GRF=128, AHEAD=1, WIDE>`.
  - **Cooperative SLM dequant:** local range `{1,1,16}` (`16` threads for the `16` query heads of one `KV` head). Threads `tid=0..7` dequantize `V` once into VNNI FP16 layout (`64 B` `slm_block_store`), threads `tid=8..15` dequantize `K` once into VNNI layout (`slm_scatter<uint64_t, 8>`), published by **one work-group barrier per tile** with double-buffered staging of the next tile. `Q` (converted to FP16 once) and accumulators stay in registers; unlike `S8 V2` there is **no Q, P, or V quantization**.
  - **SLM footprint:** **`16.125 KiB`** total (`2` buffers × `8,256 B` = `2 × (8 KiB K/V + 64 B flags)` = `16,512 B`).
  - **Poison / exceptional-scale path (folded audits):** per-key **2-bit pre-shifted poison flags** `(b0 | (b1 << 1)) << (pair*2)` reduced with `std::plus<>` (8 disjoint fields sum to at most `0xffff`, no carry collision — replacing v3's `es::reduce(..., std::bit_or<>{})` silent UB in ESIMD `math.hpp:1606-1616` and avoiding v4's `tb=2` thread-buffer spill); scale flagged bad when `(sbits & 0x7fff) >= 0x6000` (`|sc| >= 512`, `Inf` or `NaN`); bad keys sanitized with **`y = hf(0.0f)`** so `dpas` never contaminates blind rows, plus **zero-extra-GRF per-bad-key K/V fixup** loops restricted to visible rows.
  - **Zero-mass NaN propagation (Astra P1.2):** for `splits > 1`, rows with `sum == 0` are checked for `NaN` in `acc` and marked `bad_sum` (`top=+Inf`, `sum=1`, `acc=qNaN`), matching `GqaSplitKMergeKernel`'s NaN contract so a visible `K=-Inf` + `V=NaN` partition is not dropped by `sum > 0` merge filters.
- **Switch, rollback & dispatch guards:**
  - `B70_MUSE_GQA16_Q8_SLM=1` **default** (`gqa16_q8_slm_enabled()`), `=0` selects Wave-2U `EsimdGqa16SplitKQ8S8V2`; `B70_MUSE_GQA16_Q8_S8_V2=0` overrides SLM and selects Wave-2P `EsimdGqa16SplitKQ8S8`.
  - Dispatch gated by **`if (v2 && slm && a.n_kv_heads == 2)`** inside **`if constexpr (H_WG == 16 && GRF == 128 && AHEAD == 1)`** (Astra P2.1 / Carbon P2.1). Internal `submit_gqa16_xmx_q8_s8` keeps `slm=false` default while the public launcher passes `gqa16_q8_slm_enabled()`.

### Standalone Cold-DRAM ABBA vs Wave-2U V2 (`/tmp/w2x_gqa_bench7.log`)

Protocol: cold-DRAM ABBA, `128 MiB` flush, `M=16 H=32 KV=2 splits=31 layers=13`:

| `pos` | `V2` µs (`min`) | `SLM` µs (`min`) | Speedup | `SLM GB/s` |
|---|---:|---:|---:|---:|
| `16384` | `134.44` (`129.51`) | `103.49` (`103.00`) | **`1.299x`** | `86.2` |
| `32768` | `234.53` (`220.77`) | `183.98` (`181.64`) | **`1.275x`** | `96.9` |
| `65536` | `443.09` (`434.78`) | `345.07` (`336.87`) | **`1.284x`** | `103.3` |

Bench gate line: `GPU_MUSE_2X_GQA_SLM PASS checks=3 failures=0`. Note `103.3 GB/s` at `pos=65536` is only **17%** of B70 peak DRAM bandwidth — carried into Wave-2Y Rank #1 below.

### Standalone Verification & Spills (`/tmp/w2x_gqa_verify7.log`, `/tmp/w2x_gqa_verify7_rb.log`, `/tmp/w2x_gqa_ze7.txt`)

- **Post-fold verification:** **`GPU_MUSE_2X_GQA_SLM PASS checks=431 failures=0`** under **both** `B70_MUSE_GQA16_Q8_SLM=1` and `=0` (the two verify logs are byte-identical). This is **accuracy/parity verification against an FP32 dequantized-KV reference**, not cross-kernel `0-ULP`: SLM outputs are checked at `relL2 <= 2e-3` (observed max `SLM_rel` across the `154` `VERIFY` lines = **`2.4617e-4`**), V2 controls at `relL2 <= 5e-3`, and blind/unmasked rows separately. There are **`30`** explicit `SKIPPED ... s=4 (insufficient tiles)` lines for small geometries, not silent skips.
- **Coverage (post-upgrade):** causal / tree / `WIDE` masks, SWA windows, blind-row preservation, public dispatch parity in both `=1` and `=0` environments (narrow and wide `M=16`/`32`), independent **K-only** and **V-only** `NaN`/`Inf` poisoning (single block 2 of 4), exact **`±512`** and **`511.75`** scales, and **`K=-Inf` + `V=NaN`** zero-mass merge at `splits=4`; matrix covers `M=1, 4, 8, 16, 17, 24, 32` including `pos=0`. Explicit `B70_XE_LPG` / `B70_SHARED_HOST_ONLY` guard prints `GPU_MUSE_2X_GQA_SLM SKIPPED (...)`.
- **Test binary zeinfo:** sha256 `4329169f946db7e37fb754569ce5ee62c96bba024275eadb03536b15d5cb0363`, `images=6`, `kernels=695`, **`0/0/0` spills/private/thread-buffer**.

## Live Card-0 ABBA & Regression (`/tmp/w2x_live.log`, `/tmp/wave2x_live.json`)

- **Verdict:** **`WAVE2X_LIVE_ALL_PASS`** (`all_pass=true`, `failures=[]`, `sections=['m32_split_abba', 'gqa16_slm_abba', 'regression', 'safety']`, `effort=low`, `card=0`). Terminal lines: `TOTAL_NEW_GPU_FAULTS=0`, `WAVE2X_LIVE_ALL_PASS`.
- **Hygiene across all 18 cases:** `error` non-null on **`0`** cases, case `sha_mismatches` empty on **`18/18`**, `new_gpu_faults` sum **`0`**, `TOTAL_NEW_GPU_FAULTS=0`. Runner `load_s` range **`7.22–8.33 s`** (`plain_ll` `7.22 s`).

### Track A Live `m32_split_abba` (`B70_MUSE_KQ_M32_SPLIT` ABBA `0 → 1 → 1 → 0`)

- **Protocol:** `ctx=8192`, `kv=f16`, `mode=speed`, `draft=True`, `B70_MUSE_WIDE_TREE=1`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, 2 runs per arm. Output SHA comparison vs `m32_0` is informational in Speed mode (`sha_note`: *"Speed-mode SHA agreement vs KQ_M32_SPLIT=0 is reported; not a failure gate."*).
- **Bit-exactness:** `m32_1` SHAs **differ** from `m32_0` on all 3 groups (`all_m32_1_match_m32_0_sha=false`) because Q5_K/Q6_K `MT=4` changes FP32 accumulation order. **Within each arm every job's SHA is bit-identical across its two ABBA repeats** (`m320 == m320_b` and `m321 == m321_b` for all `9/9` jobs — deterministic kernel per arm, not run-to-run noise). Lossless is unaffected (see `plain_ll` below).

| Group | `m32_0` mean D (`tok/s`) | `m32_1` mean D (`tok/s`) | Mean D ratio `1/0` | Per-job D ratio `code / math / prose` | Wall speedup `0/1` | `qkv_gate_ms` `0→1` | `wo_ms` `0→1` | `head_ms` `0→1` |
|---|---:|---:|---:|---|---:|---|---|---|
| `df2_spd_wide_adapt_112` (`WIDE_ADAPT=1`, ratio `1.12`) | `118.271` | `113.5475` | **`0.9601` (`-3.99%`)** | `0.9411 / 0.9438 / 1.0405` | `1.0127x` (`51.2812 → 50.6358 ms`) | `6.9135 → 6.5772` (`1.0511x`) | `3.0567 → 2.7885` (`1.0962x`) | `2.0443 → 1.7972` (`1.1375x`) |
| `df2_spd_wide32` (`WIDE_ADAPT=0`) | `112.0013` | `119.6332` | **`1.0681` (`+6.81%`)** | `0.9896 / 1.1104 / 1.1001` | `1.0245x` (`53.3092 → 52.0348 ms`) | `7.4602 → 6.9148` (`1.0789x`) | `3.3012 → 2.8675` (`1.1512x`) | `2.2088 → 1.8102` (`1.2202x`) |
| `df2_spd_wide_sampled_115` (`WIDE_ADAPT=1`, ratio `1.15`, `temp=0.7 top_p=0.95 seed=42`) | `122.3528` | `125.9215` | **`1.0292` (`+2.92%`)** | `0.9895 / 1.0513 / 1.0274` | `1.0118x` (`50.4017 → 49.8150 ms`) | `6.5722 → 6.3275` (`1.0387x`) | `2.9112 → 2.7125` (`1.0733x`) | `1.8922 → 1.7520` (`1.0800x`) |

*(Per-case means: `qkv_gate`/`wo`/`head` kernel times improved on every group, while `gate_up` and `down` stayed at parity (`0.994x–1.000x`); `df2_spd_wide_adapt_112` mean D still dropped `-3.99%` as `code`/`math` D ratios fell to `0.9411`/`0.9438` despite wall-ms speedup `1.0127x`.)*

- Default-on sanity case `df2_spd_m16` (`B70_MUSE_KQ_M32_SPLIT=1`, `WIDE_TREE=0`, `kv=f16`, `mode=speed`): `error=None`, `sha_mismatches=[]`, `new_gpu_faults=0`, mean D **`109.7543 tok/s`** (`code 94.641`, `math 172.771`, `prose 61.851`), `load_s=8.18 s`.

### Track B Live `gqa16_slm` (`B70_MUSE_GQA16_Q8_SLM` ABBA `0 → 1 → 1 → 0`)

- **Protocol:** `ctx=65536`, **`kv=q8_0`**, `mode=speed`, `draft=True`, `B70_MUSE_HYBRID_KV=1`, `B70_MUSE_WIDE_TREE=0`, jobs `P16384` and `P32768` (`n=128`). Note `kv=q8_0` is the pre-existing GQA Q8-KV Speed test lane (as in Wave-2U), **not** the 16-bit-KV Lossless default; the 16-bit KV default remains unchanged.

| Metric | `slm_0` (`=0`, V2) | `slm_1` (`=1`, SLM) | Ratio / Speedup |
|---|---:|---:|---:|
| Overall mean D (`tok/s`) | `73.5493` | `72.107` | `0.9804` (**`-1.96%`**) |
| Per-job D ratio `1/0` (`P16384` / `P32768`) | — | — | `0.8403` / `1.1426` |
| Per-job mean D `P16384` (`tok/s`) | `78.927` | `66.3235` | `0.8403` |
| Per-job mean D `P32768` (`tok/s`) | `68.1715` | `77.8905` | `1.1426` |
| `dec_attn_ms` mean (`attention_ms` identical) | `3.8117` | `3.3587` | **`1.1349x`** (`P16384 1.1461x`, `P32768 1.1274x`) |
| `wall_ms` mean | `50.7993` | `50.3675` | `1.0086x` |
| `P_tok/s` ratio `1/0` | — | — | overall `0.9995` (`P16384 1.0004`, `P32768 0.9985`) |

- **Bit-exactness:** `all_slm_1_match_slm_0_sha=false` — SLM FP16 dequant arithmetic is **not** bit-identical to S8 V2. Each arm's SHA is repeatable across its own ABBA pair: `slm_0` = `c6ec3c0af436` (`P16384`) / `207f3cfc73af` (`P32768`), `slm_1` = `5bf7093f75e2` / `c708c3becde8`. Live attention time improved `1.1349x`, but end-to-end mean D did **not** improve over `slm_0` in this 2-run-per-arm Q8-KV Speed ABBA (`0.9804` ratio; large split between `P16384` and `P32768`).

### Regression (`plain_ll` `5/5` Golden SHAs — Lossless Unchanged)

- **`plain_ll`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.22 s`): **`5/5`** golden SHAs (`sha_ok_code/math/prose/P2048_prose/P4096_prose` all `true`, `sha_mismatches=[]`).

| Job | `P` (`tok/s`) | Prefill ms | `D` (`tok/s`) | `n` | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `557.8` | `337.0` | `22.418` | `256` | `dfddca5525e4` |
| `math` | `681.5` | `299.3` | `22.433` | `256` | `6b8fa94bc693` |
| `prose` | `632.8` | `284.5` | `22.435` | `256` | `2876ef1b54c0` |
| `P2048_prose` | `798.1` | `2566.2` | `28.512` | `4` | `72bbf20b2ce6` |
| `P4096_prose` | `782.0` | `5237.6` | `21.088` | `1` | `e3e04cea2f5e` |

### Safety

- `SAFETY ok=True`, `O mode` sequence **`0/1/0/2/0`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`) all **`14e42e803951`**, `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `new_gpu_faults=0`, `TOTAL_NEW_GPU_FAULTS=0`. No server left running.

## Dual Read-Only Audits & Folded Fixes

- **Carbon Pro** (`a797c946-9769-40da-acd5-b6a21adcb139`): **`0 P0, 0 P1, 3 P2, 6 P3`**.
- **Codex Astra 6.3 `high`** (`gpt-6.3-astra`, `reasoning effort: high`, session `01a2b38a-b31e-7311-80e2-3e1803dc5158`, `167,907` tokens, `/tmp/w2x_astra_audit.txt`): `# Verdict: 0 P0, 2 P1, 6 P2, 2 P3.`

### Folded Fixes (all in tree and covered by post-fold standalone + live gates)

1. **Poison-flag reduction, sanitization & zero-extra-GRF fixup (Carbon Pro):** per-key **2-bit pre-shifted poison flags** reduced via `es::reduce(..., std::plus<>{})` — fixing v3's `es::reduce(..., std::bit_or<>{})` silent UB in ESIMD `math.hpp:1606-1616` and avoiding v4's `tb=2` spill — plus **`y=hf(0.0f)` sanitization** for bad scales (`|sc| >= 512`/`Inf`/`NaN`, `(sbits & 0x7fff) >= 0x6000`) and **zero-extra-GRF per-bad-key K/V fixup** for visible rows.
2. **Zero-mass NaN propagation across splits (`Astra P1.2`):** epilogue detects `sum == 0` with `NaN` lanes in `acc` and emits `top=+Inf, sum=1, acc=qNaN` via `bad_sum` so zero-mass NaN partitions survive both merge paths.
3. **`AHEAD=0` template compilation guard (`Astra P2.1`):** `if constexpr (H_WG == 16 && GRF == 128 && AHEAD == 1)` around the SLM instantiation with `launch_s8()` fallback so `submit_gqa16_xmx_q8_s8<16,128,0>` still compiles.
4. **Dispatch condition & public parity (`Carbon P2.1` / `Astra P2.2`):** **`if (v2 && slm && a.n_kv_heads == 2)`** with internal `slm=false` helper default and public `gqa16_q8_slm_enabled()` wiring; public dispatch parity tests added and run under both `=1` and `=0`.
5. **Documentation drift (`P3.1`–`P3.3`):** SLM size comment corrected `16.25 KiB` → **`16.125 KiB`**; `q8p` and `kq` `MT=4` / `mixed_rows()` comments aligned with the gated dispatch and Lossless exclusion.
6. **Test upgrades:** `B70_XE_LPG` / `B70_SHARED_HOST_ONLY` skip guard with explicit `SKIPPED` output; public dispatch parity `=1` and `=0`; independent **K-only / V-only** poison cases, **`±512`** and **`511.75`**, single poisoned scale block, **`K=-Inf+V=NaN`**; **`pos=0`** and **`M=17, 24`** coverage; explicit **`SKIPPED`** lines for insufficient-tile refusals.

### Deferred

- **`Astra P1.1`** (reading FP32 `s` directly in `bad_v` fixup instead of rounded FP16 `p`, so FP16-subnormal weights do not underflow): reading `s` would keep `s` live across V `dpas` (**`+16 GRFs` → `tb` spill**); matches the existing `q8kv::v_cold` behavior.
- **Older pre-2X parity tests (`test_muse_2p`, `test_muse_2c`):** their cross-regime byte-identity assumptions (`Astra P2.2`/`P2.5`) conflict with the new Speed-mode arithmetic; Wave-2X's own standalone suites gate `=1` and `=0` against their respective references.

## Spill & Binary Gates (`/tmp/w2x_zeinfo.json`)

- **Binary sha256:** `7c74116d584232a4f1aa2efd89c6f1129a9634c49ca71dba9b6f60a51d3e4ff7` (`266,396,896` B, `255M`, dual-installed at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`, both sha256-verified identical); **baseline Wave-2W sha256:** `b235e0b33a3b583c854addc0942ea0dbf55040b1849866cbcde90fe28c881beb`.
  - `images=64` (`+0` vs Wave-2W `64`)
  - `kernels=5949` (`+31` vs Wave-2W `5918`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)` — **zero new spills, private-memory, or thread-buffer kernels**
  - `new_or_changed=[]` (no existing kernel record changed)

## Env Knobs & Defaults Summary

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_KQ_M32_SPLIT` | `1` (`M=17..32` `MT=4 WM=1` single-fold `qkv_gate`/`wo`/`down`/`head` + `HeadArgmax` MT=4 + gated `Q8_0_P` `wide_norm WK>=2` + fused mixed `qkv_gate` up to 32 rows; Speed/Balanced INT8 only) | `=0` restores Wave-2W `WM=2` two-half launch paths and `mixed_rows()=16`. Never active in Lossless. |
| `B70_MUSE_GQA16_Q8_SLM` | `1` (`EsimdGqa16SplitKQ8Slm` cooperative FP16 SLM dequant for `H=32, KV=2` GQA16 when V2 enabled, `n_kv_heads==2`, `H_WG=16, GRF=128, AHEAD=1`) | `=0` selects Wave-2U `EsimdGqa16SplitKQ8S8V2`; `B70_MUSE_GQA16_Q8_S8_V2=0` overrides SLM to Wave-2P `EsimdGqa16SplitKQ8S8`. |

## Wave-2Y Scout Summary (Scout `ba1bce51-af70-42e2-ab73-1881de73e44b` — Queued Next)

1. **Rank #1 — Long-context `EsimdGqa16SplitKQ8Slm` bandwidth + `128K–256K` / `M=32` bench:** standalone SLM reaches only **`103.3 GB/s` (`17%` of peak)** at `pos=65536`; extend benches to `128K–256K` and `M=32` and attack long-context SLM DRAM bandwidth.
2. **Rank #2 — Real OOD `muse-vocab-freq.txt` + `49,152` auto shortlist + `df2_extra_bands_` recency eviction:** build vocab frequencies from **real OOD corpora** (learning from Wave-2W's reverted ASCII-only merge-rank prior), widen the auto shortlist to `49,152` (fixing the hardcoded `30,720` at `arcane/src/models/muse_glimmer_graph.hpp:693`), and add `df2_extra_bands_` recency eviction — gated on live acceptance, not offline OOV alone.
3. **Rank #3 — `M=17..32` `qkv_gate`/`wo` bandwidth gap:** close the remaining gap between current `392–397 GB/s` and `532 GB/s` on `M=17..32` `qkv_gate`/`wo`.

## Receipt Hygiene

This receipt task wrote only `results/muse-glimmer-1x-wave2x.json`, `results/muse-glimmer-1x-wave2x.md`, and prepended the Wave-2X entry to `CURRENT.md` (leaving Wave-2W, Wave-34, Wave-33 and all older entries below byte-for-byte untouched). **No source or test files were edited by this receipt task, no builds or GPU commands were run by this receipt task, and no `git commit` or `git push` was run.** Live GPU jobs ran per-case via the runner and stopped after measurement (no resident server left behind).
