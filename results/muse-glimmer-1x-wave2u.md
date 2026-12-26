# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2U Receipt

models: opus=df2-head-topk-perm kimi=k3.2-flash(gqa16-q8s8-v2+muse-vocab-freq+runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`, driver `1.18.40734+11`)
- **Title:** Option B Permuted `df2_head_topk` Shortlist (`B70_MUSE_DF2_HEAD_TOPK=0` default / opt-in `=1`) + `muse-vocab-freq.txt` Frequency Table + GQA16 `Q8 S8 V2` (`B70_MUSE_GQA16_Q8_S8_V2=1` default, `0-ULP` vs Wave-2P) + Folded Audit Fixes
- **Base HEAD:** `94dfef531d` (`94dfef531dbdd52726d8d83d7ebb9aa1ba638b32`, Wave-2T Muse commit) **rebased directly over Wave-31 commit `96f395762b` (`96f395762b43132bfd0d36909de539fe58c0e30e`)** — git history `94dfef531d → 96f395762b → 60df87dcea`. All work left **uncommitted** in the working tree (no `git commit` / `git push`).
- **Final binary:** sha256 `5ce897358ccd0a91e9a2cea47aec3fb0732ae1e670c51bef4ba804dfb374038b` (`249M`, exact `260,593,408` bytes, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical). Baseline Wave-2T binary sha256 `44e60cae70b412e1244480432070322b0d359e619aae4b08c2da399c19c52b70`.
- **Clean Wave-31-aware build:** deleted stale `b70_engine_main.o`, `mla_moe_tu.o`, and `muse_tu.o` before running `B70_REUSE_OBJ=1 build.sh`. `/tmp/w2u_build.log` confirms fresh compilation of `mla_moe_tu.o`, `muse_tu.o`, `b70_engine_main.o` and `arcane_tokenizer` (reusing cached `inkling2_tu.o`, `qwen4_tu.o`, `qwen35_tu.o`, `other_models_tu.o`, `lfm3_tu.o`) and `Built unified Arcane ... successfully`.
- **Scope (`git diff --stat`):** `6 files changed, 965 insertions(+), 59 deletions(-)` across 4 engine Muse headers (all in `muse_tu.cpp` graph scope: `muse_glimmer_dflash.hpp` 24+/12−, `muse_glimmer_gqa16_decode.hpp` 162+/5−, `muse_glimmer_graph.hpp` 131+/12−, `muse_glimmer_kq_int8.hpp` 153+/24−) and 2 GPU tests (`test_muse_2o_df2_head_topk_gpu.cpp` 348+/2−, `test_muse_2p_q8_kv_s8_dpas_gpu.cpp` 147+/4−), plus new untracked data file `arcane/share/muse-vocab-freq.txt` (`411,737` bytes, `49,152` lines, sha256 `95544d662112762580ab2cd28177599add4bdd1668927683ebd79e06ede0b21e`). `b70_engine_main.o` and `mla_moe_tu.o` were also force-recompiled for Wave-31 build hygiene. Zero edits to `arcane/include/**` or shared `xe2_gqa_splitk.hpp`; Q4_K Meta and 7-field `MuseLayerKvDesc` ABI untouched; `--kv f16` default and `--mode lossless` 100% `0-ULP` preserved. Models: Muse Glimmer 1.5 30B (`UD-Q5_K_XL` target, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` drafter; startup reports target weights `Q4_K=0 Q5_K=125 Q6_K=168 Q8_0=125 (mixed)` and drafter `DFlash-2: 5 blocks, window=2048, Q4_K=uniform (verified), VNNI=36`).
- **Structured receipt:** [muse-glimmer-1x-wave2u.json](muse-glimmer-1x-wave2u.json) (prior wave: [muse-glimmer-1x-wave2t.md](muse-glimmer-1x-wave2t.md) / [muse-glimmer-1x-wave2t.json](muse-glimmer-1x-wave2t.json)).

## Track A — Option B Permuted `df2_head_topk` Shortlist (Opus 5.6)

- **Files:** `arcane/src/models/muse_glimmer_kq_int8.hpp`, `arcane/src/models/muse_glimmer_graph.hpp` (plus `muse_glimmer_dflash.hpp` for the folded `propose_with()` drain).
- **Design (Option B):** `df2_short_head_` on `devs_[0]` stores selected rows of the tiled `Q5_K`/`Q6_K` head gathered in frequency order by `gather_rows` (`row i` = original head row `df2_base_tok_ids_[i]`), leaving `output.weight` untouched. Row IDs map back to `uint16_t` bands via `SLM_BANDS` (`0x80000000u` tag bit for non-contiguous extra bands, `0xFFFFFFFF` sentinel for suppressed lanes). Duplicate suppression between base rows and up to 512 context extra-bands uses `band_base_mask_` / `df2_extra_skip_` stored in the two 1 KiB tails of `logits_buf` (capacity- and overlap-checked, no extra SLM needed).
- **Frequency table & auto-load:** `find_df2_freq_file` honors `B70_MUSE_DF2_HEAD_FREQ_FILE` (unset = auto-search `<exe>/../share/muse-vocab-freq.txt`, `<exe>/../../arcane/share/muse-vocab-freq.txt`, `arcane/share/muse-vocab-freq.txt`; `none` = disable table; or explicit path). With the table loaded, auto `B70_MUSE_DF2_HEAD_SHORTLIST=auto` selects **30,720 permuted rows** (`30720 / 64 * 64`), versus `49,152` contiguous prefix rows without it. `record_df2_token` checks `tok_in_base_` so tokens already in the permuted base do not consume extra-band budget.
- **VRAM & defaults:** `B70_MUSE_DF2_HEAD_TOPK=0` default allocates **0 B** extra VRAM. Opt-in `B70_MUSE_DF2_HEAD_TOPK=1` at `K=30,720` for `Q5_K` costs **140,697,600 B (`134.2 MiB`)** of permuted weights plus **120 KiB (`122,880 B`)** of token IDs (Q6_K weights would be `167,854,080 B` / `160.1 MiB`). Observed live VRAM: `22.63 → 22.76 GiB` on `df2_spd_m16`, `22.64 → 22.77 GiB` on `wide_adapt_112` (`22.96 GiB` for 64K Q8 KV runs). Fallback to contiguous prefix on missing/invalid table, non-`Q5_K`/`Q6_K` head, insufficient VRAM budget, or row-gather refusal is atomic with full rollback.

### Startup Lines (verbatim from `/tmp/wave2u_live_logs/*.stderr.log`)

- `B70_MUSE_DF2_HEAD_TOPK=1` arms:
  - `[Muse] df2_head_topk shortlist: permuted by /home/steve/llm-optimizations/arcane/share/muse-vocab-freq.txt, base_rows=30720 (30720 from the file, 0 padded), +140697600 bytes (134.2 MiB) VRAM`
  - `[Muse] DFlash-2 df2_head_topk: on, shortlist 30720, tree fill off, graft on`
- `B70_MUSE_DF2_HEAD_TOPK=0` arms:
  - `[Muse] DFlash-2 df2_head_topk: off, shortlist unused, tree fill off, graft on`
- Load phases across live runs: `[Muse] load phases: ... total=7.010–7.226s (fast_load=on)`, engine `[b70_engine] Loaded ...` wall `7.06–7.26 s` (runner `load_s` `7.27–8.32 s` across all 22 cases).
- GQA `V2` live runs (`gqa_v2_1.stderr.log`) also log `[Muse] attention: ... GQA16 decode on, XMX on (f16+q8) (lossless off), Q8 K/V s8 DPAS on` with `df2_head_topk: off`.

### Also Folded Here: `target_all_q4k_` Separation (Astra P2 #3 from Wave-2T)

- `target_all_q4k_` now tracks a pure Q4_K target checkpoint independently of `uniform_q4k_` (which `B70_MUSE_UNIFORM_Q4K=0` or irregular blocks can clear).
- `q8_kv_s8_on() const noexcept { return q8_kv_s8_dpas_ && !target_all_q4k_; }` guards both DPAS call sites and the startup log, so a pure Q4_K target stays on its prior FP16-product path regardless of `B70_MUSE_UNIFORM_Q4K=0`. Verified on live startup lines (`Q8 K/V s8 DPAS on` for this mixed Q5_K/Q6_K target with `Q8_KV_S8_DPAS=1`).

### Standalone Top-K Test & Cold-DRAM Bench (`/tmp/w2u_topk_run.log`, `/tmp/w2u_topk_ze.txt`)

- **Zeinfo:** `sha256=e6856a8382d3fc28f4eebfb6748e75b85a8cd3e7aee9fd060e2f87d1646e2e87`, `images=6`, `kernels=629`, `spills=0`, `private=0`, `thread_buffer=0`.
- **Gate:** `GPU_MUSE_2O_HEAD PASS checks=322 failures=0 SKIPS=0` (up from 286 pre-fold; duplicate-mask negative control included).

#### `M=15` Fused `df2_head_topk` vs `SplitFull` (`V_base` + 128 extra bands except full head)

| `V_base` (+ extra bands) | `SplitFull` med/min (us) | Fused med/min (us) | Speedup | With `df2_topk` ~98 us |
|---|---:|---:|---:|---:|
| `32768` (+128) | `1799.5 / 1781.7` (`513.8` GB/s) | `525.2 / 516.0` (`303.4` GB/s) | `3.426x` | `3.613x` |
| `49152` (+128) | `1811.9 / 1776.5` (`510.3` GB/s) | `579.8 / 573.7` (`404.1` GB/s) | `3.125x` | `3.294x` |
| `65536` (+128) | `1815.5 / 1802.7` (`509.3` GB/s) | `820.1 / 794.7` (`377.1` GB/s) | `2.214x` | `2.333x` |
| `202048` (+0, full head) | `1806.1 / 1777.6` (`511.9` GB/s) | `1954.8 / 1945.0` (`473.0` GB/s) | `0.924x` | `0.974x` |

Full-head (`K=202048`) fused is slower than `SplitFull` (`0.924x`) — another reason not to run `SHORTLIST=0` fused.

#### `M=15` Permutation & Cache ABBA (medians/min in `us`)

| Comparison (`A` vs `B`) | `A` med/min | `B` med/min | `A/B` | `A−B` (us) |
|---|---:|---:|---:|---:|
| `Q5_K` full head `202048` (A) vs permuted `30720+128` bands (B) | `1804.5 / 1768.5` | `417.4 / 403.9` | `4.323x` | `1387.1` |
| `Q5_K` contiguous `30720+128` (A) vs permuted `30720+128` (B) | `393.3 / 384.4` | `417.7 / 409.7` | `0.941x` | `-24.5` |
| `Q5_K` full head `202048` (A) vs permuted `30720` alone (B) | `1809.0 / 1781.2` | `350.7 / 342.9` | `5.158x` | `1458.3` |
| `Q5_K` contiguous `30720` alone (A) vs permuted `30720` alone (B) | `351.2 / 342.0` | `350.5 / 342.9` | `1.002x` | `0.7` |
| `Q5_K` permuted `30720+128`, L2 cached (A) vs past L2 (B) | `465.4 / 434.4` | `420.5 / 407.2` | `1.107x` | `44.9` |
| `Q6_K` full head `202048` (A) vs permuted `30720+128` (B) | `2271.2 / 2235.2` | `526.8 / 516.3` | `4.312x` | `1744.5` |
| `Q6_K` contiguous `30720+128` (A) vs permuted `30720+128` (B) | `513.4 / 487.7` | `527.2 / 521.0` | `0.974x` | `-13.9` |
| `Q6_K` full head `202048` (A) vs permuted `30720` alone (B) | `2272.1 / 2222.4` | `452.5 / 446.2` | `5.021x` | `1819.6` |
| `Q6_K` contiguous `30720` alone (A) vs permuted `30720` alone (B) | `459.8 / 438.6` | `452.4 / 444.1` | `1.016x` | `7.4` |

Takeaways: permutation itself costs ~nothing without extra bands (`0.7 us` on Q5_K, `1.002x`) and only `~14–25 us` with 128 extra bands; `kPastL2` is ~10% faster than default L2 policy on permuted Q5_K, so `kPastL2` stays enabled.

### Live Top-K ABBA (`0 → 1 → 1 → 0`, `ctx=8192`, `kv=f16`, `SHORTLIST=30720`, `FAST_LOAD=1`)

| Group | `TOPK=0` mean D | `TOPK=1` mean D | Mean D ratio `1/0` (`%`) | Per-job D ratio `code / math / prose` (`math_g128`) | `df2_head` ms `0→1` (speedup) | `df2_topk` ms `0→1` | SHA12 `TOPK=1 == TOPK=0` |
|---|---:|---:|---:|---|---|---|---|
| `df2_spd_m16` (speed) | `109.8338` | **`114.7413`** | **`1.0447` (`+4.47%`)** | `1.1098 / 1.0317 / 0.9813` | `1.7333 → 0.36` (`4.8146x`) | `0.1025 → 0.001` | `False` (`math` matches: `6b8fa94bc693`; code `4eba0d386d7c→f613a53039f8`, prose `9e90791bb033→bd87e3ba9b06`) |
| `df2_bal_m16` (balanced) | `114.4013` | **`116.0827`** | **`1.0147` (`+1.47%`)** | `1.0536 / 0.9933 / 1.0175` | `1.7305 → 0.3518` (`4.9188x`) | `0.1042 → 0.001` | `False` (speed/bal draft tree differs, target still verifies) |
| `df2_spd_wide_adapt_112` (speed, `WIDE_TREE=1, WIDE_ADAPT=1, RATIO=1.12`) | `117.9937` | **`109.1505`** | **`0.9251` (`-7.49%`)** | `0.8566 / 0.9405 / 1.0051` | `1.7258 → 0.3742` (`4.6125x`) | `0.1082 → 0.001` | `False` (`dec_attn_ms` `1.2148 → 1.2508`) |
| `df2_ll_s7_ddtree` (lossless, `DDTREE=1`, `spec=7`) | `55.2673` | `54.1305` | `0.9794` (`-2.06%`) | `0.8989 / 0.9817 / 0.9704` (`math_g128: 1.0326`) | `2.9731 → 0.382` (`7.7821x`) | `0.0769 → 0.0025` | **`True`** (`0-ULP` on all 4 jobs incl. `math_g128`) |

Per-job mean decode `tok/s` (`TOPK=0 → TOPK=1`):

- `df2_spd_m16`: code `94.7325 → 105.1345` (**`+10.98%`**), math `172.841 → 178.3175` (`+3.17%`), prose `61.928 → 60.772` (`-1.87%`).
- `df2_bal_m16`: code `97.844 → 103.0915` (`+5.36%`), math `185.584 → 184.3355` (`-0.67%`), prose `59.776 → 60.821` (`+1.75%`).
- `df2_spd_wide_adapt_112`: code `113.4815 → 97.2075` (**`-14.34%`**), math `177.8115 → 167.2365` (`-5.95%`), prose `62.688 → 63.0075` (`+0.51%`).
- `df2_ll_s7_ddtree`: code `45.107 → 40.5465` (**`-10.11%`**), math `70.742 → 69.45`, prose `34.189 → 33.177`, `math_g128` `71.031 → 73.3485` (`+3.26%`). All `TOPK=1` SHAs are golden lossless `dfddca5525e4 / 6b8fa94bc693 / 2876ef1b54c0 / 41873888adcf` (`math_g128`).

### Why `B70_MUSE_DF2_HEAD_TOPK` Stays `=0` by Default (Honest Assessment)

1. **Wins are real but narrow:** permuted shortlist cuts `df2_head` by **4.6–7.8x** across all four groups and collapses separate `df2_topk` from `~0.10 ms` to `~0.001 ms`, lifting `df2_spd_m16` mean D **`+4.47%`** (code **`+10.98%`**) and `df2_bal_m16` **`+1.47%`**.
2. **Losses on other mainstream profiles:** it regresses adaptive wide-tree `wide_adapt_112` by **`-7.49%`** mean (code `-14.34%`, where shifted draft trees also raise `dec_attn_ms` from `1.2148` to `1.2508 ms`) and `df2_ll_s7_ddtree` code by **`-10.11%`** (overall `-2.06%`), because higher head savings do not compensate for lower accepted tokens/step at draft depth 7 / wide adaptive trees.
3. **VRAM and default VRAM budget:** enabling it costs **`+134.2 MiB`** permuted `Q5_K` weights (`+120 KiB` IDs) for 30,720 rows on a 32 GiB card, whereas `=0` costs **`0 B`**. Default stays `B70_MUSE_DF2_HEAD_TOPK=0`; users running narrow `m16` speed/balanced workloads can opt in with `B70_MUSE_DF2_HEAD_TOPK=1`.

## Track B1 — GQA16 `Q8 S8 V2` (`EsimdGqa16SplitKQ8S8V2`, Kimi K3.2 Flash)

- **File:** `arcane/src/models/muse_glimmer_gqa16_decode.hpp`. Switch `B70_MUSE_GQA16_Q8_S8_V2=1` default (`gqa16_q8_s8_v2_enabled()`: cached `std::getenv`, `!v || strcmp(v, "0") != 0`), `=0` rolls back to Wave-2P `EsimdGqa16SplitKQ8S8`.
- **Implementation:**
  - New `EsimdGqa16SplitKQ8S8V2<H_WG, GRF, AHEAD, WIDE, ROW>` (`GRF=128`, sub-group 16, `static_assert(ROW == 0 || ROW == 16)`) reuses Wave-2T `q8s8v2::tile<ROW, 0>` (`sc_row = ROW ? ROW : a.n_kv_heads * 8`), preserving partition/visibility/accumulation/merge structure **bit-identically** to Wave-2P (`EsimdGqa16SplitKQ8S8` and Wave-2K `EsimdGqa16SplitKQ8` source left byte-for-byte unchanged).
  - Cooperative `Ksc`/`Vsc` prefetch in `fetch`: jobs `0–3` keep `lsc_prefetch_2d` K/V; jobs `4` (`c.k_sc`) and `5` (`c.v_sc`) run under `if constexpr (ROW == 16)` with `i < end` and `first_key(i) + 2*BK <= c.last`, prefetching byte offsets `{0, 64, …, 448}`.
  - Runtime guard `ROW != 0 && a.n_kv_heads != 2` returns inside the kernel before any scale access or output store. `submit_gqa16_xmx_q8_s8` dispatches `ROW=16` for `n_kv_heads == 2` and `ROW=0` otherwise, for both `WIDE=false` and `WIDE=true`, covering both public `try_launch_muse_gqa16_xmx_q8*` wrappers with zero `graph.hpp` call-site changes. **0 B extra VRAM.**

### Standalone Gates (post-fold) & Cold-DRAM Bench

- **Zeinfo (`/tmp/w2u_gqa_ze.txt`):** `sha256=3e1ac86bdf2f6231f9495c18d01b3b96019af84208e8d4d2a75275153735d0bc`, `images=6`, `kernels=653`, `spills=0`, `private=0`, `thread_buffer=0` (all 4 `EsimdGqa16SplitKQ8S8V2` instantiations have `spill=0, private=0, scratch=0`, no thread buffer at GRF=128).
- **`/tmp/w2u_gqa_run.log`:** `GPU_MUSE_2P_Q8KV PASS checks=1643 failures=0`, `SKIPS=0` — covers NARROW and WIDE `H=32/KV=2` and `H=16/KV=1` (exercising `ROW=0` V2 path), `M=1/4/7/16/17/24/32`, normal/neg-scale/big-scale/zero-keys/tree/custom-see shapes.
- **`/tmp/w2u_gqa_poison.log`:** `GPU_MUSE_2P_Q8KV PASS checks=1698 failures=0`, `SKIPS=9` — all 9 skips are the pre-existing `SKIP gqa poison prepare refused ... swa=19` geometry refusals before kernel launch; post-fold all-rows poison comparisons executed. (`memcmp` V1/V2 and 0-ULP causal invariance checks included.)
- **`/tmp/w2u_gqa_cli.log` (expected negative-test output):** `FAIL exception: --no-bench conflicts with --only bench_gqa16_s8` / `GPU_MUSE_2P_Q8KV FAIL checks=0 failures=1` — confirms the folded CLI conflict guard rejects the invalid combination instead of returning an empty benchmark PASS.
- **Cold-DRAM bench (`/tmp/w2u_gqa_bench.log`, `M=16 KV=2`, `13` layers, `s=31` forced and auto-splits also `31`, log header records `1 rounds`; `SKIPS=0`, `GPU_MUSE_2P_Q8KV PASS checks=4 failures=0`):**

| Position | `V2=0` Wave-2P med/min (us) | `V2=1` `q8s8v2` med/min (us) | FP16 med/min (us) | Speedup `V2=1` vs `V2=0` | `V2=1` vs FP16 (`s8/f16` time) |
|---|---:|---:|---:|---:|---:|
| `16384` | `164.02 / 153.55` (`54.4` GB/s) | **`145.09 / 145.03`** (`61.5` GB/s) | `89.79 / 89.77` | **`1.130x`** | `0.619x` (`1.616`) |
| `32768` | `305.69 / 280.39` (`58.3` GB/s) | **`244.44 / 224.09`** (`73.0` GB/s) | `164.61 / 155.89` | **`1.251x`** | `0.673x` (`1.485`) |
| `65536` | `540.73 / 521.80` (`65.9` GB/s) | **`447.02 / 413.05`** (`79.8` GB/s) | `288.79 / 275.51` | **`1.210x`** | `0.646x` (`1.548`) |

(Pre-fold 7-round exploratory numbers in `/tmp/w2u_kimi_gqa.log` were higher; the table above records the post-fold log verbatim.)

### Live GQA `V2` ABBA (`gqa_v2`, `ctx=65536`, `kv=q8_0`, `mode=speed`, `HYBRID_KV=1`, `Q8_KV_S8_DPAS=1`, `FA2_Q8_S8_V2=1`)

| Arm | Mean D (`tok/s`) | D `P16384` | D `P32768` | `dec_attn_ms` mean (`P16384` / `P32768`) | SHA12 (`P16384` / `P32768`) |
|---|---:|---:|---:|---|---|
| `v2_0` (`B70_MUSE_GQA16_Q8_S8_V2=0`) | `72.8065` | `78.4085` | `67.2045` | `4.4062` (`3.459 / 5.3535`) | `c6ec3c0af436` / `207f3cfc73af` |
| `v2_1` (`=1`, default) | `73.4857` | `78.858` | `68.1135` | `3.8282` (`3.0845 / 4.572`) | **`c6ec3c0af436` / `207f3cfc73af`** |

- **Bit-identical SHAs across all 4 ABBA arms:** `True` (`gqa_v2 bit_identical SHAs: True`).
- **Decode `tok/s` ratio `1/0`:** `P16384` `1.0057` (`+0.57%`), `P32768` `1.0135` (`+1.35%`), overall **`1.0093` (`+0.93%`)**.
- **Decode attention time (`dec_attn_ms`) speedup `0/1`:** `P16384` **`1.1214x`** (ratio `0.8917`), `P32768` **`1.1709x`** (ratio `0.854`), overall **`1.151x`** (`4.4062 → 3.8282 ms`, `-0.578 ms` per decode step on 13 Q8 layers).

## Track B2 — `arcane/share/muse-vocab-freq.txt` (Kimi K3.2 Flash)

- **Source:** `/tmp/w2u_vocab_freq_report.json` (report `Wave-2U Track B2 Muse frequency shortlist (arcane/share/muse-vocab-freq.txt)`, `runtime_s=30.308`, generated by `/tmp/w2u_build_vocab_freq.py`).
- **Format & parser verification (both generator read-back and independent Astra in-memory check):**
  - **49,152 lines**, **49,152 unique token IDs**, **0 duplicates**, **0 malformed lines**, strict `<int> <int>` (`id count`) lines with non-increasing counts.
  - Token ID range **`0..200092`** (`min=0`, `max=200092`, all `< vocab_size 202048`, 0 out-of-range).
  - `18,054` zero-frequency entries (valid under parser contract); `count_at_rank_30720 = 1`, `count_at_rank_49152 = 0`.
  - All 256 byte tokens and `200000..200031` lie inside the first `30,720` entries with count `>= 1` (`all_pass=true`); Astra confirmed the parser accepts every line and auto `30,720` contains both complete special bands.
- **Methodology:** exact byte-level BPE from Muse GGUF v3 header metadata only (`header_end_offset_bytes=13,080,341` of `21,777,060,128`-byte file, `n_tensors=731`, `n_kv=41`, `tensor_data_read=false`, `parse_s=0.205 s`); `model='gpt2'`, `pre='inkling2'`, `vocab_size=202048`. Balanced train pool of 7 domains × `1,065,703` tokens/domain = **`7,459,921` tokens** (`30,810` unique non-forced tokens with count `>= 1`, `162` forced IDs floored to count 1).
- **Disjoint split:** repo corpora split by file (`sorted by (extension, path)`, alternating `[0::2]` train / `[1::2]` heldout); synthetic math/tool/chat use disjoint RNG seeds for train vs heldout. All 7 heldout streams verified **byte-exact lossless roundtrip**. Recall denominator = normal tokens (`id < 200000`), matching `w2t_o200k_recall.py` (all 288 forced byte/special tokens are inside top `30,720` anyway).

### Disjoint Held-Out Recall at `K = 30,720` (`1,920` bands) vs Contiguous Prefix

| Metric | `muse-vocab-freq.txt` permuted rows | Contiguous prefix `[0..30720)` baseline |
|---|---:|---:|
| **Macro-mean across 7 domains — no-context token recall** | **`99.7959%`** | `86.2602%` |
| **Macro-mean — `ctx16384` band-union token recall** | **`99.879%`** (macro-window `99.879%`) | `96.0908%` |
| **Pooled normal-token no-context recall** (`n = 6,060,902`) | **`99.7784%`** | `86.4891%` |

Per-domain recall at `K=30,720` (domain order `cpp_hpp / python / markdown_prose / shell_json_yaml_config / math_latex_numeric / json_tool_call / chat_special`):

- No-context token recall `%`: `99.6583 / 99.5414 / 99.5661 / 99.8379 / 99.968 / 99.9993 / 100.0` (lowest `python 99.5414%`, `markdown_prose 99.5661%`).
- `ctx16384` band-union token recall `%`: `99.8427 / 99.7434 / 99.654 / 99.9298 / 99.9835 / 99.9997 / 100.0`.
- At `K=49,152` (`3,072` bands, recorded for completeness — not the permuted default): macro no-context `99.8451%` and `ctx16384` `99.9108%` (contiguous `92.6759%` / `98.2968%`).

## Dual Read-Only Audits & Folded Fixes

- Audits ran with **`0` `icpx` / `ocloc` processes running**; both reviewers were strictly read-only (Astra did no compilation or GPU execution — `0-ULP` equivalence was proven afterward by executing the GPU gates above).
- **Carbon Pro (`9e91d295`):** `FIX-FIRST` (**`P0=0 / P1=0 / P2=1 / P3=6`**).
- **Codex Astra 6.3 `high`** (`gpt-6.3-astra`, `reasoning effort: high`, session `01a2b2ab-9f84-7c81-ba9e-e808d79407ac`, `150,926` tokens, `/tmp/w2u_astra_audit.log`): header `# Verdict: FIX-FIRST` — **`P0: 0 · P1: 2 · P2: 5 · P3: 2`**.
  - Static checks that passed: Q5_K/Q6_K block layouts, logits scratch tail capacity/overlap math, duplicate masks & `SLM_BANDS` `0x80000000u` tag, band bounds & 512-band cap, `TOPK=0` `0 B` VRAM accounting, `target_all_q4k_` consistency, GQA prefetch bounds and `ROW=16`/`ROW=0` dispatch, and `muse-vocab-freq.txt` format/uniqueness/range/parser.

### Folded Fixes (all verified in tree + post-fold gates)

1. **`propose_with()` exception queue drain (Astra P1 #2):** moved drain into shared `muse_glimmer_dflash.hpp::propose_with` `catch (...)` (`queue_.wait()` plus per-rank queue waits) so the linear proposal path cannot unwind and free in-flight `df2_extra_bands_` / skip-mask host vectors while device copies are still reading them.
2. **`FA2_ONLY` test guard (Astra P1 #1):** `bench_gqa16_s8` definition, CLI registration and invocation wrapped in `#ifndef B70_MUSE_2T_FA2_ONLY` so `-DB70_MUSE_2T_FA2_ONLY` builds compile cleanly.
3. **`reset_df2_bands()` loop `200000..200031` (Astra P2 #1):** seeds all 32 special tokens (`for (int32_t tok = 200000; tok < 200032; ++tok) record_df2_token(tok)`), so partial base masks (e.g. `0x0181` at `SHORTLIST=16384`) cannot omit the remaining special tokens in band `200000`; already-in-base tokens are no-ops via `in_base`.
4. **Split `cannot open` vs `no token ids` diagnostics:** `init_df2_short_head` reports `"cannot open " + path` vs `"no token ids in " + path` distinctly (plus `find_df2_freq_file`'s `"B70_MUSE_DF2_HEAD_FREQ_FILE=none"`, `"cannot read ..."`, `"no muse-vocab-freq.txt"`).
5. **Narrow `init_df2_short_head` rollback catch + `wait_ok` guard (Astra P2 #2):** catches `sycl::exception` for contiguous fallback only when `e.code() == sycl::errc::memory_allocation` (rethrows non-allocation execution/queue errors after rollback); `rollback()` sets `wait_ok` from `d.q.wait()` and only calls `sycl::free` / restores `d.total_vram_bytes` when `wait_ok` is true.
6. **`kq_min_m_ <= 15` static eligibility check before allocation (Astra P3 #1):** `head_topk_env` in `graph.hpp` requires `kq_min_m_ <= 15` (alongside existing KQ/P32 eligibility checks) so ~134–160 MiB is never allocated when shortlist launches would be statically ineligible.
7. **`test_muse_2o_df2_head_topk_gpu.cpp` bounds/`ex2` fixes (Astra P2 #4 + negative case):** validate candidate counts and IDs before indexing `in_base[c.id]` and stop processing a case after a failed launch; `ex2` negative-case vector `{200, 131, 255, 199}` verifies that supplying masks without permuted base pointers is rejected.
8. **`test_muse_2p_q8_kv_s8_dpas_gpu.cpp` gate hardening (Astra P2 #5, P3 #2):** compare each of the **all-13-layers** benchmark outputs independently instead of overwriting/comparing only the last layer; reject `--no-bench --only bench_gqa16_s8` with an exception; `memcmp` V1/V2 comparisons on visible victim / clean rows plus **all-rows poison check**.

### Deferred (recorded honestly)

- **Pre-existing Wave-2K narrow fallback NaN note in shared `xe2_gqa_splitk.hpp` (Astra P2 #3):** `WIDE=false` Wave-2K `EsimdGqa16SplitKQ8` path excludes the `bad_sum` correction in the shared merge, allowing a visible NaN partition to be dropped on that legacy fallback. Lives in shared `xe2_gqa_splitk.hpp` (outside the 4-header Muse scope and pre-existing Wave-2K behavior), so deferred rather than widening scope. New `EsimdGqa16SplitKQ8S8V2` is bit-identical to Wave-2P and its dispatch/gates pass with `0` failures.

## Env Knobs & Defaults Summary

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_DF2_HEAD_TOPK` | `0` (off, `0 B` extra VRAM) | Opt-in `=1`; `=0` restores unfused `SplitFull` head path |
| `B70_MUSE_DF2_HEAD_FREQ_FILE` | unset (auto-finds `muse-vocab-freq.txt` → permuted `auto` K=`30720`) | `=none` or missing file → contiguous prefix (`auto` K=`49152`) with logged reason |
| `B70_MUSE_DF2_HEAD_SHORTLIST` | `auto` (`30720` permuted with table, `49152` contiguous without) | Explicit `16384..202048` or `0` (all rows — measured slower `0.924x`) |
| `B70_MUSE_GQA16_Q8_S8_V2` | `1` (`EsimdGqa16SplitKQ8S8V2` ON, bit-identical to Wave-2P) | `=0` selects Wave-2P `EsimdGqa16SplitKQ8S8`; both byte-identical outputs |
| `B70_MUSE_Q8_KV_S8_DPAS` / `target_all_q4k_` | `=1` enabled, gated by `!target_all_q4k_` | Pure Q4_K targets keep FP16-product path even with `B70_MUSE_UNIFORM_Q4K=0` |

## Spill & Binary Gates (`/tmp/w2u_zeinfo.json`)

- **Dual-installed binary** (`5ce897358ccd0a91e9a2cea47aec3fb0732ae1e670c51bef4ba804dfb374038b`, `249M` at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`), baseline Wave-2T (`44e60cae…`):
  - `images=64` (`+2` vs Wave-2T `62`)
  - `kernels=5883` (`+58` vs Wave-2T `5825`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)` — **zero new spills or private-memory kernels**
  - `new_or_changed=[]` (diffing kernel binary/spill records against the Wave-2T baseline set reports no changed existing kernel records; new kernels are additions only)

## Live Card-0 Verification (`/tmp/wave2u_live.json`, log `/tmp/w2u_live.log`)

- **Verdict:** `WAVE2U_LIVE_ALL_PASS` (`all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`).
- **Sections:** `['gqa_v2', 'regression', 'safety', 'topk']`, `effort=low`, `card=0`.
- **Correctness & hygiene across all 22 cases:** `error=null` on `22/22`, `sha_mismatches=[]` on `22/22` (all cases that enforce golden SHAs), `new_gpu_faults=0` on `22/22`, `TOTAL_NEW_GPU_FAULTS=0`. Runner `load_s` range **`7.27–8.32 s`**.

### Regression (`plain_ll` 5/5 golden SHAs, `df2_ll_s3` 3/3 golden SHAs)

- **`plain_ll`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.27 s`): **`5/5` SHA12 exact** (`dfddca5525e4`, `6b8fa94bc693`, `2876ef1b54c0`, `72bbf20b2ce6`, `e3e04cea2f5e`).

| Job | `P` (`tok/s`) | Prefill ms | `D` (`tok/s`) | `n` | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `568.543` | `330.67` | `22.413` | `256` | `dfddca5525e4` |
| `math` | `681.34` | `299.4` | `22.431` | `256` | `6b8fa94bc693` |
| `prose` | `632.089` | `284.8` | `22.434` | `256` | `2876ef1b54c0` |
| `P2048_prose` | `797.905` | `2566.7` | `28.523` | `4` | `72bbf20b2ce6` |
| `P4096_prose` | `781.462` | `5241.5` | `21.07` | `1` (EOS) | `e3e04cea2f5e` |

- **`df2_ll_s3`** (`ctx=8192`, `mode=lossless`, `draft=True`, `spec=3`, `load_s=8.13 s`): **`3/3` SHA12 exact `0-ULP`** — `code` `D=51.673` (`P=557.268`, `dfddca5525e4`), `math` `D=61.329` (`P=655.569`, `6b8fa94bc693`), `prose` `D=40.496` (`P=602.43`, `2876ef1b54c0`).

### Lossless Top-K Parity & Safety

- `Topk SHA comparison vs TOPK=0`: `{'df2_spd_m16': False, 'df2_spd_wide_adapt_112': False, 'df2_bal_m16': False, 'df2_ll_s7_ddtree': True}` — speed/balanced differences are **draft candidate trajectory only** (runner logs them by design; `math` still matches on all three), while Lossless `df2_ll_s7_ddtree` is **`0-ULP` identical on every job (`code`, `math`, `prose`, `math_g128`)** on every ABBA arm.
- **Safety:** `SAFETY ok=True`, `O mode` sequence `0/1/0/2/0` (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`) all **`14e42e803951`**, `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `new_gpu_faults=0`, `TOTAL_NEW_GPU_FAULTS=0`, terminal line `WAVE2U_LIVE_ALL_PASS`.

## Receipt Hygiene

This receipt task wrote only `results/muse-glimmer-1x-wave2u.json`, `results/muse-glimmer-1x-wave2u.md`, and prepended the Wave-2U entry to `CURRENT.md`. **No source or test files were edited, and no `git commit` or `git push` was run.** All GPU servers from the live campaign were started and stopped per-case by `/tmp/run_w2u_live.py` (no resident server left behind).
