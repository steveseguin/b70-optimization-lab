# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2V Receipt

models: opus=fast-sample-splitv kimi=k3.1-pro(q8s8v2-tile-reverted)+k3.2-flash(runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** 4-Kernel 1-Wait Split-V Fused Sampler (`muse_glimmer_sample.hpp`, `B70_MUSE_FAST_SAMPLE=1` default / `=0` rollback, **0 B** extra default VRAM, **100% bit-identical** sampled SHAs) + Track B1 `q8s8v2::tile` FP32 Cache **Reverted** (`-0.42%` to `+0.16%` vs `>=8%` ROI gate) + Folded Carbon/Astra Fixes
- **Base HEAD:** `f569f2a72f7d` (`f569f2a72f7db498426551952b1cc4791e25cf21`, Wave-2U Muse commit) on `main`. All Wave-2V work left **uncommitted** in the working tree (no `git commit` / `git push`).
- **Final binary:** sha256 `cdea2f6b6a5cc7041e56c47df5c8a892437a086f6188bbccf6729a8c53f86358` (`261,241,176` bytes, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical). Baseline Wave-2U binary sha256 `5ce897358ccd0a91e9a2cea47aec3fb0732ae1e670c51bef4ba804dfb374038b`. Build (`/tmp/w2v_build.log`): `Built unified Arcane (/tmp/b70-engine-build/b70_engine) successfully`.
- **Scope:** 3 files: new `arcane/src/models/muse_glimmer_sample.hpp` (`631` lines post-fold), minimal `arcane/src/models/muse_glimmer_graph.hpp` wiring (`git diff --stat`: **`1 file changed, 22 insertions(+), 23 deletions(-)`**, moving `MuseSampleLogits` unchanged into the new header), and new decoupled `arcane/tests/test_muse_2v_sample_gpu.cpp` (`435` lines post-fold, own standalone TU). Track B1 `muse_glimmer_fa2_128.hpp` prototype was cleanly reverted via `git checkout --`.
- **Structured receipt:** [muse-glimmer-1x-wave2v.json](muse-glimmer-1x-wave2v.json) (prior wave: [muse-glimmer-1x-wave2u.md](muse-glimmer-1x-wave2u.md) / [muse-glimmer-1x-wave2u.json](muse-glimmer-1x-wave2u.json)).

## Track A — 4-Kernel 1-Wait Split-V Fused Sampler (Opus 5.6)

- **Files & design:** New `arcane/src/models/muse_glimmer_sample.hpp` (`namespace b70::muse::fsample`) + minimal `muse_glimmer_graph.hpp` call-site wiring. `sampler::sample_rows_1rank` reads row maxima back, then masses/candidates, and scans each row in one work-group (multiple host waits). Here every row is split into tiles of **4096 logits** (`kWg=256`, `kItems=16`, `kMaxTiles=256`, `kMaxRows=32`), and **the host only reads the picks**:
  - **Kernel 0** (only with a repetition penalty or bans): `sampler::ApplyRepPenaltyAndBanKernel`, unchanged.
  - **Kernel 1** (`SplitVRowMaxKernel`): softcap (if nothing ran before it) + tile maximum and live count.
  - **Kernel 2** (`ReduceRowMaxKernel`): maximum of a row across tiles; **the pick itself when greedy**.
  - **Kernel 3** (`SplitVMassAndCandKernel`): integer mass and up to `256` candidates of a tile, or its Gumbel winner (`-29.0f` zero-mass shortcut, `min_p` independently evaluated, `top_k` retains zero-mass candidates).
  - **Kernel 4** (`ResolveAndGumbelKernel`): histogram/radix cutoff + one sort + `host_resolve_from_candidates()` + Gumbel pick.
- **Switch & rollback:** `B70_MUSE_FAST_SAMPLE=1` **default** (`=0`, `off`, or `false` rolls back to the original `sample_rows_1rank` route, read on every call). `B70_MUSE_PINNED_READBACK=0` selects non-pinned `memcpy` readback; `json_active()` bypasses the fast sampler (Muse does not advertise JSON support).
- **0 B extra default VRAM:** all device memory is borrowed from caller workspace `a.up` (64-byte-aligned non-overlapping slices; `3,353,984` bytes at `M=32` before penalty staging) plus the existing `picks_` / `picks_pinned_` buffers. `Pos32` (32 `uint64_t` positions) is passed **by value** with fixed-offset `pick<>` muxes (variable indexing had caused 3 kernels to get private scratch).
- **Pure-`uint64_t` zero-FP64 `top_p_target_u64`:** reproduces `uint64_t(double(total) * double(top_p))` (minimum 1) with both nearest-even roundings done in integer arithmetic (128-bit-style two-word `a*b` product, carry-safe `53`-bit rounding, subnormal/NaN/negative/overflow boundaries; `UINT64_MAX` saturation instead of the reference's UB at `2^64`).
- **Grouped `kFallbackBit` no-double-penalty retry:** a row whose cut lies behind its first 256 tokens returns `kFallbackBit` (`0x80000000u`). Contiguous runs of fallback rows go through one shared `sample_rows_1rank` retry (sharing bisection rounds) with `repetition_penalty=1.0f`, `n_banned=0`, `banned_tokens=nullptr` so penalties/bans applied in Kernel 0 are **never applied twice**.

### Standalone Parity, `top_p_target_u64` Exhaustive Sweep & Spills

- **Decoupled test** (`arcane/tests/test_muse_2v_sample_gpu.cpp`): includes only `muse_glimmer_sample.hpp`, uses synthetic logits only, compares token-by-token against both `sampler::sample_rows_1rank` (GPU) and `sampler::sample_cpu_reference` (CPU). Build **`13 s`** (`real 0m13.273s` in `/tmp/w2v_cc.log`), **26 kernels**.
- **Test zeinfo (`/tmp/w2v_sample_ze.txt`):** `sha256=2f97ed388a1cd2b8b97cab6c78e0edb511cd6aeda95662d158e9a63754d73118`, `images=2`, `kernels=26`, `spills=0`, `private=0`, `thread_buffer=0` (`0/0/0`).
- **Sampler parity run (`/tmp/w2v_sample_run.log`):** `GPU_MUSE_2V_SAMPLE PASS checks=119465 failures=0 fast_calls=3862 fallback_rows=9787 cpu_rows=45156`.
  - Covers `V=1/7/4095/4096/4097/202048` grid, poison logits (leftover logits also bit-identical), greedy/softcap/top-k/min-p/Gumbel/repetition penalty + bans, rollback routes, and exact fallback-count checks.
  - **`top_p_target_u64` (`/tmp/w2v_sample_target.log`):** `GPU_MUSE_2V_SAMPLE PASS checks=10671415605 failures=0` — grid `553,114` pairs (`mismatches cpu=0 gpu=0`) + all **`1,065,353,216` floats in `(0,1]` × 8 totals** + **`2,147,483,648` (`2^31`) random pairs**, **`0` mismatches** (~`10.67B` checks total). (Pre-fold single-binary combined log `/tmp/w2v_par.log` also recorded `GPU_MUSE_2V_SAMPLE PASS checks=10671534567 failures=0 fast_calls=3862 fallback_rows=9787 cpu_rows=45156`.)
  - CPU reference comparison: `45,156` rows, `0` token mismatches; fallback exercised on `9,787` rows including no-double-penalty tests.
- **Syntax checks:** `muse_tu.cpp` syntax passes for G31 and `-DB70_XE_LPG` (LPG check `rc=0`).

### Standalone Cold-Cache Bench (`/tmp/w2v_sample_run.log`, ABBA medians after 128 MiB flush, `V=202048`, old → new µs)

| Setting | `M=1` | `M=16` | `M=32` |
|---|---|---|---|
| Peaked `t.7 p.95` | `533.4 → 92.8` (**`5.75x`**, fallback `0/1`) | `734.1 → 256.9` (**`2.86x`**, `0/16`) | `1206.5 → 453.4` (**`2.66x`**, `0/32`) |
| Peaked `top_k=40` | `517.1 → 85.7` (**`6.03x`**) | `702.7 → 247.6` (**`2.84x`**) | `1133.9 → 443.3` (**`2.56x`**) |
| Peaked `top_k=40 p.95` | `516.1 → 86.4` (**`5.97x`**) | `688.3 → 248.4` (**`2.77x`**) | `1107.4 → 443.8` (**`2.50x`**) |
| Peaked `min_p=.05` | `449.3 → 29.8` (**`15.08x`**) | `538.6 → 125.9` (**`4.28x`**) | `903.2 → 243.7` (**`3.71x`**) |
| Peaked Gumbel | `949.5 → 37.3` (**`25.44x`**) | `1038.6 → 202.8` (**`5.12x`**) | `1410.6 → 381.7` (**`3.70x`**) |
| Peaked greedy + rep | `198.0 → 35.0` (**`5.65x`**) | `281.6 → 136.2` (**`2.07x`**) | `505.8 → 263.9` (**`1.92x`**) |
| Peaked rep + ban `p.95` | `562.3 → 105.8` (**`5.31x`**) | `766.0 → 313.5` (**`2.44x`**) | `1285.2 → 562.6` (**`2.28x`**) |

**Honest slower case (fallback):** rows needing `>256` tokens (broad flat `t.7 p.95` or `k=500`) run the new kernels and then fall back to the old sampler (`fallback 16/16` or `32/32`), costing `~60–264 us` extra on calls already taking `9.1–25.1 ms` (`0.98x–1.00x`, i.e. `<1–3%` relative overhead on those rare broad rows, while peaked rows are `2–25x` faster).

## Live Sampled-Chat ABBA (`/tmp/wave2v_live.json`, `/tmp/w2v_live.log`)

- **Protocol:** ABBA `0 → 1 → 1 → 0` on `B70_MUSE_FAST_SAMPLE`, `ctx=8192`, `kv=f16`, `mode=speed`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, `S temp=0.7 top_p=0.95 seed=42` (`df2_spd_samp_rep` adds `rep=1.15`), `n=256` generated tokens per job. `WAVE2V_LIVE_ALL_PASS`, `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Bit-identical SHAs: `True` on all 4 `sample_abba` groups** (`all_bit_identical=True` for every group; `code`/`math`/`prose` SHA12 identical across all 4 arms of each group, `sha_mismatches=[]` on all 18 cases).

| Group | `fs0` mean D (`tok/s`) | `fs1` mean D (`tok/s`) | Mean D ratio `1/0` | Per-job D ratio `code / math / prose` | `sample_ms` `0→1` (speedup `0/1`) | `pick_ms` `0→1` (speedup `0/1`) | `dec_attn_ms` `0→1` | SHA12 (`code / math / prose`, identical across arms) |
|---|---:|---:|---:|---|---|---|---|---|
| `df2_spd_samp_m16` (`WIDE_TREE=0`, DFlash m16) | `120.2297` | `122.1762` | **`1.0162` (`+1.62%`)** | `1.0175 / 1.0162 / 1.014` | `0.8818 → 0.2038` (**`4.3268x`**) | `0.0632 → 0.003` (**`21.0667x`**) | `1.1457 → 1.156` | `7c026adc1e71 / e8883371362b / 6fa3748b51d7` |
| `df2_spd_wide_samp_115` (`WIDE_TREE=1, WIDE_SAMPLED=1, WIDE_ADAPT=1, RATIO=1.15`) | `120.4673` | `122.4247` | **`1.0162` (`+1.62%`)** | `1.0185 / 1.0155 / 1.0149` | `1.0608 → 0.28` (**`3.7886x`**) | `0.1147 → 0.003` (**`38.2333x`**) | `1.1953 → 1.2097` | `dcd8c51356f9 / 07ad700b8356 / a758cb872c02` |
| `plain_spd_samp_m1` (no draft, M=1 target sampling) | `22.5535` | `22.8927` | **`1.015` (`+1.50%`)** | `1.0151 / 1.0152 / 1.0148` | `0.7478 → 0.105` (**`7.1219x`**) | `0.0102 → 0.003` (**`3.4x`**) | `0.8578 → 0.8618` | `28705152fdd6 / e8883371362b / 8d0ec23f5537` |
| `df2_spd_samp_rep` (`rep=1.15`, repetition penalty + fallback history) | `104.713` | `106.3642` | **`1.0158` (`+1.58%`)** | `1.0176 / 1.0147 / 1.0151` | `0.9313 → 0.263` (**`3.5411x`**) | `0.0642 → 0.003` (**`21.4x`**) | `1.135 → 1.1383` | `d57ef8c148a1 / 5a9829944079 / 3228516ee778` |

Per-job mean decode `tok/s` (`fs0 → fs1`):

- `df2_spd_samp_m16`: code `96.242 → 97.922` (`+1.75%`), math `205.046 → 208.3735` (`+1.62%`), prose `59.401 → 60.233` (`+1.40%`).
- `df2_spd_wide_samp_115`: code `104.9545 → 106.894` (`+1.85%`), math `193.7695 → 196.7655` (`+1.55%`), prose `62.678 → 63.6145` (`+1.49%`).
- `plain_spd_samp_m1`: code `22.541 → 22.8815` (`+1.51%`), math `22.553 → 22.896` (`+1.52%`), prose `22.5665 → 22.9005` (`+1.48%`).
- `df2_spd_samp_rep`: code `106.6595 → 108.5325` (`+1.76%`), math `149.0195 → 151.216` (`+1.47%`), prose `58.46 → 59.344` (`+1.51%`).

Per-job `sample_ms` speedups `0/1`:

- `df2_spd_samp_m16`: code `4.3383x`, math `4.6947x`, prose `3.9954x` (`sample_ms` per-job means `0.8785/0.892/0.875 → 0.2025/0.19/0.219 ms`).
- `df2_spd_wide_samp_115`: code `3.7944x`, math `3.9776x`, prose `3.6076x` (`1.0795/1.064/1.039 → 0.2845/0.2675/0.288 ms`).
- `plain_spd_samp_m1`: code `7.0425x`, math `7.8125x`, prose `6.6106x` (`0.7465/0.75/0.747 → 0.106/0.096/0.113 ms`).
- `df2_spd_samp_rep`: code `3.5703x`, math `3.6562x`, prose `3.4059x` (`0.9265/0.936/0.9315 → 0.2595/0.256/0.2735 ms`).

## Track B1 — `q8s8v2::tile` FP32 Cache Prototype (Kimi K3.1 Pro) — **REVERTED**

- **Idea:** cache four `row(r)` FP32 results in `q8s8v2::tile` (`arcane/src/models/muse_glimmer_fa2_128.hpp`) so the max reduction and quantization reuse them instead of recomputing.
- **Correctness & spills before revert:** bit-identical and spill-free — `gqa` `1643/1643`, `fa2v2` `151/151`, `poison` `1698/1698` (`0` failures; `9` expected pre-launch refusals skipped), benchmarks `5/5`, **total `3497` checks** all passing (`memcmp==0` / `0-ULP`), **zeinfo `0 spills / 0 private / 0 thread-buffer` kernels** (`0/0/0`).
- **Performance ROI gate (`>= +8%` required; positive Δ = faster): FAILED — deltas span `-0.418%` to `+0.160%` (`-0.42%` to `+0.16%`):**

| Workload | Baseline | Prototype | Time Δ |
|---|---:|---:|---:|
| GQA16 `pos=16K` | `145.13 µs`, `61.5 GB/s` | `145.03 µs`, `61.5 GB/s` | **`+0.069%`** |
| GQA16 `pos=32K` | `244.20 µs`, `73.0 GB/s` | `243.81 µs`, `73.1 GB/s` | **`+0.160%`** |
| GQA16 `pos=64K` | `456.94 µs`, `78.0 GB/s` | `458.85 µs`, `77.7 GB/s` | **`−0.418%`** |
| FA2 `pos=16K` | `2832.23 µs`, `3.2 GB/s` | `2833.31 µs`, `3.2 GB/s` | **`−0.038%`** |
| FA2 `pos=64K` | `11549.21 µs`, `3.1 GB/s` | `11580.10 µs`, `3.1 GB/s` | **`−0.267%`** |

- **Cleanup:** all three permitted paths were restored with `git checkout --` (`muse_glimmer_fa2_128.hpp` is clean in `git status`). No `build.sh`, commit, or push was run by that prototype. Source: `/tmp/w2v_kimi_k31_proto.log`.

## Dual Read-Only Audits & Folded Fixes

- **Carbon Pro (`7900a982`):** `FIX-FIRST` (**`P0=0 / P1=0 / P2=1 / P3=4`**).
- **Codex Astra 6.3 `high`** (`gpt-6.3-astra`, `reasoning effort: high`, session `01a2b2e6-618e-7ac3-b793-78eeddec5957`, `/tmp/w2v_astra_audit.log`): `# Verdict — FIX-FIRST` — **`P0: 0 · P1: 1 · P2: 3 · P3: 2`**.
  - Reviewed `/tmp/w2v_diff.patch` (`1107` lines, verified byte-for-byte identical to working-tree diff) read-only (no compilation, GPU runs, or edits).
  - **Passed static review:** `top_p_target_u64` rounding/subnormal/saturation/shift safety and zero-FP64 math (Astra's independent integer simulation matched the reference on `130,300` defined pairs), workspace alignment & non-overlapping slices (`3,353,984` B max Muse workspace before staging), `a.up` liveness, `Pos32` 5-bit indexing, Kernels `0–4` (softcap fusion, penalty order, `-29.0f` skip vs `min_p`, histogram/radix cutoff, overflow & bitonic sort, barriers/SLM), grouped fallback offsets & no-double-penalty, `B70_MUSE_PINNED_READBACK=0` / `B70_MUSE_FAST_SAMPLE=0` / `json_active()` paths, and `git diff --check` clean. Found **no demonstrated token-parity defect** in the normal path.

### Folded Fixes (all in tree and verified by post-fold gates + live run)

1. **Exception drain & buffer lifetime (`Drain` + `got` moved before `softcap_all()` / slow-fast branch — Astra P1 #1):** previously slow fallback submitted `softcap_all()` before constructing `Drain`, and non-pinned `got` was declared after `Drain` (unwinding first). Now `got` is declared alongside `staged` and `Drain` is constructed before both `softcap_all()` and the slow/fast branch so outstanding device work is drained before host buffers unwind.
2. **Skip history staging when `!p.has_rep()`:** avoids penalty-history staging/upload work when repetition penalty is inactive (no-op for `has_rep()==false`).
3. **Overflow-safe staging math + `widest <= INT32_MAX` (`Astra P3 #1`):** staging capacity uses checked multiplication/addition and histories with `widest` window exceeding `INT32_MAX` are rejected before either route, eliminating `size_t` → `uint32_t`/`int32_t` narrowing hazards.
4. **Test FP-conversion UB short-circuit (`Astra P2 #1`):** both exhaustive-check comparisons now read `defined(a,f) && fs::top_p_target_u64(a,f) != sm::top_p_target(a,f)`, so `sm::top_p_target` is never called on `(UINT64_MAX, 1.0f)` (`uint64_t(2^64)` UB); the separate saturation assertion is kept.
5. **RAII USM + local `Drain` guards in test (`Astra P2 #3`):** USM allocations are RAII-owned (no partial-`Rig` leak, allocation results checked) and scope-local `Drain` guards are declared after the host vectors/arrays they protect.
6. **Exact fallback count & `tr.fast` checks (`Astra P2 #2`):** asserts exact fallback counts (`0` fallback for greedy, unrestricted Gumbel, min-p-only and `top_k <= 256`; forced fallback for flat `top_k = 257`; exact mixed resolved/unresolved counts) so universal fallback cannot false-pass; also checks `tr.fast` in benchmark mode.
7. **`p.has_rep()` mirror + unaligned `ws` check + targeted edge coverage:** mirrors `p.has_rep()` penalty condition consistently, validates unaligned `ws` workspace pointers (rejecting unaligned base and accepting exact-size aligned workspace while refusing 1-byte-short workspace), and covers softcap `20.0f` / disabled softcap / `pre_scale == 1.0f`, `256` vs `257` tiles, `top_k` `255/257`, adjacent top-p boundaries, and all-banned rows.

## Spill & Binary Gates (`/tmp/w2v_zeinfo.json`)

- **Binary sha256:** `cdea2f6b6a5cc7041e56c47df5c8a892437a086f6188bbccf6729a8c53f86358` (both `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`); **baseline Wave-2U sha256:** `5ce897358ccd0a91e9a2cea47aec3fb0732ae1e670c51bef4ba804dfb374038b`.
  - `images=64` (`+0` vs Wave-2U `64`)
  - `kernels=5892` (`+9` vs Wave-2U `5883`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)` — **zero new spills, private-memory, or thread-buffer kernels**
  - `new_or_changed=[]` (no existing kernel record changed)
- Standalone test binary (`/tmp/w2v_sample_ze.txt`): `kernels=26`, `spills=0`, `private=0`, `thread_buffer=0`.

## Live Regression, Safety & Load Times

- **Verdict:** `WAVE2V_LIVE_ALL_PASS` (`all_pass=true`, `failures=[]`, `sections=['regression', 'safety', 'sample_abba']`, `effort=low`, `card=0`).
- **Hygiene across all 18 cases:** `error=null` on `18/18`, `sha_mismatches=[]` on `18/18`, `new_gpu_faults=0` on `18/18`, **`TOTAL_NEW_GPU_FAULTS=0`**. Runner `load_s` range **`7.22–8.37 s`** (`plain_spd_samp_m1` arms `7.22–7.29 s`, `plain_ll` `7.23 s`, `df2_ll_s3` `8.22 s`).

### Regression (`plain_ll` `5/5`, `df2_ll_s3` `3/3` golden SHAs)

- **`plain_ll`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.23 s`): **`plain_ll_sha_pass='5/5'`**, `plain_ll_ok=true`.

| Job | `P` (`tok/s`) | Prefill ms | `D` (`tok/s`) | `n` | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `566.9` | `331.6` | `22.421` | `256` | `dfddca5525e4` |
| `math` | `679.6` | `300.2` | `22.431` | `256` | `6b8fa94bc693` |
| `prose` | `633.8` | `284.0` | `22.436` | `256` | `2876ef1b54c0` |
| `P2048_prose` | `798.7` | `2564.3` | `28.502` | `4` | `72bbf20b2ce6` |
| `P4096_prose` | `782.0` | `5237.6` | `21.030` | `1` (EOS) | `e3e04cea2f5e` |

- **`df2_ll_s3`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=True`, `spec=3`, `load_s=8.22 s`): **`df2_ll_s3_sha_pass='3/3'`**, `df2_ll_s3_ok=true` — `code` `P=559.4` (`336.1 ms`) `D=51.662` `dfddca5525e4`, `math` `P=655.0` (`311.4 ms`) `D=61.315` `6b8fa94bc693`, `prose` `P=600.2` (`299.9 ms`) `D=40.504` `2876ef1b54c0`. All three match the `plain_ll` golden SHAs (`0-ULP` Lossless preserved with `B70_MUSE_FAST_SAMPLE=1` default on).

### Safety

- `SAFETY ok=True`, `O mode` sequence `0/1/0/2/0` (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`) all **`14e42e803951`**, `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `new_gpu_faults=0`, `TOTAL_NEW_GPU_FAULTS=0`, terminal log line `WAVE2V_LIVE_ALL_PASS`.

## Env Knobs & Defaults Summary

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_FAST_SAMPLE` | `1` (fused Split-V sampler ON, **0 B** extra default VRAM, bit-identical sampled tokens, Lossless untouched) | `=0` (or `off` / `false`) selects original `sampler::sample_rows_1rank` route |
| `B70_MUSE_PINNED_READBACK` | enabled (pinned `picks_pinned_` readback) | `=0` uses non-pinned `memcpy` readback route (parity-tested) |
| `B70_MUSE_DF2_HEAD_TOPK` (Wave-2U) | `0` unchanged | Opt-in `=1` unchanged |
| `B70_MUSE_GQA16_Q8_S8_V2` (Wave-2U) | `1` unchanged | `=0` unchanged |

## Receipt Hygiene

This receipt task wrote only `results/muse-glimmer-1x-wave2v.json`, `results/muse-glimmer-1x-wave2v.md`, and prepended the Wave-2V entry to `CURRENT.md` (leaving Wave-32 and Wave-2U and all older entries byte-for-byte intact). **No source or test files were edited, and no `git commit` or `git push` was run.** Live GPU jobs ran per-case via the runner and stopped after measurement (no resident server left behind).
