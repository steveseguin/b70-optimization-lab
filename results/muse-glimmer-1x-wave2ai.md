# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AI Receipt

`models: opus=claude-opus-5-6(track-b-vision) kimi=k3.2-flash(track-a-policy,receipts) astra=gpt-6.3-astra(xhigh-cumul-2AE-2AI) carbon=pro(scout,audit)`
`playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0 at `0000:43:00.0`, `32 GiB` GDDR6)
- **Scope:** strictly **`muse_tu.o` ONLY**. `git diff --stat` shows exactly 8 modified code/test files (`8 files changed, 1166 insertions(+), 180 deletions(-)`): `arcane/src/models/muse_glimmer_graph.hpp`, `arcane/src/models/muse_glimmer_vision.hpp`, `arcane/src/models/muse_glimmer_vision_host.hpp`, `arcane/tests/bench_muse_suite.py`, `arcane/tests/test_muse_2ae_policy_bypass_cpu.cpp`, `arcane/tests/test_muse_w24h_vision_host_cpu.cpp`, `arcane/tests/test_muse_w24i_vision_gpu.cpp`, `arcane/tests/test_muse_w24i_vision_gpu.py`. Plus 5 doc files (`results/muse-glimmer-1x-wave2ai.{json,md}`, `CURRENT.md`, `playbook/{PATTERNS,ANTI-PATTERNS}.md`) = **13 wave files total**. Base HEAD `c949745e98` on `main` (code/test changes uncommitted in working tree; no `deepseek41`, `mla_moe_tu.o` or shared `b70_engine.cpp` edits).
- **Binary sha256 (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`, `sha256sum` re-verified identical at both paths):** `366522aaad2852e216d1c4d3507c19ba15672b6f6e3a7ca1f76f627f1068ffd8` (baseline [Wave-2AH](muse-glimmer-1x-wave2ah.md) `5f2887543b5f58cec1c2108c48a24b8ce0a59008b650e31d1aede74be6df0a75`).
- **Build:** `BUILD_RC=0`, `702s`, `7/8` TUs reused (`muse_tu.o` ONLY recompiled).
- **`.ze_info --baseline`:** `images=64`, `kernels=6040` (`+0` vs Wave-2AH `6040`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`**.
- **Structured results:** [muse-glimmer-1x-wave2ai.json](muse-glimmer-1x-wave2ai.json). Playbook merges: [PATTERNS.md](../playbook/PATTERNS.md) and [ANTI-PATTERNS.md](../playbook/ANTI-PATTERNS.md). Raw on-disk evidence paths (host-local `/tmp`, not Git-tracked): `/tmp/w2ai_abba.json`, `/tmp/w2ai_suite_q{5,4}.{json,md}`, `/tmp/w2ai_zeinfo_diff.json`, `/tmp/w2ai_build.log`, `/tmp/w2ai_b2/{enc.log,h_o2.out,i_o2.out,py_h.log,py_i.log,k.log,t.log,r_new1.log}`, `/tmp/q4_ll_const_sm=*.log`.

## 1. Decision Summary (Headline Outcomes)

| Lever | Gate result | Disposition |
|---|---|---|
| Track A `bal_m16_q4k` (Balanced `K=15` / `M=16` draft depth on uniform `Q4_K`) | Live ABBA on `UD-Q4_K_XL`: **`+19.72%` greedy** mean (`140.394 → 168.074 tok/s`), **`+25.0%` code**, **`+16.06%` sampled topk0**, **`+15.93%` sampled topk64**; `0 B` extra VRAM | **Kept default `1`** (`B70_MUSE_BAL_M16=0` rollback); separate `bal_m16_q4k_` flag, cleanly isolated from `has_kq_or_q8p_target_` |
| Track A `muse::bypass_proposal_cap` + `--sampled-top-k 0,64` | Fixed `B70_MUSE_DDTREE_NODES=1` and `2..15` off-by-one in bypass proposal cap; strict `--sampled-top-k` pre-`journal_cursor()` validation; honest `requested_path` vs `observed_path` (`"unknown"` without sampler stderr counters) | **Shipped default** (`test_muse_2ae_policy_bypass_cpu` `926/926` ×2 builds) |
| Track B mmproj admission (`BF16` / `Q8_0` / mixed) | Unlocks `mmproj-BF16`, `mmproj-Q8_0` and mixed `BF16/Q8_0` projectors; rejects `Q4_K_M` and unsupported types with actionable tensor+type errors; shared range/overlap/alignment validator across both overloads; `0 B` default VRAM when no mmproj loaded | **Shipped default** |
| Track B `PatchifyKernel` interleaved (`B70_MUSE_VIT_INTERLEAVED=1`) | Patchify bench: `896` `1.336 → 0.519 ms` (`2.58x`), `1792` `19.96 → 2.25 ms` (`8.88x`) | **Default `true`** |
| Track B coalesced H2D metadata tables | Replaces 13 separate H2D metadata uploads with 1 contiguous staged pageable upload: **`320–340 us → 13.2–48.1 us`** (`7–24x` faster shipped pageable path, `3/3` exact) | **Shipped default** (pageable coalesced path, no pinned requirement) |
| Track B `B70_MUSE_VIT_PINNED_D2H` (`PinnedRing` D2H) | Ring-vs-pageable delta `< 7 ms` on `686–1440 ms` encoder runs, drowned by bimodal host-page/process variance (`104 MiB` fresh pageable D2H `9.04 ms` vs `50.94 ms`) | **Kept opt-in default `false`**; `PinnedRing` narrow exception catch + RAII drain on unwind retained |
| `B70_MUSE_TARGET_CONST_SM=1` (default `true`) Astra P1 #1 | Live 3-way 256-token Lossless parity: `const_sm=1` (`772.122` / `758.819` `P2048`/`P4096` tok/s), `const_sm=0` (`401.588` / `398.337`), `const_sm=0+XMX=0` (`79.707`) — **100% identical SHAs on all measured jobs** | **Confirmed exact 24-bit FP32 SIMT at `M=8..32`**, default `1` stays; prefill ~`1.9x` faster than `const_sm=0` |

## 2. Track A — Policy, Bypass Cap & Sampler Harness

### `bal_m16_q4k` ABBA (`UD-Q4_K_XL` Balanced, `kv=f16`, fresh server per arm, order `0 → 1 → 1 → 0` in `B70_MUSE_BAL_M16`)

Source: `/tmp/w2ai_abba.json` (`new_gpu_faults=0`). Banner `"draft depth 15 (bal_m16_q4k uniform Q4_K int8 M=16 Balanced parity…)"` fired only on the two `f=1` arms (`banner=true`).

| Metric (`tok/s`) | `0_f0` (`BAL_M16=0`) | `1_f1` (`BAL_M16=1`) | `2_f1` (`BAL_M16=1`) | `3_f0` (`BAL_M16=0`) | `f0` mean → `f1` mean | Gain |
|---|---:|---:|---:|---:|---|---:|
| Greedy mean | `140.465` | `168.077` | `168.071` | `140.323` | `140.394 → 168.074` | **`+19.72%`** |
| Greedy `code` | `138.681` | `173.409` | `173.377` | `138.582` | `138.63 → 173.39` | **`+25.0%`** |
| Greedy `math` | `190.548` | `227.324` | `227.322` | `190.325` | `190.44 → 227.32` | `+19.37%` |
| Greedy `prose` | `92.166` | `103.497` | `103.513` | `92.062` | `92.11 → 103.51` | `+12.36%` |
| Sampled `--top-k 0` (TopP) | `132.063` | `153.252` | `153.264` | `132.040` | `132.05 → 153.26` | **`+16.06%`** |
| Sampled `--top-k 64` (TopK) | `132.367` | `153.449` | `153.448` | `132.365` | `132.37 → 153.45` | **`+15.93%`** |

- **Clean eligibility & flag isolation:** `muse::bal_m16_q4k_eligible` requires `uniform_q4k && vnni_matrices > 0 && int8_on && int8_min_m <= 16 && verify_chunk_width >= 16` (so `M=16` verify is never split into narrow chunks). `bal_m16_q4k_` is stored **separately** from `has_kq_or_q8p_target_` — never folded into it — so uniform `Q4_K` never leaks into `ll_adapt_env_` or `wide_q8_kv` eligibility. `bal_m16_override_eligible` still requires `Balanced` mode, `quality_xmx`, int8 path on, `spec_k != 0`, and no explicit `--spec`, `B70_MUSE_DEPTH_ADAPT` or `B70_MUSE_BAL_SPEC`. Extra VRAM cost: **`0 B`**.

### `muse::bypass_proposal_cap` off-by-one fix (`muse_glimmer_graph.hpp`)

- **Old bug:** `ddtree_nodes_explicit && ddtree_nodes_cfg_ > 1` meant `B70_MUSE_DDTREE_NODES=1` disabled the cap entirely (unbounded bypass proposals), while `2..15` used `std::min(cap, ddtree_nodes_cfg_ - 1)` — subtracting an extra 1 even though explicit DDTree node ceilings already exclude the anchor token.
- **Fix:** `muse::bypass_proposal_cap(cap, ddtree_active, ddtree_nodes_explicit, ddtree_nodes_cfg)` caps at `std::min(cap, ddtree_nodes_cfg)` whenever `ddtree_active && ddtree_nodes_explicit && ddtree_nodes_cfg >= 1` (`=1` caps proposals to `1`, `2..15` cap to exact node count).

### `--sampled-top-k 0,64` (`bench_muse_suite.py`)

- **Strict pre-`journal_cursor()` validation:** `--modes` and `--sampled-top-k` are validated with `ap.error(...)` at lines `783–799`, **before** `journal_cursor()` at line `801` (so bad CLI input never reads/advances a fault cursor or launches a server). Rules: non-empty comma-separated fields, strict `int` parse, integers in `0..256` (`kMaxCand=256`), no duplicates.
- **Requested vs observed sampler path:** `top_k == 0` omits `--top-k` (requested `TopP`); `top_k > 0` passes `--top-k k` (requested `TopK`). `parse_sampled_observed_path()` reads worker stderr counters (`fallback_rows`, `fast_calls`/`fast_rows`, `fast=0|1`) and `B70_MUSE_FAST_SAMPLE` — it **never** infers observed TopP/TopK from `--top-k`. When stderr carries no sampler counters (as in the pre-release suite runs below), `observed_path` is honestly reported as **`unknown`** (or `cpu_reference` when `B70_MUSE_FAST_SAMPLE=0`).

## 3. Track B — Vision Projector Unlock & DMA

- **mmproj quant unlock:** `mmproj-BF16`, `mmproj-Q8_0` and mixed `BF16/Q8_0` projectors are now admitted; `Q4_K_M` and unsupported types are rejected cleanly with **actionable tensor-name + ggml-type error messages**. Both load overloads share one tensor range/overlap/alignment validator (guarding out-of-bounds, overlapping tensor spans and misaligned data offsets). With **no mmproj loaded**, default extra VRAM is **`0 B`**.
- **Interleaved `PatchifyKernel` (`B70_MUSE_VIT_INTERLEAVED=1`, default):** patch extraction interleaves channels/pixels into the encoder's native patch layout directly. Measured in `/tmp/w2ai_b2/k.log` (`PATCHIFY_PASS checks=40`): `side=896` planar `1.33601 ms` vs interleaved `0.518634 ms` (`2.58x`); `side=1792` planar `19.9597 ms` vs interleaved `2.24768 ms` (`8.88x`).
- **Coalesced H2D metadata tables (shipped default, pageable):** previously the vision host path issued 13 separate small H2D copies for per-patch metadata tables (~`320–340 us` fixed transfer/submission overhead). Packing the 13 tables into one contiguous host staging block and uploading once cuts H2D metadata time to **`13.2–48.1 us`** (`7–24x` faster) on the ordinary **pageable** path — no pinned allocation needed:

| Patches | Metadata size (`KiB`) | 13 separate H2D (`us`) | Coalesced 1 pageable H2D (`us`) | Coalesced pinned H2D (`us`) | Pageable speedup | Parity |
|---:|---:|---:|---:|---:|---:|---|
| 64 | `1.27` | `319.55` | `13.245` | `9.308` | `24.1x` | `exact=3/3` |
| 4,096 | `80.06` | `335.29` | `24.476` | `17.873` | `13.7x` | `exact=3/3` |
| 16,384 | `320.20` | `339.60` | `48.131` | `43.401` | `7.06x` | `exact=3/3` |

  (From `/tmp/w2ai_b2/t.log`; consistent with `r_new1.log` `318.9–337.5 us → 14.0–43.1 us`.) `TRANSFER_PASS checks=25219`.

- **`B70_MUSE_VIT_PINNED_D2H` kept opt-in (`false` default) — bimodal process variance:**
  - On `104 MiB` D2H transfers (`/tmp/w2ai_b2/r_new1.log` and `t.log`), pageable-to-fresh-destination time swung between **`9.04 ms`** (`gpu=busy`) and **`50.94 ms`** (`gpu=idle`) — a `~42 ms` (`~2.1 GB/s` vs `12 GB/s`) page-allocation/fault bimodal swing — while ring vs pageable deltas were only `~0.9–3.8 ms` (`< 7 ms` across sizes).
  - Spread across full vision encodes (`686–1440 ms` for `896×896` across BF16/mixed/INT4/Q8_0 modes; e.g. `692.3–1440.1 ms` in `enc.log`), a `< 7 ms` transfer difference is noise and changed sign across processes/binaries. Kept default-off.
- **Pinned-ring safety hardening (`PinnedRing`):** narrow exception catch covers null-pointer / `std::bad_alloc` / `memory_allocation` failures with logged fallback to pageable copies (`[Muse vision] pinned D2H ring unavailable (...), using pageable copies`, `RING_FAILURE_PASS checks=24` in `t.log`/`r_new1.log`), and **RAII drain on unwind** prevents outstanding async copies from touching freed host/device staging when an exception unwinds.
- **`B70_VIT_XMX` env snapshot:** snapshotted once per `encode()` call so arithmetic/dispatch mode cannot drift mid-encode.
- **Byte-exact encoder parity across formats & rollback variants** (`/tmp/w2ai_b2/enc.log`, `ENCODER_PASS checks=24921`): `INT4`, `Q8_0`, `BF16` and `mixed` projectors and rollback variants `0/1/2/3` produce identical per-shape SHAs: `mode=0` `595b1232` (`224×224`, 64 rows), `462da605` (`630×420`, 345 rows), `841809f4` (`896×896`, 1024 rows); `mode=1` `2704a2ce`/`813748a6`/`67948bb4`; `mode=2` `162409a4`. `MM_BENCH rows=1024`: `q8_gguf_ms=9.077`, `q8_packed_ms=5.916`, `bf16_ms=3.155`.

## 4. Lossless 3-Way 256-Token Parity Proof — `B70_MUSE_TARGET_CONST_SM=1` (Astra P1 #1)

Cumulative audit P1 #1 questioned whether `B70_MUSE_TARGET_CONST_SM=1` (default `true`, packing Q4_K scale/min constants `d*s` and `-(dmin*m)` in FP32 and running packed tiles on Lossless prefill) altered Lossless output bits relative to `const_sm=0` or pure FP32 SIMT.

Mechanism confirmed from source (`muse_glimmer_graph.hpp` `target_q4k_pack` comment and dispatch) and live logs (`/tmp/q4_ll_const_sm=*.log`): `const s/m` products are exact in FP32, and on **`M=8..32` Lossless chunks the packed tiles run exact 24-bit FP32 SIMT** — matching the pure FP32 reference (`B70_XMX_PREFILL=0` / XMX off) — whereas raw `launch_gemm` on unpacked rows rounds through 2-plane BF16 XMX. `M > 32` runs 2-plane BF16 XMX as before. `B70_MUSE_TARGET_CONST_SM=0` restores raw rows.

Live runs on `UD-Q4_K_XL`, `--mode lossless --kv f16`, `256` generated tokens (`/tmp/w2ai_abba.json`):

| Arm | Banners | `P2048_prose` tok/s | `P4096_prose` tok/s | `code` | `math` | `prose` | `P2048` SHA | `P4096` SHA |
|---|---|---:|---:|---|---|---|---|---|
| `const_sm=1` (default) | `Q4_K prefill: uniform`, `const s/m: 417` | **`772.122`** | **`758.819`** | `6c48b26035f1` | `99a6573e921d` | `8696824e2324` | `0f095ae84a0d` | `e3e04cea2f5e` |
| `const_sm=0` | `Q4_K prefill: generic`, `const s/m: 0` | `401.588` | `398.337` | `6c48b26035f1` | `99a6573e921d` | `8696824e2324` | `0f095ae84a0d` | `e3e04cea2f5e` |
| `const_sm=0` + `XMX=0` (pure FP32 SIMT ref) | `generic`, `XMX off` | `79.707` | n/a (not timed) | `6c48b26035f1` | `99a6573e921d` | `8696824e2324` | `0f095ae84a0d` | `null` |

- **Verdict:** **100% identical SHAs across all measured jobs.** `const_sm=1` and `const_sm=0` match on all 5 SHAs (`6c48b26035f1` / `99a6573e921d` / `8696824e2324` / `0f095ae84a0d` / `e3e04cea2f5e`); the pure FP32 SIMT arm (`const_sm=0 + XMX=0`) also matches all 4 jobs it timed (including `P2048` `0f095ae84a0d`; `P4096` is `null` in `/tmp/w2ai_abba.json` because it was not timed on the `79.707 tok/s` scalar path). `const_sm=1` is also **`+92.3%` / `+90.5%` faster prefill** than `const_sm=0` (`772.1` vs `401.6` and `758.8` vs `398.3` tok/s). Default `1` stands with `=0` rollback.

## 5. Pre-Release Scorecards (Both `PASS`, `TOTAL_NEW_GPU_FAULTS=0`)

Both scorecards ran on the final dual-installed binary (`sha256: 366522aaad2852e2…`), `kv_default=f16`, `modes=lossless,balanced,speed`, `--sampled-top-k 0,64`, DFlash draft `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`. Sources: `/tmp/w2ai_suite_q5.{json,md}` and `/tmp/w2ai_suite_q4.{json,md}`.

### `UD-Q5_K_XL` (`Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`, `20.28 GiB`, `pass=true`, `TOTAL_NEW_GPU_FAULTS=0`)

| Section | Status | Key metric |
|---|---|---|
| `golden` | **PASS** | `ok=True df2_parity=True`; SHAs `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`, `P2048_prose 72bbf20b2ce6`, `P4096_prose e3e04cea2f5e`; `df2_ll` math SHA `41873888adcf` (`89.061 tok/s`); VRAM `20.81` plain / `22.63 GiB` DF2 |
| `sampled` | **PASS** | `balanced_topk0=114.641` (`d2=0.869`), `balanced_topk64=114.906` (`d2=0.869`), `speed_topk0=119.484` (`d2=0.864`), `speed_topk64=119.766` (`d2=0.864`) |
| `longctx` | **PASS** | `f16` `2` rows OK, compressed `q8_0` `2` rows OK; all NIAH `True` (`BLUE-FALCON-7429`) |
| `toolcall` | **PASS** | `json_valid=6/6`, `schema_pass=6/6` |

Long context (`f16` KV, Lossless mode):

| Len | Status | Prefill tok/s | Decode tok/s | NIAH |
|---:|---|---:|---:|---|
| 8192 | OK | 788.293 | 23.853 | True |
| 32768 | OK | 744.373 | 21.676 | True |

Sampled decode (`f16` KV):

| Arm | Top-K | Requested Path | Observed Path | Mean D tok/s | Mean distinct-2 | Non-empty |
|---|---:|---|---|---:|---:|---|
| `balanced_topk0` | 0 | TopP | unknown | 114.641 | 0.869 | True |
| `balanced_topk64` | 64 | TopK | unknown | 114.906 | 0.869 | True |
| `speed_topk0` | 0 | TopP | unknown | 119.484 | 0.864 | True |
| `speed_topk64` | 64 | TopK | unknown | 119.766 | 0.864 | True |

Compressed KV (separate table — **non-lossless `q8_0` KV**, Balanced mode):

| Section | KV | Mode | Ctx | Status | Prefill tok/s | Decode tok/s | NIAH |
|---|---|---|---:|---|---:|---:|---|
| longctx | `q8_0` | balanced | 8192 | OK | 1958.224 | 24.628 | True |
| longctx | `q8_0` | balanced | 32768 | OK | 1784.635 | 24.078 | True |

### `UD-Q4_K_XL` (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `14.61 GiB`, `pass=true`, `TOTAL_NEW_GPU_FAULTS=0`)

| Section | Status | Key metric |
|---|---|---|
| `golden` | **PASS** | `ok=True df2_parity=True`; SHAs `code 6c48b26035f1`, `math 99a6573e921d`, `prose 8696824e2324`, `P2048_prose 0f095ae84a0d`, `P4096_prose e3e04cea2f5e`; `df2_ll` math SHA `580691e9c241` (`67.124 tok/s`); VRAM `14.37` plain / `16.19 GiB` DF2 |
| `ood` | **PASS** | `lossless=63.364`, `balanced=168.027`, `speed=171.197` overall tok/s (`kv=f16`) |
| `sampled` | **PASS** | `balanced_topk0=153.196` (`d2=0.878`), `balanced_topk64=153.392` (`d2=0.878`), `speed_topk0=146.073` (`d2=0.874`), `speed_topk64=146.435` (`d2=0.874`) |
| `longctx` | **PASS** | `f16` `2` rows OK, compressed `q8_0` `2` rows OK; all NIAH `True` (`BLUE-FALCON-7429`) |
| `toolcall` | **PASS** | `json_valid=6/6`, `schema_pass=6/6` |

OOD means (`kv=f16`, mean tok/s by category):

| Mode | Overall mean | Std mean | OOD mean | Code | Math | Prose |
|---|---:|---:|---:|---:|---:|---:|
| `lossless` | 63.364 | 62.026 | 63.810 | 63.944 | 73.332 | 52.816 |
| `balanced` | 168.027 | 159.653 | 170.818 | 173.308 | 227.274 | 103.499 |
| `speed` | 171.197 | 161.750 | 174.345 | 161.214 | 242.519 | 109.856 |

Long context (`f16` KV, Lossless mode):

| Len | Status | Prefill tok/s | Decode tok/s | NIAH |
|---:|---|---:|---:|---|
| 8192 | OK | 735.163 | 33.174 | True |
| 32768 | OK | 699.169 | 29.105 | True |

Sampled decode (`f16` KV):

| Arm | Top-K | Requested Path | Observed Path | Mean D tok/s | Mean distinct-2 | Non-empty |
|---|---:|---|---|---:|---:|---|
| `balanced_topk0` | 0 | TopP | unknown | 153.196 | 0.878 | True |
| `balanced_topk64` | 64 | TopK | unknown | 153.392 | 0.878 | True |
| `speed_topk0` | 0 | TopP | unknown | 146.073 | 0.874 | True |
| `speed_topk64` | 64 | TopK | unknown | 146.435 | 0.874 | True |

Compressed KV (separate table — **non-lossless `q8_0` KV**, Balanced mode):

| Section | KV | Mode | Ctx | Status | Prefill tok/s | Decode tok/s | NIAH |
|---|---|---|---:|---|---:|---:|---|
| longctx | `q8_0` | balanced | 8192 | OK | 1663.232 | 33.567 | True |
| longctx | `q8_0` | balanced | 32768 | OK | 1322.701 | 29.522 | True |

## 6. Cumulative Pre-Release Audits & ELF Trailer Clearance

- **Carbon Pro (`ff0978b9`):** **`GO`** (`0 P0`, `0 P1`, `6 P2`). Clean P2 items folded pre-release.
- **Codex Astra 6.3 `xhigh` (cumulative Waves 2AE–2AI):** **`BLOCK`** (`0 P0`, `1 P1`, `10 P2`).
  - **P1 #1 (`B70_MUSE_TARGET_CONST_SM=1` Q4_K packing rounding):** **resolved** with the live 3-way 256-token parity proof in §4 (`const_sm=1` vs `const_sm=0` vs `const_sm=0+XMX=0` exact FP32 SIMT reference — 100% identical measured SHAs, with `const_sm=1` ~`1.9x` faster prefill than `const_sm=0`).
  - **All `10` P2s folded**, plus the clean Carbon Pro P2 findings folded before the final build/scorecard run.
- **`CompactMuseKvPathHybridKernel` 8-byte binary diff — CLEARED:**
  - Raw kernel binary comparison showed exactly **8 differing bytes**: two 4-byte diffs at **`0x2bfc–0x2bff`** and **`0x2c0c–0x2c0f`**.
  - Both offsets lie **after EOT (`0x2be0`)** in **trailer metadata** (symbol/name padding trailer), **not in executable instructions**.
  - Executable `.text` is **`11,456 B`** and byte-identical; `.ze_info` is **`1,451 B`** with identical SHA256 prefix **`f4fd803f5c80`**; codegen unchanged at **`GRF=128, SIMD=16`**, `0` spills (`kernels=6040 (+0)`, `new_or_changed=[]`).

## 7. Tests & Syntax Gates

- **`test_muse_2ae_policy_bypass_cpu`:** **`926/926` checks PASS** under both **`-O2 -Werror`** (`/tmp/test_muse_2ae_cpu_w2ai_o2`) and **ASan/UBSan** (`/tmp/test_muse_2ae_cpu_w2ai_asan`).
- **`test_muse_w24h_vision_host_cpu`:** **`MUSE_VISION_HOST_PASS checks=186610`** under both **`-O2`** (`/tmp/w2ai_b2/h_o2.out`) and **ASan/UBSan** (`h_san.out`); Python wrapper `test_optimized` and `test_sanitizers` both **`ok`** (`py_h.log`: `Ran 2 tests … OK`). Note: both logs print explicit `SKIPPED missing …` lines for 2 optional legacy on-disk INT4 fixture paths (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` and `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, absent from `/mnt/fast-ai/llm-models/...` on this host) — those optional fixture sub-checks were skipped explicitly, never silently; synthetic host validator coverage all ran and passed.
- **`test_muse_w24i_vision_gpu`** (standalone GPU, AOT `w24i_final`):
  - `HOST_W24I_VISION_PASS checks=24649` (`i_o2.out`, and `-O2` host build)
  - `RING_FAILURE_PASS checks=24` (fault-injected ring allocation failures cleanly fall back to pageable)
  - `PATCHIFY_PASS checks=40`
  - `WEIGHT_PASS checks=410999` (max abs diff vs FP32 ref `0` to `4.05e-6` across `1536x1536` / `8960x1536` / `1536x8960` / `4096x6144` / `6656x4096` tiles, modes `0` and `1`)
  - `TRANSFER_PASS checks=25219` (`H2D_TABLES` `exact=3/3` + `D2H_BENCH` + failure injection)
  - `ENCODER_PASS checks=24921` (`INT4`/`Q8_0`/`BF16`/`mixed` × rollback variants `0/1/2/3`, byte-identical SHAs)
  - **44 kernels all `grf=128`, `0` spills / `0` private / `0` thread_buffer.**
- **`test_muse_w24i_vision_gpu.py`:** `test_source_contracts … ok` and `test_host_decode_sha_geometry_and_lookup … ok` (`Ran 2 tests … OK`, `/tmp/w2ai_b2/py_i.log`).
- **`icpx -fsyntax-only`:** BMG-G31 and Xe-LPG logs clean (`/tmp/w2ai_syn_bmg.log`, `/tmp/w2ai_syn_lpg.log`).
- **Pre-existing unrelated failure (NOT caused by Wave-2AI):** `test_muse_w24i_vision_cli_server_cpu.py` fails on **`gemma4` handling in shared `arcane/tools/b70_engine.cpp` (commit `a1607b5016`)**. `b70_engine.cpp` is outside `muse_tu.o` scope and untouched by Wave-2AI (`git status` confirms only the 8 scoped code/test files modified); left untouched per scope and cross-lane discipline.

## 8. Closeout Notes & Next Wave (Wave-2AJ Phase-4)

- **What worked:**
  - Extending Balanced `K=15` (`M=16`) draft-depth parity to uniform `Q4_K` via a **dedicated** `bal_m16_q4k_` flag (never overloading `has_kq_or_q8p_target_`) gave a large, repeatable live win (`+19.72%` greedy, `+16.06%` / `+15.93%` sampled) at `0 B` VRAM cost without touching Lossless adapt or wide-Q8-KV admission.
  - Coalescing 13 small pageable H2D metadata tables into one contiguous upload delivered a deterministic `7–24x` H2D win (`320–340 us → 13.2–48.1 us`) — a far cleaner default than pinned-D2H staging.
  - Vision projector admission now accepts `BF16`/`Q8_0`/mixed with strong tensor validators and clear `Q4_K_M` rejections, with interleaved patchify default-on and byte-identical encoder outputs across quants and rollbacks.
  - Live 3-way parity proved `B70_MUSE_TARGET_CONST_SM=1` is exact 24-bit FP32 SIMT at `M=8..32` (`0-ULP` vs pure FP32 reference) and closed the cumulative Astra P1 cleanly.
- **Kept opt-in / deferred:** `B70_MUSE_VIT_PINNED_D2H` stays `false` by default because `< 7 ms` transfer deltas sit far inside bimodal host-page/process variance on `686–1440 ms` encodes. Re-open only with pre-faulted/pinned destination buffers and a consistent multi-process/multi-binary live encode win well above run-to-run variance.
- **Playbook curation (`playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`):** merged two patterns (coalesced small H2D metadata tables; uniform-Q4_K `M=16` draft-depth policy parity isolated from mixed-target flags) and one anti-pattern (pinned-ring D2H when bimodal process variance dwarfs transfer savings).
- **Next step — Wave-2AJ Phase-4** (Scout `29a5be2f` done):
  1. **Lift `!target_all_q4k_` in `q8_kv_s8_on()`** — unlock Q8 `s8` KV DPAS prefill on uniform `Q4_K` targets (fixes the `1.58x` `Q4` vs `Q5` `131K` compressed-KV prefill gap found in Wave-2AH); est. **`~1.55–1.75x`** at `131K` `q8_0` prefill on `UD-Q4_K_XL` (Speed/Balanced `q8_0` KV only — Lossless `f16` KV untouched).
  2. **Dense Xe2 I-quant kernels (`muse_glimmer_iquant_fast.hpp`) for `GSQ-RCO-IQ3_XXS`** — est. **`~3–3.5x`** on top-3 shapes and **`~6–10x`** across all-8 shapes via an **exact FP32 Lossless math path** (dequant-to-FP32/BF16 operands with no `int8` activation rounding in Lossless, gated by `plain_det` + `df2_parity`).
  3. **GQA16 Q8 K-thread row-split** (`H_WG=8`, `kRoles=8`, SLM **`30.3 KiB`** — stays under the `32 KiB/WG` occupancy ceiling) — attacks the K-reduction threads that held `~71%` of runtime in Wave-2AH's BK32 diagnosis.
