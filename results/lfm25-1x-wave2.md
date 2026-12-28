# Wave-LFM2 — `LFM2.5-24B-A2B-Q8_0` / `LFM2.5-2.6B-Q8_0` `HD=64` Attention (`lfm3_attn_hd64.hpp`) Receipt

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), **Card 0** only
- **Generated / Git:** `2026-12-28T03:26:51.203432+00:00` (JSON) · `git_head = 2581131ed08e`
- **Result JSON:** [results/lfm25-1x-wave2.json](lfm25-1x-wave2.json) · **`TOTAL_NEW_GPU_FAULTS = 0`** (every timed/coherence/smoke run `NEW_FAULTS = 0`, `returncode = 0`, `timed_out = false`)
- models: opus=impl+audit-fixes kimi=gpu-test+bench+receipt astra=high-audit carbon=scout+audit
- playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md,playbook/hardware/intel-bmg-g31.md)

## Headline Summary & Honest `STATUS=FAIL` Explanation

Wave-LFM2 shipped three-route `HD=64` global GQA attention (`B70_LFM3_ATTN_HD64=1` default; `=0` exact rollback) on `steve-b70s` with **zero extra VRAM** and **zero new GPU faults**:

- **`LFM2.5-24B-A2B-Q8_0` Lossless (`--kv f16`):** `P2048` prefill **`1101.45 → 2593.3 tok/s` (`2.3544×`)**, decode **`78.53 → 119.325 tok/s` (`1.5195×`)**, exact Wave-1 full token SHA `445c2d1307adce77...` on all 4 arms (`pass=True`).
- **`LFM2.5-24B-A2B-Q8_0` Balanced (`--kv f16`):** `P2048` **`511.95 → 727.25` (`1.4205×`)** prefill / **`82.295 → 131.46` (`1.5974×`)** decode (exact SHA equal, `pass=True`); `P8192` **`278.95 → 734.6` (`2.6334×`)** prefill / **`37.75 → 120.74` (`3.1984×`)** decode (SHAs differ as expected for non-lossless FA2/split-K, stable within each arm, `pass=True`).
- **`B70_PROF=1` (`prof24b_balanced`, `pass=True`):** prefill attention **`154.338 → 4.2165 ms/step` (`36.60×`, `30.7% → 1.19%` wall)**; decode attention **`6.9905 → 2.656 ms/step` (`2.63×`, `37.1% → 14.3%` wall)**.
- **`LFM2.5-2.6B-Q8_0` (`abba_26b`, `pass=True`):** Lossless **`2.4503×` prefill / `1.4392×` decode**, Balanced **`2.7739×` / `1.4739×`**, exact full SHA `c476d95570196636...` on all arms of both modes.
- **Why JSON has `"status": "FAIL", "pass": false` despite all benchmark sections passing:** solely `abba_balanced_24b` (`pass=False`) coherence marker check on `code_chat_templated` (`code coherence output missing 'def ' marker` on all 4 positions). `LFM2.5-24B` is a **thinking model**: given `gen=160` it spent all 160 generated tokens reasoning through `merge_intervals(intervals)` (`math.isfinite`, `ValueError`, empty input, closed intervals) on **both** `flag=0` and `flag=1` — identically on all 4 arms — and hit the token cap mid-sentence (`...inclusive. Overlapping`) before emitting `def `. Both coherence cases (`prose` and `code_chat_templated`) achieved **`sim=1.000`, `token_sha_equal=True`, `within_stable=True`** across all 4 arms, and the lexical coherence check itself (`coherence_check.pass`) was `True` (`reason="ok"`) on every run. This is a token-budget/harness `'def '` marker artifact, not a model or kernel regression. `skipped=[]`, `fatal_error=null`.

## Binary, Scope, Defaults & `.ze_info` Audit

- **Binary SHA-256 (installed & re-verified by `sha256sum`):** `ca5e298590b44921df31c802e423d29ad82d40acbb6c808faf90ff82e2215034`
  - Dual-installed at **`arcane/build/b70_engine`** and **`~/.local/bin/b70_engine`** (both hash identically).
  - Baseline Wave-LFM1 binary SHA-256: `0758ba3d85a8be240c21eb7eed30223799136d67cac3017efba7bb10a8d40777`.
- **Scope & isolation:** `arcane/src/models/lfm3_attn_hd64.hpp` (new header, wired into `lfm3_graph.hpp`, `lfm3_tu.o` lane) plus `test_lfm3_attn_hd64_cpu.cpp`, `test_lfm3_attn_hd64_gpu.cpp`, `bench_lfm3_wave2.py`, and minimal CI fixture updates. Strictly disjoint from `deepseek41_*.hpp`, `mla_moe_tu.o`, `AGENTS.md`, and `muse_glimmer_*.hpp`.
- **Routes (`lfm3_attn_hd64.hpp`):** global (`swa_window == 0`) `head_dim == 64` GQA attention with `FP16` or `Q8_0` K/V (benchmarks pinned `--kv f16`). Eight kernels total (`2` K/V formats × `4` kernels: `ExactHd64`, `EsimdFa2Hd64`, `DecodeHd64Split`, `Reduce<true/false>`). Lossless, verify rows, prompt-lookup (`lookup_draft_k_ != 0`), and non-eligible shapes use `ExactHd64` (`0-ULP`); non-lossless `M <= 8` uses `DecodeHd64Split` (row bits independent of `M`), `M >= 32` uses `EsimdFa2Hd64` when FA2/FM XMX pins and 2D-surface bounds pass, else `ExactHd64`.
- **Env switches / clean pins:** master switch and rollback **`B70_LFM3_ATTN_HD64=1`** default (`0` = exact old dispatch, verified by banner `[LFM3] attn_hd64=off/on fa2=... splitk=... splits=auto`); benchmark clean pins on all ABBA arms were **`B70_LFM3_ATTN_HD64_FA2=1`, `B70_GQA_SPLITK=1`, `B70_FA_XMX=1`, `--kv f16`** (banner notes FA2/split-K active for Balanced only). Fast admission is partitioned into `HostCacheKey` bit **`26`** (`planar |= 1u << 26`). Q8P MoE state on 24B arms: Lossless `q8p_moe=off dpas=off emb=off`, Balanced `q8p_moe=on dpas=off emb=off`.

| `.ze_info --baseline` metric (whole binary vs Wave-LFM1) | Before | After | Delta |
|---|---:|---:|---:|
| `images` | 64 | 65 | `+1` |
| `kernels` | 6203 | 6211 | `+8` |
| `spills` (kernels with spill) | 19 | 19 | `+0` |
| `private_kernels` | 17 | 17 | `+0` |
| `thread_buffer_kernels` | 42 | 42 | `+0` |

- **`new_or_changed == []`** (no pre-existing kernel's codegen changed relative to baseline).
- All **8** new Wave-LFM2 kernels: **`grf=128, spill=0, priv=0, ptmb=0`**.

## Root-Cause Compiler Discovery & Build Stamp Note

### SPIR-V Subgroup Shuffle/Broadcast Suppresses IGC `RetryManager` Across the Whole Device Image

- **Toolchain & mode:** `icpx 2026.3.0` / `ocloc 26.44.40734.11`, `-fsycl-device-code-split=per_source`.
- **Trigger:** calling **any** SPIR-V subgroup shuffle/broadcast builtin — `sycl::select_from_group`, `sycl::group_broadcast`, or `sycl::shift_group_left` — inside one kernel suppresses IGC's **`RetryManager`** recompilation and private-memory promotion for **other unrelated kernels sharing the same SPIR-V device image**.
- **Observed collateral spills on unchanged source kernels:** `Lfm3RopeQkRegKernel<16,4>` **`1152 B`** spill, `Lfm3RopeQkRegKernel<32,8>` **`8192 B`** spill, and `Lfm3SwaRing512GqaAttnKernel` **`2048 / 5376 B`** spills.
- **Non-triggers:** `sycl::reduce_over_group` (`plus` / `maximum`) and `sycl::exp` did **not** trigger the suppression.
- **Fix & audit rule:** replace subgroup shuffle/broadcast with **uniform SLM or L1-cached global reads**. Verify with **whole-image `.ze_info --baseline`** (`new_or_changed == []` and unchanged `spills`/`private_kernels`/`thread_buffer_kernels`), never just the new kernel's `.ze_info`. Merged into `playbook/ANTI-PATTERNS.md` and `playbook/hardware/intel-bmg-g31.md`.

### `build.sh` `B70_REUSE_OBJ=1` Stamp Sensitivity

`B70_REUSE_OBJ=1` object-cache stamps include the build environment flags/`LD_LIBRARY_PATH`. Omitting the trailing `LD_LIBRARY_PATH` entries **`/opt/intel/oneapi/compiler/latest/lib:/opt/intel/oneapi/mkl/latest/lib:/opt/intel/oneapi/umf/latest/lib`** invalidates cached `.o` stamps and triggers full TU rebuilds. Keep the exact trailing `LD_LIBRARY_PATH` string consistent when reusing objects.

## Standalone Verification, CI Gates & Dual Audits

| Gate | Result | Exactness / Codegen / Performance |
|---|---|---|
| `test_lfm3_attn_hd64_cpu.cpp` | **`PASS: 815/815`** | Passed under both `-O2` and `-fsanitize=address,undefined` |
| `test_lfm3_attn_hd64_gpu.cpp` | **`PASS: 1367/1367`**, `GPU_RC=0` | Standalone `ZEINFO: 5 14 spills=0 priv=2 tb=2` — `priv=2` / `tb=2` are **only** on the 2 verbatim `ref_oracle` kernels, not Wave-LFM2 kernels |
| └ `ExactHd64` | **`344/344`** | **`0-ULP`** (`memcmp == 0` vs verbatim `launch_gqa_attn_kernel`); **`11.29×`** cold prefill @ 8K, **`7.24×`** cold decode @ 32K |
| └ `EsimdFa2Hd64<false,32>` | PASS (in GPU suite) | **`149.25×` cold / `192.84×` warm @ 8K** (`115.28 → 0.7724 ms` cold, `115.15 → 0.5971 ms` warm) |
| └ `EsimdFa2Hd64<true,16/32>` | **`549/549`** | Includes subnormal Q8 scales (`0x0001..0x03FF`) and extreme scale `516` clamp to `±65504` (`denorm_allow` active) |
| └ `DecodeHd64Split` + `Reduce<true/false>` | **`1091/1091`** | All **16** split widths, M-invariance, NaN-poisoned KV; `DecodeSplit[64]` **`27.43×` cold / `28.30×` warm @ 32K Q8** (`7666.86 → 279.56 us` cold, `7620.65 → 269.25 us` warm) |
| CI Python / allowlist gates | All PASS | `test_lfm3_inline_embedding.py` **`76/76`**, `test_lfm3_shortconv_and_dense_safety.py` **PASS**, `test_windows_portability_cpu.py` **`17/17 OK`**, `arcane_kernel_gate.py env-check --strict-allowlist` **`ok: true`, `violations: []`, `stale_allowlist: []`** |

- **Dual audits (completed & folded, re-verified before ship):**
  - Carbon Pro: **`PASS_WITH_FIXES P0=0, P1=1, P2=8`**.
  - Codex Astra 6.3 `high`: initial **`BLOCK P0=0, P1=5, P2=7`** → all findings folded and re-verified.

## Live Card-0 ABBA Results (`--kv f16`, `TOTAL_NEW_GPU_FAULTS=0`)

Protocol: fresh processes alternating `0 → 1 → 1 → 0` (`flag = B70_LFM3_ATTN_HD64`, 2 fresh processes per arm), Card 0. `PASS` flags below are the JSON section gates (`gate_errors=[]` for every benchmark section). VRAM was **`23.80 GiB`** on every 24B arm (identical to baseline, `0 B` extra) and **`2.72 GiB`** on every 2.6B arm.

### `LFM2.5-24B-A2B-Q8_0`

| Section (`ctx`, `mode`) | Flag 0 (`0`) Prefill / Decode tok/s (samples) | Flag 1 (`1`) Prefill / Decode tok/s (samples) | Ratio `1/0` Prefill / Decode | Token SHA-256 parity | Section `pass` |
|---|---|---|---|---|---|
| `abba_lossless_24b` (`2048` tok, `ctx=8192`, `lossless`) | `1101.45 / 78.53` (`[1100.0, 1102.9] / [78.56, 78.5]`) | `2593.3 / 119.325` (`[2582.6, 2604.0] / [119.32, 119.33]`) | **`2.3544× / 1.5195×`** | `token_sha_equal=True`, `within_flag_sha_stable=True`, exact Wave-1 full SHA `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` (`golden_matches_wave1_full_sha=True`) | `True` |
| `abba_balanced_24b` P2048 (`2048` tok, `ctx=8192`, `balanced`) | `511.95 / 82.295` (`[512.0, 511.9] / [82.3, 82.29]`) | `727.25 / 131.46` (`[727.3, 727.2] / [131.54, 131.38]`) | **`1.4205× / 1.5974×`** | `token_sha_equal=True`, `within_flag_sha_stable=True`, full SHA `445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671` | `True` |
| `abba_balanced_24b` P8192 (`8192` tok, `ctx=16384`, `balanced`) | `278.95 / 37.75` (`[279.0, 278.9] / [37.76, 37.74]`) | `734.6 / 120.74` (`[734.7, 734.5] / [120.92, 120.56]`) | **`2.6334× / 3.1984×`** | `token_sha_equal=False` (**expected** non-lossless FA2/split-K reduction-order difference); `within_flag_sha_stable=True`: flag 0 `2ee920d78839748b00e5ce024b4267db808d704dcca8f57827db6e91714eda7f`, flag 1 `6775684a8d6f65d38845ac1b6ab0e53ca36a908d1fc4aa6aac2a7594813c0160` | `True` |

### `B70_PROF=1` Stage Timers (`prof24b_balanced`, Balanced 24B, `pass=True`)

| Metric | Flag 0 (`B70_LFM3_ATTN_HD64=0`) | Flag 1 (`B70_LFM3_ATTN_HD64=1`) | Ratio / Note |
|---|---:|---:|---|
| Attention prefill `ms/step` (mean) | `154.338` | `4.2165` | **`36.6033×` (`36.60×`) speedup** |
| Attention prefill `%` of wall | `30.65–30.72%` (`~30.7%`) | `1.19%` | Prefill wall `502.9885 → 354.9365 ms/step` |
| Attention decode `ms/step` (mean) | `6.9905` | `2.656` | **`2.632×` (`2.63×`) speedup** |
| Attention decode `%` of wall | `36.87–37.39%` (`~37.1%`) | `14.23–14.36%` (`~14.3%`) | Decode wall `18.8285 → 18.585 ms/step` |
| E2E tok/s under profiler (`--kv f16`) | prefill `508.1`, decode `50.815` | prefill `719.45`, decode `51.445` | Profiler-on ratios `1.416× / 1.0124×` (diagnostic only; headline numbers are unprofiled ABBA) |

- Attention remains bit-identical in SHA on all 4 profiled runs (`445c2d1307adce77...`). With attention prefill reduced from `~30.7%` to `1.19%` of profiled step wall, `moe_ffn` now dominates profiled prefill (`63.89% → 91.45%` of step wall; `322.093 → 323.626 ms/step` in first runs). `NEW_FAULTS=0` on all 4 profiled runs.

### Coherence Detail (`gen=160`, `--kv f16`, Balanced 24B, `0,1,1,0` fresh processes)

| Case | `sim` | `token_sha_equal` | `within_stable` (`within_flag_sha_stable`) | `coherence_check.pass` (both arms) | Token SHA-256 (identical on all 4 arms) | `'def '` marker / Section |
|---|---:|---|---|---|---|---|
| `prose` (`--prompt`) | `1.000` | `True` | `True` | `True` (`reason="ok"`, `distinct=0.678`, `words=118`) | `21f2015f161cc9bed8bbcd31975edac5a65bd8da21ae2892649780ddc0ff9764` | N/A (prose) — harness case passes |
| `code_chat_templated` (`--chat`) | `1.000` | `True` | `True` | `True` (`reason="ok"`, `distinct=0.606`, `words=109`) | `378c78e5f32fa3563e277dd069c2c2ca33246ec81e50f9530910788ea3560d59` | `code_marker_present=False` on all 4 arms → 4 `missing 'def ' marker` errors → `abba_balanced_24b.pass=False` and top `STATUS=FAIL` |

Both cases generated **identical token IDs on all 4 arms** (`flag=0` positions 0,3 and `flag=1` positions 1,2). In `code_chat_templated`, the model is thinking through requirements in English:
> `We need to produce a Python function merge_intervals(intervals) ... using math.isfinite ... raise ValueError ... Also presumably intervals must be closed intervals [start, end] inclusive. Overlapping`

The 160-token budget ends mid-deliberation before code (`def `) is emitted. Identical behavior on baseline (`flag=0`) and candidate (`flag=1`) proves Wave-LFM2 neither caused nor masked it; increasing `gen` or grading final answer text rather than raw thinking-channel prefixes would remove the false heuristic failure.

### `LFM2.5-2.6B-Q8_0` (`abba_26b`, Section `pass=True`)

`ctx=8192`, `P2048` / `D64`, `--kv f16`, `0→1→1→0`. Both modes have `token_sha_equal=True` and `within_flag_sha_stable=True` with full SHA-256 `c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da` (exact Wave-1 golden prefix `c476d95570196636` matched; VRAM `2.72 GiB` on all arms; `gate_errors=[]`).

| Mode | Flag 0 Prefill / Decode tok/s (samples) | Flag 1 Prefill / Decode tok/s (samples) | Ratio `1/0` Prefill / Decode |
|---|---|---|---|
| `lossless` (`pass=True`) | `1392.95 / 89.45` (`[1392.7, 1393.2] / [89.39, 89.51]`) | `3413.15 / 128.735` (`[3398.7, 3427.6] / [130.11, 127.36]`) | **`2.4503× / 1.4392×`** |
| `balanced` (`pass=True`) | `1393.2 / 89.485` (`[1392.3, 1394.1] / [89.57, 89.4]`) | `3864.65 / 131.89` (`[3863.7, 3865.6] / [131.89, 131.89]`) | **`2.7739× / 1.4739×`** |

### Muse Cross-Lane Smoke (`muse_smoke`, `pass=True`)

`Muse-Glimmer-1.5-30B` **`UD-Q5_K_XL`** smoke: **`decode = 24.89 tok/s`** (`32` tokens in `1245.25 ms`), **`prefill = 184.4 tok/s`** (`38` prompt tokens in `206.1 ms`), **`vram = 20.81 GiB`**, **`new_gpu_faults = 0`**, token SHA `5b51645ffed1b967bb3461e7678b7ef54ce47528d17aa9a71ca299c837cfc712`.

## Lane Closeout & Next Lane

- **LFM2.5 optimization is COMPLETE / STOPPED on `steve-b70s`.** Wave-LFM1 (`Q8_0_P` MoE + `B70_PROF`) and Wave-LFM2 (`HD=64` attention) remain shipped at the verified hashes above with `B70_LFM3_ATTN_HD64=1` default and `B70_LFM3_ATTN_HD64=0` exact rollback. No model server is left running.
- **Next lane:** **`NemoChonk-Nano-95B-A7B-Preview`** (`nemochonk_tu.o`).
