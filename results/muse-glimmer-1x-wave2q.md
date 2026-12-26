# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2Q Receipt

models: opus=exact-team-proto(reverted) kimi=k3.2-flash(wide-adapt+tests+runner+receipts) astra=xhigh-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31)
- **Title:** Adaptive Wide-Tree `M=16`/`M=32` Width (`B70_MUSE_WIDE_ADAPT`, default ON iff wide tree active; `WIDE_TREE` itself stays default `0`) + Track-B `ExactTeamKernel` Revert Postmortem (`muse_tu.o` ONLY)
- **Base HEAD:** `5b1741c259` (Wave-2P over upstream Wave-30E `111a906aa2`)
- **Final binary:** `0704aa358542929f87a4ded6a4649069d74b581a249a932d06d55a1fe93a329a` (`245M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`)
- **Scope (`muse_tu.o` ONLY):** Track A touches `muse_tu.o` source files only; zero edits to `arcane/include/**` or `deepseek41_*.hpp`. `MuseLayerKvDesc` 7-field ABI untouched, Q4_K Meta untouched, `--kv f16` default unchanged, `B70_MUSE_WIDE_TREE=0` default unchanged, `0 B` extra default VRAM, `--mode lossless` 100% `0-ULP`.

## Track A — Shipped Adaptive Wide-Tree Width (`muse_tu.o` ONLY)

- **Files:**
  - `arcane/src/models/muse_glimmer_dflash_host.hpp`
  - `arcane/src/models/muse_glimmer_dflash.hpp`
  - `arcane/src/models/muse_glimmer_graph.hpp`
  - `arcane/tests/test_muse_2o_ddtree_graft_cpu.cpp`
- **Features:**
  - `B70_MUSE_WIDE_ADAPT` (`auto` / `1` / `0`): default ON iff wide tree is active.
  - `B70_MUSE_WIDE_ADAPT_RATIO` (default `1.12`, clamped `[1.0, 4.0]`): parsed via `parse_wide_adapt_ratio()`.
  - Exact `wide_clipped_steps` counter via `bool* out_clipped`.
  - `prof.span("sample")` placed around `sample_*_1rank()` (after `prof.end()`), resolving the previously untimed sample window inside `pick -> df2_commit`.

## Track B — Reverted (`muse_glimmer_exact_team.hpp` → clean HEAD)

- **Full Track B (Opus 5.6 prototype):** regressed `M=256`/`512` by **`-9%` to `-34%`**.
- **Isolated consumer-loop test:** kept HEAD `load_w64`/`load_w32` streaming, `NB=3`, `stage_*`, `decode_k45`, and `fence`/`split_barrier`, changing **only** the `x+w`-reuse consumer loop (`0` spills, `11` kernels). It **still regressed**:
  - `M=512` by **`-34%`**: `gate_up` `4903.38 us` vs HEAD `3227 us`; `gate_up2` `10092.42 us` vs HEAD `6579 us`.
  - `M=256`: `down_q5k 2223.37 us`, `down_q6k 1860.84 us`, `qkv_gate 480.86 us`, `wo_q8p 401.19 us`.
  - Plus `split_x_2` / `0-ULP` mismatch under manual compile flags.
- **Key lesson:** `c[MT*NT]` register-pressure interleaving collapses Xe2 occupancy **even at 0 spills**. Reverted cleanly to HEAD; **0 Track B source changes** remain in the final binary.

## Env Knobs & Defaults

| Flag | Default | Behavior / Isolation |
|---|---|---|
| `B70_MUSE_WIDE_ADAPT` | `auto` (ON iff wide tree active) | `=1` forces on, `=0` forces off. Requires `B70_MUSE_WIDE_TREE=1` to matter. |
| `B70_MUSE_WIDE_ADAPT_RATIO` | `1.12` (clamped `[1.0, 4.0]`) | Strictly parsed via `parse_wide_adapt_ratio()`; invalid values warn on stderr and fall back to `1.12`. |
| `B70_MUSE_WIDE_TREE` | `0` (**unchanged**) | Default binary still runs `m16` unless wide tree is explicitly enabled. |
| `--kv` / `--mode` | `f16` / unchanged | Lossless path 100% `0-ULP`; Q4_K Meta and 7-field `MuseLayerKvDesc` untouched. |

## Spill & Binary Gates (`arcane_zeinfo.py`)

- **Full binary** (dual-installed `0704aa35…`):
  - `images=62`, `kernels=5791` (`+4` vs Wave-2P `5787` — entirely from Wave-30E `mla_moe_tu.o`, `+0` kernels from Track A)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)` (`tb=44`)
  - `new_or_changed=[]`

## Dual Read-Only Audits (`0` `icpx`/`ocloc` running during audits)

- **Carbon Pro (`453ade57`):** `PASS` (`0 P0 / 0 P1 / 3 P2 / 4 info`).
- **Codex Astra 6.3 `xhigh` cumulative 2O–2Q (`173,617` tokens):** `FIX-FIRST` (`0 P0 / 2 P1 / 3 P2 / 3 info`).
- **All folded fixes strictly inside `muse_tu.o`:**
  1. **Astra P1 #1 (Q4_K Meta isolation):** added `head_.kq_xmx` to `wide_adapt_active()` and `!uniform_q4k_` to `q8_kv_s8_dpas_` dispatch.
  2. **Astra P1 #2 (async UAF on submit throw):** wrapped `propose_with()` in `propose_tree()` with `try/catch` draining `queue_.wait()` before rethrow.
  3. **Both P2 (`wide_clipped_steps` false-positives):** added `bool* out_clipped = nullptr` to `build_ddtree_from_lattice` & `propose_tree`.
  4. **Carbon P2 #2 (ratio env parsing):** extracted `parse_wide_adapt_ratio()` rejecting leading whitespace, trailing text, `errno==ERANGE` (incl. subnormals), non-finite, and `<=0` with stderr warning and `1.12` fallback.
  5. **Astra P2 #4 (startup log):** report configured eligibility when `wide_rows_ && head_.kq_xmx`.
  6. **Astra P2 #5 (`atoi` UB):** replaced `std::atoi` in `muse_verify_chunk_width()` with checked `std::strtol`.
  7. **Carbon Info #4:** removed redundant `prof.end()` before `prof.span("sample")`.
- **Deferred P2 follow-up:** Wave-2K fallback `EsimdGqa16SplitKQ8` `sum==NaN` partition drop (Carbon P2 #3) — kept `muse_glimmer_gqa16_decode.hpp` untouched to avoid spill churn in the non-default fallback; noted for the next Q8 KV wave.

## CPU & Syntax Verification

- **ASan+UBSan CPU test** `arcane/tests/test_muse_2o_ddtree_graft_cpu.cpp`:
  - `CPU_MUSE_2O_GRAFT PASS checks=3082 failures=0`
  - Includes **9 invalid `parse_wide_adapt_ratio` cases** and **`out_clipped` tests**.
- **Syntax check:** BMG + explicit `-DB70_XE_LPG -fsyntax-only` on `muse_tu.cpp` → **`SYN_EXPLICIT_LPG_OK`**.

## Live Card-0 Verification (`/tmp/wave2q_live.json`, log `/tmp/w2q_live.log`)

- **Verdict:** `WAVE2Q_LIVE_ALL_PASS` — `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Headline:** `df2_spd_wide_adapt_112` mean decode **`118.029 tok/s`** — **`1.0759x` vs `df2_spd_m16` (`109.703`)** and **`+5.38%` vs static `wide32` (`112.007`)** — and **beats both on ALL 3/3 prompts** (`code 113.539`, `math 177.943`, `prose 62.605`). `wide_clipped_last=22`; `wall` **`51.21–51.58 ms`** (mean `51.411 ms`) vs static `wide32` **`53.09–53.55 ms`**.

### Speed Matrix (`--kv f16`, `ctx=8192`, `B70_PROF=1`; decode in `tok/s`, wall in `ms/step`)

| Case | `code` D | `math` D | `prose` D | Mean D | vs `m16` (group base) | `tok/step` (code/math/prose) | `wall` (code/math/prose) | `wide_clipped_last` |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `df2_spd_m16` (`WIDE_TREE=0`) | `94.587` | `172.721` | `61.800` | `109.703` | `1.0000x` | `4.81 / 8.79 / 3.15` | `47.46 / 47.50 / 47.50` | `0` |
| `df2_spd_wide32_static` (`WIDE=1, ADAPT=0`) | `112.486` | `165.302` | `58.232` | `112.007` | `1.0210x` | `6.38 / 9.44 / 3.31` | `53.09 / 53.55 / 53.27` | `0` |
| `df2_spd_wide_adapt_108` | `106.638` | `174.127` | `62.509` | `114.425` | `1.0430x` | `6.07 / 9.81 / 3.54` | `53.35 / 52.75 / 53.07` | `6` |
| **`df2_spd_wide_adapt_112`** | **`113.539`** | **`177.943`** | **`62.605`** | **`118.029`** | **`1.0759x`** | `6.22 / 9.81 / 3.45` | **`51.21 / 51.58 / 51.45`** | **`22`** |
| `df2_spd_wide_adapt_116` | `97.040` | `179.768` | `59.717` | `112.175` | `1.0225x` | `5.20 / 9.81 / 3.15` | `50.14 / 51.04 / 49.22` | `49` |
| `df2_bal_m16` (`balanced`, `WIDE_TREE=0`) | `97.660` | `185.553` | `59.706` | `114.306` | `1.0000x` | `5.00 / 9.44 / 3.04` | `47.78 / 47.49 / 47.40` | `0` |
| `df2_bal_wide_adapt_112` (`balanced`, `WIDE=1`) | `103.973` | `177.721` | `58.405` | `113.366` | `0.9918x` | `5.80 / 9.81 / 3.23` | `52.14 / 51.66 / 51.72` | `22` |

- **Ratio sweep takeaway (`--mode speed`):** `1.08` over-clips little (`6` steps) and leaves speed on the table (`114.425`); `1.12` is the sweet spot (`22` clipped steps, `118.029` mean, `wall` down `~1.9 ms/step` vs static wide32); `1.16` over-clips (`49` steps) and drops `code` to `97.040` (`112.175` mean).
- **Balanced-mode note (honest record):** with `B70_MUSE_WIDE_TREE=1` forced on in `--mode balanced`, `adapt_112` lands at `0.9918x` vs `bal_m16` (`113.366` vs `114.306`). Because `B70_MUSE_WIDE_TREE` defaults to `0`, default Balanced/Speed paths are unaffected unless the user opts into wide tree.
- **SHA12 per speed job:**
  - `df2_spd_m16`: `4eba0d386d7c / 6b8fa94bc693 / 9e90791bb033`
  - `df2_spd_wide32_static`: `8c00036902dc / 54491a8c5568 / 404e0ad63dea`
  - `df2_spd_wide_adapt_112`: `623da30ffc15 / 6e2c398b7abd / b463b681a54c`
- **Prefill (`tok/s`) for `df2_spd_wide_adapt_112`:** `code 1290.5` (`145.7 ms`, `pf_attn 1.82 ms`), `math 1704.7` (`119.7 ms`, `pf_attn 1.93 ms`), `prose 1521.0` (`118.3 ms`, `pf_attn 1.83 ms`).
- **Sample span note:** `prof.span("sample")` is compiled in around `sample_*_1rank()`, but `/tmp/wave2q_live.json` does not export a `sample_ms` field (per-job `wall`, `decode_attention_ms`, `gate_up_ms`, `down_ms`, and `tok_per_step` are recorded).

### Lossless Regression & Safety (`--kv f16`, `--mode lossless`)

- **`plain_ll` 5/5 Lossless `0-ULP` (all `sha_ok_*=true`):**

| Job | Prefill (`tok/s`) | Prefill (`ms`) | Decode (`tok/s`) | `wall` (`ms/step`) | `tok/step` | SHA12 |
|---|---:|---:|---:|---:|---:|---|
| `code` | `567.034` | `331.55` | `22.474` | `40.103` | `1.0` | `dfddca5525e4` |
| `math` | `695.534` | `293.3` | `22.492` | `40.052` | `1.0` | `6b8fa94bc693` |
| `prose` | `638.117` | `282.08` | `22.479` | `40.066` | `1.0` | `2876ef1b54c0` |
| `P2048_prose` | `801.782` | `2554.31` | `28.525` | `42.069` | `1.0` | `72bbf20b2ce6` |
| `P4096_prose` | `785.071` | `5217.36` | `21.079` | `42.759` | `1.0` | `e3e04cea2f5e` |

- **`df2_ll_s3` 3/3 Lossless `0-ULP` (mean decode `48.063 tok/s`):**
  - `code`: `P=591.846 tok/s`, `D=48.665 tok/s`, `wall 55.111 ms`, `tok/step 2.90`, SHA12 `dfddca5525e4`
  - `math`: `P=667.168 tok/s`, `D=57.594 tok/s`, `wall 55.374 ms`, `tok/step 3.45`, SHA12 `6b8fa94bc693`
  - `prose`: `P=612.058 tok/s`, `D=37.931 tok/s`, `wall 55.55 ms`, `tok/step 2.28`, SHA12 `2876ef1b54c0`
- **Safety:** `O mode` sequence `0/1/0/2/0` ×5 all **`14e42e803951`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`), `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `total_new_gpu_faults=0`.

## Next (Wave-2R Scout Preview)

- **Async pinned double-buffered loader:** model load **`33.4 s → ~4–8 s`** (Wave-2Q live `load_s` was `33.31–34.71 s`).
- **`ExactTeamKernel` multi-thread staging:** parallel host-side staging instead of single-thread serialization.
- **`SimtXmxKernel` `MR*R=16` `0-ULP`:** SIMT XMX path targeting exact `0-ULP` Lossless prefill without Track-B's register-interleaving occupancy collapse.
