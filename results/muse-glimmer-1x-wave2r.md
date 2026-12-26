# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2R Receipt

models: opus=exact-team-simtxmx-0ulp kimi=k3.2-flash(fast-loader+tests+runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31)
- **Title:** `SimtXmxKernel` Relaxed `R==1` `0-ULP` Decode (`B70_MUSE_SIMTXMX_FAST`) + `ExactTeamKernel` V2 Banded Launch (`B70_MUSE_EXACT_TEAM_V2`) + `FastLoader` Pinned Ping-Pong (`B70_MUSE_FAST_LOAD`) — all default ON with `=0` rollbacks (`muse_tu.o` ONLY)
- **Base HEAD:** `62a25af860` (Wave-2Q)
- **Final binary:** `4db41d949247febab3b5d5d1fe9ff9b54da4c8d9cc20b416844f5cb94e935fb4` (`245M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`)
- **Scope (`muse_tu.o` ONLY for `b70_engine`):** zero edits to `arcane/include/**` or `deepseek41_*.hpp` (new `test_*.cpp` files compile standalone test TUs). Contracts preserved: `--kv f16` default, `--mode lossless` 100% `0-ULP`, Q4_K Meta untouched, `MuseLayerKvDesc` 7-field ABI untouched, `0 B` extra steady-state VRAM and `0 B` extra steady-state pinned RAM, and `=0` env rollbacks on all three new switches.
- **Structured receipt:** [muse-glimmer-1x-wave2r.json](muse-glimmer-1x-wave2r.json) (prior wave: [muse-glimmer-1x-wave2q.md](muse-glimmer-1x-wave2q.md) / [muse-glimmer-1x-wave2q.json](muse-glimmer-1x-wave2q.json)).

## Track A — `SimtXmxKernel` R==1 & `ExactTeamKernel` V2 (Opus 5.6)

- **Files (Track A):**
  - `arcane/src/models/muse_glimmer_kq_int8.hpp`
  - `arcane/src/models/muse_glimmer_exact_team.hpp`
  - `arcane/tests/test_muse_2l_exact_prefill_gpu.cpp`
  - `arcane/tests/test_muse_2r_simtxmx_gpu.cpp` (new)

### A1 — `SimtXmxKernel` (`B70_MUSE_SIMTXMX_FAST=1` default / `0` = Wave-2Q)

- **Mechanism:** relaxed `R==1` tiling, `PastL2` (`Q5_K` only) + `+X` 2D load. Lossless `0-ULP` on live output (all SHA12s unchanged).
- **Standalone GPU gate:** `GPU_MUSE_2R PASS` — `582` checks, `0` failures, `0/0/0` spills.
- **Standalone cold-DRAM ABBA speedups vs `B70_MUSE_SIMTXMX_FAST=0`:**

| Shape `M` | `gate_up` | `gate` | `down_q5k` | `qkv_gate` | `down_q6k` | `wo_q6k` |
|---|---|---|---|---|---|---|
| `M=16` | `1.229x` (`1429→1163 us`) | `1.288x` (`744→577 us`) | `1.416x` (`969→685 us`) | `1.694x` (`300→177 us`) | `1.313x` (`774→590 us`) | `1.366x` (`173→127 us`) |
| `M=8` | `1.115x` | `1.269x` | — | — | `1.143x` | `1.080x` |
| `M=4` | `1.245x` | `1.327x` | `1.071x` | `1.072x` | — | — |
| `M=1` / `M=2` | — | — | `1.10x` / `1.14x` | `1.25x` / `1.15x` | — | — |

- **Caveats:**
  - `Q6_K` `R1+X` kept at `R2+X` because of **2 NaN sign-bit flips**.
  - `M=6` left untouched.

### A2 — `ExactTeamKernel` V2 (`B70_MUSE_EXACT_TEAM_V2=1` default / `0` = HEAD)

- **Mechanism:** 256-row banded launch (`launch_bands`) + 8-thread team for `<=128` rows.
- **Standalone GPU gate:** `GPU_MUSE_2L PASS` — `563` checks, `0` failures in **both** `V2=1` and `V2=0`, `0/0/0` spills.
- **Standalone cold-DRAM ABBA speedups vs `B70_MUSE_EXACT_TEAM_V2=0`:**

| Shape `M` | `gate_up` | `gate_up2` | `down_q5k` | `down_q6k` | `wo_q6k` |
|---|---|---|---|---|---|
| `M=512` | `1.201x` | `1.210x` | `1.213x` | `1.391x` | `1.219x` |
| `M=128` | `1.267x` | `1.303x` | `1.488x` | `1.424x` | `1.269x` |
| `M=256` | tie (`0.976–1.065x`, same kernel) | tie | tie | tie | tie |

- **Known caveat:** `launch_bands` profiling event covers only the last band at `M>256` (per-band `prof_emit` deferred).

## Track B — `FastLoader` (Kimi K3.2 Flash)

- **Files (Track B):**
  - `arcane/src/models/muse_glimmer_loader.hpp` (new)
  - `arcane/src/models/muse_glimmer_q8p_int8.hpp`
  - `arcane/src/models/muse_glimmer_dflash.hpp`
  - `arcane/src/models/muse_glimmer_graph.hpp`
  - `arcane/tests/test_muse_2r_loader_cpu.cpp` (new)
- **Mechanism:** `2x 32 MiB` `sycl::aligned_alloc_host(64)` ping-pong buffers + persistent 8-thread pool + `pread_parallel` + vectorized `split_rows_fast` + deferred `release_pages`.
- **Memory & ABI contracts:** `0 B` extra steady-state VRAM and `0 B` extra steady-state pinned RAM after load/release teardown; `Q4_K` Meta path untouched; `MuseLayerKvDesc` 7-field ABI untouched.
- **ASan+UBSan CPU gate:** `CPU_MUSE_2R_LOADER PASS checks=377 failures=0`.

## Env Knobs & Defaults

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_FAST_LOAD` | `1` (FastLoader ON) | `=0` rolls back to legacy loader |
| `B70_MUSE_SIMTXMX_FAST` | `1` (SimtXmx `R==1` ON) | `=0` rolls back to Wave-2Q kernel |
| `B70_MUSE_EXACT_TEAM_V2` | `1` (ExactTeam V2 ON) | `=0` rolls back to HEAD `ExactTeamKernel` |
| `--kv` / `--mode` | `f16` / lossless 100% `0-ULP` | Unchanged; Q4_K Meta and 7-field `MuseLayerKvDesc` ABI untouched |

## Spill & Binary Gates (`arcane_zeinfo.py`)

- **Dual-installed binary** (`4db41d94…`, `245M` at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`):
  - `images=62`, `kernels=5802` (`+11` vs Wave-2Q `5791`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)`
  - `new_or_changed=[]`

## Dual Read-Only Audits (`0` `icpx`/`ocloc` running during audits)

- **Carbon Pro (`63303d2f`):** `FIX-FIRST` (`1 P0 / 0 P1 / 5 P2 / 6 info`).
- **Codex Astra 6.3 `high` (`122,964` tokens):** `FIX-FIRST` (`3 P0 / 2 P1 / 3 P2 / 1 info`).
- **Folded fixes (all inside `muse_tu.o` scope):**
  1. **P0 #1:** `off += n` in `upload_raw` (partial-chunk offset advance).
  2. **P0 #2:** `muse::FastLoader` qualification in `graph.hpp`.
  3. **P0 #3:** `loader_detail` namespace rename (previously shadowed `b70::detail`).
  4. **P1 #4:** `#ifndef _WIN32` guard on `can_read_at()`.
  5. **P2:** `mapped_file_range_ok` partial-mmap throw.
  6. **P2:** `busy_[slot]` set after 1st `q8p` `memcpy`.
  7. **P2:** `aligned_alloc_host(64)` + `N%16` / `K%256` / overflow checks in `upload_q4k_vnni`.
  8. **P2:** `raw_scratch_.reset()` / `pool_.reset()` in constructor `catch`.
  9. **P2:** release passthrough in `dflash.hpp`.
- **Deferred:** `launch_bands` per-band `prof_emit` (profiling event covers last band at `M>256`); strict-NaN / `M=6` test expansion; Carbon P2 #3 (folded into Wave-2S Q8 KV preview below).

## CPU, GPU & Syntax Verification Summary

- **Track A GPU tests:** `GPU_MUSE_2R PASS 582 checks, 0 failures, 0/0/0 spills`; `GPU_MUSE_2L PASS 563 checks, 0 failures` (`V2=1` and `V2=0`, `0/0/0` spills).
- **Track B ASan+UBSan CPU test** (`arcane/tests/test_muse_2r_loader_cpu.cpp`): `CPU_MUSE_2R_LOADER PASS checks=377 failures=0`.
- **Syntax check:** BMG + explicit `-DB70_XE_LPG` → **`SYN_EXPLICIT_LPG_OK`**.

## Live Card-0 Verification (`/tmp/wave2r_live.json`, log `/tmp/w2r_live.log`)

- **Verdict:** `WAVE2R_LIVE_ALL_PASS` — `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Correctness:** **0 mismatches across all 21 suites** (every `sha_ok_*=true`, every `sha_mismatches=[]`).
- **Load consistency:** across all 21 live benchmark suites with `B70_MUSE_FAST_LOAD=1`, `load_s` was **`7.17–8.35 s`** every time (vs `~33.3–34.3 s` legacy cold loads).

### FastLoader Cold-Disk & ABBA Startup (`B70_MUSE_FAST_LOAD`)

- **Cold NVMe highlight (`FADV_DONTNEED` cold page cache):**
  - Legacy `B70_MUSE_FAST_LOAD=0` (`startup_fast0_pos3`): **`34.309 s`** wall to ready (`load_s=34.28 s`, `target_raw 28.573 s`, `target_q8p 3.172 s`).
  - FastLoader `B70_MUSE_FAST_LOAD=1` (`startup_fast1_pos1` / `pos2`): **`8.138 s` / `8.199 s`** wall to ready — **`4.20x` faster cold NVMe** (cold mean `8.1685 s`, `5.52x` faster on `target_raw`: `28.573 → 5.159 / 5.204 s` [mean `5.18 s`], and `3.172 → 0.709 / 0.692 s` [mean `0.70 s`] on `target_q8p`).
  - Pre-warmed page-cache baseline (`startup_fast0_pos0`, `B70_MUSE_FAST_LOAD=0` after page-cache warm of `22.04 GiB` in `5.17 s`): `4.61 s` wall (`load_s 4.59 s`).

| Tag | `FAST_LOAD` | `wall_to_ready` | `load_s` | `target_raw` | `target_q8p` | `repack_kq` | `draft` | Phase `total` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `startup_fast0_pos0` (pre-warmed) | `0` | `4.61 s` | `4.59` | `2.693` | `0.296` | `0.157` | `0.329` | `3.483` |
| `startup_fast1_pos1` (cold NVMe) | `1` | `8.138 s` | `8.11` | `5.159` | `0.709` | `0.16` | `0.955` | `6.996` |
| `startup_fast1_pos2` (cold NVMe) | `1` | `8.199 s` | `8.17` | `5.204` | `0.692` | `0.16` | `0.99` | `7.058` |
| `startup_fast0_pos3` (after `FADV_DONTNEED`) | `0` | `34.309 s` | `34.28` | `28.573` | `3.172` | `0.158` | `1.269` | `33.18` |

- **Overall startup ABBA mean (positions 0+3 `off` vs positions 1+2 `on`, mixed warm/cold ordering):** wall to ready `19.46 → 8.17 s` (**`2.382x`**; exact `19.4595 → 8.1685 s`), phase total `18.33 → 7.03 s` (**`2.609x`**; exact `18.3315 → 7.027 s`), `all_startup_runs_ok=true`.

### `SimtXmxKernel` Live `0-ULP` ABBA (`B70_MUSE_SIMTXMX_FAST` `0` vs `1`, `--kv f16`, `--mode lossless`, `ctx=8192`)

All four arms of every group (`smx0_a`, `smx1_a`, `smx1_b`, `smx0_b`) produced identical SHA12s per prompt and identical `tok_per_step` — **`0-ULP` preserved on every token stream** while `gate_up` and `down` GEMM times drop.

| Group (`DDTREE` / `spec`) | `SMX=0` mean D | `SMX=1` mean D | Speedup | Code D (`0→1`) | Math D (`0→1`) | Prose D (`0→1`) | `math_g128` D (`0→1`) | `load_s` range |
|---|---:|---:|---:|---|---|---|---|---|
| `df2_ll_s3_lin` (`DDTREE=0`, `s3`) | `47.85` (`47.849`) | `50.21` (`50.215`) | **`+4.94%`** (`1.0494x`) | `48.34→50.73` | `57.33→60.16` | `37.88→39.76` | `57.73→60.50` | `8.16–8.34 s` |
| `df2_ll_s7_lin` (`DDTREE=0`, `s7`) | `42.34` (`42.335`) | `44.86` (`44.864`) | **`+5.97%`** (`1.0597x`) | `38.08→40.24` | `60.46→64.08` | `28.47→30.27` | `62.19→65.92` | `8.20–8.35 s` |
| `df2_ll_s7_ddtree` (`DDTREE=1`, `s7`) | `45.94` (`45.941`) | `48.71` (`48.711`) | **`+6.03%`** (`1.0603x`) | `41.58→43.93` | `64.88→68.82` | `31.37→33.39` | `65.61→69.27` | `8.14–8.27 s` |
| `df2_ll_s15_ddtree` (`DDTREE=1`, `s15`) | `32.37` (`32.365`) | `35.91` (`35.906`) | **`+10.94%`** (`1.1094x`) | `26.37→29.25` | `52.11→57.83` | `18.61→20.64` | `60.22→66.14` | `8.21–8.31 s` |

- **Individual ABBA prompt highlights (`tok/s`):**
  - `s3_lin`: `code 48.338→50.726 (+4.94%)`, `math 57.332→60.163 (+4.94%)`, `prose 37.879→39.755 (+4.95%)`; `gate_up_ms` drops `22.68–22.81 → 19.69–19.82 ms` (`wall` `55.5 → 52.7 ms`).
  - `s7_lin`: `code +5.69%`, `math +6.00%`, `prose +6.31%`, `math_g128 62.188→65.924 (+6.01%)`; `gate_up_ms` `36.14–36.52 → 33.41–33.70 ms`.
  - `s7_ddtree`: `math 64.876→68.817 (+6.07%)`, `math_g128 65.611→69.267 (+5.57%)`, `prose 31.366→33.387 (+6.44%)`.
  - `s15_ddtree`: `code 26.370→29.253 (+10.93%)`, `math 52.111→57.828 (+10.97%)`, `prose 18.614→20.636 (+10.86%)`, `math_g128 60.217→66.139 (+9.84%)`; `gate_up_ms` `70.91 → 60.43 ms` on code (`wall` `171.74 → 154.31 ms`).
- **SHA12s (identical across `SMX=0` and `SMX=1` and all A/B repeats):** `code=dfddca5525e4`, `math=6b8fa94bc693`, `prose=2876ef1b54c0`, `math_g128=41873888adcf`.

### `plain_ll` `ExactTeamKernel` V2 Live (`B70_MUSE_EXACT_TEAM_V2` `0` vs `1`, `--mode lossless`, no draft)

- **`5/5` jobs exact SHA match between `V2=0` and `V2=1` (`0 mismatches`):**

| Job | `V2=0` P (`tok/s`) | `V2=1` P (`tok/s`) | `V2=0` D | `V2=1` D | `wall` (`V2=0`/`V2=1` ms) | SHA12 (both) |
|---|---:|---:|---:|---:|---|---|
| `code` | `559.774` | `562.807` | `22.421` | `22.399` | `40.207 / 40.242` | `dfddca5525e4` |
| `math` | `694.114` | `683.120` | `22.428` | `22.398` | `40.176 / 40.233` | `6b8fa94bc693` |
| `prose` | `636.672` | `633.446` | `22.423` | `22.399` | `40.185 / 40.235` | `2876ef1b54c0` |
| `P2048_prose` | `799.703` (`~799.5`) | `799.538` (`~799.5`) | `28.478` | `28.474` | `42.153 / 42.156` | `72bbf20b2ce6` |
| `P4096_prose` | `784.480` (`~783.5`) | `783.535` (`~783.5`) | `21.039` | `21.035` | `42.824 / 42.851` | `e3e04cea2f5e` |

- **Why `P2048`/`P4096` tie (`799.5` / `783.5 tok/s`):** `plain_ll` chunks prefill at `M<=256` (where V2 is a tie by design, same kernel); the `M=512` standalone ExactTeamKernel V2 gain (`down_q6k 1.391x`, others `1.201–1.219x`) is ready for larger prefill chunks.

### Regression Cases & Safety (`--kv f16`, `B70_PROF=1`, `B70_MUSE_FAST_LOAD=1`)

| Case | Mode | Env highlights | `code` D | `math` D | `prose` D | Mean D | `load_s` | SHA12 (`code/math/prose`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `df2_spd_m16` | `speed` | `WIDE_TREE=0` | `94.565` | `172.680` | `61.831` | `109.692` | `8.26` | `4eba0d386d7c / 6b8fa94bc693 / 9e90791bb033` |
| `df2_spd_wide_adapt_112` | `speed` | `WIDE_TREE=1, WIDE_ADAPT=1, RATIO=1.12` | `113.274` | `177.606` | `62.596` | `117.825` | `8.23` | `623da30ffc15 / 6e2c398b7abd / b463b681a54c` |
| `df2_bal_m16` | `balanced` | `WIDE_TREE=0` | `97.730` | `185.330` | `59.653` | `114.238` | `8.12` | `449dd4dd1a13 / 6b8fa94bc693 / 8f11167316bf` |

- **Safety:** `O mode` sequence `0/1/0/2/0` ×5 all **`14e42e803951`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`), `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), safety `load_s` phases `total=6.073 s` (`fast_load=on`), `new_gpu_faults=0` (`TOTAL_NEW_GPU_FAULTS=0`).

## Next (Wave-2S Scout Preview, commit `07c17835`)

1. **Sampled chat `WIDE_TREE` + `WIDE_ADAPT`:** `+5–10%` real chat decode.
2. **`Q6_K` `R=1+X` NaN-sign fix + `SimtXmxQ80` `R=1+X2D`:** `+6–10%` on `df2_ll` `s15`/`DDTREE=1` and `+10–15%` on adaptive `s3..s7` Lossless.
3. **`--kv q8_0` `WIDE_TREE` + `WIDE_ADAPT`:** `+5–8%` Q8 decode, plus **Carbon P2 #3**.
