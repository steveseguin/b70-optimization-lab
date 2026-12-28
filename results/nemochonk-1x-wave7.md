# Wave-NC7 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` Planar `Q8_V2` Group-Load GEMV + GDP V2 + HC V2 Kernels (`68.68 tok/s` `PREWARM=ram` vs `65.9` NC6 Base = `1.0422×`, `1.0046×–1.0884×` `warm_os_cache` Multi-Prompt ABBA, Exact Token Parity, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `Linux 7.0.0-56-generic` (`xe`)
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · receipt `git_head = dc8310c97c900eb8a3d1bc3687b61a368394420b` (pre-receipt workspace HEAD) · final dual-installed binary SHA-256 `9d4a726d491de2ba75f69a06079d88c4522bbf98de92fa2422284ab2369a8dff` (previous Wave-NC6 SHA `90830d56bd6d672ce589fd839193bb7dcd16c23b4e92a54f754d06d4f022a35d`)
- **Result JSON:** [results/nemochonk-1x-wave7.json](nemochonk-1x-wave7.json) (raw logs archived outside repo to `/tmp/nc7/nemochonk-1x-wave7_logs/`) · Prior wave: [results/nemochonk-1x-wave6.md](nemochonk-1x-wave6.md) · Benchmark runner: [scripts/bench_nemochonk_nc7.py](../scripts/bench_nemochonk_nc7.py) · Planar Q8 kernels: [arcane/src/models/nemochonk_q8_fast.hpp](../arcane/src/models/nemochonk_q8_fast.hpp) · Engine graph wiring: [arcane/src/models/nemochonk_graph.hpp](../arcane/src/models/nemochonk_graph.hpp) · GDP / HC V2 ops: [arcane/src/models/nemochonk_ops.hpp](../arcane/src/models/nemochonk_ops.hpp)
- **`WAVE_NC7_PASS=1` · `TOTAL_NEW_GPU_FAULTS=0` · `32/32` (`pass=True`, `fail_closed=(True, [])`, `ood_parity_all_ok=True`, journal `4531 → 4531`)** · All runs `--mode lossless --kv f16` (`100%` `0-ULP` Lossless), `100%` exact token SHA parity between baseline and candidate arms on golden + all 3 OOD prompts, VRAM `29.39 GiB` (`cache_slots=7116` on `PREWARM=ram`), no model server left running
- **Scope / disjointness:** strictly 7 code/test/script files changed (`nemochonk_q8_fast.hpp`, `nemochonk_graph.hpp`, `test_nemochonk_q8_fast_gpu.cpp`, `nemochonk_ops.hpp`, `test_nemochonk_gdp_fuse_gpu.cpp`, `test_nemochonk_nc7_ops_gpu.cpp`, `scripts/bench_nemochonk_nc7.py`), all inside disjoint `nemochonk_tu.o` plus tests/scripts — **zero edits** to `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o` (source), `AGENTS.md`, or `b70_engine.cpp`.
- models: opus=trackA(Q8_V2+graph)+audit-fix kimi=trackB(GDP_V2+HC_V2+tests+bench_nc7)+audit-fix+closeout astra=audit(high,0/3/10)+final(high,0/0/6->P2-1/2/6 fixed,P2-3/4/5 deferred-NC8) carbon=scout(aa13c32d)+audit(e0d33dbe,PASS 0/0/6)
- playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)

## Headline Summary (Regimes Kept Strictly Separate)

Wave-NC7 delivers two parallel `0-ULP` kernel tracks on top of Wave-NC6: **Track A** upgrades planar `Q8_0` narrow-`M` projections to `Q8_V2` (sub-group block `X` loads + 32-bit unpack shifts + 2-chunk prefetch + `R=2` row pairing at `M=5..6`), and **Track B** upgrades gated-delta-product (`GDP`) recurrence/gate-norm and hyper-connection (`HC`) read/write passes to V2 kernels, with cross-layer HC fusion wired behind an independent lever and `ram_interleave`/`down_retile` defaults flipped to `false` (`ri=0, dr=0`). Every new lever has its own `=0` rollback switch and unified banner/dispatch effective predicates.

- **`PREWARM=ram` regime** (`PREWARM=ram` + `direct_dma=1`, `gen=128`, `/tmp/nc7/prewarm_ram_nc7.json`, `overall_ok=true`, 14/14 checks, `0` faults): `R1_nc7_def_gen128` reached **`68.68 tok/s`** vs `R0_nc6_base_gen128` (all NC7 levers off, `ri=0, dr=0`) at **`65.9 tok/s`** — **`+4.22%` (`1.0422×`)** with **identical full-128 token SHA** `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`, identical `steps=49` / `acc=78/146` / `tok/step=2.59` and identical `hit=85.02%` / `h2d=17451.6 MiB`.
- **`warm_os_cache` regime** ([results/nemochonk-1x-wave7.json](nemochonk-1x-wave7.json), Multi-Prompt OOD ABBA, `32/32`, `0` faults): candidate beats NC6 baseline on all four prompts — **`1.0397×` golden** (`+3.97%`), **`1.0286×` code** (`+2.86%`), **`1.0046×` math** (`+0.46%`), **`1.0884×` prose** (`+8.84%`) — with exact `arm0 == arm1` token SHAs everywhere. Eight independent rollback levers all pass with exact golden SHA and `0` faults.
- **Honest HC fusion finding:** HC V2 standalone and launch-count metrics improved (`hc` launches `113 → 74/step` live, standalone 28L launches `84 → 57`), but the live `B70_PROF=1` `hc` bucket time **rose `2.608 → 2.853 ms/step` (`+0.245 ms`)** and `warm_os_cache` `HC_FUSE=0` ran **`33.96 tok/s` vs default `33.56 tok/s`** (`hc_v2` on, HC cross-layer fusion off). Cross-layer `HC_FUSE` default is therefore the #1 Wave-NC8 investigation item rather than an assumed win.
- **Audit honesty:** Codex Astra 6.3 final re-audit returned `BLOCK (P0=0 P1=0 P2=6)` (`/tmp/nc7/astra_nc7_final.md`); P2-1, P2-2 and P2-6 were subsequently fixed (self-test now `377/377 PASS`, raw logs moved out of `results/` to `/tmp/nc7/nemochonk-1x-wave7_logs/`), while 3 unreachable host-guard P2s (P2-3/4/5) are explicitly deferred to Wave-NC8 (see [Audits](#audits-carbon--codex-astra-high) and [Wave-NC8 Carry-Over](#wave-nc8-carry-over)). This receipt does **not** claim an unconditional Astra `PASS`.

## Live `warm_os_cache` Multi-Prompt OOD ABBA ([results/nemochonk-1x-wave7.json](nemochonk-1x-wave7.json))

- **Protocol & fail-closed status:** `WAVE_NC7_PASS=1`, `pass=True`, `32/32` timed/evaluated records, `TOTAL_NEW_GPU_FAULTS=0` (`fail_closed=(True, [])`), `ood_parity_all_ok=True`, `vram=29.39 GiB` on every run. `arm0` disables the three new NC7 levers (`q8_v2=0, gdp_v2=0, hc_v2=0`) with `ram_interleave=0, down_retile=0`; `arm1` enables NC7 defaults (`q8_v2=1, gdp_v2=1, hc_v2=1`, `ri=0, dr=0`). Raw logs are archived at `/tmp/nc7/nemochonk-1x-wave7_logs/`.

| Prompt (`prompt_id`) | Gen | `arm0` decode runs (`tok/s`) | `arm1` decode runs (`tok/s`) | Mean `arm0 → arm1` (`tok/s`) | Decode speedup | Prefill mean `arm0 → arm1` (`tok/s`) | Exact token SHA-256 prefix (`arm0 == arm1`) |
|---|---:|---|---|---|---|---|---|
| `golden_france` | 32 | `32.20 / 32.36` | `33.35 / 33.77` | **`32.28 → 33.56`** | **`1.0397×`** (`+3.97%`) | `12.00 → 12.05` (`+0.42%`) | `c5ed0c685de3eded…` |
| `ood_code` | 128 | `46.62 / 47.97` | `48.67 / 48.63` | **`47.30 → 48.65`** | **`1.0286×`** (`+2.86%`) | `21.40 → 22.15` (`+3.50%`) | `90eef2787fdff6a4…` |
| `ood_math` | 128 | `65.37 / 67.12` | `66.39 / 66.71` | **`66.25 → 66.55`** | **`1.0046×`** (`+0.46%`) | `31.55 → 31.45` (`-0.32%`) | `85f41ce0887a745f…` |
| `ood_prose` | 128 | `48.35 / 48.57` | `52.39 / 53.10` | **`48.46 → 52.75`** | **`1.0884×`** (`+8.84%`) | `23.55 → 26.05` (`+10.62%`) | `c5d3e3eb0a023cb3…` |

Full SHAs match the established wave SHAs (golden `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`, code `90eef2787fdff6a4…`, math `85f41ce0887a745f…`, prose `c5d3e3eb0a023cb3…`). `ctx32768_smoke` (`--ctx 32768`) decoded **`33.29 tok/s`** at **`29.39 GiB`** with `0` faults and exact golden SHA.

### Eight Independent Rollback Levers (`warm_os_cache`, Golden Prompt — Excluded From ABBA Means)

All 8 rollback rows returned `ok=True`, `0` new GPU faults, and exact golden SHA `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`:

| Rollback lever (`B70_NEMOCHONK_*=0`) | Decode `tok/s` | Note |
|---|---:|---|
| `MTP=0` | `29.68` | Non-speculative decode drops below default |
| `Q8_V2=0` | `32.85` | Track A `Q8_V2` rollback |
| `GDP_V2=0` | `31.81` | Track B GDP V2 rollback |
| `HC_V2=0` | `33.42` | Track B HC V2 kernels rollback |
| `L0_H2D=0` | `24.31` | Largest single-lever drop: L0 BCS transport still dominant |
| `Q8_FAST=0` | `31.12` | Planar Q8 master rollback (also disables `Q8_V2`) |
| `GDP_FUSE=0` | `32.32` | GDP fusion master rollback |
| `HC_FUSE=0` | **`33.96`** | **Slightly faster than default `33.56 tok/s`** (cross-layer HC fusion off, HC V2 kernels still on) |

## Separate `PREWARM=ram` Targeted Smokes (`/tmp/nc7/prewarm_ram_nc7.json`, `overall_ok=true`, 14/14 Checks, `0` Faults)

Qualification smokes with `B70_NEMOCHONK_PREWARM=ram` and `direct_dma=1` (`--mode lossless --kv f16`). **Never mixed with `warm_os_cache` means, ratios or speedups.**

| Smoke | Overrides / banner | Decode `tok/s` | Prefill `tok/s` | Load (`s`) | VRAM (`GiB`) | Cache (`slots` / `hit` / `h2d`) | Steps / accept / tok/step | Swap (`MiB`) | Faults | Exact token SHA-256 |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---|
| `R0_nc6_base_gen128` | `q8_v2=0, gdp_v2=0, hc_v2=0, ri=0, dr=0`, `gen=128` | **`65.9`** | `17.8` | `150.97` | `29.39` | `7116` / `85.02%` / `17451.6 MiB` | `49` / `78/146` / `2.59` | `0.0` | `0` | `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f` |
| `R1_nc7_def_gen128` | `q8_v2=1, gdp_v2=1, hc_v2=1, ri=0, dr=0` (NC7 defaults), `gen=128` | **`68.68`** (`+4.22%`, `1.0422×` vs R0) | `18.9` (`+6.2%`) | `253.7` | `29.39` | `7116` / `85.02%` / `17451.6 MiB` | `49` / `78/146` / `2.59` | `-0.01` | `0` | Exact same `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f` |
| `R2_nc7_prof_gen32` | NC7 defaults + `B70_PROF=1`, `gen=32` | `39.86` | `17.3` | — | `29.39` | `slots` profiled (`gen=32`) | profiled steps | `-2.11` | `0` | Exact golden `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` |

R0 and R1 run identical expert-cache geometry (`slots=7116`, `hit=85.02%`, `h2d=17451.6 MiB`) and identical MTP acceptance (`78/146`, `2.59 tok/step`), so the `65.9 → 68.68 tok/s` (`+4.22%`) delta is pure compute/kernel-path gain, not cache-hit luck. R0's `load=150.97s` vs R1's `253.7s` reflects warm OS page-cache state on the first load vs later loads (same caveat as NC6 — never compare load times across unmatched page-cache states).

### `B70_PROF=1` Bucket Delta (`PREWARM=ram`, `gen=32` — NC6 → NC7)

Both profiles decoded identical step structure: **`steps=13`, `2.38 tok/step`**. Net GPU time including the unprofiled `gdp_rec_v2` event gap fell **`29.695 → 28.319 ms/step`** (`-1.376 ms/step`, `-4.6%`):

| Metric / GPU bucket (`nemochonk_dec`) | NC6 | NC7 | Delta | Notes |
|---|---:|---:|---:|---|
| `dense_q8_gemm` (`ms/step`) | `7.844` | **`6.625`** | **`-1.219 ms` (`-15.5%`)** | `us/lnch` `39.22 → 33.13` (`Q8_V2` sub-group `X` loads + shifts + prefetch) |
| `shexp` (`ms/step`) | `1.972` | `1.842` | `-0.130 ms` (`-6.6%`) | — |
| `head` (`ms/step`) | `2.010` | `1.972` | `-0.038 ms` | — |
| `gdp_prep_rec` (`ms/step`) | `3.181` | `0.367` profiled + `2.655` unprofiled `rec_v2` gap ≈ `3.022` | `≈ -0.159 ms` (`-5.0%`) | `rec_v2` lacks `B70_PROF` event instrumentation and surfaces as a `2.655 ms/step` gap |
| `hc` (`ms/step`) | `2.608` | **`2.853`** | **`+0.245 ms`** | Launches fell `113 → 74/step`, yet bucket GPU ms **increased** — motivates NC8 `HC_FUSE=0` investigation |
| **Net GPU time (incl. unprofiled `rec_v2` gap)** (`ms/step`) | **`29.695`** | **`28.319`** | **`-1.376 ms/step` (`-4.6%`)** | — |

### Step-0 Killed Probes (`/tmp/nc7/probes.txt`)

- **`down_fast` (`MT=2` on MoE cache misses) — KILLED:** `MT=4_single` already hits **`435.5–447.8 GB/s`** on cache hits, and specializing `MT=2` for tiny miss counts saves **`< 0.2 ms/step`** — below the Step-Function ROI bar.
- **`ram_thp` (`MADV_HUGEPAGE`) — KILLED:** `NO_THP` (**`21.24–23.58 GB/s`**) beat `THP` (**`19.72–21.04 GB/s`**). Hugepage advice on CPU-staged expert buffers is counterproductive for this H2D path.
- **`160 B` D2H baseline:** measured `6.06 us/call` (`28` calls = `0.170 ms` total).

## What Landed (Implementation Details)

- **Track A — Planar `Q8_V2` + Graph Wiring (Opus 5.6):**
  - `arcane/src/models/nemochonk_q8_fast.hpp`: `B70_NEMOCHONK_Q8_V2` (default `1`) — sub-group block `X` activation loads via `sx::group_load`, 32-bit unpack shifts instead of per-element byte handling, 2-chunk prefetch for `M<=4`, and `R=2` row pairing for `M=5..6`. Preserves exact per-row reduction order (`0-ULP`). Overflow-safe overlap guards and an 8-byte alignment fallback `PlanarV2Kernel<1,1,false>` protect unaligned `X`/`W` and buffer-overlap edge cases.
  - `arcane/src/models/nemochonk_graph.hpp`: flipped defaults `ram_interleave=false`, `down_retile=false`; added `q8_v2`, `gdp_v2`, `hc_v2` options and shared effective banner predicates; wired cross-layer `pending_write` HC fusion (`hc_fuse`); applied `hc_v2_active()` on all 3 head/verify/MTP `launch_hc_read_norm` calls so banner and dispatch never diverge.
  - `arcane/tests/test_nemochonk_q8_fast_gpu.cpp`: distinct Q/K/V/G weights (catches swapped-projection aliasing bugs that uniform weights hide), overlap negative tests, and unaligned `X`/`W` parity tests.
- **Track B — GDP V2 + HC V2 + Harness (Kimi K3.2 Flash):**
  - `arcane/src/models/nemochonk_ops.hpp`: `GdpRecGateNormV2Kernel` (optA `24×64`) and `GdpRecV2Kernel<16|32>` (optB `96×16` / `48×32`), default `gdp_v2_variant=3` (`optB32`); HC V2 family `HcWriteV2Kernel`, `HcReadNormV2Kernel`, `HcRead2NormV2Kernel`, `HcWriteReadNormV2Kernel`, `HcWriteRead2NormV2Kernel` (supporting cross-layer `pending_write` fusion and unfused `HC_FUSE=0` paths). Hardening added in-wave: GDP gate/norm overlap and `snap_stride` overflow guards, `size_t(2)*size_t(D)` byte-offset arithmetic in V2/scalar HC write, and `h.depends_on(ev_w)` fallback dependency.
  - Tests: extended `arcane/tests/test_nemochonk_gdp_fuse_gpu.cpp` and new `arcane/tests/test_nemochonk_nc7_ops_gpu.cpp` covering V2 HC/GDP `0-ULP` parity, overlap/stride guards, cold-DRAM ABBA and cross-layer HC variants.
  - Harness `scripts/bench_nemochonk_nc7.py`: strict 1-DECODE-line and 1-expert-cache-`prewarm=` provenance parsing (rejects duplicate/malformed/conflicting lines), finite `tok/step=` check (rejects float-overflow `inf` strings), and 8 independent rollback levers.

## Standalone Tests & Static Gates

All post-fix verification gates built with full `build.sh` FP flags: `-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt`.

| Test / gate | Result |
|---|---|
| `test_nemochonk_q8_fast_gpu` ([test source](../arcane/tests/test_nemochonk_q8_fast_gpu.cpp)) | **`6,219/6,219` PASS** (`59` kernels, `0/0/0` spills/private/thread-buffer); `q k v gate` bandwidth `M=4`: **`418.8 → 527.0 GB/s` (`1.258×`)**, `M=5`: **`349.4 → 495.3` (`1.418×`)**, `M=6`: **`315.3 → 441.6` (`1.401×`)** |
| `test_nemochonk_gdp_fuse_gpu` ([test source](../arcane/tests/test_nemochonk_gdp_fuse_gpu.cpp)) | **`1,852/1,852` PASS** (`35` kernels, `0/0/0` spills/private/thread-buffer); `optB32` `M=1`: **`0.9615 → 0.9147 ms` (`1.0512×`)**, `M=4`: **`3.2120 → 2.8426 ms` (`1.1299×`)** |
| `test_nemochonk_nc7_ops_gpu` ([test source](../arcane/tests/test_nemochonk_nc7_ops_gpu.cpp)) | **`4,116/4,116` PASS** (`35` kernels, `0/0/0` spills/private/thread-buffer); 28L cold `wall_ms` `M=1`: **`1.8100 → 1.7091` (`1.0591×`)**, `M=4`: **`1.8062 → 1.6931` (`1.0668×`)**, `launches` `84 → 57` |
| `test_nemochonk_ops_cpu` (`g++ -O2 -Wall -Wextra -Werror`) | **`1,493,877 / 1,493,877` PASS** |
| `arcane_kernel_gate.py env-check --strict-allowlist` ([gate script](../arcane/tests/arcane_kernel_gate.py)) | **`ok: true`** (`84` scanned, `0` violations, `0` stale) |
| `scripts/bench_nemochonk_nc7.py --self-test` ([runner](../scripts/bench_nemochonk_nc7.py)) | **`SELF_TEST checks=377 failures=0 PASS`** (verified by direct run after P2-1/P2-2 fixes) |
| Journal GPU faults | **`4531 → 4531`** (`0` new GPU faults across entire wave) |

## Binary & Whole-Image `.ze_info` Diff

- **Dual-installed binary SHA-256 match:** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` both SHA-256 `9d4a726d491de2ba75f69a06079d88c4522bbf98de92fa2422284ab2369a8dff` (matches `engine_zeinfo_diff_nc7.json`, `prewarm_ram_nc7.json` and [results/nemochonk-1x-wave7.json](nemochonk-1x-wave7.json)). Previous Wave-NC6 binary SHA: `90830d56bd6d672ce589fd839193bb7dcd16c23b4e92a54f754d06d4f022a35d`.
- **`.ze_info --baseline` vs Wave-NC6** (`/tmp/nc7/engine_zeinfo_diff_nc7.json`):

| Metric | NC6 | NC7 | Delta |
|---|---:|---:|---:|
| `images` | `68` | `68` | **`+0`** |
| `kernels` | `6301` | `6317` | **`+16`** |
| `spills` | `19` | `19` | **`+0`** |
| `private_kernels` | `17` | `17` | **`+0`** |
| `thread_buffer_kernels` | `42` | `42` | **`+0`** |
| `new_or_changed` | — | `[]` | **no pre-existing kernel codegen changed** |

All 16 added kernel entries are spill-free and private/thread-buffer-free (`new_or_changed=[]`).

## Audits (Carbon + Codex Astra High)

- **Carbon Pro (`scout` + `audit`):** design scout `aa13c32d` and code audit `e0d33dbe` returned **`PASS` with `0/0/6`** (`0` P0 / `0` P1 / `6` P2).
- **Codex Astra 6.3 (`high`, read-only):**
  1. **Initial audit (`0/3/10`):** found `3` P1s and `10` P2s; all P1s and safety/harness P2s were fixed and verified in the post-fix gates above (including overlap/alignment tests, banner/dispatch predicates, strict log-provenance parsing and FP flag alignment).
  2. **Final re-audit (`/tmp/nc7/astra_nc7_final.md`): `BLOCK (P0=0 P1=0 P2=6)`** — confirmed all 3 original P1 counterexamples fixed, Q8 overlap/alignment, HC plumbing/dependencies, test corrections, live receipt (`(True, [])` independently re-verified on all 32 runs + 3 OOD warmups), RAM smoke, codegen (`68/6317`, `19/17/42`, `new_or_changed=[]`) and strict allowlist clean. Six P2s were listed:
     - **P2-1 (FIXED post-audit):** `bench_nemochonk_nc7.py` false PASS when two expert-cache lines contain identical `prewarm=0` tokens → strict single-expert-cache-`prewarm=` provenance enforcement; covered by self-test (`377/377`).
     - **P2-2 (FIXED post-audit):** 310-digit `tok/step=` float overflow became `inf` and was silently discarded → finite `tok/step=` check enforced; covered by self-test (`377/377`).
     - **P2-3 (DEFERRED to NC8, unreachable host-guard arithmetic):** HC fallback still evaluates signed `2 * D + d` (`E=1<<30` reaches signed overflow despite corrected V2 write kernel).
     - **P2-4 (DEFERRED to NC8, unreachable host-guard arithmetic):** GDP snapshot bounds check tests element multiplication only, allowing `snap_stride` byte-addressable float-offset overflow (`M=3, snap_stride=1ULL<<62`).
     - **P2-5 (DEFERRED to NC8, missing defensive guard):** GDP rejects gate/norm overlap but still accepts `out==mixed` or `out==S` (production never passes these aliases; guard parity gap).
     - **P2-6 (FIXED post-audit):** strict file disjointness failed only because 70 untracked raw logs sat in `results/nemochonk-1x-wave7_logs/` → logs moved out of the repo tree to `/tmp/nc7/nemochonk-1x-wave7_logs/` (`results/nemochonk-1x-wave7_logs` no longer exists).
- **Labeling note:** per standing quality rules, this wave is **not** reported as `VERDICT: PASS` from Astra; the receipt claims `0-ULP` token parity, `0` GPU faults, `WAVE_NC7_PASS=1`, Carbon `PASS`, and explicit deferral of the 3 non-safety host-guard P2s to NC8.

## Driver / Host Hygiene

`TOTAL_NEW_GPU_FAULTS=0` across the entire `32/32` `warm_os_cache` campaign (`journal` `4531 → 4531`), `0` new faults on all 3 `PREWARM=ram` smokes, standalone GPU tests and step-0 probes. No reboot, no driver reset, no power/clock/governor/sysctl changes, and no model server left running. Post-audit verification did not rebuild or relink `b70_engine` (P2-1/P2-2 touched only `scripts/bench_nemochonk_nc7.py`; P2-3/4/5 remain open in source for NC8).

## Wave-NC8 Carry-Over

1. **Investigate `HC_FUSE` default (`HC_FUSE=0` at `33.96 tok/s` vs default `nc7_fused` `33.56 tok/s`):** run controlled `HC_FUSE=0` vs `hc_v2_only` vs `nc7_fused` live A/B with `B70_PROF=1` on the `hc` bucket (`+0.245 ms/step` regression in NC7, launches `113 → 74`). Either fix the cross-layer `pending_write` fused path's live cost or flip `HC_FUSE` default to `0` (owner-approved lossless default change — still `0-ULP` either way).
2. **Add `B70_PROF` event instrumentation for `gdp_rec_v2`:** currently `gdp_rec_v2` is uninstrumented and appears as a `2.655 ms/step` unprofiled gap (`gdp_prep_rec` `0.367 + 2.655 ≈ 3.022 ms/step`), obscuring true bucket attribution.
3. **Fold deferred Astra host-guard P2-3, P2-4, P2-5 in `arcane/src/models/nemochonk_ops.hpp`:** fix signed `2*D+d` overflow in HC fallback (P2-3), `snap_stride * sizeof(float)` byte overflow in GDP snapshot guard (P2-4), and add `out==mixed` / `out==S` overlap rejection in GDP (P2-5), then re-run Astra final re-audit for a clean `0/0/0` closeout.
4. **Attack the remaining live bottlenecks:** continue reducing HC and GDP step cost and expert H2D/staging overlap while keeping `Q8_V2` (`dense_q8_gemm` `-15.5%`) and the proven `L0_H2D` transport intact.

Rollback summary on current NC7 defaults: `B70_NEMOCHONK_Q8_V2=0`, `B70_NEMOCHONK_GDP_V2=0`, `B70_NEMOCHONK_HC_V2=0`, `B70_NEMOCHONK_HC_FUSE=0`, plus NC6 levers (`L0_H2D`, `ASYNC_H2D`, `FAST_ROUTE`, `Q8_FUSE`, `BATCHED_ARGMAX`, `DOWN_RETILE`, `RAM_INTERLEAVE` — last two default `0` in NC7) and NC5 levers (`Q8_FAST`, `MTP_SHADOW_HEAD`, `GDP_FUSE`, `MTP`). No model server left running.
