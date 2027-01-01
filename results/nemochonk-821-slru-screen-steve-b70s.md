# Wave `#821` — `NemoChonk-Nano-95B-A7B-Preview` Expert-Cache Policy Screen & `ExpertSlru` `1/2` Split Fix (`realistic_coding` prefill **`1.64×` / `-39.07%`**, decode **`+4.25%`**, H2D **`-32.35 GiB` / `-28.28%`**, prefill+decode **`-11.39%`**, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`4× Intel Arc Pro B70`, `BMG-G31`, `128 GiB` total VRAM; Card 0 `0000:23:00.0` used solo), `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Base / Binary SHA-256:** base `2757a3cd0e` · baseline (Arm A `3/4` SLRU) `9cc76f5643144dd5f1b516d367b5adcea5566e236e628a8588b549731b74bb0d` → shipped dual-installed (Arm B `1/2` SLRU) **`ec3708f9ce9065fcb6596d5877c53f4c12b4c37113021c8ffcf2587508921c8b`**
- **Result JSON:** [results/nemochonk-821-slru-screen-steve-b70s.json](nemochonk-821-slru-screen-steve-b70s.json)
- **Scope / Disjointness:** strictly `nemochonk_tu.o` + CPU unit test + receipts (`arcane/src/models/nemochonk_ops.hpp`, `arcane/tests/test_nemochonk_ops_cpu.cpp`) — **0** edits to `arcane/include/**`, `b70_engine.cpp`, `mla_moe_tu.o`, `0` new `getenv()`, `0` new GPU kernels.
- models: opus=none(1-line-tuning) kimi=k3.2-flash(high,replay+audit) astra=gpt-6.3-astra(xhigh,ro-audit) carbon=paused(credit-directive)

## Key Finding & Production Fix (`GO`)

1. **`nemochonk_tu.o` ALREADY implemented `ExpertSlru`, not plain LRU** (`arcane/src/models/nemochonk_ops.hpp:541-615`):
   - `kMaxSlots = 28 * 512 = 14,336` experts (`44.625 GiB`, `3,342,336` bytes = `3.1875 MiB` exact each).
   - Previously `protected_max_ = n_ - (n_ + 3) / 4` (**`3/4` protected, `1/4` probation**, promote on 1st hit, second-chance demotion, `begin_chunk()` per-layer-chunk pinning).
   - On stationary single-prompt runs, `1/2` and `5/8` SLRU stay within `0.14 pp` of `3/4` (while `7/8` drops to `-0.143 pp` on `long_p1024` and `-0.501 pp` on warm `golden_france`).
   - **Multi-turn domain-shift bottleneck discovered:** after prose prompts (`long_p1024` + `golden_france`) fill `5,337` protected slots (`75%` of `7,116`), only `1,779` probation slots (`~63/layer`) remain. When a `517`-token coding prompt arrives (`M=64` prefill needing `~270` experts/layer), probation thrashes inside a single prefill pass against stale protected prose experts, collapsing `realistic_coding` hit rate to **`70.83%`** (`69,994.3 MiB` H2D, `143.4 tok/s` prefill).
2. **1-line fix shipped (`arcane/src/models/nemochonk_ops.hpp:549`):**
   - `protected_max_(n_ - (n_ + 3) / 4)` → **`protected_max_(n_ / 2)`** (`1/2` protected / `1/2` probation; doubles probation capacity from `25%` to `50%` with zero extra VRAM, zero new kernels, zero new `getenv()`).

## Live Card-0 ABBA Verification (`A1 → B1 → B2 → A2`, `spec=3`, `lossless`, `kv=f16`, `ctx=4096`)

Single persistent `--serve` session per run (`long_p1024 → R → golden_france → R → realistic_coding`, `B70_PROF=0 B70_NEMOCHONK_PREWARM=ram B70_NEMOCHONK_RAM_INTEGRITY=1 B70_NEMOCHONK_LOOKAHEAD=0`, `FINAL_PASS=1`, `ALL_SHA_OK=True`, `CACHE_MATCH_REPLAY=True`, `TOTAL_NEW_GPU_FAULTS=0`):

- **Exact offline-replay prediction match on all 4 runs:**
  - Arm A (`3/4`, `A1` & `A2`): `slots=7116, hits=216102, misses=36756, evictions=29640, overflow=0, pcie_h2d_MiB=117159.8`
  - Arm B (`1/2`, `B1` & `B2`): **`slots=7116, hits=226496, misses=26362, evictions=19246, overflow=0, pcie_h2d_MiB=84028.9`** (**`-33,130.9 MiB` / `-28.28%` H2D**)
- **Exact full-line `TOKENS` SHA-256 parity across all 4 runs:**
  - `long_p1024`: `2ff286e126fae3afe6f607800bb42d20e0f49aee96aa09e27a7927ab05a3bfbb` (matches Wave-NC10 golden)
  - `golden_france`: `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f` (matches Wave-NC10 golden)
  - `realistic_coding`: `24e1a8cde9cad595e0134d7c3275642f7a9415357ab579ee5918cafd4d7c50a4` (identical across `A1`, `B1`, `B2`, `A2`)

| Prompt / Total | Arm A (`3/4`) Prefill ms | Arm B (`1/2`) Prefill ms | Prefill Δ | Arm A Decode (ms / tok/s) | Arm B Decode (ms / tok/s) | Decode Δ |
|---|---:|---:|---:|---:|---:|---:|
| `long_p1024` (1,138 tok) | `4,410.03` | `4,414.62` | `-0.10%` | `2,043.41` / `62.64` | `2,041.43` / `62.70` | `+0.10%` |
| `golden_france` (6 tok) | `95.06` | `98.00` | `-3.09%` (`+2.9 ms`) | `1,347.59` / `94.98` | `1,342.92` / `95.31` | `+0.35%` |
| **`realistic_coding` (517 tok)** | **`3,616.49`** | **`2,203.44`** | **`+39.07%` (`1.641×` faster)** | `1,374.02` / `93.16` | **`1,317.97` / `97.12`** | **`+4.25%`** |
| **3-prompt totals** | **`8,121.59`** | **`6,716.07`** | **`-17.31%`** | `4,765.01` | **`4,702.32`** | **`-1.32%`** |
| **Prefill + decode total (excl. load/reset)** | **`12,886.60 ms`** | **`11,418.39 ms`** | **`-11.39%` (`1.129×`)** | — | — | — |

Order-bias check: `A1=12,869.1 ms` vs `A2=12,904.1 ms` (`0.27%`); `B1=11,417.2 ms` vs `B2=11,419.6 ms` (`0.02%`).

## Offline 11-Policy Replay Summary (Parity Verified, `overflow=0`)

Exact live-engine parity verified on both traces before sweeping:
- **`spec3` (`MTP-3`, `slots=7116`, `22,682 MiB` / `49.6%`):** `PARITY=PASS sim(h,m,o)=(216102,36756,0) == trace(216102,36756,0)` (unique experts: `long_p1024=9830`, `golden_france=5475`, `realistic_coding=10384`, `combined=12384`).
- **`spec0` (`MTP=0`, `slots=7719`, `24,604 MiB` / `53.8%`):** `PARITY=PASS sim(h,m,o)=(201157,28929,0) == trace(201157,28929,0)` (unique experts: `long_p1024=9588`, `golden_france=4621`, `realistic_coding=10307`, `combined=12252`).

### `auto` Capacity — `slru_1_2_1hit` & Key Policies vs `slru_3_4_1hit` Baseline

| Trace / Mode | Cap | Segment / View | Lookups | `slru_3_4_1hit` | `slru_5_8_1hit` | **`slru_1_2_1hit`** | `lru` | `s3fifo` | `tinylfu_slru` | `belady_opt` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `spec3` warm | `7116` | `combined` all | `252,858` | `85.46%` (`117,160M`) | `+3.17pp` (`-25,567M`) | **`+4.11pp` (`-33,131M`)** | `+4.27pp` (`-34,412M`) | `+3.03pp` | `+0.97pp` | `+8.20pp` (`-66,106M`) |
| `spec3` warm | `7116` | `combined` decode | `129,452` | `94.61%` (`22,249M`) | `+0.60pp` (`-2,493M`) | **`+0.59pp` (`-2,438M`)** | `+0.58pp` (`-2,407M`) | `+0.34pp` | `-2.67pp` | `+3.28pp` (`-13,544M`) |
| `spec3` warm | `7116` | `realistic_coding` all | `75,284` | `70.83%` (`69,994M`) | `+10.55pp` (`-25,312M`) | **`+13.74pp` (`-32,968M`)** | `+14.22pp` (`-34,113M`) | `+10.81pp` | `+6.78pp` | `+23.07pp` |
| `spec3` warm | `7116` | `realistic_coding` decode | `36,778` | `92.64%` (`8,625M`) | `+1.91pp` (`-2,244M`) | **`+1.87pp` (`-2,193M`)** | `+1.92pp` (`-2,250M`) | `+1.49pp` | `-2.97pp` | `+5.41pp` |
| `spec3` cold | `7116` | `combined` all | `252,858` | `86.23%` (`110,947M`) | `+0.92pp` (`-7,443M`) | **`+0.83pp` (`-6,668M`)** | `+0.98pp` (`-7,915M`) | `+0.30pp` | `+0.12pp` | `+3.41pp` |
| `spec3` cold | `7116` | `combined` decode | `129,452` | `92.75%` (`29,931M`) | `+0.45pp` (`-1,849M`) | **`+0.45pp` (`-1,849M`)** | `+0.44pp` (`-1,823M`) | `+0.04pp` | `-0.91pp` | `+2.57pp` |
| `spec0` warm | `7719` | `combined` all | `230,086` | `87.43%` (`92,211M`) | `+3.10pp` (`-22,752M`) | **`+3.33pp` (`-24,439M`)** | `+3.27pp` (`-23,951M`) | `+2.25pp` | `+1.07pp` | `+6.47pp` |
| `spec0` warm | `7719` | `combined` decode | `106,680` | `96.63%` (`11,446M`) | `-0.06pp` (`+194M`) | **`-0.04pp` (`+140M`)** | `-0.04pp` (`+124M`) | `-0.13pp` | `-2.74pp` | `+1.82pp` |
| `spec0` warm | `7719` | `realistic_coding` all | `74,066` | `77.52%` (`53,062M`) | `+9.63pp` (`-22,727M`) | **`+10.34pp` (`-24,410M`)** | `+10.10pp` (`-23,846M`) | `+7.09pp` | `+5.20pp` | `+17.47pp` |
| `spec0` cold | `7719` | `combined` all | `230,086` | `87.77%` (`89,709M`) | `-0.06pp` (`+418M`) | **`+0.08pp` (`-609M`)** | `-0.03pp` (`+191M`) | `-0.25pp` | `-0.39pp` | `+1.58pp` |
| `spec0` cold | `7719` | `combined` decode | `106,680` | `94.32%` (`19,307M`) | `+0.03pp` (`-89M`) | **`+0.05pp` (`-166M`)** | `+0.04pp` (`-140M`) | `-0.04pp` | `-0.77pp` | `+1.57pp` |

### Smaller-VRAM Regimes (`5022` ≈ `15.6 GiB` B580/B60, `3765` ≈ `11.7 GiB`)

- **`5022` slots (`spec0` cold `all`):** `slru_3_4_1hit` `70.35%` · `slru_1_2_1hit` **`72.92%` (`+2.56pp`, `-18.37 GiB` / `-18,806.3 MiB`)** · `lru` `75.42%` (`+5.07pp`) · `tinylfu_slru` `77.12%` (`+6.77pp`). Decode: `slru_3_4_1hit` `89.86%` vs `slru_1_2_1hit` `89.62%` (`-0.24pp`).
- **`3765` slots (`spec0` cold `all`):** All LRU/SLRU policies collapse to `39.4–39.8%` because `M=64` prefill working sets exceed `3765` slots; **`s3fifo` (`60.24%`, `+20.44pp`)** and **`tinylfu_slru` (`64.98%`, `+25.18pp`)** survive cyclic thrashing (though `tinylfu_slru` loses `-2.69pp` on decode: `82.47%` vs `85.16%`). Note: full 11-policy × 4-mode JSON rows are archived in [nemochonk-821-slru-screen-steve-b70s.json](nemochonk-821-slru-screen-steve-b70s.json).

Why `slru_1_2_1hit` beat plain `lru` for production: ties/beats `lru` on `spec0` warm/cold `all`, `spec3` warm/cold `decode`, and doesn't collapse as harshly under scan-heavy `3765`-slot regimes (`+0.5–2.3 pp` over `lru`), while remaining a **1-token** change inside existing `ExpertSlru`.

## Multi-Card Status (`nemochonk_tu.o` on `4× B70 = 128 GiB`)

- **`nemochonk_tu.o` is strictly `1×`-only today (3 independent enforcement points):** `NemoChonkGraph` constructs one device context (`arcane/src/models/nemochonk_graph.hpp:184-197`), `nemochonk_tu.cpp:46-49` rejects anything except one GPU and one sequence, and `b70_engine.cpp:3898-3904` rejects multi-card, `--slots > 1`, and wide modes.
- **Strategic next step (unmeasured feasibility projection):** With `steve-b70s` upgraded to **`4× Intel Arc Pro B70` (`128 GiB` VRAM)**, all **`14,336` routed experts (`44.625 GiB`) + dense/MTP/KV (`~5.1–7.0 GiB`)** fit completely inside **`2× B70` (`64 GiB` VRAM, ~`27.4 GiB/card` under EP2)** or **`4× B70` (`128 GiB` VRAM)** with **zero PCIe H2D** — eliminating 100% of the remaining **`82.06 GiB` (`84,028.9 MiB`)** H2D traffic per 3-prompt session (vs `114.41 GiB` / `117,159.8 MiB` before this fix).

## Verification, Gates & Audits

- **CPU unit tests (ASan+UBSan `-Werror`):** `test_nemochonk_ops_cpu` **`1,509,121 / 1,509,121 PASS` (`failures=0`)**, including new explicit `protected_count() == slots / 2` cap test for `slots ∈ {512, 7116}` (`kMaxSlots` tested for constructor clamping only).
- **Static env gate:** `arcane_kernel_gate.py env-check --no-allowlist` **`ok=true`** (`69` scanned, `0` violations).
- **`.ze_info --baseline`:** `ZEINFO_RC=0`, **`images=76, kernels=6590, spills=19, private_kernels=17, thread_buffer_kernels=42, new_or_changed=[]`**.
- **Read-only audits:**
  - **Kimi K3.2 Flash (`high`):** `PASS-with-notes (0 P0 / 0 P1 / 5 informational P2 notes)` — independent C++ SLRU port matched 0 errors across all modes/traces, verified cold `BeladyOpt` global vs local positions identical (`0` diffs), verified all 1,408 JSON rows' math identities.
  - **Codex Astra 6.3 (`xhigh`):** **`PASS-with-notes (0 P0 / 0 P1 / 5 P2 notes → folded into receipt)`** — independently recomputed `41/41` ABBA summary fields, `352/352` warm replay rows, and in-memory replay of all `5,516` access records; confirmed `0` UB/edge-case defects, `.ze_info` parity, and all 3 `1×`-only enforcement points. (All 5 P2s addressed in receipt text: exact `32.35 / 82.06 / 18.37 GiB` units, narrowed stationary `0.14 pp` wording, prefill+decode label, `kMaxSlots` test scope note, and ABBA `±0.15 MiB` tolerance disclosure — actual values matched at printed precision.)
