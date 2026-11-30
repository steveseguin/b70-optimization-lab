# Inkling-2-Mini B70 Scoreboard & Active Bottlenecks

Single-page operational summary for `experiments/own-xpu-runtime/inkling2/` (so agents do not have to parse the 150 KB chronological [`README.md`](README.md) on every turn). Machine-readable history lives in [`data/scoreboard.csv`](data/scoreboard.csv); closed ideas live in [`DO-NOT-REPEAT.md`](DO-NOT-REPEAT.md).

- **Model:** `unsloth/Inkling-2-Mini-GGUF` `UD-IQ4_XS` (`15.73 GB`, rev `45fd0876`) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`0.40 GB`) + `mmproj-BF16.gguf`
- **Host & Cards:** `steve-TURIND8-2L2T` — **all 6 Intel Arc Pro B70 cards (`0–5`) authorized** (`f00b40a5a7` removed the model-introduced card-0 refusal; 6-card gate passed with 0 faults).
- **Exactness bar:** Bit-exact / lossless against baseline v8 (exact XMX NVFP4 experts + exact XMX Q8_0/Q6_K attention + exact XMX layers 20–23 experts, IEEE `-fp-model=precise`).

---

## Current Best Verified Numbers (as of 2026-11-29, Win #32 single-card R17 mega-bundle + Win #30 `ink_run_multi` wide turbo)

### Single-Card Performance (1× B70)

| Context | Prompt (tok/s) | Plain Decode (tok/s) | DSpark Decode (tok/s) | Notes / Evidence |
|---|---:|---:|---:|---|
| Short (`haiku`/`code`) | — | **101.88–102.15** (cold `code 256t`; **102.74** steady-state `+17 µs/tok`!) | **165.81–168.69** (**+3.76%** Win #32 6/6 cards!) | Win #32 (`INK_CTL_DOWN_M=1` + `INK_MOE_FOLD_OPT=1` + `INK_ATTN_IN_PE=1` + `INK_ROUTER_WIDE=1` + `INK_XQ_DOWN_TAIL=1`, `0` new spills `16→16`, `0` extra VRAM; DSpark 6c med **`164.94`** / mean **`165.81`** `6/6` cards, solo c0 **`168.69 tok/s` (+6.11 tok/s!)**; plain `ON vs OFF` `6/6` on `code 256t`, steady-state **`102.74 tok/s`**, cold c0 `102.15`; 4-seq **`171.0 tok/s`** record!) |
| 3K (`3,127` tok) | **1,901.5–2,002.5** (Win #32 solo c0 **2,000.1**) | **93.65–95.34** (`long 256t` c0 **95.34**; `long 64t` c0 94.16) | **151.43–154.59** (**+3.81%** Win #32 6/6 cards!) | Win #32 (3K DSpark 6c med **`150.52`** / mean **`151.43`** `6/6` cards, solo c0 **`154.59 tok/s` (+5.68 tok/s!)** — **smashed 150+ tok/s at 3K!**; 3K plain `ON vs OFF` `6/6` cards, `long 256t` c0 `95.34 vs 95.32` BASE!) |
| 31K (`31,270` tok) | **1,651–1,743** (**+0.23%** Win #25 5/6 cards, `−45.7 ms`!) | ~70.5+ | **119.7–124.0+** | Win #25 (`427dbd9491`: 6c mean **1,650.88**, c0 **1,742.6**; App 47 8-row `attn_flash_dec` `3,356→482 µs / −85.6%` & `6.5×` less energy on 32K Tier-1) |
| 100K | **1,110–1,207+** plain / **1,089–1,185+** DSpark | ~52.8–54.8+ | **55.0–57.3** (`+F32_HI16`) | `427dbd9491` (App 47 128K Tier-1 `12,119→1,605 µs / −86.8%`, `4.1×` less energy) + `137fc13c1c` + `a131fcb7ab` + `edfd7f95bc` |
| 200K | **777–834+** plain / **769–825+** DSpark (**+5.77%**) | ~40.9–41.1+ | **81.2–84.2+** (`c200k` 256t) / **98.4–99.6** | `427dbd9491` + `137fc13c1c` + `a131fcb7ab` (+6.75% plain) + `edfd7f95bc` (+5.77% DSpark skip) + `9485a273ed` |
| 530K needle | **351.6+** | **22.5** | **45.8** (515K) | Fits on 1 card; both hidden facts exact |

### Multi-Card Split & Shared-Cache Performance (Host-Staged, 0 Card Faults)

| Topology | 3K / 31K Prompt | 100K Prompt | 200K Prompt | 200K Decode (Shared) | 1M Needle Prompt | 1M Decode Plain | 1M Decode DSpark |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cards (`0–1` / `1+2`) | **2,233 / 2,838** (`+22/+13%`) | 1,962 tok/s (1.89×) | 1,425 tok/s (1.99×) | 51.9 plain / 77.8 DSpark | 400.9 tok/s | 12.56 (19.37 first 200) | **33.97 tok/s** |
| 4 cards (`0–3` / `1–4`) | **3,052 / 4,623** (`+74/+38%`) | **3,709 tok/s** (`+3.1%`) | 2,786 tok/s (3.83×) | 59.4 plain / 84.9 DSpark | 795.7 tok/s | 16.01 (28.18 first 200) | **48.18 tok/s** |
| 5 cards (`1–5`) | — | 3,857 tok/s (3.70×) | **3,076 tok/s** | **58.9 plain** (`59.4` P=3) / **89.3 DSpark** (`+5.6/+3.8%`) | 812.8 tok/s | 16.64 (34.78 first 200) | **62.29 tok/s** |
| 6 cards (`0–5`, cuts `7,15,23,30,37`) | **3,149 / 5,997** (`+89/+71%`) | **4,793.8** plain / **4,568.2** DSpark (`+3.6%`) | **3,470.7** plain / **3,390.8** DSpark (`+1.7%`) | **65.14 plain / 138.69 DSpark** (post-R11!) | **891.6 tok/s** (**+9.7%** vs 5c) | — | **68.59 tok/s** (**+10.1%** vs 5c) |

*(Serving default: `INK_SHARD_MIN=32768`, cards `0–5` enabled in `serve/config.json`, server stopped during optimization.)*

### High-Concurrency Lossless Serving (`ink_run_multi`, `INK_SPEC=0` — Phase 3B Win #24)

Separate `-DINK_WIDE_MULTI` target (`ink_run` byte-identical, `0` `c=1`/DSpark impact). Verified 100% FP32-logit & ID `IDENTICAL` across `c=1..32`, `INK_WIDE_MOE=1`, `INK_WIDE_FULLK=1`, `INK_WIDE_DENSE=2`, `INK_WIDE_XQ=1`, `INK_WIDE_OUT=1`, `INK_WIDE_PREP=1`, `INK_SWA_CS1=1`, `INK_RING9=auto`/`1`, real EOS `200006`, and grouped attention `30+2` / `11+5` against frozen Win #19 `ink_run` (`0` GPU faults):

| Concurrency / Mode (`n_gen=64`, fixed occupancy) | Phase 1A (`1000a69cb8`) | Phase 2C (`dbcf66841d`) | Phase 3A (`4cae2f72ec`) | **Phase 3B `C.TR8.S2` (`INK_WIDE_PREP=1`)** | Per-User | Measured `2×B70 DP` (`cards 0+1`) |
|---|---:|---:|---:|---:|---:|---|
| `c=1 @ 2K` (1×B70) | 88.55 | 88.55 | 88.55 | **88.55 tok/s** | 88.55 | matches `ink_run` baseline |
| `c=4 @ 2K` (1×B70) | 170.86 | 170.86 | 170.86 | **170.86 tok/s** | 42.71 | `XSmall3`, `<=8` |
| `c=8 @ 2K` (1×B70) | 233.75 | 233.75 | 233.75 | **233.75 tok/s** | 29.22 | `XSmall3`, `<=8` |
| **`c=16 @ 2K`** (1×B70) | 120.75 | 305.46 | 313.54 | **327.04 tok/s (2.71×!)** | **20.44** | **`2×B70 DP c=32`: `641.29 tok/s` (`20.04/u`!)** |
| **`c=32 @ 2K`** (1×B70) | 183.44 | 407.36 | 444.00 | **462.48 tok/s (2.52×!)** | **14.45** | **`2×B70 DP c=64`: `903.49 tok/s` (`14.12/u`!)** |
| **`c=16 @ 8K`** (1×B70) | 114.55 | 280.45 | 287.59 | **295.84 tok/s (2.58×!)** | **18.49** | **`2×B70 DP c=32 @ 8K`: `580.56 tok/s` (`18.14/u`!)** |
| **`c=32 @ 8K` ON 1×B70** (`auto ring 1152`) | *OOM* | 359.59 | 389.21 | **403.08 tok/s (+45.7%!)** | **12.60** | **`2×B70 DP c=64 @ 8K`: `790.24 tok/s` (524K KV pos!)** |

**Measured `2×B70` Long-Context Envelope (Win #26 `16a1b6560b` — SWA Slab Packing + `2×B70` Split+Wide `INK_SPLIT=24`, `0` faults):**
- **SWA Contiguous Slab Packing VRAM Recovery:** `1×B70 c=32 @ 8K` `0.99 →` **`2.87 GiB` driver-free (`+1.88 GiB` recovered!)**; `2×B70 DP c=32 @ 24K` (`c=16/card`) `0.85–0.97 →` **`1.92 GiB` driver-free (`+0.95–1.07 GiB`/card!)**.
- **`2×B70 DP` (`cards 0+1`, `INK_RING9=1`, `16K` bit-exact `IDENTICAL`):**
  - `c=32 @ 16K` (524K KV pos): **`505.44 tok/s`** (`15.79/u`, `25.82 GiB`, `4.86 GiB` free) | `c=32 @ 20K` (655K KV pos): **`483.35 tok/s`** (`15.10/u`, `27.83 GiB`, `2.85 GiB` free) | `c=32 @ 24K` (786K KV pos): **`450.11 tok/s`** (`14.07/u`, `29.83 GiB`, **`1.92 GiB` free w/ slab!**)
  - `c=16 @ 32K` (524K KV pos): **`335.24 tok/s`** (`20.95/u`, `24.38 GiB`, `6.78 GiB` free) | `c=16 @ 48K` (786K KV pos): **`334.66 tok/s`** (`20.92/u`, `28.40 GiB`, `2.75 GiB` free)
- **`2×B70` Split+Wide (`INK_SPLIT=24`, `cards 0+1`, `6/6` verifies `IDENTICAL` — breaks `24K` DP VRAM wall up to 1M concurrent KV positions!; Win #28 `INK_SPLIT_PIPE=1` continuous 2-microbatch pipeline achieves 100.0% H/T overlap):**
  - `c=32 @ 8K` fixed (2K prompt, 262K KV pos): `434.72 →` **`555.67 tok/s`** (**`+27.8%`**, `17.40/u`, `11.70 / 11.09 GiB` free; draining occupancy `387.19 →` **`469.87 tok/s`**, `+21.4%`)
  - `c=32 @ 16K` (524K KV pos, serial baseline): **`327.96 tok/s`** (`10.25/u`, `7.68 / 7.06 GiB` free)
  - `c=32 @ 24K` (786K KV pos, serial baseline): **`281.08 tok/s`** (`8.78/u`, `5.83 / 5.22 GiB` free)
  - **`c=32 @ 28K` (`917,504` KV pos, `INK_RING9=auto`):** `256.90 →` **`381.67 tok/s`** (**`+48.6%` / `+124.8 tok/s`!**, **`11.97/u`**, **`3.82 / 3.20 GiB` free**)
  - **`c=32 @ 32K` (`1,048,576` = 1M KV pos!, `INK_RING9=1`):** `243.11 →` **`366.21 tok/s`** (**`+50.6%` / `+123.1 tok/s`!**, **`11.49/u`**, **`1.81 / 1.19 GiB` free**; `INK_RING9=auto` cleanly rejects `< 2 GiB` reserve)

**Live OpenAI HTTP Serving (`serve/server.py`, 2×B70 DP `cards 0+1`, `max_tokens=256`, `temperature=0`, `cached_tokens=0`, `0` faults):**
- **`c=32` (`seqs_per_card=16`, `seq_ctx=8192`, `23.99 GiB`/card):** **`610.07 tok/s` end-to-end HTTP** (`8,192` tok in `13.43 s`, **`19.77 tok/s/user`** mean, `100%` token-ID exact vs `c=1`).
- **`c=64` (`seqs_per_card=32`, `seq_ctx=8192`, `28.76 GiB`/card):** **`753.62 tok/s` end-to-end HTTP** (`16,384` tok in `21.74 s`, **`12.36 tok/s/user`** mean, `100%` token-ID exact vs `c=1`).

---

## Active Bottleneck Budget & Floors (Single Card)

- **Short-context 1-token decode (~11.21 ms/step, 791 launches/step, 98% GPU busy):**
  - `moe_gate_up`: **2.65 ms** (48 launches, ~55.2 µs each; NVFP4 4-bit decode instruction-bound, ~170 instr/step)
  - `w:attn_in_xe`: **1.87 ms** (48 launches, ~39.0 µs each)
  - `moe_down`: **1.36 ms** (48 launches, ~28.4 µs each; ~468 GB/s bench floor)
  - `w:attn_output` + norms/routing/conv/mix: **~5.1 ms**
  - **Open single-card decode leads:** recover the v5→v6 plain-decode `−1.7%` slowdown (~2% post-ESIMD kernel slowdown); reduce NVFP4 1-token decode instructions in `XFull`; calibrate/prune DSpark verification cost and multi-token check kernels (2–8 tokens).
- **Long-context prompts (power-bound at 275 W PL2, ~2.45–2.60 GHz):**
  - Judge prompt kernels by **Joules per launch**, not isolated wall time.
  - 100K budget: full attention ~41% (FP32 FMA ~79% peak), experts ~31% (exact DPAS ~24 pJ/MAC), attention matrices ~13%, `moe_tiles`/misc ~15%.
  - **Open single-card prompt experiment (issue #87, untested here).** For a 1,024-token append at 32K and 128K depth, test whether assigning 128-key blocks of full attention to more workers pays for writing partial results and folding them. Use the current fused prompt tile as control, keep the FP32 block arithmetic and ascending fold, and compare logits, total append time and joules. The existing block-parts path is an exactness reference. The earlier three-part XMX score trial is already closed. [Contributor’s split control and test details](../../../community/ljedrz-inkling2-sycl/STATUS.md#experiments-worth-screening)
- **Long-context decode (>100K):**
  - Memory-bandwidth bound reading 32 KB/pos KV cache (`~518–533 GB/s` of 608 GB/s peak); primary gains come from DSpark acceptance/skip policy, multi-card KV sharing (`INK_SHARD_COPY`), and check-step attention efficiency.

---

## Standard Commands (Two-Tier Workflow)

```bash
# 1. Build (strict IEEE, ~15-60s)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run /home/steve/inkling-work/bin/ink_run_cand

# 2. Fast 1-card exactness screen (~60-90s, card 0 default)
experiments/own-xpu-runtime/inkling2/scripts/check-fast.sh /home/steve/inkling-work/bin/ink_run_cand 0

# 3. Parallel 6-card single-card experiment wave (cards 0-5 simultaneously)
experiments/own-xpu-runtime/inkling2/scripts/run-wave.sh /tmp/wave.arms /mnt/fast-ai/inkling-cache/tests/wave-out

# 4. Full 15-check exactness gate (winners only, 5 cards in parallel)
experiments/own-xpu-runtime/inkling2/scripts/check-exact.sh /home/steve/inkling-work/bin/ink_run_cand

# 5. Lint DO-NOT-REPEAT.md before committing any closed arm
experiments/own-xpu-runtime/inkling2/scripts/lint-do-not-repeat.py
```
