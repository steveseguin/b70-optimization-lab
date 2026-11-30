# Inkling-2-Mini B70 Scoreboard & Active Bottlenecks

Single-page operational summary for `experiments/own-xpu-runtime/inkling2/` (so agents do not have to parse the 150 KB chronological [`README.md`](README.md) on every turn). Step-by-step user guide & concurrency matrices live in [`QUICKSTART.md`](QUICKSTART.md); machine-readable history lives in [`data/scoreboard.csv`](data/scoreboard.csv); closed ideas live in [`DO-NOT-REPEAT.md`](DO-NOT-REPEAT.md).

- **Model:** `unsloth/Inkling-2-Mini-GGUF` `UD-IQ4_XS` (`15.73 GB`, rev `45fd0876`) + optional lossless drafters (`dflash2-Inkling-2-Mini-Q8_0.gguf`, `514 MiB` converted from `incoai/Inkling-2-Mini-DFlash2`, OR `dspark-Inkling-2-Mini-Q8_0.gguf`, `402 MiB` — auto-detected by `INK_DRAFT=<gguf>`) + `mmproj-BF16.gguf`
- **Host & Cards:** `steve-TURIND8-2L2T` — **all 6 Intel Arc Pro B70 cards (`0–5`) authorized** (`f00b40a5a7` removed the model-introduced card-0 refusal; 6-card gate passed with 0 faults).
- **Exactness bar:** Bit-exact / lossless against baseline v8 (exact XMX NVFP4 experts + exact XMX Q8_0/Q6_K attention + exact XMX layers 20–23 experts, IEEE `-fp-model=precise`; `15/15` `check-exact.sh` + `13/13` 1×B70 DFlash2 + `5/5` 2×B70 split DFlash2 ALL PASS, `0` GPU faults).
- **Installed Binaries:** `/home/steve/inkling-serve/bin/ink_run` on Win #36 `a3518b1dfb` (`SHA-256 7f800e50…9d55026`, `16→16` spills / `0` new spills from all 16 DFlash2 kernels); `/home/steve/inkling-serve/bin/ink_run_multi` on `53a779e27e` (`SHA-256 abc8d8c2…dfdf7b2`).
- **Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `issues: []`):**
  - **Win #36 DFlash2 (`a3518b1dfb`):** `1×B70` DFlash2 `code-v1` **`181.8 tok/s`** (peak `187.9`, `78.1%` accept, `3.724` meanLen; `cmx39koeq0026ny01slozp0z3`), `1×B70` DFlash2 `reasoning-v1` **`180.5 tok/s`** (peak `183.7`, `73.8%` accept, `3.657` meanLen; `cmx39l7ok0029ny01pu7mdteq`), `2×B70` Split (cut 25, 1M-capable) DFlash2 `reasoning-v1` **`171.6 tok/s`** (peak `178.2`, `74.6%` accept, `3.531` meanLen; `cmx39lxjr002cny01x32heuru`).
  - **Win #35 DSpark & Plain (`53a779e27e`):** `1×B70` DSpark `code-v1` **`174.1 tok/s`** (`cmx31qg420008ny01gis9m6kb`), `1×B70` DSpark `reasoning-v1` **`170.0 tok/s`** (`cmx31qgda000bny010obvsj2l`), `1×B70` Plain `reasoning-v1` **`100.5 tok/s`** (`cmx31qgkc000fny01kv16x3eh`), `2×B70` Split (cut 25) DSpark `reasoning-v1` **`159.7 tok/s`** (`cmx31qgrj000jny01nvcwtxmp`).
- **Cold 12-Prompt OpenAI Realistic Suite (`INK_SERVE_SNAP=0`, `cached_tokens == 0`, 6 fresh servers 12/12 `6,144` tokens bit-identical, `0` GPU faults):** Plain **`102.94–103.67 tok/s`** (`1,690.8` reading probe), DSpark **`138.59–141.44 tok/s`** (`1,584.0` reading probe), **DFlash2 `155.76–160.10 tok/s`** (`+13.2%` over DSpark, `+54.4%` over Plain!).

---

## Current Best Verified Numbers (as of 2026-11-30, Win #36 `a3518b1dfb` native DFlash2 + Win #35 `INK_NVSP=1` + Win #33 `ink_run_multi` wide upgrade)

### Single-Card Performance (1× B70)

| Context | Prompt (tok/s) | Plain Decode (tok/s) | DSpark Decode (tok/s) | **DFlash2 Decode (tok/s)** | Notes / Evidence |
|---|---:|---:|---:|---:|---|
| Short (`code 319t` EOS / `haiku 64t`) | — | **103.37–103.95** (c0 `code 319t` **103.95**; 6c cold `256t` **103.37**) | **184.80** (`code 319t` EOS, `3.41` tok/chk) / **132.17** (`haiku 64t`, `2.26` tok/chk) | **218.68** (`code 319t` EOS, **`+18.3%` vs DSpark, `2.10×` plain**, `4.50` tok/chk, `84.8%` accept; fixed `k=7` `5.05` tok/chk) / **169.56** (`haiku 64t`, **`+28.3%` vs DSpark**, `3.10` tok/chk, `82.4%` accept) | Win #36 (`a3518b1dfb`: 5 SWA-2048 layers, `block_size=8`, grouped 2-tap conv, top-16 bilinear lattice selector `after_correction` softcap 30.0, `+645 MiB` VRAM, constant `80 MiB` KV ring; `0` new spills `16→16`) + Win #35 (`INK_NVSP=1`, `176.1 tok/s` 4-seq) |
| `<2K` (`long1900`, inside SWA-2048) | — | — | **136.90** | **149.85** (**`+9.5%` vs DSpark**) | Win #36 (`a3518b1dfb`, Card 0): DFlash2 beats DSpark cleanly whenever the referenced context sits within the 2,048-token sliding window |
| 3K (`3,127` tok, doc-start summary outside SWA-2048) | **1,913–2,015** (`+0.48%` 6c plain, `+0.47%` 6c DSpark; solo c0 **2,015.2**!) | **96.50–97.12** (6c cold `256t` **96.50** `6/6` +1.22%, c0 **96.85**; `long 512t` **97.12**!) | **165.28–165.30** (`long 768t`, `3.19` tok/chk — **best >2K back!**; 6c cold `256t` **154.94**, c0 **157.09**) | **121.01** (`long 768t`, `2.37` tok/chk — pure SWA-2048 cannot see >2K back) | **Drafter guidance:** Pick **DFlash2** for code, reasoning, math, chat & recent-2K tasks; pick **DSpark** (full-attention layer 1) for long-document needle/summarization `>2K` back |
| 31K (`31,270` tok) | **1,651–1,743** (**+0.23%** Win #25 5/6 cards, `−45.7 ms`!) | ~70.5+ | **119.7–124.0+** | *(use DSpark for >2K needle)* | Win #25 (`427dbd9491`: 6c mean **1,650.88**, c0 **1,742.6**; App 47 8-row `attn_flash_dec` `3,356→482 µs / −85.6%` & `6.5×` less energy on 32K Tier-1) |
| 100K | **1,110–1,207+** plain / **1,089–1,185+** DSpark | ~52.8–54.8+ | **55.0–57.3** (`+F32_HI16`) | *(constant 80 MiB KV ring)* | `427dbd9491` (App 47 128K Tier-1 `12,119→1,605 µs / −86.8%`, `4.1×` less energy) + `137fc13c1c` + `a131fcb7ab` + `edfd7f95bc` |
| 200K | **777–834+** plain / **769–825+** DSpark (**+5.77%**) | ~40.9–41.1+ | **81.2–84.2+** (`c200k` 256t) / **98.4–99.6** | *(constant 80 MiB KV ring)* | `427dbd9491` + `137fc13c1c` + `a131fcb7ab` (+6.75% plain) + `edfd7f95bc` (+5.77% DSpark skip) + `9485a273ed` |
| 530K needle | **351.6+** | **22.5** | **45.8** (515K) | *(constant 80 MiB KV ring)* | Fits on 1 card; both hidden facts exact |

### Multi-Card Split & Shared-Cache Performance (Host-Staged, 0 Card Faults)

| Topology | 3K / 31K Prompt | 100K Prompt | 200K Prompt | 200K Decode (Shared) | 1M Needle Prompt | 1M Decode Plain | 1M Decode DSpark |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cards (`0–1` / `1+2`) | **2,233 / 2,838** (`+22/+13%`) | 1,962 tok/s (1.89×) | 1,425 tok/s (1.99×) | 51.9 plain / 77.8 DSpark | 400.9 tok/s | 12.56 (19.37 first 200) | **33.97 tok/s** |
| 4 cards (`0–3` / `1–4`) | **3,052 / 4,623** (`+74/+38%`) | **3,709 tok/s** (`+3.1%`) | 2,786 tok/s (3.83×) | 59.4 plain / 84.9 DSpark | 795.7 tok/s | 16.01 (28.18 first 200) | **48.18 tok/s** |
| 5 cards (`1–5`) | — | 3,857 tok/s (3.70×) | **3,076 tok/s** | **58.9 plain** (`59.4` P=3) / **89.3 DSpark** (`+5.6/+3.8%`) | 812.8 tok/s | 16.64 (34.78 first 200) | **62.29 tok/s** |
| 6 cards (`0–5`, cuts `7,15,23,30,37`) | **3,149 / 5,997** (`+89/+71%`) | **4,793.8** plain / **4,568.2** DSpark (`+3.6%`) | **3,470.7** plain / **3,390.8** DSpark (`+1.7%`) | **65.14 plain / 138.69 DSpark** (post-R11!) | **891.6 tok/s** (**+9.7%** vs 5c) | — | **68.59 tok/s** (**+10.1%** vs 5c) |

*(Serving default: `INK_SHARD_MIN=32768`, cards `0–5` enabled in `serve/config.json`, server stopped during optimization.)*

### High-Concurrency Lossless Serving (`ink_run_multi`, `INK_SPEC=0` — Win #33)

Separate `-DINK_WIDE_MULTI` target (`ink_run` byte-identical, `0` `c=1`/DSpark impact). Verified 100% FP32-logit & ID `IDENTICAL` across `c=1..32`, `INK_WIDE_FULLK_V3=1`, `INK_WIDE_CTL3=1`, `MIX_NS_RMS` (`NTOK_MAX=32`), wide `WG=512` short-window attention, `INK_RING9=auto`/`1`, and `2×B70` Split+Wide (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`) against frozen Win #19 `ink_run` (`0` GPU faults, `0` extra VRAM, `0` new spills `16→16`):

| Concurrency / Mode (`n_gen=64`, fixed occupancy) | Phase 1A (`1000a69cb8`) | Phase 3B (`Win #24`) | Win #30 (`fe9680a730`) | **Win #33 (`ink_run_multi`)** | Per-User | Measured `2×B70` (`cards 0+1`) |
|---|---:|---:|---:|---:|---:|---|
| **`c=16 @ 2K`** (`256p`, 1×B70) | 120.75 | 327.04 | 399.51 | **403.15 tok/s (+0.91%!)** | **25.20** | `2×B70 DP c=32`: `780.98+ tok/s` |
| **`c=32 @ 2K`** (`256p`, 1×B70) | 183.44 | 462.48 | 577.56 | **581.50 tok/s (+0.68%!)** | **18.17** | **`2×B70 DP c=64`: `1,135.94 tok/s` (`17.75/u`!)** |
| **`c=32 @ 8K`** (`INK_RING9=1`, `256p`, 1×B70) | *OOM* | 403.08 | 576.30 | **577.96 tok/s (+0.29%!)** | **18.06** | **`2×B70 Split+Wide c=32 @ 8K`: `574.54 tok/s` (`2K`p!)** |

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
