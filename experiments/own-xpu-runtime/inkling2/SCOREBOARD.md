# Inkling-2-Mini B70 Scoreboard & Active Bottlenecks

Single-page operational summary for `experiments/own-xpu-runtime/inkling2/` (so agents do not have to parse the 150 KB chronological [`README.md`](README.md) on every turn). Step-by-step user guide & concurrency matrices live in [`QUICKSTART.md`](QUICKSTART.md); machine-readable history lives in [`data/scoreboard.csv`](data/scoreboard.csv); closed ideas live in [`DO-NOT-REPEAT.md`](DO-NOT-REPEAT.md).

- **Model:** `unsloth/Inkling-2-Mini-GGUF` `UD-IQ4_XS` (`15.73 GB`, rev `45fd0876`) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`0.40 GB`) + `mmproj-BF16.gguf`
- **Host & Cards:** `steve-TURIND8-2L2T` — **all 6 Intel Arc Pro B70 cards (`0–5`) authorized** (`f00b40a5a7` removed the model-introduced card-0 refusal; 6-card gate passed with 0 faults).
- **Exactness bar:** Bit-exact / lossless against baseline v8 (exact XMX NVFP4 experts + exact XMX Q8_0/Q6_K attention + exact XMX layers 20–23 experts, IEEE `-fp-model=precise`).
- **Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `53a779e27e`):** `1×B70` DSpark `code-v1` **`174.1 tok/s`** (`cmx31qg420008ny01gis9m6kb`), `1×B70` DSpark `reasoning-v1` **`170.0 tok/s`** (`cmx31qgda000bny010obvsj2l`), `1×B70` Plain `reasoning-v1` **`100.5 tok/s`** (`cmx31qgkc000fny01kv16x3eh`), `2×B70` Split (cut 25) DSpark `reasoning-v1` **`159.7 tok/s`** (`cmx31qgrj000jny01nvcwtxmp`).
- **Cold 12-Prompt OpenAI Realistic Suite (`INK_SERVE_SNAP=0`, `cached_tokens == 0`, 4 fresh servers 12/12 bit-identical, `0` GPU faults):** Plain **`102.94–103.67 tok/s`** (`1,690.8` reading probe), DSpark **`138.59–141.44 tok/s`** (`1,584.0` reading probe).

---

## Current Best Verified Numbers (as of 2026-11-30, Win #35 single-card `INK_NVSP=1` + flat `W::w_bytes` + Win #33 `ink_run_multi` wide upgrade)

### Single-Card Performance (1× B70)

| Context | Prompt (tok/s) | Plain Decode (tok/s) | DSpark Decode (tok/s) | Notes / Evidence |
|---|---:|---:|---:|---|
| Short (`haiku`/`code`) | — | **103.37–103.91** (6c cold `256t` **103.37** `6/6` +1.21%, c0 **103.73**; `code 319t` **103.91**!) | **169.96–172.45** (6c cold `256t` **169.96** `6/6` +2.24%, c0 **172.45**; **184.03** `code 319t` full EOS!) | Win #35 (`INK_NVSP=1` `40/40` NVFP4 `SEP_PACK` 58.3% scale bytes + pre-unpacked `RAW8` prompt sidecar + zero-alloc `CertView` + flat `W::w_bytes` + live `O(log N)` `Device::owned_rem`; `0` new spills `16→16`, `515K` auto-skip `0 B` extra VRAM, **`176.1 tok/s` 4-seq record!**) |
| 3K (`3,127` tok) | **1,913–2,015** (`+0.48%` 6c plain, `+0.47%` 6c DSpark; solo c0 **2,015.2**!) | **96.50–97.12** (6c cold `256t` **96.50** `6/6` +1.22%, c0 **96.85**; `long 512t` **97.12**!) | **154.94–157.09** (6c cold `256t` **154.94** `6/6` +1.99%, c0 **157.09**; **165.30 tok/s** `long 768t`!) | Win #35 (`24/24` 6-card Latin-square wins vs Win #34 & `INK_NVSP=0`; `long 768t` c0 **`165.30 vs 162.53 tok/s` (+2.77 tok/s / +1.71%!)**, `0` GPU faults) |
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
