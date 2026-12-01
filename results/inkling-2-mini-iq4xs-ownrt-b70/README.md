# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-12-01, Win #49 + Win #50A)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at production commits **`5c14b86669` (`ink_run`, Win #49+#50A)**, **`ad89ab4faf` (`server.py`, Win #48)**, and **`586f898204` (`ink_run_multi`, Win #43)** — **`16→16` spills (`ZERO_CANDIDATE_SPILLS`), `15/15 check-exact.sh`, `146/146` Codex audits, `708/708` + `107/107` ASan+UBSan, `424/424` GPU exact, `ZERO_GPU_FAULTS`**:
- **`ink_run` (Win #49+#50A, `5c14b86669`):** `/home/steve/inkling-serve/bin/ink_run`, SHA-256 `b2f24530409485768d4b79d49ffc3ff6e865405ec4f073631adba4e316e57d0a` (`133 MiB`, rollback `ink_run.win48`) — adds **Win #49** (`TP=4` 4-way partitioned prefill `+32.9%..+38.2%` & `−108 MiB` host RAM, `7.0×` multi-threaded DFlash2 cold load `15.98 s → 2.28 s` cutting full server boot to `6.26 / 7.82 / 9.89 s`, and `REDUCE4_SIMD_MIN=65536`) + **Win #50A** (`XSmall3SLM` `INK_XSMALL3_SLM=1`, parallel-K SLM-folded NVFP4 MoE eliminating `44` `moe_fold` launches/step, `+2.56%..+3.62%` `1×B70` & `+0.88%` `TP=2`) on top of Win #48 `4×B70 TP=4` and Wins #34–#47.
- **`server.py` (Win #48, `ad89ab4faf`):** `/home/steve/inkling-serve/server.py`, SHA-256 `b7dd2a150567ed634578835474704fa172be72b282f1ae1e57272be0d837aeb7` — native `"tp4": true, "cards": [[0, 1, 2, 3]]` + `@@TP4` handshake and quad-card lock in `scripts/on-card.sh`.
- **`ink_run_multi` (Win #43, `586f898204`):** `/home/steve/inkling-serve/bin/ink_run_multi`, SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6` — unchanged (`#ifndef INK_WIDE_MULTI` isolated).

Step-by-step build and usage guide (including `4×B70 TP=4` up to 2M ctx, `2×B70 TP=2` up to 1M ctx, and DFlash2 vs DSpark selection): [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (`1×B70`, `2×B70 TP=2`, & `4×B70 TP=4`, OpenAI `/v1/chat/completions`, 512-Token Cap)

Eight fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`) — six `1×B70` servers (2 Plain, 2 DSpark, Win #49+#50A Server 1 c1 + Win #44 Server 2 c3), **1 Win #49+#50A `2×B70 TP=2` server**, and **1 Win #49+#50A `4×B70 TP=4` server (`5c14b86669`, `0.0%` idle CPU)**. Every request verified `cached_tokens == 0` (`12/12`), `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 (Win #35) | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 (Win #35) | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |
| **Server 1 (card 1)** | **DFlash2 (`INK_SPEC=7`, Win #49+#50A) 1× B70** (`6.26 s` boot) | **173.98** | **177.14** | **143.07** | **134.10** | **229.1** | [realistic-dflash2-server1-c1.json](realistic-dflash2-server1-c1.json) ([health](health-dflash2-c1.json)) |
| **Server 2 (card 3)** | **DFlash2 (`INK_SPEC=7`, Win #44) 1× B70** | **178.11** | **181.34** | **146.65** | **134.14** | **226.6** | [realistic-dflash2-server2-c3.json](realistic-dflash2-server2-c3.json) |
| **TP=2 Server (cards 0+1)** | **DFlash2 (`INK_TP2=0,1`, Win #49+#50A) 2× B70 TP=2** (`7.82 s` boot) | **210.69** | **212.82** | **166.17** | **156.46** | **170.4** | [realistic-dflash2-tp2-c01.json](realistic-dflash2-tp2-c01.json) ([health](health-dflash2-tp2-c01.json)) |
| **TP=4 Server (cards 0–3)** | **DFlash2 (`INK_TP4=0,1,2,3`, Win #49+#50A) 4× B70 TP=4** (`9.89 s` boot) | **244.45** | **243.76** | **187.98** | **177.46** | **140.3** | [realistic-dflash2-tp4-c0123.json](realistic-dflash2-tp4-c0123.json) ([health](health-dflash2-tp4-c0123.json)) |

**Exactness & invariance notes:**
- **`1×B70` (6 servers, 100% bit-identical):** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and `output_sha256`** across Plain, DSpark, **DFlash2** (`173.98–178.11 tok/s` CB100; Win #49+#50A c1 hit `134.10` wall `+1.67%` vs Win #44 `131.90` with `6.26 s` cold boot), and all prior `1×B70` baselines.
- **`2×B70 TP=2` & `4×B70 TP=4` (opt-in `INK_TP2` / `INK_TP4`):** `0-ULP` batch-invariant within each TP topology (**`Plain == DFlash2 == DSpark == FullLogitStitch`** bit-identical, `0-ULP` prefill == decode parity) with `~1e-7` FP32 partial-sum reassociation vs `1×B70` Plain. Win #49+#50A sets **new all-time realistic records** on both **`4×B70 TP=4`** (**`244.45 tok/s`** CB100, `+2.29` vs Win #48 `242.16`, `140.3 ms` TTFT, `9.89 s` boot, `0.0%` idle CPU) and **`2×B70 TP=2`** (**`210.69 tok/s`** CB100, `+0.77` vs Win #47 `209.92`, `170.4 ms` TTFT, `7.82 s` boot).

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`, `32/32` APPROVED)

All 32 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `issues: []`). *(Win #49+#50A runs ran immediately after the 12-prompt realistic suite on thermally warm cards while setting new all-time prefill & TTFT records; earlier peak decode runs are retained below.)*

| Configuration | Commit | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Spec Stats / Submission ID |
|---|---|---|---:|---:|---:|---|
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `reasoning-v1` (1024t) | **261.3** | **1,137.8** | **257.51** | **ALL-TIME PREFILL (`+9.5%`) & TTFT (`−26.5 ms`) RECORD (`tokSTotal 315.6`)!** · `cmx4g54q0001bqp01x92rtm6l` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `code-v1` (1024t) | **224.2** | **1,028.8** | **236.59** | **ALL-TIME CODE PREFILL (`+5.5%`) & TTFT (`−10.3 ms`) RECORD (`tokSTotal 264.4`)!** · `cmx4g5ixg001eqp01ez3v0mno` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `reasoning-v1` (1024t) | **234.6** | **1,005.8** | **292.52** | `tokSTotal 283.4` · `cmx4g3ach0014qp01ga5tsz4h` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `code-v1` (1024t) | **206.4** | 889.5 | 272.06 | `tokSTotal 242.0` · `cmx4g3pwh0017qp01p4pzsxve` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #49+#50A)** | `5c14b86669` | `reasoning-v1` (1024t) | **185.5** | 773.6 | 378.85 | `tokSTotal 223.7` · `cmx4g1a5h000xqp014gf8agol` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #49+#50A)** | `5c14b86669` | `code-v1` (1024t) | **189.0** | 670.4 | 358.93 | `tokSTotal 218.8` · `cmx4g1rsq0010qp01y5gjp9c6` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `reasoning-v1` (1024t) | **270.7** | **1,038.8** | **283.99** | **ALL-TIME 1024t DECODE RECORD (`+15.0%` vs TP=2, `+36.9%` vs 1×B70, `tokSTotal 325.0`)!** · `cmx48hqlv00jhll01j9e872sv` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `code-v1` (1024t) | **231.8** | **975.5** | **246.84** | `tokSTotal 272.1` · `cmx48i4xb00jkll013jl3g61y` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `code-v1` (256t) | **326.3** | **973.1** | **247.66** | **ALL-TIME 256t RECORD (`tokSTotal 482.8`)!** · `cmx48g10c00ikll01itfjs9ri` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `reasoning-v1` (256t) | **316.5** | **1,047.9** | **281.52** | `tokSTotal 506.7` · `cmx48fw5200ihll0134m2m3l4` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `10490d6e6b` | `reasoning-v1` (1024t) | **235.4** *(peak 237.5)* | **1,003.6** | **292.9** | `tokSTotal 284.7` · `cmx450whv00cpll01km2q2qtj` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `10490d6e6b` | `code-v1` (1024t) | **222.2** *(peak 239.0)* | — | **272.2** | `tokSTotal 259.4` · `cmx451cbe00csll01qdeefo2f` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #46)** | `848861227e` | `reasoning-v1` (1024t) | **227.1** | — | — | `cmx42glxp00b2ll019qha9ljp` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #46)** | `848861227e` | `code-v1` (1024t) | **211.4** | — | — | `cmx42h1iy00b5ll01y11rjobg` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #45)** | `c2b0520c2a` | `code-v1` (1024t) | **225.1** *(peak 246.2)* | — | — | `cmx3zmwtr004wll01vpznbhue` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #45)** | `c2b0520c2a` | `reasoning-v1` (1024t) | **224.7** *(peak 235.1)* | — | — | `cmx3zmv7f004tll01aulw13m9` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `reasoning-v1` (1024t) | **197.7** | 794.3 | 371.41 | **`+10.0` vs Win #39 · `107.4%` BW-norm eff vs #1 Blackwell RTX PRO 6000!** · `cmx3vxaw5000tll01qtgp73zm` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #44)** | `d45cfe8a7f` | `reasoning-v1` (1024t) | **191.7** *(peak 192.5)* | 848.8 | 348.75 | `cmx3vycra000wll01q6xnaxjs` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `code-v1` (1024t) | **189.0** *(peak 191.7)* | 682.1 | 354.78 | `cmx3vwsv4000qll01lnzwjysy` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `code-v1` (256t) | **230.9** *(peak 231.6)* | 686.8 | 353.51 | `cmx3vu4hz000cll01poy2r101` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #44)** | `d45cfe8a7f` | `reasoning-v1` (256t) | **229.5** | 854.9 | 347.42 | `cmx3vux5e000lll014arvm16m` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `reasoning-v1` (256t) | **219.2** *(peak 241.3)* | 793.5 | 370.49 | `cmx3vu9hy000fll0161kzgx5o` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #39)** | `0cafe6a303` | `reasoning-v1` (1024t) | **191.2** | 850.5 | 348.0 | `cmx3hia1o00agny01ze2vupi6` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #39)** | `0cafe6a303` | `code-v1` (1024t) | **190.2** | 688.7 | 351.2 | `cmx3hcy5l007vny019r7jfya3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #39)** | `0cafe6a303` | `reasoning-v1` (1024t) | **187.7** | 791.9 | 371.6 | `cmx3hdgm80089ny01s63ytlvc` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #36)** | `a3518b1dfb` | `code-v1` (1024t) | **181.8** *(peak 187.9)* | 684.6 | 352.0 | `78.1%` acc, `3.724` meanLen · `cmx39koeq0026ny01slozp0z3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #36)** | `a3518b1dfb` | `reasoning-v1` (1024t) | **180.5** *(peak 183.7)* | 791.7 | 370.4 | `73.8%` acc, `3.657` meanLen · `cmx39l7ok0029ny01pu7mdteq` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #36)** | `a3518b1dfb` | `reasoning-v1` (1024t) | **171.6** *(peak 178.2)* | 845.3 | 348.1 | `74.6%` acc, `3.531` meanLen · `cmx39lxjr002cny01x32heuru` |
| **1× B70 · DSpark (`INK_SPEC=7`, Win #35)** | `53a779e27e` | `code-v1` (1024t) | **174.1** | 700.0 | 343.4 | `cmx31qg420008ny01gis9m6kb` |
| **1× B70 · DSpark (`INK_SPEC=7`, Win #35)** | `53a779e27e` | `reasoning-v1` (1024t) | **170.0** | 802.3 | 367.25 | `cmx31qgda000bny010obvsj2l` |
| **1× B70 · Plain (Win #35)** | `53a779e27e` | `reasoning-v1` (1024t) | **100.5** | 819.3 | 360.08 | `cmx31qgkc000fny01kv16x3eh` |
| **2× B70 Split (cut 25, 1M) · DSpark (Win #35)** | `53a779e27e` | `reasoning-v1` (1024t) | **159.7** | 861.1 | 342.58 | `cmx31qgrj000jny01nvcwtxmp` |

## 4. Direct Engine, `4×B70 TP=4` / `2×B70 TP=2`, Drafter Tradeoff, High-Concurrency (`c=1..64`) & Multi-Card Scaling Summary

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`15/15` `check-exact.sh` + `426/426` tensor dumps + `141/141` Codex audits + `642/642` ASan+UBSan + `0-ULP` TP=2/TP=4 `Plain == DF2 == DSpark == FullLogitStitch` + `25/25` `bench_c32.py` wide oracle `IDENTICAL` ALL PASS, `ZERO_GPU_FAULTS`) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Symmetric Lockstep `4× B70 TP=4` (`INK_TP4=0,1,2,3`, Win #48–#49 `5c14b86669`, zero P2P/pinned memory, `0.0%` idle CPU, `ZERO_GPU_FAULTS`):**
  - **`code 320t` (`ctx=4096`):** **`301.59 tok/s`** DFlash2 (Win #49 `REDUCE4_SIMD_MIN=65536`, `M=8` forced **`297.10 tok/s`** `+0.40%`; Win #48 `295.83`, Plain `101.56`, DSpark `233.96`), `9.31 / 9.04 GiB` base (`10.00 GiB` w/ DF2).
  - **`haiku 64t` (`ctx=2048`):** **`223.29 tok/s`** DFlash2 (Plain `101.10`, DSpark `162.04`), **`7.01 / 6.74 GiB` base (`7.64 GiB` w/ DF2, `23.75 GiB` free/card!)**.
  - **`long 3127t→768t` (`ctx=4096`):** **`1,517.3 tok/s`** 3K prefill (**`+38.2%` Win #49** vs `1,098.0`), **`165.76 tok/s`** DFlash2 / **`218.44 tok/s`** DSpark (Plain `97.86`).
  - **`36K` (`n36k`, `ctx=40960`, `ub=4096`):** **`167.49 tok/s`** decode, **`1,506.2 tok/s`** prefill (**`+36.9%` Win #49** vs `1,100.5`), `10.96 / 10.00 GiB` VRAM (`20.42 GiB` free).
  - **`60K` (`n60k`, `ctx=65536`, `ub=4096`):** **`339.78 tok/s`** decode (`91.5%` accept, `6.54 tok/check`), `1,115.3+ tok/s` prefill, `11.19 / 10.22 GiB` VRAM (`20.21 GiB` free).
  - **`100K` (`n100k`, `ctx=106496`, `ub=2048`):** **`299.95 tok/s`** decode (`6.07 tok/check`), **`1,442.0 tok/s`** prefill (**`+32.9%` Win #49** vs `1,085.1`, `92.15 s → 69.35 s`, **`−22.8 s` saved**!), **`8.90 / 8.01 GiB` VRAM (`22.50 GiB` free/card!)**.
  - **`1M` (`ctx=1,048,576`, `ub=512`):** **`13.63 / 13.36 GiB` VRAM (`18.01 GiB` free/card!)**.
  - **`2M` (`ctx=2,097,152`, `ub=512`):** **LIVE-VERIFIED on `4×B70 32 GB`** — **`21.73 / 21.46 GiB` base (`22.30 GiB` w/ DF2, `9.10 GiB` free/card!)**, **`214.14 tok/s`** 8t decode smoke!
- **Symmetric Lockstep `2× B70 TP=2` (`INK_TP2`, Win #47–#50A `5c14b86669`, `0.0%` idle CPU, `7.82 s` cold boot):**
  - **`code 319t` DFlash2:** **`274.24–275.61 tok/s`** mean (**peak `275.84 tok/s`**; Win #50A `M=8` forced **`263.87 tok/s`** `+0.88%`), `10.63 / 10.45 GiB` VRAM.
  - **`long 3127t→768t` DFlash2:** **`160.0 tok/s`** (`128t` **`166.2 tok/s`**; Win #50A `+0.25%` `158.74→159.13`), `12.94 / 12.76 GiB` VRAM.
  - **`36K` / `60K` / `100K` / `1M`:** `36K` **`225.51 tok/s`** (`1,725.9` pref), `60K` **`202.30 tok/s`** (`1,615.0` pref), `100K` **`196.36 tok/s`** (`1,484.6` pref, `15.97 GiB`/card), and **live `1M`** (`2.45 s` load, `25.81 GiB` / `5.59 GiB` free, `159.68 tok/s`).
- **Single-card (`1× B70`) Card 0 direct decode (Wins #39–#50A `5c14b86669`, `6.26 s` cold boot):**
  - **`code 319t`–`320t` (full EOS):** Plain **103.89–103.95 tok/s** | DSpark **189.90 tok/s** (Win #39) | **DFlash2 `236.03 tok/s`** (**Win #50A `XSmall3SLM` `+2.56%`** vs `230.16`, `M=8` forced `213.05 →` **`220.76 tok/s` `+3.62%` `−0.81 ms/step`**, `−148.6 MB` VRAM).
  - **`haiku 64t`:** DSpark **132.17 tok/s** (Win #36) | **DFlash2 `176.41 tok/s`** (Win #39; Win #50A `+1.00%` `174.09→175.82`).
  - **`long1900` (`< 2K`, inside SWA-2048, Win #36):** DSpark **136.90 tok/s** | **DFlash2 `149.85 tok/s`** (**`+9.5%` vs DSpark**).
  - **`long3127` (`3K → 768t`, summarizing start of doc outside SWA-2048):** **Win #50A DSpark `171.31 tok/s`** (`+0.74%` vs `170.05`) vs **Win #50A DFlash2 `131.82 tok/s`** (`+0.73%` vs `130.87`). **`60K` (`n60k`):** Win #47 `kvx=3.85e-6` fix lifted `1×B70` DFlash2 **`68.7 → 168.0 tok/s` (`2.45×`)**!
  - **4-seq shared decode (`INK_SEQS=4`):** **180.0 tok/s** (`+1.9%`).
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Wins #37/#40/#42/#43 `586f898204`, `25/25` oracle `IDENTICAL`):**
  - **1× B70:** Direct `c=9 @ code/2K` **313.77 tok/s** / `c=9 @ 2K mixed` **400.76 tok/s**, `c=16 @ code/2K` **452.81 / peak 453.13 tok/s** (`28.32/u`), **`c=32 @ code/2K` `662.78 / peak 663.32 tok/s` (`20.73/u`)**, `c=32 @ 1600t/2K` **495.37 / peak 495.41 tok/s** (Win #42 peak `496.22`), **`c=32 @ 3000t/8K` (`INK_RING9=1`) `492.27 / peak 492.57 tok/s`**, Win #37 3K wide prefill **1,622.3 tok/s**; `lmx speed-test matrix run` verified **`596.0 tok/s`** aggregate HTTP SSE decode @ `c=32` and **`1,633 tok/s`** 4K prefill *(LocalMaxxing's matrix submission API currently accepts `vllm`/`sglang` only: `unsupported_matrix_engine: openai_proxy`)*.
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** Scales Win #42/#43 `c=32` to **`~1,327 tok/s`** at `c=64 @ code/2K` (beats `2×B70 TP=2` across every ctx at high concurrency); baseline HTTP `llm-decode-bench` (`53a779e27e`) measured `c=32 @ 0` **770.4–808.4 tok/s**, `c=64 @ 0` **1,013.5–1,126.8 tok/s**, `c=32 @ 4K` **610.0–679.8 tok/s**.
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
