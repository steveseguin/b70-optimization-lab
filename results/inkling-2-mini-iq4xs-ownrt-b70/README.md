# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-12-01, Wins #45–#47)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at production commits **`10490d6e6b` (`ink_run`, Win #47)** and **`586f898204` (`ink_run_multi`, Win #43)** — **`16→16` spills (`ZERO_CANDIDATE_SPILLS`), `15/15 check-exact.sh`, `140/140` Codex audits, `524/524` ASan+UBSan, `ZERO_GPU_FAULTS`**:
- **`ink_run` (Win #47, `10490d6e6b`):** `/home/steve/inkling-serve/bin/ink_run`, SHA-256 `7a85817438e5601973c51e9dc8c4111e26537e8695079b60c8805cb5b5d93422` — combines **Wins #45–#47 opt-in `2×B70` symmetric lockstep TP=2** (`INK_TP2=<c0>,<c1>`, 2-thread ordinary pageable host memory ONLY — zero P2P / zero pinned memory; 48/48 MoE split + column-split `w:output` + fused `TP2RouteFilterK` + 2D `WG=32` `TP2AddConvTailK` `0.335→0.148 ms` + half-weight upload `−7.16/−7.34 GiB/card` + split MoE prefill `PF_CHUNK=2048` + **8-full-app-only head-parallel attention TP=2** `−50%` full-KV VRAM unlocking **live `1M` context on `2×B70`**) + **DFlash2 `kvx=3.85e-6` fix** (restoring `1×B70 60K` `68.7 → 168.0 tok/s` `2.45×`) on top of Win #44 calibrated adaptive speculation, Win #41 `df2_q4_xmx` (`−148.6 MB` VRAM), Win #39 `xmx_esimd_m28`, Win #38 `df2fast`, Win #36 native DFlash2, Win #35 `INK_NVSP=1`, and Win #34 `INK_Q6C=1`/`XDenseQ6C`.
- **`ink_run_multi` (Win #43, `586f898204`):** `/home/steve/inkling-serve/bin/ink_run_multi`, SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6` — unchanged (`#ifndef INK_WIDE_MULTI` isolated), combining Win #43 (`WideAttnWinNormK` + zero-SLM `WidePrepDirectK<16>` `TR16_S2`), Win #42 (`wide_router_f32h` + `wide_ej_tail`), Win #40 (`Q6KTileR4K` + `CtlDownWideTok2K` + `PACK16_T1`), and Win #37 (`moe_route_plan_wide.hpp` + auto wide `ub=896`).

Step-by-step build and usage guide (including `2×B70 TP=2` up to 1M ctx and DFlash2 vs DSpark selection): [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (`1×B70` & `2×B70 TP=2`, OpenAI `/v1/chat/completions`, 512-Token Cap)

Seven fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`) — six `1×B70` servers (2 Plain, 2 DSpark, 2 Win #44 DFlash2) plus **1 Win #47 `2×B70 TP=2` DFlash2 server (`10490d6e6b`, `cards: [[0, 1]]`, `"tp2": true`)**. Every request verified `cached_tokens == 0` (`12/12`), `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 (Win #35) | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 (Win #35) | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |
| **Server 1 (card 1)** | **DFlash2 (`INK_SPEC=7`, Win #44) 1× B70** | **174.82** | **178.28** | **143.90** | **131.90** | **229.6** | [realistic-dflash2-server1-c1.json](realistic-dflash2-server1-c1.json) ([health](health-dflash2-c1.json)) |
| **Server 2 (card 3)** | **DFlash2 (`INK_SPEC=7`, Win #44) 1× B70** | **178.11** | **181.34** | **146.65** | **134.14** | **226.6** | [realistic-dflash2-server2-c3.json](realistic-dflash2-server2-c3.json) |
| **TP=2 Server (cards 0+1)** | **DFlash2 (`INK_TP2=0,1`, Win #47) 2× B70 TP=2** | **209.92** | **212.04** | **166.98** | **157.43** | **170.6** | [realistic-dflash2-tp2-c01.json](realistic-dflash2-tp2-c01.json) ([health](health-dflash2-tp2-c01.json)) |

**Exactness & invariance notes:**
- **`1×B70` (6 servers, 100% bit-identical):** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and `output_sha256`** across Plain, DSpark, **Win #44 DFlash2** (`174.82 / 178.11 tok/s`, `+68.6%..+71.8%` vs Plain), and all prior `1×B70` baselines.
- **`2×B70 TP=2` (opt-in `INK_TP2=0,1`):** `0-ULP` batch-invariant across TP=2 modes (**`Plain == DFlash2 == DSpark`** bit-identical, `0-ULP` prefill == decode parity) with `~1e-7` FP32 partial-sum reassociation vs `1×B70` Plain (`2/12` full generated token-ID sequences match the single-card runs on the 512-token realistic suite). Win #47 reaches **`209.92 tok/s`** CB100 (`212.04` med100, `170.6 ms` TTFT); Win #46 hit `215.80` CB100 (`168.1 ms` TTFT) and Win #45 hit `213.17` CB100 (`225.9 ms` TTFT).

### What the published TP=2 HTTP receipt verifies

Across the same 12 prompts, **2/12** full token-ID sequences match the single-card Plain and Win #44 DFlash2 receipts. The **4/12** visible-text SHA-256 matches include two prompts with no visible output in either run. This comparison does not measure answer quality and is separate from the reported bit-identity checks **within** TP=2.

All 12 TP=2 responses used the 512-token cap, returned `finish_reason: length`, and had zero cached tokens. The harness gate passed with its natural-EOS requirement enabled, but none of these responses ended naturally. The reported **170.6 ms** median is time to the first token event, including reasoning, not first visible text. **9/12** emitted visible text, with a **1.224 s** median among those nine. The **209.92 tok/s** class-balanced rate is a first-100-token metric; the wall-clock median for all 512 generated tokens is **157.43 tok/s**.

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`, `22/22` APPROVED)

All 22 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `issues: []`):

| Configuration | Commit | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Spec Stats / Submission ID |
|---|---|---|---:|---:|---:|---|
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `10490d6e6b` | `reasoning-v1` (1024t) | **235.4** *(peak 237.5)* | **1,003.6** | **292.9** | **ALL-TIME 1024t RECORD (`+19.1%` vs 1×B70, `tokSTotal 284.7`)!** · `cmx450whv00cpll01km2q2qtj` |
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

## 4. Direct Engine, `2×B70 TP=2`, Drafter Tradeoff, High-Concurrency (`c=1..64`) & Multi-Card Scaling Summary

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`15/15` `check-exact.sh` + `426/426` tensor dumps + `9/9`–`13/13` 1×/2×B70 DFlash2 + `3/3` TP=2 `Plain == DF2 == DSpark` + `25/25` `bench_c32.py` wide oracle `IDENTICAL` ALL PASS, `ZERO_GPU_FAULTS`) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Symmetric Lockstep `2× B70 TP=2` (`INK_TP2`, Win #47 `10490d6e6b`, zero P2P/pinned memory, `ZERO_GPU_FAULTS`):**
  - **`code 319t` DFlash2:** **`274.24 tok/s`** mean (**peak `275.84 tok/s`**), `10.63 / 10.45 GiB` VRAM, `2.38 s` load.
  - **`long 3127t→768t` DFlash2:** **`160.0 tok/s`** (`128t` **`166.2 tok/s`**), `12.94 / 12.76 GiB` VRAM.
  - **`36K` (`n36k`, `ctx=40960`, 64t):** **`225.51 tok/s`** decode (`+14.0%` vs Win #46 `kvx`-fixed `197.9` / `3.36×` vs `67.1`), **`1,725.9 tok/s`** prefill (`+7.8%`), `20.18 GiB` VRAM (`11.22 GiB` free).
  - **`60K` (`n60k`, `ctx=65536`, 64t):** **`202.30 tok/s`** decode (`+11.9%` vs Win #46 `kvx`-fixed `180.9` / `2.93×` vs `69.2`), **`1,615.0 tok/s`** prefill (`+15.0%`), `20.59 GiB` VRAM (`10.80 GiB` free).
  - **`100K` (`n100k`, `ctx=106496`, 64t):** **`196.36 tok/s`** decode (`+19.5%` vs Win #46 `164.3`), **`1,484.6 tok/s`** prefill (`+26.5%`, `−17.8 s`), **`15.97 GiB` VRAM (`15.42 GiB` free/card!)**.
  - **`1M` (`ctx=1,048,576`, `ub=512`):** **Live-verified on `2×B70` 32 GiB** — attached in **`2.45 s`**, **`25.23 / 25.06 GiB`** (`6.41 GiB` free before draft; `25.81 GiB` / `5.59 GiB` free after draft + 8t gen at **`159.68 tok/s`**!).
- **Single-card (`1× B70`) Card 0 direct decode (Wins #39/#41/#44/#47 `10490d6e6b`):**
  - **`code 319t` (full EOS):** Plain **103.89–103.95 tok/s** | DSpark **189.90 tok/s** (Win #39) | **DFlash2 `233.38 tok/s` (Win #41 peak `233.73 tok/s`, `2.25×` plain, `−148.6 MB` VRAM; Win #44 `233.08` peak `233.29`)**.
  - **`haiku 64t`:** DSpark **132.17 tok/s** (Win #36) | **DFlash2 `176.41 tok/s`** (Win #39).
  - **`long1900` (`< 2K`, inside SWA-2048, Win #36):** DSpark **136.90 tok/s** | **DFlash2 `149.85 tok/s`** (**`+9.5%` vs DSpark**).
  - **`long3127` (`3K → 768t`, summarizing start of doc outside SWA-2048):** **DSpark `165.28 tok/s`** vs **Win #44 DFlash2 `129.56 tok/s`**. **`60K` (`n60k`):** Win #47 `kvx=3.85e-6` fix lifted `1×B70` DFlash2 **`68.7 → 168.0 tok/s` (`2.45×`)**!
  - **4-seq shared decode (`INK_SEQS=4`):** **180.0 tok/s** (`+1.9%`).
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Wins #37/#40/#42/#43 `586f898204`, `25/25` oracle `IDENTICAL`):**
  - **1× B70:** Direct `c=9 @ code/2K` **313.77 tok/s** / `c=9 @ 2K mixed` **400.76 tok/s**, `c=16 @ code/2K` **452.81 / peak 453.13 tok/s** (`28.32/u`), **`c=32 @ code/2K` `662.78 / peak 663.32 tok/s` (`20.73/u`)**, `c=32 @ 1600t/2K` **495.37 / peak 495.41 tok/s** (Win #42 peak `496.22`), **`c=32 @ 3000t/8K` (`INK_RING9=1`) `492.27 / peak 492.57 tok/s`**, Win #37 3K wide prefill **1,622.3 tok/s**; `lmx speed-test matrix run` verified **`596.0 tok/s`** aggregate HTTP SSE decode @ `c=32` and **`1,633 tok/s`** 4K prefill *(LocalMaxxing's matrix submission API currently accepts `vllm`/`sglang` only: `unsupported_matrix_engine: openai_proxy`)*.
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** Scales Win #42/#43 `c=32` to **`~1,327 tok/s`** at `c=64 @ code/2K` (beats `2×B70 TP=2` across every ctx at high concurrency); baseline HTTP `llm-decode-bench` (`53a779e27e`) measured `c=32 @ 0` **770.4–808.4 tok/s**, `c=64 @ 0` **1,013.5–1,126.8 tok/s**, `c=32 @ 4K` **610.0–679.8 tok/s**.
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
