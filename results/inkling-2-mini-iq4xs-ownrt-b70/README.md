# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-30, Wins #41–#44)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at production commits **`d45cfe8a7f` (`ink_run`, Win #44)** and **`586f898204` (`ink_run_multi`, Win #43)** — **100% bit-exact, `16→16` spills (`0` new spills), `0` GPU faults**:
- **`ink_run` (Win #44, `d45cfe8a7f`):** `/home/steve/inkling-serve/bin/ink_run`, SHA-256 `cbf81dfc4c53e3b62556f5dc588655626b9f88423a0873f45ec1549dfce44e27` — combines Win #44 calibrated DFlash2 adaptive speculation (`0` new kernels, `0 B` VRAM, `INK_SPEC_DF2_CAL=0` rollback, calibrated `QK` from 4,904 real guesses, Win #41 `cost0`, `qmin=2048`, `kvx=4e-4`), Win #41 `df2_q4_xmx` (DFlash2 FFN Q4_0 `−119.4 MB` + 48K Q4_0 LM head `−29.2 MB` = **`−148.6 MB` VRAM** + coalesced XMX `AttnSpanXmxK<32>` for `nk > 320`), Win #39 `xmx_esimd_m28` + `MR=8` fused `EjTail` + `df2_lm_head` `R=2`, Win #38 `df2fast`, Win #36 native DFlash2 block-diffusion drafter, Win #35 `INK_NVSP=1`, and Win #34 `INK_Q6C=1`/`XDenseQ6C`.
- **`ink_run_multi` (Win #43, `586f898204`):** `/home/steve/inkling-serve/bin/ink_run_multi`, SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6` — combines Win #43 (`WideAttnWinNormK` + zero-SLM `WidePrepDirectK<16>` `TR16_S2`, switches `INK_WIDE_ATTN_WIN/PREP=1`), Win #42 (`74c9e4d49c` `wide_router_f32h` `TOK2_R16` + `wide_ej_tail` `XWideWoTailK<2,1/2>`, `-48` to `-96` launches), Win #40 (`e70b94ba56` `Q6KTileR4K` + `CtlDownWideTok2K` + `PACK16_T1`), and Win #37 (`8aeb0a8298` `moe_route_plan_wide.hpp` 48L `-192` launches/step + auto wide `ub` `512 → 896`, `1,622.3 tok/s` 3K wide prefill).

Step-by-step build and usage guide (including DFlash2 vs DSpark selection): [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Six completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`) — 2 Plain, 2 DSpark (`INK_SPEC=7`), and **2 Win #44 DFlash2 (`INK_SPEC=7`, `d45cfe8a7f`, `dflash2-Inkling-2-Mini-Q8_0.gguf`)**. Every request verified `cached_tokens == 0`, `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 (Win #35) | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 (Win #35) | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |
| **Server 1 (card 1)** | **DFlash2 (`INK_SPEC=7`, Win #44) 1× B70** | **174.82** | **178.28** | **143.90** | **131.90** | **229.6** | [realistic-dflash2-server1-c1.json](realistic-dflash2-server1-c1.json) ([health](health-dflash2-c1.json)) |
| **Server 2 (card 3)** | **DFlash2 (`INK_SPEC=7`, Win #44) 1× B70** | **178.11** | **181.34** | **146.65** | **134.14** | **226.6** | [realistic-dflash2-server2-c3.json](realistic-dflash2-server2-c3.json) |

**Exact bit-identity across all 6 servers and prior baselines:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and `output_sha256`** across Plain, DSpark, **Win #44 DFlash2**, and all prior baselines (Win #39 `0cafe6a303` `163.71 / 167.06 tok/s`, Win #36 `a3518b1dfb` `155.76 / 160.10 tok/s`, Win #35 `53a779e27e`, Win #31 `a233d4a2ff`, Win #25 `427dbd9491`, R11 `ce1f2ea9fa`). Win #44 DFlash2 reaches **`174.82 tok/s`** on Card 1 (**`+6.79%` / `+11.11 tok/s` vs Win #39 `163.71`**, **`+26.1%` vs DSpark `138.59`**, **`+68.6%` vs Plain `103.67`**) and **`178.11 tok/s`** on Card 3 (**`+6.61%` / `+11.05 tok/s` vs Win #39 `167.06`**, **`+25.9%` vs DSpark `141.44`**, **`+71.8%` vs Plain `103.67`**) with zero quality loss!

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`, `16/16` APPROVED)

All 16 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `issues: []`):

| Configuration | Commit | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Spec Stats / Submission ID |
|---|---|---|---:|---:|---:|---|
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

## 4. Direct Engine, Drafter Tradeoff, High-Concurrency (`c=1..64`) & Multi-Card Scaling Summary

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`15/15` `check-exact.sh` + `426/426` tensor dumps + `9/9`–`13/13` 1×/2×B70 DFlash2 + **`25/25` `bench_c32.py` wide oracle `IDENTICAL`** ALL PASS, `0` GPU faults) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) Card 0 direct decode (Paired ABBA, Wins #39/#41/#44 `d45cfe8a7f`):**
  - **`code 319t` (full EOS):** Plain **103.89–103.95 tok/s** | DSpark **189.90 tok/s** (Win #39, `+3.08%` vs Win #38) | **DFlash2 `233.38 tok/s` (Win #41 peak `233.73 tok/s`, `2.25×` plain, `+2.97%` vs Win #39 `226.65`, `−148.6 MB` VRAM; Win #44 `233.08` peak `233.29`)**.
  - **`haiku 64t`:** DSpark **132.17 tok/s** (Win #36) | **DFlash2 `176.41 tok/s`** (Win #39, `+2.98%` vs Win #38, Win #36 `169.56`).
  - **`long1900` (`< 2K`, inside SWA-2048, Win #36):** DSpark **136.90 tok/s** | **DFlash2 `149.85 tok/s`** (**`+9.5%` vs DSpark**).
  - **`long3127` (`3K → 768t`, summarizing start of doc outside SWA-2048):** **DSpark `165.28 tok/s`** (`3.19` tok/check, full-attention layer 1) vs **Win #44 DFlash2 `129.56 tok/s`** (`+1.03%` vs Win #41 `128.46` [`−28.5%` draft wall], Win #39 `125.35`, Win #36 `121.01`, pure SWA-2048). **Rule of thumb:** pick **DFlash2** (`~+496 MiB` net VRAM after Win #41 `−148.6 MB`, constant `80 MiB` KV ring even at 1M ctx) for code, reasoning, math, chat, and recent-2K tasks; pick **DSpark** for long-document needle/summarization referencing `> 2K` tokens back.
  - **4-seq shared decode (`INK_SEQS=4`):** **180.0 tok/s** (`+1.9%`, up from Win #35 `176.1`).
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Wins #37/#40/#42/#43 `586f898204`, `25/25` oracle `IDENTICAL`):**
  - **1× B70 (Paired ABBA Card 0, Win #42 & Win #43):** `c=9 @ code/2K` **313.77 tok/s** (`+1.24%`, `−96` launches) / `c=9 @ 2K mixed` **400.76 tok/s** (`44.53/u`), `c=16 @ code/2K` **452.81 tok/s** (peak **453.13 tok/s**, `28.32/u`), **`c=32 @ code/2K` `662.78 tok/s` (peak `663.32 tok/s`, `20.73 tok/s/user`, Win #43 flat `−0.02%`)**, `c=32 @ 1600t/2K` **495.37 tok/s** (peak **495.41 tok/s**, `+1.02%` Win #43 `n_gen=128`; Win #42 peak `496.22`), **`c=32 @ 3000t/8K` (`INK_RING9=1`) `492.27 tok/s` (peak `492.57 tok/s`, `+1.35%`, `−0.88 ms/step` Win #43)**, and Win #37 3K wide prefill **1,622.3 tok/s** (`+17.85%` vs `1,376.6` via auto `ub=896`).
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** Win #42/#43 `c=32` scales to **`~1,327 tok/s`** at `c=64 @ code/2K`; baseline HTTP `llm-decode-bench` (`53a779e27e`) measured `c=32 @ 0` **770.4–808.4 tok/s** (`24.1/u`), `c=64 @ 0` **1,013.5–1,126.8 tok/s** (`15.8–17.6/u`), `c=32 @ 4K` **610.0–679.8 tok/s** (`19.1/u`).
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
