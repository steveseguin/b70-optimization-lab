# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-30, Wins #37–#40)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at production commits **`0cafe6a303` (`ink_run`, Win #39)** and **`e70b94ba56` (`ink_run_multi`, Win #40)** — **100% bit-exact, `16→16` spills (`0` new spills), `0` GPU faults**:
- **`ink_run` (Win #39, `0cafe6a303`):** `/home/steve/inkling-serve/bin/ink_run`, SHA-256 `d9d169ccd89d8b723fe605693025f247b142cfd88a550b9c3f433eec67b7706d` — combines Win #39 `xmx_esimd_m28` (`grf_size<128>` rolled streaming + transposed live-row parallel SLM fold + zero-spill streaming `MR=8` fused `EjTail` `-48` launches + `df2_lm_head` `R=2`), Win #38 `df2fast` (repacked `selector_hidden` `15.4×`, `AttnSpanFastK<32/64, 8>` `1.75×`, fused `DspFfnGateUpSiluK` `-441 KB` scratch), Win #36 native DFlash2 block-diffusion drafter (auto-detected via `INK_DRAFT`), Win #35 `INK_NVSP=1`, and Win #34 `INK_Q6C=1`/`XDenseQ6C`.
- **`ink_run_multi` (Win #40, `e70b94ba56`):** `/home/steve/inkling-serve/bin/ink_run_multi`, SHA-256 `d889d63df2f036a6d02bb6477f5079617e87a0575247bc067a944a34142fc5e0` — combines Win #40 wide `c=32` turbo (`Q6KTileR4K` + `CtlDownWideTok2K` + `PACK16_T1`, 4 new kernels, `0 B` VRAM, `-48` launches/step, `36.20 → 32.80 ms/step`) and Win #37 (`8aeb0a8298` `moe_route_plan_wide.hpp` 48L `-192` launches/step + auto wide `ub` `512 → 896` with live-VRAM fallback `896 → 512`, `3K` wide prefill `1,376.6 → 1,622.3 tok/s`, `+17.85%`).

Step-by-step build and usage guide (including DFlash2 vs DSpark selection): [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Six completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`) — 2 Plain, 2 DSpark (`INK_SPEC=7`), and **2 Win #39 DFlash2 (`INK_SPEC=7`, `0cafe6a303`, `dflash2-Inkling-2-Mini-Q8_0.gguf`)**. Every request verified `cached_tokens == 0`, `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 (Win #35) | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 (Win #35) | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |
| **Server 1 (card 1)** | **DFlash2 (`INK_SPEC=7`, Win #39) 1× B70** | **163.71** | **164.58** | **138.65** | **130.72** | **228.7** | [realistic-dflash2-server1-c1.json](realistic-dflash2-server1-c1.json) ([health](health-dflash2-c1.json)) |
| **Server 2 (card 3)** | **DFlash2 (`INK_SPEC=7`, Win #39) 1× B70** | **167.06** | **167.58** | **141.38** | **133.19** | **225.7** | [realistic-dflash2-server2-c3.json](realistic-dflash2-server2-c3.json) |

**Exact bit-identity across all 6 servers and prior baselines:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and `output_sha256`** across Plain, DSpark, **Win #39 DFlash2**, and all prior baselines (Win #36 `a3518b1dfb` `155.76 / 160.10 tok/s`, Win #35 `53a779e27e`, Win #31 `a233d4a2ff`, Win #25 `427dbd9491`, R11 `ce1f2ea9fa`). Win #39 DFlash2 reaches **`163.71 tok/s`** on Card 1 (**`+5.10%` vs Win #36 `155.76`**, **`+18.1%` vs DSpark `138.59`**) and **`167.06 tok/s`** on Card 3 (**`+4.35%` vs Win #36 `160.10`**, **`+18.1%` vs DSpark `141.44`**, **`+61.1%` vs Plain `103.67`**) with zero quality loss!

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`, `10/10` APPROVED)

All 10 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `issues: []`):

| Configuration | Commit | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Spec Stats / Submission ID |
|---|---|---|---:|---:|---:|---|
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

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`15/15` `check-exact.sh` + `426/426` tensor dumps + `13/13` 1×B70 DFlash2 + `5/5` 2×B70 split DFlash2 + `4/4` `bench_c32.py` wide oracle ALL PASS, `0` GPU faults) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) Card 0 direct decode (Paired ABBA, Win #39 `0cafe6a303`):**
  - **`code 319t` (full EOS):** Plain **103.89–103.95 tok/s** | DSpark **189.90 tok/s** (`+3.08%` vs Win #38 `184.22`, Win #36 `184.80`) | **DFlash2 `226.19 tok/s`** (**`2.18×` plain**, `+2.76%` vs Win #38 `220.09` [`-13.0%` draft wall], `+3.43%` vs Win #36 `218.68`).
  - **`haiku 64t`:** DSpark **132.17 tok/s** (Win #36) | **DFlash2 `176.41 tok/s`** (`+2.98%` vs Win #38, Win #36 `169.56`).
  - **`long1900` (`< 2K`, inside SWA-2048, Win #36):** DSpark **136.90 tok/s** | **DFlash2 `149.85 tok/s`** (**`+9.5%` vs DSpark**).
  - **`long3127` (`3K → 768t`, summarizing start of doc outside SWA-2048):** **DSpark `165.28 tok/s`** (`3.19` tok/check, full-attention layer 1) vs Win #39 DFlash2 **125.35 tok/s** (`+2.64%` vs Win #38, Win #36 `121.01`, pure SWA-2048). **Rule of thumb:** pick **DFlash2** (`+645 MiB` VRAM, constant `80 MiB` KV ring even at 1M ctx) for code, reasoning, math, chat, and recent-2K tasks; pick **DSpark** for long-document needle/summarization referencing `> 2K` tokens back.
  - **4-seq shared decode (`INK_SEQS=4`):** **180.0 tok/s** (`+1.9%`, up from Win #35 `176.1`).
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Win #37 `8aeb0a8298` + Win #40 `e70b94ba56`, `4/4` oracle `IDENTICAL`):**
  - **1× B70 (Paired ABBA Card 0, Win #40):** `c=9 @ 2K` (mixed) **400.76 tok/s** (`44.53/u`, `+12.02%` vs Win #37 `357.76`), `c=16 @ code/2K` **449.83 tok/s** (peak **450.04 tok/s**, `28.13/u`, `+3.92%` vs Win #37 `432.86`), **`c=32 @ code/2K` `654.35 tok/s` (peak `654.89 tok/s`, `20.47 tok/s/user`, `+2.72%` vs Win #37 `637.02`)**, `c=32 @ 1600t/2K` **491.81 tok/s** (`15.37/u`, `+2.08%`), `c=32 @ 3000t/8K` (`INK_RING9=1`) **485.78 tok/s** (`15.18/u`, `+2.13%` vs Win #37 `475.66`), and Win #37 3K wide prefill **1,622.3 tok/s** (`+17.85%` vs `1,376.6` via auto `ub=896`).
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** Win #40 `c=32` scales to **`~1,309 tok/s`** at `c=64 @ code/2K`; baseline HTTP `llm-decode-bench` (`53a779e27e`) measured `c=32 @ 0` **770.4–808.4 tok/s** (`24.1/u`), `c=64 @ 0` **1,013.5–1,126.8 tok/s** (`15.8–17.6/u`), `c=32 @ 4K` **610.0–679.8 tok/s** (`19.1/u`).
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
