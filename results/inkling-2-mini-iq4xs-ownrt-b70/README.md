# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-30, Win #36 DFlash2)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at engine commit `a3518b1dfb` (**Win #36 native DFlash2 block-diffusion lossless drafter** auto-detected via `INK_DRAFT=<gguf>`, `16→16` spills / `0` new spills across all 16 DFlash2 kernels, built on Win #35 `INK_NVSP=1` 40/40 NVFP4 `SEP_PACK` + load-time `RAW8` prompt sidecar + flat `W::w_bytes` + Win #34 `INK_Q6C=1` / `XDenseQ6C`; installed `/home/steve/inkling-serve/bin/ink_run` SHA-256 `7f800e50d6b47ae1be1a97ba323673a00e1b518f5fe460c7b520b3f4b9d55026`; high-concurrency `/home/steve/inkling-serve/bin/ink_run_multi` remains on `53a779e27e` SHA-256 `abc8d8c259284b26761d6d406c41549e4ad5d038245dd9fb1c2d59cc1dfdf7b2`).

Step-by-step build and usage guide (including DFlash2 vs DSpark selection): [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Six completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`) — 2 Plain, 2 DSpark (`INK_SPEC=7`), and **2 Win #36 DFlash2 (`INK_SPEC=7`, `dflash2-Inkling-2-Mini-Q8_0.gguf`)**. Every request reported `cached_tokens == 0` and the performance-workload gate passed on all six servers, with **0 GPU fault lines** reported in the kernel journal. Despite the `--require-natural-eos` flag, all 72 requests reached the 512-token cap (`finish_reason: length`); the gate does not establish natural completion.

The 1–100 columns use the 99 intervals between the first 100 streamed generated token-ID events. TTFT is time to the first such event, not time to the first visible answer text. The rates do not measure full-answer completion.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |
| **Server 1 (card 1)** | **DFlash2 (`INK_SPEC=7`, Win #36) 1× B70** | **155.76** | **156.43** | **132.25** | **125.03** | **227.0** | [realistic-dflash2-server1-c1.json](realistic-dflash2-server1-c1.json) ([health](health-dflash2-c1.json)) |
| **Server 2 (card 3)** | **DFlash2 (`INK_SPEC=7`, Win #36) 1× B70** | **160.10** | **160.58** | **135.61** | **128.04** | **226.1** | [realistic-dflash2-server2-c3.json](realistic-dflash2-server2-c3.json) |

**Exact bit-identity across all 6 servers and prior baselines:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and `output_sha256`** across Plain, DSpark, **DFlash2**, and all prior baselines (Win #35 `53a779e27e`, Win #31 `a233d4a2ff`, Win #25 `427dbd9491`, R11 `ce1f2ea9fa`). Win #36 DFlash2 reaches **`160.10 tok/s`** class-balanced 1–100 (**`+13.2%` over DSpark `141.44 tok/s`**, **`+54.4%` over Plain `103.67 tok/s`**) with token-for-token parity over this capped workload. This is not an independent quality or full-answer test.

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`, `7/7` APPROVED)

All 7 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `issues: []`):

| Configuration | Commit | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Spec Stats / Submission ID |
|---|---|---|---:|---:|---:|---|
| **1× B70 · DFlash2 (`INK_SPEC=7`)** | `a3518b1dfb` | `code-v1` (1024t) | **181.8** *(peak 187.9)* | 684.6 | 352.0 | `78.1%` acc, `3.724` meanLen · `cmx39koeq0026ny01slozp0z3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`)** | `a3518b1dfb` | `reasoning-v1` (1024t) | **180.5** *(peak 183.7)* | 791.7 | 370.4 | `73.8%` acc, `3.657` meanLen · `cmx39l7ok0029ny01pu7mdteq` |
| **2× B70 Split (cut 25, 1M) · DFlash2** | `a3518b1dfb` | `reasoning-v1` (1024t) | **171.6** *(peak 178.2)* | 845.3 | 348.1 | `74.6%` acc, `3.531` meanLen · `cmx39lxjr002cny01x32heuru` |
| **1× B70 · DSpark (`INK_SPEC=7`)** | `53a779e27e` | `code-v1` (1024t) | **174.1** | 700.0 | 343.4 | `cmx31qg420008ny01gis9m6kb` |
| **1× B70 · DSpark (`INK_SPEC=7`)** | `53a779e27e` | `reasoning-v1` (1024t) | **170.0** | 802.3 | 367.25 | `cmx31qgda000bny010obvsj2l` |
| **1× B70 · Plain** | `53a779e27e` | `reasoning-v1` (1024t) | **100.5** | 819.3 | 360.08 | `cmx31qgkc000fny01kv16x3eh` |
| **2× B70 Split (cut 25, 1M) · DSpark** | `53a779e27e` | `reasoning-v1` (1024t) | **159.7** | 861.1 | 342.58 | `cmx31qgrj000jny01nvcwtxmp` |

## 4. Direct Engine, Drafter Tradeoff, High-Concurrency (`c=1..64`) & Multi-Card Scaling Summary

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`15/15` `check-exact.sh` + `426/426` tensor dumps + `13/13` 1×B70 DFlash2 + `5/5` 2×B70 split DFlash2 ALL PASS, `0` GPU faults) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) Card 0 direct decode (`a3518b1dfb`, Win #36):**
  - **`code 319t` (full EOS):** Plain **103.95 tok/s** | DSpark **184.80 tok/s** (`3.41` tok/check) | **DFlash2 `218.68 tok/s`** (**`+18.3%` over DSpark, `2.10×` plain**; `4.50` tok/check, `84.8%` accept; fixed `k=7` reaches `5.05` tok/check).
  - **`haiku 64t`:** DSpark **132.17 tok/s** (`2.26` tok/check) | **DFlash2 `169.56 tok/s`** (**`+28.3%` over DSpark**; `3.10` tok/check, `82.4%` accept).
  - **`long1900` (`< 2K`, inside SWA-2048):** DSpark **136.90 tok/s** | **DFlash2 `149.85 tok/s`** (**`+9.5%` over DSpark**).
  - **`long3127` (`3K → 768t`, summarizing start of doc outside SWA-2048):** **DSpark `165.28 tok/s`** (`3.19` tok/check, full-attention layer 1) vs DFlash2 **121.01 tok/s** (`2.37` tok/check, pure SWA-2048). **Rule of thumb:** pick **DFlash2** (`+645 MiB` VRAM, constant `80 MiB` KV ring even at 1M ctx) for code, reasoning, math, chat, and recent-2K tasks; pick **DSpark** for long-document needle/summarization referencing `> 2K` tokens back.
  - **4-seq shared decode:** **176.1 tok/s**.
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `53a779e27e`, `INK_SPEC=0`):**
  - **1× B70:** `c=4 @ 2K` **205.29 tok/s** (`51.32/u`), `c=16 @ 2K` **403.14 tok/s** (`25.20/u`), `c=32 @ 2K` **581.37–582.0 tok/s** (`18.17/u`), `c=32 @ 8K` (`INK_RING9=1`, 2K prompt) **468.24 tok/s** (`14.63/u`).
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** HTTP `llm-decode-bench` `c=32 @ 0` **770.4–808.4 tok/s** (`24.1/u`), **`c=64 @ 0` `1,013.5–1,126.8 tok/s`** (`15.8–17.6/u`), `c=32 @ 4K` **610.0–679.8 tok/s** (`19.1/u`).
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
