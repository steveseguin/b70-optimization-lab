# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-30, Win #35 / #36)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at engine commit `53a779e27e` (Win #35 single-card `INK_NVSP=1` 40/40 NVFP4 `SEP_PACK` + load-time `RAW8` prompt sidecar + zero-alloc `CertView` + flat `W::w_bytes` + live `O(log N)` `Device::owned_rem` + Win #34 `INK_Q6C=1` / `XDenseQ6C` / `INK_S3P_SCALE4=1` / `INK_DSP_FFN_REG=1` / `INK_FFN_TAIL_PAR=1` / `INK_ATTN_WIN_NORM=1`, `0` new spills `16→16`; synced `ink_run_multi` on `53a779e27e` with `4/4` bit-exact oracle verifies; installed `/home/steve/inkling-serve/bin/ink_run` SHA-256 `0e7640834d5a2e28ce4166f0da188a57e15451df86eb39a2a5aa8bd95de0a488`, `/home/steve/inkling-serve/bin/ink_run_multi` SHA-256 `abc8d8c259284b26761d6d406c41549e4ad5d038245dd9fb1c2d59cc1dfdf7b2`).

Step-by-step build and usage guide: [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Four completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`). Every request verified `cached_tokens == 0`, `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |

**Exact bit-identity across all 4 servers and prior baselines:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and output `sha256`** across Plain Server 1, Plain Server 2, DSpark Server 1, DSpark Server 2, and all prior baselines (Win #31 `a233d4a2ff`, Win #25 `427dbd9491`, R11 `ce1f2ea9fa`). Wins #32–#35 delivered **+1.29% to +1.42%** plain serving speed (`102.22 → 103.67 tok/s`) and **+5.27% to +5.36%** DSpark serving speed (`134.36 → 141.44 tok/s`) on top of Win #31 (**+11.7%** plain and **+13.3%** DSpark over Nov 28!).

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`)

All 4 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`, `53a779e27e`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `verificationIssues: []`):

| Configuration | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Submission ID |
|---|---|---:|---:|---:|---|
| **1× B70 · DSpark (`INK_SPEC=7`)** | `code-v1` (1024t) | **174.1** | 700.0 | 343.4 | `cmx31qg420008ny01gis9m6kb` |
| **1× B70 · DSpark (`INK_SPEC=7`)** | `reasoning-v1` (1024t) | **170.0** | 802.3 | 367.25 | `cmx31qgda000bny010obvsj2l` |
| **1× B70 · Plain** | `reasoning-v1` (1024t) | **100.5** | 819.3 | 360.08 | `cmx31qgkc000fny01kv16x3eh` |
| **2× B70 Split (cut 25, 1M-capable) · DSpark** | `reasoning-v1` (1024t) | **159.7** | 861.1 | 342.58 | `cmx31qgrj000jny01nvcwtxmp` |

## 4. Direct Engine, High-Concurrency (`c=1..64`) & Multi-Card Scaling Summary

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`check-exact.sh`, 15/15 checks + `426/426` tensor dumps bit-identical against baseline v8) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) peak direct decode (Win #35 `53a779e27e`):** Plain **103.91 tok/s** (`code 319t` EOS; 6c cold `256t` **103.37**, `6/6` wins) / **97.12 tok/s** (3K `512t`; 6c cold `256t` **96.50**, `6/6` wins); DSpark **184.03 tok/s** (`code 319t` EOS; 6c cold `256t` **169.96**, c0 **172.45**, `6/6` wins) / **165.30 tok/s** (3K `768t`; 6c cold `256t` **154.94**, c0 **157.09**, `6/6` wins); 4-seq shared decode **176.1 tok/s** (new record!).
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `53a779e27e`, `INK_SPEC=0`):**
  - **1× B70:** `c=4 @ 2K` **205.29 tok/s** (`51.32/u`), `c=16 @ 2K` **403.14 tok/s** (`25.20/u`), `c=32 @ 2K` **581.37–582.0 tok/s** (`18.17/u`), `c=32 @ 8K` (`INK_RING9=1`, 2K prompt) **468.24 tok/s** (`14.63/u`).
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** HTTP `llm-decode-bench` `c=32 @ 0` **770.4–808.4 tok/s** (`24.1/u`), **`c=64 @ 0` `1,013.5–1,126.8 tok/s`** (`15.8–17.6/u`), `c=32 @ 4K` **610.0–679.8 tok/s** (`19.1/u`).
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
