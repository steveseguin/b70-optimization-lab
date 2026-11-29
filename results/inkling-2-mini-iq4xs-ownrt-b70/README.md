# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-29, Post-Win #30 / #31)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at engine commit `a233d4a2ff` (Win #31 single-card R15+R16 mega-bundle: `INK_CTL_DOWN_FUSED=1` + `INK_MIX_LIVE=1` + `INK_CTL64_PACK=1` + `INK_ROUTE_GRP_OPT=1` + `INK_PROD2_PPAIR=1`, `0` new spills `16→16`, `0` extra VRAM; Win #30 `fe9680a730` wide `ink_run_multi` turbo bundle: `INK_WIDE_FULLK_V3=1` + `INK_WIDE_CTL3=1`; installed `/home/steve/inkling-serve/bin/ink_run` SHA-256 `02a45891e8fae0a8f46afa08968963bc98614c6dd0f9f544da7f996ff2fb796c`, `/home/steve/inkling-serve/bin/ink_run_multi` SHA-256 `924901b8862a8777aede67409734feb0052500cca80976eec31171457229618b`).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Four completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`). Every request verified `cached_tokens == 0`, `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | VRAM @ 64K ctx (MiB) | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 | **102.22** | 102.22 | 101.37 | 97.08 | 223.8 | 27,726 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 | **101.63** | 101.67 | 100.87 | 96.59 | 225.4 | — | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`) 1× B70 | **131.54** | 131.85 | 116.69 | 110.96 | 224.9 | 28,537 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`) 1× B70 | **134.36** | 134.74 | 119.05 | 113.15 | 224.4 | — | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |

**Exact bit-identity across all 4 servers and prior baselines:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and output `sha256`** across Plain Server 1, Plain Server 2, DSpark Server 1, DSpark Server 2, and the prior Win #25 (`427dbd9491`) & R11 (`ce1f2ea9fa`) receipts. Wins #27/#29/#31 delivered **+6.39% to +6.76%** plain serving speed (`95.75 → 102.22 tok/s`) and **+4.33% to +4.41%** DSpark serving speed (`128.69 → 134.36 tok/s`) on top of Win #25.

## 2. Uncached Reading-Rate & TTFT Probe (`1,954` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,954 | 0 | 1.2464 | **1,567.7 tok/s** | **1,826.2 tok/s** |
| DSpark (card 1) | 1,954 | 0 | 1.2947 | **1,509.2 tok/s** | **1,655.9 tok/s** |

## 3. Direct Engine, High-Concurrency (`c=16/32/64`) & Multi-Card Scaling Summary

Full chronological measurements and bit-exactness gates (`check-exact.sh`, 15/15 checks + `426/426` tensor dumps bit-identical against baseline v8) live in [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md) and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) peak direct decode (Win #31 `a233d4a2ff`):** Plain **102.19 tok/s** (`code 128t`) / **102.15 tok/s** (`code 256t`, 6c mean **101.84**, 6/6 wins) / **94.41 tok/s** (3K, 6c mean **93.85**, 6/6 wins); DSpark **162.54 tok/s** (`code 256t`, 6c mean **160.03**, 6/6 wins) / **148.81 tok/s** (3K, 6c mean **146.03**, 6/6 wins); 4-seq shared decode **163.6 tok/s**.
- **Single-card (`1× B70`) prompt reading:** 3K **2,002.5 tok/s** (6c mean **1,901.5**, 6/6 wins), 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Wins #28/#30 `fe9680a730`):**
  - **1× B70 (`256p`):** `c=16 @ 2K` **399.76 tok/s** (`24.99/u`), `c=32 @ 2K` **578.27 tok/s** (`18.07/u`), `c=16 @ 8K` **398.58 tok/s** (`24.91/u`), `c=32 @ 8K` (`INK_RING9=1`) **575.55 tok/s** (`17.99/u`, **2.87 GiB** driver-free with SWA slab packing).
  - **2× B70 Data-Parallel (`cards 0+1`, `256p`):** `c=32 @ 2K` **780.98 tok/s** (`24.41/u`), **`c=64 @ 2K` `1,126.63 tok/s`** (`17.60/u` — **broke 1,100+ tok/s!**).
  - **2× B70 Split+Wide (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards 0+1`, `2K` prompt, 100.0% H/T overlap):** `c=32 @ 8K` (`262K` KV pos) **572.68 tok/s** (`17.97/u`); `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s** (`17.88/u`); `c=32 @ 32K` (`1,048,576` = 1M KV pos, Win #28) **366.21 tok/s** (`11.49/u`).
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
