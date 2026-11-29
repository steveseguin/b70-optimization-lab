# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-29, Post-Win #25 / #26)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at engine commit `427dbd9491` / `16a1b6560b` (Win #25 single-card R13 bundle: `INK_DOWN_TAIL=1` + `INK_PREP_DC=1` + `INK_APP47_QPRUNE=1` + `INK_APP47_FLASH_DEC=1`; Win #26 wide/split bundle: `2×B70` Split+Wide `INK_SPLIT=24` + SWA contiguous slab packing; installed `/home/steve/inkling-serve/bin/ink_run` SHA-256 `41d1c64ce16ca8172d11f1da9e5ac30860d931263ce285f77274d0a24be177f6`, `/home/steve/inkling-serve/bin/ink_run_multi` SHA-256 `dc9eb4a593ce29b7e8c746dc1d796da21b22a8ee38eb617650e3ec70a64f97c0`).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Four completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`). Every request verified `cached_tokens == 0`, `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | VRAM @ 64K ctx (MiB) | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 | **95.75** | 95.82 | 95.15 | 91.05 | 227.7 | 27,726 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 | **95.53** | 95.61 | 94.90 | 91.09 | 227.6 | — | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`) 1× B70 | **126.08** | 126.58 | 111.92 | 106.60 | 228.2 | 28,537 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`) 1× B70 | **128.69** | 128.90 | 113.85 | 108.37 | 228.0 | — | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |

**Exact bit-identity across all 4 servers and prior baselines:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and output `sha256`** across Plain Server 1, Plain Server 2, DSpark Server 1, DSpark Server 2, and the prior R11 (`ce1f2ea9fa`) receipts. Win #25 delivered **+1.31% to +1.64%** plain serving speed and **+0.14% to +0.54%** DSpark serving speed on top of R11.

## 2. Uncached Reading-Rate & TTFT Probe (`1,370` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,370 | 0 | 0.8585 | **1,595.9 tok/s** | **1,676.9 tok/s** |
| DSpark (card 1) | 1,370 | 0 | 0.9184 | **1,491.8 tok/s** | **1,539.3 tok/s** |

## 3. Direct Engine, High-Concurrency (`c=16/32/64`) & Multi-Card Scaling Summary

Full chronological measurements and bit-exactness gates (`check-exact.sh`, 15/15 checks + `426/426` tensor dumps bit-identical against baseline v8) live in [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md) and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) peak direct decode (Win #25):** Plain **95.76 tok/s** (`code 256t`, 6c mean **95.45**, 6/6 wins) / **90.08 tok/s** (3K, 6c mean **89.02**, 6/6 wins); DSpark **156.49 tok/s** (`code 256t`, 6c mean **153.85**) / **143.90 tok/s** (3K, 6c mean **141.09**, 6/6 wins); 4-seq shared decode **163.0 tok/s**.
- **Single-card (`1× B70`) prompt reading:** 3K **2,000.4 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Wins #24/#26):**
  - **1× B70:** `c=16 @ 2K` **327.04 tok/s** (`20.44/u`), `c=32 @ 2K` **462.48 tok/s** (`14.45/u`), `c=32 @ 8K` **403.08 tok/s** (`12.60/u`, **2.87 GiB** driver-free with SWA slab packing!).
  - **2× B70 Data-Parallel (`cards 0+1`):** `c=32 @ 2K` **641.29 tok/s** (`20.04/u`), `c=32 @ 8K` **580.56 tok/s** (`18.14/u`), `c=64 @ 2K` **903.49 tok/s** (`14.12/u`), `c=64 @ 8K` **790.24 tok/s** (`12.35/u`), `c=32 @ 24K` **450.11 tok/s** (`14.07/u`, `1.92 GiB` free/card with SWA slab packing).
  - **2× B70 Split+Wide (`INK_SPLIT=24`, `cards 0+1`, breaks `24K` DP VRAM wall):** `c=32 @ 28K` (`917K` KV pos, `INK_RING9=auto`) **263.84 tok/s** (`8.24/u`, `3.82/3.20 GiB` free); **`c=32 @ 32K` (`1,048,576` KV pos, `INK_RING9=1`) 248.56 tok/s** (`7.77/u`, `1.81/1.19 GiB` free).
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
