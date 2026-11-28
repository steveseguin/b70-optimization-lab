# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-11-28, Post-R11)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at engine commit `ce1f2ea9fa` (R11a `ffn_tail_reuse` + R11b `mix_fast` + R11d `wo_mr_pe` + `attn_tail`, installed binary `/home/steve/inkling-serve/bin/ink_run`, SHA-256 `50452d312da661eb7d72d53ef871f00e1f549d0f168f8adf2985e16e01ea18a5`).

## 1. Realistic Cold 12-Prompt Suite (One B70, OpenAI `/v1/chat/completions`, 512-Token Cap)

Four completely fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`). Every request verified `cached_tokens == 0`, `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | VRAM @ 64K ctx (MiB) | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 | **94.51** | 94.53 | 93.86 | 90.13 | 226.5 | 27,726 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 | **93.99** | 94.00 | 93.51 | 89.67 | 226.9 | — | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`) 1× B70 | **125.40** | 125.80 | 111.03 | 105.81 | 227.9 | 28,537 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`) 1× B70 | **128.51** | 128.91 | 113.71 | 108.26 | 227.1 | — | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |

**Exact bit-identity across all 4 servers and prior baseline:** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and output `sha256`** across Plain Server 1, Plain Server 2, DSpark Server 1, DSpark Server 2, and the prior R10c (`e50c0d8a93`) baseline receipts. Round 11 delivered **+1.31% to +1.84%** plain serving speed and **+2.90% to +2.98%** DSpark serving speed.

## 2. Uncached Reading-Rate & TTFT Probe (`1,276` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,276 | 0 | 0.8281 | **1,540.9 tok/s** | **1,633.8 tok/s** |
| DSpark (card 1) | 1,276 | 0 | 0.8717 | **1,463.9 tok/s** | **1,526.3 tok/s** |

## 3. Direct Engine & Multi-Card Context Scaling Summary

Full chronological measurements and bit-exactness gates (`check-exact.sh`, 15/15 checks + `426/426` tensor dumps bit-identical against baseline v8) live in [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md) and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Single-card (`1× B70`) peak direct decode:** Plain **94.55 tok/s** (`code 256t`, R11b) / **88.12 tok/s** (3K, R11b); DSpark **155.19 tok/s** (`code 256t`, R11d; c3 **154.87**) / **142.39 tok/s** (3K, R11d); 4-seq shared decode **160.7 tok/s**.
- **Single-card (`1× B70`) prompt reading:** 3K **1,985 tok/s**, 31K **1,548 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
