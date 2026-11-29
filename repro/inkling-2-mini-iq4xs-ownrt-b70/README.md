# Inkling-2-Mini UD-IQ4_XS: Own Xe Runtime on One Intel Arc Pro B70

**Candidate · expert lab replay · lossless bit-exact Xe2 SYCL/ESIMD/XMX engine · OpenAI-compatible HTTP server.**

This recipe builds and runs our standalone C++/SYCL/ESIMD/XMX runtime ([`experiments/own-xpu-runtime/inkling2/`](../../experiments/own-xpu-runtime/inkling2/)) for Unsloth's `UD-IQ4_XS` quantization of Thinking Machines' **Inkling-2-Mini** (26.2B MoE, 5.4B active/token, looped middle layers, up to 530K context on one 32 GiB B70, 1M context across 2–6 cards, and lossless wide concurrency up to `c=32/card` or `c=32 @ 32K` / `1,048,576` KV positions across `2× B70`), with optional lossless **DSpark Q8_0** speculative decoding (`INK_SPEC=7`) that produces 100% bit-identical greedy tokens and logits.

## Lab measurements, November 29, 2026 (Post-Win #30 / #31)

The servers used engine commit `a233d4a2ff` (Win #31 single-card R15+R16 mega-bundle: `INK_CTL_DOWN_FUSED=1` + `INK_MIX_LIVE=1` + `INK_CTL64_PACK=1` + `INK_ROUTE_GRP_OPT=1` + `INK_PROD2_PPAIR=1`, `0` new spills `16→16`, `0` extra VRAM; Win #30 `fe9680a730` wide `ink_run_multi` turbo bundle: `INK_WIDE_FULLK_V3=1` + `INK_WIDE_CTL3=1`; `ink_run` SHA-256 `02a45891e8fae0a8f46afa08968963bc98614c6dd0f9f544da7f996ff2fb796c`, `ink_run_multi` SHA-256 `924901b8862a8777aede67409734feb0052500cca80976eec31171457229618b`). The package still needs a clean-host rebuild and independent output verification. [Publication manifest](publication-manifest.json)

Measured across **four completely fresh OpenAI-compatible servers** (`serve/server.py`, 64K context tier, `INK_SERVE_SNAP=0`, empty cache library, `cached_tokens == 0` on every row, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, 512-token cap, 0 GPU faults):

| Mode | Fresh Server 1 | Fresh Server 2 | Uncached Reading Probe (1,954 tok / wall TTFT) | VRAM @ 64K ctx |
|---|---:|---:|---:|---:|
| **Plain (1× B70)** | **102.22 tok/s** (c0, 1–100 class med; 101.37 full) | **101.63 tok/s** (c2, 1–100 class med; 100.87 full) | **1,567.7 tok/s** (1,826.2 engine, TTFT 1.246 s) | 27,726 MiB |
| **DSpark `INK_SPEC=7` (1× B70)** | **131.54 tok/s** (c1, 1–100 class med; 116.69 full) | **134.36 tok/s** (c3, 1–100 class med; 119.05 full) | **1,509.2 tok/s** (1,655.9 engine, TTFT 1.295 s) | 28,537 MiB |

All **6,144 generated tokens** (12 prompts × 512 tokens) matched across all four fresh servers and matched the prior Win #25 (`427dbd9491`) and R11 (`ce1f2ea9fa`) baseline receipts bit-for-bit. In separate direct engine runs, the short code prompt reached **102.19 tok/s** plain (**94.41 tok/s** at 3K) and **162.54 tok/s** with DSpark (**148.81 tok/s** at 3K), 3K prompt reached **2,002.5 tok/s**, and four sequences together reached **163.6 tok/s**. For lossless wide concurrency (`ink_run_multi`, `INK_SPEC=0`, Win #30), `1× B70` reaches **578.27 tok/s** (`c=32 @ 2K`) / **575.55 tok/s** (`c=32 @ 8K`, `2.87 GiB` free), `2× B70 DP` reaches **780.98 tok/s** (`c=32`, `24.41/u`) and **1,126.63 tok/s** (`c=64`, `17.60/u`), and `2× B70 Split+Wide` (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`) reaches **572.68 tok/s** at `c=32 @ 8K`, **569.84 tok/s** at `c=32 @ 28K` (`917K` KV pos), and **366.21 tok/s** at `c=32 @ 32K` (**1,048,576** concurrent KV positions!). On six B70s, 200K shared decode reached **65.14 tok/s** plain / **138.69 tok/s** DSpark, and a 1,042,081-token needle test reached **891.6 input tok/s** and **68.59 output tok/s**. [Server results](../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Scoreboard at the time of the run](evidence/scoreboard.md.txt) · [Measurement CSV](evidence/scoreboard.csv)

## Requirements and Model Inputs

- **Hardware:** 1× Intel Arc Pro B70 32 GiB (or 2–6× B70 for DP/split wide concurrency & 1M context), Linux with `xe` kernel driver, ≥15 GiB host RAM.
- **Toolchain:** Intel oneAPI DPC++/C++ Compiler **2026.1** (`icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31`), Level Zero, Python 3.12 with `aiohttp` and `jinja2` for the OpenAI server.
- **Weights** ([`manifests/models.json`](manifests/models.json), revision `45fd08764f2b0bf16b03a5483a80e5c7aaec8772`):

```bash
hf download unsloth/Inkling-2-Mini-GGUF \
  --revision 45fd08764f2b0bf16b03a5483a80e5c7aaec8772 \
  --local-dir /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf dspark-Inkling-2-Mini-Q8_0.gguf mmproj-BF16.gguf
```

## Build, Exactness Gate, and Launch

```bash
# 1. Build ink_run (single-card / DSpark / 6c split) and optional ink_run_multi (c=9..32 wide)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run /home/steve/inkling-serve/bin/ink_run
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run_multi /home/steve/inkling-serve/bin/ink_run_multi

# 2. Run fast 1-card exactness gate (haiku/code/DSpark/3K logits + journal fault check)
experiments/own-xpu-runtime/inkling2/scripts/check-fast.sh /home/steve/inkling-serve/bin/ink_run 0

# 3. Run full 15-check bit-exactness gate (426/426 tensor dumps, DSpark, 4-seq, vision)
experiments/own-xpu-runtime/inkling2/scripts/check-exact.sh /home/steve/inkling-serve/bin/ink_run

# 4. Launch OpenAI-compatible HTTP server (default port 8001; set seqs_per_card: 16..32 for wide serving)
python3 experiments/own-xpu-runtime/inkling2/serve/server.py

# 5. Reproduce cold uncached 12-prompt realistic suite (set INK_SERVE_SNAP=0 in config engine_env)
python3 scripts/bench-openai-realistic-suite.py \
  --base-url http://127.0.0.1:8001 --model inkling-2-mini-chat --api-mode chat \
  --max-tokens 512 --return-token-ids --require-natural-eos \
  --out /tmp/inkling2-realistic.json
```

## Current Status and Remaining Gates

This package is retained at **`draft` / `candidate` (`lab-replay`)** status in this repository:
- All 15/15 engine exactness checks and 4 fresh-server realistic-suite gates (`cached_tokens == 0`, 0 GPU faults) passed on the lab host.
- Clean-host OS installation replay, independent full-512 external llama.cpp oracle attestation, and external `neural.download` release publication remain pending owner review.
