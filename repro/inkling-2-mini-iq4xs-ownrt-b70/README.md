# Inkling-2-Mini UD-IQ4_XS: Own Xe Runtime on One Intel Arc Pro B70

**Candidate · expert lab replay · lossless bit-exact Xe2 SYCL/ESIMD/XMX engine · OpenAI-compatible HTTP server.**

This recipe builds and runs our standalone C++/SYCL/ESIMD/XMX runtime ([`experiments/own-xpu-runtime/inkling2/`](../../experiments/own-xpu-runtime/inkling2/)) for Unsloth's `UD-IQ4_XS` quantization of Thinking Machines' **Inkling-2-Mini** (26.2B MoE, 5.4B active/token, looped middle layers, up to 530K context on one 32 GiB B70 or 1M context across 2–6 cards), with optional lossless **DSpark Q8_0** speculative decoding (`INK_SPEC=7`) that produces 100% bit-identical greedy tokens and logits.

## Lab measurements, November 28, 2026 (Post-R11)

The servers used engine commit `ce1f2ea9fa` (R11a `ffn_tail_reuse` + R11b `mix_fast` + R11d `wo_mr_pe` + `attn_tail`, SHA-256 `50452d312da661eb7d72d53ef871f00e1f549d0f168f8adf2985e16e01ea18a5`). The package still needs a clean-host rebuild and independent output verification. [Publication manifest](publication-manifest.json)

Measured across **four completely fresh OpenAI-compatible servers** (`serve/server.py`, 64K context tier, `INK_SERVE_SNAP=0`, empty cache library, `cached_tokens == 0` on every row, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, 512-token cap, 0 GPU faults):

| Mode | Fresh Server 1 | Fresh Server 2 | Uncached Reading Probe (1,276 tok / wall TTFT) | VRAM @ 64K ctx |
|---|---:|---:|---:|---:|
| **Plain (1× B70)** | **94.51 tok/s** (c0, 1–100 class med; 93.86 full) | **93.99 tok/s** (c2, 1–100 class med; 93.51 full) | **1,540.9 tok/s** (1,633.8 engine, TTFT 0.828 s) | 27,726 MiB |
| **DSpark `INK_SPEC=7` (1× B70)** | **125.40 tok/s** (c1, 1–100 class med; 111.03 full) | **128.51 tok/s** (c3, 1–100 class med; 113.71 full) | **1,463.9 tok/s** (1,526.3 engine, TTFT 0.872 s) | 28,537 MiB |

All **6,144 generated tokens** (12 prompts × 512 tokens) matched across all four fresh servers and matched the prior R10c baseline receipts bit-for-bit. In separate direct engine runs, the short code prompt reached **94.55 tok/s** plain (**88.12 tok/s** at 3K) and **155.19 tok/s** with DSpark (**142.39 tok/s** at 3K). Four sequences together reached **160.7 tok/s**. On six B70s, 200K shared decode reached **65.14 tok/s** plain / **138.69 tok/s** DSpark, and a 1,042,081-token needle test reached **891.6 input tok/s** and **68.59 output tok/s**. [Server results](../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Scoreboard at the time of the run](evidence/scoreboard.md.txt) · [Measurement CSV](evidence/scoreboard.csv)

## Requirements and Model Inputs

- **Hardware:** 1× Intel Arc Pro B70 32 GiB (or 2–6× B70 for split/1M context), Linux with `xe` kernel driver, ≥15 GiB host RAM.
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
# 1. Build ink_run with strict IEEE FP32 numerics (one compile at a time on 15 GiB RAM)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run /home/steve/inkling-serve/bin/ink_run

# 2. Run fast 1-card exactness gate (haiku/code/DSpark/3K logits + journal fault check)
experiments/own-xpu-runtime/inkling2/scripts/check-fast.sh /home/steve/inkling-serve/bin/ink_run 0

# 3. Run full 15-check bit-exactness gate (426/426 tensor dumps, DSpark, 4-seq, vision)
experiments/own-xpu-runtime/inkling2/scripts/check-exact.sh /home/steve/inkling-serve/bin/ink_run

# 4. Launch OpenAI-compatible HTTP server (default port 8001; override config via INK_SERVE_CONFIG)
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
