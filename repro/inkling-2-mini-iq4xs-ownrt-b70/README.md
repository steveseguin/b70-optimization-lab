# Inkling-2-Mini UD-IQ4_XS: Own Xe Runtime on One Intel Arc Pro B70

**Candidate · expert lab replay · lossless bit-exact Xe2 SYCL/ESIMD/XMX engine · OpenAI-compatible HTTP server.**

> **New user? Start with the full step-by-step guide:** [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) (download weights, build `ink_run` & `ink_run_multi`, run 1×/2×/6× B70 CLI & OpenAI HTTP server, concurrency × context matrices).

This recipe builds and runs our standalone C++/SYCL/ESIMD/XMX runtime ([`experiments/own-xpu-runtime/inkling2/`](../../experiments/own-xpu-runtime/inkling2/)) for Unsloth's `UD-IQ4_XS` quantization of Thinking Machines' **Inkling-2-Mini** (26.2B MoE, 5.4B active/token, looped middle layers, up to 530K context on one 32 GiB B70, 1M context across 2–6 cards, and lossless wide concurrency up to `c=32/card`, `c=64` on 2×B70 DP, or `c=32 @ 32K` / `1,048,576` KV positions across `2× B70`), with optional lossless **DFlash2 Q8_0** (Win #36, `a3518b1dfb`) or **DSpark Q8_0** speculative decoding (`INK_DRAFT=<gguf> INK_SPEC=7`, auto-detected) that produces 100% bit-identical greedy tokens and logits.

## Lab Measurements, November 30, 2026 (Win #36 DFlash2 `a3518b1dfb`)

The servers used engine commit `a3518b1dfb` (**Win #36 native DFlash2 block-diffusion drafter** auto-detected via `INK_DRAFT=<gguf>`, `16→16` spills / `0` new spills from all 16 DFlash2 kernels, built on Win #35 `INK_NVSP=1` 40/40 NVFP4 `SEP_PACK` + load-time `RAW8` prompt sidecar + flat `W::w_bytes` + Win #34 `INK_Q6C=1` / `XDenseQ6C`; installed `ink_run` SHA-256 `7f800e50d6b47ae1be1a97ba323673a00e1b518f5fe460c7b520b3f4b9d55026`; `ink_run_multi` remains on `53a779e27e` SHA-256 `abc8d8c259284b26761d6d406c41549e4ad5d038245dd9fb1c2d59cc1dfdf7b2`). The package still needs a clean-host rebuild and independent output verification. [Publication manifest](publication-manifest.json)

### Six-Server Cold 12-Prompt OpenAI Suite (`cached_tokens == 0`, 512-Token Cap, 0 GPU Faults)

| Mode | Fresh Server 1 | Fresh Server 2 | Uncached Reading Probe (1,933 tok / wall TTFT) |
|---|---:|---:|---:|
| **Plain (1× B70)** | **103.67 tok/s** (c0, 1–100 class med; 102.84 full) | **102.94 tok/s** (c2, 1–100 class med; 102.30 full) | **1,690.8 tok/s** (1,729.0 engine, TTFT 1.143 s) |
| **DSpark `INK_SPEC=7` (1× B70)** | **138.59 tok/s** (c1, 1–100 class med; 122.73 full) | **141.44 tok/s** (c3, 1–100 class med; 125.10 full) | **1,584.0 tok/s** (1,596.2 engine, TTFT 1.220 s) |
| **DFlash2 `INK_SPEC=7` (1× B70, Win #36)** | **155.76 tok/s** (c1, 1–100 class med; 132.25 full, 125.03 wall) | **160.10 tok/s** (c3, 1–100 class med; `+13.2%` vs DSpark, `+54.4%` vs Plain; 135.61 full, 128.04 wall) | — |

### Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `7/7`)

- **1× B70 DFlash2 (`code-v1`, `a3518b1dfb`):** **`181.8 tok/s`** out (peak iter `187.9`, `684.6` prefill, `352.0 ms` TTFT, `78.1%` accept, `3.724` meanLen) — ID `cmx39koeq0026ny01slozp0z3`
- **1× B70 DFlash2 (`reasoning-v1`, `a3518b1dfb`):** **`180.5 tok/s`** out (peak iter `183.7`, `791.7` prefill, `370.4 ms` TTFT, `73.8%` accept, `3.657` meanLen) — ID `cmx39l7ok0029ny01pu7mdteq`
- **2× B70 Split (cut 25, 1M-capable) DFlash2 (`reasoning-v1`, `a3518b1dfb`):** **`171.6 tok/s`** out (peak iter `178.2`, `845.3` prefill, `348.1 ms` TTFT, `74.6%` accept, `3.531` meanLen) — ID `cmx39lxjr002cny01x32heuru`
- **1× B70 DSpark (`code-v1`, `53a779e27e`):** **`174.1 tok/s`** out (`700.0` prefill, `343.4 ms` TTFT) — ID `cmx31qg420008ny01gis9m6kb`
- **1× B70 DSpark (`reasoning-v1`, `53a779e27e`):** **`170.0 tok/s`** out (`802.3` prefill, `367.3 ms` TTFT) — ID `cmx31qgda000bny010obvsj2l`
- **1× B70 Plain (`reasoning-v1`, `53a779e27e`):** **`100.5 tok/s`** out (`819.3` prefill, `360.1 ms` TTFT) — ID `cmx31qgkc000fny01kv16x3eh`
- **2× B70 Split (cut 25, 1M-capable) DSpark (`reasoning-v1`, `53a779e27e`):** **`159.7 tok/s`** out (`861.1` prefill, `342.6 ms` TTFT) — ID `cmx31qgrj000jny01nvcwtxmp`

All **6,144 generated tokens** (12 prompts × 512 tokens) matched across all six fresh servers (Plain, DSpark, and DFlash2) and matched all prior baselines bit-for-bit. Direct CLI (`a3518b1dfb`) reaches **218.68 tok/s** DFlash2 (`code 319t` EOS, `+18.3%` vs DSpark, `2.10×` plain, `4.50` tok/check, `84.8%` accept) / **169.56 tok/s** (`haiku 64t`, `+28.3%` vs DSpark) / **149.85 tok/s** (`long1900 <2K`, `+9.5%` vs DSpark), **184.80 tok/s** DSpark (`code 319t` EOS) / **165.28 tok/s** at `long3127` (`3K → 768t`, vs DFlash2 `121.01 tok/s` — pick DFlash2 for code, reasoning, math, chat & recent-2K tasks; pick DSpark for long-doc needle/summarization `>2K` back), **103.95 tok/s** plain (`code 319t` EOS) / **97.12 tok/s** at 3K, **2,015.2 tok/s** 3K prompt, and **176.1 tok/s** 4-seq shared decode. Lossless wide concurrency (`ink_run_multi`, `53a779e27e`, `INK_SPEC=0`) reaches **581.4–582.0 tok/s** (`c=32 @ 2K`) on `1× B70`, **1,013.5–1,126.8 tok/s** (`c=64 @ 8K`) on `2× B70 DP`, and **575.1–669.2 tok/s** (`c=32 @ 0..8K`, **2,294 tok/s** 16K prefill) up to **366.21 tok/s** (`c=32 @ 32K`, **1,048,576** concurrent KV positions!) on `2× B70 Split+Wide`. [Server results](../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Quickstart & Concurrency Matrices](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Scoreboard](evidence/scoreboard.md.txt) · [Measurement CSV](evidence/scoreboard.csv)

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

The optional Win #36 DFlash2 run used a separate Q8_0 GGUF. The manifest above does not pin that file, so these downloads reproduce the Plain and DSpark inputs, not the exact benchmarked DFlash2 artifact.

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

Here `--require-natural-eos` rejects `ignore_eos=true` and requires a recorded `stop` or `length` reason. A `length` result reached the 512-token cap; it is not evidence of natural completion.

## Current Status and Remaining Gates

This package is retained at **`draft` / `candidate` (`lab-replay`)** status in this repository:
- All 15/15 engine exactness checks (`426/426` tensor dumps), 13/13 1×B70 DFlash2 checks, 5/5 2×B70 split (`INK_SPLIT=25`) DFlash2 checks, 4/4 `bench_c32.py` wide oracle checks, 7/7 verified LocalMaxxing runs, and 6 fresh-server realistic-suite gates (Plain, DSpark, and DFlash2; `cached_tokens == 0`, 12/12 bit-identical, 0 GPU faults) passed on the lab host.
- Clean-host OS installation replay, independent full-512 external llama.cpp oracle attestation, and external `neural.download` release publication remain pending owner review.
