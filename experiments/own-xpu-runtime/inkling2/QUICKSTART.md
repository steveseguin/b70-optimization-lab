# Quickstart: Running Inkling-2-Mini on Intel Arc Pro B70 (`own-xpu-runtime`)

A standalone, **bit-exact lossless** C++/SYCL/ESIMD/XMX inference engine and OpenAI-compatible HTTP server for **Thinking Machines Inkling-2-Mini** (`UD-IQ4_XS`, 26.2B MoE / 5.4B active, text + vision) on **1× to 6× Intel Arc Pro B70 (32 GiB)** GPUs.

Every optimization in this engine preserves **strict IEEE FP32 bit-exactness** (`-fp-model=precise -ffp-contract=off`) — optional **DSpark Q8_0** speculative decoding (`INK_SPEC=7`) and high-concurrency wide serving (`c=1..32/card`, `c=64` on 2×B70 DP, `c=32 @ 32K` / 1M KV positions on 2×B70 Split+Wide) produce **100% bit-identical** greedy tokens and FP32 logits compared to single-request plain decoding.

---

## Verified Performance Highlights (Win #35 / #36, `53a779e27e`)

### LocalMaxxing Verified Submissions (`lmx v0.1.69`, `verifiedRun: true`)

| Configuration | Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | LocalMaxxing ID |
|---|---|---:|---:|---:|---|
| **1× B70 · DSpark (`INK_SPEC=7`)** | `code-v1` (1024t) | **174.1** | 700.0 | 343.4 | `cmx31qg420008ny01gis9m6kb` |
| **1× B70 · DSpark (`INK_SPEC=7`)** | `reasoning-v1` (1024t) | **170.0** | 802.3 | 367.3 | `cmx31qgda000bny010obvsj2l` |
| **1× B70 · Plain (no drafter)** | `reasoning-v1` (1024t) | **100.5** | 819.3 | 360.1 | `cmx31qgkc000fny01kv16x3eh` |
| **2× B70 Split (cut 25, 1M-capable) · DSpark** | `reasoning-v1` (1024t) | **159.7** | 861.1 | 342.6 | `cmx31qgrj000jny01nvcwtxmp` |

### Direct CLI, Cold 12-Prompt OpenAI Suite & Concurrency Matrices

| Mode | Hardware | Verified Performance |
|---|---|---|
| **Single-User Plain (`ink_run`)** | 1× B70 (32 GiB) | **103.91 tok/s** (`code 319t` EOS) · **103.67 tok/s** cold 12-prompt OpenAI suite · **97.12 tok/s** @ 3K · **2,015 tok/s** 3K prompt |
| **Single-User DSpark (`ink_run`, `INK_SPEC=7`)** | 1× B70 (32 GiB) | **184.03 tok/s** (`code 319t` EOS) · **165.30 tok/s** @ 3K (`768t`) · **138.59–141.44 tok/s** cold 12-prompt OpenAI suite (12/12 bit-identical to Plain) |
| **High-Concurrency Wide (`ink_run_multi`, `INK_RING9=1`)** | 1× B70 (32 GiB) | **205.3 tok/s** (`c=4`) · **403.1 tok/s** (`c=16 @ 2K`, `25.2/u`) · **581.4–582.0 tok/s** (`c=32 @ 2K`, `18.2/u`) · **468.2 tok/s** (`c=32 @ 8K`, 2K prompt) |
| **Data-Parallel Wide (`ink_run_multi`, `cards: [0, 1]`)** | 2× B70 (64 GiB) | **770.4–808.4 tok/s** (`c=32 @ 0`, `24.1/u`) · **1,013.5–1,126.8 tok/s** (`c=64 @ 0`, `15.8–17.6/u`) · **610.0–679.8 tok/s** (`c=32 @ 4K`) |
| **Split+Wide Pipeline (`ink_run_multi`, `split=24`, `INK_SPLIT_PIPE=1`)** | 2× B70 (64 GiB) | **575.1–669.2 tok/s** (`c=32 @ 0..8K`, `18.0–20.9/u`) · **2,294 tok/s** 16K prefill · scales up to **`c=32 @ 32K` (1,048,576 KV positions @ 366.2 tok/s)**! |
| **6-Card Long Context (`ink_run`, cuts `7,15,23,30,37`)** | 6× B70 (192 GiB) | **4,794 tok/s** 100K prompt · **138.7 tok/s** 200K shared DSpark · **1,042,081-token needle** @ 891.6 prefill / **68.6 tok/s** DSpark |

---

## 1. Prerequisites

- **OS & Driver:** Linux (tested on Ubuntu 24.04 LTS, kernel `xe` DRM driver + Level Zero runtime) with 1–6× **Intel Arc Pro B70 32 GiB** (`intel_gpu_bmg_g31`).
- **Host RAM:** ≥15 GiB RAM (the engine loads weights directly to GPU VRAM in bounded slices; keep one `icpx` compile running at a time on 16 GiB hosts).
- **Compiler:** Intel oneAPI DPC++/C++ Compiler **2026.1** (`/opt/intel/oneapi/setvars.sh`).
- **Python (for OpenAI HTTP Server):** Python 3.10+ with `aiohttp`, `jinja2`, and optionally `pillow` (for vision/image inputs).
- **Tokenizer helper (`tokhelper`):** Requires a local build of `llama.cpp` (only for vocabulary tokenization; all GPU inference runs natively in `ink_run` / `ink_run_multi`).

---

## 2. Clone and Download Model Weights

```bash
git clone https://github.com/steveseguin/b70-optimization-lab.git
cd b70-optimization-lab

# Download Inkling-2-Mini UD-IQ4_XS (15.73 GB) + optional lossless DSpark Q8_0 drafter (0.40 GB) + optional vision projector
mkdir -p ~/models/Inkling-2-Mini-GGUF
hf download unsloth/Inkling-2-Mini-GGUF \
  --revision 45fd08764f2b0bf16b03a5483a80e5c7aaec8772 \
  --local-dir ~/models/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  mmproj-BF16.gguf
```

---

## 3. Build the Engine (`ink_run` & `ink_run_multi`)

Source Intel oneAPI and build either (or both) binaries with `scripts/build.sh` (which applies strict IEEE flags `-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31`):

```bash
mkdir -p ~/inkling-bin

# 1. Single-user / DSpark / 2-6 card split engine (fastest c=1..8, INK_NVSP=1 & INK_Q6C=1 enabled by default)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run ~/inkling-bin/ink_run

# 2. High-concurrency wide serving engine (c=9..32 per card, 2xB70 DP c=64, 2xB70 Split+Wide PIPE up to 1M KV)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run_multi ~/inkling-bin/ink_run_multi
```

> **Tip:** Set `export TMPDIR=/path/to/fast-disk/tmp` before building if `/tmp` is small. Compiling `ink_run` takes ~5–7 minutes; `ink_run_multi` takes ~9–11 minutes. Run one build at a time on 16 GiB hosts.

Ensure Intel oneAPI runtime libraries are on `LD_LIBRARY_PATH` when running:

```bash
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
```

---

## 4. Direct CLI Quick Test

### 1× B70 Plain vs Lossless DSpark (`ink_run`)

```bash
MODEL=~/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf
DRAFT=~/models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf

# Plain decode on card 0 (128 tokens)
~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 65536

# Lossless DSpark speculative decode on card 0 (bit-identical tokens & logits, ~170-184 tok/s on code/reasoning!)
INK_DRAFT="$DRAFT" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 65536
```

### 2× B70 Split Mode (`ink_run`, 128K–1M Context)

```bash
# Split across cards 0 and 1 at layer cut 25 with lossless DSpark
INK_SPLIT=25 INK_SPLIT_CARDS=0 INK_DRAFT="$DRAFT" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 1 <prompt.tokens> 128 131072
```

---

## 5. OpenAI-Compatible HTTP Server (`serve/server.py`)

`serve/server.py` exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/health`, and a built-in browser UI (`chat.html`) with SSE streaming, vision inputs, thinking/reasoning effort control (`reasoning_effort`), and optional prompt-cache saving.

### Build `tokhelper` and Install Server Files

```bash
# Edit dst/ref/gguf paths at the top of serve/install.sh if your layout differs, then:
experiments/own-xpu-runtime/inkling2/serve/install.sh ~/inkling-bin/ink_run
cp ~/inkling-bin/ink_run_multi /home/steve/inkling-serve/bin/ink_run_multi   # for wide serving
```

### Example Configurations (`INK_SERVE_CONFIG=/path/to/config.json`)

#### A. 1× B70 Interactive Chat + Lossless DSpark (Fastest Single User, 64K–515K Auto-Tier)

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0],
  "ctx_tiers": [65536, 131072, 300000, 515000],
  "default_max_tokens": 32768,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "/path/to/cache-lib",
  "load_at_start": true,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dspark-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7",
    "INK_VISION": "/path/to/mmproj-BF16.gguf"
  }
}
```

#### B. 1× B70 High-Concurrency Wide (`c=32 @ 8K`, ~582 tok/s Peak)

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0],
  "ctx_tiers": [8192],
  "seqs_per_card": 32,
  "seq_ctx": 8192,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "engine_multi_bin": "/home/steve/inkling-serve/bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "load_at_start": true,
  "engine_env": { "INK_SERVE": "1", "INK_RING9": "1" }
}
```

#### C. 2× B70 Data-Parallel Wide (`c=64 @ 8K`, ~1,013–1,127 tok/s Peak)

Use Config B above and simply change `"cards": [0, 1]`.

#### D. 2× B70 Split+Wide Continuous Pipeline (`c=32 @ 24K–32K`, up to 1,048,576 Concurrent KV Positions!)

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [[0, 1]],
  "split": "24",
  "ctx_tiers": [24576],
  "seqs_per_card": 32,
  "seq_ctx": 24576,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "engine_multi_bin": "/home/steve/inkling-serve/bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "load_at_start": true,
  "engine_env": { "INK_SERVE": "1", "INK_SPLIT_PIPE": "1" }
}
```

Launch and test:

```bash
INK_SERVE_CONFIG=/path/to/config.json python3 /home/steve/inkling-serve/server.py

curl -s http://127.0.0.1:8001/health
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a Python binary search."}],"max_tokens":256}'
```

---

## 6. Concurrency × Context Benchmark Matrices (`llm-decode-bench v0.7.7`, Cold `INK_SERVE_SNAP=0`)

Measured on `steve-TURIND8-2L2T` (Intel Arc Pro B70 32 GiB, `0` GPU faults) using the LocalMaxxing `llm-decode-bench v0.7.7` harness against `serve/server.py` (Win #35 `ink_run` + synced Win #36 `ink_run_multi`). We report honest steady-state stream ITL throughput (`per_user_p50 × concurrency`) alongside prefill rates:

### 1× B70 Wide (`seqs_per_card=32`, `seq_ctx=8192`, `INK_RING9=1`)

| Context | Prefill (tok/s) | `c=1` | `c=4` | `c=8` | `c=16` | `c=32` |
|---|---:|---:|---:|---:|---:|---:|
| **0 (short)** | — | **96.8** (`96.8/u`) | **203.0** (`50.8/u`) | **290.1** (`36.3/u`) | **390.9** (`24.4/u`) | **517.4** (`16.2/u` · `582.0` bench agg) |
| **4k (~3K tok)** | 1,190* | **92.3** (`92.3/u`) | **182.9** (`45.7/u`) | **251.0** (`31.4/u`) | **307.5** (`19.2/u`) | *warmup-timeout (see note)* |

### 2× B70 Data-Parallel Wide (`cards=[0, 1]`, `seqs_per_card=32`, `seq_ctx=8192`, `INK_RING9=1`)

| Context | Prefill (tok/s) | `c=1` | `c=8` | `c=16` | `c=32` | `c=64` |
|---|---:|---:|---:|---:|---:|---:|
| **0 (short)** | — | **96.3** (`96.3/u`) | **396.6** (`49.6/u`) | **570.0** (`35.6/u`) | **770.4** (`24.1/u`) | **1,013.5** (`15.8/u` · `1,126.8` bench agg) |
| **4k (~3K tok)** | 1,190* | **91.6** (`91.6/u`) | **361.9** (`45.2/u`) | **429.8** (`26.9/u`) | **610.0** (`19.1/u`) | *warmup-timeout (see note)* |

### 2× B70 Split+Wide Pipeline (`cards=[[0, 1]]`, `split=24`, `INK_SPLIT_PIPE=1`, `seq_ctx=24576`)

| Context | Prefill (tok/s) | `c=1` | `c=8` | `c=16` | `c=32` |
|---|---:|---:|---:|---:|---:|
| **0 (short)** | — | **93.1** (`93.1/u`) | **275.8** (`34.5/u`) | **370.2** (`23.1/u`) | **584.7** (`18.3/u` · `669.2` bench agg) |
| **4k (~3K tok)** | **1,984** | **89.3** (`89.3/u`) | **234.2** (`29.3/u`) | **290.1** (`18.1/u`) | **447.2** (`14.0/u` · `583.1` bench agg) |
| **8k (~5.8K tok)** | **1,936** | **87.5** (`87.5/u`) | **231.2** (`28.9/u`) | **284.7** (`17.8/u`) | *(direct `bench_c32`: **575.1** @ 2K prompt)* |
| **16k (~11.5K tok)** | **2,294** | **84.6** (`84.6/u`) | **212.9** (`26.6/u`) | *warmup-timeout* | *warmup-timeout* |

> **Note on wide prefill & warmup timeouts (`*`):** Wide mode currently defaults `seq_ubatch=512` (giving `1,190 tok/s` per card on cold 3K prefills vs `2,015 tok/s` on single-seq `ink_run`), so 32 simultaneous cold 3K prefills take ~62s and hit `llm-decode-bench`'s default warmup timeout — **not** OOM. Speeding up wide prefill is our #1 Round 19 optimization target! Also note that LocalMaxxing's `/api/inference-benchmarks` matrix endpoint currently accepts `vLLM`/`SGLang` reports only, so our official LocalMaxxing entries are submitted via `lmx speed-test run custom` (`verifiedRun: true`).

---

## 7. Key Environment Variables & Tuning

| Variable | Default | Description |
|---|---|---|
| `INK_DRAFT=<path>` | unset | Path to `dspark-Inkling-2-Mini-Q8_0.gguf` lossless drafter (`ink_run` single-seq) |
| `INK_SPEC=7` | `0` | Max speculative draft tokens per round (bit-exact lossless verification) |
| `INK_NVSP=1` | `1` | NVFP4 residual scale packing + load-time `RAW8` prompt sidecar (`ink_run`; auto-skips if free VRAM `< 2.5 GiB`) |
| `INK_Q6C=1` | `1` | Compact Q6_K attention layout (`-33.33 MB` VRAM, `ink_run`) |
| `INK_RING9=1` | `0` | Compact 9-tile SWA KV ring (`ink_run_multi`; unlocks `c=32 @ 8K` on 1×B70 & `c=32 @ 32K` on 2×B70) |
| `INK_SPLIT=24` | unset | Pipeline cut layer (`24` for 2×B70 Split+Wide; `25` for 2×B70 single-seq; `7,15,23,30,37` for 6×B70) |
| `INK_SPLIT_PIPE=1` | `0` | Continuous 2-microbatch overlapped pipeline for 2×B70 Split+Wide (`100%` H/T overlap) |
| `INK_SERVE_SNAP=0` | `1` | Disable automatic prefix-cache snapshots (use `0` for cold-prefill benchmarking) |

---

## 8. Further Reading

- Full chronological optimization scoreboard: [`SCOREBOARD.md`](SCOREBOARD.md)
- Reproducible lab recipe & `neural.download` package: [`repro/inkling-2-mini-iq4xs-ownrt-b70/README.md`](../../../repro/inkling-2-mini-iq4xs-ownrt-b70/README.md)
- Cold 12-prompt OpenAI server measurements: [`results/inkling-2-mini-iq4xs-ownrt-b70/README.md`](../../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md)
- Closed experiments (do not repeat): [`DO-NOT-REPEAT.md`](DO-NOT-REPEAT.md)
