# Inkling-2-Mini UD-IQ4_XS: Own Xe Runtime on One Intel Arc Pro B70

**Candidate · expert lab replay · lossless bit-exact Xe2 SYCL/ESIMD/XMX engine · OpenAI-compatible HTTP server.**

> **New user? Start with the full step-by-step guide:** [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) (download weights, build `ink_run` & `ink_run_multi`, run 1×/2×/6× B70 CLI & OpenAI HTTP server, concurrency × context matrices).

This recipe builds and runs our standalone C++/SYCL/ESIMD/XMX runtime ([`experiments/own-xpu-runtime/inkling2/`](../../experiments/own-xpu-runtime/inkling2/)) for Unsloth's `UD-IQ4_XS` quantization of Thinking Machines' **Inkling-2-Mini** (26.2B MoE, 5.4B active/token, looped middle layers, up to 530K context on one 32 GiB B70, 1M context across 2–6 cards, and lossless wide concurrency up to `c=32/card` at **663.32 tok/s**, `c=64` on 2×B70 DP scaling to `~1,327 tok/s`, or `c=32 @ 32K` / `1,048,576` KV positions across `2× B70`), with optional lossless **DFlash2** (Win #41/#44, `d45cfe8a7f`, `−148.6 MB` VRAM) or **DSpark Q8_0** speculative decoding (`INK_DRAFT=<gguf> INK_SPEC=7`, auto-detected) that produces 100% bit-identical greedy tokens and logits.

## Lab Measurements, November 30, 2026 (Wins #41–#44: `ink_run` `d45cfe8a7f` + `ink_run_multi` `586f898204`)

The production binaries use commits **`d45cfe8a7f` (`ink_run`, Win #44)** — adding calibrated DFlash2 adaptive speculation (`0` new kernels, `0 B` VRAM, `INK_SPEC_DF2_CAL=0` rollback, calibrated `QK`/`cost0`/`qmin=2048`/`kvx=4e-4`) on top of Win #41 `df2_q4_xmx` (Q4_0 FFN + 48K LM head **`−148.6 MB` VRAM** + XMX `AttnSpanXmxK<32>`), Win #39 `xmx_esimd_m28`, Win #38 `df2fast`, Win #36 native DFlash2, Win #35 `INK_NVSP=1`, and Win #34 `INK_Q6C=1`/`XDenseQ6C` (`16→16` spills / `0` new spills, installed SHA-256 `cbf81dfc4c53e3b62556f5dc588655626b9f88423a0873f45ec1549dfce44e27`) — and **`586f898204` (`ink_run_multi`, Win #43)** — adding `WideAttnWinNormK` + zero-SLM `WidePrepDirectK<16>` (`TR16_S2`, `INK_WIDE_ATTN_WIN/PREP=1`) on top of Win #42 (`74c9e4d49c` `wide_router_f32h` `TOK2_R16` + `wide_ej_tail`), Win #40 (`e70b94ba56` `Q6KTileR4K` + `CtlDownWideTok2K` + `PACK16_T1`), and Win #37 (`8aeb0a8298` `moe_route_plan_wide.hpp` 48L `-192` launches + auto wide `ub` `512 → 896`, `1,622.3 tok/s` 3K wide prefill; `16→16` spills / `0` new spills, `25/25` oracle `IDENTICAL`, installed SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6`). The package still needs a clean-host rebuild and independent output verification. [Publication manifest](publication-manifest.json)

### Six-Server Cold 12-Prompt OpenAI Suite (`cached_tokens == 0`, 512-Token Cap, 0 GPU Faults)

| Mode | Fresh Server 1 | Fresh Server 2 | Uncached Reading Probe (1,933 tok / wall TTFT) |
|---|---:|---:|---:|
| **Plain (1× B70, Win #35)** | **103.67 tok/s** (c0, 1–100 class med; 102.84 full) | **102.94 tok/s** (c2, 1–100 class med; 102.30 full) | **1,690.8 tok/s** (1,729.0 engine, TTFT 1.143 s) |
| **DSpark `INK_SPEC=7` (1× B70, Win #35)** | **138.59 tok/s** (c1, 1–100 class med; 122.73 full) | **141.44 tok/s** (c3, 1–100 class med; 125.10 full) | **1,584.0 tok/s** (1,596.2 engine, TTFT 1.220 s) |
| **DFlash2 `INK_SPEC=7` (1× B70, Win #44)** | **174.82 tok/s** (c1, 1–100 class med; `+6.79%` vs Win #39 `163.71`, `+26.1%` vs DSpark, `+68.6%` vs Plain; 178.28 med100, 143.90 full, 131.90 wall) | **178.11 tok/s** (c3, 1–100 class med; `+6.61%` vs Win #39 `167.06`, `+25.9%` vs DSpark, `+71.8%` vs Plain; 181.34 med100, 146.65 full, 134.14 wall) | — |

### Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `16/16`)

- **1× B70 Win #44 DFlash2 (`reasoning-v1`, 1024t, `d45cfe8a7f`):** **`197.7 tok/s`** out (**`+10.0 tok/s` / `+5.33%` vs Win #39 `187.7`! `107.4%` bandwidth-normalized efficiency vs #1 Blackwell RTX PRO 6000 `552.6` @ `1.8 TB/s`!** `794.3` prefill, `371.41 ms` TTFT) — ID `cmx3vxaw5000tll01qtgp73zm`
- **2× B70 Split (cut 25, 1M) Win #44 DFlash2 (`reasoning-v1`, 1024t, `d45cfe8a7f`):** **`191.7 tok/s`** out (peak `192.5`, `848.8` prefill, `348.75 ms` TTFT) — ID `cmx3vycra000wll01q6xnaxjs`
- **1× B70 Win #44 DFlash2 (`code-v1`, 1024t, `d45cfe8a7f`):** **`189.0 tok/s`** out (peak `191.7`, `682.1` prefill, `354.78 ms` TTFT) — ID `cmx3vwsv4000qll01lnzwjysy`
- **1× B70 Win #44 DFlash2 (`code-v1`, 256t, `d45cfe8a7f`):** **`230.9 tok/s`** out (peak `231.6`, `686.8` prefill, `353.51 ms` TTFT) — ID `cmx3vu4hz000cll01poy2r101`
- **2× B70 Split (cut 25, 1M) Win #44 DFlash2 (`reasoning-v1`, 256t, `d45cfe8a7f`):** **`229.5 tok/s`** out (`854.9` prefill, `347.42 ms` TTFT) — ID `cmx3vux5e000lll014arvm16m`
- **1× B70 Win #44 DFlash2 (`reasoning-v1`, 256t, `d45cfe8a7f`):** **`219.2 tok/s`** out (peak `241.3`, `793.5` prefill, `370.49 ms` TTFT) — ID `cmx3vu9hy000fll0161kzgx5o`
- **2× B70 Split (cut 25, 1M-ctx capable) Win #39 DFlash2 (`reasoning-v1`, 1024t, `0cafe6a303`):** **`191.2 tok/s`** out (`850.5` prefill, `348.0 ms` TTFT) — ID `cmx3hia1o00agny01ze2vupi6`
- **1× B70 Win #39 DFlash2 (`code-v1`, 1024t, `0cafe6a303`):** **`190.2 tok/s`** out (`688.7` prefill, `351.2 ms` TTFT) — ID `cmx3hcy5l007vny019r7jfya3`
- **1× B70 Win #39 DFlash2 (`reasoning-v1`, 1024t, `0cafe6a303`):** **`187.7 tok/s`** out (`791.9` prefill, `371.6 ms` TTFT) — ID `cmx3hdgm80089ny01s63ytlvc`
- **1× B70 Win #36 DFlash2 (`code-v1`, 1024t, `a3518b1dfb`):** **`181.8 tok/s`** out (peak iter `187.9`, `684.6` prefill, `352.0 ms` TTFT, `78.1%` accept, `3.724` meanLen) — ID `cmx39koeq0026ny01slozp0z3`
- **1× B70 Win #36 DFlash2 (`reasoning-v1`, 1024t, `a3518b1dfb`):** **`180.5 tok/s`** out (peak iter `183.7`, `791.7` prefill, `370.4 ms` TTFT, `73.8%` accept, `3.657` meanLen) — ID `cmx39l7ok0029ny01pu7mdteq`
- **2× B70 Split (cut 25, 1M-capable) Win #36 DFlash2 (`reasoning-v1`, 1024t, `a3518b1dfb`):** **`171.6 tok/s`** out (peak iter `178.2`, `845.3` prefill, `348.1 ms` TTFT, `74.6%` accept, `3.531` meanLen) — ID `cmx39lxjr002cny01x32heuru`
- **1× B70 Win #35 DSpark (`code-v1`, 1024t, `53a779e27e`):** **`174.1 tok/s`** out (`700.0` prefill, `343.4 ms` TTFT) — ID `cmx31qg420008ny01gis9m6kb`
- **1× B70 Win #35 DSpark (`reasoning-v1`, 1024t, `53a779e27e`):** **`170.0 tok/s`** out (`802.3` prefill, `367.3 ms` TTFT) — ID `cmx31qgda000bny010obvsj2l`
- **1× B70 Win #35 Plain (`reasoning-v1`, 1024t, `53a779e27e`):** **`100.5 tok/s`** out (`819.3` prefill, `360.1 ms` TTFT) — ID `cmx31qgkc000fny01kv16x3eh`
- **2× B70 Split (cut 25, 1M-capable) Win #35 DSpark (`reasoning-v1`, 1024t, `53a779e27e`):** **`159.7 tok/s`** out (`861.1` prefill, `342.6 ms` TTFT) — ID `cmx31qgrj000jny01nvcwtxmp`

All **6,144 generated tokens** (12 prompts × 512 tokens) matched across all six fresh servers (Plain, DSpark, and Win #44 DFlash2) and matched all prior baselines bit-for-bit. Direct CLI (`60d8a8ab97` / `d45cfe8a7f`, paired ABBA Card 0) reaches **233.38 tok/s (peak `233.73 tok/s`)** DFlash2 (`code 319t` EOS, `2.25×` plain `103.89`, `+2.97%` vs Win #39 `226.65`, `−148.6 MB` VRAM; Win #44 `233.08` peak `233.29`) / **176.41 tok/s** (`haiku 64t`, Win #39) / **149.85 tok/s** (`long1900 <2K`, Win #36), **189.90 tok/s** DSpark (`code 319t` EOS, Win #39) / **165.28 tok/s** at `long3127` (`3K → 768t`, vs Win #44 DFlash2 `129.56 tok/s` — pick DFlash2 for code, reasoning, math, chat & recent-2K tasks; pick DSpark for long-doc needle/summarization `>2K` back), **103.89–103.95 tok/s** plain (`code 319t` EOS) / **97.12 tok/s** at 3K, **2,015.2 tok/s** 3K prompt, and **180.0 tok/s** `INK_SEQS=4` shared decode (`+1.9%`). Lossless wide concurrency (`ink_run_multi`, Wins #37/#40/#42/#43 `586f898204`, `INK_SPEC=0`) reaches **662.78 tok/s (peak `663.32 tok/s`, `20.73 tok/s/user`)** at `c=32 @ code/2K` on `1× B70` (**452.81 / peak `453.13 tok/s`** at `c=16 @ code/2K`, **313.77** `c=9 @ code/2K` / **400.76** `c=9 @ 2K mixed`, **495.37 / peak `495.41 tok/s`** at `c=32 @ 1600t/2K` [Win #42 peak `496.22`], **492.27 / peak `492.57 tok/s`** at `c=32 @ 3000t/8K RING9=1`, and **1,622.3 tok/s** 3K wide prefill via auto `ub=896`), scales to **`~1,327 tok/s`** (`c=64 @ code/2K`) on `2× B70 DP` (`1,013.5–1,126.8 tok/s` HTTP on `53a779e27e`), and reaches **575.1–669.2 tok/s** (`c=32 @ 0..8K`, **2,294 tok/s** 16K prefill) up to **366.21 tok/s** (`c=32 @ 32K`, **1,048,576** concurrent KV positions!) on `2× B70 Split+Wide`. [Server results](../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Quickstart & Concurrency Matrices](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Scoreboard](evidence/scoreboard.md.txt) · [Measurement CSV](evidence/scoreboard.csv)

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
- All 15/15 engine exactness checks (`426/426` tensor dumps), 9/9–13/13 1×B70 & 2×B70 split (`INK_SPLIT=25`) DFlash2 checks, 25/25 `bench_c32.py` wide oracle checks (`IDENTICAL` vs frozen Win #19 oracle), 16/16 verified LocalMaxxing runs, and 6 fresh-server realistic-suite gates (Plain, DSpark, and Win #44 DFlash2; `cached_tokens == 0`, 12/12 bit-identical, 0 GPU faults) passed on the lab host.
- Clean-host OS installation replay, independent full-512 external llama.cpp oracle attestation, and external `neural.download` release publication remain pending owner review.
