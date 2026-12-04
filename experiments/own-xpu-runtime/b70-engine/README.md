# `b70_engine` — Single-Binary Unified Xe2 SYCL/ESIMD/XMX GGUF Engine (`v0.9-universal`)

One single native Xe2 SYCL/ESIMD/XMX executable (`bin/b70_engine`, strict-IEEE `-fp-model=precise -ffp-contract=off`, `intel_gpu_bmg_g31` AOT) running **every** native Arc Pro B70 model architecture — **zero `llama.cpp`, zero Intel oneAPI install required** — shipped in the `89.2 MiB` zero-oneAPI release ([`b70-runtime-v0.9-universal`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.9-universal)).

## Unified Architectures in One Binary (`b70_engine`)
- **Qwen4-35B-A3B (`qwen4exp`, Wave-4):** Hyper-Connections (`HC=4`), lazy-`mmap` + multi-threaded `pread()` PLE, hybrid GDN + QSA, planar `Q6_K_P` + 2×-occupancy `grf_size<128>` 256×8 MoE XMX DPAS, extended `--mtp 0..7` + 100% lossless confidence-gated `--mtp-adaptive`, replicated local `blk.40` MTP, dedicated hardware Level Zero BCS||CCS pipelined TP=1/2/4 prefill, and continuous wide-batching (`--slots 1..32`).
- **Inkling-2-Mini (`inkling2` / `inkling2_loop`, Mega-Win #62 embedded):** Both `ink_run` (1×/TP2/TP4, DFlash2, DSpark, Vision, Cache, Split) and `ink_run_multi` (Wide `B=1..32`, Ring9, 2× Split+Pipe, `-multi-bench`) compiled directly into `b70_engine` via `-fsycl-device-code-split=per_source` (0 codegen drift across all 7,993 `.ze_info` kernels), with auto-dispatch on GGUF architecture plus compatibility symlinks `ink_run`, `ink_run_multi`, `inkling2` -> `b70_engine`.
- **Universal Shared Xe2 Core:** `gemma4` (dense & 128-expert MoE), `qwen35` / `qwen35moe` / `qwen3.8` (hybrid Gated DeltaNet), `qwen3` / `qwen3moe`, `qwen2`, `llama`, and `phi3` with native zero-dependency GGUF BPE tokenizer, FP16 (`lossless`) & Q8_0 (`balanced`, `-47%` KV VRAM) KV caches, 1×/2×/4× TP, and Grouped MoE exact-split Xe2 XMX DPAS prefill.
- **Zero-oneAPI & Zero-Python-Dependency Serving:** Bundles all 9 redistributable Intel SYCL + Level Zero UR + UMF libraries in `lib/`, plus Python stdlib-only `serve/universal_server.py` (continuous wide-batching `--slots 2..32`, multi-replica DP `--replicas`, `--mtp 0..7 --mtp-adaptive`) and `server.py`.

## Verified Hardware Highlights (`b70_engine v0.9-universal`, Intel Arc Pro B70)

| Model | Topology | Decode / Prefill (FP16 KV) | Parity & Receipts |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `1× B70` | **120.5** plain / **182.6** MTP (`190.5` Adapt5) · **2,952–2,998** P256 · **643.9** Wide-32 | **161.76 tok/s LMX #5** (beats RTX PRO 6000 Blackwell @ `152.50`! `cmx97auu201dwmf01vpe87791`); 128/128 & 32/32 exact |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `2× B70 TP=2` | **213.2** Adapt5 · **4,065** warm P512 | **190.06 tok/s LMX #4** (`cmx97av2p01e1mf01fkcqzi8b`); exact |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `4× B70 TP=4` | **253.0–267.1** Adapt5 · **3,743–4,027** P512 | **221.28 tok/s LMX #1 OVERALL** (`cmx97avch01e6mf01uu5t8q0q`); 128/128 & 32/32 exact |
| **Inkling-2-Mini** (`UD-IQ4_XS`+DF2) | `1× / 4× / Wide` | **110.5** 1× Plain / **254.8** 1× DF2 / **338.9** 4× DF2 / **697.9** 1× `W=32` (`806.6` 2×) | 128/128 & 319/319 bit-exact + `W=32` `IDENTICAL` vs frozen Win #19 oracle |
| **Gemma 4 26B-A4B** (`UD-Q8_K_XL`) | `1× B70` | **62.2–68.3 tok/s** dec · **854.1 tok/s** 256t Grouped MoE XMX pref | 32/32 exact |
| **Qwen3.8-27B** (`Q4_K_M`) | `1× / 2× B70` | **16.6–23.7** (1×) / **23.6** (2× TP=2) · **291.6 tok/s** 256t XMX pref | 96/96 exact |

## Quick Start

```bash
# Via b70 CLI (auto-downloads b70-runtime-v0.9-universal with SHA-256 verification)
b70 run qwen4-35b-a3b                          # 1x B70 (or --gpus 2 / --gpus 4)
b70 run inkling-2-mini                         # Embedded Mega-Win #62 single/TP/wide
b70 serve /path/to/any-model.gguf              # Gemma 4, Qwen 3.5/3.6/3.8, Llama, Qwen2/3, Phi-3/4

# Or build from source (requires Intel oneAPI icpx)
bash experiments/own-xpu-runtime/b70-engine/scripts/build.sh experiments/own-xpu-runtime/b70-engine/build/b70_engine
```
