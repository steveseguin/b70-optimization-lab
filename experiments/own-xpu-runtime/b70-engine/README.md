# `b70_engine` — Universal Xe2 SYCL Multi-Architecture GGUF Runtime

A compact (`881 KB`), strict-IEEE Intel Xe2 SYCL GGUF inference engine for **Intel Arc Pro B70 (BMG-G31)** GPUs, packaged as a self-contained `25.1 MiB` zero-oneAPI, zero-Python-dependency release (`engine-b70-universal-v0.1`).

## Features
- **Zero Intel oneAPI install required:** release bundles all 9 redistributable Intel SYCL + Level Zero UR + UMF shared libraries in `lib/`.
- **Zero Python dependencies required:** `serve/universal_server.py` uses Python 3 standard library only (`ThreadingHTTPServer` + `bin/tokhelper` + `b70_engine --serve`).
- **Supported GGUF architectures:** `llama` (Llama / Mistral), `qwen2` (Qwen2 / DeepSeek-R1-Distill), `qwen3` (QK-norm), `phi3` (Phi-3 / Phi-4-mini fused QKV/FFN + partial LongRoPE + tied lm_head).
- **Supported tensor quantizations:** `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `IQ4_XS`, `IQ4_NL`, `F16`, `BF16`, `F32`.
- **Two-axis honest KV quality:**
  - `--kv f16` (`--quality lossless`, default): strict-IEEE FP16 KV cache.
  - `--kv q8` (`--quality balanced`): Q8_0 KV cache (`-47%` KV VRAM & bandwidth; 96/96 exact token parity with FP16 KV verified on all 4 architectures).
- **Low host RAM footprint:** bounded 16 MiB staging buffer + `madvise`/`posix_fadvise(DONTNEED)` page eviction so 14+ GiB models load cleanly on 16 GiB RAM hosts.
- **OS portability seam:** `src/platform.hpp` abstracts Linux `mmap` / Windows `CreateFileMapping`.

## Verified 1× Arc Pro B70 Benchmarks (Zero-oneAPI Bundle, Card 5)

| Model | Arch | Quant | VRAM (FP16 / Q8 KV) | Decode (FP16 / Q8 KV) | f16 == q8 Parity |
|---|---|---|---:|---:|---|
| Phi-4-mini-instruct | `phi3` | `Q8_0` | 4.30 / 4.07 GiB | **59.7 / 59.0 tok/s** | 96/96 exact (+ llama.cpp CPU parity) |
| Qwen3-14B | `qwen3` | `Q4_K_M` | 9.01 / 8.72 GiB | **33.7 / 33.4 tok/s** (~304 GB/s) | 96/96 exact |
| DeepSeek-R1-Distill-Qwen-14B | `qwen2` | `Q4_K_M` | 9.13 / 8.77 GiB | **33.6 / 33.4 tok/s** | 96/96 exact |
| Mistral-Small-3.2-24B-Instruct-2506 | `llama` | `UD-Q4_K_XL` (`IQ4_XS`+K) | 14.19 / 13.89 GiB | **19.8 / 19.7 tok/s** (~287 GB/s) | 96/96 exact |

## Quick Start

```bash
# Via b70 CLI (auto-downloads engine-b70-universal-v0.1 with SHA-256 verification)
b70 serve /path/to/Qwen3-14B-Q4_K_M.gguf                    # lossless FP16 KV (default)
b70 serve /path/to/Mistral-Small-3.2-24B.gguf --quality balanced  # Q8_0 KV

# Or build from source (requires Intel oneAPI icpx)
bash scripts/build.sh /tmp/b70_engine
bash scripts/make-release.sh --engine-bin /tmp/b70_engine --tokhelper /path/to/tokhelper
```
