# Arcane v2.1-universal — release notes

Arcane is the lab's single unified inference runtime for Intel Xe2 (Arc Pro B70): one binary (`bin/arcane`) and one shared kernel layer for all supported model families. `v2.1-universal` packages all `DeepSeek-V4.1-Flash-1214` kernel & parallel NVMe Engram advances plus `#427` / `#437` serving and UX updates accumulated across Waves 19F–21O from commit `79754d2fbb` (Wave-21N).

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.1-universal` (commit `79754d2fbb`) |
| Asset | `arcane-v2.1-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Size | 64,014,236 bytes (61.0 MiB) |
| SHA-256 | `3bf4c07baf10b30ed0c90b2454516db57a15fda74c5c7e892721da2660b38e0e` |
| `manifest.json` SHA-256 | `7b5c33f5433aafafeca9e9d531953581a28d6c514db4f2885007a79f59c74820` |
| `bin/arcane` SHA-256 | `d1a770d30b174eb4030bb7c5e18bf2bef62f7cf3eb20d5eaba1d1395692d7248` (172,098,960 bytes, 164 MiB) |
| `bin/arcane_tokenizer` SHA-256 | `f2810eef67783111cc4e4275f44c5302c0bf8695902e91600109c761c78fcee5` (330,416 bytes) |

The bundle carries its own SYCL / Level Zero / UMF runtime so no Intel oneAPI install is required on Ubuntu 24.04 x86-64 hosts, and ships `serve/universal_server.py`, `serve/audio_helper_server.py`, `serve/tts_helper_server.py`, `serve/examples/tts_browser_demo.html`, `bin/arcane_tokenizer`, and `share/dsp-vocab-freq.txt`. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi`, and `bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
sha256sum -c SHA256SUMS.txt   # from the release page
tar xzf arcane-v2.1-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

Or update an existing CLI installation directly:

```bash
b70 pull --engine-only
```

## DeepSeek-V4.1-Flash-1214 benchmarks (`6×` Arc Pro B70 `EP=6`, `FP16 KV`, `DSpark-BF16` `--spec 5`)

This release focuses on **DeepSeek-V4.1-Flash-1214** (`GSQ-RCO-IQ2_XXS` + `DSpark-BF16`) measured on the exact shipped binary (`d1a770d30b174eb4030bb7c5e18bf2bef62f7cf3eb20d5eaba1d1395692d7248`, `6,658` `.ze_info` kernels with `0` spills, `TOTAL_NEW_GPU_FAULTS=0`). Unchanged 16-lane sweep baselines for Qwen4, Inkling-2, Qwen3.8, Gemma-4, Ternary-Bonsai-2.5, and earlier models remain documented in [`arcane-v2.0-universal.md`](arcane-v2.0-universal.md).

| Configuration | Context | Lossless decode (mean · code / math / prose) | Balanced decode (FP16 KV · code / math / prose) | Balanced prefill (`P2048` / `P8192`) | HostCache `P2048` |
| --- | ---: | --- | --- | --- | --- |
| `GSQ-RCO-IQ2_XXS` (`IQ4_NL` NVMe Engram) + `DSpark` (`k=5`) ([Wave-21N](arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json)) | `16,384` | **57.2 tok/s** (`62.8` / `68.2` / `40.6`; `paris` `75.4`, `100% 0-ULP`) | **99.9 tok/s** (`110.4` / `127.6` / `61.5`; `paris` `120.7`) | **1,375.1** / **1,397.1 tok/s** (`1,489.4` / `5,863.7 ms`) | **2.19 ms** (`711.3×`, `restored=2048`) |
| `GSQ-RCO-IQ2_XXS` + `--ple` **lossless `MXFP8` NVMe Engram** (`188.8 GiB`, GGML `type=43`) + `DSpark` (`k=5`) | `32,768` | **55.0 tok/s** (`57.6` / `67.8` / `39.6`; `paris` `74.9`) | **96.4 tok/s** (`103.8` / `124.0` / `61.4`; `paris` `121.3`) | **1,322.5** / **1,396.2 tok/s** (`1,548.6` / `5,867.4 ms`) | — |

- **Additional `v2.1n` parity/sanity checks (`TOTAL_NEW_GPU_FAULTS=0`):** `--spec 0` plain Lossless `35.24 tok/s` (`sha16=656d6261e889d554`), `--no-p2p` Lossless `53.90 tok/s` (`p2p_edges=0/30`, `656d6261e889d554`), and `O mode 0->1->0` round-trip (`62.78 -> 110.36 -> 61.67 tok/s`, per-mode `#459` `conf_stats_mode` reconciled strictly with `0` allocation warnings).
- **Standalone lossless `MXFP8` Engram sidecar (`--ple`):** verified at `--ctx 32768` both before and after deleting legacy `IQ4_NL` shard `00003-of-00007.gguf` (`+103 GiB` freed; Engram wait totaled `210.723 ms` for module 0 and `0.231 ms` for module 1 across `593` chunks (`14,266` tokens); neither value is a per-chunk mean).

### Standalone MXFP8 Engram and `b70 pull`

The 32K result used native `arcane` with `--ple <path>` pointing to the separate
MXFP8 Engram file, not the catalog’s default Engram shard. The `b70` catalog
still expects the original IQ4_NL shard (`00003-of-00007.gguf`, about 103 GiB).
If you already use the standalone table, use the native runtime with your
existing backbone and `--ple <path>` instead of pulling the model again.
`b70 pull --engine-only` only installs the runtime. Managed CLI support for the
replacement layout is tracked in [#462](https://github.com/steveseguin/b70-optimization-lab/issues/462).

## Highlights since `arcane-v2.0-universal` (Waves 19F–21O)

- **DeepSeek-V4.1-Flash-1214 & `EP=6` XMX/ESIMD acceleration:** 32-worker parallel NVMe Engram reader with cross-chunk lookahead across all 7 Engram formats (`IQ4_NL`, `MXFP8`, `BF16`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`), `TopkDpasScorer`, SLM-tiled `MatmulF32DpasSlmBalancedKernel`, `QM8_BLOCK` MLA prefill, `Q5_K` prefill V6 + dual shared-expert (`gate + up + SwiGLU`) prefill V6, `0-ULP` 1-launch strided `wo_a`, multi-row `Q5_K` & I-quant lossless MoE hits, `EP=6` prefill peer-first + vec4 combine overlap, and mode-specific DSpark confidence cutoffs (`0.50` Lossless / `0.30` Balanced) + `#459` telemetry.
- **Serving discovery & client interruption (`#427` / `#436`):** `GET /health?model=<id>` capability discovery (`client_capabilities.chat`, `text_parts`, `sampling`, `max_concurrent_generations`), live prefill and streaming SSE abort + clean follow-up scheduling, streaming TTS PCM disconnect propagation, and `#437` low-latency live audio session endpoints (`POST /v1/audio/live/sessions`).
- **Multimodal & UX hardening:** Fixed FFmpeg seek-per-frame stdin deadlock in video clip processing (`-nostdin` + `/dev/shm` cleanup) and added `#441` HF-dir tokenizer / `--ple` mismatch diagnostics.

## Clean `b70 pull` verification (`#436`)

Verified in an isolated, empty `B70_HOME` using `b70 pull --engine-only` with zero source-tree binary or server overrides on Intel Arc Pro B70 Card 5 ([Wave-21O receipt](arcane-v2.1o-deepseek41-1214-mxfp8-ple-ctx32k-release-436-receipts.json), `TOTAL_NEW_GPU_FAULTS=0`):

- **Packaged runtime process check:** confirmed `serve/universal_server.py`, `bin/b70_engine`, and `bin/arcane_tokenizer` all executed exclusively from `<B70_HOME>/engines/arcane-v2.1-universal-bmg_g31-ubuntu2404-x86_64/`.
- **Single-slot discovery & interruption (`qwen3.5-4b`, `--slots 1 --ctx 8192 --tts-helper`):**
  - `GET /health` reported `client_capabilities.tts=true`, `tts.formats=["wav", "pcm"]`, and `tts.streaming=true`; `GET /health?model=qwen3.5-4b` reported `chat=true`, `text_parts=true`, `sampling=true`, `vision=true`, and `max_concurrent_generations=1`.
  - Prefill abort (~2,500-token prompt closed early) recovered cleanly (`followup_status=200`, `1,514.77 ms`).
  - Visible SSE stream abort drained cleanly on single slot (`followup_status=200`, `1,569.86 ms`).
  - Streaming PCM `/v1/audio/speech` (`stream=true, response_format="pcm"`) client disconnect closed the upstream helper socket within timeout (`upstream_closed=true`, follow-up chat `200` in `11.68 ms`).
- **Multi-slot scheduled cancellation (`qwen2.5-coder-0.5b-instruct-q4_k_m.gguf`, `--slots 4 --ctx 4096`):**
  - `GET /health?model=...` reported `max_concurrent_generations=4`; aborting stream A mid-delta kept concurrent stream B healthy (`HTTP 200`, `data: [DONE]`) and follow-up generation succeeded in `49.87 ms`.
