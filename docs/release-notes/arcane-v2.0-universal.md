# Arcane v2.0-universal — release notes

Arcane is the lab's own inference runtime for Intel Xe2 (Arc Pro B70): one
binary (`bin/arcane`) and one shared kernel layer for every supported model
family. `v2.0-universal` covers the major engine, kernel, model, multimodal,
and serving advances since `arcane-v1.6-universal` (`ac6d3d9e0e`), spanning
Waves 16A–19E, packaged from commit `c238febd80` (engine commit `c3c1acac5f`).

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.0-universal` (release commit `c238febd80`, engine `c3c1acac5f`) |
| Asset | `arcane-v2.0-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Size | 58,677,314 bytes (56.0 MiB) |
| SHA-256 | `83f0a8dbdea486e6cac3c42dfe2a4bed864082d41bf82f59f3e9d76056584a6d` |
| `manifest.json` SHA-256 | `665e35bacb1aa34b0883f7d080248d4075ab33a0500b1b0914bf9dd3824ad2dd` |
| `bin/arcane` SHA-256 | `7407d6ea24b3290122b0f34af705400e981dde02faf6aed2d47a9982b6eb28c2` (148,665,792 bytes, 142 MiB) |
| `bin/arcane_tokenizer` SHA-256 | `407a212b550f22302f7e25198b9347a37b1e3d89e703ea39f4d1c6ff3f7c5578` (325,104 bytes) |

The bundle carries its own SYCL / Level Zero / UMF runtime so no Intel oneAPI
install is required on the target Ubuntu 24.04 x86-64 host, and ships
`serve/universal_server.py`, `serve/audio_helper_server.py`,
`serve/tts_helper_server.py`, `serve/examples/tts_browser_demo.html`, and
`share/dsp-vocab-freq.txt`. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi`,
and `bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
sha256sum -c SHA256SUMS.txt   # from the release page
tar xzf arcane-v2.0-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

Or update an existing CLI installation directly:

```bash
b70 pull --engine-only
```

## How to read the numbers

- **Lossless** (`--mode lossless`, the default) keeps a full FP16 KV cache and
  targets bit-exact agreement (0-ULP) with plain decoding at the chosen weight
  precision. Speculative tokens (DFlash-2, MTP, DSpark, PromptLookup) are always
  verified by the target model.
- **Balanced** (`--mode balanced`) is an opt-in lossy mode: Qwen4, Qwen3.8,
  Gemma-4, and Ternary-Bonsai-2.5 use Q8_0 KV; Inkling-2-Mini keeps FP16 KV and
  enables NVFP4 expert DPAS + partial TP sums on 2×/4×; DeepSeek-V4.1-Flash
  keeps FP16 KV while enabling XMX DPAS on `IQ2_XXS`/`IQ1_S`/`Q2_K` routed and
  shared experts.
- **Speed** (`--mode speed`) adds further lossy shortcuts on top (shown for Qwen4
  completeness; never a headline).
- Each release cell averages three fixed prompts (`code`, `math`, `prose`) for
  one user with `gen=256`, `ctx=8192`, `temp=0`, and a fresh process per prompt
  on an idle box (`48–113` input tokens). Both `qwen4-iq3s-1x` (`250` tokens) and
  `qwen4-iq3s-2x` (`239` tokens) ended the `speed` math reply cleanly on EOS
  before 256 tokens.

## Headline results (v2.0 sweep)

The tables below come from the idle-box sweep receipt
[`arcane-v2.0-sweep-receipts.json`](arcane-v2.0-sweep-receipts.json):

- `sweep_id`: `arcane-v16-sweep-20261213T234044` (host `steve-TURIND8-2L2T`,
  `git_rev` `c238febd80`, no GPU holders at start).
- `bin_sha256`: `7407d6ea24b3290122b0f34af705400e981dde02faf6aed2d47a9982b6eb28c2`,
  identical to `bin/arcane` inside the release tarball.
- `prompts_sha256`: `7c24a297650bdd3d22aa4d26bcb705e453e02ea3d9b4548fd6ebbd1847e2117c`.
- **16 runnable lanes, 39 lane-modes, 117 runs**, every run `status: ok`;
  `total_new_gpu_faults`: **0**.

### Qwen4-35B-A3B + DFlash-2 (`--spec 7`)

| Configuration | Lossless prefill | Lossless decode (KV16) | Balanced (KV8) | Speed |
| --- | ---: | ---: | ---: | ---: |
| 1× B70 · XeBit4 (4-bit) | 1,199.9 | **313.1** (207.63–376.38) | 328.6 | 367.8 |
| 2× B70 · XeBit4 (4-bit) | 1,774.8 | **414.0** (255.29–494.66) | 450.3 | 492.1 |
| 4× B70 · XeBit4 (4-bit) | 1,633.9 | **473.1** (293.80–564.49) | 533.0 | 574.0 |
| 1× B70 · UD-Q4_K_XL (GGUF) | 1,165.6 | **250.7** (170.39–292.76) | 277.9 | 301.7 |
| 2× B70 · UD-Q4_K_XL (GGUF) | 1,399.0 | **327.2** (205.31–390.06) | 377.0 | 437.8 |
| 1× B70 · GSQ-RCO-IQ3_S (16.8 GiB) | 856.0 | **217.7** (141.46–263.29) | 331.0 | 343.8 |
| 2× B70 · GSQ-RCO-IQ3_S (16.8 GiB) | 1,292.7 | **289.6** (178.76–362.08) | 373.6 | 398.5 |
| 4× B70 · Full BF16 (unquantized) | — | not measured: skipped (checkpoint not on fast disk) | — | — |

### Flagship multi-model stack

| Configuration | Lossless prefill | Lossless decode (KV16) | Balanced (lossy) |
| --- | ---: | ---: | ---: |
| 1× B70 · Inkling-2-Mini + DFlash-2 | 542.0 | **162.8** (133.36–193.82) | 178.7 |
| 2× B70 · Inkling-2-Mini + DFlash-2 | 624.6 | **213.4** (170.15–254.54) | 237.1 |
| 4× B70 · Inkling-2-Mini + DFlash-2 | 562.9 | **252.7** (195.93–301.66) | 271.6 |
| 1× B70 · Qwen3.8-27B Q4_K_M + MTP (`--spec 3`) | 175.8 | **53.9** (39.97–64.49) | 67.3 |
| 2× B70 · Qwen3.8-27B Q4_K_M + MTP (`--spec 3`) | 203.9 | **85.0** (63.25–101.32) | 100.3 |
| 1× B70 · Gemma-4 26B-A4B (UD-Q8_K_XL) + MTP (`--spec 3`) | 310.1 | **122.4** (94.05–141.33) | 122.1 |
| 2× B70 · Gemma-4 26B-A4B (UD-Q8_K_XL) + MTP (`--spec 3`) | 250.8 | **150.3** (115.24–174.67) | 144.3 |
| 1× B70 · Ternary-Bonsai-2.5-27B (`PTQ1_0`) + MTP (`--spec 3`) | 108.8 | **83.4** (57.34–100.70) | 82.4 |
| 6× B70 · DeepSeek-V4.1-Flash 748B (`UD-IQ2_XXS`) + DSpark (`--spec 5`) | 78.7 | **42.5** (27.08–50.96) | 69.5 |

Values are mean decode and prefill tok/s rounded to 0.1 from
[`arcane-v2.0-sweep-receipts.json`](arcane-v2.0-sweep-receipts.json), with each
lane's per-prompt Lossless range (`prose..math/code`) shown in parentheses.

Charts rendered from this sweep and the companion 128K filled-context /
multimodal suites:

- [Combined v2.0 chart](../assets/arcane-v2.0-b70-qwen4-chart.png)
- [Qwen4-35B-A3B + DFlash-2](../assets/arcane-v2.0-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png)
- [Flagship multi-model stack](../assets/arcane-v2.0-b70-qwen4-chart-flagship-multi-model-stack.png)
- [Filled context 8K → 128K](../assets/arcane-v2.0-b70-long-context-128k-chart.png)
- [Vision and OCR multimodal](../assets/arcane-v2.0-b70-vision-multimodal-chart.png)

## Verification receipts

- **Bundle integrity:** tarball SHA-256
  `83f0a8dbdea486e6cac3c42dfe2a4bed864082d41bf82f59f3e9d76056584a6d`
  (`58,677,314` bytes) and `manifest.json` SHA-256
  `665e35bacb1aa34b0883f7d080248d4075ab33a0500b1b0914bf9dd3824ad2dd`.
- **Zero-oneAPI run:** the extracted bundle ran under `env -u LD_LIBRARY_PATH`
  with only the bundled `$UNP/lib` on Card 5 and decoded `LFM3-1.7B-NVFP4` at
  `88.70 tok/s` with coherent output and `0` GPU faults.
- **Faults:** `TOTAL_NEW_GPU_FAULTS=0` across all `117` sweep runs (`39`
  lane-modes) and release verification smokes.

## Major additions since v1.6 (Waves 16A–19E)

Per-wave lab receipts live in [`notes/2026-12-06-master-tracker-and-north-star.md`](../../notes/2026-12-06-master-tracker-and-north-star.md) and the individual `arcane-v1.*-receipts.json` files under `docs/release-notes/`:

### Engine architecture and model coverage (18 GGUF keys)

- **Top-level `arcane/` modular 7-TU architecture:** organized headers into
  `arcane/include/{runtime,loaders,kernels/*}` and compiled with clean
  per-family translation units (`qwen4_tu`, `inkling2_tu`, `gemma4_tu`,
  `qwen35_tu`, `mla_moe_tu`, `lfm3_dense_tu`, plus host-only
  `b70_engine_main.o`). Added **DeepSeek-V4.1-Flash-1017** (`deepseek41`),
  **GLM-4.7-Flash** / **DeepSeek-Coder-V2-Lite** (`glm4moelite`, `deepseek2`
  with absorbed-latent FlashMLA), and **MiniCPM5** (`minicpm5`).
- **Ternary-Bonsai-2.5-27B (`PTQ1_0` + Prism XMX):** added shared Prism kernels
  and embedded `nextn` MTP support (`83.4 tok/s` Lossless in the `v2.0` sweep;
  `257.4 tok/s` Balanced prefill).
- **Native Windows port & opt-in Xe-LPG dense worker:** added Windows build and
  piped serving support (`universal_server.py`) plus opt-in `Xe-LPG` validation
  on Intel Core Ultra / non-Xe2 Arc hardware (`docs/windows-port-and-validation-plan.md`).

### 6× B70 DeepSeek-V4.1-Flash-1017 (`748B-A16B`, `EP=6`)

- **First 6-card Expert-Parallel runtime in the unified binary:** partitions the
  `153.9 GiB` backbone across 6 B70s with `30/30` direct Level Zero IPC P2P
  edges, streams the `125.9 GiB` `Q5_K` Engram table directly from NVMe, pairs
  with the **DSpark-MXFP4** speculative drafter (`--spec 5`), and unlocks
  Balanced XMX DPAS across `IQ2_XXS` / `IQ1_S` / `Q2_K` routed & shared experts
  (`42.5 tok/s` Lossless / `69.5 tok/s` Balanced in this `v2.0` sweep; newer
  `18H–18M` lab optimizations also recorded in `arcane-v1.8m-deepseek41-ep-direct256-prefill415-hc413-receipts.json`).

### Qwen4-35B-A3B, Inkling-2-Mini & Gemma-4

- **Qwen4:** `DBlaze-FT` (`nxtlvltech/DBlaze-FT-Qwen4-35B-A3B`) drafter
  auto-discovery & preference, optional official `"1207"` `--mtp-weights`,
  128K filled-context verification (`Wave-17E`), `GSQ-RCO-IQ3_S` lossless
  uplift (`197.9 -> 217.7 tok/s` 1×; `279.6 -> 289.6 tok/s` 2×), and multi-card
  XeBit4 speedups (`306.1 -> 313.1` 1×; `395.9 -> 414.0` 2×).
- **Inkling-2-Mini:** `2×` TP2 sweep addition (`213.4` Lossless / `237.1`
  Balanced), `4×` Lossless sweep improvement (`244.2 -> 252.7 tok/s`), direct
  GPU ESIMD P2P transfers, and 128K filled-context receipts (`Wave-17Q`).
- **Gemma-4:** SWA tail-window host cache snapshots (`#256`, `-53.7%` bytes and
  zero self-eviction at 8K–32K), GPU MTP (`26B-A4B`), E4B PLE fusion, and
  Gemma-4 12B vision.

### Multimodal, speech (ASR + local GPU TTS), JSON schema & sessions

- **2× faster 0-ULP ViT (`Wave-16S`):** prepacked XMX DPAS ViT FlashAttention-2
  (`xe2_vit_ops.hpp`) + GPU resize/patchify/normalize (`xe2_vit_preproc.hpp`) +
  multi-frame 3D M-RoPE video (`Wave-16Q`), with auto-attached same-folder
  `mmproj` projectors.
- **Local speech I/O on the main API port:** Whisper ASR (`--audio-helper asr`
  via `POST /v1/audio/transcriptions`) and low-latency local GPU TTS
  (`tts_helper_server.py` / `POST /v1/audio/speech` + streaming raw PCM and
  `serve/examples/tts_browser_demo.html`).
- **Serving & session persistence:** `ARCPCKP2` on-disk checkpoint persistence,
  locked store mutations (`StoreMutationLock` `#424`), LRU `HostPrefixCache`,
  dynamic VMM KV allocation (`#262`), native constrained JSON outputs
  (`json_object` / `json_schema` `strict: true`), Anthropic `/v1/messages`, and
  complete Ollama `/api/generate` + `/api/chat` timing compatibility.
