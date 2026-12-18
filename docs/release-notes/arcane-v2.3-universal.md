# Arcane v2.3-universal — release notes

Arcane is the lab's single unified inference runtime for Intel Xe2 (Arc Pro B70): one binary (`bin/arcane`) and one shared kernel layer for all supported model families. `v2.3-universal` packages all DeepSeek-V4.1-Flash-1214 `1..8`-GPU EP + 3-tier offload, `DDTree`, fast ESIMD `MXFP4` DPAS MoE, `UD-Q3_K_XL`, 21-format universal quant compatibility, `--lookup 1..5`, and `#467`/`#490`/`#512`–`#518` serving and CI hardening accumulated across Waves 21O–23B from tagged commit `847e6960d8`.

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.3-universal` (commit `847e6960d8`) |
| Asset | `arcane-v2.3-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Size | 70,713,884 bytes (67.4 MiB) |
| SHA-256 | `0aaca0430a22f5570142ac0f191c47f72e5acb0b5cbb43eb069cf890c54ccc70` |
| `manifest.json` SHA-256 | `60db1878ae2e2d0b3650d47568228c5edee926f59af0b8a38719a8f6a7799c87` |
| `bin/arcane` SHA-256 | `ac2397ce0ffb12b6dab2bfb5145578565ee76ae016fd64b7848c2452e49dddb6` (196,789,640 bytes, 188 MiB) |
| `bin/arcane_tokenizer` SHA-256 | `f2c3900293bb70d9f64fdbf1ff4a4b95fa84b122cf30394c3c7e3cf4caf7185c` (334,568 bytes) |

The bundle carries its own SYCL / Level Zero / UMF runtime so no Intel oneAPI install is required on Ubuntu 24.04 x86-64 hosts, and ships `serve/universal_server.py`, `serve/audio_helper_server.py`, `serve/tts_helper_server.py`, `serve/examples/tts_browser_demo.html`, `bin/arcane_tokenizer`, and `share/dsp-vocab-freq.txt`. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi`, and `bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
sha256sum -c SHA256SUMS.txt   # from the release page
tar xzf arcane-v2.3-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

Or update an existing CLI installation (`b70 pull --engine-only` and `b70 update` install the release pinned by the running CLI without updating `b70` itself). From a current checkout containing the v2.3 catalog, refresh the CLI first (skip if already current), then install the engine — this does not pull models:

```bash
bash scripts/install-b70.sh
b70 pull --engine-only
```

Without a checkout, follow the [CLI installation guide](../../cli/README.md#install) or unpack the release archive directly above.

## DeepSeek-V4.1-Flash-1214 benchmarks (`1×`–`6×` & asymmetric Arc Pro B70, `FP16 KV`, `DSpark --spec 5`)

Measured on the exact `bin/arcane` (`ac2397ce0ffb12b6dab2bfb5145578565ee76ae016fd64b7848c2452e49dddb6`) / Wave-22M–23A runtime family (`TOTAL_NEW_GPU_FAULTS=0`; `0` `.ze_info` spills across `4,379` compiled kernels). Unchanged earlier 16-lane sweep baselines for Qwen4, Inkling-2, Qwen3.8, Gemma-4, and Ternary-Bonsai-2.5 remain documented in [`arcane-v2.0-universal.md`](arcane-v2.0-universal.md).

### Headline `6× B70 EP=6` & `UD-Q3_K_XL` runs

| Configuration | Context | Lossless decode (mean · code / math / prose) | Balanced decode (FP16 KV · code / math / prose) | Prefill & HostCache |
| --- | ---: | --- | --- | --- |
| `Unsloth UD-IQ2_XXS` + `--ple` `MXFP8` + `dspark-Q8_0` (`k=5`, `DDTree`, [Wave-22M](arcane-v2.2m-deepseek41-1214-r4-lean-dec-bal-nogo-282-receipts.json)) | `32,768` | **62.88 tok/s** (`76.21` / `70.06` / `42.36`; `paris64` `78.99`, `0-ULP`) | **97.58 tok/s** (`124.38` / `110.42` / `57.95`) | Lossless `P4096` **320.53 tok/s**; Balanced `P8192` **1,658.91 tok/s** |
| `Unsloth UD-Q3_K_XL` (`262.92 GiB`, decode-warm `.xeh`) + `--ple` `MXFP8` + `dspark-Q8_0` ([Wave-23A](arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json)) | `8,192` | **36.62 tok/s** (`50.28` / `34.55` / `25.03`; restored `51.40`, `0-ULP`) | **36.28 tok/s** (`62.46` / `30.62` / `15.76`) | `P512` `43.49` Lossless / `49.85 tok/s` Balanced |
| `Unsloth UD-Q3_K_XL` (1,587-tok combined-warm `.xeh`, `0.5%–0.9%` misses, [Wave-23A](arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json)) | `8,192` | **16.55 tok/s** (`17.66` / `17.30` / `14.70`; restored `24.60`, `0-ULP`) | **21.28 tok/s** (`31.80` / `19.54` / `12.51`) | **`P512` `76.58` Lossless / `124.61 tok/s` Balanced** |
| `GSQ-RCO-IQ2_XXS` (`IQ4_NL` Engram) + `DSpark-BF16` (`k=5`, historical `v2.1` [Wave-21N](arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json)) | `16,384` | **57.2 tok/s** (`62.8` / `68.2` / `40.6`, `0-ULP`) | **99.9 tok/s** (`110.4` / `127.6` / `61.5`) | Balanced `1,375.1` (`P2048`) / `1,397.1` (`P8192`); `HostCache` `2.19 ms` |

### `1..6×` & Asymmetric 3-Tier Offload (`8K`, `gen=64`, `--embed-host --moe-host-gb auto`, warm `.xeh`)

| Topology | Checkpoint | Lossless decode (`0-ULP`) | Balanced decode (`FP16 KV`) | `P512` Prefill (Lossless / Balanced) | Receipt |
| --- | --- | ---: | ---: | ---: | --- |
| `6× B70` (non-regression) | `UD-IQ2_XXS` + `MXFP8` | **67.76 tok/s** (`85.0` code) | **107.46 tok/s** (`153.53` code) | `282.13` / `1,115.54 tok/s` | [Wave-22V](arcane-v2.2v-deepseek41-offload-velocity-receipts.json) |
| `5× B70` | `UD-IQ2_XXS` + `MXFP8` | **59.03 tok/s** (`71.05` code) | **83.19 tok/s** (`120.72` code) | `210.31` / `652.90 tok/s` | [Wave-22W](arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) |
| `4× B70` | `UD-IQ2_XXS` + `MXFP8` | **54.15 tok/s** (`67.86` code) | **66.42 tok/s** (`95.18` code) | `203.33` / `533.01 tok/s` | [Wave-22V](arcane-v2.2v-deepseek41-offload-velocity-receipts.json) |
| `4× B70` (`122.34 GiB` VRAM) | `UD-Q3_K_XL` + `MXFP8` | **6.95 tok/s** (`7.77` code) | **6.91 tok/s** (`7.87` code) | `43.15` / `49.18 tok/s` | [Wave-23A](arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json) |
| `3× B70` | `UD-IQ2_XXS` + `MXFP8` | **21.94 tok/s** (`23.34` code) | **23.83 tok/s** (`25.98` code) | `119.71` / `146.36 tok/s` | [Wave-22W](arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) |
| `Asymmetric 12/16/24/32 GiB` | `UD-IQ2_XXS` + `MXFP8` | **14.53 tok/s** (`15.07` code) | **14.88 tok/s** (`15.72` code) | `88.63` / `100.34 tok/s` | [Wave-22W](arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) |
| `2× B70` (`gen=32`) | `UD-IQ2_XXS` + `MXFP8` | **9.25 tok/s** (`7.84` code) | **9.36 tok/s** (`8.10` code) | `64.58` / `70.51 tok/s` | [Wave-22V](arcane-v2.2v-deepseek41-offload-velocity-receipts.json) |
| `1× B70` (`gen=16`) | `UD-IQ2_XXS` + `MXFP8` | **3.91 tok/s** (`code`, `72.4%` VRAM hits) | — | `42.57` / — `tok/s` | [Wave-22W](arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) |

## Highlights since previous `arcane-v2.1-universal` (Waves 21O–23B)

- **DeepSeek-V4.1-Flash-1214 `1..8`-GPU EP + 3-Tier Offload (`Waves 22T–23A`):** Uniform and asymmetric multi-card placement (`Dsv41PlacementPlan`, `Dsv41EpComm`), exclusive 3-tier VRAM / `<= 2 GiB` host-RAM (`--moe-host-gb`) / `O_DIRECT` NVMe (`--xeh` decayed-LFU profile, `--prefill-borrow`) pool, `--embed-host`, fast ESIMD `MXFP4` DPAS MoE (`1.52x`/`7.88x`/`6.24x` on `M=6/64/256`), `DDTree` target verification, Causal-Cone upper-layer pruning, `--lookup 1..5`, and verified `Unsloth UD-Q3_K_XL` (`262.92 GiB`) `6×`/`4×` execution.
- **Universal 21-Format Quant & Catalog Expansion (`Wave-22Y`):** Bit-exact `dequant_row`, 21-format `EmbedLookupKernel`, `GGML_MXFP4`/`GGML_Q5_0` GEMM & MoE fallbacks (plus `B70_XE_LPG` fallbacks), widened model graphs, offline `llama.cpp b12588` SHA-256 IQ lookup-table CI gate (`#517`), and expanded `b70` catalog entries across DeepSeek-V4.1, Qwen4 (`DBlaze-FT` / `RadixArk`), Gemma-4 E4B, Ternary-Bonsai-2.5-27B, MiniCPM5-2B, LFM2.5/3, and Qwen3.8-27B.
- **LFM3, Qwen4, Gemma-4 & Inkling-2 Wins (`Waves 22O–22R`):** LFM3 512-row SWA KV ring, fused register Q+K RoPE, NVFP4 scale folding, and opt-in VMM skip-clear; Qwen4 `262K/1M` wide `slot_ctx` lift & metadata-only MTP dispatch preflight; Gemma-4 opt-in mirrored SWA KV ring; Inkling-2 snapshot pre-reservation; plus `#512`–`#518` serving/CLI/CI fixes.

## Clean `b70 pull --engine-only` & `#490` verification (`Wave-23B`)

Verified in an isolated, empty `B70_HOME` using `b70 pull --engine-only` against the published GitHub Release archive with zero source-tree binary or server overrides ([Wave-23B receipt](arcane-v2.3b-arcane-v23-universal-release-490-517-518-receipts.json), `TOTAL_NEW_GPU_FAULTS=0`):

- **Packaged runtime & installed-bytes verification (`#490`):**
  - `b70 pull --engine-only` fetched `arcane-v2.3-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` in `5.46 s` and verified `SHA-256` (`0aaca0430a22f5570142ac0f191c47f72e5acb0b5cbb43eb069cf890c54ccc70`); installed `serve/universal_server.py` (`4583b8f65d9b510412b9fa2b17cadbbd8ab9b7ee1e417febeedb51ff93b5d0f3`), `bin/arcane` (`ac2397ce0ffb12b6dab2bfb5145578565ee76ae016fd64b7848c2452e49dddb6`), and `bin/arcane_tokenizer` (`f2c3900293bb70d9f64fdbf1ff4a4b95fa84b122cf30394c3c7e3cf4caf7185c`) match repository bytes bit-for-bit.
  - Confirmed `serve/universal_server.py --help` exposes `--exit-on-replica-exhaustion` and `--drain-timeout` (`B70_SERVER_EXIT_ON_REPLICA_EXHAUSTION=1`, `B70_SERVER_DRAIN_TIMEOUT`). Confirmed independently via `b70 serve --help` that `--exit-on-replica-exhaustion` is a standalone `universal_server.py` CLI flag / env var rather than a `b70 serve` CLI option.
  - Ran `ReplicaSupervisorExitTest` directly against the **installed** `serve/universal_server.py`: all `6/6` supervisor lifecycle subtests (`terminal exit -> 1`, `all broken -> 1`, `SIGTERM during retirement -> 0`, `one usable -> 0`, `temporarily not ready -> 0`, `default behavior -> 0`) and drain-timeout precedence/validation tests passed (`2/2 OK`). Note: this establishes bounded **supervisor** exit/restart behavior for standalone mode rather than fixing any underlying worker-drain fault in place.
- **Card-5 zero-oneAPI packaged live smoke (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `--slots 1 --ctx 4096 --mode lossless --kv f16 --exit-on-replica-exhaustion`):**
  - Verified `/proc/<pid>/cmdline` and `/proc/<pid>/exe` resolved exclusively inside `<B70_HOME>/engines/arcane-v2.3-universal-bmg_g31-ubuntu2404-x86_64/bin/arcane`, ready in `33.53 s` (`status="ready"`), `POST /v1/chat/completions` returned `HTTP 200` (`324.63 ms`), clean `SIGTERM` shutdown exited `0`, and `TOTAL_NEW_GPU_FAULTS=0`.
