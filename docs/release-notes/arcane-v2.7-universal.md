# Arcane v2.7-universal — release notes

`models: opus=W61 kimi=W61 astra=W61 carbon=W61`

Arcane is the lab's unified zero-oneAPI inference runtime for Intel Xe2 (Arc Pro B70). **`v2.7-universal`** delivers **Stage 4 Native Video** — shipping standalone C++/SYCL/Level Zero **`bin/arcane_ltx25`** (`59/59` kernels, `0/0/0` spills) and **`bin/arcane_minimax_h3`** (`49/49` kernels, `0/0/0` spills) alongside the unified **`bin/arcane`** LLM engine (`65` images, `6,218` kernels) in one self-contained Linux x86-64 bundle.

## Highlights

### 1. Native LTX 2.5 Audio-Video (`bin/arcane_ltx25`, `4×` / `6×` B70)
- **Sub-5s generation (`4.95 s` on `4× B70`, `145` frames `256×256` @ `24 fps` + `48 kHz` stereo AAC)** — beats ComfyUI `4× B70` (`5.2415 s`) by **`1.059×`** (Wave-58C default `5.13 s` `4×` / `5.15 s` `6×`; Wave-61 `4,948.66 ms` `4×` with exact SHA-256 parity and `audio_overlapped=true`, `0` new GPU faults).
- **Zero-SLM XMX NA3D Stage-5 Video VAE (`16.45×`)**, concurrent audio decode overlap (`0.19 ms` tail wait), `332 MiB` peak host RSS, and shape-specific 4-card VRAM admission.
- Exposed via **`b70 video --model ltx-2.5`** and **`POST /v1/videos/generations`**.

### 2. Native MiniMax-H3 Audio-Video (`bin/arcane_minimax_h3`, `2×` / `4×` / `6×` B70)
- **Card-4 DiT Block-0 (`M=19,348`):** **`559.92 → 312.05 ms` (`1.794×`)** using `256-GRF` OpenCL C FA2 (`HD=128`, `77.75 TF/s`) + `0-ULP` `wg=1×8 swz=0` BF16 XMX GEMMs (`L0_GEMM_only rel_l2=0`, `hash_eq=1`).
- **Strict-FP32 Video VAE (`12×64` ESIMD SGEMM + `8×16` FA2 `HD=64`):** **`2,446.1 → 673.7 ms/tile` (`3.63×`)**, **`37.89–38.27 s`** on `2× B70` (beating legacy persistent `2×` `41.1 s`).
- **`6× B70` full `50`-NFE `--duet` (`960×544×124f` + `32 kHz` stereo AAC, 3 concurrent 2-card pairs):** **`312.70 s/clip`** (`total=938.1 s`, `VmHWM=2,226 MiB`, `99.658%` VRAM freed, `0` new GPU faults; vs legacy `2×` staggered duet `396.625 s/clip`, noting 6 cards vs 2 cards — intra-pair ping-pong overlap is future `~135–155 s/clip` headroom).
- **`2× B70` `--steps 2` E2E repeat parity:** **`5/5` exact SHA-256** (`video_latents`, `audio_latents`, `rgb24`, `wav`, `mp4`).
- Exposed via **`b70 video --model minimax-h3`** and **`POST /v1/videos/generations`**.

### 3. Cumulative Safety Audit & Release Hardening (Wave-61)
- Closed all **18 Codex Astra 6.3 `xhigh` cumulative findings** (`4 P0 / 9 P1 / 5 P2`) + all **4 Carbon Pro verification residuals**, including:
  - Fixed default MiniMax-H3 L0 FA2 softmax scale (`0.12741917748006897f → 0.12751743082459868f` = exact `log2(e)/sqrt(128)`), cutting `rel_l2` vs ESIMD by **34.4%** (`1.178e-3 → 7.730e-4`).
  - `ScopedHostStage` quarantine across MiniMax-H3 TE/Video/Audio VAEs and LTX loader/DiT/model/text encoder.
  - Explicit `Ltx25PipelineModel` `head.l0_gemm` drains, lifetime teardown-failure tracking, per-upload latch checks, and cooperative peer cancellation in `arcane_minimax_h3`.
  - HTTP timeout `SIGTERM → 10s grace → SIGKILL` (including `BaseException` escalation), receipt-strict `media_files`, bundled `../lib` `LD_LIBRARY_PATH` + `-Wl,-rpath,$ORIGIN/../lib`, pre-TE video VAE shard checks + catalog shards, and native HTTP `400` validation.
  - Build source-hash provenance stamps (`.src_sha256`), GPU offload target verification on all 3 binaries, and live execution of `smoke-test.sh` inside `make-release.sh`.
- Pruned **14,014** unreferenced legacy `experiments/ltx25-b70/` dumps (`597M → 87M`, `0` broken links across `8,318` tracked documents).

> **Note:** The Wave-60B `6× B70` `50`-NFE receipt (`312.70 s/clip`) ran prior to the Wave-61 FA2 softmax scale fix (`0.127419 → 0.127517`). The fixed binary (`b8e0f0d42d46…`) was re-verified on Card-4 Block-0 (`rel_l2=7.730e-4`, `312.05 ms`) and `2× B70` `--steps 1` full E2E (`73.40 s`, `vvae=37.89 s`, `NEW_FAULTS=0`).

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.7-universal` (packaged from commit `3d21443bb1`) |
| Asset | [`arcane-v2.7-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.7-universal/arcane-v2.7-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `93,549,117` bytes (`90 MiB`) |
| SHA-256 | `c22044aeffe77c3d5530e26be6dd6cc9207c154cfde37a0f0f48f2b40ebe56e5` |
| `manifest.json` SHA-256 | `7bf6292caca8e8dd3103ccb34182d185e6e651e4fdfb2518e4c560e9e2dc2549` (`4,078` bytes) |
| `bin/arcane` SHA-256 | `2102c837863c6313097ebf7068508c5d4c9379a779c621fc96bcd1b25e2c59bb` (`284,811,176` bytes, `65` images / `6,218` kernels) |
| `bin/arcane_ltx25` SHA-256 | `322a56b674184a83169c0b39c1082dceb58f304fa73c25cd1788ad0dbd553556` (`2,793,640` bytes, `59/59` `0/0/0`) |
| `bin/arcane_minimax_h3` SHA-256 | `b8e0f0d42d46a4d40b31aee407da143f9610a288161f20efe4844ea1e545787f` (`2,530,920` bytes, `49/49` `0/0/0`) |
| `bin/arcane_tokenizer` SHA-256 | `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24` (`353,376` bytes) |
| `serve/universal_server.py` SHA-256 | `a895708f062db623c9cf74ddf3b50c72394dd30c19b90f7775fd2977f80c2391` (`573,160` bytes) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.7-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.7-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.7-universal/manifest.json) |
| Machine-readable receipts | [`arcane-v2.7-universal-release-receipts.json`](arcane-v2.7-universal-release-receipts.json) |

## Verification

- `sha256sum -c SHA256SUMS.txt` — OK (tarball + `manifest.json` + unpacked bundle).
- `bash scripts/smoke-test.sh` — `Arcane smoke-test PASSED cleanly!` (zero-oneAPI `ldd -r` + `env -i --help` on `bin/arcane`, `bin/b70_engine`, `bin/arcane_ltx25`, `bin/arcane_minimax_h3`, and `serve/universal_server.py`).
- `Zero-oneAPI Arcane verification PASSED cleanly!` (GPU offload target `bmg_g31` + `.src_sha256` stamps verified on all video binaries).
- `arcane_kernel_gate.py env-check --strict-allowlist` — `ok=true` (`88` scanned, `0` violations, `0` stale).
- `unittest` (`test_ltx25_cli_http.py`, `test_minimax_h3_cli_http.py`, `cli/test_b70.py`) — `194` tests OK (`skipped=10`).
