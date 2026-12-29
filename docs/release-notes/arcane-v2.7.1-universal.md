# Arcane v2.7.1-universal — release notes

`models: opus=W63 kimi=W63 astra=W63 carbon=W63`

Arcane is the lab's unified zero-oneAPI inference runtime for Intel Xe2 (Arc Pro B70). **`v2.7.1-universal`** fixes the **`#731` source-tag provenance mismatch** (the immutable `arcane-v2.7-universal` tag is left untouched; this release's annotated tag dereferences directly to the exact packaged commit `f44724360ae55f7fbbd565ce3892edc188f95678`) and bundles **Wave-62's `1.83×` MiniMax-H3 intra-pair ping-pong duet**, **Wave-63's opt-in `--vae-bf16` Video VAE (`2.55×` `2×` / `2.15×` `6×`, `66.14 dB` PSNR)**, and **Wave-63's `#700` Qwen4 `DBlaze-V4` opt-in catalog entry**.

## Highlights

### 1. Authoritative Source Tag Provenance (Fixes `#731`)
- Annotated tag **`arcane-v2.7.1-universal`** resolves directly to **`f44724360ae55f7fbbd565ce3892edc188f95678`** (`refs/tags/arcane-v2.7.1-universal^{commit} == manifest.json:git_commit`), enforced automatically by `ARCANE_CHECK_TAG` in `arcane/scripts/make-release.sh`.
- Both native video source trees (`arcane/tools/arcane_ltx25.cpp` and `arcane/tools/arcane_minimax_h3.cpp`) are present on the exact release tag ref and match the packaged binaries via `.src_sha256`.
- Existing published release **`arcane-v2.7-universal`** is preserved untouched.

### 2. MiniMax-H3 Wave-62 Ping-Pong Duet (`1.830×` vs W60B / `2.321×` vs Legacy)
- True 2-clip intra-pair staggered Stage-0/Stage-1 ping-pong (`MiniMaxH3DitPipeline::denoise_pair`) in **`bin/arcane_minimax_h3 --duet`**, with zero new DiT VRAM, zero new GPU kernels, and 100% bit-exact SHA-256 parity vs sequential `denoise()`.
- **`6× B70` full `50`-NFE (`960×544×124f`, real TE + 50B DiT + strict FP32 VAEs + `32 kHz` stereo AAC):** **`170.872 s/clip`** (`total=1,025.23 s`, `pairs=3`, `VmHWM=2,399.9 MiB`, `99.658%` freed, `0` new GPU faults) — **`1.830×`** vs Wave-60B (`312.699 s/clip`) and **`2.321×`** vs legacy PyTorch/ComfyUI (`396.625 s/clip`).
- **`2× B70` `--steps 2` heterogeneous overlap:** `dit_ms` **`64,002.49 → 41,549.18 ms` (`1.5404×`, `96.3%` of ideal `8/5`)**, bit-exact SHA-256 parity on both clips.

### 3. MiniMax-H3 Wave-63 Opt-In `--vae-bf16` (Strict FP32 Remains Default)
- Opt-in **`--vae-bf16`** uses mixed optimal XMX layouts (`ff0` `RowMajor`, `Q/K/V/O` + `ff2` `Vnni16`; norms/RoPE/FA/GLU/LayerScale/conv/stitching remain FP32; zero `getenv()`). Default stays strict FP32, bit-for-bit unchanged.
- **Weights:** **`9.028 → 4.527 GiB` (`-49.9%`)**.
- **`2× B70` (`960×544×124f`, `--steps 2`):** `vvae` **`38,288.3 → 15,026.7 ms` (`2.548×`)**, `total` **`89,994.8 → 67,609.7 ms` (`1.331×`)**, **`PSNR = 66.14 dB`**, **`SSIM = 0.999778`**, `rel_l2 = 6.402e-4`, `mean |ΔRGB| = 0.016`, `max = 2/255`, exact DiT latents & WAV parity.
- **`6× B70` `--duet --vae-bf16 --steps 2`:** `vvae` **`47.58 s` (`7.93 s/clip`, `2.15×` vs W62 FP32 `17.07 s/clip`)**, `pairs=3`, `0` new GPU faults.
- **`bin/arcane_minimax_h3`:** **`56/56`** kernels, **`0/0/0`** spills/priv/tb, real-binary **`--strict-g2` PASS** (`#707`).

### 4. Native LTX 2.5 Audio-Video, HTTP Contracts & `#700` `DBlaze-V4`
- **`bin/arcane_ltx25`** (`59/59` `0/0/0`, `4.95 s` on `4× B70`, `1.059×` vs ComfyUI `4×`) unchanged from Wave-61; HTTP/CLI validation hardened in Wave-62 (`#726`, `#728`, `#730`).
- **Qwen4 `DBlaze-V4` (`#700`):** qualified across `1× XeBit4`, `1× UD-Q4_K_XL`, and `4× XeBit4` (`100%` greedy & seeded-sampling parity, `0` new GPU faults). Added as explicit opt-in **`dblaze-v4`** in `cli/b70_cli/catalog.py` while keeping **`DBlaze-FT`** as default.
- **`bin/arcane` provenance note:** `bin/arcane` (`b70_engine`, SHA-256 `2102c837…`) is unchanged from the Wave-61 `3d21443bb1` build; the git source tree at `f44724360ae55f7fbbd565ce3892edc188f95678` also contains `steve-b70s`'s single-card `muse(wave-2aq)` and `Wave-2AR` commits (not rebuilt into this release's `bin/arcane`).

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.7.1-universal` (annotated tag -> exact commit `f44724360ae55f7fbbd565ce3892edc188f95678`) |
| Asset | [`arcane-v2.7.1-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.7.1-universal/arcane-v2.7.1-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `93,616,463` bytes (`90 MiB`) |
| SHA-256 | `ceeb821949b75300dcfeba565f060bf3a6ff2848965b6907bde7592c37c567bd` |
| `manifest.json` SHA-256 | `374ac149c987ac234741376375a9ee7160601028810e25863f717ed71b3bafc4` (`4,082` bytes) |
| `bin/arcane` SHA-256 | `2102c837863c6313097ebf7068508c5d4c9379a779c621fc96bcd1b25e2c59bb` (`284,811,176` bytes, Wave-61 `3d21443bb1` build) |
| `bin/arcane_ltx25` SHA-256 | `322a56b674184a83169c0b39c1082dceb58f304fa73c25cd1788ad0dbd553556` (`2,793,640` bytes, `59/59` `0/0/0`) |
| `bin/arcane_minimax_h3` SHA-256 | `2e04ac0172298db8ae632f99a5b6f1e166d545bb50ba01fa64d52c1d5215e565` (`2,915,128` bytes, `56/56` `0/0/0`) |
| `bin/arcane_tokenizer` SHA-256 | `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24` (`353,376` bytes) |
| `serve/universal_server.py` SHA-256 | `9fbff64048534f65ad35fbad9f24c5236bc1119a9ef28fe9056cb1dc6e3fd212` (`577,246` bytes) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.7.1-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.7.1-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.7.1-universal/manifest.json) |
| Machine-readable receipts | [`arcane-v2.7.1-universal-release-receipts.json`](arcane-v2.7.1-universal-release-receipts.json) |

## Verification

- `ARCANE_CHECK_TAG=arcane-v2.7.1-universal` — `refs/tags/arcane-v2.7.1-universal^{commit} == f44724360ae55f7fbbd565ce3892edc188f95678`.
- `sha256sum -c SHA256SUMS.txt` — OK.
- `bash scripts/smoke-test.sh` — `Arcane smoke-test PASSED cleanly! Zero-oneAPI Arcane verification PASSED cleanly!`
- `arcane_zeinfo.py --strict-g2` on `bin/arcane_minimax_h3` — `"status": "pass"` (`56/56`, `0/0/0`).
- `arcane_kernel_gate.py env-check --strict-allowlist` — `ok=true` (`88` scanned, `0` violations, `0` stale).
- `test_minimax_h3_vae_cpu` ASan/UBSan — `12,195` checks PASS; `test_minimax_h3_cli_http` + `test_ltx25_cli_http` — `54/54 OK`; `test_universal_server.py` — `204/204 OK`; `cli.test_b70` — PASS.
