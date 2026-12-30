# Wave H — Windows Xe-LPG LFM2-VL-1.6B ViT Acceleration (`32.2 s → 1.02 s`, `31.6×`)

- **Date (UTC):** 2026-12-30
- **Host:** AI-5090 · Intel Core Ultra 7 265K (64 GiB RAM) · Windows 11 Pro 25H2 26200.7840 x64 · Intel Graphics Xe-LPG (`8086:7d67`, 64 CUs, driver `32.0.101.9261`, `pci_bdf=0000:00:02.0`) · Intel oneAPI `icx` (`-DB70_XE_LPG=1 -fsycl -fsycl-targets=spir64 /fp:precise /clang:-ffp-contract=off`)
- **Model:** `LFM2-VL-1.6B-Q8_0.gguf` + `mmproj-LFM2-VL-1.6B-F16.gguf` (`ctx=4096`, `slots=1`, `kv=f16`, `mode=lossless`, greedy `temperature=0`)
- **Scope:** Strictly `#ifdef B70_XE_LPG` in `arcane/src/models/lfm3_vision.hpp` — **zero** DPAS/ESIMD instructions, **zero** change to Xe2 Arc Pro B70 device bitcode, runtime opt-out via `B70_LFM2_VIT_TILED=0` and opt-in per-stage profiler via `B70_LFM2_VIT_PROF=1`.

## 1. Root-Cause Profile & Speedup (`512×288`, `576` patches, `144` output rows, warm)

| Stage | Baseline (`detail::Gemm` + `Attention`) | Wave H (`TiledGemm` 64×64×16 + `TiledAttention` 2Q/SG) | Speedup |
|---|---:|---:|---:|
| `preproc` (GPU resize + patchify + pos) | 0.31 ms | 0.38 ms | 0.8× |
| `patch` GEMM (`576×1152×768`) | 63.52 ms | 1.66 ms | **38.3×** |
| `ln` (`52×` LayerNorm) | 12.20 ms | 11.40 ms | 1.07× |
| `qkv` (`26×3` GEMMs `576×1152×1152`) | 7,590.74 ms | 189.02 ms | **40.2×** |
| `attn` (`26×` ViT bidirectional attention) | 2,524.77 ms | 229.29 ms | **11.0×** |
| `wo` (`26×` GEMM `576×1152×1152`) | 2,541.89 ms | 64.74 ms | **39.3×** |
| `ffn` (`26×2` GEMMs `576×4304×1152` + down) | 19,178.80 ms | 513.80 ms | **37.3×** |
| `mm` (`Unshuffle` + `in_norm` + `mm1` + `mm2`) | 327.17 ms | 10.45 ms | **31.3×** |
| **All 159 GEMMs combined (`461.9 GFLOPs`)** | **29,702.12 ms** | **779.67 ms** (`593 GFLOP/s`) | **38.1×** |
| **Total `Encoder::encode()` (warm)** | **32,239.40 ms** | **1,020.75 ms** | **31.6×** |

### Why Baseline Was Slow & What Changed
1. **Uncoalesced scalar `detail::Gemm` (`92.1%` of encode):** Baseline mapped adjacent sub-group lanes to adjacent rows `r`, causing 16-way strided cache-line fetches on `W[r][k]` and zero data reuse across `M=576` patches. Replaced under `#ifdef B70_XE_LPG` with pure-SIMT `detail::TiledGemm<WT>` (`Props256`, `grf_size<256>`, `sub_group_size<16>`, `BM=64, BN=64, BK=16`, `8×4` register tile, coalesced register loads of `X` broadcast via `sycl::select_from_group`, coalesced `W` loads stored transposed in bank-conflict-free `smW[16][65]` SLM, preserving exact sequential `k=0..cols-1` order).
2. **Spilling scalar `detail::Attention` (`7.8%` of encode):** Baseline allocated a private `float acc[128]` (`privateMemSize=8192`) per work-item with zero `K`/`V` reuse. Replaced under `#ifdef B70_XE_LPG` with Flash-style `detail::TiledAttention<CHUNKS>` (`Props256`, `8` sub-groups × `2` queries/SG = `16` queries/WG sharing `smKt[HD][17]` and `smV[16][sm_hd]`, `Q` in registers via `select_from_group`, `16`-wide parallel `Q·K^T` across keys with 1 max-reduce / 1 SIMD16 `exp2` / 1 sum-reduce per 16 keys).

## 2. Hardware Level Zero Spill & Parity Verification

### Level Zero `zeKernelGetProperties` (Intel Xe-LPG `pci_bdf=0000:00:02.0`)
| Kernel | `spillMemSize` | `privateMemSize` | `maxSubgroupSize` |
|---|---:|---:|---:|
| `TiledGemm<sycl::half>` | **0 B** | **0 B** | 16 |
| `TiledGemm<float>` | **0 B** | **0 B** | 16 |
| `TiledAttention<5>` (`HD <= 80`) | **0 B** | **0 B** | 16 |
| `TiledAttention<8>` (`HD <= 128`) | **0 B** | **0 B** | 16 |
| `ScalarAttention` (baseline reference) | 0 B | 8,192 B | 16 |

### Numerical & End-to-End Greedy Parity
- **FP32 encoder output tensor (`144 × 2048 = 294,912` floats vs scalar baseline):** `max_abs = 7.927e-06`, `rel_l2 = 7.794e-06` (`mean = 0.000417`, `rms = 0.075341`).
- **Studio A/B greedy (`temperature=0`, `512×288` green-banner JPEG fixture, `B70_LFM2_VIT_TILED=0` vs `1`):**
  - Baseline (`TILED=0`): `34,080.8 ms`, `172` prompt tokens, `16` completion tokens, SHA-256 `57f136a350b64767135b2b91b936465a51399c1133f43476df74f6094a08af63` (`"The background is green and the words are \"Arcane Green Banner\"."`).
  - Optimized (`TILED=1`): **`4,083.2 ms`** (**8.35×** cold E2E speedup), `172` prompt tokens, `16` completion tokens, **exact bit-for-bit SHA-256 match** `57f136a350b64767135b2b91b936465a51399c1133f43476df74f6094a08af63`.

## 3. Live Arcane Desktop Daily-Driver Local Vision + Fleet E2E (Before vs After)

Stack: real `ArcaneDesktop` (`ArcaneServer` + `ChatWindow.VoiceTurn` + `ScreenVision` + `FleetBridge` @ `arcane-desktop` `841b1e1`) → real local Studio (`universal_server.py` + rebuilt Xe-LPG `arcane.exe` + `LFM2-VL-1.6B-Q8_0` + `mmproj-F16`, zero cloud APIs):

| Live Desktop E2E Step | Wave G (Baseline Xe-LPG) | Wave H (Accelerated Xe-LPG) | Speedup |
|---|---:|---:|---:|
| Cold Studio ready (`LFM2-VL-1.6B` + mmproj) | 2,062 ms | 2,062 ms | — |
| Turn 1: Live `1600×900` Win32 screen capture → `"What is on my screen?"` | 34,889 ms | **4,289 ms** | **8.13×** |
| Turn 2: Live `512×288` Win32 window capture → `"Look at this window..."` | 34,822 ms | **3,567 ms** | **9.76×** |
| Turn 3: Live `ag_ai5090_main` `ninja-p2p` Fleet Status + Read-Only Inbox | PASS | **PASS** | — |
| Cleanup (`arcane-img-*` leaks / orphan processes) | 0 / 0 | **0 / 0** | — |

Both live vision turns produced identical verbatim descriptions (`"A live capture of the current screen showing a text editor with a white window overlay."` and `"The background is white, and the words shown are \"Arcane Local Vision Fixture.\""`) under the `<5 s` interactive target.
