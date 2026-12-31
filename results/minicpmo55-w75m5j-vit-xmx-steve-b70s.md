# MiniCPM-o 5.5 Wave 4 (`b70-w75m5j-vit-xmx-fusion`, v2) — ViT XMX Fusion & Prepacked QKV (`steve-b70s`)

- **Engine:** Arcane
- **Host:** `steve-b70s` (1× Intel Arc Pro B70 / BMG-G31, card 0, `0000:43:00.0`, 117 GiB RAM, `icpx 2026.3`, `ocloc 26.44.40734.11`)
- **models:** `opus=claude-opus-5-6(high,vit-xmx-impl) kimi=k3.2-flash(high,gpu-test) astra=gpt-6.3-astra(high,ro-audit-v1+v2) carbon=gemini-4-pro(ro-audit-v1+v2)`
- **playbook:** `no-change(uses established BMG-G31 GRF-128, HW 2D VNNI transpose, and PF_DIST=2 patterns; documents BMG-G31 constant-fill compression pitfall)`
- **Baseline binary SHA-256 (Wave 3):** `c369988837cc5d2f1b23719e3b60f3b89595511944e0fd865dc462d9646db5a5`
- **New dual-installed binary SHA-256 (v2):** `b42ffcb5395c28d977f142808817c93809950259bf5b3d7006b2a894b2441030` (`arcane/build/b70_engine` and user local bin)
- **Model files (SHA-256):**
  - `MiniCPM-o-5_5-Q4_K_M.gguf`: `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`
  - `MiniCPM-o-5_5-vision-F16.gguf`: `f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b`
- **JSON receipt:** [`minicpmo55-w75m5j-vit-xmx-steve-b70s.json`](minicpmo55-w75m5j-vit-xmx-steve-b70s.json)

## Summary

Wave 4 appends zero-spill Xe2 XMX kernels to [`arcane/include/kernels/dpas/xe2_vit_ops.hpp`](../arcane/include/kernels/dpas/xe2_vit_ops.hpp) (pure insertion hunk, `0` removed lines — legacy `Gemm`, `Gelu`, `matmul`, `attention`, `FullAttention`, `PackQkvAttnKernel`, `FullAttentionPrepacked`, and `launch_attention` are 100% untouched) and routes [`arcane/src/models/minicpmo_vision.hpp`](../arcane/src/models/minicpmo_vision.hpp) by quality mode with **`+0 B` permanent VRAM (`1159.76 MiB`)**:

- **Balanced:** `matmul_prepacked_qkv<72>` (`MT=4, NT=2`, `InF16=true`, `TwoPass=false`) + `launch_attention_prepacked_batched<72>` (`OutF16=true`) + `b.o` `InF16=true`, plus `LayerNormF16Kernel` / non-overlapping `norm_f16` (full byte-range check) and `mlp()` reusing free `d_qkv` for norm output. Eliminates **243** QKV-pack launches on `1080p` (`9` chunks incl. overview × `27` blocks).
- **Lossless (v2 Astra P1 fix):** Routed back to the untouched legacy `::b70::vit_xe2::matmul<hf>(..., nullptr, ..., /*fast_fp16=*/false)` + `launch_attention<72>` for **5/5 bit-exact Lossless ABBA**, **exact Gate 4 Duplex Lossless (`exact_vs_base=true`)**, and zero seq-reuse / batch regression. (`GemmRaw2P` / `matmul_raw_2p` with `VIT_LO_SCALE=2048.0f` remain unit-tested in `xe2_vit_ops.hpp`.)

v2 also folds all clean audit P2s: `min_stride` guard in both batched launchers (`launch_attention_prepacked_batched` & `matmul_prepacked_qkv`) + `int64_t rows64` overflow guard in `matmul_prepacked_qkv`, `raw_2p_prefetches(N, K)` (`N<=4304 && K<=4608`), `gelu_tanh_clamp88` zeroing `x < -12.0f`, accurate clamping/subnormal comments, `norm_f16` byte-range overlap check, padded-tile allocation & unused `w_vnni` param removal in raw GEMM helpers of `test_minicpmo_vit_w75m5j_gpu.cpp`, and corrected `0.528 ms/block` comment. *(Baseline `test_batch_base` columns were captured in-session before v2 rebuild; `80.94`/`22.8` also appear in Wave 3 receipts.)*

## `.ze_info` Spill & Resource Diff

| Artifact | Images | Kernels | Spills | Private | Thread Buffer | Delta |
|---|---:|---:|---:|---:|---:|---|
| Baseline `b70_engine` (`c3699888…`) | 74 | 6526 | 19 | 17 | 42 | — |
| Wave 4 v2 `b70_engine` (`b42ffcb5…`) | 74 | **6574** | **19** | **17** | **42** | `+48` kernels, **`new_or_changed=[]`**, `spill_added=[]`, `spill_removed=[]`, `res_added=[]`, `res_removed=[]` |
| Standalone `test_minicpmo_vit_w75m5j_gpu` v5 (`720a427f…`) | 4 | 77 | 0 | 0 | 0 | Clean `0/0/0` |

## BMG-G31 Kernel Shootout (Real Incompressible Random Data, `0/0/0`)

> **Measurement Pitfall:** Constant-fill (`0.25f`/`0.13f`) microbenchmarks trigger BMG-G31 lossless memory compression / low-toggle DPAS artifacts (`~114 TF/s` artificial vs `75–82.5 TF/s` real random). All final kernel selections were validated on incompressible random data and real MiniCPM-o GGUF weights.

| Shape (`M, K, N`) | `1P_Raw_M4N2_xe2` | `1P_SLM128x128_Raw` | `1P_SLM128x128_Vnni` | `2P_Legacy_xe2` | `2P_RawNF_PF2` |
|---|---:|---:|---:|---:|---:|
| `448_b7_up` (`256, 1152, 4304`) | **0.072 ms (35.3 TF/s)** | 0.111 ms (22.8 TF/s) | 0.107 ms (23.6 TF/s) | 0.172 ms (14.7 TF/s) | **0.157 ms (16.1 TF/s)** |
| `448_b7_down` (`256, 4304, 1152`) | **0.111 ms (22.8 TF/s)** | 0.207 ms (12.3 TF/s) | 0.208 ms (12.2 TF/s) | 0.315 ms (8.0 TF/s) | **0.226 ms (11.2 TF/s)** |
| `448_b0_up` (`1024, 1152, 4304`) | **0.242 ms (41.9 TF/s)** | 0.370 ms (27.4 TF/s) | 0.388 ms (26.2 TF/s) | 0.691 ms (14.7 TF/s) | **0.552 ms (18.4 TF/s)** |
| `1080_b0_up` (`4096, 1152, 4304`) | **0.539 ms (75.3 TF/s)** | 0.821 ms (49.5 TF/s) | 0.892 ms (45.5 TF/s) | 1.271 ms (32.0 TF/s) | **1.228 ms (33.1 TF/s)** |
| `1080_b0_down` (`4096, 4304, 1152`) | **0.697 ms (58.2 TF/s)** | 1.077 ms (37.7 TF/s) | 1.124 ms (36.1 TF/s) | 2.492 ms (16.3 TF/s) | **2.219 ms (18.3 TF/s)** |
| `1080_ds_up` (`1024, 4608, 17216`) | **1.970 ms (82.5 TF/s)** | 2.206 ms (73.6 TF/s) | 2.539 ms (64.0 TF/s) | **5.063 ms (32.1 TF/s)** | 5.354 ms (30.3 TF/s) |
| `1080_ds_down` (`1024, 17216, 1152`) | **0.941 ms (43.1 TF/s)** | 1.304 ms (31.1 TF/s) | 1.160 ms (35.0 TF/s) | **1.967 ms (20.7 TF/s)** | 2.047 ms (19.8 TF/s) |

HW 2D VNNI transpose (`lsc_load_2d<uint32_t, 8, 16, 1, true>`) beats both SW-prepacked VNNI and SLM `128×128` on all 7/7 shapes (`+0 B` permanent VRAM, `+0 ms` load overhead); `PF_DIST=2` is gated to `N<=4304 && K<=4608` (for `2P`) / `N<=4304 && K<=4304` (for `1P`). `pack_vnni_strip_f16` is retained and unit-tested (`memcmp=0`).

- **QKV Routing Split (`B=4, n_chunk=1024, M=4096`):**
  - Balanced: `pqk_1p(4,2) + batched_att_f16` **`1.549 ms`** vs `raw_1p + PackQkv(4x) + batched_att_f16` `1.577 ms`.
  - Lossless shootout reference: `raw_2p + leg_att(4x)` `1.878 ms` vs `leg_2p + leg_att(4x)` `1.905 ms` vs `pqk_2p(2,2) + batched_att` `2.406 ms` (`2.406 − 1.878 = 0.528 ms/block`). Production v2 routes Lossless to untouched legacy `matmul<hf>(..., false)` + `launch_attention<72>` for bit-exact parity.
- **Real GGUF Lossless 2P microbench:** `ffn_up` raw+GELU `2.239` vs legacy sep `2.606 ms` (`none`: `2.183` vs `2.463 ms`); `ffn_down` raw+add `1.453` vs `1.479 ms` (`none`: `1.241` vs `1.259 ms`); `attn_q` `0.355` vs `0.355 ms`.

## Live Card-0 `FtzProbe` & Standalone Tests (v5)

| Check | Result |
|---|---|
| `FtzProbe` (`|x|<=0.12, 4096×1152×64`) | `unscaled_zero=0`, `scaled2048_zero=0`, `rel_l2_legacy=3.3136e-07`, `rel_l2_scaled2048=1.6010e-07` (**`2.07×` tighter**), `max_abs_legacy=2.6909e-07`, `max_abs_scaled=1.8035e-07`, `max_diff_2pu_1p=9.4359e-05` |
| `test_minicpmo_vit_w75m5j_gpu` v5 | **`W75M5J_GPU_SUMMARY checks=51 fails=0`** (`4/77/0/0/0`; `PACK_VNNI memcmp=0` both shapes; `PREPACKED_QKV InF16=1 TwoPass=0 memcmp_pq=1 diff=0/0/0 max_ulp=0/0/0`; `ENCODER_LOADED 1216098048 B / 1159.76 MiB`, post-run `1353.86 MiB`; Balanced `1080p` `92.951 ms`, `448²` `11.129 ms`; Lossless `1080p` `172.969 ms`, `448²` `22.860 ms`) |
| `test_minicpmo_vision_batch_gpu` v5 | **`PARITY_SUMMARY checks=74 fails=0`** — **Balanced** `vit_gpu_ms`: `1080p_slices B=4` `129.91 → 77.85 ms` (`1.669×`), `720p B=6` `96.07 → 63.77 ms` (`1.507×`), `896×896 B=5` `80.94 → 52.90 ms` (`1.530×`), `896×672 B=5` `79.33 → 53.23 ms` (`1.490×`), `448² B=1` `19.75 → 11.08 ms` (`1.782×`). **Lossless** `vit_gpu_ms`: `1080p_slices B=4` `150.47 → 150.39 ms` (`1.001×`), `720p B=6` `108.52 ms`, `896×896 B=5` `91.50 ms`, `896×672 B=5` `90.75 ms`, `448² B=1` `22.80 → 22.67 ms` (`1.006×`). |
| `test_minicpmo_gpu_preproc_w75m5i_gpu` | **`PREPROC_GPU_PARITY_SUMMARY checks=939 fails=0`** (preproc header untouched in v2) |
| CPU suites (6/6 PASS) | `test_vit_fast_fp16.py` (16 env cases + source guards), `arcane_kernel_gate.py env-check --no-allowlist` (`0/69`), `test_minicpmo_vit_w75m5j_oracle_cpu.cpp` (`1137729/0`), `test_minicpmo_vision_host_w75m5g_cpu.cpp` (`143707/0`), `test_minicpmo55_797_cache_id_cpu.py` (`4/4 OK`), `test_vision_mode_collision_and_wide_ctx.py` (`PASS`) |

## Gate 2 — Live Card-0 Unprofiled 5-Res ABBA (`BASE → NEW_V2 → NEW_V2 → BASE`)

### Balanced (`1.48×–1.82×` Faster, 5/5 `new0==new1` Deterministic, Identical `ocr_recall`)

| Resolution | Cold Enc Base → New (ms) | Cold Speedup | Seq Reuse Base → New (ms) | Seq Speedup | Seq4 img/s | Image-Enc FPS | Raw-Frame E2E FPS | Cold TTFT Base → New (ms) | Pure Decode tok/s | E2E Wall tok/s | 4-Leg Exact / OCR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 257.00 → **157.50** | **1.632×** | 153.50 → **96.00** | **1.599×** | **10.40** | 6.35 | 2.11 | 526.6 → 473.3 | 119.2 | 52.2 | `new0==new1`, `fd=30`, `ocr=0.333` |
| `minicpmo_720p` | 121.50 → **82.00** | **1.482×** | 118.75 → **79.50** | **1.494×** | **12.64** | 12.20 | 4.67 | 250.9 → 214.4 | 151.2 | 84.4 | **4/4 exact**, `ocr=0.667` |
| `minicpmo_896x896` | 82.50 → **53.50** | **1.542×** | 83.00 → **53.00** | **1.566×** | **18.87** | 18.70 | 6.10 | 193.4 → 164.1 | 151.5 | 120.1 | `new0==new1`, `fd=4`, `ocr=1.0` |
| `minicpmo_448x448` | 20.00 → **11.00** | **1.818×** | 20.00 → **11.00** | **1.818×** | **90.91** | 90.91 | 15.45 | 73.6 → 64.8 | 146.9 | 113.2 | **4/4 exact**, `ocr=0.667` |
| `vis_896` | 81.00 → **54.00** | **1.500×** | 82.00 → **53.50** | **1.533×** | **18.70** | 18.52 | 6.15 | 190.5 → 162.9 | 152.2 | 112.4 | **4/4 exact**, `ocr=1.0` |

### Lossless (`5/5` Bit-Exact Across ALL 4 Legs, Zero Regression)

| Resolution | Cold Enc Base → New (ms) | Cold Speedup | Seq Reuse Base → New (ms) | Seq Speedup | Seq4 img/s | Image-Enc FPS | Raw-Frame E2E FPS | Cold TTFT Base → New (ms) | Pure Decode tok/s | E2E Wall tok/s | 4-Leg Exact / OCR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 278.50 → 279.50 | 0.996× | 178.00 → 178.25 | 0.999× | 5.61 | 3.58 | 1.66 | 600.5 → 603.7 | 111.4 | 44.1 | **4/4 exact**, `ocr=0.333` |
| `minicpmo_720p` | 140.00 → 139.50 | 1.004× | 137.00 → 137.75 | 0.995× | 7.29 | 7.17 | 3.17 | 315.7 → 315.3 | 145.7 | 68.7 | **4/4 exact**, `ocr=0.667` |
| `minicpmo_896x896` | 93.50 → 95.00 | 0.984× | 94.00 → 94.75 | 0.992× | 10.56 | 10.53 | 4.05 | 245.5 → 247.3 | 145.9 | 111.5 | **4/4 exact**, `ocr=1.0` |
| `minicpmo_448x448` | 23.00 → 23.00 | 1.000× | 23.25 → 23.00 | 1.011× | 43.48 | 43.48 | 12.32 | 81.0 → 81.2 | 145.6 | 106.3 | **4/4 exact**, anchor **32/32** |
| `vis_896` | 93.50 → 93.50 | 1.000× | 93.25 → 92.50 | 1.008× | 10.79 | 10.70 | 4.08 | 245.2 → 245.0 | 145.8 | 96.5 | **4/4 exact**, anchor **64/64** |

### Lossless Parity Anchors (Comma-Joined Token IDs)

- **`vis_896` (first 64 tokens):** **EXACT MATCH** — `eebe6a1d823a7fa705d556f5a7722e6c56ab03cf4a2a725de76bf62798cf8442`
  - `[5579, 1745, 10923, 54, 12, 15, 16, 25, 57481, 12, 23, 24, 21, 12, 40549, 842, 198, 5579, 1745, 12, 3811, 12, 15, 17, 25, 3796, 3466, 19, 32, 12, 23, 24, 21, 55, 21, 22, 17, 198, 5579, 1745, 6027, 54, 12, 15, 18, 25, 95210, 50, 12, 20, 55, 21, 18, 198, 5579, 1745, 12, 896, 12, 15, 19, 25, 25247, 3224]`
- **`minicpmo_448x448` (first 32 tokens):** **EXACT MATCH** — `be18396b7f4b8b6fe4e0bf64e8ec486146098de566afd9f5680eda414a8cb754`
  - `[4068, 25, 16211, 1271, 8530, 15, 20, 20, 12, 5318, 198, 1635, 25, 220, 19, 19, 23, 55, 19, 19, 23, 22882, 3635, 20389, 198, 86598, 25, 95210, 50, 12, 21, 19]`

## Gates 2-SHM, 3, 4, 5, 6 & GPU Faults (v2 Single SHA `b42ffcb5…`)

| Gate | Verdict | Key Evidence |
|---|---|---|
| **2-SHM (`B70_PROF=1`)** | **PASS (`20/20`)** | Legacy `I` & `--shm` bit-exact vs unprofiled `new0` in both modes. Balanced `prof_shm` `vit_gpu_ms`: `1080p=102.944`, `720p=78.070`, `896×896=52.028`, `448²=10.722`, `vis_896=52.677` (`shm_pub 1080p=3.702 ms`, `ipc_tmp=None`). Lossless `prof_shm` `vit_gpu_ms`: `1080p=228.352`, `720p=134.091`, `896×896=93.453`, `448²=22.590`, `vis_896=90.412`. |
| **3 (`ocr_ui_1920x1080`)** | **PASS (`6/6` ws+CI)** | Balanced (`158.0 ms`, `10.28 img/s`) & Lossless (`283.0 ms`, `5.61 img/s`) both hit `6/6` (`OCR-1920x1080`, `CRC-0xA41B`, `DPAS_TILE(M=64,K=4304)`, `473.40`, `592.30`, `SLICE_CACHE_EXACT`) and are **256/256 bit-exact to each other AND to Wave 3** (`b7a6b6cb7de7aef3289591a8598b879001e9fc2672418421e1c7cb63ee135cc6`). |
| **4 (Duplex `SNAP 0`/`REWIND 0`)** | **PASS (Lossless exact vs base)** | `pre==post1==post2` 64/64/64 in both modes (`within_mode_exact=true`). **Lossless `exact_vs_base=true`** (`052fabe5b4d5c4315d49c8d242294351e0609ea8f2efb2ff996ec16006c98ab5`). Balanced synthetic unformatted prompt differs vs base (`52ae54cf…` vs `bc7ce713…`). |
| **5 (`#797` + SHM `SR`/`IS`)** | **PASS** | Caps `1/4/9` produce distinct chunks; `9→1` & `1→9` reject with `image-id-collision`; same-cap hit `0.000 cached`; `SR`/`IS` 3/3 PASS (`cold`, `0.000 cached`, `IS 9→1 image-id-collision`, fire-and-forget `SR_CLOSE`). |
| **6 (`hc_key()` + VRAM)** | **PASS** | `no_cross_mode_hit=true`, `same_mode_hit=true`, `exact_vs_fresh=true`. `ctx=8192` `21.17 GiB / 17.52s`, `ctx=131072` `23.52 GiB / 17.58s`. |
| **`dmesg` Xe Faults** | **`DIFF=0`** | `410 → 410` on expanded Xe fault regex across full v2 live suite. *(Earlier scratch `ll_diff.cpp` OOB alloc rolled `dmesg` to `409`; an accidental `test_batch_v5 --model` arg-error abort rolled it to `410`. Production engine and all live runs had `DIFF=0`.)* |

## Audits

- **v1 Codex Astra 6.3 (`high`, read-only):** `FAIL (P0=0 P1=1 P2=5)` — P1 caught Lossless `matmul_raw_2p` divergence (`896²` tok 30 / Duplex tok 0); fixed in v2 by routing Lossless back to untouched legacy `matmul<hf>(..., false)`.
- **v1 Gemini 4 Carbon Pro (`research/pro`, read-only):** `PASS_WITH_NITS (P0=0 P1=0 P2=8)` — P2s folded in v2.
- **v2 Codex Astra 6.3 (`high`, read-only):** **`PASS_WITH_NITS (P0=0 P1=0 P2=3)`** — P1 resolved, legacy symbols untouched, receipts/SHA/`DIFF=0` verified. Non-blocking deferred P2s: oversized-stride byte-offset guard, unused `w_vnni` local in QKV test (`:598`), stale subnormal comment (`test:730–731`).
- **v2 Gemini 4 Carbon Pro (`research/pro`, read-only):** **`PASS_WITH_NITS (P0=0 P1=0 P2=4)`** — P1 resolved, legacy symbols untouched, all 40 ABBA runs & Gates 2–6 verified (`0` mismatches). Minor wording/provenance nits folded above.
