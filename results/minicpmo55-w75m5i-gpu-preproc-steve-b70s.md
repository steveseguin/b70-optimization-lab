# MiniCPM-o 5.5 Wave 3 GPU-Native Preprocessing (`b70-w75m5i-gpu-preproc`) — `steve-b70s`

- **Engine:** Arcane (`b70_engine` dual-installed SHA-256 `c369988837cc5d2f1b23719e3b60f3b89595511944e0fd865dc462d9646db5a5` vs baseline `0bc4f5797c9ecbe6677b5b88d057d93b7025fcd7d0a95883d1e4860cadea227d`)
- **Host:** `steve-b70s` — 1× Intel Arc Pro B70 (`BMG-G31`, card 0, `0000:43:00.0`, 117 GiB RAM)
- **Models:** `MiniCPM-o-5_5-Q4_K_M.gguf` (`20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`) + `MiniCPM-o-5_5-vision-F16.gguf` (`f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b`)
- **Wave Stamp:** `models: opus=claude-opus-5-6(high,preproc-impl) kimi=k3.2-flash(high,gpu-test) astra=gpt-6.3-astra(high,ro-audit) carbon=gemini-4-pro(ro-audit)`
- **Playbook:** `playbook: no-change(uses established BMG-G31 GRF-128, sub_group_size<16>, and zero-spill tap-table patterns)`
- **`.ze_info` Diff:** `images 74→74`, `kernels 6524→6526 (+2)`, `spills 19→19`, `private_kernels 17→17`, `thread_buffer_kernels 42→42` (**`spill_kernels added=0 removed=0, resource_kernels added=0 removed=0`**)
- **Standalone Preproc Test `.ze_info` (v1 `a9586072d0630109…` & v2 `37b1b3ffd57cb455…`):** `images 4`, `kernels 22`, **`spills 0`, `private_kernels 0`, `thread_buffer_kernels 0`**
- **GPU Faults (expanded case-insensitive `journalctl -k` filter):** `PRE=4578 POST=4578 DIFF=0`

## Summary of Changes

- **[`arcane/include/kernels/dpas/xe2_vit_preproc.hpp`](../arcane/include/kernels/dpas/xe2_vit_preproc.hpp):** Added `Filter::PilBicubic` matching `minicpmo_vision::detail::ResizeAxis` FP evaluation order & rounding bit-for-bit (`Filter::Bicubic`/`Filter::Bilinear` untouched), min/max `first_src_row()`/`src_row_count()`, `TapCache::prepare()` wait on cache miss, backwards-compatible `PatchSpec` fields (`crop_x/y`, `out_w/h`, `src_row_origin`, `norm_lut`, `zero_pad_tail`), `resize_h()`, and `patchify_crop()` (`grf_size<128>`, `sub_group_size<16>`).
- **[`arcane/src/models/minicpmo_vision.hpp`](../arcane/src/models/minicpmo_vision.hpp):** Added explicit `#include <new>`, uploaded `d_norm_lut` (`3×256` floats) once in `weights`, added `raw_rgb_dev`/`horiz_tmp_dev`/`taps_overview`/`taps_refined` with dual `DrainOnThrow` guards, shared GPU preproc path for `encode_rgb()` and public `preproc_rgb_gpu()`, refined H-pass computed once & reused across slices while preserving Wave 2A same-`(nx,ny)` batching (incl. `B=5` overview+slices), exposed `image_mean()`/`image_std()`, full `vram_bytes()` accounting, zero `getenv()`.
- **[`arcane/src/models/qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp):** Folded coordinator CI Step 72 fix: literal `int max_slice_nums = 9;` inside `struct Pic` plus `static_assert(minicpmo_vision::MAX_SLICES == 9);` placed after `std::unique_ptr` so `test_vision_mode_collision_and_wide_ctx.py` passes cleanly (without editing PR #758's test file).
- **[`arcane/tests/test_minicpmo_gpu_preproc_w75m5i_gpu.cpp`](../arcane/tests/test_minicpmo_gpu_preproc_w75m5i_gpu.cpp):** Decoupled Card-0 standalone parity, padding-bit, identity & true single-axis bypass (`448x449`/`449x448`, asserted), cache-switch, VRAM stability, end-to-end embedding parity, and `1080p` GPU-vs-CPU latency test.

## Standalone Card-0 Preproc Parity & Latency (`memcmp == 0`)

- **GPU preproc test (`test_minicpmo_gpu_preproc_w75m5i_gpu`):** Post-audit v2 **`939/0 PASS`** (all 5 resolutions × `ms=9,1`, strict `+0.0f` `0x00000000u` padding in cols `588..591`, identity `448x448` + asserted true single-axis bypass `448x449`/`449x448`, repeat-call cache switching, `VRAM_STABILITY base=max=final=1419625216 B`, `encode_rgb()` vs `encode_preproc_chunk()` `memcmp == 0` in Lossless & Balanced; `journalctl -k` post=`4578`, `DIFF=0`). *(Initial v1 run was `937/0` before replacing `448x672`/`672x448` and fixing `chunks=0` print.)*
- **Wave 2A batch parity regression (`test_minicpmo_vision_batch_gpu --parity-only`):** **`74/0 PASS`**.
- **`1920×1080` (`ms=9`) steady-state preproc latency:**
  - **v2 (post-audit, `chunks=9`):** CPU oracle median (5 runs) **`57.016 ms`** → GPU `preproc_rgb_gpu` median (15 runs, incl. H2D + GPU preproc + D2H patchify readback) **`3.057 ms` (`18.65×`)**; in-pipeline `encode_rgb()` median `StageTimers` (15 runs, Lossless, no patchify D2H): `pil=0.429 ms`, `patchify=0.398 ms`, `idx=0.002 ms`, `io=1.038 ms`, `vit_gpu=174.706 ms`.
  - **v1 (initial):** CPU oracle **`58.036 ms`** → GPU `preproc_rgb_gpu` **`2.922 ms` (`19.86×`)**; in-pipeline `StageTimers`: `pil=0.429 ms`, `patchify=0.401 ms`, `idx=0.002 ms`, `io=1.003 ms`, `vit_gpu=174.662 ms`.

## Live Card-0 Unprofiled 5-Resolution ABBA (`BASE → NEW → NEW → BASE`, `NEW = c3699888…`)

> `#795` FPS columns below are **cold-frame** metrics (`image_enc_fps = 1000 / encode_cold_ms`, `raw_e2e_fps = 1000 / arrival_to_fed_ms`). Unprofiled runs have `vit_gpu_fps=null`; `ttft_fps` and `committed_turn_fps` are archived in the JSON receipt.

### Balanced (`B70_PROF=0`, 5/5 bit-exact across all 4 ABBA legs)

| Resolution | Cold Enc (ms) BASE → NEW | Steady `seq_avg` (ms) BASE → NEW | Cold TTFT Wall (ms) | Decode tok/s | cold `image_enc_fps` | cold `raw_e2e_fps` | Bit-Exact? |
|---|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 301.5 → 258.0 (1.169×) | 201.5 → 154.7 (**1.303×**) | 556.0 → 521.1 | 110.1 → 110.0 | 3.31 → 3.88 | 1.80 → 1.92 | YES |
| `minicpmo_720p` | 148.0 → 120.5 (1.228×) | 148.2 → 119.2 (**1.243×**) | 276.8 → 251.9 | 136.3 → 135.8 | 6.75 → 8.29 | 3.61 → 3.97 | YES |
| `minicpmo_896x896` | 93.5 → 82.0 (1.140×) | 96.3 → 83.0 (**1.161×**) | 204.4 → 195.3 | 136.8 → 136.5 | 10.70 → 12.20 | 4.89 → 5.12 | YES |
| `minicpmo_448x448` | 21.0 → 20.5 (1.024×) | 21.2 → 20.0 (**1.058×**) | 75.7 → 74.0 | 141.9 → 141.4 | 47.62 → 48.81 | 13.22 → 13.52 | YES |
| `vis_896` | 102.0 → 82.0 (1.244×) | 103.3 → 81.7 (**1.265×**) | 211.7 → 191.1 | 136.9 → 137.0 | 9.80 → 12.20 | 4.72 → 5.23 | YES |

### Lossless (`B70_PROF=0`, 5/5 bit-exact across all 4 ABBA legs)

| Resolution | Cold Enc (ms) BASE → NEW | Steady `seq_avg` (ms) BASE → NEW | Cold TTFT Wall (ms) | Decode tok/s | cold `image_enc_fps` | cold `raw_e2e_fps` | Bit-Exact? |
|---|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 330.0 → 279.0 (1.183×) | 225.5 → 178.3 (**1.264×**) | 640.9 → 602.2 | 114.6 → 115.1 | 3.03 → 3.58 | 1.56 → 1.66 | YES |
| `minicpmo_720p` | 167.5 → 139.5 (1.201×) | 166.3 → 137.0 (**1.214×**) | 342.7 → 314.3 | 145.8 → 145.5 | 5.97 → 7.17 | 2.92 → 3.18 | YES |
| `minicpmo_896x896` | 107.0 → 94.5 (1.132×) | 108.0 → 94.3 (**1.145×**) | 260.3 → 248.4 | 145.8 → 145.7 | 9.35 → 10.59 | 3.84 → 4.03 | YES |
| `minicpmo_448x448` | 24.0 → 23.0 (1.043×) | 24.0 → 23.0 (**1.043×**) | 81.4 → 80.8 | 145.4 → 145.5 | 41.67 → 43.48 | 12.29 → 12.39 | YES |
| `vis_896` | 117.0 → 92.5 (1.265×) | 113.7 → 92.3 (**1.231×**) | 266.0 → 243.1 | 145.6 → 145.5 | 8.55 → 10.81 | 3.76 → 4.11 | YES |

> **Note on first-frame `pil_bicubic_resize_slice_norm_ms`:** `minicpmo_1080p` is the first image in each fresh `b70_engine` run (and `ocr_ui_1920x1080` runs in its own single-case process), and its cold profiled `pil` timer (~46.3–50.5 ms) is inferred to reflect first-launch GPU kernel dispatch (not directly separated from `TapCache` wait). In measured subsequent/warm cases, `pil` drops to `0.001–0.665 ms` (SHM profiled table), `0.577–0.749 ms` (Gate 5 `1080p` calls 2–4), and `0.429 ms` (standalone Lossless `encode_rgb()` median of 15). `1080p` `seq_avg` bursts are unprofiled total encode times (`1.303×` Bal / `1.264×` LL).

## Live `bench_vision.py --shm` vs Legacy `I` A/B on `NEW` (`c3699888…`)

All 4 combinations (`balanced`/`lossless` × `unprofiled`/`profiled`) achieved **5/5 bit-exact parity (`20/20` exact)** between `--shm` and legacy `I`. `--shm` removes `ipc_tempfile_ms` (`None`), while `shm_publish_ms` measures **`3.512–3.667 ms` on `1080p`** (higher than legacy `ipc_tempfile_ms` `2.002–2.332 ms`) and **`0.063–0.235 ms` on `448`/`720p`/`896`** (lower than legacy `0.273–1.051 ms`). Unprofiled `1080p` cold encode: Bal `251.0 vs 263.0 ms`, LL `276.0 vs 274.0 ms` (all 4 unprofiled tables archived in JSON).

### Balanced (Profiled, Legacy `I` vs `--shm`)

| Resolution | Cold Enc (ms) | `ipc_tmp` (ms) | `shm_pub` (ms) | `pil` (ms) | `patch` (ms) | `idx` (ms) | `io` (ms) | `vit_gpu` (ms) | cold `raw_e2e_fps` | Exact? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 254.0 vs 269.0 | 2.191 vs - | 3.512 | 46.318 vs 48.636 | 0.582 vs 0.556 | 0.148 vs 0.127 | 1.384 vs 1.572 | 203.460 vs 216.237 | 1.85 vs 1.81 | YES |
| `minicpmo_720p` | 122.0 vs 121.0 | 0.903 vs - | 0.226 | 0.665 vs 0.536 | 0.369 vs 0.356 | 0.062 vs 0.056 | 1.126 vs 1.195 | 117.949 vs 116.902 | 3.89 vs 3.94 | YES |
| `minicpmo_896x896` | 83.0 vs 83.0 | 0.988 vs - | 0.208 | 0.372 vs 0.382 | 0.274 vs 0.270 | 0.077 vs 0.084 | 0.955 vs 1.037 | 80.947 vs 81.334 | 4.96 vs 4.96 | YES |
| `minicpmo_448x448` | 21.0 vs 20.0 | 0.292 vs - | 0.068 | 0.001 vs 0.001 | 0.056 vs 0.055 | 0.001 vs 0.001 | 0.236 vs 0.239 | 20.279 vs 19.817 | 12.31 vs 12.52 | YES |
| `vis_896` | 83.0 vs 81.0 | 0.837 vs - | 0.140 | 0.431 vs 0.423 | 0.262 vs 0.259 | 0.001 vs 0.001 | 0.734 vs 0.745 | 80.472 vs 79.280 | 5.04 vs 5.09 | YES |

### Lossless (Profiled, Legacy `I` vs `--shm`)

| Resolution | Cold Enc (ms) | `ipc_tmp` (ms) | `shm_pub` (ms) | `pil` (ms) | `patch` (ms) | `idx` (ms) | `io` (ms) | `vit_gpu` (ms) | cold `raw_e2e_fps` | Exact? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 279.0 vs 280.0 | 2.332 vs - | 3.559 | 46.738 vs 47.144 | 0.570 vs 0.576 | 0.124 vs 0.133 | 1.397 vs 1.443 | 228.073 vs 228.565 | 1.63 vs 1.62 | YES |
| `minicpmo_720p` | 140.0 vs 138.0 | 0.984 vs - | 0.216 | 0.641 vs 0.509 | 0.416 vs 0.399 | 0.077 vs 0.049 | 1.100 vs 1.078 | 134.876 vs 133.521 | 3.10 vs 3.15 | YES |
| `minicpmo_896x896` | 95.0 vs 94.0 | 0.973 vs - | 0.199 | 0.372 vs 0.236 | 0.270 vs 0.264 | 0.078 vs 0.043 | 0.925 vs 0.834 | 93.271 vs 92.405 | 3.85 vs 3.89 | YES |
| `minicpmo_448x448` | 23.0 vs 23.0 | 0.273 vs - | 0.077 | 0.001 vs 0.002 | 0.048 vs 0.052 | 0.001 vs 0.001 | 0.229 vs 0.249 | 22.557 vs 22.550 | 11.58 vs 11.62 | YES |
| `vis_896` | 93.0 vs 93.0 | 0.867 vs - | 0.161 | 0.545 vs 0.402 | 0.250 vs 0.263 | 0.001 vs 0.001 | 0.924 vs 0.779 | 89.915 vs 90.158 | 3.89 vs 3.93 | YES |

## Verification Gates (Single Final SHA `c3699888…`)

| Gate | Result | Key Evidence |
|---|---|---|
| 1. CPU, CI Step 72 & Standalone GPU | **PASS** | Host ASan/UBSan **`143,707/0`**, Opus tap/pixel **`6,925,410/0`**, OpenCL CPU `64/0`, `stage3a 5/5`, `#797 4/4`, `stage4a 7/11 (4 skipped)`, `shm 33/33`, `http_framing 27/27`, **CI Step 72 `test_vision_mode_collision_and_wide_ctx.py` PASS**; standalone GPU preproc v2 **`939/0` (`0/0/0`)**, batch parity **`74/0`** |
| 2. 5-Res ABBA & Lossless Anchors | **PASS** | Balanced **5/5** & Lossless **5/5 bit-exact** across all 4 legs; `vis_896` 64/64 `eebe6a1d823a7fa7…` exact; `448x448` 32/32 `be18396b7f4b8b6f…` exact; `--shm` vs legacy `I` **20/20 bit-exact** |
| 3. `ocr_ui_1920x1080` Recall | **PASS** | Balanced **`6/6` ws+CI** (`enc=255.0 ms` vs Wave 2A `308.0 ms`, `pf=248.7 ms` vs Wave 2A `236.9 ms`, `+11.8 ms`); Lossless **`6/6` ws+CI** (`enc=282.0 ms` vs Wave 2A `334.0 ms`, `pf=296.2 ms` vs Wave 2A `286.7 ms`, `+9.5 ms`) |
| 4. Duplex `SNAP 0` / `REWIND 0` | **SYNTHETIC — WITHIN-MODE EXACT vs BASE** | JSON records `passed=false`, `cross_mode_exact=false`, `matches_wave2a_ref_sha=false` because Wave 2A JSON lacked prompt token IDs, so Wave 3 used a synthetic replacement prompt (inputs archived in JSON). Within-mode `pre==post1==post2` **64/64/64 PASS** AND **`exact_vs_base=True`** vs `0bc4f5797c` in both Lossless (`052fabe5b4d5c431…`) and Balanced (`52ae54cffbced54e…`), proving `cross_mode_exact=false` reproduces on `BASE` (zero regression). |
| 5. `#797` + Live 1080p SHM `SR`/`IS` | **PASS** | Caps `1/4/9` → `66/246/578` rows; `9→1` & `1→9` rejected (`image-id-collision`); same-cap `9` cached hit; clean 3/3 SHM `SR`/`IS` (`cold`/`cached`/`9→1 collision`); `sha256_rgb_ms=[2.788, 3.907, 2.793, 3.372]` |
| 6. `hc_key()` + `8K`/`131K` VRAM | **PASS** | `no_cross_mode_hit=True`, `same_mode_hit=True`, `exact_vs_fresh=True`; `ctx=8192` & `131072` started cleanly |
| 7. `.ze_info` + GPU Faults | **PASS** | `spills/priv/tb 19/17/42` (`added=0 removed=0`); expanded `journalctl -k` filter `PRE=4578 POST=4578 DIFF=0` |

## Audit Resolution Notes

- **Codex Astra 6.3 (`FAIL P0=0 P1=1 P2=5`) & Carbon Pro (`PASS_WITH_NITS P0=0 P1=1 P2=5`):** Both independently flagged the same single `P1` — Gate 4 Duplex status vs raw JSON (`passed=false`, `cross_mode_exact=false`, `matches_wave2a_ref_sha=false` on the synthetic replacement prompt). Reconciled in MD, JSON (archived input templates + `base_pre_eq_post1/2`), and `CURRENT.md`.
- **Folded test & doc P2s:** Updated `test_minicpmo_gpu_preproc_w75m5i_gpu.cpp` to assert true single-axis bypass (`448x449`/`449x448`) and print `last_chunks=9` (re-run on Card 0: **`939/0 PASS`**, `DIFF=0`); added `shm_publish_ms` & unprofiled `1080p` note; labeled `#795` cold-frame FPS columns; tightened warm `pil` wording; noted `ocr_ui` `pf` deltas (`+11.8/+9.5 ms`).
- **Deferred non-bug header P2s (keeping audited headers matched to binary `c3699888…`):** `xe2_vit_preproc.hpp` caller-contract overflow/`rh` bounds guards and `minicpmo_vision.hpp` tight-VRAM scratch reclaim before `begin_rgb()`.
- **Raw receipt JSON:** [`results/minicpmo55-w75m5i-gpu-preproc-steve-b70s.json`](minicpmo55-w75m5i-gpu-preproc-steve-b70s.json)
