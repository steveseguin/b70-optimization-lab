# MiniCPM-o 5.5 Wave 1B (`#797`) + Wave 2A (ViT Batching) (`b70-w75m5gh-minicpmo-vision`) — `steve-b70s`

- **Engine:** Arcane (`b70_engine` dual-installed SHA-256 `0bc4f5797c9ecbe6677b5b88d057d93b7025fcd7d0a95883d1e4860cadea227d` vs baseline `13b2131b2aa532ef2106d37b96cda8bdebbf9a6767370ee3395fe841214003af`)
- **Host:** `steve-b70s` — 1× Intel Arc Pro B70 (`BMG-G31`, card 0, `0000:43:00.0`, 117 GiB RAM)
- **Models:** `MiniCPM-o-5_5-Q4_K_M.gguf` (`20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`) + `MiniCPM-o-5_5-vision-F16.gguf` (`f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b`)
- **Wave Stamp:** `models: opus=claude-opus-5-6(high,wave1b+2a) kimi=k3.2-flash(high,cpu-tests) astra=gpt-6.3-astra(high,ro-audit+reaudit) carbon=gemini-4-pro(scout+ro-audit+reaudit)`
- **Playbook:** `playbook: no-change(uses established BMG-G31 GRF-128 & cross-chunk-isolated batching patterns)`
- **`.ze_info` Diff:** `images 74→74`, `kernels 6539→6524 (-15)`, `spills 19→19`, `private_kernels 17→17`, `thread_buffer_kernels 42→42` (**`spill added=0 removed=0, resource added=0 removed=0`**)
- **GPU Faults (expanded case-insensitive `journalctl -k` filter):** `PRE=4578 POST=4578 DIFF=0`

## Summary of Changes

- **Wave 1B ([`arcane/src/models/qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp)):** Sealed `#797` (`Pic::max_slice_nums` defaults to `9`; `eff_max_slices` validated & captured once before read/lookup/encode and passed explicitly to `encode_rgb`; `host_timers ? &host_timers->sha256_rgb_ms : nullptr` passed as 8th arg to `q35_vision::read_rgb`; `find_host_rows` rejects `!is_audio && max_slice_nums` mismatch with `image-id-collision`). **`PREFILL_CHUNK_LIMIT` kept at `512`** (`640` tested and reverted; see below).
- **Wave 2A ([`arcane/src/models/minicpmo_vision.hpp`](../arcane/src/models/minicpmo_vision.hpp)):** Same-`(nx, ny)` cross-slice ViT batching tuned to **`MAX_BATCH_PATCHES = 6144`, `MAX_BATCH_CHUNKS = 6`** with even balanced splitting (`1080p` → `4+4`, `720p` → `6`, `896` → `5`, `448` → `1`), 3D `GatherRowsKernel` & `Concat4Kernel`, strictly per-chunk `launch_attention<72>`, 2-slot single-upload/single-wait `prepare_indices` (`69,632 B/slot`), OOM-only `reserve_batch` halving fallback, public `encode_preproc_batch` wrapper, zero `getenv()`, `grf_size<128>` only. All 4 minor header P2s from review are fixed in this final binary.
- **Tests:** [`arcane/tests/test_minicpmo55_797_cache_id_cpu.py`](../arcane/tests/test_minicpmo55_797_cache_id_cpu.py), [`arcane/tests/test_minicpmo_vision_batch_gpu.cpp`](../arcane/tests/test_minicpmo_vision_batch_gpu.cpp).

## Standalone Card-0 Batch Screening & Parity (`memcmp == 0`)

- **Parity vs unbatched (incl. cross-chunk perturbation isolation):** Pre-cap (`8192p/8`) **`94/0`**, final v2 (`6144p/6`) **`74/0`**.
- **Measured BMG-G31 batch sweep (`1080p` Balanced, `8× 448×448`):** `B=1 163.572 ms` → `B=2 136.588 ms (1.198×)` → `B=4 134.342 ms (1.218×)` → `B=8 154.004 ms (1.062×, +19.662 ms vs B=4)`. Capping at `MAX_BATCH_PATCHES=6144, MAX_BATCH_CHUNKS=6` with even balanced splitting avoids the measured `B=8` regression and saves `~93 MiB` scratch (`~280 MiB` vs `373 MiB` at `proj=2048`).

## Live Card-0 Unprofiled 5-Resolution ABBA (`BASE → NEW → NEW → BASE`, `NEW` = `0bc4f579…`)

### Balanced (`B70_PROF=0`, 5/5 bit-exact across all 4 ABBA legs)

| Resolution | Cold Enc (ms) BASE → NEW | Multi-chunk / Steady `seq_avg` (ms) BASE → NEW | `pf` (ms) | `seq_pf` (ms) | Cold TTFT (ms) | `arrival→DONE` (ms) | Decode tok/s | `vit_gpu_fps` (NEW, prof) | `image_enc_fps` | `raw_e2e_fps` | Bit-Exact? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 334.0 → 306.0 (1.092×) | 226.3 → 198.2 (**1.142×**) | 221.6 → 222.7 | 593.1 → 587.1 | 606.6 → 564.0 | 975.3 → 944.6 | 119.3 → 115.7 | 3.98 | 3.00 → 3.27 | 1.65 → 1.77 | YES |
| `minicpmo_720p` | 166.0 → 147.0 (1.129×) | 167.2 → 146.5 (**1.141×**) | 117.4 → 116.6 | - | 306.2 → 276.7 | 576.0 → 548.1 | 152.0 → 151.1 | 8.51 | 6.02 → 6.80 | 3.27 → 3.62 | YES |
| `minicpmo_896x896` | 110.0 → 94.0 (1.170×) | 111.0 → 94.7 (**1.173×**) | 99.9 → 99.3 | - | 229.0 → 204.1 | 846.5 → 822.7 | 152.2 → 152.0 | 12.16 | 9.09 → 10.64 | 4.37 → 4.91 | YES |
| `minicpmo_448x448` | 21.0 → 21.5 (0.977×) | 21.5 → 21.0 (**1.024×**) | 50.7 → 50.1 | 83.6 → 83.6 | 76.9 → 74.4 | 293.0 → 291.0 | 148.1 → 147.7 | 49.17 | 47.62 → 46.53 | 13.01 → 13.45 | YES |
| `vis_896` | 118.5 → 102.5 (1.156×) | 117.3 → 103.0 (**1.139×**) | 100.0 → 100.2 | 331.5 → 328.9 | 231.5 → 211.7 | 691.4 → 670.7 | 152.2 → 152.5 | 12.33 | 8.44 → 9.76 | 4.32 → 4.72 | YES |

### Lossless (`B70_PROF=0`, 5/5 bit-exact across all 4 ABBA legs)

| Resolution | Cold Enc (ms) BASE → NEW | Multi-chunk / Steady `seq_avg` (ms) BASE → NEW | `pf` (ms) | `seq_pf` (ms) | Cold TTFT (ms) | `arrival→DONE` (ms) | Decode tok/s | `vit_gpu_fps` (NEW, prof) | `image_enc_fps` | `raw_e2e_fps` | Bit-Exact? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `minicpmo_1080p` | 367.5 → 337.0 (1.091×) | 257.3 → 224.0 (**1.149×**) | 274.7 → 280.6 | 821.4 → 817.6 | 695.3 → 654.4 | 1076.8 → 1039.9 | 115.3 → 114.2 | 3.57 | 2.73 → 2.97 | 1.44 → 1.52 | YES |
| `minicpmo_720p` | 191.5 → 168.0 (1.140×) | 192.2 → 165.8 (**1.159×**) | 160.7 → 160.5 | - | 375.1 → 343.3 | 656.1 → 624.4 | 145.9 → 145.8 | 7.36 | 5.22 → 5.96 | 2.67 → 2.92 | YES |
| `minicpmo_896x896` | 128.0 → 107.5 (1.191×) | 129.0 → 107.7 (**1.198×**) | 142.0 → 140.8 | 462.6 → 459.6 | 288.5 → 260.7 | 1090.7 → 1062.2 | 145.8 → 146.0 | 10.57 | 7.81 → 9.30 | 3.47 → 3.83 | YES |
| `minicpmo_448x448` | 24.5 → 24.0 (1.021×) | 24.0 → 24.0 (**1.000×**) | 54.9 → 53.7 | 114.8 → 113.8 | 84.4 → 81.3 | 304.3 → 301.2 | 145.5 → 145.6 | 44.26 | 40.84 → 41.67 | 11.86 → 12.30 | YES |
| `vis_896` | 137.0 → 115.5 (1.186×) | 135.7 → 111.7 (**1.215×**) | 142.3 → 141.4 | 468.0 → 466.8 | 292.9 → 266.7 | 773.9 → 747.2 | 145.5 → 145.7 | 10.92 | 7.30 → 8.66 | 3.42 → 3.75 | YES |

## Reverted Experiment: `PREFILL_CHUNK_LIMIT` `512 → 640` (`NO-GO`)

During v1 (`d1a2ba7544ca6df152dfe4112625c4aa7b1e373951517bdbbf052f20ebeb82f9`), `PREFILL_CHUNK_LIMIT = 640` was tested and **reverted to `512`** after Codex Astra 6.3 identified a P1 output divergence on the 586-token Balanced 2-turn diagnostic (turn 1, position 6: token **`579`** at `512` vs **`728`** at `640`). Pure same-binary `512 → 640` ABBA averages (`diag_512_vs_640`):
- `minicpmo_1080p` `seq_pf`: `588.7 → 573.1 ms`
- `minicpmo_1080p` cold `pf`: `223.6 → 305.9 ms` (decode `119.5 → 150.9 tok/s`)
- `minicpmo_1080p` cold TTFT wall: `568.6 → 659.6 ms`
- `vis_896` 4-frame burst `seq_pf`: `329.4 → 350.8 ms` (`+21.3 ms`)

Reverting to `512` removed the `640` chunk-limit change and eliminated both the cold TTFT and `vis_896` burst regressions in the 5-res ABBA (which was already 5/5 bit-exact on v1; the separate 586-token diagnostic was not replayed on v2).

## All 7 Verification Gates (Single Final SHA `0bc4f579…`)

| Gate | Result | Key Evidence |
|---|---|---|
| 1. CPU & Standalone GPU | **PASS** | `stage3a + #797 + stage4a` `16 passed, 4 skipped` (2 vision + 2 audio fixtures), `http_framing + shm` `40/40 OK`, standalone GPU parity v2 **`74/0`** (`memcmp==0`) |
| 2. 5-Res ABBA & Lossless Anchors | **PASS** | Balanced **5/5** & Lossless **5/5 bit-exact** across all 4 ABBA legs; `vis_896` 64/64 `eebe6a1d823a7fa7…` exact; `448x448` 32/32 `be18396b7f4b8b6f…` exact |
| 3. `ocr_ui_1920x1080` Recall | **PASS** | Balanced `ws+CI=6/6` (`enc=308.0 ms`, `pf=236.9 ms`); Lossless `ws+CI=6/6` (`enc=334.0 ms`, `pf=286.7 ms`) |
| 4. Duplex `SNAP 0` / `REWIND 0` | **PASS** | Lossless & Balanced `64/64`, `pre==post1==post2`, `cross_mode_exact=True`, `sha=22f4b81e82bcfd23…` |
| 5. `#797` + Live 1080p SHM `SR`/`IS` | **PASS** | Caps `1/4/9` → `66/246/578` rows; `9→1` & `1→9` rejected (`image-id-collision`); same-cap `9` cached hit; SHM `SR`/`IS` **3/3 PASS** (cold `@@IMG 10 578`, cached `0.000 cached`, `IS 9→1` `image-id-collision`); `sha256_rgb_ms=[2.793, 4.001, 2.786, 2.791]` |
| 6. `hc_key()` + `8K`/`131K` VRAM | **PASS** | `BAL 512 → R → O mode 0`: `no_cross=True`, `same_hit=True`, `exact=True`; `ctx=8192` (`21.17 GiB`) & `ctx=131072` (`23.52 GiB`) started cleanly with vision loaded and `prefill_chunk=512` |
| 7. `.ze_info` + GPU Faults | **PASS** | `spills/priv/tb 19/17/42` (`added=0 removed=0`); expanded `journalctl -k` filter `PRE=4578 POST=4578 DIFF=0` |

## Audit Resolution Notes

- **Codex Astra 6.3 v1 (`task-5516`):** `FAIL P0=0 P1=1 P2=8` — triggered `PREFILL_CHUNK_LIMIT 640 → 512` revert, OOM-only `reserve_batch` catch, expanded fault filter, clean 3/3 SHM `SR`/`IS` order, pure same-binary `512→640` numbers, playbook stamp, and removal of unproven causal claims.
- **Codex Astra 6.3 v2 (`task-5646`, `PASS_WITH_NITS P0=0 P1=0 P2=4`) & Carbon Pro v2 (`2a1b25c3`, `PASS_WITH_NITS P0=0 P1=0 P2=2`):** All v1 P1/P2 findings resolved; v2 doc/test nits folded (`16/20` CPU count, `1.092×` / `1.21×` rounding, reverted-`640` phrasing, per-case `ok`/`FAIL` print in GPU test). Deferred explicit `#include <new>` in `minicpmo_vision.hpp` (currently transitive) to keep binary `0bc4f579…` matched to source.
- **Pre-existing unrelated failures (untouched `qwen35_tap.hpp`):** `stage2_cpu` (`177>=120` lines) and `stage4b` (`<cstdio>/<string_view>`).
- **Raw receipt JSON:** [`results/minicpmo55-w75m5gh-vision-steve-b70s.json`](minicpmo55-w75m5gh-vision-steve-b70s.json) (full raw token-ID arrays, both pre-cap `B=1..8` and final v2 `B=1..6` shootout rows, and reverted `512→640` diagnostic data).
