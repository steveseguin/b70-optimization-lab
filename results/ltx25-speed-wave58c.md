# Wave-58C — Phase 1 Finale: Production `arcane_ltx25` CLI, Build/Release/HTTP Wiring & `0-ULP` `256-GRF` OpenCL C Option

- **Date (UTC):** 2026-12-28
- **models:** `opus=W58C kimi=W58C astra=W58C carbon=W58C`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md)`
- **Verdict:** **PASS** (`TOTAL_NEW_GPU_FAULTS=0`, `def_6x == def_4x` `6/6` exact SHA-256, `l0_6x == esimd_6x` `6/6` exact `0-ULP`, `MP4_BIT_IDENTICAL`, `0/0/0` spills across all LTX 2.5 TUs, zero edits to the 8 LLM TUs / `b70_engine`)

## What Landed
1. **Production Standalone Video CLI ([`arcane/tools/arcane_ltx25.cpp`](../arcane/tools/arcane_ltx25.cpp)):**
   - Links only the 4 disjoint LTX 2.5 TUs (`ltx25_tu`, `ltx25_dit_tu`, `ltx25_video_vae_tu`, `ltx25_upscaler_audio_tu`). Zero dependency on LLM `b70_engine` or `libarcane_*.so`.
   - `--model-dir` auto-discovery (plus explicit component overrides), bounded `O_NOFOLLOW` `--tokens-file` reader, strict `0xE2xx` + unique non-empty PCI BDF card validation, `--devices`, `--width/--height/--frames/--fps/--seed`, `--out`, `--json`, `--256grf` (opt-in) / `--no-256grf` (default), `--no-audio-overlap`, `--no-mp4`, lock-free `std::atomic<int>` `SIGTERM`/`SIGINT` cancellation + final check before receipt publication.
2. **Build, Release, CLI & HTTP Integration (Zero LLM TU Impact):**
   - [`arcane/scripts/build.sh`](../arcane/scripts/build.sh): sibling `arcane_ltx25` build beside `arcane_tokenizer` (`B70_BUILD_LTX25=1` default, `-MMD` incremental cache in `$OBJ_DIR/ltx25/`, canonical `COMMON_FLAGS` + `per_kernel` split, `-I$HERE/include/kernels/video`, atomic `.tmp.$$ → mv` with `EXIT` trap). Zero edits to the 8 LLM `TUS` array or `b70_engine` / pack links.
   - [`arcane/scripts/build_dev.sh`](../arcane/scripts/build_dev.sh): optional `B70_BUILD_LTX25=1` JIT build with per-TU logs and atomic staging.
   - [`arcane/scripts/build_windows.ps1`](../arcane/scripts/build_windows.ps1): optional `[switch]$BuildLtx25` using Windows `icx` clang-cl flags (skips under `-TokenizerOnly`, atomic `.tmp → Move-Item`).
   - [`arcane/scripts/make-release.sh`](../arcane/scripts/make-release.sh): bundles `bin/arcane_ltx25` when present (skips cleanly when absent), records `binaries.ltx25` + top-level `"ltx25"` bool in `manifest.json`, includes in `SHA256SUMS.txt`, `smoke-test.sh`, and `ldd -r`.
   - [`cli/b70_cli/catalog.py`](../cli/b70_cli/catalog.py): `ltx-2.5` catalog entry (`Lightricks/LTX-2.5`, 5 safetensors, `modality="video"`, `engine="b70-ltx25"` native sort rank `2`).
   - [`cli/b70_cli/main.py`](../cli/b70_cli/main.py): `b70 video` subcommand (ASCII-digit `--devices`, symlink-safe sibling binary lookup + `os.X_OK`, `--dry-run`, `shell=False`).
   - [`arcane/serve/universal_server.py`](../arcane/serve/universal_server.py): `POST /v1/videos/generations` (`--video-model-dir`, `--video-output-dir`, `--video-binary`, `--video-timeout`); `503` unconfigured / `429` busy non-blocking lock written before `_discard_upload()`, strict `tokens_file` sandbox (no `cwd`/`~`/absolute/symlink escape), process-group kill on timeout + bounded output tail, `Retry-After` CORS expose, strict `Content-Length` / `Transfer-Encoding` / `RecursionError` → `400`, collision-free `media_files`, redacted HTTP `500`.
   - [`arcane/tests/test_ltx25_cli_http.py`](../arcane/tests/test_ltx25_cli_http.py) & [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml): **`20/20`** offline tests registered in CI + `xe2_video_l0_gemm.hpp` under `env-check --no-allowlist`.
3. **Opt-In `0-ULP` `256-GRF` OpenCL C BF16 XMX GEMM (Ready for Phase 2 MiniMax-H3 `M=19,348`):**
   - [`arcane/include/kernels/video/xe2_bf16_xmx_256grf.cl`](../arcane/include/kernels/video/xe2_bf16_xmx_256grf.cl) + embedded [`xe2_bf16_xmx_256grf_spv.hpp`](../arcane/include/kernels/video/xe2_bf16_xmx_256grf_spv.hpp) (`55,980 B` SPIR-V, `grf_count=256`, `eu_thread_count=4`, `0/0/0` spills) + [`xe2_video_l0_gemm.hpp`](../arcane/include/kernels/video/xe2_video_l0_gemm.hpp) (zero env reads, permanent `drain_failed` latch, `INT32_MAX` swizzle guard, single `bind()` inside `launch()`).
   - Caught & fixed `intel_sub_group_2d_block_read_*` `height - 1` off-by-one (`M - 1` / `N - 1` → `M` / `N`) + final-iteration `wt_nxt` uninitialized copy (`if (b + 1 < blocks)`). Logged in [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md).
   - Card-4 diagnostic (`/tmp/w58c/diag_l0_gemm`): **`0` diffs (`rel_l2=0.000e+00`, `max_abs=0.000e+00`)** across all 8 LTX 2.5 shapes + `MIXED_NO_WAIT` SYCL→L0→SYCL ordering (`38M+` BF16 elements).

## Live `arcane_ltx25` Results (`kitten-yawn`, `145f`, `256×256`, `24fps`, `48 kHz` Stereo, `TOTAL_NEW_GPU_FAULTS=0`)
| Arm | `use_l0` | `l0_cards / launches` | Stage A | Stage B | Video VAE | Audio tail | **Total Generate** | `VmHWM` | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ComfyUI `4×` (ref) | — | — | — | — | — | — | `5,241.5 ms` | — | — |
| `l0_6x` un-gated (pre-fix) | `true` | `4 / 14,880` | `3,611.2 ms` | `2,549.2 ms` | `934.0 ms` | `0.20 ms` | `7,555.4 ms` | `344.9 MiB` | `1`-row bug (`rel_l2=0.27`) |
| `l0_6x` gated (`--256grf`, `wg=1×4, swz=4`) | `true` | `4 / 680` | `1,890.0 ms` | `1,928.6 ms` | `937.7 ms` | `0.19 ms` | `5,206.6 ms` | `439.3 MiB` | **`6/6` `0-ULP` vs ESIMD** |
| `l0_4x` gated (`--256grf`, `wg=1×4, swz=4`) | `true` | `4 / 680` | `1,896.7 ms` | `1,892.7 ms` | `935.8 ms` | `0.19 ms` | `5,197.1 ms` | `358.6 MiB` | **`6/6` `0-ULP` vs `l0_6x`** |
| `esimd_6x` (`--no-256grf`) | `false` | `0 / 0` | `1,887.4 ms` | `1,862.8 ms` | `934.9 ms` | `0.19 ms` | **`5,143.4 ms`** | **`341.6 MiB`** | **`MP4_BIT_IDENTICAL`** |
| **`def_6x` (final default)** | **`false`** | `0 / 0` | **`1,887.0 ms`** | **`1,862.5 ms`** | **`941.6 ms`** | **`0.21 ms`** | **`5,150.5 ms`** | **`370.9 MiB`** | **`6/6` == `def_4x` + MP4** |
| **`def_4x` (final default)** | **`false`** | `0 / 0` | **`1,872.3 ms`** | **`1,860.5 ms`** | **`940.5 ms`** | **`0.23 ms`** | **`5,130.6 ms`** | **`385.5 MiB`** | **`6/6` == `def_6x` + MP4** |

- **Why default is `false` (128-GRF ESIMD):** At LTX 2.5's moderate `M=151..1216`, `256-GRF` (`eu_thread_count=4`) lowers EU occupancy and adds L0 dispatch overhead, finishing `+1.0–1.2%` slower E2E (`5,197–5,207 ms` vs `5,143 ms`). We keep it cleanly opt-in (`--256grf`) so Phase 2 MiniMax-H3 (`M=19,348` packed rows!) can evaluate it directly.

## Dual Independent Audits, Spill & Test Gates
- **Track B Carbon Pro (`fdf44e16`):** `3 P1s, 9 P2s` → all fixed by Kimi K3.2 Flash (`KIMI_FIX_RC=0`), zero path leaks.
- **Track A Codex Astra 6.3 (`task-128454`):** `P0=0, P1=5, P2=5` → fixed (`wt_nxt` guard + SPIR-V regen, `INT32_MAX` swizzle guard, permanent `drain_failed` latch across L0/`Ltx25PipelineModel`/`unload()`, `L0DrainGuard` in `Ltx25AvBlockRunner::run`, `std::atomic<int>` signal flag + final `check_cancel()`, strict `0xE2xx` + unique BDF validation).
- **Spill Audit (`ocloc 26.44.40734.8`, `-Wall -Wextra -Werror`, `NO_SPILL_LINES`):** `libltx25_tu.so` `13`, `libltx25_dit_tu.so` `23` (`9b541f32...`), `libltx25_video_vae_tu.so` `22`, `libltx25_upscaler_audio_tu.so` `24`, `test_ltx25_dit_prof_gpu` `19` — ALL `0/0/0`.
- **Tests & Gates:** ASan/UBSan CPU (`e2e` `243/243`, `dit` `472/472`, `model` `493/493`, `video_vae` `342/342`), Python (`test_ltx25_cli_http.py` `20/20`, `test_w22y_catalog_expansion.py` `26/26`, server suites `262/262`, `test_windows_portability_cpu` `18/18`, `test_make_release_packs_613` `5/5`, `test_build_aot_target` `5/5`, `cli/test_b70` `147/147`), `b70 video --dry-run` OK, `env-check` `--strict-allowlist` `86/0` / `--no-allowlist` `7/0`, `check-doc-links.py` `0` broken, privacy clean.
