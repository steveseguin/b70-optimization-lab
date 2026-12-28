# Wave-62 — MiniMax-H3 Intra-Pair Staggered Ping-Pong Duet (`170.87 s/clip` on `6× B70`, `1.830×` vs W60B / `2.321×` vs Legacy, `0-ULP`), Green Hygiene CI & Real-Binary `--strict-g2`

- Date: 2026-12-28 (UTC)
- Host: `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, `192 GiB` VRAM, `15 GiB` host RAM; Cards 0 & 3 at `275 W`, Cards 1, 2, 4, 5 at `230 W`)
- Toolchain: staged NEO `26.44` (`ocloc 26.44.40734.8`), canonical IEEE-754 flags (`-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wall -Wextra -Werror`)
- models: opus=W62 kimi=W62 astra=W62 carbon=W62
- playbook: no-change(reused disjoint TUs, AsyncErrorLatch quarantine, per-card host staging <= 64 MiB, IEEE-strict lockstep schedule)

## Summary

Wave-62 delivers **true 2-clip intra-pair staggered Stage-0/Stage-1 ping-pong** (`MiniMaxH3DitPipeline::denoise_pair`) for `arcane_minimax_h3 --duet`, doubling DiT utilization inside each 2-card pair with **zero new GPU kernels**, **zero extra DiT VRAM**, and **100% bit-for-bit SHA-256 identity** vs sequential `denoise()`. On `6× B70` full `50`-NFE (`960×544×124f`, real 50L TE + 50B DiT + strict FP32 VAEs + MP4), throughput jumps from **`312.699 s/clip` (Wave-60B) → `170.872 s/clip` (`1.830×` faster; `2.321×` faster than legacy PyTorch/ComfyUI `396.625 s/clip`)** with **`TOTAL_NEW_GPU_FAULTS=0`** (`dmesg 228 → 228`).

In parallel, Track B (`fbc05dc165`) fixed the hosted Linux CI blocker (`#724`), aligned LTX video HTTP/CLI contracts (`#726`, `#728`, `#730`), and shipped the schema-v2 `--strict-g2` `.ze_info` + `ocloc` stderr gate (`#707`), verified `"status": "pass"` on the real `arcane/build/arcane_minimax_h3` binary (`49/49`, `allow_unlisted: false`, pinned SHA-256).

### Disjointness
Zero edits to `b70_engine`, the 8 LLM TUs, `muse_tu.o`, `nemochonk_tu.o`, `data/ideal-profiles/`, or `data/inference-results/hardware/intel-b70-230w-20261227/` (owned by `steve-b70s`).

## Track A — MiniMax-H3 Intra-Pair Ping-Pong Duet (`Claude Opus 5.6`, audited by `Codex Astra 6.3`)

- **Files:** `arcane/src/models/minimax_h3_pipeline.hpp`, `arcane/src/models/minimax_h3_pipeline_tu.cpp`, `arcane/tools/arcane_minimax_h3.cpp`, `arcane/tests/test_minimax_h3_duet_pingpong_cpu.cpp`, `.github/workflows/repository-hygiene.yml`.
- **Design:** Per-card `host` staging buffers (`2 × 16 MiB = 32 MiB <= 64 MiB` total cap; released across all cards if any card fails to drain in `~Impl()`), reusable `minimax_h3_denoise_pair_schedule()`, lockstep 2-clip Stage-0/Stage-1 overlap with `same_layout` RoPE/row-index reuse (and heterogeneous prompt-length switching when layouts differ), `ping_pong_pairs` receipt field, and odd-job sequential fallback.
- **Audit (`Codex Astra 6.3 -s read-only`, `135,241` tokens):** `0 P0 / 1 P1 / 5 P2`. Fixed the P1 (`c->runner->quarantine()` on SYCL-only drain failure in `minimax_h3_pipeline_tu.cpp:176-182`) and 3 P2s (`step < sv.size() - 1` overflow guard in `minimax_h3_pipeline.hpp:300`, `check_cancel()` after DiT teardown & `--skip-vae` writes in `arcane_minimax_h3.cpp:1416-1440`, deterministic sync in double-exception CPU test).
- **Binary & Gates:**
  - `arcane/build/arcane_minimax_h3`: SHA-256 `9d07c4afed3455845d1a2618087d6a68cb9da8c9e43c7aa19423a98054228254`, `.src_sha256` `4a086b8f38fc3bce8b78aaade1d0a1e48ad76bfa5df1a6110ca7145edac182fc`.
  - Legacy `arcane_zeinfo.py`: `images=49, kernels=49, spills=0, private_kernels=0, thread_buffer_kernels=0`.
  - Strict `--strict-g2` (real binary, `allow_unlisted: false`, pinned `sha256`, `/tmp/w62/ocloc.log` SHA-256 `e0cb520f6b9225e7aa64d54b9166480a8d53517e176366690230aea49d7ad471`, `ocloc_exit=0`): **`"status": "pass", "failures": []`**.
  - `test_minimax_h3_duet_pingpong_cpu.cpp` (`-Wall -Wextra -Werror -ffp-contract=off`): **`28/28 PASS`**.
  - `arcane_kernel_gate.py env-check --no-allowlist minimax_h3_pipeline.hpp`: **`ok=true` (`0/0/0`)**.

### Gate 1 — `2× B70` Bit-Exactness & Overlap (`--steps 2 --skip-te --skip-vae`, heterogeneous prompts)

- Cards: `0000:03:00.0,0000:23:00.0` (`split=25`), Job 0 (`46` tokens, seed `42`) + Job 1 (`64` tokens, seed `43`).

| Arm | `ping_pong_pairs` | `dit_ms` | `total_ms` | `VmHWM` | `vram_freed_pct` | `NEW_FAULTS` |
|---|---:|---:|---:|---:|---:|---:|
| Sequential (no `--duet`) | 0 | `64,002.49` | `71,803.03` | `252.9 MiB` | `99.617%` | 0 |
| **Ping-pong (`--duet`)** | **1** | **`41,549.18`** | **`49,441.63`** | **`296.0 MiB`** | **`99.617%`** | **0** |

- **Speedup (2 steps):** **`1.5404×` DiT** (**`96.3%`** of ideal `8/5 = 1.600×` stage-half overlap), `1.4523×` total.
- **Bit-exact SHA-256 parity:** **100% identical** for BOTH jobs:
  - Job 0 video `274077adfbc165c6ce832f861ba582ac0a2d095f3f5a521fa52d2a775b7664b9`, audio `188357659b7052fea1bafddf812d181403fcb417ed9cd78fe5748c6c7174468c` — **EXACT MATCH**.
  - Job 1 video `0a160f715d70f2c9595c5c946d0cd4c37857c3366f928c9c47d8ac781795111a`, audio `aac778532d2d37edc7958dde835507d75b8d974074f36cf0dbffe178b3ee0c13` — **EXACT MATCH**.

### Gate 2 — `6× B70` Full `50`-NFE `6`-Clip `--duet` (Real TE + DiT + Strict FP32 VAEs + MP4)

- Cards: all 6 (`0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0`), 3 concurrent ping-pong pairs (`split=25`), `960×544×124f`, `46` tokens, seeds `42..47`.
- **`ok=true`, `ping_pong_pairs=3`, `l0_launches=75,000`, `VmHWM=2,399.9 MiB`, `vram_freed_pct=99.658%`, `NEW_FAULTS=0` (`dmesg 228 → 228`).**
- Timings: `load=38.25 s` (`te=4.81`, `dit=20.70`, `vae=12.74`), `te=3.28 s`, **`dit=865.28 s`** (per-clip amortized `429.58–432.62 s`), `vvae=102.41 s` (`17.07 s/clip`), `avae=4.28 s` (overlapped), `mux=10.29 s`, **`total=1,025.23 s` (`170.872 s/clip`)**.
- All 6 MP4s valid via `ffprobe` (`h264 960×544 24/1 124 frames`, `aac 32000 Hz stereo`):
  - Clip 0 (seed 42): `b8397f6630dde97637f654fce2f8330c20fa6bb2254655e48cf9d31911bd45e7`
  - Clip 1 (seed 43): `38bdde16a3774f7b56d673671e8f1d2517a26b9548783fd860e7aca5b98bbeb8`
  - Clip 2 (seed 44): `18c7d603cfad1857de737362dea1e141d5f83f2de2200fca59ea1a7103e70407`
  - Clip 3 (seed 45): `db07ae681a65029601b7c68747a8786663f76ff3db01c2f8d57051b73857357d`
  - Clip 4 (seed 46): `3f339bc2f710fae45c9cda07ffe3beae8c87a991d0c2d7a0cbebbc35fd4f2194`
  - Clip 5 (seed 47): `81f6795bc95f8a96556f76df8173d81a0cd6a673facb716e6cdebf99de60aa74`

| Comparison | Throughput (`s/clip`) | Per-clip DiT (`s`) | Speedup vs Baseline |
|---|---:|---:|---:|
| Legacy PyTorch/ComfyUI (`2×` staggered duet) | `396.625` | `~400` (staggered) | `1.000×` |
| Arcane Wave-60B (`6×`, sequential per pair) | `312.699` | `803.8–839.4` | `1.268×` |
| **Arcane Wave-62 (`6×`, intra-pair ping-pong duet)** | **`170.872`** | **`429.6–432.6`** | **`2.321×` vs Legacy / `1.830×` vs W60B** |

*(6 clips completed in `1,025.23 s` vs 3 clips in `938.10 s` in Wave-60B — **2× the clips in only `+9.3%` more wall time**.)*

## Track B — CI, Video Contracts & Blueprint G2 (`Kimi K3.2 Flash`, audited by `Carbon Pro`)

- Committed in `fbc05dc165` (+ real-binary v1.74 polish in Wave-62 Track A commit):
  - **`#724`:** Restored `test_w17c_lookup_polish_cpu.py` with `ProfStep` stub (sole failing step in `repository-hygiene.yml` run `52402918449`).
  - **`#726`, `#728`, `#730`:** Aligned LTX video HTTP/CLI validation (`eff_fps=24`, `audio_latents` in `[1, 8192]`, RGB `<= 2^29`, 4/6 unique int32 devices, Gemma BOS=`2` / `[1, 262144)` / `<= 1024`, `O_NOFOLLOW` + TOCTOU-free snapshot write for `tokens_file`, strict model-ID rejection, no fallback from unconfigured `minimax-h3` to LTX dir). Updated `test_minimax_h3_cli_http.py` fixtures (`22/22 OK`).
  - **`#707`:** Added `scan_inventory()` (schema v2) and `--strict-g2` (`--manifest`, `--ocloc-log`, `--ocloc-exit`) in `arcane/tests/arcane_zeinfo.py` + `arcane/tests/test_arcane_zeinfo_g2.py` (`11/11 OK` incl. legacy tests). Fixed all 4 Carbon Pro P1s (per-image `allow_unlisted=False`, fail-closed `per_thread_memory_buffers`, manifest `sha256` pin check, confirmed-fail precedence). Real NEO 26.44 `.ze_info` v1.74 omits zero-valued `spill`/`private`/`scratch` keys; default `--strict-g2` accepts those when `simd_size > 0` while opt-in `require_explicit_zero_counters: true` enforces explicit zero keys.
- Tests: `test_w17c_lookup_polish_cpu.py` OK, `test_ltx25_cli_http` + `cli.test_b70` + `test_arcane_zeinfo_g2` + `test_arcane_zeinfo_cpu` **188/188 OK**, `test_minimax_h3_cli_http` **22/22 OK**, `env-check --strict-allowlist` **88/0/0**.

## Carbon Pro Wave-63 Scout Recommendations

1. **MiniMax-H3 Opt-in BF16/FP16 Video VAE** (separate binary, 100% disjoint from `steve-b70s`): `vvae` is now `10.0%` of `6×` duet wall (`102.4 s / 1,025.2 s`, `17.07 s/clip`; `~22%` on `2×`). An opt-in XMX BF16/FP16 VAE targets `~5–7×` VAE speedup (`~8–10%` E2E on `6×`, `~18%` on `2×`), preserving strict FP32 as default.
2. **`#700` Qwen4 `DBlaze-V4` vs `DBlaze-FT` vs `RadixArk` Qualification** (`1×`/`4×` B70, disjoint; pending Rule 5 provenance verification + exact `config.json` schema match).
3. **Qwen4 `0-ULP` HC `combine+norm+pack` Fusion** (`qwen4_tu.o`, disjoint; `~1.5–4.0%` `c=8` decode opportunity).
4. **Blueprint Pilot #2 note:** `xetile16_v0` already graduated to `@status: stable` in Wave-51 (`docs/intel-xe-kernel-blueprint.md:161-162` is stale).
