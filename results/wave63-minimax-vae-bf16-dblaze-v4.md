# Wave-63 — MiniMax-H3 Opt-In `--vae-bf16` (`2.55×` `2×` / `2.15×` `6×` VAE, `66.14 dB` PSNR), `#700` `DBlaze-V4` Qualification & Release Tag Guard (`#731`)

- Date: 2026-12-28 (UTC)
- Host: `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, `192 GiB` VRAM, `15 GiB` host RAM; Cards 0 & 3 at `275 W`, Cards 1, 2, 4, 5 at `230 W`)
- Toolchain: staged NEO `26.44` (`ocloc 26.44.40734.8`), canonical IEEE-754 flags (`-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wall -Wextra -Werror`)
- models: opus=W63 kimi=W63 astra=W63 carbon=W63
- playbook: no-change(reused xe2_video_ops mixed RowMajor/Vnni16 XMX layout, strict FP32 default + opt-in BF16 VAE, ARCANE_CHECK_TAG strict tag dereference)

## Summary

Wave-63 ships three high-value deliverables with **`TOTAL_NEW_GPU_FAULTS=0`** across every run and zero edits to `steve-b70s`'s `muse_tu.o`, `nemochonk_tu.o`, `b70_engine` LLM TUs, or `data/ideal-profiles/`:

1. **MiniMax-H3 opt-in `--vae-bf16` (strict FP32 remains default):** cuts Video VAE weights **`9.028 → 4.527 GiB` (`-49.9%`)** and accelerates Video VAE decode **`2.548×`** on `2× B70` (`38,288.3 → 15,026.7 ms`, total `89,994.8 → 67,609.7 ms`, **`1.331×`**) and **`2.15×`** on `6× B70 --duet` (`17.07 → 7.93 s/clip`) at **`PSNR = 66.14 dB`**, **`SSIM = 0.999778`**, **`rel_l2 = 6.402e-4`**, `max |ΔRGB| = 2/255`, and 100% bit-exact DiT latents & audio WAV parity.
2. **`#700` Qwen4 `DBlaze-V4` qualification (`1× XeBit4`, `1× UD-Q4_K_XL`, `4× XeBit4`):** 100% greedy and seeded-sampling parity across all three drafters (`NEW_FAULTS=0`, `dmesg 190 → 190`). Because `DBlaze-V4` does **not** clearly beat `DBlaze-FT` (`+0.49%` on `1× XeBit4`, `-1.24%` on `1× UD-Q4_K_XL`, `-2.93%` on `4× XeBit4`), we keep **`DBlaze-FT` as default** and add **`dblaze-v4`** as an **explicit opt-in** companion in `cli/b70_cli/catalog.py`.
3. **Blueprint & release-provenance hardening (`#731`):** synced `docs/intel-xe-kernel-blueprint.md` Section 8 (`0` broken links) and hardened `arcane/scripts/make-release.sh` with `ARCANE_CHECK_TAG` strict `refs/tags/<tag>^{commit} == COMMIT_FULL` enforcement ahead of publishing `arcane-v2.7.1-universal`.

## Track A — MiniMax-H3 Opt-In `--vae-bf16` (`Claude Opus 5.6`, audited by `Codex Astra 6.3` & `Carbon Pro`)

- **Files:** `arcane/src/models/minimax_h3_video_vae.{hpp,tu.cpp}`, `arcane/tools/arcane_minimax_h3.cpp`, `cli/b70_cli/main.py`, `arcane/serve/universal_server.py`, `arcane/tests/test_minimax_h3_vae_cpu.cpp`, `arcane/tests/test_minimax_h3_cli_http.py`.
- **Design:** Mixed optimal XMX layout from `xe2_video_ops.hpp` (`ff0` `RowMajor` `95.4 TF/s`, `Q/K/V/O` `Vnni16` `75.7 TF/s`, `ff2` `Vnni16` `91.8 TF/s`; `32 MiB` temp pack buffer freed after load; norms/RoPE/FA/GLU/LayerScale/conv/stitching stay FP32; zero `getenv()`). Default `bf16_gemm = false` leaves strict FP32 path bit-for-bit unchanged.
- **Audits:** Codex Astra 6.3 (`0 P0 / 0 P1 / 2 P2`; fixed `cfg.validate()` at top of `video_vae_check_bf16_gemm()`); Carbon Pro Python audit `CLEAN`.
- **Binary & Gates:**
  - `arcane/build/arcane_minimax_h3` SHA-256: `2e04ac0172298db8ae632f99a5b6f1e166d545bb50ba01fa64d52c1d5215e565` (`.src_sha256`: `eb6e4014c9ffc51b38a41ebc5cb3a2b327db6f195b6813fa2977a65dd560f706`).
  - Legacy `arcane_zeinfo.py`: **`56/56`** images/kernels, **`0/0/0`** spills/priv/tb.
  - Real-binary `--strict-g2`: **`"status": "pass", "failures": []`** (`ocloc.log` SHA-256 `01e5cadfdd591f2636b9b683107e923a5c4517f72c295965c849000de4d4a616`, `ocloc_exit=0`).
  - Host tests: `test_minimax_h3_vae_cpu` ASan/UBSan **`12,195` checks PASS**, `test_minimax_h3_cli_http` + `test_ltx25_cli_http` **`54/54 OK`**, `test_universal_server.py` **`204/204 OK`**, `env-check --strict-allowlist` **`88` scanned, `0` violations, `0` stale**.

### Gate 1 — Live GPU (`NEW_FAULTS=0`, `dmesg 228 → 228`)

| Config (`960×544×124f`, `--steps 2`) | `vae_load` | `vvae` | `avae` | `total` | `VmHWM` | `freed` |
|---|---:|---:|---:|---:|---:|---:|
| `2× B70` strict FP32 (default) | `3,859.8 ms` | `38,288.3 ms` | `691.7 ms` | `89,994.8 ms` | `2,033.7 MiB` | `99.660%` |
| **`2× B70` `--vae-bf16`** | `4,774.9 ms` | **`15,026.7 ms` (`2.548×`)** | `693.3 ms` | **`67,609.7 ms` (`1.331×`)** | `1,950.2 MiB` | `99.660%` |
| **`6× B70` `--duet --vae-bf16` (6 clips)** | `14,170.0 ms` | **`47,581.2 ms` (`7.93 s/clip`, `2.15×` vs W62 `17.07 s/clip`)** | `4,157.3 ms` | `149,662.6 ms` | `2,427.0 MiB` | `99.658%` |

- **Pixel quality (`2× B70`, all `194,273,280` RGB bytes across 124 frames):** `PSNR = 66.14 dB` (ffmpeg `r:66.16 g:66.42 b:65.86`, min frame `65.66 dB`), `SSIM = 0.999778` (`36.53 dB`), `rel_l2 = 6.40231e-04`, `mean |ΔRGB| = 0.016`, `p99 = 1`, `max = 2 / 255`.
- **Exact parity:** `video_latents`, `audio_latents`, and `wav` SHA-256 identical between FP32 and BF16 (`2bce1c3f…2cb3`, `046ebb65…249c`, `0595bd90…5e23`); `6× --duet` Clip 0 matches `2×` BF16 across all 5 SHA-256 hashes (including `rgb24` and `mp4`), `ping_pong_pairs=3`, `dit=41.93 s`.

## Gate 2 — `#700` Qwen4 `DBlaze-V4` Qualification (`NEW_FAULTS=0`, `dmesg 190 → 190`)

- **Provenance:** `nxtlvltech/Qwen4-35B-A3B-B-Line-DBlaze-V4` (`Apache-2.0`, rev `99772ed0c7b45cf7c1a4cced3c1a8891c884301b`), `config.json` (`2,098 B`, `732f6d6f…37ba`), `model.safetensors` (`790,326,352 B`, `9cc406cf…240c`). Identical `DFlash2DraftModel` contract to `DBlaze-FT`/`RadixArk` (`target_layer_ids: [19, 23, 27, 31, 35]`, `block_size: 8`, `mask_token_id: 248077`, `selector_rank: 256`, `selector_top_k: 16`) except `num_target_layers: 40` and integer `rope_theta: 10000000`.
- **Protocol:** `--mode lossless --kv f16 --ctx 8192 --slots 1 --spec 7 --mtp 0`, `A0=spec0 / B0=drafter / B1=drafter / A1=spec0` fresh processes, 6 prompts (`code`, `math`, `prose`, `agent_tools`, `sample_code`, `sample_prose`), `max_tokens=256`. **100% greedy and seeded-sampling parity on every arm.**

| Target | `RadixArk` (AL / vs `spec0`) | `DBlaze-FT` (AL / vs `spec0`) | `DBlaze-V4` (AL / vs `spec0`) | V4 vs FT | V4 vs RA |
|---|---:|---:|---:|---:|---:|
| **`1× B70 XeBit4`** | `268.58` (`3.18` / `+69.91%`) | `267.34` (`3.15` / `+68.89%`) | **`268.64`** (`3.19` / `+67.45%`) | `+0.49%` | `+0.02%` |
| **`1× B70 UD-Q4_K_XL`** | `218.57` (`3.56` / `+73.72%`) | **`224.21`** (`3.64` / `+78.07%`) | `221.44` (`3.56` / `+74.41%`) | **`-1.24%`** | `+1.32%` |
| **`4× B70 XeBit4`** | `427.08` (`3.25` / `+90.94%`) | **`428.77`** (`3.25` / `+88.32%`) | `416.20` (`3.20` / `+82.14%`) | **`-2.93%`** | **`-2.55%`** |

- **Decision:** Keep **`DBlaze-FT` as default** and expose **`dblaze-v4`** (alias `dblaze_v4`) strictly as an **opt-in** companion in `cli/b70_cli/catalog.py` (with `find_qwen4_dflash_dirs` tie-breaker ensuring V4 never steals default from FT). Note `DBlaze-V4` won `sample_code` on `1× UD-Q4_K_XL` (`+5.25%` vs FT, `247.04` vs `234.72 tok/s`) and edged FT on `1× XeBit4` in acceptance length (`3.19` vs `3.15`, 5/6 prompts).

## Track B — Blueprint & Release Tag Guard (`Kimi K3.2 Flash`, audited by `Carbon Pro`)

- `docs/intel-xe-kernel-blueprint.md`: Section 8 synced (`0` broken links).
- `arcane/scripts/make-release.sh`: `ARCANE_CHECK_TAG` strict `refs/tags/<tag>^{commit} == COMMIT_FULL` gate (`#731`) + `VERSION="v2.7.1-universal"`.
