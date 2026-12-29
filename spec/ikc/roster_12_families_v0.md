<!-- SPDX-License-Identifier: MIT-0 -->
# IKC Phase 0c — Frozen 12-Family Roster (`roster_12_families_v0`)

- **Schema:** `ikc-roster-12-families-v0` · **As of:** `2026-12-29` · **Source commit:** `6915df979836e0d4c73dd9d4f3f1c058c58a6634`
- **Machine-readable roster:** [`spec/ikc/roster_12_families_v0.json`](roster_12_families_v0.json)
- **Companion baseline runner:** `/tmp/ikc0c/bench_phase0c_baselines.py` (Python 3 stdlib, `systemd-run --user --scope` execution)
- **Ledger model:** `11/12` families runnable on this 6-card host plus `1/12` (`nemochonk`) pinned to a prior `steve-b70s` receipt with `status = host_ram_unavailable_on_6card_lab`.

## 1. Exact Host / Driver / Compiler / Binary Provenance (copied verbatim from `/tmp/ikc0c/provenance.json`)

| Field | Value |
|---|---|
| Capture time (UTC) | `2026-12-29T08:10:29.310985+00:00` |
| Host | `steve-TURIND8-2L2T` (6× Intel Arc Pro B70, Level-Zero `1.15.38646+7`) |
| Kernel / CPU | `7.0.0-38-generic` · AMD EPYC 9015 8-Core (`nproc=8`) |
| Git HEAD | `6915df979836e0d4c73dd9d4f3f1c058c58a6634` |
| System driver packages | `intel-opencl-icd=26.22.38646.7-1~24.04~ppa1`, `libze-intel-gpu-dev=26.22.38646.7-1~24.04~ppa1`, `libze-intel-gpu-raytracing=1.2.4-2~24.04~ppa3`, `libze-intel-gpu1=26.22.38646.7-1~24.04~ppa1`, `libze1:amd64=1.28.6-1~24.04~ppa1` |
| Staged NEO `26.44` debs (driver under test for NEO `40734` gap) | `intel-igc-core-2_2.43.9+23453`, `intel-igc-opencl-2_2.43.9+23453`, `intel-ocloc_26.44.40734.8-0`, `intel-opencl-icd_26.44.40734.8-0`, `libigdgmm12_22.10.2`, `libze-dev_1.36.0+u24.04`, `libze-intel-gpu1_26.44.40734.8-0`, `libze1_1.36.0+u24.04` (all `amd64`) |
| Compiler (`icpx`) | `Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724)` |
| `ocloc` (system / staged) | `26.22.38646.7` / `26.44.40734.8` |
| Pre-existing fault baseline | `journalctl -k -b` matching count `189` (any **new** positive delta aborts) |
| `b70_engine` | `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`293,355,536` B, SHA-256 `ccea4674c4e8e3b3ed05aec0b21891987b44e7a6e4a64e9f401e9944e320bfee`) |
| `arcane_ltx25` | `/home/steve/b70-optimization-lab/arcane/build/arcane_ltx25` (`2,801,864` B, SHA-256 `b5f584fbcaa7dfc58d1f355d5853ad85833af7751c60ee38e50b4a79ca38112b`) |
| `arcane_minimax_h3` | `/home/steve/b70-optimization-lab/arcane/build/arcane_minimax_h3` (`2,919,232` B, SHA-256 `cdc3ee895e7e530c0172de5c5f0b4801e8d49c63ff335dce2ae97a956b1635ef`) |
| `arcane_tokenizer` | `/home/steve/b70-optimization-lab/arcane/build/arcane_tokenizer` (`353,376` B, SHA-256 `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24`) |

## 2. Frozen 12-Family Roster

All 9 LLM arms run one-shot CLI mode on `b70_engine` (not `--serve`) with `--temp 0 --seed 42 --slots 1 --ctx 8192 --gen 64 --prompt "The capital of France is"` and real flags verified against `arcane/tools/b70_engine.cpp`. `Lossless` flags include explicit `--kv f16` (full 16-bit KV, greedy). Video baselines keep Text Encoder (TE) timings strictly separate from DiT and VAE timings.

| # | Family ID | Model / Quant (verified on disk) | Extra model flags | Cards / topology | Engine | Lossless ledger arm (`lossless_ledger`) | Opt-In ledger arm (`optin_ledger`) | License / notes |
|---:|---|---|---|---|---|---|---|---|
| 1 | `qwen4` | `/mnt/fast-ai/llm-models/Qwen4-35B-A3B-XeBit4` | `--dflash /mnt/fast-ai/llm-models/DBlaze-FT-Qwen4-35B-A3B` | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED`, implicit `kv=q8_0`) | — |
| 2 | `muse_glimmer` | `/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `--draft /mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced --kv q8_0` (`BOUNDED/LOSSY`) | Opt-In uses explicit Q8_0 KV |
| 3 | `deepseek41` | `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` | `--ple /mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file --draft /mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | `--cards 0,1,2,3,4,5` (6× EP6) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED`, XMX dense prefill, `kv=f16`) | — |
| 4 | `inkling2` | `/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf` | `--draft /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf` | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED/LOSSY`, keeps `kv=f16`) | — |
| 5 | `gemma4` | `/media/steve/3TB GREEN HDD/archive-fast-ai-20261218/gemma4-26b-a4b-it-q8-gguf/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` | — | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED/LOSSY`, implicit `kv=q8_0`) | Mounted path has a space (`3TB GREEN HDD`); `/mnt/fast-ai` symlink uses underscore (`3TB_GREEN_HDD`) |
| 6 | `qwen35` | `/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf` | `--draft /mnt/fast-ai/llm-models/qwen3.8-27b-gguf/mtp-Qwen3.8-27B-Q8_0.gguf` | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED/LOSSY`, implicit `kv=q8_0`) | Qwen3.8-27B GGUF (`qwen35` engine arch) |
| 7 | `lfm3` | `/mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-Q8_0.gguf` | `--draft /mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-DSpark-F16.gguf` | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED/LOSSY`, implicit `kv=q8_0`) | `lfm1.0 (non-OSS)` |
| 8 | `dense` | `/media/steve/extended-ssd/llm-models/canary-bench/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf` | — | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED/LOSSY`, implicit `kv=q8_0`) | — |
| 9 | `mla_moe` | `/media/steve/extended-ssd/llm-models/migrated-bench/GLM-4.7-Flash-UD-Q4_K_XL.gguf` | — | `--card 4` (1× B70) | `b70_engine` | `--mode lossless --kv f16` (`EXACT`) | `--mode balanced` (`BOUNDED/LOSSY`, implicit `kv=q8_0`) | GLM-4.7-Flash (`glm4moelite`) |
| 10 | `ltx25` | `/mnt/fast-ai/llm-models/Lightricks--LTX-2.5` | `--model-dir … --tokens-file <f> --devices 0,1,2,3 --width 256 --height 256 --frames 145 --fps 24 --seed 42` (TE separated from DiT+VAE) | devices `0,1,2,3` (4× B70) | `arcane_ltx25` | `--no-256grf` (canonical 128-GRF ESIMD, `EXACT` `0-ULP` default) | `--256grf` (opt-in 256-GRF OpenCL C, also `0-ULP` in wave58c) | DiT = `stage_a_ms` + `upscale_handoff_ms` + `stage_b_ms`; Video VAE = `video_vae_ms`; TE = `text_encode_ms` |
| 11 | `minimax_h3` | `/mnt/fast-ai/llm-models/minimax-h3-comfy` | `--model-dir … --vae-dir /mnt/fast-ai/llm-models/minimax-h3 --tokens-file <f> --cards 0000:03:00.0,0000:23:00.0 --steps 2 --width 960 --height 544 --frames 124 --seed 42` (TE separated from DiT+VAE) | `0000:03:00.0,0000:23:00.0` (2× B70) | `arcane_minimax_h3` | Canonical FP32 Video VAE (default flags) (`EXACT` FP32 VAE) | `--vae-bf16` (`LOSSY`, pixels differ) | TE = `te_ms`; DiT = `dit_ms` (`2` steps); VAE = `vvae_ms` + `avae_ms` |
| 12 | `nemochonk` | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` | `status = host_ram_unavailable_on_6card_lab` — **never loaded on this host** | pinned `1×` card 0 on `steve-b70s` | `b70_engine` (pinned receipt) | Pinned `--mode lossless --kv f16` receipt (see §3) | Not pinned / not measured here (`null`, excluded from Opt-In means) | Host-RAM MXFP4 expert offload incompatible with 15 GiB RAM on 6-card lab |

### NemoChonk Pinned Receipt (verbatim provenance from `results/nemochonk-1x-wave7.md` + `.json`)

- **Receipt files:** `results/nemochonk-1x-wave7.json` and `results/nemochonk-1x-wave7.md` (Wave-NC7, `2026-12-28` UTC).
- **Pinned host / device / driver:** `steve-b70s` (`1× Intel Arc Pro B70`, `32 GiB` GDDR6, Card 0 `0000:43:00.0`), `Linux 7.0.0-56-generic` (`xe` kernel driver; userspace NEO/ICD package versions are not stated in the Wave-NC7 receipt). Receipt `git_head = dc8310c97c900eb8a3d1bc3687b61a368394420b`, binary SHA-256 `9d4a726d491de2ba75f69a06079d88c4522bbf98de92fa2422284ab2369a8dff`.
- **Hygiene:** `WAVE_NC7_PASS=1`, `TOTAL_NEW_GPU_FAULTS=0` (`journal 4531 → 4531`, `32/32` warm_os_cache runs), VRAM `29.39 GiB`, all runs `--mode lossless --kv f16`.
- **`warm_os_cache` Multi-Prompt ABBA (`PREWARM=0`, never mixed with `PREWARM=ram`):**
  - `golden_france` (gen 32): decode `32.28 → 33.56 tok/s` (`arm0` NC6 base → `arm1` NC7 defaults; `1.0397×`), prefill `12.00 → 12.05 tok/s`, golden token SHA-256 `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`.
  - `ood_code` (gen 128): decode `47.30 → 48.65 tok/s` (`1.0286×`), prefill `21.40 → 22.15 tok/s`.
  - `ood_math` (gen 128): decode `66.25 → 66.55 tok/s` (`1.0046×`), prefill `31.55 → 31.45 tok/s`.
  - `ood_prose` (gen 128): decode `48.46 → 52.75 tok/s` (`1.0884×`), prefill `23.55 → 26.05 tok/s`.
  - `ctx32768_smoke`: `33.29 tok/s` at `29.39 GiB`.
- **Separate `PREWARM=ram` (`direct_dma=1`, gen 128) smokes (never mixed into ABBA means):** `R0_nc6_base` `65.9 tok/s` (prefill `17.8`, load `150.97 s`) vs `R1_nc7_def` `68.68 tok/s` (prefill `18.9`, load `253.7 s`) = `1.0422×` (`+4.22%`), identical `steps=49`, `acc=78/146`, `2.59 tok/step`, `cache_slots=7116`, `hit=85.02%`, `h2d=17451.6 MiB`, token SHA `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`. Profiled `R2_nc7_prof_gen32` (`B70_PROF=1`) decoded `39.86 tok/s` (`17.3` prefill tok/s) — diagnostic only.

## 3. Accounting & Ledger Rules (binding)

1. **`T_total_dev` denominator completeness:** `T_total_dev` is total device step time and **includes collective waits** (TP allreduce / `tp_sync` stalls), **H2D staging** (including host-staged expert/draft/page transfers), and **every demoted model-local header** (`demote-to-model-src` kernels stay inside `T_total_dev`, never removed to inflate contracted shares).
2. **Explicit unattributed gap column:** Every ledger row carries `unattributed_gap_ms_step` (from `B70_PROF` `idle_gaps` / `span − busy` accounting) alongside `collective_waits_ms_step` (`tp_sync`) and `h2d_staging` bucket fields so residual time is never hidden.
3. **`native_fallback` handling:** `native_fallback` is **excluded from `S_g2_passed`** and **reported separately** (`native_fallback_ms_step`, `native_fallback_share`). Fallback on `fail` or `inconclusive` is never counted as `pass`. Phase 2 targets: `S_contracted >= 90%` (decode/DiT) or `>= 85%` (prefill/VAE); `S_g2_passed >= 85%` of contracted time excluding `native_fallback`. Baseline runs record wall/stage profiles only and leave `S_g2_passed = null` until header-level G2 bucket bindings exist (never fabricated).
4. **Lossless vs Opt-In strict separation:** `lossless_ledger` holds **only Lossless `EXACT` runs on full 16-bit (`f16`) KV** for LLMs (plus the canonical reference arms of video pipelines, labeled by their true precision). Compressed KV (`q8_0`/`fp4`), `--mode balanced`/`speed`, or `--vae-bf16` appear **only** in `optin_ledger` (`BOUNDED`/`LOSSY`) and never contaminate Lossless EXACT claims or token-hash parity.
5. **Timing & profiling order:** For every runnable `(family, arm)`, `B70_PROF=0` runs **first** in a fresh process (true wall `tok/s`, `ms/step`, greedy `TOKENS` SHA-256 using lab convention `sha256("TOKENS " + csv)`), and `B70_PROF=1` runs **second** in a fresh process (bucket breakdown only, never a speed headline; raw profile tail saved under `--work-dir`).
6. **Execution & safety gates:** Every live run goes through `systemd-run --user --scope -- timeout <sec> <cmd>` under oneAPI `setvars.sh` environment. Before each run, an idle-GPU preflight scans `/proc/<pid>/comm` and `cmdline` for `b70_engine`, `arcane_ltx25`, `arcane_minimax_h3` (never `pgrep -x` on truncated names, never `pkill -f`) and aborts if another engine process is active. `journalctl -k -b` fault counts are taken before and after; any positive delta aborts immediately and accumulates `TOTAL_NEW_GPU_FAULTS`. No model server is left running.
