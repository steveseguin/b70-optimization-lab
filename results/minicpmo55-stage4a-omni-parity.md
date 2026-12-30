# MiniCPM-o 5.5 Stage 4A — Vision (`minicpmo5`) + Audio (`whisper`) Encoders & End-to-End Omni Parity

- **Date:** 2026-12-30 (UTC)
- **Waves:** `Wave-75M4A1` (standalone encoders + Card-4 parity) + `Wave-75M4A2` (end-to-end `Qwen35Graph` / `b70_engine` integration)
- **models:** `opus=W75M4A2 kimi=W75M4A2 astra=W75M4A2 carbon=W75M4A2`
- **playbook:** `docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md`
- **Hardware:** `1× Intel Arc Pro B70` (Card 4, `0000:a3:00.0`, `BMG-G31`, `32 GiB`), `icpx 2026.1.1`, staged `NEO 26.44` (`ocloc 26.44.40734.8`, `IGC 2.43.9`)
- **Oracle:** `OpenBMB/llama.cpp-omni` (`0f7114f0`, `/mnt/fast-ai/ext/mco55-oracle-0f7114f0/mm_fixtures/`)
- **Installed Binary SHA-256:** `b067f9aa0c6e0a71940b1d6ca70468e4c5117bdb178093f577e7411621a5d36d` (dual-installed identically in `/tmp/b70-engine-build/b70_engine`, `arcane/build/b70_engine`, `/home/steve/.local/bin/b70_engine`)
- **Paired JSON:** [`results/minicpmo55-stage4a-omni-parity.json`](minicpmo55-stage4a-omni-parity.json) (**machine receipt verdict: `passed=false`**; see Section 3 failed cosine gates below — original thresholds preserved per `#785`)

## 1. Gates & Hygiene

| Gate | Result |
|---|---|
| `arcane_kernel_gate.py env-check --no-allowlist` | **`66/0/0/0/0`** (`ok=true`) — zero `getenv()`/`env_*()` in `minicpmo_vision.hpp`, `minicpmo_audio.hpp`, or `arcane/include/kernels/` |
| CPU Tests | `test_minicpmo55_stage2_cpu.py`: **`9/9 OK`** · `test_minicpmo55_stage3c_cpu.py`: **`6/6 OK`** · `test_minicpmo55_stage4a_cpu.py`: **`11/11 OK`** |
| Standalone `.ze_info` | Vision (`20` kernels): **`0/0/0`** · Audio (`16` kernels): **`0/0/0`** |
| Unified `.ze_info --baseline` | `images=72 (+0)`, `kernels=6445 (+14)`, **`spills=6 (+0)`**, **`private_kernels=19 (+0)`**, **`thread_buffer_kernels=31 (+0)`**, `new_or_changed=[]` |
| GPU Driver Faults (`journalctl -k -b`) | **`TOTAL_NEW_GPU_FAULTS=0`** |
| `131K` VRAM Admission (`--ctx 131072 --kv f16 --vision --audio`) | **`24.19 GiB / 32 GiB`** (`+1.80 GiB` over `22.38 GiB` text-only, leaving **`~7.81 GiB` free** for Stage 4B TTS + `token2wav`) |

## 2. Standalone Card-4 Encoder Parity (`Wave-75M4A1`)

| Encoder | VRAM | Mode | Input | `cos` | `max_abs` | Latency | Pass |
|---|---:|---|---|---:|---:|---:|---|
| `minicpmo_vision.hpp` | `1,159.66 MiB` | CPU preproc | `img_448` / `img_896` (5 chunks) | `1.00000000` | `1.19e-7` | `0.78 ms` / `14.46 ms` | `6/6` |
| `minicpmo_vision.hpp` | `1,159.66 MiB` | Lossless (2P) | `vis_448` (`[64, 2048]`) | **`0.99999855`** | `0.00161` | `23.60 ms` | PASS |
| `minicpmo_vision.hpp` | `1,159.66 MiB` | Balanced (1P) | `vis_448` (`[64, 2048]`) | **`0.99999788`** | `0.00211` | `19.87 ms` | PASS |
| `minicpmo_vision.hpp` | `1,159.66 MiB` | Lossless (2P) | `vis_896` (`5× [63, 2048]`) | **`0.9999926..0.9999993`** | `0.00106..0.00596` | `~113 ms` total | `10/10` |
| `minicpmo_vision.hpp` | `1,159.66 MiB` | Balanced (1P) | `vis_896` (`5× [63, 2048]`) | **`0.9999935..0.9999989`** | `0.00135..0.00534` | `113.11 ms` total | `10/10` |
| `minicpmo_audio.hpp` | `687.38 MiB` | CPU log-mel | `audio_speech.wav` (`[80, 400]`) | `1.00000000` | `3.41e-5` | — | PASS |
| `minicpmo_audio.hpp` | `687.38 MiB` | Lossless (2P) | `encode_mel` (`[40, 2048]`) | **`0.99999997`** | `0.000408` | `15.55 ms` | PASS |
| `minicpmo_audio.hpp` | `687.38 MiB` | Balanced (1P) | `encode_mel` (`[40, 2048]`) | **`0.99999994`** | `0.000356` | **`7.98 ms` (`>500×` RT)** | PASS |
| `minicpmo_audio.hpp` | `687.38 MiB` | Lossless (2P) | `encode_wav` (`4.00s` WAV) | **`0.99999997`** | `0.000143` | `15.59 ms` | PASS |
| `minicpmo_audio.hpp` | `687.38 MiB` | Balanced (1P) | `encode_wav` (`4.00s` WAV) | **`0.99999995`** | `0.000181` | `12.69 ms` | PASS |

*(Combined standalone encoder VRAM: `1,847.05 MiB` / `1.80 GiB`.)*

## 3. End-to-End Card-4 Omni Parity (`Wave-75M4A2`) — Machine Receipt `passed=false` (`#785`)

Simplex framing (`1D` sequential positions; `mrope_on_=false` forced when attaching `clip.projector_type == "minicpmo5"`):

| Mode | Case | Prompt Tok | Top-1 (Got/Oracle) | Required `cos` | Logit `cos` | Hidden `cos` | `top16` Overlap | Exact Token-ID Match | Cosine Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Lossless | `case_vis_448` | `91` | **`760 / 760`** | `>= 0.999` | **`0.999705`** | **`0.999704`** | `15/16` | **`64 / 64` (100%)** | **PASS** |
| Lossless | `case_vis_896` *(crosses 256 chunk)* | `352` | **`8160 / 8160`** | `>= 0.999` | **`0.999153`** | **`0.999076`** | **`16/16`** | **`64 / 64` (100%)** | **PASS** |
| Lossless | `case_aud` | `69` | **`760 / 760`** | `>= 0.999` | `0.999086` | **`0.998466 < 0.999`** | **`16/16`** | **`36 / 36` (100%, incl. `<\|tts_eos\|><\|im_end\|>`)** | **FAIL** |
| Lossless | `case_omni` *(img + audio)* | `136` | **`760 / 760`** | `>= 0.999` | **`0.988154 < 0.999`** | **`0.985801 < 0.999`** | `15/16` | **`60 / 60` (100%, incl. `<\|tts_eos\|><\|im_end\|>`)** | **FAIL** |
| Balanced | `case_vis_448` | `91` | **`760 / 760`** | `>= 0.995` | `0.999651` | `0.999658` | `15/16` | `64 / 64` | **PASS** |
| Balanced | `case_vis_896` | `352` | **`8160 / 8160`** | `>= 0.995` | `0.999365` | `0.999439` | `16/16` | `64 / 64` | **PASS** |
| Balanced | `case_aud` | `69` | **`760 / 760`** | `>= 0.995` | `0.998251` | `0.996959` | `16/16` | `17 / 36` *(37 vs 36 IDs, 17-prefix)* | **PASS** |
| Balanced | `case_omni` | `136` | **`760 / 760`** | `>= 0.995` | **`0.988136 < 0.995`** | **`0.985291 < 0.995`** | `16/16` | `57 / 60` *(85 vs 60 IDs, 57-prefix)* | **FAIL** |

- **Overall Stage 4A machine verdict (`#785`):** **`passed=false`** in [`results/minicpmo55-stage4a-omni-parity.json`](minicpmo55-stage4a-omni-parity.json) — three sections fail their strict tensor cosine gates (`lossless`: `case_aud` hidden `0.998466 < 0.999` and `case_omni` logits `0.988154` / hidden `0.985801 < 0.999`; `balanced`: `case_omni` logits `0.988136` / hidden `0.985291 < 0.995`; `edge_audio_only`: `case_aud` hidden `0.998466 < 0.999`). Original thresholds (`0.999` Lossless / `0.995` Balanced) are preserved unmodified; overall Stage 4A parity gate is **NOT** labeled PASS.
- **Lossless generation parity (separate from strict tensor cosine):** **`224 / 224` (`100%`) bit-exact generated tokens** matching `llama.cpp-omni` (`0f7114f0`) across all 4 cases (`vis_448`, `vis_896`, `aud`, `omni`, including EOS).
- **Hypothesis for `case_omni` `l.cos=0.988154 / e.cos=0.985801` (not yet causally isolated):** Both standalone encoders match upstream to `cos >= 0.999993` (Vision) and `>= 0.99999994` (Audio). Splitting `case_omni` across `136`, `128+8`, `64+64+8`, and `127+9` in Arcane gives similar `l.cos=0.9877–0.9882 / e.cos=0.9858–0.9859`. Read-only inspection of `gen_mm_oracle.cpp:942-953` shows the oracle feeds `case_omni` as **10 fragmented micro-batches** (`[3, 1, 1, 64, 1, 1, 40, 1, 15, 9]`) under `ggml`'s `Q8_1` activation quantization, whereas Arcane evaluates a single FP32-exact `M=136` pass. Top-5 ordering matches identically (`[760, 40, 623, 1919, 3710]`) and all `60/60` Lossless generated tokens match identically; causal isolation against a matched-chunking/matched-activation reference remains an open `#785` follow-up.
- **Edge & serve-protocol checks (protocol/capability assertions PASS; `edge_audio_only` cosine gate FAIL):**
  - `@@CAP vision=1 audio=1` (both attached), `@@IMG 0` (`64` rows, `0.095s`, `chunks=64`), `@@IMG 1` (`315` rows, `chunks=63,63,63,63,63`), `@@AUD 0` (`40` rows, `0.082s`), cache hits, key collision refusal, live `O mode 1` stale refusal (`picture-mode-stale`) and re-register.
  - **Audio-only** (`--audio` without `--vision`): protocol PASS (`vision=0 audio=1`, `I -> @@ERR no_vision`, `case_aud` `top1=760`, `36/36` exact IDs); **`edge_audio_only` section cosine gate FAIL (`hidden_cos=0.998466 < 0.999`)**.
  - **Vision-only** (`--vision` without `--audio`): **PASS** (`vision=1 audio=0`, `A -> @@ERR no_audio`, `case_vis_448` `top1=760`, `64/64` exact, `l.cos=0.999705 / e.cos=0.999704`).

## 4. Dual Read-Only Audits & Fixes Applied

- **Wave-75M4A1 (standalone headers + CPU test):**
  - Gemini 4 Carbon Pro (`2a0ab3f8`): `PASS (0 P0, 0 P1, 8 P2)`.
  - Codex Astra 6.3 `xhigh` (`task-137060`): `FAIL (0 P0, 4 P1, 8 P2)` → all 4 P1s and all in-scope P2s folded (bounded typed GGUF KV walk, `q.memcpy + q.wait_and_throw()` for `discard_events` safety, WAV file/sample caps before alloc, reject non-16 kHz WAVs to avoid silent aliasing, `ResizeAxis::apply` pointer-UB fix, full 16-byte extensible WAV GUID validation, finiteness checks, all-27-block unsupported-tensor checks, lazy `Arena::stage`, null scratch pointers on reserve, `n_frames < 9`, unconditional `edge_rejections` CPU tests). *(Inherited `DeviceContext::alloc_dev()` exception leak in `device.hpp:657-666` remains noted out of scope.)*
- **Wave-75M4A2 (engine integration diff):**
  - Gemini 4 Carbon Pro (`ed5798d9`): `FAIL (0 P0, 1 P1, 4 P2)`.
  - Codex Astra 6.3 `xhigh` (`task-137165`): `FAIL (1 P0, 4 P1, 3 P2)` → caught `--audio` rejecting `qwen35moe` (actual MiniCPM-o 5.5 Thinker arch!). All P0/P1/P2 findings folded (accept `qwen35`/`qwen35moe`, `DUMP` target-path & loaded-file protection, `prompt_tap_ready` freshness guard, `DUMP` cancel check, single-read zero-TOCTOU `encode_wav_bytes`, 256 MiB RGB cap, shared `B70_QWEN35_VISION_HOST_MB` helper, single-alloc `pic.rows.reserve`, `A` checking `no_audio` before parsing, `--print-dispatch audio=%s`).
