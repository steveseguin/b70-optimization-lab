# Wave-53 — Arcane Stage 4 Video: LTX 2.5 Milestone 1A (Foundation, Streaming Loader, Gemma-4 12B Text Encoder, Header Census)

- **Date (UTC):** 2026-12-28
- **models:** opus=W53 kimi=W53 astra=W53 carbon=W53
- **playbook:** no-change(LTX 2.5 Milestone 1A foundation; no new hardware/compiler law discovered)
- **GPU faults:** `TOTAL_NEW_GPU_FAULTS=0` (Card 4, `0000:a3:00.0`)
- **Machine-readable receipt:** [`results/ltx25-m1a-wave53.json`](ltx25-m1a-wave53.json)
- **Disjoint TU:** 100% isolated (`arcane/src/models/ltx25_*` + `arcane/tests/*ltx25*`); zero edits to any existing model TU, `safetensors.hpp`, `device.hpp`, or hash-pinned header.

## 1. Delivered Components
- **`arcane/src/models/ltx25_types.hpp`:** pure C++20 host-safe config/plan structs, exact `SIGMAS_A[9]` / `SIGMAS_B[4]`, overflow-checked shape helpers (`304`/`1216` video tokens, `151` audio tokens, `288,480` waveform samples for `145f 256×256`), `4× B70` and `6× B70` placement planner (fail-closed on insufficient VRAM), `euler_step`, `euler_ancestral_step`, and `blend_anchor`.
- **`arcane/src/models/ltx25_loader.hpp`:** self-contained POSIX single-file safetensors reader (`env-check --no-allowlist` = `0` hits; `safetensors.hpp` pulls in `platform.hpp` via `gguf.hpp`), strict bounds/overflow/UTF-8 validation, bounded `<= 16 MiB` streaming GPU upload with immediate `MADV_DONTNEED` `release_pages()`, RAII `DevAlloc` + LIFO `QueueDrain`.
- **`arcane/src/models/ltx25_text_enc.hpp` & `ltx25_tu.cpp`:** Gemma-4 12B text encoder + dual aggregate projection verified against pinned ComfyUI/HF source (**670/670** tensor shapes match lab inventory):
  - RMSNorm uses `w` (not `1+w`, `eps=1e-6`), `layer_scalar` multiplies each layer output, `embed_scale = sqrt(3840)`.
  - 40 SWA (`W=1024`, `16Q/8KV`, `HD=256`, `theta=1e4`) + 8 global (`{5,11,17,23,29,35,41,47}`, `16Q/1KV`, `K=V` raw pre-norm/RoPE, `HD=512`, `theta=1e6`, partial `64/256` RoPE pairs), `scale=1.0`, weightless V RMSNorm, GeGLU `tanh`.
  - 49-state extraction (embed, layers `0..46`, final-normed layer `47`), per-token RMSNorm, layer-fastest flatten, `sqrt(out/3840)` scaling (`1.0328` video, `0.7303` audio), BF16 linear + bias (not legacy LTX-2 `8*(x-mean)/(max-min)`).
  - Supports single-card (`24.33 GiB`) and 2-card split (enforcing distinct per-card devices/contexts), full left-padded and suffix-window modes.
- **`arcane/tests/ltx25_header_census.py` & `test_ltx25_header_census.py`:** stdlib seek-only 5-file safetensors census, strict contiguous/overflow/metadata/dtype checks, fail-closed SHA-256 verification requiring unique coverage of all 5 canonical files, atomic validated `tokenizer_json` extraction.
- **`arcane/tests/test_ltx25_foundation_cpu.cpp` & `test_ltx25_text_enc_gpu.cpp`:** ASan/UBSan CPU suite + decoupled `< 20`-kernel Card-4 GPU harness (Mode 1 synthetic + Mode 2 live Gemma-4 12B repeatability/RSS monitor).

## 2. Verification Results
- **CPU ASan/UBSan (`-Wall -Wextra -Werror`):** `test_ltx25_foundation_cpu` **`359/359` checks, `0` failures** (within `5e-7` vs HF FP32 Gemma-4, exact BF16 match vs ComfyUI projection, bit-identical suffix window across 5 sizes).
- **Header Census Unit Tests:** `test_ltx25_header_census.py` **`17/17` OK**.
- **Blueprint Env-Read Gate:** `env-check --no-allowlist` on `ltx25_types.hpp`, `ltx25_loader.hpp`, `ltx25_text_enc.hpp` → **`ok=true, total_env_headers=0`**.
- **AOT `bmg_g31` Builds & `.ze_info` Spill Audit (`-Wall -Wextra -Werror`, zero `spill_fill_space`):**
  - `test_ltx25_text_enc_gpu`: `images=1, kernels=16, spills=0, private_kernels=0, thread_buffer_kernels=0, spill_fill_hits=[]`.
  - `libltx25_tu_check.so` (incl. `AttentionKernel<256>` & `<512>`): `images=1, kernels=14, spills=0, private_kernels=0, thread_buffer_kernels=0, spill_fill_hits=[]`.
- **Live Card-4 Mode 1 Synthetic GPU Parity (`0000:a3:00.0`, `33.11 ms`, `TOTAL_NEW_GPU_FAULTS=0`):**

| Check | `video_max_abs` | `video_rel_l2` | `audio_max_abs` | `audio_rel_l2` | `states_max_abs` | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `full_gpu_vs_cpu` | `0.000977` | `0.000060` | `0.000000` | `0.000000` | `0.000005` | — |
| `suffix_gpu_vs_cpu` | `0.000977` | `0.000060` | `0.000000` | `0.000000` | `0.000005` | — |
| `gpu_full_vs_suffix` | `0.000000` | — | `0.000000` | — | `0.000000` | **`bitwise_exact=true`** |

## 3. Live Weights Status (`BLOCKED_ON_WEIGHTS`)
- `/dev/sdc1` (`3TB_GREEN_HDD`) is mounted cleanly at `/media/steve/3TB_GREEN_HDD` (`118 GiB` free).
- **`Mode 2` (live `24.46 GiB` Gemma-4 12B & 5-file SHA-256 census): `SKIPPED / BLOCKED_ON_WEIGHTS`.** `Lightricks/LTX-2.5` is `gated=auto` on Hugging Face (`Access denied. This repository requires approval.`), and `~/.ssh/` has no key to `steve-b70s` (`192.168.2.44`).
- Note: `Comfy-Org/MiniMax-H3` and `MiniMaxAI/MiniMax-H3` are both public (`gated=False`).

## 4. Dual Audits
- **Carbon Pro (`3de59927`):** core headers `PASS_WITH_FIXES` (`0 P0/P1` math/memory bugs); tests/harness `BLOCK` (`2 P0`, `5 P1`, `24 P2`) — all fixed & re-verified.
- **Codex Astra 6.3 (`high`):** `BLOCK` before fixes (`2 P0`, `12 P1`, `8 P2`; confirmed `670/670` tensor shapes match ComfyUI/lab source) — all fixed & re-verified.
