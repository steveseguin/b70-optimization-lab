# MiniCPM-o 5.5 Stage 4B — Full-Omni Integration, TTS/`token2wav`, Duplex `SNAP`/`REWIND`, and Canvas M-RoPE Parity

- models: opus=W75M4B2 kimi=W75M4B2 astra=W75M4B2 carbon=W75M4B2
- playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md
- Binary: `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` (`283M`, dual-installed across `/tmp/b70-engine-build/`, `arcane/build/`, `/home/steve/.local/bin/`)
- Baseline (Stage 4A2): `b067f9aa0c6e0a71940b1d6ca70468e4c5117bdb178093f577e7411621a5d36d`
- Card: `0000:a3:00.0` (Card 4, `Intel(R) Arc(TM) Pro B70 Graphics`), `TOTAL_NEW_GPU_FAULTS=0`
- Oracle: `OpenBMB/llama.cpp-omni` @ `0f7114f0` (`/mnt/fast-ai/ext/mco55-oracle-0f7114f0/tts_fixtures/`)

## Static & Build Gates
- `arcane_kernel_gate.py env-check --no-allowlist`: **`66/0/0/0/0` (`ok=true`)**
- Zero edits to `model_graph.hpp`, `pack_abi.hpp`, or `arcane/include/kernels/**`
- CPU suites: `stage2 9/9 OK`, `stage3c 6/6 OK`, `stage4a 11 run OK (2 pre-existing skips)`, `stage4b 13/13 OK`, `#733` `test_muse_narrow_wk_tp_cpu 413/413 PASS`
- Unified `.ze_info` vs Stage 4A2: `images=73 (+1)`, `kernels=6524 (+79 new Stage 4B kernels)`, **`spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`** (exact resource-set parity ignoring `+1` `image_index` shift)
- Upstream unblock: hoisted `#733` `#include "muse_narrow_wk_policy.hpp"` out of `namespace b70::muse::q8p` in `arcane/src/models/muse_glimmer_q8p_int8.hpp` (separate commit)

## Standalone Stage 4B Card-4 Parity (Wave-75M4B1)

| Component | Kernels (`.ze_info`) | VRAM | Load | Latency / RTF | Parity vs `llama.cpp-omni` | Determinism |
|---|---:|---:|---:|---|---|---|
| `TtsTalker` (`minicpmo_tts.hpp`) | 21 (`0/0/0`) | 990.77 MiB | 437.6 ms | 675.8 ms/unit (27.03 ms/code) | `cond cos=1.00000000`, `unit0=25/25` exact, `step0..4 cos>=0.99999998`, exact raw & penalized argmax | `reset_kv` bit-exact `0.0` |
| `Token2Mel` (`minicpmo_token2mel.hpp`) | 27 (`0/0/0`) | 957.34 MiB | 593.3 ms | 101.5 ms (**RTF `0.0321`**) | `n_timesteps=5`, `win0/stream/final cos=1.00000000`, `rmse<=1.18e-6` | `begin_turn(42)` bit-exact `0.0` |
| `CausalVocoder` (`minicpmo_vocoder.hpp`) | 34 (`0/0/0`) | 111.65 MiB | 97.8 ms | 129.8 ms (**RTF `0.0411`**) | `24000/24000/27840=75840`, `3840` zero prefix exact, `cos=1.00000000`, `rmse<=3.32e-6` | `begin_turn(42)` bit-exact `0.0` |
| `CanvasMropePlanner` (`minicpmo_canvas.hpp`) | CPU | — | — | — | `canvas_pos_448` (`[4,66]`, `sp=9`) & `canvas_pos_896` (`[4,326]`, `sp=19`) bit-exact | deterministic |

Combined standalone Stage 4B VRAM: **2,059.76 MiB (2.01 GiB)**.

## End-to-End Unified Card-4 Full-Omni Gate (Wave-75M4B2, `GATE_PASSED=1`, 5/5 PASS)

1. **Check 1 — All 10 GGUFs Loaded (`--ctx 8192 --mode lossless --kv f16`, `11.96 s`):** `PASS` — `@@CAP` `vision=1 audio=1 tts=1 token2wav=1 duplex=1`, total **`23.86 GiB`** (`vision=1160, audio=687, tts=991, token2wav=1069, thinker+kv=20525.6 MiB`).
2. **Check 2 — Thinker → TTS → `token2wav` → 24 kHz WAV:** `PASS`
   - Live Thinker 11-token oracle hidden states → `TTS_UNIT`: **`24/25` exact prefix codes** vs `tts_codes.i32[0..25]`.
   - 3-chunk `TTS_CODES` (`25/25/25`) → `TTS_WAV`: `75,840` samples, `3,840` leading zeros, `rms=0.074983614` (`oracle 0.074995796`), `peak=0.384094238` (`oracle 0.384117395`), **`cos=0.99999990`** vs `t2w_out_24k.wav` (replaying reference speech codes through `token2wav`).
   - End-to-end `F → G 24 → TTS_UNIT → TTS_WAV`: `24,000` samples, `rms=0.091955`, non-silent finite WAV (waveform cosine not separately measured).
3. **Check 3 — Full-Duplex Barge-In Rollback (`SNAP 0` / `REWIND 0`):** `PASS` — exact **`65,863,680 B` (62.8125 MiB)** 30-layer GDN snapshot at `pos=53`, barge-in `F`, `REWIND 0` → `32/32` tokens equal, **`logits_0ulp=True`, `hidden_0ulp=True`** (`0-ULP` bit-exact SHA-256 across all 30 GDN + 10 Full-Attn layers).
4. **Check 4 — Stage 4A Simplex Non-Regression (`CANVAS 0`) + Opt-In Canvas M-RoPE (`CANVAS 1`):** `PASS`
   - `CANVAS 0`: **`224/224` (100%) bit-exact tokens** (`vis_448 64/64`, `vis_896 64/64`, `aud 36/36`, `omni 60/60`).
   - `CANVAS 1`: `vis_448` `sp_after_F=34` (vs `91` linear tokens) and `vis_896` `sp_after_F=46` (vs `352` linear tokens), both coherent descriptions.
5. **Check 5 — Full-Omni `131K` Co-Residency (`--ctx 131072 --mode lossless --kv f16`, `11.67 s`):** `PASS` — **`26.20 GiB / 32 GiB`** (`<= 27.5 GiB`, **5.80 GiB free**), clean `F → G → TTS_UNIT → TTS_WAV` (`24,000` samples, `rms=0.067621`).

## Dual Read-Only Audits
- **Wave-75M4B1:** Codex Astra 6.3 `xhigh` (`0/6/8`) + Gemini 4 Carbon Pro (`0/4/8`; `vocoder.hpp` DSP spotless `0/1/2`) — all P1s & in-scope P2s folded and re-verified.
- **Wave-75M4B2:** Codex Astra 6.3 `xhigh` (`0/4/7`) + Gemini 4 Carbon Pro (`0/2/4`) — all P1s & surgical P2s folded (atomic capture reserve, `feed_captured` `compute_logits=(fed+m==n)` via `eng.forward_chunk`, unconditional capture commit on cancel, `REWIND` stale `snap_live_tokens` clear, `TTS_WAV` empty-turn pre-flush rejection & `isfinite` RMS/peak, `collect_protected_paths` with sibling split shards across both one-shot dumps and serve mode, `&& !tts_` graph-level host-cache disable, atomic `snapshot_recurrent`).

## Stage 5 Top Bottleneck (Next After `arcane-v2.10-universal` Release)
- **`TTS Talker` (`minicpmo_tts.hpp` `GemmF16Kernel`)**: `27.03 ms/code` (`387.6 MB/code` = **`14.3 GB/s`**, ~3% of B70 peak) because decode uses scalar uncoalesced 1-thread-per-output loads. Vectorized Xe2 subgroup `half8` GEMV + fused QKV/SwiGLU targets **`~1.1–2.0 ms/code` (13–24× faster, RTF `0.676 → ~0.03–0.05`)**, unlocking real-time full-duplex speech.
