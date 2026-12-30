# Wave-75M5E — MiniCPM-o 5.5 Token2Mel 3-Pass Scaled-FP16 XMX + SplitKFA (`1.82×` Over 5B2, `2.98×` vs Stage 4B, Live `token2wav_ref 100.79 → 73.34 ms` = `1.37×`)

models: opus=W75M5E kimi=W75M5E astra=W75M5E carbon=W75M5E
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Replaced scalar/register-tiled FP32 GEMMs, `gather`-based causal Conv3, and 3-pass scalar attention in `arcane/src/models/minicpmo_token2mel.hpp` with 3-pass scaled-FP16 (`×2048`) systolic XMX DPAS (`MT=2, NT=1`) and `SplitKFA` (`KS=16`), zero `getenv()`/`env_*()`, `grf_size<128>`, `sub_group_size<16>` (SPMD) / `SG=1` (ESIMD):
- **3-pass scaled-FP16 (`×2048`) VNNI prepack:** in-place conversion inside `8 MiB` staging (`+0 B` weight VRAM; `embedding_` kept FP32) avoids the BMG-G31 FP16 `hi+lo` FTZ subnormal trap (`99.98%` of `w_lo` are `< 2^-14`), achieving `cos=1.000000000000` and `rmse=1.096e-6..1.662e-6` vs `llama.cpp-omni`.
- **`MT=2, NT=1` XMX GEMM & Tap-Major `Conv3Gemm`:** `Gemm` (`KS=4` for `N==512 && (K/16)%4==0`, else `KS=1`), `FusedQkvGemm`, and tap-major `[N/16][3][K/16][512]` `Conv3Gemm` (`KS=3`, eliminating `gather`), paired with double-buffered `est_cnn_` ping-pong (`+1.25 MiB`, parity reset in `begin_turn()`, flipped only when `!is_final && T >= CONV_PAD`).
- **Fused epilogues & `3-pass KS=16 SplitKFA`:** `FusedSplitNormQkv`, `FusedLayerNormMish`, and `SplitKFA` + guarded ascending `SplitKReduce` (`total_l > 0.0f`).

## Clean Solo Card-5 (`0000:e3:00.0`) ABBA (`Base W75M5B2 → Opt W75M5E → Opt → Base`, `DIFF=0` Faults)
*(Ran isolated on idle Card 5 `0000:e3:00.0` while a sibling Muse job ran strictly on cards `0,1`.)*

| Metric | Wave-75M5B2 Baseline (pooled, N=16) | Wave-75M5E (pooled, N=16) | Speedup / Delta |
|---|---:|---:|---:|
| `turn_ms` median (`3.16 s` audio) | `61.8272 ms` (`RTF 0.0196`) | **`34.0052 ms` (`RTF 0.0108`)** | **`1.8182×`** (`−27.82 ms/turn`) |
| `turn_ms` mean | `61.8386 ms` (`RTF 0.0196`) | **`34.0163 ms` (`RTF 0.0108`)** | **`1.8179×`** |
| `turn_ms` arm-pair median avg | `61.8354 ms` | **`34.0063 ms`** | **`1.8184×`** |
| `win0_ms` mean | `19.6034 ms` | **`11.2398 ms`** | **`1.7441×`** |
| `stream_ms` mean | `20.7290 ms` | **`11.3578 ms`** | **`1.8251×`** |
| `final_ms` mean | `21.5061 ms` | **`11.4187 ms`** | **`1.8834×`** |
| Token2Mel VRAM | `957.337 MiB` | **`960.064 MiB`** | `+2.727 MiB` (`+2,859,008 B`) |
| Standalone component `.ze_info` | `2` images, `30` kernels `0/0/0` | **`4` images, `41` kernels `0/0/0`** | `+11` kernels |

- **Cumulative standalone Token2Mel gain vs Stage 4B (`RTF 0.0321` ≈ `101.44 ms`):** **`2.98×`** (`101.436 → 34.016 ms` pooled mean, `RTF 0.0321 → 0.0108`).

## Parity, Scope Distinctions & Gates (`#790`)
- **Numerical parity vs oracle (NOT bit-exact):** `win0` `cos=0.99999999999998+`, `rmse=1.096e-6`, `max_abs=4.768e-6`; `stream` `cos=0.99999999999997+`, `rmse=1.148e-6`, `max_abs=4.768e-6`; `final` `cos=0.99999999999998+`, `rmse=1.662e-6`, `max_abs=6.199e-6` (all pass `cos >= 0.999995`, `rmse <= 1e-5`).
- **Bit-exact reset & edge-case repeatability:** `begin_turn(42)` reset repeatability is **`0.0`** across `win0`/`stream`/`final` on both Opt arms, and all `7/7` edge cases (`final_only_1`, `final_only_25`, `short_4_plus_final`, `short_5_plus_final`, `win3_wrap`, `long_6_window_crop`, `nonfinal_28_final_1`) passed bit-exact (`0.0`).
- **Resource count distinction (standalone vs combined binary):**
  - Standalone `Token2Mel` `.ze_info`: `4` images, `41` kernels, **`0/0/0`** spills/private/thread-buffer.
  - Combined full binary `.ze_info` (`15ce1f491e80a330022f44fe4ab6da966b002202f7b0923ed1c59ea39c3341fd`): `74` images (`+1`), `6,536` kernels (`+11` vs `6,525`), **`6/19/31 (+0/+0/+0)`**, `RESOURCE_SET_EQUAL=True`, `NEW=[]`, `REMOVED=[]`, `MCO_RESOURCE_KERNELS=[]`.
- **Latency scope distinction:** Standalone Token2Mel (`34.01 ms`, `1.8182×` component speedup) and integrated live `token2wav_ref` (**`73.343 ms`** for `3.16 s` WAV incl. `6.856 ms` WAV write + `CausalVocoder`, down from `100.79 ms` in Wave-75M5D = **`1.374×` live**, `RTF 0.0232` / `43.1×` real-time) are distinct metrics — **never multiply standalone component speedups**.
- **`env-check --no-allowlist`:** `ok: true`, `69/0/0/0/0/0`.
- **Live Card-0 (`0000:03:00.0`) full-omni E2E (`passed: true`, `DIFF=0` faults; all 6 cards idle):** startup `13.487 s`, `@@CAP` `vision=1 audio=1 tts=1 token2wav=1 duplex=1`, `token2wav_ref` `75,840` samples / `call_ms=[0.03, 25.368, 41.05]` / `wav_write_ms=6.856` / **`total_t2w_ms=73.343`** / **`cos_vs_oracle_wav=0.9999999495`** (better than 5D `0.9999999313`), `TTS_UNIT 34.597 ms` even-$N$ median (`[34.951, 34.587, 34.607, 34.571] ms`, mean `34.679 ms`, steady `34.587 ms`, `24/25` live codes, `all_reps_identical=true`), `SNAP 0`/`F 353`/`REWIND 0`/`F 353` match (`snap_rewind_match=true`).
- **Audits:**
  - **Carbon Pro scout (`c9a2589c`):** identified `n_timesteps=5`, no causal mask/RoPE/SWA in DiT, and FP16 `hi+lo` FTZ trap → 3-pass scaled-FP16 `×2048`.
  - **Carbon Pro audit (`fe7fb42a`):** `PASS_WITH_FIXES` (`P0=0, P1=0, P2=4`).
  - **Codex Astra 6.3 audit (`task-139638`):** `PASS_WITH_FIXES` (`P0=0, P1=0, P2=7`), verified `30,044` packed tiles, `6,144` conv rows, KV `1..2,204`, `1,462,272` cache combos, `5/5` ESIMD `GRF128/SG1`, `14/14` SPMD `GRF128/SG16`. Applied both defensive P2 fixes (`SplitKReduce` `total_l > 0.0f` guard and `est_cnn_parity_` `T >= CONV_PAD`).
