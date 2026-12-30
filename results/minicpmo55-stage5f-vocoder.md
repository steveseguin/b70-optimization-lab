# Wave-75M5F — MiniCPM-o 5.5 CausalVocoder 3-Pass Scaled-FP16 XMX `Conv1d` (`1.90×` Standalone / `1.17×` Live `token2wav_ref`, `28.46 → 14.97 ms/turn`, `8.16×` vs Stage 4B, `21/21 0/0/0`)

models: opus=W75M5F kimi=W75M5E(timeout-5F) astra=W75M5F carbon=W75M5F
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Replaced scalar FP32 `Conv1d` kernels across `stages[0..2]` (`up` + `source` + `br0..br2`) in `arcane/src/models/minicpmo_vocoder.hpp` with 3-pass scaled-FP16 (`×2048`) systolic XMX DPAS (`XmxConv2x1Dual`, `MT=2, NT=1`), zero `getenv()`/`env_*()`, `grf_size<128>`, `sub_group_size<16>` / `SG=1` ESIMD:
- **Exact `4 B/param` tap-innermost prepack:** `[oc/16][ic/16][tap][2][hi 128 | lo 128]` (`+0 B` weight VRAM; `Pitch`, `conv_pre`, `conv_post`, `source_downs`, `excite`, `stft`, and `istft` kept exact FP32).
- **BMG-G31 hardware alignment rule enforced:** `lsc_load_2d` and `lsc_store_2d` require **64-byte base alignment** and **16-byte (`pitch % 4 == 0` floats) surface pitch alignment** (`T=450` / `1800 B` silently corrupted every row; `aligned_pitch(n) = n < 16 ? 16 : (n + 3) & ~3`, `kMaxPitch=10684`, `cache_line()` arena slices, rebased `View::base()`/`column` for `skip`).
- **Accurate Snake polynomial & defensive P2 fixes:** 3-term Cody-Waite `sin_squared` reduction, load-time `stream_` zero-memset, and `block_readable()` null/bounds guards.

## Clean Solo Card-0 (`0000:03:00.0`) ABBA (`Base W75M5C → Opt W75M5F → Opt → Base`, `DIFF=0` Faults)

| Metric | Wave-75M5C Baseline (pooled, N=16) | Wave-75M5F (pooled, N=16) | Speedup / Delta |
|---|---:|---:|---:|
| `turn_ms` median (`3.16 s` audio) | `28.4555 ms` (`RTF 0.0090`) | **`14.9717 ms` (`RTF 0.00474`)** | **`1.9006×`** (`−13.48 ms/turn`) |
| `turn_ms` mean | `28.4569 ms` (`RTF 0.0090`) | **`14.9744 ms` (`RTF 0.00474`)** | **`1.9004×`** |
| `turn_ms` arm-pair median avg | `28.4592 ms` | **`14.9700 ms`** | **`1.9011×`** |
| `win0_ms` mean | `11.6365 ms` | **`4.7019 ms`** | **`2.4748×`** |
| `win1_ms` mean | `8.1298 ms` | **`5.0525 ms`** | **`1.6091×`** |
| `win2_ms` mean | `8.6906 ms` | **`5.2199 ms`** | **`1.6649×`** |
| Vocoder VRAM | `99.590 MiB` (`104428084 B`) | **`99.596 MiB` (`104433600 B`)** | `+5,516 B` (`+0.005 MiB`) |
| Standalone component `.ze_info` | `1` images, `36` kernels `0/0/0` | **`2` images, `21` kernels `0/0/0`** | `-15` kernels |

- **Cumulative standalone CausalVocoder gain vs Stage 4B (`122.11 ms`):** **`8.16×`** (`122.11 → 14.97 ms` pooled median, **`211×` real-time**).

## Parity, Scope Distinctions & Gates (`#790`)
- **Numerical parity vs oracle (close FP32, NOT bit-exact):** `cos=0.999999999113`, `rmse=3.159e-06`, `max_abs=4.283e-05` (strictly more accurate than FP32 base `cos=0.999999999079`, `rmse=3.220e-06`, `max_abs=4.303e-05`), `zero_prefix_samples=3840`, `zero_prefix_max_abs=0.0`.
- **Bit-exact reset & edge-case repeatability:** `begin_turn(42)` reset repeatability is **`0.0`** on both Opt arms, and all `6/6` edge cases (`final_only_1`, `final_only_16`, `final_only_50`, `stream_17_plus_3_final`, `stream_51_plus_1_final`, `zero_final_after_stream`) passed bit-exact (`0.0`).
- **Resource count distinction (standalone vs combined binary):**
  - Standalone `CausalVocoder` `.ze_info`: `2` images, `21` kernels (`−15` vs `36` base), **`0/0/0`** spills/private/thread-buffer.
  - Combined full binary `.ze_info` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`): `74` images (`+0`), `6522` kernels (`-14` vs `6536` in Wave-75M5E), **`6/19/31 (+0/+0/+0)`**, `RESOURCE_SET_EQUAL=True`, `NEW=[]`, `REMOVED=[]`, `CHANGED=[]`, `MCO_RESOURCE_KERNELS=[]`.
- **Latency scope distinction:** Standalone CausalVocoder (`14.97 ms`, `1.9006×` component speedup) and integrated live `token2wav_ref` (**`62.796 ms`** for `3.16 s` WAV incl. `4.533 ms` WAV write + `Token2Mel`, down from `73.343 ms` in Wave-75M5E = **`1.168×` live**, `RTF 0.0199` / **`50.3×` real-time**, cumulative `1.605×` vs `100.79 ms` in Wave-75M5D) are distinct metrics — **never multiply standalone component speedups**.
- **Live Card-0 (`0000:03:00.0`) full-omni E2E (`passed=true`, `DIFF=0` faults):** startup `13.910 s`, `token2wav_ref` `call_ms=[0.472, 20.35, 37.391]`, `wav_write_ms=4.533`, `cos_vs_oracle_wav=0.9999999493`, `TTS_UNIT 34.576 ms` even-$N$ median (`24/25` codes, `all_reps_identical=true`), `SNAP`/`REWIND` deterministic fields match (`@@FED 1 1436 6.66 restored=11 eval=1 restore_ms=0.00`).
- **`env-check --no-allowlist`:** `ok: true`, `69/0/0/0/0/0`.

## Audits & Known Caveats
- **Carbon Pro (`ee328be1`):** `PASS` (`P0=0, P1=0, P2=5`).
- **Codex Astra 6.3 (`task-139969`):** `PASS_WITH_FIXES` (`P0=0, P1=0, P2=2`), verified `4,040` block transitions, `3,239` geometries, `300,225` XMX conv calls, `144,108` skip views, `93,526` non-64B rebased suffixes, and all `17,063,936` weights across `75` layers. Both defensive P2 fixes applied.
- **Astra P2-2 caveat:** Extreme synthetic mel inputs (`|x| >= 24000.0f`, vs measured live `max_x = 315.245`) overflow FP16 during scaled conversion and are caught post-hoc by `process_mel`'s `isfinite()` check.
- **Model rotation note:** Kimi (`omp`) timed out twice at `300s` during Wave-75M5F Track B, so Track B harness/CPU tests were completed directly and the stamp records `kimi=W75M5E(timeout-5F)`.
