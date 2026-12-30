# Wave-75M5C — MiniCPM-o 5.5 CausalVocoder Pass 2 (`2.32×` Over 5B1, `4.24×` vs Stage 4B, `win2` `3.61×`)

models: opus=W75M5C kimi=W75M5C astra=W75M5C carbon=W75M5C
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Eliminated the low-occupancy `win2_final` pass and vectorized `ConvKernel` in `arcane/src/models/minicpmo_vocoder.hpp` (zero `getenv()`/`env_*()`, zero SLM, zero explicit `group_barrier`, zero banned shuffles/broadcasts/atomics/fast-math/`reinterpret_cast`, `grf_size<128>`, `sub_group_size<16>`):
- **Fused `win2_final` into the final `<=50`-frame `block()`:** raised `kBlockSource` `50 → 53`, `kBlockPcm` `50 → 58`, `kSourceCapacity` `86 → 89`, `kMaxSteps` `10,321 → 10,681`, `kInputSize` `→ 232,960` (`+0.725 MiB` VRAM, still `−12.06 MiB` vs Stage 4B `111.65 MiB`). Added `excite()` `tail` phase-segment restart matching the prior two-block flush identically across 24,080+ schedules.
- **Prepacked `[output/tile][input][tap][output%tile]` weights & `ConvKernel` v2:** `kSmallTile=4` for `cond`/`pre`/stage-0 (closing the BMG-G31 occupancy gap) and `kLargeTile=8` for stages 1–2/`post`; compile-time `Taps`/`Stride`/`Snake` specializations; branch-free `interior()` fast-path using `sycl::ext::oneapi::experimental::group_load` striped global reads (`__spirv_SubgroupBlockReadINTEL`, 4-byte aligned, no barrier) and `load_uniform<2*Tile>` (`float8`/`float16`) keeping bit-identical accumulation order vs `edge()`.
- **Fused `snake(j+1)` epilogue** inside `r.conv[j]` (`j=0,2,4`) where the pre-snake tensor is not read as a residual skip. `Pitch==true` retains `edge()`-only `RowSum` compensated summation + exact `sycl::expm1` ELU.

## Clean Solo Card-4 (`0000:a3:00.0`) ABBA (`Base → Opt → Opt → Base`, `DIFF=0` Faults)
| Metric | Wave-75M5B1 Baseline (pooled) | Wave-75M5C (pooled) | Speedup / Delta |
|---|---:|---:|---:|
| Median 3.16 s turn (standalone Vocoder only) | `66.8962 ms` (`RTF 0.0212`) | **`28.8749 ms` (`RTF 0.0091`)** | **`2.3168×`** |
| Mean 3.16 s turn (standalone Vocoder only) | `66.8961 ms` | **`28.7910 ms`** | **`2.3235×`** |
| Equal-weight arm-pair median avg (`a1/a2` vs `b1/b2`) | `66.8962 ms` | **`28.8749 ms`** | **`2.3168×`** |
| Window 0 / 1 / 2 (mean) | `15.56 / 19.32 / 32.02 ms` | **`11.71 / 8.22 / 8.86 ms`** | **`1.33× / 2.35× / 3.61×`** |
| Vocoder VRAM | `98.865 MiB` | **`99.590 MiB`** | **`+0.725 MiB`** (`−12.06 MiB` vs 4B) |
| Standalone component `.ze_info` | `1` image, `17` kernels `0/0/0` | **`1` image, `36` kernels `0/0/0`** | **`+19` kernels** |

- **Cumulative standalone Vocoder gain vs Stage 4B (`122.1108 ms`):** **`4.24×`** (`122.1108 → 28.7910 ms` pooled mean, `RTF 0.0386 → 0.0091`).

## Parity, Scope Distinctions & Gates (`#790`)
- **Numerical parity vs oracle (NOT bit-exact):** Card 4 vs `t2w_pcm_24k.f32` (`75,840` samples): `cos=0.999999999079`, `rmse=3.219769078e-06`, `max_abs=4.302710295e-05` — **digit-for-digit identical to the Wave-75M5B1 baseline** (close FP32 agreement vs oracle, NOT bit-exact vs oracle). Only `begin_turn(42)` reset repeatability (`max_abs=0.0`) and edge-case repeats (`final_only_1`, `final_only_16`, `final_only_50`, `nonfinal_17_plus_final_3`, `nonfinal_51_plus_final_1`, all `repeat_max_abs=0.0`) are bit-exact.
- **Resource count distinction (standalone vs combined binary):**
  - Standalone CausalVocoder `.ze_info`: `1` image, `36` kernels, **`0/0/0`** spills/private/thread-buffer (every unrolled `load_uniform<16>`/`<8>` `ConvKernel::interior()` fit within `128` GRFs).
  - Combined full binary `.ze_info` (`a873e429293b…`): `73` images, `6,522` kernels (`+19` vs `6,503`), **`6/19/31 (+0/+0/+0)`**, `RESOURCE_SET_EQUAL=True`, `MCO_RESOURCE_KERNELS=[]`.
- **Latency scope distinction:** Standalone Vocoder turn latency (`28.87 ms`, `2.32×` component speedup), integrated live `token2wav_ref` latency (`100.22 ms`, down from `154.12 ms` in Wave-75M5B2 = **`1.54×` live** incl. `Token2Mel`, WAV write, and IPC), and live `TTS_UNIT` latency (**`51.805 ms` even-$N$ median** across `[56.71, 51.82, 51.79, 51.77] ms`) are distinct metrics — **never multiply standalone component speedups**.
- **`env-check --no-allowlist`:** `ok: true`, `67/0/0/0/0/0`.
- **Live Card-4 full-omni E2E (`passed: true`, `DIFF=0` faults):** startup `10.67 s` (engine load `10.39 s`), VRAM `23.84 GiB` (`vision 1160 / audio 687 / tts 987 / token2wav 1057 MiB`), `@@CAP` 5/5 `=1`, `token2wav_ref` `75,840` samples / `call_ms=[0.04, 32.38, 62.17]` / `total_t2w_ms=100.22` / **`cos_vs_oracle_wav = 0.999999931`**, `TTS_UNIT` `51.805 ms` even-$N$ median (`24/25` live codes — scoped pass, NOT exact full-path match), `SNAP`/`REWIND` top-1 match.
- **Audits:** Carbon Pro **`PASS`** (`0 P0 / 0 P1 / 2` non-blocking `P2` watchpoints; `.ze_info` confirmed `0/0/0`); Codex Astra 6.3 **`PASS`** (`0 P0 / 0 P1 / 0 P2`, verified `24,080` schedule cases, `3,239` decoder geometries, `3,739` pitch geometries, all `85` conv layers, and `10,150,720` exclusive-store positions).
- **CPU tests:** **`37/37 OK`** (`stage5c 8/8`, `stage5b2 4/4`, `stage5b1 6/6`, `stage5a 6/6`, `stage4b 13/13`, `0` skipped).
