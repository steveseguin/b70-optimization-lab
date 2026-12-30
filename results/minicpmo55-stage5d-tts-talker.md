# Wave-75M5D — MiniCPM-o 5.5 TTS Talker Pass 2 (`1.47×` Over 5A, `19.3×` vs Stage 4B, Live `TTS_UNIT 51.81 → 34.56 ms` = `1.50×`)

models: opus=W75M5D kimi=W75M5D astra=W75M5D carbon=W75M5D
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Eliminated all `41` standalone `RmsNormDecodeKernel` launches (`202.4 µs/step`, `16.6%` of `step_code`), closed BMG-G31 occupancy starvation on `attn_out`/`ffn_down` (`192 → 1,536` SGs), and kept TTS condition rows resident on-device in `arcane/src/models/minicpmo_tts.hpp` (+ 5-line switch in `arcane/src/models/qwen35_graph.hpp`; zero `getenv()`/`env_*()`, `grf_size<128>`, `sub_group_size<16>` on all 12 ND-range kernels):
- **Single-pass zero-SLM `SG-RMS` (`square_sum8`, `rms_scale`):** pulls `inv_rms` outside the linear dot product and fuses RMSNorm into all 3 decode consumers — `FusedQkvRopeStoreKvDecodeKernel` (split Q/K/V work-groups, `144` WGs = `1,152` SGs; `Q`/`K` rotated, `V` unrotated), `FusedGateUpSwigluDecodeKernel` (`kGateUpDecodeTile=2`, `192` WGs = `1,536` SGs, `536.1 GB/s`), and `GemvF16RmsDecodeKernel<4, true>` (`code_head`, `206` WGs, tail-safe `N=6562`). Removed `RmsNormDecodeKernel`, `kSingleSubGroupDecodeNorm`, `rms_norm()`, and `GemvF16DecodeKernel`.
- **In-WG `Split-K` GEMV (`GemvF16SplitKDecodeKernel<4, 2>`):** `192` WGs = `1,536` SGs with 2-in-flight weight load unroll, zero atomics, zero extra launches, and deterministic ascending-split SLM merge for `attn_out` (`768→768`), `ffn_down` (`3072→768`), and 1-row condition projector (`bias` preserved). `kKvSplits=8` retained in `SplitKvAttentionDecodeKernel`.
- **On-device condition & host cleanup:** persistent device condition buffer (`12 MiB` at `max_ctx=4096`) + `generate_unit_from_tokens(...)`, device `RopeTableKernel` (`[max_ctx][32]` `float2`), pinned `sycl::malloc_host` logits buffer, and allocation-free last-16-window `apply_repetition_penalty_tts`.

## Clean Solo Card-4 (`0000:a3:00.0`) ABBA (`Base W75M5A → Opt W75M5D v2 → Opt → Base`, `DIFF=0` Faults)
| Metric | Wave-75M5A Baseline (pooled, N=20) | Wave-75M5D v2 (pooled, N=20) | Speedup / Delta |
|---|---:|---:|---:|
| `step_code` median (`387.57 MB`) | `1.3775 ms` (`281.36 GB/s`) | **`0.9670 ms` (`400.80 GB/s`)** | **`1.4246×`** |
| `step_code` mean | `1.3768 ms` (`281.50 GB/s`) | **`0.9627 ms` (`402.56 GB/s`)** | **`1.4301×`** |
| `step_code` arm-pair median avg | `1.3778 ms` | **`0.9669 ms`** | **`1.4250×`** |
| `unit_25` median (1.0 s audio) | `40.6557 ms` (`RTF 0.0407`) | **`27.6329 ms` (`RTF 0.0276`)** | **`1.4713×`** (`−13.02 ms/unit`) |
| `unit_25` mean | `40.6561 ms` | **`27.6289 ms`** | **`1.4715×`** |
| `unit_25` arm-pair median avg | `40.6542 ms` | **`27.6325 ms`** | **`1.4712×`** |
| `unit_25_from_tokens` median | — | **`27.6725 ms` (`RTF 0.0277`)** | mean `27.6732 ms` |
| `prefill_13` median | `3.0319 ms` | `3.0498 ms` | neutral (`+0.018 ms`) |
| Talker VRAM | `987.49 MiB` | **`1,000.49 MiB`** | `+13.00 MiB` (`cond` + `rope`) |
| Standalone component `.ze_info` | `4` images, `16` kernels `0/0/0` | **`4` images, `20` kernels `0/0/0`** | `−2` vs v1 `22` |

- **Cumulative standalone Talker gain vs Stage 4B (`534.0288 ms`):** **`19.33×`** (`534.0288 → 27.6289 ms` pooled mean, `RTF 0.534 → 0.028`).

## Parity, Scope Distinctions & Gates (`#790`)
- **Numerical parity vs oracle (NOT bit-exact):** `build_condition cos=0.999999999999999` (`max_abs=4.77e-7`), `logits step0 cos=0.999999976724` (vs base `0.999999976723`), `step1..4 min_cos=0.999999992505` (vs base `0.999999991659`), **`generate_unit = 25/25` exact ref codes**, **`generate_unit_from_tokens = 25/25` exact ref codes**. `reset_kv()` repeatability (`max_abs=0.0`), remainder prefill shapes `L in {1,2,3,4,5,17,20,33}` (`max_abs=0.0`), and long-KV `S in {1,7,8,9,17,64,512}` (`all_finite=true`) are verified.
- **Resource count distinction (standalone vs combined binary):**
  - Standalone `TtsTalker` `.ze_info`: `4` images, `20` kernels, **`0/0/0`** spills/private/thread-buffer.
  - Combined full binary `.ze_info` (`52530021e31b…`): `73` images, `6,525` kernels (`+3` vs `6,522`), **`6/19/31 (+0/+0/+0)`**, `RESOURCE_SET_EQUAL=True`, `MCO_RESOURCE_KERNELS=[]`, `NEW=[]`.
- **Latency scope distinction:** Standalone Talker (`27.63 ms`, `1.4713×` component speedup), `generate_unit_from_tokens` (`27.67 ms`), and integrated live `TTS_UNIT` (**`34.559 ms` even-$N$ median** across `[34.987, 34.561, 34.545, 34.557] ms`, down from `51.805 ms` in Wave-75M5C = **`1.499×` live**, `3.17×` vs Wave-75M5A `109.59 ms`) are distinct metrics — **never multiply standalone component speedups**.
- **`env-check --no-allowlist`:** `ok: true`, `68/0/0/0/0/0`.
- **Live Card-0 (`0000:03:00.0`) full-omni E2E (`passed: true`, `DIFF=0` faults; sibling on `0000:a3:00.0` untouched):** startup `11.683 s`, `@@CAP` `vision=1 audio=1 tts=1 token2wav=1 duplex=1`, `token2wav_ref` `75,840` samples / `call_ms=[0.38, 33.07, 63.10]` / `total_t2w_ms=100.79` / `cos_vs_oracle_wav=0.9999999313`, `TTS_UNIT` `34.559 ms` even-$N$ median (mean `34.663 ms`, steady `34.557 ms`, **`24/25` live codes — scoped pass**, `all_reps_identical=true`), `SNAP 0`/`F 353`/`REWIND 0`/`F 353` top-1 match (`1436`).
- **Audits:**
  - **Carbon Pro:** **`PASS`** (`P0=0, P1=0, P2=1` non-blocking extreme-magnitude FP32 note).
  - **Codex Astra 6.3:** zero safety/OOB/barrier/UB/race defects across all `12` kernels, `4,096` cache positions, and `8,191` text-length/EOT combos; flagged 2 `P1`s strictly for non-bit-exact FP32 reassociation (`SG-RMS` / `Split-K`, expected under TTS Talker close-FP32 + `25/25` code contract); `P2-1` fixed (`static_assert(kPairTile == 2);`); `P2-2` pre-existing `out_codes.clear()` in `qwen35_graph.hpp:3556` untouched.
  - Earlier v1 host-aliasing P2 fixes (`need_tmp` in `prefill_embeddings`, deferred `swap()` in `run_unit`) remain intact.
