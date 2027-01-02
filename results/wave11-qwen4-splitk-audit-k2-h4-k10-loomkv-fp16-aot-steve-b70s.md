# Wave 11 Receipt — `steve-b70s` (Track 11A `qwen4exp` Split-K Audit, Track 11B `K2/H4/K10` Oracles, Track 11C FP16 LoomKV v2 AOT `bmg_g31` + 16ss)

- **Date (UTC):** 2027-01-02
- **Host:** `steve-b70s` (4× Intel Arc Pro B70 `devId=0xe223`, Card 0 `0000:23:00.0`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`, driver `1.18.40734+11`, `115 GiB` RAM, `64G` free on `/`)
- **Base commit:** `6c027b53e0` (`origin/main`)
- **Engine binary:** unchanged dual-installed `b70_engine` SHA-256 `9af04bd42ed00ec412fa28550573702251942a5c5a0d894855754e886ea55536` (no `b70_engine` rebuild required in Wave 11)
- **Models stamp:** `models: opus=claude-opus-5-6(high,11c) kimi=k3.2-flash(high,11b) astra=gpt-6.3-astra(xhigh,11c) carbon=gemini-4-carbon-pro(11b,11c) neon=self(11a,bench,gates,ship)`
- **GPU health & disk:** `sudo dmesg | grep -iE "xe.*(reset|hang|fault|gt|bcs|ccs)" | wc -l`: **`162 -> 162` (`DELTA=0`)**; `df -h /`: **`64G` free** (`>= 40G` floor).

## Track 11A — `qwen4exp` `ARC_WIDE_SPLITK_LOSSLESS` Audit & Live Card-0 Silicon Confirmation

- **Code finding:** `arcane/src/models/qwen4_graph.hpp` does **not** include `xe2_wide_splitk_gqa.hpp` and does **not** read `ARC_WIDE_SPLITK_LOSSLESS`. Only `dense_graph.hpp:460` and `gemma4_graph.hpp:434` read `env_flag("ARC_WIDE_SPLITK_LOSSLESS", true)`, and `qwen4_graph.hpp:2166,8923,8970`'s own `B70_QWEN4_WIDE_QSA_SPLITK` already excludes `QualityMode::Lossless`. **Zero edits** needed on `qwen4_graph.hpp`; Gemma-4 / Qwen3-4B / Devstral-24B lossless Split-K stays ON.
- **Live Card-0 ABBA (`Agent-Venus-35BA3B-IQ2_S.gguf`, `TP=1`, `ctx=2048 slots=4 kv=f16 mode=lossless mtp=0`, `B=4 gen=64`, `260/260 EXACT` on all runs):**
  - `A1 (unset)`: cold-load outlier (`71.05s` load, `14.10 agg tok/s`, `283.74 ms/step`)
  - `B1 (=0)`: `16.15s` load, `198.34 agg tok/s` (`20.17 ms/step`)
  - `B2 (=0)`: `10.05s` load, `199.67 agg tok/s` (`20.03 ms/step`)
  - `A2 (unset)`: `10.23s` load, `199.17 agg tok/s` (`20.08 ms/step`)
  - Warm confirmation: `A3 (unset)` `197.65 agg tok/s` (`20.24 ms/step`) vs `B3 (=0)` `197.40 agg tok/s` (`20.26 ms/step`)
  - Warm mean `unset` (`A2,A3` = `198.41`) vs `=0` (`B1,B2,B3` = `198.47`) → **`0.9997×`** (confirms `ARC_WIDE_SPLITK_LOSSLESS` is inert on `qwen4exp`).

## Track 11B — Vendored MIT-0 Reference Oracles (`K2`, `H4`, `K10`) + Canonical `516 B` SoA Pin

- **Vendored (12 byte-identical MIT-0 files + test harness, Kimi K3.2 Flash):**
  - `arcane/include/runtime/{k2_never_oom,h4_moe_planner,k10_gpu_sampler}.h`
  - `arcane/tests/ref_oracles/{k2_never_oom,h4_moe_planner,k10_gpu_sampler}/{*.c,test_*.c,README.md}` (`0` markdown links in READMEs)
  - `arcane/tests/test_wave11_ref_oracles.py`
- **Verification:**
  - `k2_never_oom`: `9/9` tests, `653` assertions, `nm -u = []`
  - `h4_moe_planner`: `6/6` tests, `293` assertions, `nm -u = ['memcpy','memset']`
  - `k10_gpu_sampler`: `5/5` tests, `799` checks, `nm -u = []`
  - Canonical `516 B` SoA LE layout pinned (`K10S_PACKET_BYTES=516u`, offsets `0/256/512`), `SamplerReadback516` absent under `arcane/include/` and `arcane/src/`.
  - Track 11A regression guard (`qwen4_graph.hpp` clean; `dense_graph.hpp` & `gemma4_graph.hpp` retain `ARC_WIDE_SPLITK_LOSSLESS=true`).
  - `python3 -B arcane/tests/test_wave11_ref_oracles.py` → **`Ran 5 tests in 5.609s OK`**.
- **Carbon Pro read-only audit (`cfa01e0a`): `PASS WITH NOTES` (`0 P0 / 1 P1 / P2 notes`):**
  - **Vendored-upstream P1 (`k2_never_oom.c:758-788`, `k2g_governor_plan_admission`, `running_requests > 0u`):** `YELLOW` branch returns `K2G_ADMIT_NO_PREFETCH` without checking the VRAM ceiling (unlike `GREEN`), and `host_ceiling_mib` is unchecked across `running_requests > 0u` branches. Acceptable while unlinked as a reference oracle; must fix upstream before wiring into live scheduling. Files kept byte-identical to shipped kits in Wave 11.

## Track 11C — Native FP16 `6b-SG16-3b` LoomKV v2: AOT `bmg_g31` VLD Fix + 16-Sub-Stream Parallel Codec

- **Implementation (Opus 5.6) — `arcane/tests/test_b70_loomkv_fp16_gpu.cpp`:**
  - **AOT `ocloc 26.44` VLD fix:** Replaced `a >= b ? a - b : 0` (which lowers to `llvm.usub.sat.i32` and breaks IGC VLD with `"more than one module with an entry point!"`) and switched to `test_b70_dpas_canary_gpu.cpp`-style `static ESIMD_INLINE ... SYCL_ESIMD_FUNCTION` free functions, zero SLM, zero device C arrays, zero functors.
  - **Version 2 wire format (`kHeaderBytes=112`, 16 word-aligned sub-streams per tile):** `stream_bits[16]` at `[48..111]`, 4-byte aligned offsets for race-free `uint32_t` loads/stores, 1-cycle GRF bit-packed 64-bit codebook LUT (`cb_pri`/`cb_sec`), 2-stage plan+emit encode, bit-sliced 64-bin `hi6` histogram, `0xA5` output poison before warmup.
- **Read-only audits & targeted fixes:**
  - **Carbon Pro (`933cf0b4`):** `PASS WITH NOTES` (`0 P0 / 0 P1 / 5 P2`).
  - **Codex Astra 6.3 `xhigh` (`task-20039`):** `FAIL` (`0 P0 / 1 P1 / 6 P2`) — codec bit-exactness, 16-stream race-freedom, shift bounds, and overflow checks all PASS; caught **P1** potential USM use-after-free on synchronous throw between `submit_plan`/`submit_emit` (or `memset`s).
  - **Fixes applied to `arcane/tests/test_b70_loomkv_fp16_gpu.cpp`:** added `QueueDrainGuard` (nonthrowing `q.wait_and_throw()` after device buffers) + `q->wait_and_throw()` in `~DeviceBuffer() noexcept` + `sycl::aligned_alloc_device<T>(16, n, queue)`; `if (out_w < sv.n_words)` guards on `emit_stream`; `es::properties{es::alignment<4>}` on `dev_load_word`; `uint64_t r0/c0` loop counters in `extract_real_tiles`; `pay_bytes` display factor `2ull -> 4ull`.
  - **Carbon Pro delta verification (`933cf0b4`):** **`PASS`**.
- **AOT Build & `.ze_info` Audit:**
  - Command: `icpx -std=c++20 -O2 -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel arcane/tests/test_b70_loomkv_fp16_gpu.cpp -o /tmp/w11_loomkv_gpu`
  - **Build:** **`BUILD_RC=0`**, **`6.814s`**, clean `ocloc 26.44` (zero VLD errors!).
  - **`.ze_info`:** `sha256=acd53e62fdb679a4155be44dcc3681f12ac47d7890ab5f567a5457fd2fb8a0de`, `images=3`, `kernels=3`, **`spills=0`**, `spill_kernels=[]`, `resource_kernels=[]`, **`private_kernels=0`**, **`thread_buffer_kernels=0`**.
- **Live Card-0 Benchmark (`Qwen3-4B` real `75,497,472 B` FP16 KV, `positions=512 layers=36 kv_dim=1024`, `--iters 30`):**
  - Verdict: **`PASSED: B70_LOOMKV_FP16_GPU_PASS` (`BENCH_RC=0`)** (all 12 synthetic suites + both real KV shapes, `err=0`, `wire_diff=0`).

| Shape | Tiles | Wire Ratio (K / V) | Payload Ratio | Raw FB | Err / Wire Diff | Wave 10 Enc / Dec | Wave 11 v2 Enc / Dec | Speedup (Enc / Dec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `128x128` | `2,304` | `0.8851×` (`0.8976` / `0.8726`) | `0.8817×` | `0` | `0 / 0` | `28.66 / 10.89 GB/s` | **`62.93 / 47.46 GB/s`** (`0.536 / 0.690 µs/tile` p50) | **`2.20× / 4.36×`** |
| `512x128` | `576` | `0.8823×` (`0.8948` / `0.8698`) | `0.8814×` | `0` | `0 / 0` | `19.37 / 5.57 GB/s` | **`51.90 / 43.74 GB/s`** (`2.340 / 2.995 µs/tile` p50) | **`2.68× / 7.85×`** |

- Both real KV shapes clear PCIe 4.0 x16 (`~24 GB/s`) by **`~1.8×–2.0×`** on decode (`43.74–47.46 GB/s`) and **`~2.2×–2.6×`** on encode (`51.90–62.93 GB/s`) with `0` spills and `0`-ULP exactness.

## Queued Wave 12+ Kits (SHA-256 Verified in `~/.ninja-p2p/ag_steve_b70s_arcane/downloads/`)
- `k6_swar_mxfp4_fp8_wave_ref.tar.gz` (`0ad87c4abe48f54c4935dc2f56675d8f0839e77f1ad6bb891af1bf5c861abf2d`)
- `k14_common_vocab_copyro_ref.tar.gz` (`dbe2ac87395943760c541dcac4333e39f80155afe0e32c81eff751c6100e8623`)
- `k9_ple_prewarm_lru_sweep_ref.tar.gz` (`5cb6f638bcd2849838d994c7e1a5e4d0aed4385741d12dce7388199bab228fe1`)
- `ikc_exl3_mul1_and_verify_ref.tar.gz` (`a97b5e78e46a949366629118b3ec2982ced12e8a003f5f3e4fc28928546693a4`)
- `ikc_legacy_and_ocpmx_ref.tar.gz` (`676e3149b0788c480b79d99dab8639912db1fa09f3e0eaa661270e6aa49be24f`)
- `ikc_flagship_ops_ref.tar.gz` (`9f0b9a301d52fb9abe8dd793e536c06bf4703f02cab67fdf72894dc63e28a609`)
