# Wave 12 Receipt — `steve-b70s` (CI Step 129 Fix, Track 12A `K2/M2/KVQSA`, Track 12B `K6` SWAR MXFP4/FP8 Live B70 ABBA, Track 12C `I4` `xetile16` Reconciliation + `I4/I6` + `K6/K14/K9`)

- **Date (UTC):** 2027-01-02
- **Host:** `steve-b70s` (4× Intel Arc Pro B70 `devId=0xe223`, Card 0 `0000:23:00.0`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`, driver `1.18.40734+11`, `115 GiB` RAM, `64G` free on `/`)
- **Base commit:** `0973f7b7d4` (`origin/main`)
- **Engine binary:** unchanged dual-installed `b70_engine` SHA-256 `9af04bd42ed00ec412fa28550573702251942a5c5a0d894855754e886ea55536` (no `b70_engine` rebuild required in Wave 12)
- **Models stamp:** `models: opus=claude-opus-5-6(high,12b) kimi=k3.2-flash(high,12a+12c) astra=gpt-6.3-astra(xhigh,12a+12b) carbon=gemini-4-carbon-pro(12c-i4-reconcile+12a+12b+delta) neon=self(ci-fix,i4-i6-verify,aot-bench,gates,ship)`
- **GPU health & disk:** `sudo dmesg | grep -iE "xe.*(reset|hang|fault|gt|bcs|ccs)" | wc -l`: **`162 -> 162` (`DELTA=0`)**; `df -h /`: **`64G` free** (`>= 40G` floor).

## Wave 11 (`0973f7b7d4`) CI Follow-Up — Step 129 Fixed
- `Fast CPU CI` (`#39`), `guides-and-packages` (`#6394`), and `publish-site` (`#1974`) all completed **`success`** on `0973f7b7d4`.
- `repository-hygiene` (`#3839`, run `53299004959`) passed Steps 1..128 and failed only at Step 129 (`arcane/tests/test_b70_engine_cli_flags.py:398`, `test_caller_flags`): `universal_server.py` (`EngineWorker.__init__`) and `b70_engine.cpp:2893` already implement `--audio`, `--tts`, and `--token2wav`, but the test's `values` dict omitted those 3 keys.
- **Fix (`arcane/tests/test_b70_engine_cli_flags.py:397`):** Added `"--audio": "a.gguf", "--tts": "t.gguf", "--token2wav": "t2w"` (zero edits to `universal_server.py` or `b70_engine.cpp`) → **`Ran 17 tests ... OK`**.

## Track 12A — `K2` P1 Fix, Real-GGUF `M2` Gaps, & `KVQSA` MSVC `C4127`
- **12A-1 (`arcane/tests/ref_oracles/k2_never_oom/{k2_never_oom.c,test_k2_never_oom.c}`):**
  - Fixed Carbon Pro's Wave 11 P1 in `k2g_governor_plan_admission()` (`running_requests > 0u`): `YELLOW` now enforces the full VRAM ceiling/reclaimable check (queuing concurrency while keeping `pause_ple_and_prefetch = true`; setting `K2G_ADMIT_NO_PREFETCH` + `projected_free_vram_mib` when it fits), and BOTH `GREEN` and `YELLOW` enforce `host_ceiling_mib` when `> 0ULL` (populating `projected_free_host_mib` when admitted). Overflow-safe subtraction mirrors the `running_requests == 0` path.
  - Verified: `gcc -std=c99 -O2 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror -c` **`nm -u = []`**; **`10/10` tests, `683` assertions, `0` failures**.
- **12A-2 (`arcane/include/runtime/gguf_m2_compat.h`, `arcane/tests/ref_oracles/gguf_m2_compat/{gguf_m2_compat.c,test_gguf_m2_compat.c}`):**
  - Added 8 mainline IQ types to `gm2_ggml_type_t` and `GM2_TYPE_TABLE[]` matching `spec/ikc/layouts/xetile16_v0.md:37-44`: `IQ2_XXS=16 (256,66)`, `IQ2_XS=17 (256,74)`, `IQ3_XXS=18 (256,98)`, `IQ1_S=19 (256,50)`, `IQ3_S=21 (256,110)`, `IQ2_S=22 (256,82)`, `IQ4_XS=23 (256,136)`, `IQ1_M=29 (256,56)`.
  - Appended `uint64_t embedding_length_out;` to `gm2_gemma4_asst_ctx_t`. **Codex Astra 6.3 `xhigh` P1 #1 catch:** `arcane/src/models/gemma4_mtp.hpp:1056,1073-1074,1084-1087` establishes that `embedding_length_out` is the **target hidden width** (`n_embd_tgt`), NOT `vocab_size` (which comes from `token_embd.weight.ne[1]`). Fixed `gm2_normalize_gemma4_assistant_alias` so missing `vocab_size` still fails closed (`GM2_ERR_ALIAS_FINGERPRINT_FAILED`), and `has_target_dims` checks `target_embedding_length` vs `(embedding_length_out ? embedding_length_out : embedding_length)` independently of `target_vocab_size != vocab_size`. Carbon Pro delta verified **`PASS`**.
  - Verified: **`test_wave9_ref_oracles.py` `5/5 OK`** (`8/8` tests, `262,266` assertions in Wave 12 pre-fix run + re-verified post-fix).
- **12A-3 (`arcane/tests/ref_oracles/kvqsa_routing/test_kvqsa_routing.c`):**
  - Fixed MSVC `/W4 /WX` `C4127` constant-conditional warnings at lines 185–186 using ISO C99 compile-time typedef checks (`kvq_chk_q8_0_size`, `kvq_chk_q4_0_size`) + `kvq_rt_size_t(sizeof(...))` wrapper. Carbon Pro verified zero remaining constant-condition `CHECK(...)` calls across the file.
  - Verified: **`8/8` tests, `1,239,383` assertions, `0` failures**.

## Track 12B — Live Card-0 `K6` Branchless SWAR `MXFP4` / `FP8` & Runtime `xe_core_count` (`32/20/16`)
- **File:** `arcane/tests/test_b70_k6_swar_mxfp4_fp8_gpu.cpp` (Opus 5.6, 1,554 lines post-fix, decoupled single-TU, `grf_size<128>`, `fp_control<denorm_f_allow | denorm_hf_allow | round_to_nearest>`, non-reassoc inline vISA `mul_ieee16`).
- **Audits & P1 fix:**
  - Carbon Pro (`9a327389`): **`PASS WITH NOTES` (`0 P0 / 0 P1`)**.
  - Codex Astra 6.3 `xhigh` (`task-20207`): caught **P1 #2** (swallowing wait failures before `sycl::free` / host DMA endpoint unwind). Fixed: `~QueueDrainGuard`, `upload()`, and `download()` abort cleanly on `wait_and_throw()` failure; `~DeviceBuffer` quarantines `ptr` unless `drained == true`. Carbon Pro delta verified **`PASS`**.
- **AOT `bmg_g31` Build & `.ze_info` Audit:**
  - `icpx -std=c++20 -O2 -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel -Iarcane/include arcane/tests/test_b70_k6_swar_mxfp4_fp8_gpu.cpp -o /tmp/w12_k6_swar_gpu`
  - **Build:** **`BUILD_RC=0`**, **`7.823s`** (all 12 `ocloc 26.44` images clean).
  - **`.ze_info`:** `sha256=db6eeb1971a94745791543ddb35081751ec78d609e2da92f10021ca3ea367400`, `images=12`, `kernels=12`, **`spills=0`**, `spill_kernels=[]`, `resource_kernels=[]`, **`private_kernels=0`**, **`thread_buffer_kernels=0`**.
- **Live Card-0 Correctness (`PASSED: B70_K6_SWAR_MXFP4_FP8_GPU_PASS`, `BENCH_RC=0`):**
  - Suite 1 (`MXFP4` FP32, `4,096` pairs): naive single-scale `2^(e8m0-1)` corrupted **`2,004 / 4,096`** pairs (`e8m0 ∈ [129..254]`, `0→NaN=252`, `finite→Inf=1,752`, outside=`0`); **K6 SWAR + split-scale = `0` bit diffs across all `4,096` pairs (`8,192` lanes)**, `126` split scales (`e8m0 >= 129`).
  - Suite 2 (`MXFP4` FP16x2, `4,096` pairs): **`0` bit diffs (`8,192` lanes)**, `14` split scales (`e8m0 >= 241`).
  - Suite 3 (`FP8`, `256` codes each): `E4M3FN` **`0` diffs** (`0x38=3F800000, 0x7F=7FC00000, 0x80=80000000`); `E4M3FNUZ` **`0` diffs** (`0x38=3F000000, 0x7F=43700000, 0x80=7FC00000`).
  - Suite 4 (runtime `xe_core_count` `32/20/16`, `12` configs): **`missed=0, repeated=0, bad_rec=0`**, exact GEMV `bad_rows: mxfp4=0 fp8=0`.
- **Live Card-0 Cold-L2 Interleaved ABBA (`--iters 40`, GPU event timing, `64 MiB` L2 flush before every run; fair 32-lane Baseline A):**

| Benchmark | Shape (`M=1`) | Baseline A (`mean µs` / `GB/s`) | K6 Candidate B (`mean µs` / `GB/s`) | Speedup `B/A` | Accuracy |
|---|---|---:|---:|---:|---|
| MXFP4 (`32,881` `e8m0>=129`) | `4096×4096` (`8.9 MB`) | `56.94` (`A1=62.95, A2=50.93`) / `158.3` | **`44.59`** (`B1=45.04, B2=44.13`) / **`199.9`** | **`1.277×`** (`B2/A2=1.154×`) | `bad_rows=0`, `err=7.41e-03` |
| MXFP4 (`114,795` `e8m0>=129`, 2 K-slices/SG) | `4096×14336` (`31.2 MB`) | `186.40` (`A1=186.64, A2=186.17`) / `167.4` | **`130.11`** (`B1=130.30, B2=129.92`) / **`239.8`** | **`1.433×`** | `bad_rows=0`, `err=9.65e-03` |
| FP8 `E4M3FN` | `4096×4096` (`16.8 MB`) | **`63.86`** (`A1=63.89, A2=63.83`) / **`262.7`** | `73.10` (`B1=73.07, B2=73.12`) / `229.5` | `0.874×` | `bad_rows=0`, `err=1.10e-04` |
| FP8 `E4M3FN` | `4096×14336` (`58.7 MB`) | **`173.16`** (`A1=171.09, A2=175.23`) / **`339.2`** | `185.35` (`B1=186.05, B2=184.65`) / `316.8` | `0.934×` | `bad_rows=0`, `err=2.46e-04` |

- **Honest architectural takeaway:** K6 SWAR + wave folding decisively wins **MXFP4 (`1.277× / 1.433×`)** with exact `e8m0>=129` safety and `0` spills. On bandwidth-bound high-`N` **FP8**, the extra 2-kernel partial-sum write + reduction launch costs `~9–12 µs` against a fair 32-lane single-kernel baseline already hitting `263–343 GB/s` (`0.874× / 0.934×`), confirming K-split wave folding should target compute-heavy decode (`MXFP4`) or low-`N` regimes rather than high-`N` FP8.
- **Runtime `xe_core_count` sweep (`MXFP4 4096×14336`, integer-exact; dispatch plan only on B70, not B580/B50 speeds):** `xe=32` `129.45 µs` (`240.99 GB/s`), `xe=20` `149.74 µs` (`208.33 GB/s`), `xe=16` `132.17 µs` (`236.01 GB/s`), all `max_abs_err=0.0`, `bad_rows=0`.

## Track 12C-1 — `I4` `xetile16` Reconciliation vs `spec/ikc/layouts/xetile16_v0.md` + `I4`/`I6` Verification
- **Carbon Pro reconciliation (`62269b54`) verdict: `INCOMPATIBLE` — held `I4` out of `arcane/include/runtime/` until reconciled.**
  - I4's `ikc_xetile16_*` implements a `[MODEL_ASSUMPTION]` row-contiguous SoA layout (`K % 32 == 0` for 32w types, zero-padded tail rows for `N % 16 != 0`) that is **byte-incompatible** with canonical `xetile16_v0` (`spec/ikc/layouts/xetile16_v0.md`, `spec/ikc/reference/ikc_xetile16.h`, `arcane/include/kernels/registry/xetile16_v0.hpp`, strict `N % 16 == 0, K % 256 == 0` dword-interleaved 16-bit halfword bijection).

| Type | I4 `ikc_dtype_t` | Canonical `type_id` | Status vs `xetile16_v0.md` |
|---|---:|---:|---|
| `Q4_K` | `20` | `12` | Region bounds match (`0/2048/2240`), **internal order incompatible** (row-contiguous vs dword-interleaved + `(d,dmin)` paired) |
| `Q6_K` | `23` | `14` | Region bounds match (`0/2048/3072/3328`), `ql`/`qh`/`scales` **incompatible** (`d` tail matches); missing in `xetile16_v0.hpp` |
| `Q4_0` | missing | `2` | Missing in I4 and `xetile16_v0.hpp` |
| `Q5_0, Q5_1, Q8_0, Q8_1, IQ4_NL` | `21,22,24,25,27` | `6,7,8,9,20` | I4-only `[MODEL_ASSUMPTION]` SoA (conflicts with `q8_0_planar_v1` too) |
| `MXFP4` | `30` | `39` | I4 has raw 17 B decoder, **no `xetile16`** |
| `MXFP8` | `31` | **`44` vs `43`** | **ID clash:** `xetile16_v0.md:47` uses `44` vs `ggml_types.hpp:59` `43`; missing in I4 `xetile16` & `.hpp` (`kMaxBlockHw=72` vs `132`) |
| `IQ4_XS` + 10 others | `26` stub / missing | `23,10,11,...` | Canonical-only |

- **Additional namespace catches:** I4 `ikc_status_t` (negative `-1..-17`) & `enum ikc_dtype` / `IKC_LAYOUT_ROW_MAJOR` / `ikc_fp16_to_f32` / `ikc_f{32,64}_is_finite` collide with `spec/ikc/reference/ikc_core.h`. **Action plan:** keep I4's legacy decoders, `scale_min_k4`, `IQ4_NL`, MLX affine, `128x4` swizzle, FP8/E2M1/UE8M0, and `IKCVEC2` parser under `ikc_lo_*` prefix; rename I4's planar layout to `soatile16` (or drop it) and delegate canonical `xetile16_v0` to `spec/ikc/reference/ikc_xetile16.h`.
- **Standalone Host Verification (`I4` & `I6` in `/tmp/w12_kits/`):**
  - **I4 (`ikc_legacy_and_ocpmx_ref`):** `gcc -O2/-O3` + `clang -O2` **`nm -u = 0`**, C++17 OK, ASan+UBSan `-O0/-O2/-O3`: **`259,539 / 259,539` (`0` failures)**.
  - **I6 (`ikc_flagship_ops_ref`):** `gcc -O2/-O3` **`nm -u = 0`**, `clang -O2` (without `-Wconversion`) **`nm -u = 0`**, C++17 OK, ASan+UBSan `-O0/-O2/-O3`: **`12,726 / 12,726` (`0` failures)**. **Upstream catch:** `clang -Wconversion -Werror` fails at `ikc_flagship_ops.c:3194` (`-Wsign-conversion` on `((scales12[j - 4u] >> 6) << 4)`).

## Track 12C-2 — Vendored `K6`/`K14`/`K9` + `test_wave12_ref_oracles.py`
- Byte-identical MIT-0 vendoring (`cmp` verified; `0` markdown links in READMEs):
  - `arcane/include/runtime/{k6_swar_wave,k14_vocab_copyro,k9_prewarm_lru}.h`
  - `arcane/tests/ref_oracles/{k6_swar_mxfp4_fp8_wave,k14_common_vocab_copyro,k9_ple_prewarm_lru_sweep}/{*.c,test_*.c,README.md}`
  - `arcane/tests/test_wave12_ref_oracles.py`
- Verified **`5/5 OK`** (`6.937s`): `nm -u = []` on all 3; `k6` **`343,133 / 343,133`**, `k14` **`4,033 / 4,033`**, `k9` **`41,219 / 41,219`**, **`REAL_GGUF_ORACLE_PROBE: OK`** (`Agent-Venus-35BA3B-IQ2_S.gguf` + `gemma-4-E4B-it-Q4_K_M.gguf`).

## Queued for Wave 13+ (SHA-256 Verified in `~/.ninja-p2p/ag_steve_b70s_arcane/downloads/`)
- `k3_wddm_batch_and_cache_oracle_ref.tar.gz` (`168ab1fce424bddea571028375dc179b9dcae2bf35c429acb412cc907e3f7c40`)
- `k4_b580_moe_streaming_and_combine_ref.tar.gz` (`4818d9447d41aed1ed72fb86cdfe12dee4fbc3d576c645342b32a1194360595b`)
- `k5_s8x8_prefill_and_grf_guard_ref.tar.gz` (`822d93df6f8773ca1bfe523ed9b97e5d689ec7ee6a6e88efa922ba9c67ebd178`)
- `ikc_exl3_mul1_and_verify_ref.tar.gz` (`a97b5e78e46a949366629118b3ec2982ced12e8a003f5f3e4fc28928546693a4`)
- `ikc_legacy_and_ocpmx_ref.tar.gz` (`676e3149b0788c480b79d99dab8639912db1fa09f3e0eaa661270e6aa49be24f`, pending `soatile16`/`ikc_lo_*` reconciliation)
- `ikc_flagship_ops_ref.tar.gz` (`9f0b9a301d52fb9abe8dd793e536c06bf4703f02cab67fdf72894dc63e28a609`, pending Clang `L3194` cast fix)
- K1 Phase 2 `WCS`/`WCA` expansion to `Qwen4`.
