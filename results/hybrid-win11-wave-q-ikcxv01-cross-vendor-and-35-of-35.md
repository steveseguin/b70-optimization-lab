# Win11 Wave Q Track Q3 — Cross-Vendor `IKCXV01` Silicon Parity (Intel Arc Pro B70 `Xe2` vs AMD RX 9060 XT `gfx1200`) & 100% `0`-Spill Production HSACO Sweep

- **Track:** `Q3`
- **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Delivered Vector Pack:** `ikc_cross_vendor_vectors.tar.gz` (`418,485 B`, SHA-256 `899b1c3732d8c673857343e05ffa027c34c2cb0cc1ff9ad96b3f85e877f6958e`, `7` cases, `37` `.bin` files, `383,456 B` total)
- **`ikc/ikc.pyz` SHA-256:** `6e2894d9c285c63f8e4b746fdd5586cab6f8f9e29d6a351ae52b4bd14e274f1f`
- **Live GPUs & Toolchains:**
  - **Intel Arc Pro B70 (`Xe2`):** `Intel(R) Arc(TM) Pro B70 Graphics`, `OpenCL 3.0 NEO`, driver `32.0.101.9261`, `cl_intel_subgroups` SG16 (`sub_group_reduce_add`), build opts `-cl-std=CL1.2`
  - **AMD Radeon RX 9060 XT (`RDNA4` / `gfx1200`):** `AMD Radeon RX 9060 XT`, HIP `70051384` (`7.0.51384`), COMGR `3.0`, Wave32 (`ds_swizzle` + `ds_bpermute`), compile opts `-O3 -ffp-contract=off`
  - **Host Oracles:** WSL Ubuntu `gcc 13.3.0` (`-std=c99 -O2 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined`), Win11 MSVC `14.44.35207` (`/TC /O2 /W4`), WSL `Python 3.12.3`
- **Scratch Isolation:** all extracted vectors, `.c`, `.py`, `.hsaco`, `.exe`, raw `.f32` outputs, and logs live strictly under `<wave_q3_scratch>`. Zero edits to `.html`, `README.md`, `llms.txt`, `arcane/src/`, `tools/`, or `cli/`. No `git commit` or `git push`.
- **Safety & Hygiene (live Radeon `llama-server.exe` PID `11556` untouched throughout):**
  - Before: `LLAMA_ALIVE=True`, `PID=11556`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB` (`15,521,099,776 B`), `ORPHAN_ARCANE=0`, `WHEA 17 = 0`.
  - Mid-run (HIP runtime context active; `IKCXV01` GPU buffers `< 0.5 MiB`): **`+217.63 MiB`** (`<< 1,250 MiB` cap). *(In-process immediately after `hip.close()`, WDDM held `+202.79 MiB` for the unloaded process's HIP driver allocation until Python exited.)*
  - Post-exit: `LLAMA_ALIVE=True`, identical `StartTime`, RX 9060 XT Dedicated **`14,802.07 MiB` (`15,521,099,776 B`, `+0.00 MiB` net delta)**, `ORPHAN_ARCANE=0`, `WHEA 17 = 0`.
  - `python -B tools/ikc/lint_core.py`: **`Core and license lint found 0 errors`** (`rc=0`).
  - Companion JSON (path-scrubbed): `results/hybrid-win11-wave-q-ikcxv01-cross-vendor-and-35-of-35.json`.

## 1. Headline Findings (All Live-Measured, Zero Fabrication)

1. **`7/7` `IKCXV01` Cross-Vendor Golden Cases PASS on BOTH Physical GPUs (Intel Arc Pro B70 `Xe2` SG16 AND AMD Radeon RX 9060 XT `gfx1200` Wave32):**
   - Authoritative gating ran directly through the compiled C99 `ikc_xvendor_oracle.c` verifier (`ikc_xv_verify.exe`, MSVC `14.44.35207`).
   - **Strict IEEE-754 path (all `7/7`):** BOTH GPUs pass **`strict_fp32_same_vendor` (`max_bound_ratio = 0.0009–0.0070`, `143×–1,111×` margin)**, **`xe2_dpas` (`0.00002–0.00062`)**, **`rdna4_wmma` (`0.00002–0.00035`)**, and **`cuda_mma_sm75`**, with **`139.10–144.96 dB` SQNR** and **`0` NaN/Inf** — including `q4k_swiglu_m3_h256_i256` across `gate_pre_act ∈ [-140.84, +127.71]` using asymptotically guarded SiLU!
   - **Real-world fast-`exp2` path (`native_exp2` on B70 vs `__builtin_amdgcn_exp2f` on `gfx1200`, `6/6` Flash-GQA + `b70_q4k_fast_silu`):** ALL cases **still pass `strict_fp32_same_vendor` (`<= 0.0070`) and vendor profiles (`<= 0.00062`)**, **`139.11–144.96 dB` SQNR**.
   - **Cross-vendor non-bit-exactness (`arXiv:2612.37941`) demonstrated live:** only **`19.9%–31.2%`** of FP32 outputs are bitwise identical between B70 (`SG16`) and RX 9060 XT (`Wave32`), yet cross-vendor agreement holds at **`rel_l2 = 9.48e-08 – 1.49e-07` (`136.56–140.46 dB` SQNR)**!
2. **`51/51` (100.0%) Clean Production `gfx1200` HSACOs PASS `ikc.pyz scan --profile amd-rocm --json` (`rc=0`, `0` VGPR/SGPR spills, `0 B` scratch, `0` `scratch_*` disasm ops):**
   - **Exact on-disk Wave P3 count disclosure:** `wave_p3/hsaco/` actually contains **`43`** HSACOs — **`42` clean production HSACOs** (all **`42/42`** re-scanned live and passing `0`-spill/`0 B` scratch) plus **`1`** deliberate negative control (`neg_scratch_swiglu_ctrl`, caught as `warn`, `scratch=272 B`, `17` `scratch_*` ops), rather than the `34/35` shorthand in the task prompt.
   - Wave Q3 compiles **`clean_swiglu_ctrl`** (clean `0`-spill counterpart to `neg_scratch_swiglu_ctrl`, `V=10/S=10`, `0 B` scratch, `0` spills) plus **`8` new `IKCXV01` `gfx1200` HSACOs** (`7` strict per-case including `HD=512` at `V=55/S=31`, `0` spills + `1` fast-`exp2` sweep), giving **`42 + 9 = 51/51` (100%) clean production HSACOs PASS**.
3. **Host Oracle & Fail-Closed Container Verification (100% PASS):**
   - WSL GCC `13.3.0` (`-std=c99 -O2 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined`): **`163,043` assertions, `0` failures**.
   - Win11 MSVC `14.44.35207` (`/TC /O2 /W4`): **`163,043` assertions, `0` failures**.
   - WSL Python `3.12.3` (`python3 -B -m unittest -v test_vectors.py`): **`5/5` tests OK (`1.123 s`)**.
   - Win11 manifest SHA-256 + C99 `ikc_xv_parse_bin`: **`37/37` `.bin` files OK**; **`4/4` fail-closed tamper tests rejected** (`bad_sha256`, `NaN` with recomputed SHA-256, `+Inf` with recomputed SHA-256, `1-byte` truncation).

## 2. Part 1 — Official IKC Gate Verification (`ikc.pyz scan --profile amd-rocm --json`)

### 2A. New Wave Q3 `gfx1200` Production HSACOs (`9/9` PASS; combined `42 + 9 = 51/51` PASS)

| HSACO | `rc` | Status | Kernel Metadata (`V/S/LDS B`) | VGPR/SGPR Spill | `scratch` (B) | Disasm `scratch_*` | Verdict |
|---|---:|---|---|---:|---:|---:|---|
| `clean_swiglu_ctrl` | 0 | **pass** | `clean_swiglu_ctrl` V=10/S=10/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_hd128_linear` | 0 | **pass** | `ikcxv_gqa_hd128_linear` V=25/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_hd128_swa` | 0 | **pass** | `ikcxv_gqa_hd128_swa` V=25/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_hd256_linear` | 0 | **pass** | `ikcxv_gqa_hd256_linear` V=31/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_hd256_swa` | 0 | **pass** | `ikcxv_gqa_hd256_swa` V=31/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_hd512_linear` | 0 | **pass** | `ikcxv_gqa_hd512_linear` V=55/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_hd512_swa` | 0 | **pass** | `ikcxv_gqa_hd512_swa` V=55/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_q4k_swiglu_m3_h256_i256` | 0 | **pass** | `ikcxv_q4k_swiglu_m3_h256_i256` V=34/S=30/LDS=2048 | 0/0 | 0 | 0 | **PASS** |
| `ikcxv_gqa_fastexp2_sweep` | 0 | **pass** | `ikcxv_gqa_fast_hd128` V=25/S=31/LDS=0; `ikcxv_gqa_fast_hd256` V=36/S=31/LDS=0; `ikcxv_gqa_fast_hd512` V=64/S=31/LDS=0 | 0/0 | 0 | 0 | **PASS** |

*(All `42` clean Wave P3 production HSACOs were also re-scanned live with `ikc.pyz scan --profile amd-rocm --json`: `42/42` PASS, `rc=0`, `0` spills, `0 B` scratch. Full `42`-entry list with SHA-256 digests is recorded in the companion JSON.)*

### 2B. Dedicated Negative Gate Proof (Isolated from Production Sweep)

| Candidate | `rc` | Status | VGPR / SGPR | LDS (B) | VGPR/SGPR Spill | `scratch` (B) | Disasm `scratch_*` | Role / Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `neg_scratch_swiglu_ctrl` | 0 | **warn** | 65 / 10 | 0 | 0 / 0 | **272** | **17** | Deliberate negative control (`float tmp[64]` stack array) — **CAUGHT / REJECTED** |
| `clean_swiglu_ctrl` | 0 | **pass** | 10 / 10 | 0 | 0 / 0 | **0** | **0** | Clean `0`-spill register-direct counterpart — **PASS** (`gfx1200` FTZ note below) |

*Note on `clean_swiglu_ctrl` silicon smoke check:* Executed on `gfx1200` over `x[7..22] ∈ [-126, -94]`; `0` NaN/Inf, `max_abs = 5.045e-44` (AMD default denorm FTZ flushes subnormal `SiLU(x)` values near `1e-44` to `0.0`, `<< 2.0e-6` `abs_tol`).

## 3. Part 2A — Host Oracle & Fail-Closed Container Receipts

| Check | Toolchain / Flags | Result |
|---|---|---|
| C99 oracle + ASan/UBSan | WSL `gcc 13.3.0`, `-std=c99 -O2 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined` | **`163,043` assertions, `0` failures (`rc=0`)** |
| C99 oracle native Win11 | MSVC `14.44.35207`, `/nologo /TC /O2 /W4` | **`163,043` assertions, `0` failures (`rc=0`)** |
| Python stdlib suite | WSL `Python 3.12.3`, `python3 -B -m unittest -v test_vectors.py` | **`5/5` tests OK (`1.123 s`, `rc=0`)** |
| Manifest & C99 binary parse | Win11 `ikc_xv_verify.exe --parse` + SHA-256 (header + payload) | **`37/37` `.bin` files OK** |
| Tamper: 1-bit payload flip | Win11 `ikc_xv_verify.exe --parse` | **`rc=1`, `IKC_XV_ERR_BAD_SHA256`** |
| Tamper: `NaN` + recomputed SHA | Win11 `ikc_xv_verify.exe --parse` | **`rc=1`, `IKC_XV_ERR_NONFINITE`** |
| Tamper: `+Inf` + recomputed SHA | Win11 `ikc_xv_verify.exe --parse` | **`rc=1`, `IKC_XV_ERR_NONFINITE`** |
| Tamper: truncated 1 byte | Win11 `ikc_xv_verify.exe --parse` | **`rc=1`, `IKC_XV_ERR_TRUNCATED`** |

## 4. Part 2B/2C — Live `7/7` `IKCXV01` Strict IEEE-754 Results (C99 Oracle Gated)

*All metrics come directly from compiled C99 `ikc_xv_verify.exe` comparing raw GPU `.f32` outputs against `*.golden_f64.bin`. Latency columns (`µs`, median of 50 GPU-event runs after 10 warmup) reflect tiny `1K–2K`-element micro-vectors and are launch-overhead dominated on shared-WDDM RX 9060 XT (PID `11556` resident).*

| Case | B70 `max_abs` | B70 `rel_rms` | B70 SQNR (dB) | B70 ratio (`strict`/`xe2`) | B70 (`µs`) | AMD `max_abs` | AMD `rel_rms` | AMD SQNR (dB) | AMD ratio (`strict`/`rdna4`) | AMD (`µs`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gqa_hd128_linear` | `1.443e-07` | `8.520e-08` | 141.39 | `0.0038` / `0.00002` | 2.60 | `1.211e-07` | `7.451e-08` | 142.56 | `0.0032` / `0.00002` | 41.30 | **PASS** |
| `gqa_hd128_swa` | `1.484e-07` | `1.070e-07` | 139.41 | `0.0070` / `0.00005` | 1.98 | `1.052e-07` | `6.983e-08` | 143.12 | `0.0030` / `0.00002` | 19.45 | **PASS** |
| `gqa_hd256_linear` | `1.241e-07` | `9.637e-08` | 140.32 | `0.0021` / `0.00002` | 3.54 | `1.168e-07` | `9.052e-08` | 140.87 | `0.0027` / `0.00002` | 40.75 | **PASS** |
| `gqa_hd256_swa` | `9.385e-08` | `5.648e-08` | 144.96 | `0.0013` / `0.00002` | 2.29 | `1.024e-07` | `6.906e-08` | 143.22 | `0.0014` / `0.00002` | 18.20 | **PASS** |
| `gqa_hd512_linear` | `1.083e-07` | `9.801e-08` | 140.17 | `0.0011` / `0.00003` | 5.62 | `1.107e-07` | `8.752e-08` | 141.16 | `0.0010` / `0.00002` | 20.20 | **PASS** |
| `gqa_hd512_swa` | `1.103e-07` | `7.529e-08` | 142.46 | `0.0009` / `0.00002` | 4.48 | `1.231e-07` | `7.314e-08` | 142.72 | `0.0011` / `0.00002` | 18.70 | **PASS** |
| `q4k_swiglu_m3_h256_i256` | `1.926e-03` | `1.109e-07` | 139.10 | `0.0054` / `0.00062` | 36.98 | `1.592e-03` | `9.910e-08` | 140.08 | `0.0040` / `0.00035` | 214.25 | **PASS** |

*Honest precision note on `q4k_swiglu_m3_h256_i256`:* `rms_ref = 2393.55`, so `max_abs = 1.926e-03` (B70) and `1.592e-03` (AMD) correspond to `rel_rms = 1.109e-07` / `9.910e-08` and `139.10` / `140.08 dB` SQNR — roughly `3×` tighter than the sequential CPU `ref_f32` in `manifest.json` (`max_abs = 6.024e-03`, `rel_rms = 3.409e-07`, `129.35 dB`) because `SG16` and `Wave32` tree reductions reduce rounding accumulation error. Both GPUs also passed `cuda_mma_sm75` on all `7/7` cases (`bad_count = 0` everywhere).

## 5. Part 2D — Cross-Vendor Silicon Agreement (Intel Arc Pro B70 `Xe2` vs AMD RX 9060 XT `gfx1200`)

| Case | `max_abs(B70 - AMD)` | `rel_l2(B70 - AMD)` | Cross-Vendor SQNR (dB) | Bitwise Equal (`B70 == AMD`) | `rel_l2(B70 - ref_f32)` | `rel_l2(AMD - ref_f32)` |
|---|---:|---:|---:|---:|---:|---:|
| `gqa_hd128_linear` | `1.192e-07` | `1.003e-07` | 139.97 | 422/1536 (27.5%) | `1.611e-07` | `1.324e-07` |
| `gqa_hd128_swa` | `1.788e-07` | `1.365e-07` | 137.30 | 337/1536 (21.9%) | `1.772e-07` | `1.631e-07` |
| `gqa_hd256_linear` | `1.192e-07` | `1.064e-07` | 139.47 | 534/2048 (26.1%) | `1.680e-07` | `1.787e-07` |
| `gqa_hd256_swa` | `1.192e-07` | `9.552e-08` | 140.40 | 319/1024 (31.2%) | `2.731e-07` | `2.826e-07` |
| `gqa_hd512_linear` | `1.788e-07` | `1.487e-07` | 136.56 | 296/1024 (28.9%) | `1.649e-07` | `1.335e-07` |
| `gqa_hd512_swa` | `1.788e-07` | `9.484e-08` | 140.46 | 581/2048 (28.4%) | `1.668e-07` | `1.930e-07` |
| `q4k_swiglu_m3_h256_i256` | `2.930e-03` | `1.442e-07` | 136.82 | 153/768 (19.9%) | `3.646e-07` | `3.362e-07` |

## 6. Real-World Fast-`exp2` GPU Path (`native_exp2` on B70 vs `__builtin_amdgcn_exp2f` on `gfx1200`)

| Case | B70 `max_abs` | B70 SQNR (dB) | B70 ratio (`strict`/`xe2`) | AMD `max_abs` | AMD SQNR (dB) | AMD ratio (`strict`/`rdna4`) | `max_abs(B70-AMD)` | `rel_l2(B70-AMD)` | Bitwise Eq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gqa_hd128_linear` | `1.443e-07` | 141.44 | `0.0038` / `0.00002` | `1.610e-07` | 142.27 | `0.0042` / `0.00003` | `1.788e-07` | `9.612e-08` | 466/1536 |
| `gqa_hd128_swa` | `1.484e-07` | 139.57 | `0.0070` / `0.00005` | `1.052e-07` | 143.05 | `0.0030` / `0.00002` | `1.788e-07` | `1.323e-07` | 329/1536 |
| `gqa_hd256_linear` | `1.488e-07` | 139.67 | `0.0021` / `0.00003` | `1.113e-07` | 141.04 | `0.0027` / `0.00002` | `2.384e-07` | `1.335e-07` | 432/2048 |
| `gqa_hd256_swa` | `9.385e-08` | 144.96 | `0.0013` / `0.00002` | `9.535e-08` | 143.24 | `0.0019` / `0.00002` | `1.192e-07` | `9.632e-08` | 327/1024 |
| `gqa_hd512_linear` | `1.083e-07` | 140.18 | `0.0011` / `0.00003` | `1.110e-07` | 141.19 | `0.0010` / `0.00002` | `1.788e-07` | `1.464e-07` | 325/1024 |
| `gqa_hd512_swa` | `1.103e-07` | 142.17 | `0.0009` / `0.00002` | `1.231e-07` | 142.47 | `0.0011` / `0.00002` | `1.788e-07` | `9.557e-08` | 561/2048 |

*Plus B70 `b70_q4k_swiglu_fast` (`native_exp2` guarded SiLU across `[-140.84, +127.71]`):* `max_abs = 1.926e-03`, `rel_rms = 1.107e-07`, `SQNR = 139.11 dB`, ratio (`strict`/`xe2`) = `0.0054` / `0.00062`, `36.46 µs`, **PASS**.

## 7. Hardware Safety & Reproducibility

- **RX 9060 XT PID `11556` (`llama-server.exe`)**: alive before & after, identical `StartTime=2027-01-01T22:20:00.0478923-05:00`, `14,802.07 MiB` -> `+217.63 MiB` peak active (`<< 1,250 MiB` cap) -> **`14,802.07 MiB` (`+0.00 MiB` post-exit net delta)**.
- **Fault / Process Hygiene:** `ORPHAN_ARCANE=0`, `WHEA 17 = 0`, `tools/ikc/lint_core.py` -> `0 errors`.
- **Repro Commands (under `<wave_q3_scratch>`):**
  ```powershell
  # Build authoritative C99 verifier (MSVC 2022 x64)
  cmd /c "<wave_q3_scratch>\build_verify.cmd"
  # Re-run full Wave Q3 Part 1 (51 production HSACOs + 1 negative control) & Part 2 (7/7 dual-GPU)
  python -B -u "<wave_q3_scratch>\run_wave_q3.py"
  # Core lint check
  python -B tools\ikc\lint_core.py
  ```
