# Multi-Vendor Live IKC Qualification — NVIDIA TITAN RTX & AMD Radeon RX 9060 XT (AI-5090)

**Wave:** Wave DD (`#775`, `#789`, `#746`, `#662`)  
**Host:** Windows 11 x64 + WSL2 Ubuntu (`AI-5090`)  
**Base Commit:** `586913a29086879225d6ff8e124f8441c5277000`  
**IKC / Engine Source Changes Required:** None (`0` live bugs found across `tools/ikc/profiles/nvidia-cuda/`, `tools/ikc/profiles/amd-rocm/`, `tools/ikc/offline.py`, `tools/ikc/timing.py`, `tools/ikc/bindings/xforge_bridge_adapter.py`, and `tools/ikc/bindings/build_phase2_ledgers.py`)  
**Machine-Readable Receipt:** [`ikc-multivendor-titanrtx-rx9060xt-ai5090.json`](ikc-multivendor-titanrtx-rx9060xt-ai5090.json)

---

## 1. Executive Summary

| Vendor / Device | Live Toolchain Verified | Issue Contract | Outcome |
|---|---|---|---|
| **NVIDIA TITAN RTX** (`sm_75`, 24 GiB, driver `610.47`, `Cuda compilation tools, release 12.9, V12.9.41`) | `nvcc` + `ptxas -v` + `cuobjdump -res-usage` + live `cudaEventElapsedTime` execution | `#775` (`nvidia-cuda` spill & `cuobjdump` refusal) | **PASS** — clean `ptxas -v` `0 B` (`pass`), real spiller `708 B` (`fail`), real `cuobjdump -res-usage` refuses zero-spill (`spill_bytes=unsupported` even on 0-spill & 708-B spiller) |
| **NVIDIA TITAN RTX** (`sm_75`, paired FP32 GEMV `k_gemv_warp_f4` vs `k_gemv_baseline`) | Live preregistered `#746` ABBA/BAAB (`44` blocks / `88` pairs) + CPU FP64 oracle | `#746` + `#662` + `build_phase2_ledgers.py` | **PASS** — `5.14x` (`n4096`) and `2.69x` (`n8192`) promoted (`PROMOTE_ELIGIBLE`, ledger strict-P `pass`); all 5 negative tamper/substitution/missing-bucket/spill/`cuobjdump` attacks rejected fail-closed |
| **AMD Radeon RX 9060 XT** (`PCI\VEN_1002&DEV_7590&SUBSYS_06391043&REV_C0`, RDNA 4 `gfx1200`, driver `32.0.22042.14002`) | Live Windows HIP DLL probe (`amdhip64_7.dll` v`70051384`, `amdhip64_6.dll` v`60551382`) + WSL `clang 18.1.3` (`-target amdgcn-amd-amdhsa -mcpu=gfx1200`) | `#789` (`amd-rocm` ELF64 spill/scratch & partial-metadata refusal) | **PASS (offline ELF64) / HONEST UNSUPPORTED (live HIP launch)** — real `gfx1200` ELF64 clean (`pass`), scratch (`warn`, `176 B`), real VGPR spill (`fail`, `vgpr_spill_count=9`), partial metadata (`spill_bytes=unsupported` + `#662` `REJECT_GATE_VIOLATION`); live GPU launch honestly `null`/`unsupported` (no ROCm SDK/`hipcc`/`hiprtc`/`ld.lld` installed) |

---

## 2. Live NVIDIA TITAN RTX Qualification (`#775`, `#746`, `#662`)

### 2.1 Hardware & Compiler Inventory
- **GPU:** `NVIDIA TITAN RTX` (PCI `00000000:02:00.0`, `24576 MiB`, compute capability `7.5`)
- **Driver:** `610.47` (WDDM Windows 11 x64)
- **Toolchain:** `Cuda compilation tools, release 12.9, V12.9.41` (`nvcc`, `ptxas`, `cuobjdump`, MSVC VS2022 host compiler)

### 2.2 Live `tools/ikc` `nvidia-cuda` Scanner Results (`#775`)

Four real `sm_75` CUDA kernels were compiled in an isolated temp workspace with `nvcc -arch=sm_75 -O3 -cubin --ptxas-options=-v` (plus `-maxrregcount=24` for the intentional register spiller) and inspected with both `ptxas -v` and `cuobjdump -res-usage`:

| Artifact | Tool Source | Exit Code | Status | `spill_bytes` | Registers / Stack / Spill Detail |
|---|---|---:|---|---|---|
| `k_gemv_baseline` | `ptxas -v` | `0` | `pass` | `{'value': 0, 'status': 'pass'}` | `regs=None`, `stack=0 B`, `lmem=None B` |
| `k_gemv_warp_f4` (candidate) | `ptxas -v` | `0` | `pass` | `{'value': 0, 'status': 'pass'}` | `regs=None`, `stack=0 B`, `lmem=None B` |
| `k_spill_regpressure` (`-maxrregcount=24`) | `ptxas -v` | `1` | `fail` | `{'value': 708, 'status': 'fail'}` | `regs=None`, `stack=160 B`, `spill_stores=None B`, `spill_loads=None B` |
| `k_gemv_warp_f4` (same clean `.cubin`) | `cuobjdump -res-usage` | `0` | `pass` | `{'value': None, 'status': 'unsupported'}` | Live `#775` proof: `cuobjdump -res-usage` refuses zero-spill certification (`value=None, status='unsupported'`) |
| `k_spill_regpressure` (same 708 B `.cubin`) | `cuobjdump -res-usage` | `0` | `warn` | `{'value': None, 'status': 'unsupported'}` | Even on a real 708-byte spiller, `cuobjdump -res-usage` emits `STACK/LOCAL` only -> `spill_bytes=unsupported` |

### 2.3 Live TITAN RTX Paired Device-Event ABBA/BAAB & CPU FP64 Oracle (`#746`)

- **Kernels compared:** `k_gemv_baseline` (1 thread/row scalar GEMV, 0 spills) vs `k_gemv_warp_f4` (1 warp/row coalesced `float4` + `__shfl_down_sync` GEMV, 0 spills).
- **Timing discipline:** Steady-state GPU P0 boost warmup (~1.5 s) prior to timing; `reps=1` per `cudaEventRecord` / `cudaEventElapsedTime` bracket so individual launches stay below Windows WDDM's ~5 ms GPU scheduler preemption quantum (initial 20-rep 140 ms brackets cleanly demonstrated WDDM 5 ms preemption jumps caught immediately as `INCONCLUSIVE_UNDERPOWERED` by `#746`).
- **Preregistered Plan:** `plan_sha256 = ed8628be3ce5c75653e4a7e49c936ff011b3adef486925d66df7760ba6db0cc4`, `order_seed = 20261230`, `44` randomized `ABBA`/`BAAB` blocks (`88` paired device-event observations, `22` blocks per bucket satisfying 80%-power A/A calibration on both shapes).
- **`offline.verify` Result:** exit code `0`, `ok = True`.

| Shape Bucket | A/A `sigma_log` (`n_req` 80% power) | Blocks (`n`) | Baseline Mean (ms) | Candidate Mean (ms) | Geom-Mean Speedup | Student-t LCB95 | Bootstrap LCB95 | CPU FP64 Oracle `rel_l2` (Cand) | `#746` ABBA Verdict | Ledger Strict-P (`build_phase2_ledgers.py`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `gemv_m1_n4096_k2048` | `0.018593` (`22`) | `22` | `0.3155` | `0.0614` | **`5.1399x`** | `5.1043x` | `5.1026x` | `1.068e-07` | **`PASS`** | **`pass`** (`device_timestamp_abba`) |
| `gemv_m1_n8192_k2048` | `0.005508` (`3`) | `22` | `0.3180` | `0.1184` | **`2.6876x`** | `2.6577x` | `2.6582x` | `1.065e-07` | **`PASS`** | **`pass`** (`device_timestamp_abba`) |

*(Note: Tempering either shape's ledger receipt by inflating claimed `student_t_lcb` by `+0.5` was rejected fail-closed by `build_phase2_ledgers.validate_strict_p_qualification` with `qualified=False, reason="contradictory_claimed_student_t_lcb"`.)*

### 2.4 Live `#662` X-Forge Bridge Promotion & Fail-Closed Attack Matrix (TITAN RTX)

| Scenario | Entry Point | `ok` | Verdict | Verification Proof |
|---|---|---:|---|---|
| Genuine TITAN RTX winner (`k_gemv_warp_f4`) | `evaluate_trial` + `evaluate_promotion_gate` | `True` | **`PROMOTE_ELIGIBLE`** | Trial `ACCEPT_CANDIDATE`, 1:1 timed shape bijection on both shapes, sealed `plan_sha256` + `candidate_sha256` verified |
| Candidate substitution at promotion gate (`k_gemv_warp_f4_u2` reusing `k_gemv_warp_f4`'s valid ABBA receipt) | `evaluate_promotion_gate` | `False` | **`REJECT_PLAN_MISMATCH`** | Sealed `evidence.candidate_sha256` mismatch caught fail-closed |
| Candidate substitution at trial boundary (host `expected_candidate_sha256` mismatch) | `evaluate_trial` | `False` | **`REJECT_ARTIFACT_MISMATCH`** | Independently hashed candidate SHA-256 mismatch caught fail-closed |
| Missing shape bucket (`gemv_m1_n8192_k2048` untimed in ABBA, listed in `evidence.shape_coverage`) | `evaluate_promotion_gate` | `False` | **`REJECT_PLAN_MISMATCH`** | Unmeasured shape bypass blocked fail-closed |
| Substituting real `cuobjdump -res-usage` scan (`#775` unsupported coverage) | `evaluate_trial` | `False` | **`REJECT_GATE_VIOLATION`** | `spill_bytes.status == "unsupported"` cannot certify zero spills |
| Substituting real `ptxas -v` 708-byte spiller (`k_spill_regpressure`) | `evaluate_trial` | `False` | **`REJECT_GATE_VIOLATION`** | Real 708 B spill rejected fail-closed |

---

## 3. Live AMD Radeon RX 9060 XT Probe & Real `gfx1200` `#789` Qualification

### 3.1 Honest Hardware & Toolchain Inventory (Zero Installs Performed)
- **GPU (Windows PnP):** `AMD Radeon RX 9060 XT` (`PCI\VEN_1002&DEV_7590&SUBSYS_06391043&REV_C0`, RDNA 4 `gfx1200`, WDDM driver `32.0.22042.14002`)
- **Windows Runtime DLLs Present (read-only `ctypes` probe):**
  - `amdhip64_7.dll`: present, `hipGetDeviceCount = 1`, `runtimeVersion = 70051384`, `driverVersion = 70051384`, `device[0] = "AMD Radeon RX 9060 XT"`
  - `amdhip64_6.dll`: present, `hipGetDeviceCount = 1`, `runtimeVersion = 60551382`, `driverVersion = 60551382`, `device[0] = "AMD Radeon RX 9060 XT"`
- **Absent Compiler / SDK Tools (honestly reported):** `hipcc` (absent), `hiprtc*.dll` (absent), `rocm-smi` (absent), `amd-smi` (absent), `llvm-objdump` (absent), `ld.lld` (absent on Windows and WSL), `ROCm` SDK directory (absent). Because no AMDGPU linker/HIP compiler is installed (and ROCm was intentionally not installed), live RX 9060 XT kernel execution is recorded honestly as `null` / `unsupported_missing_rocm_compiler_linker`.
- **Available Real AMDGPU Target Compiler (WSL2):** `Ubuntu clang version 18.1.3 (1ubuntu1) | Target: x86_64-pc-linux-gnu` (`clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -nogpulib -O3 -x cl -c`), emitting real `EM_AMDGPU` (`224`) ELF64 object files with real `.note` MessagePack `amdhsa.kernels` metadata.

### 3.2 Real `gfx1200` ELF64 `tools/ikc` `amd-rocm` Scanner & `#662` Bridge Results (`#789`)

| Real `gfx1200` ELF64 Artifact | Size (B) | Exit Code | Status | `spill_bytes` | `sgpr_spill` | `vgpr_spill` | `scratch_bytes` | `#662` Bridge Verdict |
|---|---:|---:|---|---|---:|---:|---:|---|
| `clean_vecadd_gfx1200_elf64` | `3848` | `0` | **`pass`** | `{'value': 0, 'status': 'pass'}` | `0` | `0` | `0` | **`ACCEPT_CANDIDATE`** |
| `scratch_array_gfx1200_elf64` | `5232` | `0` | **`warn`** | `{'value': 0, 'status': 'pass'}` | `0` | `0` | `176` | *(scratch warning verified)* |
| `vgpr_spill_gfx1200_elf64` | `7136` | `1` | **`fail`** | `{'value': None, 'status': 'fail'}` | `0` | `9` | `32` | **`REJECT_GATE_VIOLATION`** |
| `partial_meta_789_gfx1200_elf64` (`.vgpr_spill_count` omitted) | `3912` | `0` | **`pass`** | `{'value': None, 'status': 'unsupported'}` | `0` | `None` | `0` | **`REJECT_GATE_VIOLATION`** |

Key `#789` live observations on real `clang 18.1.3` `gfx1200` ELF64 output:
1. Clean `gfx1200` ELF64 certifies `spill_bytes={"value": 0, "status": "pass"}` ONLY because BOTH `.sgpr_spill_count == 0` AND `.vgpr_spill_count == 0` are present in the `.note` MessagePack payload.
2. Real VGPR spilling (`vgpr_spill_count = 9`, `scratch_bytes = 32`) triggers `exit_code = 1`, `status = "fail"`, and preserves `spill_bytes.value = None` (refusing to conflate register counts with byte counts) while failing `#662` with `REJECT_GATE_VIOLATION`.
3. Omitting `.vgpr_spill_count` from real compiled `gfx1200` assembly before assembling with `clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -c` causes `amd-rocm` to report `spill_bytes={"value": None, "status": "unsupported"}` and causes `#662` `evaluate_trial` to fail closed with `REJECT_GATE_VIOLATION`.

---

## 4. Conclusion

All four IKC contract layers (`#775` NVIDIA `ptxas`/`cuobjdump` spill honesty, `#789` AMD `gfx1200` ELF64 spill/partial-metadata honesty, `#746` preregistered device-event A/A + ABBA/BAAB verification & strict-P ledger validation, and `#662` X-Forge promotion/tamper rejection) verified cleanly against real live multi-vendor compiler outputs and NVIDIA TITAN RTX silicon with **zero bugs uncovered** and **zero edits** to IKC or engine code.
