# IKC v2 Normative Spec: XMX Dual-Chain / FTZ / TF32-RZ Numerics, Fail-Closed FP8/FP4 Tags, and Xe2 `grf==256` Launch Gate

- **License:** `MIT-0`
- **Status:** Draft v2.0 (internal IKC v2 `I2` delta; gates Hybrid Phase 4 & `ikc.pyz audit-pack`)
- **Date:** 2027-01-02
- **Evidence Policy:** Claims below cite repository research documents from the originating `I2` spec kit (`arXiv:2612.37941`, `arXiv:2612.38215`, and internal research notes — note that the external `research/*.md` drafts cited below are not checked into this repository checkout). Anything not directly backed by a verified citation or live silicon receipt is explicitly tagged **`[MODEL_ASSUMPTION]`** or **`[UNVERIFIED]`**.

---

## 1. Intel XMX `dpas.8x8` Numerical Semantics (`arXiv:2612.37941`)

Cited from the `I2` kit summaries of `arXiv:2612.37941` (`arXiv:2612.37941v1`, Dec 22, 2026) (`research/kernel_and_hybrid_optimizations.md` §1.5, `research/spec_xe2_runtime_and_kernel_wins.md` §4.2/§4.4, and `research/spec_p2p_two_lane_and_hybrid_transport.md` §2.3.3 — external drafts):

1. **Dual-chain even/odd accumulation:**
   - Systolic `dpas.8x8` (`depth=8, repeat=8`; `k=16` for BF16/FP16, `k=8` for TF32) splits products into two chains:
     - Chain `X` accumulates `c` + even-indexed products (`ℓ = 0, 2, 4, ...`).
     - Chain `Y` starts at `0` + odd-indexed products (`ℓ = 1, 3, 5, ...`).
   - FMA size is `2`; alignment uses `e_a + e_b` with **27 fractional bits and NO sticky bit**.
   - Intermediate chain results undergo RD truncation before final RNE `X + Y` merge.
   - **Cancellation asymmetry:** Placing `{1, -1, ±2^-30}` across chain `X` vs chain `Y` produces **different FP32 results** (`-2^-27` vs `0`).
2. **Subnormal (FTZ) behavior inside DPAS (architecture-dependent — see Wave 8 `BMG-G31` receipt below!):**
   - *Prior `arXiv:2612.37941v1` summary (Data Center GPU Max 1550, not `BMG-G31`):* reported BF16/TF32 DPAS always FTZ subnormal inputs, accumulator `c`, and outputs, and FP16 DPAS preserving subnormal inputs while FTZ-ing accumulator `c`.
   - *Live `Intel Arc Pro B70` (`BMG-G31`, `8086:E223`, `driver 1.18.40734+11`) receipt:* **`CR0.0` governs `FP16` subnormal inputs AND FP32 accumulator/outputs** — explicit `denorm_ftz` (`cr0.0 = 0x40000000`) flushes **all 7 FP16 subnormal input products AND `c`** to `0`, while `denorm_allow` (`cr0.0 = 0x400004C0`) preserves all subnormals across `FP16`, `BF16`, and `TF32` (and `BF16`/`TF32` subnormal inputs × `2^20` do **not** flush even under `denorm_ftz`).
   - Consequence for SWAR `E2M1` unpack: `unpack_e2m1_to_fp16_scaled` emits `±0.5` as FP16 subnormals `0x0200`/`0x8200` (`× 2^-14`) and **folds `2^14` into the FP32 `UE8M0` scale** (`ldexpf(1.0f, e8m0 - 127 + 14)`). Multiplying the raw FP16 value by `0x7400` in FTZ vector FP16 ALU flushes `±0.5` to `±0.0`.
3. **TF32 round-toward-zero (RZ) low-13-bit truncation:**
   - **TF32 DPAS truncates (RZ) the low 13 bits** of FP32 inputs (`bits & 0xFFFFE000u`) rather than RNE.
   - **NaN mutation hazard:** Any FP32 NaN whose payload bits sit exclusively in `[12:0]` (e.g., `0x7F800001` or `0xFF801FFF`) silently mutates into **`±Inf`** (`0x7F800000` / `0xFF800000`)!
   - Do **not** rely on TF32 DPAS to preserve NaN payloads or pass low-13-bit poison sentinels (`0x7FC01234` survives only because bit 22 is set; low-13-bit-only sentinels are destroyed).
4. **Cross-vendor non-bit-exactness & replay rule:**
   - Never expect bit-exact FP32 parity between Intel XMX `DPAS`, scalar FP32, AMD `WMMA`, and NVIDIA `MMA`. Gate kernels against an **FP64 golden oracle** with declared per-mode tolerance envelopes (`IKC_NO_FMA` CPU vs GPU matrix-core bounds).
   - Per `arXiv:2612.38215` (*Seam*), BF16 replay checks mask drift (reported `209/260` prompts in BF16 vs `0/260` in FP32); perform authoritative parity checks in **FP32/FP64**, never BF16.
   - `[VERIFIED on Intel Arc Pro B70 BMG-G31]` — Wave 8 live silicon receipt (`steve-b70s`, `8086:E223`, `driver 1.18.40734+11`, `ed917334e2`, `arcane/tests/test_b70_dpas_canary_gpu.cpp`):
     - **`icpx 2026.3` compiler trap (`libiga64.so.2` verified):** `[[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", ...)]]` on `SYCL_ESIMD_KERNEL` functor `operator()` emitted **byte-identical** `or cr0.0, 0x400004C0` (denorm-allow) for both `denorm_ftz` and `denorm_allow` (even under `-ffast-math -ftz`). Switching to **lambda** `syclex::properties{sub_group_size<1>, grf_size<128>, fp_control<Mode>}` genuinely toggled `cr0.0` (`0x40000000` FTZ vs `0x400004C0` allow; `SCALAR_FTZ_CONTROL ftz=0x00000000 allow=0x00400000`). **Always disassemble `cr0.0` or co-locate a scalar denorm probe before trusting functor `add_ir_attributes_function`.**
     - **`ocloc 26.44` flag note:** `-Xs "-device bmg -options -fno-fast-math"` is rejected (`invalid api option: -fno-fast-math`); pass `-fno-fast-math` to `icpx` only, with `-Xs "-device bmg_g31"`.
     - **BMG-G31 `FP16 DPAS` (`P3`, `3/10`, `float_mode_dependent=9/10`):** Differs from the Max 1550 summary above — on `BMG-G31`, explicit `denorm_ftz` (`cr0.0 = 0x40000000`) flushes **all 7 FP16 subnormal input products AND subnormal `c`** to `0x00000000`, while `denorm_allow` (`cr0.0 = 0x400004C0`) preserves all (`0x0200*1=0x38000000`, `0x0001*1=0x33800000`, `0x0001*0x0001=0x27800000`). SWAR `E2M1` paths on `BMG-G31` **MUST** verify `cr0.0` `denorm_allow` in ISA.
     - **BMG-G31 `BF16` & `TF32 DPAS` (`P2`/`P4`, `8/12`, `float_mode_dependent=7/12` each):** Under explicit `denorm_ftz`, subnormal FP32 `c` and outputs flush to `0`, **but subnormal `BF16`/`TF32` inputs × `2^20` (normal result) do NOT flush** (`0x07000000`, `0x0A7E0000`, `0x09FF8000`, `0x05800000`). Under `denorm_allow`, all subnormals are preserved.
     - **BMG-G31 Dual-Chain (`P1`, `136` cases, `arXiv:2612.37941` Alg 1 `(k/2)%2` BF16/FP16 & `k%2` TF32) & `TF32-RZ` (`P5`, `21/21 MATCH`, `float_mode_dependent=0`):** `canon c=1 XX/YY (-1,-e)` → `0xB2000000` (`-2^-27`) for BF16/TF32/subnorm-FP16 (`denorm_allow`; subnorm-FP16 flushes to `0x00000000` under `denorm_ftz`), `0xB3000000` (`-2^-25`) for normal `FP16 (one=4, e=2^-28)`, `(-1,+e)` → `0x00000000`; `P5`: `0x7F800001 -> 0x7F800000`, `0xFF801FFF -> 0xFF800000`, `0x7FC01234 -> 0xFFC00000`, `0x7F7FFFFF -> 0x7F7FE000`, `c=0x7F800001 -> 0xFFC00000`. `CONTROL_ASYM PASS` across all 3 dtypes.

---

## 2. FTZ, `-cl-denorms-are-zero`, `-ffast-math`, and Cross-Vendor Hazards

### 2.1 Why Silent FTZ Breaks LLM Kernels
FP16 subnormals start below `2^-14 ≈ 6.1e-5`; FP32 subnormals start below `2^-126 ≈ 1.18e-38`. Under FTZ:
- `RMSNorm` variance + `eps = 1e-6` in `half` underflows to `0` → `rsqrt(0)` → `NaN`/`Inf`.
- `softmax` `exp(x - max)` tail weights flush to `0`.
- `GDN` `log_alpha` / decay gates and tiny quantized scales drift or collapse.
- `Gumbel-Max` sampler `u = (u32 >> 8) * 2^-24` hits `0` (or subnormal flushed to `0`) → `-log(0) = +Inf` → `-log(+Inf) = -Inf`/`NaN`.
- `SWAR E2M1` (`±0.5 * 2^-14`) and `E4M3FN` (all 14 subnormals `* 2^-8`) flush to `±0.0` if passed through FTZ vector FP16 ALU before scale folding.

**Mandatory IKC v2 rule:** Accumulate `RMSNorm` sums-of-squares, `softmax` `(m, l)`, `GDN` state/recurrence/`log_alpha`, boundary scale reductions, and `Gumbel-Max` sampling strictly in **FP32** (or FP64 in reference oracles).

### 2.2 Per-Backend Flag & Hardware Matrix

| Backend | Compiler / Default Math Behavior | Verified Hazards & Notes | Required IKC v2 Gate Policy |
| :--- | :--- | :--- | :--- |
| **Intel Xe2 (`bmg_g21` / `bmg_g31`)** | `icpx` / `ocloc` enables FTZ / `-cl-denorms-are-zero` automatically at **`-O1/-O2/-O3`** per Intel DPC++ docs (note: `icpx 2026.3` ESIMD functor `add_ir_attributes_function` emitted `cr0.0=0x400004C0`; lambda `fp_control<>` genuinely toggles `cr0.0`). OpenCL default allows FMA contraction; `vload_half`/`vstore_half` preserve denormals while image ops and `-cl-denorms-are-zero` flush (`KhronosGroup/OpenCL-Docs#1288`). | On `BMG-G31` (`8086:E223`), explicit `denorm_ftz` flushes FP16 subnormal inputs + `c` and BF16/TF32 `c`/out (but **not** BF16/TF32 subnormal inputs × `2^20`), while `denorm_allow` preserves all subnormals (see §1.2 receipt); no native FP8/MXFP4 DPAS on BMG; `bmg_g21`/`bmg_g31` forbid `OpCapability Float64` in SPIR-V (`XE2004` / `xe2/spv-float64`). | Forbid `-cl-denorms-are-zero` on FTZ-sensitive kernels (`rms_norm`, `layer_norm`, `softmax`, `gdn`, `e2m1`, `e4m3`, `fp8_unpack`, `subnorm`, `norm`, samplers). Forbid `-cl-fast-relaxed-math`, `-cl-unsafe-math-optimizations`, `-ffast-math`, `-Ofast`. Use `-fno-fast-math` + `-cl-fp32-correctly-rounded-divide-sqrt` for samplers/norms. |
| **AMD RDNA4 (`gfx1200`, RX 9060 XT)** | `hipcc` defaults to `-ffp-contract=fast`. Wave32 execution. | Native OCP `E4M3FN`/`E5M2` (NOT CDNA3 `E4M3FNUZ`!). `[UNVERIFIED]` Exact per-dtype RDNA4 `gfx1200` `denorm_mode` hardware/HIP compiler defaults for `f16`/`bf16`/`f32` have not been receipted in local docs. | Forbid `-ffast-math`, `-Ofast`, `-fdenormal-fp-math=preserve-sign`/`positive-zero` in parity builds; pin `-ffp-contract=off` for CPU/strict parity checks (`[MODEL_ASSUMPTION]` verify `hipcc` flag behavior on live `gfx1200`). |
| **NVIDIA CUDA (`sm_75`, TITAN RTX)** | `nvcc` defaults to `-fmad=true`, `--ftz=false`. | **`sm_75` lacks native BF16 Tensor Cores and native FP8**. Requires `STRICT_FP32_PROMOTE` for `BF16→FP16` when `|x| > 32768.0` (`DIAG_CLAMP_32768` forbidden in Lossless Gate 3!). | Forbid `--use_fast_math` and `-ftz=true`/`--ftz=true` in parity/FTZ-sensitive builds; keep `--ftz=false`. |
| **Apple Metal** | `[UNVERIFIED]` Local research docs do not contain a live Metal FTZ/denorm silicon receipt. `[MODEL_ASSUMPTION]` Metal Shading Language historically defaults to fast-math unless `-fno-fast-math` / safe math mode is explicitly selected — verify against the target Xcode/Metal SDK before promoting any Metal backend receipt. | Compiler diagnostics report `spilled` and threadgroup memory. | Fail-closed scan bans `-ffast-math`, `fastMathEnabled = true/YES`, and `mathMode = .fast` in parity manifests/sources (`[MODEL_ASSUMPTION]` exact API spelling may vary by SDK version). |

### 2.3 Policy Reconciliation Note (`audit_xe2_pack.py` vs Older External Draft Wording)
- The `I2` spec kit notes that `research/spec_ci_and_test_matrix_2027.md` line 466 (an external research draft **not present in this repository checkout**) contained older prose stating `-cl-denorms-are-zero` is enabled for FP16/BF16 kernels using subnormal decode paths.
- That wording **conflicts** with `spec_xe2_runtime_and_kernel_wins.md` §4.2/§4.3, `audit_xe2_pack.py`, and the IKC v2 `audit-pack` gate (`XE2005` / `NUM001`), which **forbid** `-cl-denorms-are-zero` on FTZ-sensitive kernels (including `e2m1`/`e4m3`/`fp8_unpack`/`subnorm`/norm/softmax/GDN) because FTZ corrupts `±0.5` SWAR subnormals and small norms.
- **Normative rule for IKC v2 (authoritative in this repo):** [tools/audit_xe2_pack.py](../tools/audit_xe2_pack.py) + `ikc.pyz audit-pack` ([tools/ikc/profiles/intel-xe/numerics.py](../tools/ikc/profiles/intel-xe/numerics.py)) govern. `-cl-denorms-are-zero` is **forbidden** on FTZ-sensitive kernels and global flags; it is permitted **only** on explicitly tagged non-sensitive pure-XMX/compute kernels declaring `"ftz_policy": "require"` (or banned everywhere under `--forbid-all-denorms-are-zero`). If `spec_ci_and_test_matrix_2027.md` is ever imported into this repository, reconcile line 466 to match this rule before committing.

### 2.4 Rule-ID Mapping (`tools/audit_xe2_pack.py` ↔ `ikc.pyz audit-pack`)

When `ikc.pyz audit-pack` delegates to [tools/audit_xe2_pack.py](../tools/audit_xe2_pack.py), native `xe2/*` findings map onto `XE2001`–`XE2006` (preserving the source rule ID in SARIF `properties.sourceRuleId`):

| `ikc.pyz audit-pack` Rule | `tools/audit_xe2_pack.py` Rule | Meaning |
| :--- | :--- | :--- |
| `XE2001` | `xe2/grf256-wg-limit` (`simd_size == 16`) | `grf_count == 256 && simd_size == 16 && wg_size > 512` (`0x78000013` crash guard) |
| `XE2002` | *(extended by `numerics.py`)* | `grf_count == 128 && simd_size == 16 && wg_size > 1024` |
| `XE2003` | `xe2/spill-mem`, `xe2/scratch-mem`, `xe2/private-mem` | Non-zero spill, scratch, or private memory |
| `XE2004` | `xe2/spv-float64` *(+ text `.spvdis` scan)* | Forbidden `OpCapability Float64` or `OpTypeFloat 64` |
| `XE2005` | *(extended by `numerics.py`)* | Forbidden `-cl-denorms-are-zero` / `DenormFlushToZero` on FTZ-sensitive kernel |
| `XE2006` | `xe2/grf-limit`, `xe2/spv-invalid`, `xe2/parse-error` *(+ manifest SHA-256)* | Invalid GRF count, corrupt SPIR-V, parse failure, or manifest digest mismatch |
| `NUM001`–`NUM006` | *(added by `numerics.py`)* | Fast-math/FTZ flags, extended `grf==256` guard, ambiguous tags, dialect/backend mismatches, TF32-RZ NaN / accum checks, integrity errors |

---

## 3. Explicit Fail-Closed Tensor Format Tags (No Ambiguous Aliases)

Generic tags `"fp8"`, `"e4m3"`, `"fp4"`, and `"e2m1"` are **INVALID** across IKC v2 manifests, P2P `arcane-cap-v1` capability advertisements, hybrid boundary handshakes, and kernel dispatch tables. Parsers and loaders **must fail closed** (non-zero exit / `IKC_NUM_ERR_AMBIGUOUS_DTYPE` or `IKC_NUM_ERR_DIALECT_MISMATCH`).

### 3.1 FP8 Dialects: `fp8_e4m3fn` vs `fp8_e4m3fnuz` (vs `fp8_e5m2`)

| Property | `fp8_e4m3fn` (OCP E4M3FN) | `fp8_e4m3fnuz` (CDNA3 FNUZ) | `fp8_e5m2` (OCP E5M2) |
| :--- | :--- | :--- | :--- |
| Bit layout (`S/E/M`) | `1 / 4 / 3` | `1 / 4 / 3` | `1 / 5 / 2` |
| Exponent bias | **`7`** | **`8`** | `15` |
| Signed zero (`-0.0`) | **Yes (`0x80`)** | **NO (`0x80` is NaN!)** | Yes (`0x80`) |
| NaN encoding(s) | **`0x7F` and `0xFF`** | **`0x80` only** | `e=31, m!=0` |
| Infinities | None | None | `0x7C` (`+Inf`), `0xFC` (`-Inf`) |
| Max finite value | **`448.0` (`0x7E` / `-448.0` `0xFE`)** | **`240.0` (`0x7F` / `-240.0` `0xFF`)** | `57344.0` |
| Min positive normal | `2^-6` (`0x08`) | `2^-7` (`0x08`) | `2^-14` (`0x04`) |
| Subnormals (`e=0, m=1..7`) | `±m * 2^-9` (14 finite codes) | `±m * 2^-10` (14 finite codes) | `±m * 2^-16` (6 finite codes) |
| Primary target families | Blackwell (`sm_120`), RDNA4 (`gfx1200`), SWAR unpack on Xe2 | CDNA3 (`gfx942`) only (`[MODEL_ASSUMPTION]` exact SKU check) | OCP FP8 (range-heavy) |

**Why silent mixing is catastrophic:** Byte `0x38` decodes to `1.0` in `fp8_e4m3fn` vs `0.5` in `fp8_e4m3fnuz` (silent **2× scale error**); `0x7F` is **NaN** in `fp8_e4m3fn` vs **`+240.0`** in `fp8_e4m3fnuz`; `0x80` is **`-0.0`** in `fp8_e4m3fn` vs **NaN** in `fp8_e4m3fnuz`.

**SWAR `E4M3FN` caveat:** Branchless `unpack_e4m3fn_to_fp16_scaled(c8)` emits `FP16 * 2^-8` (fold `256.0f` into FP32 scale). Raw `0x7F`/`0xFF` map to `±480.0` (`0x3F80`/`0xBF80`) unless `#ifdef ARC_FP8_STRICT_NAN` maps `(c8 & 0x7Fu) == 0x7Fu` to `0x7E00u` (or loader rejects `0x7F`/`0xFF` in weight tensors).

### 3.2 FP4 Dialects: `mxfp4` vs `nvfp4`

| Property | `mxfp4` (OCP MXFP4) | `nvfp4` (NVIDIA FP4) |
| :--- | :--- | :--- |
| Element format | `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) | `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) |
| Block size (`elements/scale`) | **`32`** (`16 B` packed + `1 B` scale = `17 B`) | **`16`** (`8 B` packed + `1 B` scale = `9 B`) |
| Block scale dtype | **`UE8M0`** (`2^(e - 127)`, `0x00 = 2^-127`, `0xFF = NaN`) | **`fp8_e4m3fn`** (finite; `0x7F`/`0xFF` = NaN) |
| Global tensor scale | **None** | **Yes (`FP32` global scale)** |
| Scale interleave note | Optional `128×4` (`FlashInfer#4087`) must be explicitly flagged | `sm_120` native or register prefold on FP8 TC (`[UNVERIFIED]` live in this kit) |

**Fail-closed rules:**
- `mxfp4 != nvfp4`. Never pair across hybrid stages, P2P workers, or loaders.
- Reject `mxfp4` paired with `fp8_e4m3fn` scale or `block_size != 32`.
- Reject `nvfp4` paired with `ue8m0`/`e8m0` scale or `block_size != 16`.
- Note on `UE8M0` `0x00`: `0x00` decodes to **`2^-127`** (NOT `0.0`); `0xFF` decodes to `NaN`.

---

## 4. Xe2 `grf==256 && wg_size > 512` Launch Gate (`0x78000013`)

- **Verified failure mode (`tools/audit_xe2_pack.py` `xe2/grf256-wg-limit` / `XE2001`):** `ocloc` can compile a `256`-GRF SIMD16 kernel with `wg_size = 1024` at **`0 B` spill**, and then `zeKernelCreate` crashes at load time with **`0x78000013`** (`ZE_RESULT_ERROR_INVALID_KERNEL_ATTRIBUTE_VALUE`).
- **Rule:**
  - `grf_count == 256 && simd_size == 16` ⇒ **`wg_size <= 512`** (`XE2001` hard error).
  - `grf_count == 128 && simd_size == 16` ⇒ **`wg_size <= 1024`** (`XE2002` hard error).
  - If `grf_count == 256` (or `-ze-opt-large-register-file` is set) and `simd_size` is **omitted/unknown**, `NUM002` conservatively fails when **`wg_size > 512`**.
  - `[MODEL_ASSUMPTION]` On Xe2, `grf_count == 256 && simd_size == 32` is not permitted to bypass the `wg_size <= 512` gate without a verified live `zeKernelCreate` receipt.
- **Required mitigations (defense in depth):**
  1. **Build/CI static gate:** [tools/audit_xe2_pack.py](../tools/audit_xe2_pack.py) + `ikc.pyz audit-pack` (`XE2001`–`XE2006` + `NUM001`–`NUM006`), inspecting `.ze_info` / `.ze_info.json`, compile flags, and source macros/attributes (watch `sycl::group_barrier` lowering bumping GRF `128 → 256`!).
  2. **Compile-time C++ guard:** `static_assert` where GRF/WG are template constants.
  3. **Runtime load guard (right before `zeKernelCreate`):** Call `ikc_num_check_xe2_launch(grf_count, simd_size, wg_size)` (or equivalent C++ assert) and fail closed before calling into Level Zero.
  4. **Failure repro tip:** Keep `SYCL_LAUNCH_BLOCKING=1` **OFF** during perf runs; enable it only inside retry-on-fault capture scripts.

---

## 5. Companion Reference Files & Open Verification Items

- [spec/ikc/reference/ikc_numerics_canary.h](../spec/ikc/reference/ikc_numerics_canary.h) / [ikc_numerics_canary.c](../spec/ikc/reference/ikc_numerics_canary.c) / [test_ikc_numerics_canary.c](../spec/ikc/reference/test_ikc_numerics_canary.c): Pure ISO C99, MIT-0, zero-heap (`nm -u` verified) bit-exact codecs, SWAR unpack verifiers, TF32-RZ NaN-mutation detector, dual-chain/FTZ canaries, tag parser/validator, and Xe2 launch guard.
- [tools/ikc/profiles/intel-xe/numerics.py](../tools/ikc/profiles/intel-xe/numerics.py) / [tools/tests/test_ikc_numerics_gate.py](../tools/tests/test_ikc_numerics_gate.py): Stdlib Python CLI bundled into `ikc/ikc.pyz` (`audit-pack` / `audit-numerics`) extending `tools/audit_xe2_pack.py` (`NUM001`–`NUM006` + `XE2001`–`XE2006`, SARIF v2.1.0 output).
- **Open `[UNVERIFIED]` / `[MODEL_ASSUMPTION]` items:**
  1. ~~Live `Arc Pro B70` (`bmg_g31`) DPAS dual-chain cancellation & `DPAS.fp16` subnormal retention trace capture.~~ **DONE (Wave 8, `ed917334e2`, §1.2).**
  2. Live AMD RDNA4 (`gfx1200`) `hipcc` denormal/FTZ compiler default receipt.
  3. Live Apple Metal SDK fast-math/FTZ default & diagnostic format receipt.
  4. `grf_count == 256 && simd_size == 32 && wg_size > 512` `zeKernelCreate` behavior on `bmg_g21`/`bmg_g31`.
