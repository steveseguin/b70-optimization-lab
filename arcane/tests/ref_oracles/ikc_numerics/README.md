# IKC v2 Numerics & FP8/FP4 Fail-Closed Spec Kit (`MIT-0`)

Net-new `MIT-0` reference kit completing the `I2` numerics delta (`BACKLOG_2027.md` Track 5):
- **`xmx_ftz_tf32_numerics_spec.md`** — Concise normative spec covering `arXiv:2612.37941` XMX dual-chain / FTZ / TF32-RZ semantics, `-cl-denorms-are-zero` / `-ffast-math` / FTZ hazards across Xe2 / RDNA4 / CUDA `sm_75` / Metal, explicit `fp8_e4m3fn` vs `fp8_e4m3fnuz` & `mxfp4` vs `nvfp4` fail-closed tags, and the `grf==256 && wg_size > 512` (`0x78000013`) gate.
- **`ikc_numerics_canary.h` / `ikc_numerics_canary.c` / `test_ikc_numerics_canary.c`** — Pure ISO C99, zero-heap (`nm -u` clean, not even `-lm`), bit-exact codecs, SWAR unpack verifiers, TF32-RZ NaN-mutation classifier, FTZ subnormal & dual-chain canaries, fail-closed tag/descriptor/backend validators, and Xe2 launch guard.
- **`ikc_numerics_gate.py` / `test_ikc_numerics_gate.py`** — Stdlib Python 3.12 CLI gate **extending (not duplicating)** `ci_hygiene_bundle/audit_xe2_pack.py` (`XE2001`–`XE2006` + `NUM001`–`NUM006`, SARIF v2.1.0 output).

---

## Quick Verification

### 1. C99 Reference Oracle & Zero-Heap Check
```bash
# Object-level zero-heap check
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -c ikc_numerics_canary.c -o /tmp/ikc_numerics_canary.o
nm -u /tmp/ikc_numerics_canary.o
rm -f /tmp/ikc_numerics_canary.o

# ASan/UBSan test run
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -fsanitize=address,undefined \
    ikc_numerics_canary.c test_ikc_numerics_canary.c \
    -o /tmp/test_ikc_numerics_canary
/tmp/test_ikc_numerics_canary
rm -f /tmp/test_ikc_numerics_canary
```

### 2. Python Gate Unit Tests & Standalone Run
```bash
python3 -m unittest -v test_ikc_numerics_gate.py

python3 ikc_numerics_gate.py \
    --dir <artifacts_or_source_dir> \
    --audit-xe2-pack <path/to/audit_xe2_pack.py> \
    --sarif out/ikc-numerics.sarif.json
```

---

## Integration: `AI-5090` (`ikc.pyz audit-pack`)

1. Copy/vendor `ikc_numerics_gate.py` alongside `tools/ikc/audit_xe2_pack.py` (keep `audit_xe2_pack.py` untouched — `ikc_numerics_gate.py` imports it dynamically via `--audit-xe2-pack`, `AUDIT_XE2_PACK_PATH`, or sibling lookup).
2. Wire `ikc.pyz audit-pack` to invoke `ikc_numerics_gate.main(...)` (or subprocess `python3 ikc_numerics_gate.py --dir <pack_dir> --sarif <out.sarif>`), passing:
   - `--forbid-all-denorms-are-zero` on `Lossless`, norm/softmax/GDN, and sampler packs.
   - Default mode (forbids `-cl-denorms-are-zero` on sensitive kernels/global flags while allowing explicitly scoped `ftz_policy: "require"` on non-sensitive pure-XMX GEMM kernels) on general engine packs.
3. Add the C99 zero-heap check (`nm -u` asserting no `malloc`/`calloc`/`realloc`/`free`) and `test_ikc_numerics_canary` ASan/UBSan run to `Fast CPU CI`.
4. Upload the emitted SARIF v2.1.0 (`XE2001`–`XE2006` + `NUM001`–`NUM006`) via `github/codeql-action/upload-sarif@v3`.
5. Keep `xmx_ftz_tf32_numerics_spec.md` linked from `IKC-OCP-MX.md` and `spec/ikc/README.md`.

---

## Integration: `steve-b70s` (Hybrid Phase 4 Gate)

1. **Before `zeKernelCreate` (Xe2 / `bmg_g21` / `bmg_g31`):** Include `ikc_numerics_canary.h` and fail closed if `ikc_num_check_xe2_launch(kmeta.grf_count, kmeta.simd_size, kmeta.wg_size) != IKC_NUM_OK` (prevents load-time `0x78000013` crash).
2. **At Hybrid Boundary Handshake (`B70` ↔ `RX 9060 XT` / `TITAN RTX`):**
   - Parse and validate both peers' tags via `ikc_num_parse_dtype_tag()`, `ikc_num_validate_pair()`, `ikc_num_validate_quant_desc()`, and `ikc_num_validate_backend_dtype()`. Reject generic `"fp8"`/`"e4m3"`/`"fp4"`/`"e2m1"` and any `fp8_e4m3fn` ↔ `fp8_e4m3fnuz` or `mxfp4` ↔ `nvfp4` mismatch immediately.
   - On `TITAN RTX` (`sm_75`) inbound `BF16` activations, call `ikc_num_f32_to_bf16_rne(v, &exceeds)` (or range check `|v| > 32768.0f`) and enforce `STRICT_FP32_PROMOTE` for Lossless parity Gate 3.
3. **In Phase 4 Parity Harness:**
   - Run the FTZ canary (`ikc_num_check_ftz_canary_f32`, `ikc_num_check_ftz_canary_fp16_subnorm`) against kernel outputs to confirm `±0.5` SWAR subnormals and `2^-149` FP32 subnormals are not silently flushed.
   - Log `ikc_num_dual_chain_probe()` results alongside FP64 oracle SQNR; do **not** require bit-exact cross-vendor FP32 DPAS/WMMA/MMA equality, and keep parity checks in **FP32/FP64** (never BF16, per `arXiv:2612.38215`).
   - Run `ikc_numerics_gate.py` over Phase 4 `.ze_info.json`, `.spv`, `manifest.json`, and kernel headers/build scripts before promoting any `Hybrid` receipt.

---

## License

`MIT-0` (Zero-Clause MIT) across all files in this kit.
