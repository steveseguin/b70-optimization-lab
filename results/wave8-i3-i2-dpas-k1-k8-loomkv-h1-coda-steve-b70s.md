# Wave 8 Receipt — `steve-b70s` (`I3` Live, `I2` Gate, BMG-G31 DPAS Silicon Canary, K1 Gemma-4 26B-A4B, Real B70 LoomKV, `K8`/`H1`/`K2b+K12b` Oracles)

- **Wave ID:** `steve-b70s-wave8-i3-i2-dpas-k1-k8-loomkv-h1-coda`
- **Date:** 2027-01-02 (UTC)
- **Host:** `steve-b70s` (`4× Intel Arc Pro B70`, `8086:E223`, `BMG-G31`, `driver 1.18.40734+11`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`, `115 GiB` RAM, `/` `64G` free, `/mnt/raid-models` `3.1T` free)
- **Base commit:** `52387b09fc` (rebased cleanly onto AI-5090's Wave S; zero file overlap)
- **models:** `opus=claude-opus-5-6(high,8a-tests)` `kimi=k3.2-flash(high,8bc-oracles)` `astra=gpt-6.3-astra(xhigh,ro-audit-dpas-iga)` `carbon=gemini-4-carbon-pro(ro-audit+delta-verifier:PASS-0/0/3)`
- **`b70_engine` binary:** unchanged (`e51d438136f60a9bf001558c5c9729d3276ebcb0e995494460eeb25b534151d4`) — zero edits to `arcane/src/**`, existing `arcane/include/**`, `deepseek41_*`, `mla_moe_tu.cpp`, `hybrid/`, `universal_server.py`, or `b70_engine.cpp`
- **GPU Faults:** `xe` reset/hang/fault count `162 -> 162` (**`DELTA=0`** across all live GPU tests, KV dumps, and Gemma-4 26B K1 sweeps)

---

## Track 8A — `I3` Live B70, `I2` Numerics Gate, and Real BMG-G31 `dpas.8x8` Silicon Canary

### 1. `I3` `q8_0-planar@1` (`sycl_esimd_dot.cpp`) — Promoted `SYNTAX_ONLY` → `LIVE_VERIFIED`
- **File:** `arcane/tests/ikc_xvendor/test_ikc_sycl_esimd_dot_b70.cpp` (self-contained, MIT-0, `sub_group_size<1>`, `grf_size<128>`)
- **Two real kit issues caught on `icpx 2026.3` / `ocloc 26.44`:**
  1. `sycl_esimd_dot.cpp:164`: `const esimd::simd<float, 32> xv` fails `xv.bit_cast_view<uint32_t>()` under `icpx 2026.3` (non-const lvalue required) — fixed by removing `const`, plus switching to kernel functor `get(properties_tag)` (zero `-Wdeprecated-declarations`).
  2. Kit README's suggested `-Xs "-device bmg -options -fno-fast-math"` is rejected by `ocloc 26.44` (`invalid api option: -fno-fast-math`). Pass `-fno-fast-math` to `icpx` only, with `-Xs "-device bmg_g31"`.
- **Compile & `.ze_info`:** `5.031s` AOT `bmg_g31` (`-std=c++20 -O2 -fp-model=precise -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`), **`audit_xe2_pack: PASS (files=1, errors=0, warnings=0)`** (`1` kernel, `grf_count=128`, `simd_size=1`, `0` spills/private/scratch/SLM).
- **Live B70 (`8086:E223`, driver `1.18.40734+11`):** **`IKC_I3_SYCL_ESIMD_B70_PASS 25/25`**
  - Positive vs independent FP64 oracle (`5/5`): `int8_extremes_mixed_signs` (`bits_equal=4/4`, `0.000e+00`), `signed_zero` (`4/4`, `0.000e+00`), `fp16_scale_range` (`6/6`, `0.000e+00`, incl. `0x0001`/`0x03FF`/`0x0400`/`0x8001`/`0x8200`/`0x7BFF`), `cancellation` (`max_err/bound=1.021e-01`), `random_64x1024` (`max_err/bound=2.541e-02`, `bits_equal=15/64`).
  - Negative fail-closed (`20/20`, `0x7FC01234` sentinel untouched): `Q8I0`/`MXF4`/`NVF4`/`FP32`/`BF16`/`FP8_E4M3FN`/`FP8_E4M3FNUZ`, `N=0`/`K=0`/`K=32`, null pointers, `±Inf`/`NaN` scales (other rows valid), `±Inf`/`NaN` `x` (all rows fail-closed), finite-input FP32 overflow.

### 2. `I2` Numerics Canary & `NUM001–006` Gate Scan
- **C99 oracle (`ikc_numerics_canary.c`):** zero-heap `nm -u` (`__stack_chk_fail` only), ASan+UBSan `-Wall -Wextra -Werror -Wpedantic -ffp-contract=off`: **`checks=2164 failures=0`**.
- **Repo header/build scan (`NUM001–006`):** `370` source files (`arcane/include/runtime=90`, `arcane/include/kernels=70`, `arcane/src/models=210`) + `arcane/CMakeLists.txt` + `arcane/scripts/build.sh` + `arcane/tools/b70_engine.cpp` = **`0` findings**.
  - *API mismatch documented:* the standalone kit `ikc_numerics_gate.py` expected `audit_mod.Finding` class whereas repo `tools/audit_xe2_pack.py` (`--self-test` `13/13 PASS`) uses dict `_make_finding(...)`. (AI-5090 integrated `NUM001–006` directly into `ikc.pyz` in `52387b09fc`.)

### 3. Live B70 (`BMG-G31`) `xmx::dpas<8,8,float>` Silicon Canary (`arXiv:2612.37941`)
- **File:** `arcane/tests/test_b70_dpas_canary_gpu.cpp` (compiled clean `-Wall -Wextra -Werror` AOT `bmg_g31`, **`audit_xe2_pack: PASS (files=1, errors=0, warnings=0)`**, `6` kernels, `grf_count=128`, `simd_size=1`, `0` spills).
- **Critical `icpx 2026.3` compiler trap caught via `libiga64.so.2` disassembly (Astra P1-A + Carbon Pro P1-1):**
  - `[[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", ...)]]` on ESIMD functor `operator()` emitted **byte-identical** `or cr0.0, 0x400004C0` (denorm-allow!) for **both** `denorm_ftz` and `denorm_allow` (even under `-ffast-math -ftz`).
  - Switching to lambda `syclex::properties{sub_group_size<1>, grf_size<128>, fp_control<Mode>}` emitted **distinct `cr0.0` masks**:
    - `denorm_ftz`: **`or cr0.0, 0x40000000`** (`1073741824`) → `SCALAR_FTZ_CONTROL ftz=0x00000000`
    - `denorm_allow`: **`or cr0.0, 0x400004C0`** (`1073743040`) → `SCALAR_FTZ_CONTROL allow=0x00400000`
  - All 3 `CONTROL_ASYM` (`BF16`/`FP16`/`TF32` row/lane-varying integer+`0.5` matrix controls) **PASS**.
- **Measured B70 (`8086:E223`, driver `1.18.40734+11`) results (`B70_DPAS_CANARY_DONE probes=5`):**
  - **P0 (exact controls):** `3/3 MATCH`, `float_mode_dependent=0`.
  - **P1 (dual-chain cancellation, `136` cases, `float_mode_dependent=20`; `arXiv:2612.37941` Alg 1 `(k/2)%2` for BF16/FP16 & `k%2` for TF32):**
    - `BF16` & `TF32` & normal `FP16 (one=4, e=2^-28)`: `canon c=1 XX/YY (-1,-e)` → `0xB2000000` (`-2^-27`) / `0xB3000000` (`-2^-25`); `(-1,+e)` → `0x00000000`.
    - `BF16` `c=0`: `XXX`/`YYY` preserve `±e` (`0x30800000`/`0xB0800000`); `XXX e first`/`XXY`/`XYX`/`XYY`/`YYX` yield `0x00000000` (`+e`) and `0xB2000000` (`-e`).
    - `FP16` subnormal-operand variant (`one=1, e=2^-30`): **flushes to `0x00000000` under `denorm_ftz`**, matches `BF16` under `denorm_allow`.
  - **P2 `BF16` (`spec_match=8/12`, `float_mode_dependent=7`):** Under `denorm_ftz`, subnormal FP32 `c` and outputs flush to `0`, **but subnormal `BF16` inputs × `2^20` (normal result) do NOT flush** (`0x07000000`, `0x0A7E0000`). Under `denorm_allow`, all subnormals are preserved.
  - **P3 `FP16` (`spec_match=3/10`, `float_mode_dependent=9`):** **Major SWAR `E2M1` trap verified live** — under `denorm_ftz` (default ESIMD!), **ALL 7** FP16 subnormal input products **AND** subnormal `c` flush to `0x00000000`. Under `denorm_allow`, **ALL** subnormal inputs (`0x0200*1=0x38000000`, `0x0001*1=0x33800000`, `0x0001*0x0001=0x27800000`) and subnormal `c` are preserved (contradicting `xmx_ftz_tf32_numerics_spec.md` §1.2, which was based on Max 1550).
  - **P4 `TF32` (`spec_match=8/12`, `float_mode_dependent=7`):** Under `denorm_ftz`, subnormal FP32 `c` and outputs flush to `0`, **but subnormal `TF32` inputs × `2^20` (normal result) do NOT flush** (`0x09FF8000`, `0x05800000`). Under `denorm_allow`, all subnormals are preserved.
  - **P5 `TF32-RZ` truncation / NaN mutation:** **`21/21 MATCH`, `float_mode_dependent=0`** (`0x7F800001 -> 0x7F800000`, `0xFF801FFF -> 0xFF800000`, `0x7FC01234 -> 0xFFC00000`, `0x7F802000 -> 0xFFC00000`, `0x3F801001 -> 0x3F800000`, `0x3F803000 -> 0x3F802000`, `0xBF801FFF -> 0xBF800000`, `0x7F7FFFFF -> 0x7F7FE000`, `c=0x7F800001 -> 0xFFC00000`).

---

## Track 8B — Real K1 Non-PLE AB/BA (`B70_PREFILL_LAYER_SLICE=2` vs `0`) on Gemma-4 26B-A4B

- **Model:** `/mnt/raid-models/models/unsloth--gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (`15.7 GiB`, 30 layers, non-PLE, `--ctx 8192 --slots 1 --mode lossless --kv f16`)
- **Stderr confirmation:** `[Gemma4] B70_PREFILL_LAYER_SLICE=2: text prefill in 15 slices of 2 layers (stash 2.75 MiB)` (`2.75 MiB <= 12.0 MiB` budget, `4.36×` headroom)
- **AB/BA order:** `0, 2, 2, 0` (3 timed reps/run = `n=6` samples/mode, `64` greedy tokens generated per run)

| Prompt Len | `slice=0` min / p50 / p99 / max (ms) | `slice=0` p50 tok/s | `slice=2` min / p50 / p99 / max (ms) | `slice=2` p50 tok/s | p50 Ratio | `ndiff` |
| ---: | :---: | ---: | :---: | ---: | ---: | ---: |
| `2048` | `3468.99 / 3483.15 / 3495.66 / 3495.98` | `588.0` | `3473.58 / 3486.81 / 3497.09 / 3497.23` | `587.4` | **`0.9990×`** | **`0`** |
| `4096` | `7274.81 / 7283.61 / 7296.68 / 7296.98` | `562.4` | `7276.52 / 7286.30 / 7297.17 / 7297.47` | `562.2` | **`0.9996×`** | **`0`** |

- **Takeaway:** Real non-PLE layer slicing runs at **`<= 0.10%` p50 overhead** (`+0.49 ms` p99 at `4K`), **`2.75 MiB` stash**, and **`ndiff = 0`** across all runs.

---

## Track 8C — Real B70 `Qwen3-4B` KV Dump → LoomKV TileStream Compression Ratios

- **Method (zero `b70_engine` rebuild):** Dumped real lossless FP16 KV checkpoint via existing `--prefix-cache-dir` + `PC save` (`Qwen3-4B-Q4_K_M.gguf`, `positions=512`, `36` layers, `kv_dim=1024`, payload `75,497,472 B`, `6,322` FP16 subnormals; `Devstral-24B` confirmed `prefix_ckpt=0` as intended).
- **Tool:** `arcane/tests/ref_oracles/loomkv_tilestream/bench_real_kv_loomkv.c` (verified clean under `-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined`; strict overflow checks, `endian_tag`, `positions > 0`, `parse_u32_pos`, `shapes_evaluated == 0` fail-closed).
- **Source dtype note:** Arcane `DenseGraph` stores KV in **FP16 (`sycl::half`)**. Below are both `FP16 -> BF16 (RNE)` (benchmarking LoomKV's native lossless BF16 codec on real B70 activations, `0`-ULP BF16 roundtrip `memcmp == 0`) and unmodified `RAW_FP16_BYTES`.

| Mode & Tile | Slice | Tiles | Raw (B) | Packed (B) | Wire Ratio | Payload Ratio | Pri / Sec / Esc | `raw_fb` | Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `FP16->BF16 512x128` | ALL K | `288` | `37,748,736` | `26,608,976` | **`0.7049×`** | `0.7043×` | `91.74% / 8.01% / 0.25%` | `0` | `0` |
| `FP16->BF16 512x128` | ALL V | `288` | `37,748,736` | `26,328,364` | **`0.6975×`** | `0.6969×` | `95.21% / 4.73% / 0.07%` | `0` | `0` |
| `FP16->BF16 512x128` | **ALL K+V** | `576` | `75,497,472` | `52,937,340` | **`0.7012×`** | **`0.7006×`** | `93.47% / 6.37% / 0.16%` | **`0`** | **`0`** |
| `FP16->BF16 128x128` | **ALL K+V** | `2304` | `75,497,472` | `53,073,068` | **`0.7030×`** | **`0.7005×`** | `93.52% / 6.32% / 0.16%` | **`0`** | **`0`** |
| `RAW_FP16_BYTES 512x128` | ALL K+V | `576` | `75,497,472` | `75,543,552` | `1.0006×` | `1.0000×` | `0% / 0% / 0%` | `576` | `0` |
| `RAW_FP16_BYTES 128x128` | ALL K+V | `2304` | `75,497,472` | `75,681,792` | `1.0024×` | `1.0000×` | `0% / 0% / 0%` | `2304` | `0` |

- **Per-layer spot check (`FP16->BF16 512x128`):** `L0 K 0.7094× / V 0.6990×`, `L18 K 0.7049× / V 0.6965×`, `L35 K 0.7020× / V 0.6969×` — every layer beats the `0.72×` target (mathematical floor `11/16 = 0.6875×` payload). Raw FP16 triggers `100%` raw fallback cleanly because FP16's 2 mantissa bits in the high byte multiply symbol count by `4×`.

---

## Pure-Host MIT-0 Oracles Wired (`K8`, `H1`, `K2b+K12b`, `K11`, `I2`)

- **5 verbatim headers** in `arcane/include/runtime/`: `ikc_numerics_canary.h`, `loomkv_tilestream.h`, `plateautree_gdn.h`, `hybrid_wc_ring.h`, `vmm_pool_coda.h`.
- **17 verbatim kit files** in `arcane/tests/ref_oracles/{ikc_numerics,loomkv_tilestream,plateautree_gdn,hybrid_wc_ring,bigrabbit_coda_vmm}/` + `bench_real_kv_loomkv.c` + `arcane/tests/test_wave8_ref_oracles.py`.
- **Verification:**
  - `python3 -m unittest -v arcane/tests/test_wave8_ref_oracles.py`: **`Ran 5 tests in 16.253s — OK (skipped=1)`** (`nm -u` zero-heap across all 5 `.o`s, ASan+UBSan `-Wall -Wextra -Werror -Wpedantic -ffp-contract=off` all 5 suites, C++20 `-I arcane/include` header/extern-C smoke, `K8 B<=3..4` gate verifying `max_wide_batch==3` default / `4` alt / `5` rejected; TSan skipped cleanly due to container memory mapping).
  - `python3 tools/analyze_arcane_tu_coupling.py --check`: **`RC=0` (`0` violations)**.
  - `python3 -m unittest -v tools/test_analyze_arcane_tu_coupling.py`: **`26/26 OK`**.

## Multi-Model Audits & Known Non-Blocking P2s
- **Codex Astra 6.3 `xhigh` (`task-19285`, `ASTRA_RC=0`):** `libiga64.so.2` disassembly of `test_b70_dpas_canary_gpu` — `0 P0, 2 P1, 1 P2` (caught byte-identical `cr0.0` functor bug + `(k/2)%2` chain placement + asymmetric control; ALL fixed & re-verified with `libiga64.so.2` + live B70!).
- **Carbon Pro audit (`88c2b5c3`):** `0 P0, 5 P1, 14 P2` across the 4 authored Wave 8 files (ALL 5 P1s fixed!).
- **Carbon Pro delta verifier (`10ab974f`):** **`PASS (P0=0, P1=0, P2=3)`**; `parse_u32_pos` P2 fixed (`s[0] < '0' || s[0] > '9'`, `SYNTAX_OK`). Remaining non-blocking P2s: `test_b70_dpas_canary_gpu.cpp:465,491,547-549` (`SCALAR_FTZ_CONTROL` prints last format only; `CONTROL_ASYM` prints all 3) and `:240` (label says `canon c=1` even for FP16 `one=4` variant).

## Queued Wave 9 Fleet Kits (`/home/steve/.ninja-p2p/ag_steve_b70s_arcane/downloads/`)
- `gguf_m2_compat_oracle_ref.tar.gz` (`31,324 B`, sha256 `6d46c472a6415bc0cb3b0fd52d2d097a7c1047612b1ae2eb48586d4de9faa68b`)
- `kvqsa_routing_ref.tar.gz` (`33,173 B`, sha256 `ed1e09ceec1dfdee1a53acca14e09431c36486ca1649873e061d984a9a0999bb`)
