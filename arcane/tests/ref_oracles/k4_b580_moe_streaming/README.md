# K4 12–16 GiB `B580`/`B50` MoE Streaming, `PR 2901` Combine, `--ctx auto` Floor, `XCPU=0` Policy & Lazy `mmproj` Reference Oracle

**SPDX-License-Identifier: MIT-0**

Pure freestanding ISO C99 reference oracle for `BACKLOG_2027.md` ticket **K4** (and Trap `#11`), incorporating `research/spec_xe2_runtime_and_kernel_wins.md` (Upgrade `#5a`), `research/community_models_watch_feb2027.md` (`ik_llama PR 2901`), and the `Wave U` / `V3-GPU` measured link-cap lesson (`ORCHESTRATOR_MEMORY.md`).

- **Headers used by library:** `<limits.h>`, `<stddef.h>`, `<stdint.h>` **only** (no `<stdbool.h>`, no `<math.h>`, no `<string.h>`, no `<float.h>`).
- **Zero heap:** no `malloc`, `calloc`, `realloc`, or `free`.
- **Zero `libm` / `libc`:** `nm -u k4_moe_streaming.o` is completely empty under `-std=c99 -ffreestanding -fno-stack-protector` at `-O0`, `-O2`, and `-O3`.
- **Arithmetic:** overflow-safe `uint64_t` integer math (modular carry-safe `mul_div` without `__int128`) and fail-closed validation throughout.
- **C++17 header compatibility:** verified with `g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror` (including `-Wshadow` check after renaming `k4_compute_ctx_auto_plan`).

## Files

| File | Description |
| :--- | :--- |
| `k4_moe_streaming.h` | Public ABI, constants, enums, structs, and function declarations (MIT-0). |
| `k4_moe_streaming.c` | Pure freestanding ISO C99 implementation (MIT-0). |
| `test_k4_moe_streaming.c` | Host verification suite (`265` checks at `-O0`, `-O2`, `-O3` under ASan + UBSan). |
| `README.md` | Scope, `[MODEL_ASSUMPTION]` notes, silicon status table, and exact verification commands. |

## Subsystems Covered

### 1. CPU-Resident MoE Combine (`ik_llama PR 2901` Pattern) & PCIe Byte Accounting
- **Exact FP64 accumulation oracle:**
  - `k4_moe_combine_f64_oracle()` and `k4_moe_combine_f32_to_f64_oracle()` accumulate weighted sums in strict canonical order (`k = 0..active_experts-1`, then optional shared expert), supporting both `K4_ACCUM_FP64_SEQ` and `K4_ACCUM_FP64_NEUMAIER` (recovers exact `1.0` on `{1e16, 1.0, -1e16}` cancellation and FP32-widened `{1e8f, 1.0f, -1e8f}`).
  - Anti-poisoning validation: checks finite IEEE 754 bit patterns on **all** inputs including zero-weighted experts, fails closed on `NaN`/`±Inf`, intermediate overflow, negative weights (when requested), or weight-sum tolerance violations.
  - `k4_moe_compare_f64()` computes max absolute and max relative error against the FP64 oracle.
- **Pure byte-accounting calculator (`[MODEL_ASSUMPTION]`):**
  - `k4_pcie_calc_moe_bytes()` tags every result with `K4_PROVENANCE_MODEL_ASSUMPTION` and reports exact D2H/H2D/total bytes per `(token, layer)` and across `n_tokens * n_layers` for:
    1. `PR 2901` CPU-resident combine (`1` hidden vector D2H + route metadata, `1` combined vector H2D).
    2. Naive GPU-side combine of host-computed expert outputs (`naive_input_copies` D2H + `(top_k + n_shared_cpu_experts)` outputs H2D + optional weight metadata).
    3. GPU-only raw expert weight streaming on miss (`miss_experts_per_layer * expert_weight_bytes`).
  - Illustrative exact ratios (`[MODEL_ASSUMPTION]`, pure byte counts — no hardware latency claimed):
    - `top_k = 8, n_shared_cpu_experts = 0`: **`8.000×` (`8000` permille)** H2D reduction.
    - `top_k = 8, n_shared_cpu_experts = 1`: **`9.000×` (`9000` permille)** H2D reduction (matches `PR 2901`'s `~9×` headline).
  - `k4_pcie_roofline_ns()` returns the ideal zero-latency `ceil(bytes * 1000 / bw_mbps)` lower bound (`[MODEL_ASSUMPTION]` only, never measured hardware time).

### 2. `--ctx auto` MoE-Residency Floor Calculator (`12 / 16 / 24 / 32 GiB`)
- `k4_compute_ctx_auto_plan()` protects hot MoE experts inside `--ctx auto` using exact overflow-checked `uint64_t` MiB math:
  - Card-class reserve (`k4_card_reserve_mib()`): `640 MiB` on `<= 16384 MiB` (`12 GiB` / `16 GiB`), `1536 MiB` on `> 16384 MiB` (`24 GiB` / `32 GiB`).
  - Optional Win11 DXGI clamp: `min(dxgi_budget_mib - dxgi_current_usage_mib, free_vram_mib)` (underflow fails closed).
  - Exact VRAM conservation invariant verified on every test case:
    ```text
    usable_vram_mib == fixed_mib + reserved_moe_mib + kv_budget_mib + unallocated_mib
    ```
  - **Algebraic note on `spec_xe2_runtime_and_kernel_wins.md §5A.1` (lines 759–761):** after subtracting `kv_min_mib` to form `after_dense_mib = usable - fixed - kv_min`, the total KV budget is computed as `kv_budget_mib = kv_min_mib + (after_dense_mib - reserved_moe_mib)` so `kv_min_mib` is never double-counted or stranded.
  - Supports both soft clamping (`expert_floor_clamped = 1`) and strict fail-closed rejection (`strict_expert_floor = 1`) when `floor_frac * all_experts > after_dense_mib`.
  - Rejects `UINT64_MAX`, MiB→byte overflows, underflows, `free > total`, `> 1000` permille, zero `bytes_per_kv_tok`, invalid boolean flags, and unsatisfied `min_ctx_tokens`.

### 3. `XCPU=0` PCIe-Link Decision Policy (`Wave U` / `V3-GPU`, `XBUF`, `PLE_WARM`, `HostPinBudget`)
- `k4_xcpu_link_policy_eval()` defaults to `XCPU = 0` (GPU-only PCIe expert copy) on fast `x8/x16` Gen4/5 links (protecting against Trap `#11` `~9 ms/tok` stalls).
- Uses conservative `effective_bw_mbps = min(h2d_bw_mbps, d2h_bw_mbps)` (decimal MB/s: `1000 MB/s = 1.0 GB/s`).
- **Integrated `Wave U` / `V3-GPU` lesson:** measured link BW `<= narrow_bw_mbps` (default `2500 MB/s`, `[MODEL_ASSUMPTION]`) classifies the link as `K4_LINK_NARROW_CAPPED` — catching the measured `RX 9060 XT` **`1.72–1.76 / 1.58–1.62 GB/s`** platform cap even when the slot reports Gen4 `x8/x16` (`K4_REASON_PLATFORM_CAP_OVERRIDE`), forcing `keep_wc_ring_off_narrow_link = 1`, `xcpu_mode = 1`, and `use_pr2901_cpu_combine = 1` (when experts live in host RAM).
- Spec `§5A.2` slow-link gate (`narrow_bw_mbps < eff_bw < 10000 MB/s`): flips to `XCPU = 1` when `expert_bytes >= 1.5 MiB` and `gpu_decode_bw_mbps <= 480 GB/s`.
- Massive host-resident MoE gate (`[MODEL_ASSUMPTION]`): flips to `XCPU = 1` + `PR 2901` combine when `experts_resident_in_ram == 1`, `expert_bytes >= 1.5 MiB`, and `total_moe_bytes >= 4.0× usable_vram_mib` (default `4000` permille, configurable).
- Includes `XBUF` (`free_ram >= max(16 GiB, tier + 8 GiB)`), `PLE_WARM` (`free_ram >= ceil_mib(ple_table_bytes) + 4 GiB`), and `k4_compute_host_pin_budget_mib()` (`<= 4 GiB` on `<= 16 GiB` RAM, matching `§5A.1`).

### 4. Lazy `mmproj` Accounting State Machine (`1.4 GiB` Default)
- Conservative default constant: `K4_DEFAULT_MMPROJ_MIB = 1434ULL` (`ceil(1.4 * 1024 MiB) = 1434 MiB`, `~1.4004 GiB`, configurable; `0` = `K4_MMPROJ_DISABLED`).
- Starts in `K4_MMPROJ_DETACHED` so text-only workloads pay **`0 MiB`** vision VRAM tax and report `lazy_mmproj_saved_mib == 1434`.
- Attaches fail-closed on image/audio/omni arrival only when `available_vram_mib >= mmproj_mib`.
- Refcounts concurrent multimodal requests (`active_multimodal_inflight`) so detach is refused while any multimodal request is running (even under pressure override).
- Supports manual detach, idle-tick auto-detach, and idle pressure-RED detach.
- `k4_compute_ctx_auto_plan_with_mmproj()` couples the live state machine directly into `--ctx auto`.

## Honest `[MODEL_ASSUMPTION]` & Native Silicon Status

- **Model assumptions:** `k4_pcie_calc_moe_bytes()` byte ratios, `k4_pcie_roofline_ns()` ideal transfer floors, `K4_DEFAULT_NARROW_BW_MBPS = 2500`, and `K4_DEFAULT_MASSIVE_MOE_RATIO_PERMILLE = 4000` are analytical `[MODEL_ASSUMPTION]` policy/accounting parameters — **not** measured hardware speedups or tok/s predictions.
- **Native `bmg_g21` silicon receipt status:**

| SKU | Native Arcane Silicon Status |
| :--- | :---: |
| **Arc B580 (`12 GB`, `bmg_g21`)** | **`N/A`** *(no native silicon receipt yet)* |
| **Arc Pro B50 (`16 GB`, `bmg_g21`)** | **`N/A`** *(no native silicon receipt yet)* |
| **Arc Pro B60 (`24 GB`, `bmg_g21`)** | **`N/A`** *(no native silicon receipt yet)* |

- Reference Win11 link-bandwidth anchors in `k4_moe_streaming.h` (`B70 NEO` `56.97 / 39.41 GB/s`, `RX 9060 XT` `1.73 / 1.60 GB/s`) cite the internal `Wave U` / `Track V3-GPU` measurements recorded in `ORCHESTRATOR_MEMORY.md`.

## Exact Verification Commands

```bash
# 0. Strict library #include audit (must show only <limits.h>, <stddef.h>, <stdint.h>)
grep -nE '^\s*#\s*include' k4_moe_streaming.h k4_moe_streaming.c

# 1. Freestanding compile & zero-undefined-symbol check (-O0, -O2, -O3)
BLD=/tmp/k4_verify
mkdir -p "$BLD"
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
      -ffreestanding -fno-stack-protector "$OPT" -c k4_moe_streaming.c -o "$BLD/k4_${OPT}.o"
  test -z "$(nm -u "$BLD/k4_${OPT}.o")"
done

# 2. ASan + UBSan host test suite (-O0, -O2, -O3)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
      -fsanitize=address,undefined -fno-omit-frame-pointer "$OPT" \
      k4_moe_streaming.c test_k4_moe_streaming.c -lm -o "$BLD/test_${OPT}"
  "$BLD/test_${OPT}"
done

# 3. C++17 header + link check (verifies extern "C" and zero -Wshadow collisions)
g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -I. \
    hdr_check.cpp "$BLD/k4_-O2.o" -o "$BLD/hdr_check" && "$BLD/hdr_check"
```

Observed results on GCC 13.3.0 (Ubuntu 24.04):
- `#include` audit: `<limits.h>`, `<stddef.h>`, `<stdint.h>` only (plus `"k4_moe_streaming.h"` in `.c`).
- `nm -u`: `0` bytes / completely empty at `-O0`, `-O2`, and `-O3`.
- `test_k4_moe_streaming`: `265 checks, 0 failures` at `-O0`, `-O2`, and `-O3` under ASan + UBSan.
- `g++ -std=c++17` header + link check: `PASS` (zero warnings).

## License

Released under **MIT-0** (`SPDX-License-Identifier: MIT-0`). See SPDX headers in each source file.
