# K3 Win11 WDDM Batching, Atomic Cache & Commit/Pin Guard Reference Oracle

**SPDX-License-Identifier: MIT-0**

Pure freestanding ISO C99 reference oracle for `BACKLOG_2027.md` ticket **K3** (plus Traps `#6`, `#7`, `#8`, and `#10`).

- **Zero heap:** no `malloc`, `calloc`, `realloc`, or `free`.
- **Zero `libm` / `libc`:** `nm -u k3_wddm_oracle.o` is completely empty under `-std=c99 -ffreestanding -fno-stack-protector -O2` (also verified at `-O0` and `-O3`).
- **Headers used by library:** `<stdbool.h>`, `<stddef.h>`, `<stdint.h>` only.
- **Arithmetic:** overflow-checked `uint64_t` integer math throughout (no floating point in library code, no `__int128`).
- **C++17 compatibility:** `extern "C"` header verified with `g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror`.

## Files

| File | Description |
| :--- | :--- |
| `k3_wddm_oracle.h` | Public ABI, constants, enums, structs, and function declarations (MIT-0). |
| `k3_wddm_oracle.c` | Pure freestanding ISO C99 implementation (MIT-0). |
| `test_k3_wddm_oracle.c` | Host verification suite (`237,972` checks; links `-lm` only to cross-check exact integer math against `ceil()`). |
| `README.md` | Build commands, contract summary, and honest scope statement. |

## Subsystems Covered

### 1. Regular `IN_ORDER` Command-List Batcher & 8-Slot `zeFence` Ring
- Static `K3W_RING_SIZE = 8` ring (`K3W_DEFAULT_BATCH_LIMIT = 64`, clamped `[1, 256]`, `1` rollback supported).
- Core Level Zero 1.0 `ExecuteCommandLists` modeled as default (`ImmAppendExp` marked optional `[VERIFY_HDR]`).
- `DeviceOnly` event slot table (`K3W_MAX_DEVICE_EVENT_SLOTS = 64`):
  - Rejects `is_host_visible = true` (`K3W_ERR_HOST_EVENT_IN_DEV_POOL`).
  - Rejects hot-loop host resets (`K3W_ERR_HOT_HOST_RESET_FORBIDDEN`); tracks GPU-side resets (`K3W_CMD_EVENT_RESET_GPU`).
  - Blocks cross-slot GPU resets in `UNORDERED` mode while pending (`K3W_ERR_EVENT_BUSY`).
- Strict `drain_before_imm_append()` mixed-mode guard:
  - `k3w_batcher_try_imm_append()` fails closed (`K3W_ERR_DRAIN_REQUIRED`) and increments `drain_before_imm_violations` whenever any regular command list is `RECORDING` (open) or `SUBMITTED` (pending).
  - `k3w_batcher_drain_before_imm_append()` flushes any open recording slot (closing empty slots without submitting) and drains all submitted slots FIFO using the 3-phase adaptive poll schedule (`2000` spin → `8` yield → `1` bounded blocking wait capped at `fence_timeout_ns`).
- Sticky fault latch on timeout or `DEVICE_LOST` (`K3W_ERR_TIMEOUT` / `K3W_ERR_DEVICE_LOST` → subsequent ops return `K3W_ERR_FAULTED` until re-init, modeling HTTP `503` isolation).
- `ARC_PP_MARKS` `>= 1 Hz` early flush hook and `k3w_dispatch_cache_set()` 4-way 64-set Fibonacci hash helper.
- Stress-gate helper (`>= 1,500,000` commands, `cmds/submit >= 40`, `max_in_flight <= 8`, `fault_count == 0`).

### 2. Atomic `zeModuleGetNativeBinary` Cache Manifest & State Machine
- Cache key descriptor validates `schema_version`, `device_vendor_id`, `device_id`, `device_stepping`, `driver_version`, `neo_version`, `igc_build_hash`, `kernel_sha256`, `build_flags`, and `aot_target` (rejects empty required identifiers, non-NUL-terminated buffers, control characters, path separators, and `..`).
- Strict write state machine: `EMPTY -> STAGING -> VERIFIED_FSYNC -> ATOMIC_RENAME -> READY` (plus `QUARANTINED`).
- Enforces strictly monotonic `generation` and bounded payload size `(0, 256 MiB]`.
- Castagnoli CRC32C (`0x82F63B78`, verified against RFC 3720 vectors including `"123456789"` → `0xE3069283`) over both streaming payload bytes and the endian-independent `309`-byte canonical manifest encoding (zero struct-padding dependence).
- Any out-of-order transition fails closed (`K3W_ERR_INVALID_TRANSITION`); any partial write, chunk overflow, fsync failure, readback CRC mismatch, rename failure, directory-fsync failure, crash recovery, bad magic/schema/unfsynced flag, corrupt manifest/payload, or key mismatch moves the candidate to `QUARANTINED` while preserving any previously committed `last_good_manifest`.

### 3. Calibrated Win11 Commit-Charge, `HostPinBudget` & Hygiene Guards
- Overflow-safe exact integer formula (via `k3w_mul_permille_ceil_u64()` decomposition, no 128-bit extension):
  ```text
  wddm_commit_mib = ceil(1.011 * (vram_mib + vmm_reserved_va_mib)) + hpc_budget_mib + 1000
  ```
  (Because `hpc_budget_mib` and `1000` are integers, this equals `ceil(1.011 * (vram_mib + vmm_reserved_va_mib) + hpc_budget_mib + 1000)`.)
- `HostPinBudget`:
  ```text
  HostPinReserve_MiB = max(12288, ceil(0.22 * ram_total_mib))
  HostPinRaw_MiB     = floor(max(0, ram_total_mib - HostPinReserve_MiB) / 1024) * 1024
  ```
  Hard-capped at `<= 4096 MiB` (`4 GiB`) when `ram_total_mib <= 16384 MiB` (`16 GiB`), plus optional `wddm_desktop_cap_mib` override.
- `2x moe_wave` pinned bounce ring sizing (`4 KiB`-aligned for `FILE_FLAG_NO_BUFFERING` / `O_DIRECT`, checked against `HostPinBudget` and the `<= 2048 MiB` single staging slab cap).
- WDDM hygiene guards covering Traps `#6/#7/#8/#10`: strict `< 50 ms` GPU spin cap on Windows (`0` and `>= 50,000,000 ns` rejected), VMM expandable + IPC AllReduce mix check, `SYCL_CACHE_PERSISTENT=1` risk on L0-V2 UR / read-only FS, `NEO_CACHE_PERSISTENT=1` requires explicit `NEO_CACHE_DIR`, `batch_limit <= 1` Win11 `0xD1` warning, `ASPM AC=0x2` `WHEA 17` flag, and DXGI / PDH / `GetPerformanceInfo` warning checks (including `2086 MiB` Win11 `pagefile.sys` double-step saturation).

## Exact Verification Commands

```bash
# 1. Freestanding compile & zero-undefined-symbol check (-O0, -O2, -O3)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
      -ffreestanding -fno-stack-protector "$OPT" -c k3_wddm_oracle.c -o "k3_${OPT}.o"
  test -z "$(nm -u "k3_${OPT}.o")"
done

# 2. ASan + UBSan test suite (-O0, -O2, -O3; -lm used only by test harness for ceil() cross-check)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
      -fsanitize=address,undefined -fno-omit-frame-pointer "$OPT" \
      k3_wddm_oracle.c test_k3_wddm_oracle.c -lm -o "test_${OPT}"
  "./test_${OPT}"
done

# 3. C++17 header + link check
g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -I. \
    hdr_check.cpp k3_-O2.o -o hdr_check && ./hdr_check
```

Observed results on GCC 13.3.0 (Ubuntu 24.04):
- `nm -u`: empty at `-O0`, `-O2`, `-O3`.
- `test_k3_wddm_oracle`: `237972 checks, 0 failures` at `-O0`, `-O2`, `-O3` under ASan + UBSan.
- `g++ -std=c++17` header + link check: pass with zero warnings.

## Honest Scope

This directory contains a **host-only deterministic reference oracle** modeling state-machine invariants, CRC32C manifest integrity, and calibrated integer memory math. It **does not** execute Level Zero calls, Win11 WDDM driver code, `FILE_FLAG_NO_BUFFERING` disk I/O, `fsync`/`MoveFileExW`, DXGI/PDH queries, or GPU workloads. No silicon latency, throughput, `0xD1` BSOD, TDR, or `WHEA 17` hardware results are claimed here; hardware qualification belongs on the target Windows 11 nodes per `BACKLOG_2027.md` K3 and `spec_k1_k3_and_lossless_splitk_diffs.md §3.2`.

Experimental Level Zero extensions referenced in the spec (`zeCommandListImmediateAppendCommandListsExp` and counter-based event pools) remain **`[VERIFY_HDR]`** against the installed `ze_api.h` SDK headers.

## License

Released under **MIT-0** (`SPDX-License-Identifier: MIT-0`). See SPDX headers in each source file.
