# `xe_calib` — Portable Intel Xe Hardware Calibration Tool

`xe_calib` is a standalone SYCL/ESIMD hardware microbenchmark derived from `b70_hw_calib.cpp`, with **zero Arcane header dependencies**, strict `grf_size<128>` on every ESIMD kernel, high-entropy PRNG DRAM buffer initialization, and clean `-Wall -Wextra -Werror` builds.

It emits schema `xe-calib.v1`, which keeps every field name from `b70-hw-calibration.v1` (`device`, `vram_bw`, `cache_sweep`, `slm_bw`, `launch_sync`, `pcie_transfer`, `compute_peaks`, `gemm_bf16_xmx`, `gemv_m1`) and adds metadata: `tool_version`, `pci_bdf`, `bdf_source`, `sysfs_bdf_verified`, `quick`, `max_vram_mib`, `max_pcie_mib`, `aot_target`, and `memory_plan`. Event-timed benchmark rows also carry `profiling_source` (`"device"`, `"host_fallback"`, or `"unavailable"`).

## Suites

| `--sections` key | JSON field(s) | What it measures |
| --- | --- | --- |
| `vram` | `vram_bw` | `ro_default`, `ro_streaming`, `wo_streaming`, `wo_default`, `copy_default`, `copy_streaming`, `triad_streaming`, `sycl_memcpy_d2d` (256/512 MiB when budget allows, scaled otherwise) |
| `cache` | `cache_sweep` | 4 KiB .. 256 MiB working-set sweep, read-only and read-write (filtered to fit the shared buffer budget). Each active worker (`min(grid, n_vec64)`) owns a strictly disjoint contiguous slice of 256 B vectors; every vector is touched once per iteration so bandwidth bytes match actual bytes touched per iter (`ws_bytes × iters`, and `× 2` for RW) with zero read/write data races at any size |
| `slm` | `slm_bw` | SLM read/write TB/s (skipped cleanly with an explicit message if `local_mem_size < 32 KiB` or `max_work_group_size < 32`) |
| `compute` | `compute_peaks` | In-register XMX DPAS BF16/FP16/INT8 and vector FMA FP32/FP16 peaks (+ 2 s sustained BF16 burn outside `--quick`) |
| `gemm` | `gemm_bf16_xmx` | Memory-backed BF16 XMX GEMM across representative LLM `N×K` shapes and `M` rows |
| `gemv` | `gemv_m1` | Naive `M=1` BF16/FP16/INT8 GEMV with L2 flush |
| `launch` | `launch_sync` | Single submit+wait, event wait, barrier submit+wait, in-order bursts `N = 1, 10, 50, 200, 500` (host wall, submit time, GPU kernel duration, GPU inter-kernel gap) |
| `pcie` | `pcie_transfer` | Pinned and pageable H2D/D2H plus 2-queue pinned bidirectional transfers |

Pass `--sections all` (default) or a CSV such as `--sections vram,launch,pcie`. Unselected sections still appear under their canonical top-level field names as `[]` (or `{}` for `launch_sync`) so downstream parsers never hit a missing key.

## Build

Run from the repository root (or invoke the script by path):

```bash
# Arc Pro B70 (Xe2 BMG-G31) -> default /tmp/xe_calib
bash tools/xe_calib/build_xe_calib.sh --target bmg_g31 --out /tmp/xe_calib-g31

# Arc Pro B50 / B60 / Arc B580 (Xe2 BMG-G21) — strongly recommended with staged NEO 26.44 ocloc:
B70_USE_NEO2644_OCLOC=1 bash tools/xe_calib/build_xe_calib.sh --target bmg_g21 --out /tmp/xe_calib-g21

# Generic SPIR-V JIT target (ocloc compiles at first kernel run on the Intel GPU):
bash tools/xe_calib/build_xe_calib.sh --target spir64 --out /tmp/xe_calib-spir64

# Portability test suite for the Markdown renderer (pure Python, no GPU):
python3 -B tools/xe_calib/test_xe_calib_render.py
```

Build script options:
- `--target bmg_g31|bmg_g21|spir64` (default `bmg_g31`) maps to `intel_gpu_bmg_g31`, `intel_gpu_bmg_g21`, or `spir64` in `-fsycl-targets=...`.
- `--out <path>` (default `/tmp/xe_calib`) sets the output binary path. AOT builds write `<out>.zeinfo.json` beside the binary on success.
- `--jobs <N>` (default `1`) validates and exports parallel build job settings (`MAKEFLAGS`, `CMAKE_BUILD_PARALLEL_LEVEL`); `xe_calib` itself is a single translation unit.

Toolchain & verification rules enforced by `build_xe_calib.sh`:
- Compile flags: `-fsycl -O2 -std=c++20 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -DXE_CALIB_TARGET='"<target>"'`.
- `B70_USE_NEO2644_OCLOC=1` requires executable `$B70_NEO2644_DIR/bin/ocloc` (default `B70_NEO2644_DIR=/mnt/fast-ai/neo-26.44`) and existing library directories `$B70_NEO2644_DIR/root/usr/local/lib` and `$B70_NEO2644_DIR/root/usr/lib/x86_64-linux-gnu` (staged NEO subtree is `$B70_NEO2644_DIR/root/usr/...`); it fails closed if any are missing. NEO `LD_LIBRARY_PATH` is scoped **only to ocloc** via a temporary `ocloc` wrapper on `PATH` (icpx host tools never inherit NEO `LD_LIBRARY_PATH`). The resolved `ocloc --version` output (stdout+stderr) must match `26.44*` (`26.44` followed by `.`, whitespace, or end of token); otherwise the build fails closed before compiling.
- **BMG-G21 (`bmg_g21`) NEO 26.44 requirement note:** Wave-50 found the system `ocloc 26.22` segfaulted during `intel_gpu_bmg_g21` linking and produced dozens of extra spills. Always build `bmg_g21` with `B70_USE_NEO2644_OCLOC=1` (staged `26.44.40734.8` + IGC `2.43.9`) until the host system ocloc is upgraded.
- **Combined-stream spill scan:** combined stdout+stderr of both `ocloc` and `icpx` are captured and rejected if they contain `Spill memory used` or `spilled around`.
- **Fail-closed `.ze_info` gate (AOT targets only):** `arcane/tests/arcane_zeinfo.py` scans the uncompressed AOT ELF images embedded in the binary and the script aborts (leaving no output binary) unless image count (`image_count` or `images`) and kernel count (`kernel_count` or `kernels`) are positive integers (`> 0`, booleans rejected) and `spills`, `private_kernels`, and `thread_buffer_kernels` are each exact integer `0` (booleans and floats rejected).
- `spir64` JIT skips ocloc at build time and skips the static AOT `.ze_info` scan; device code is compiled at runtime by the installed Level Zero driver. `xe_calib` also accepts `-DXE_CALIB_TARGET` values embedded in JSON metadata (`aot_target`).

## Running

```bash
# Full B70 run on GPU 0
/tmp/xe_calib-g31 --json /tmp/b70_calib.json

# Fail-closed PCI BDF check: refuses to touch any other card (exit 3 on mismatch)
/tmp/xe_calib-g31 --device 2 --expect-bdf 0000:43:00.0 --json /tmp/b70_card2.json

# ~5s smoke check (reduced reps/subset, skips sustained burn) on a B50 / B580 (bmg_g21 JIT or AOT)
/tmp/xe_calib-spir64 --expect-bdf 0000:43:00.0 --quick --sections vram,launch,pcie --json /tmp/smoke.json

# Subset run with explicit VRAM and PCIe caps
/tmp/xe_calib-g31 --sections vram,cache,slm,compute --max-vram-mib 4096 --max-pcie-mib 64 --json /tmp/subset.json
```

Flags:
- `--device <idx>` (default `0`): GPU device index among Intel SYCL GPUs sorted by PCI BDF (deduplicated by BDF across platforms).
- `--expect-bdf <bdf>`: PCI BDF such as `0000:43:00.0` or short `43:00.0` (normalized to `dddd:bb:dd.f`, device number strictly `0x00..0x1f`, function `0..7`). Queried via SYCL `ext_intel_pci_address` when supported, falling back to Level Zero `zeDevicePciGetPropertiesExt`. Parsing accepts only complete BDF tokens (never substring-matching `.10` as `.1` or `"unknown"`), and `sysfs_bdf_verified` in top-level JSON records whether `/sys/bus/pci/devices/<bdf>/vendor` exists (also recorded as `memory_plan.sysfs_bdf_exists`). If `--expect-bdf` is set and the actual BDF is unavailable or differs, `xe_calib` prints `BDF mismatch: expected ... but device ... reported ...` and exits non-zero **before allocating any GPU memory or launching kernels**.
- `--json <path>` (default `xe_calib.json`): output path (parent directory must exist). JSON is written only after every selected section finishes and `q.wait_and_throw()` succeeds. All device, pinned-host and pageable allocations use RAII, and `QueueDrain` scope guards declared immediately after `q` (and `q2`, plus a local guard for `q` in the PCIe section) drain in-flight work on every exception path before `sycl::free` / `std::free`. `memory_plan.total_device_alloc_bytes` counts exact device allocation sizes including the 256 B fallback floor for empty `d_A`/`d_C`/`d_x`/`d_y` buffers and the four 256 B sink/seed buffers.
- `--quick`: smaller rep counts, smaller working-set subset, and skips the 2 s sustained compute burn for a ~5 s smoke check.
- `--sections <csv>`: `all` or comma-separated `vram,cache,slm,compute,gemm,gemv,launch,pcie`. Only Intel SYCL platforms are enumerated (`enumerate_gpus` never falls back to non-Intel platforms).
- `--max-vram-mib <N>` (`0` = auto): total device buffer budget. Auto uses **25% of the device's `global_mem_size`** (and an explicit `--max-vram-mib` is still clamped to at most 25% of `global_mem_size`). The planner chooses the shared buffer size, working-set sizes, GEMM/GEMV shapes, and `M` values so that `buf_a + buf_b + buf_c + d_A + d_C + d_x + d_y + small_overhead <= budget`. On 12/16/24/32 GiB cards the full reference 512 MiB buffers and shapes fit inside the 25% budget; smaller explicit budgets scale buffers and filter shapes rather than failing.
- `--max-pcie-mib <N>` (`0` = auto): maximum PCIe transfer size in MiB. Auto selects **64 MiB when `/proc/meminfo` `MemAvailable` < 4 GiB** and **256 MiB otherwise**, halving only in auto mode when needed so the three host buffers (pinned H2D of `max_pcie_mib`, pageable of `max_pcie_mib`, and pinned D2H of largest bidirectional size) stay within half of `MemAvailable`. PCIe planning **fails closed** if `MemAvailable` is unreadable or the host transfer buffers exceed that host RAM budget (an explicit `--max-pcie-mib` is never silently shrunk — planning errors out when host RAM is insufficient). Device PCIe transfers only target slices within the allocated `buf_c`/`buf_b` buffers.

## Rendering to `playbook/hardware/<arch>.md` Markdown

`render_hardware_md.py` is pure Python stdlib and accepts both `xe-calib.v1` and `b70-hw-calibration.v1`:

```bash
python3 tools/xe_calib/render_hardware_md.py \
  --input /tmp/b70_calib.json \
  --output /tmp/hardware-intel-bmg-g21.md \
  --title "Hardware Reference: Intel Arc Pro B50 (Xe2, BMG-G21)"
```

The report includes:
1. Device identity and memory-budget table (including `sysfs_bdf_verified`).
2. Sustained DRAM & copy ceilings table (actual largest measured `size_mib` row selected — never hardcoded 256 or 512 MiB — with cross-checks at other sizes) and the mandatory FlatCCS / `wo_default` / cache-sized working-set caveats.
3. Cache working-set and SLM bandwidth tables.
4. Compute peaks table (per-row `TF/s` vs `TOP/s` units preserved) plus BF16 GEMM and `M=1` GEMV baseline tables when present.
5. Launch/synchronization metrics (`single_submit_wait_us`, `event_wait_us`, `barrier_submit_wait_us`) and burst `N` table.
6. PCIe transfer table (pinned/pageable H2D/D2H and bidirectional) with largest-size summary (bidirectional still reported with its measured size even when it differs from the primary size).

Missing or empty sections render explicit `_Not measured._` rows instead of failing, so subset and `--quick` runs can also be rendered. Stats objects with `n == 0` render as `unavailable` (never `0.00`), `bool` values are never accepted as `int`/`float` numbers, and explicit `null` budgets render `-` rather than `None MiB`.

## Interpreting Results Safely (FlatCCS & `wo_default`)

- **FlatCCS compression trap:** Intel graphics compression (FlatCCS) compresses repetitive or uniform data in DRAM/L2. Filling buffers with lane-broadcast `seed + gid` or constant bytes can show `1,045–1,174 GB/s` reads — roughly `2x` the physical GDDR6 wall. `xe_calib` initializes all three shared DRAM buffers with `FillRandomKernel` using a 64-lane nonrepeating lowbias32 integer hash (`x = (lane + vec*64) ^ seed`, then `x ^= x>>16; x *= 0x7feb352d; x ^= x>>15; x *= 0x846ca68b; x ^= x>>16`), and timed write-only kernels (`wo_default`, `wo_streaming`) use that same nonrepeating per-vector/per-lane lowbias32 hash instead of broadcasting `seed + gid` across lanes, so written cache lines stay high-entropy and FlatCCS-incompressible. Never disable PRNG initialization or quote uniform/broadcast-fill numbers as DRAM bandwidth.
- **`wo_default` artifact & cache-sized working sets:** `wo_default` (default cache hint write-only) typically reports far higher GB/s than `wo_streaming` (e.g. `~758 GB/s` vs `~435 GB/s` on B70) because writes combine/coalesce in L2 dirty lines rather than streaming straight to DRAM. `wo_default` is an **L2 coalescing artifact**, and **cache-sized working sets are not physical DRAM ceilings**. **Never use `wo_default` as a DRAM write ceiling or kernel write floor**, and only label working sets well above cache capacity (`>= 64 MiB`) as DRAM-ceiling references. Use `wo_streaming` for write-only streaming and `copy_default` / `sycl_memcpy_d2d` for copy paths.
- **Device profiling timestamps & `profiling_source`:** Timed kernel sections read SYCL event `command_start`/`command_end` timestamps only when `t1 > t0` and positive finite (`t1 <= t0` or profiling exceptions return unavailable device time — never unsigned wrap or `inf`). If device timestamps are unavailable, the row explicitly reports `profiling_source: "host_fallback"` when host wall time is substituted, or `"unavailable"` (with `n=0` stats and no `inf`/`nan` division results) when neither is valid; `"device"` means all samples came from device event timestamps. Burst GPU duration and inter-kernel gap also reject reversed timestamps (`ce <= cs`, `cs <= pe`) instead of unsigned subtraction.
- **PCIe link truth:** Some virtual bridges report bogus `current_link_width`/`speed` in sysfs (e.g. `2.5 GT/s x1` on a Gen4 x16 card). Trust measured pinned H2D/D2H transfers in `pcie_transfer`, not sysfs link strings.
- **Protocol labels:** `--quick`, reduced `--max-vram-mib`, and reduced `--max-pcie-mib` change the protocol and are recorded in JSON metadata. Do not mix numbers from different protocols into a single "spec" row.
