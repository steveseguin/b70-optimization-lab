# Issue #385 — Real Windows 11 Xe-LPG Non-Greedy Sampling Qualification

- **Date (UTC):** `2026-12-30T09:47:32Z` – `2026-12-30T10:00:59Z`
- **Machine-readable receipt:** [xelpg-385-nongreedy-sampling-qual.json](xelpg-385-nongreedy-sampling-qual.json)
- **Windows device sampling implementation:** [muse_glimmer_sample.hpp](../arcane/src/models/muse_glimmer_sample.hpp) (`#if defined(_WIN32) && defined(__SYCL_DEVICE_ONLY__)` `mass_width` / `bit_ceil`), [xe2_sampler.hpp](../arcane/include/kernels/sampling/xe2_sampler.hpp)
- **Pure-host CPU boundary test:** [test_muse_sample_win_math_385_cpu.cpp](../arcane/tests/test_muse_sample_win_math_385_cpu.cpp) (registered in [repository-hygiene.yml](../.github/workflows/repository-hygiene.yml))
- **Verdict:** **PASS** (`passed: true`, Muse `25/25` determinism + `25/25` fast-vs-fallback parity, Gemma 4 E4B `25/25` determinism, `5255/5255` CPU boundary checks, `0` orphan processes, `0` Windows GPU/WHEA/Display/crash events)

## Hardware, Driver, and Binary Identity

| Field | Value |
|---|---|
| Host OS | Windows 11 Pro 25H2 |
| CPU | Intel Core Ultra 7 265K |
| GPU | Intel(R) Graphics Xe-LPG (`8086:7d67`, 64 CUs) |
| Intel GPU Driver | `32.0.101.9261` |
| Native Binary | `arcane/build/windows-xe-lpg/arcane.exe` (`23,171,072` bytes) |
| Binary SHA-256 | `ca59393fd850b8033c2329f5d319553a4554e49e2ba132014257026c18e6d3dc` |

## 1. Live Windows Xe-LPG Matrix Summary (25 Sampling Vectors × 2 Models)

All 25 vectors were run across fresh `arcane.exe` processes (`--worker --ctx 4096`), covering:
- **Control & seed divergence:** `greedy_control`, `seed_42`, `seed_43`, `seed_1337` (`temp=0.7, top_k=64, top_p=0.95, min_p=0.05`)
- **Repeat penalty:** `repeat_penalty_1.15` (`rep=1.15, rep_n=64`)
- **`bit_ceil` / `mass_width` power-of-2 boundary sweep:** `top_k` in `{1, 16, 31, 32, 33, 63, 64, 65, 128, 256}`
- **Nucleus (`top_p`) sweep:** `top_p` in `{0.1, 0.5, 0.9, 0.95, 1.0}`
- **`min_p` sweep:** `min_p` in `{0.05, 0.2}` (plus `0.0` across `top_k`/`top_p` sweeps)
- **Temperature sweep:** `temp` in `{0.2, 0.7, 1.0, 1.3}`

| Model | Artifact SHA-256 | Vocab | Fresh Processes | Cross-Process Determinism | Windows Fast (`B70_MUSE_FAST_SAMPLE=1`) vs Fallback (`0`) Parity | Distinct Seeds (`42` / `43` / `1337`) | Distinct Outputs (of 25) | All Tokens In-Vocab |
|---|---|---:|---|---:|---:|---|---:|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15,686,273,440` B) | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` | `202,048` | 3 (`fast=1` run1 PID `12284`, `fast=1` run2 PID `34228`, `fast=0` ref PID `33256`) | **`25 / 25`** (bit-identical) | **`25 / 25`** (bit-identical) | **3 / 3 distinct** (`0781ec7d…`, `5fea0426…`, `4a8cb2ca…`) | `13` | **Yes** |
| `gemma-4-E4B-it-Q8_0.gguf` (`8,192,951,456` B) | `a2232a649523c36bf530f1dc3614eb8c800645c4227390381c8b05d4d6eee05a` | `262,144` | 2 (`run1` PID `3076`, `run2` PID `26540`; `--chat` 20 prompt tokens with `<bos>=2`) | **`25 / 25`** (bit-identical) | N/A (`xe2_sampler.hpp` path) | **3 / 3 distinct** (`f0ac9543…`, `e3791ac0…`, `1ec5d483…`) | `11` | **Yes** |

### Why Muse `B70_MUSE_FAST_SAMPLE=1` vs `0` Matters on Windows

`arcane/src/models/muse_glimmer_sample.hpp` carries the `#if defined(_WIN32) && defined(__SYCL_DEVICE_ONLY__)` workarounds for `mass_width` (`64u - sycl::clz(x)`) and `bit_ceil` (`nc <= 1 ? 1 : 1 << (32 - sycl::clz(nc - 1))`), active when `B70_MUSE_FAST_SAMPLE=1` (default) and bypassed when `B70_MUSE_FAST_SAMPLE=0` (`sampler::sample_rows_1rank`). Achieving **`25 / 25` exact token-ID SHA-256 parity** across all power-of-2 `top_k` boundaries (`1, 16, 31, 32, 33, 63, 64, 65, 128, 256`), `top_p`, `min_p`, `temp`, and `repeat_penalty` vectors proves the Windows SYCL device path matches the generic sampler reference bit-for-bit on real Windows Xe-LPG hardware.

## 2. Pure-Host CPU Boundary Unit Test

[test_muse_sample_win_math_385_cpu.cpp](../arcane/tests/test_muse_sample_win_math_385_cpu.cpp) verifies:
- `win_mass_width(x)` vs `std::bit_width(x)` across `0`, all 64 single-bit positions, powers-of-two `±1`, `UINT64_MAX`, and dense low values;
- `win_bit_ceil_u32(nc)` vs `std::bit_ceil(nc)` exhaustively across `nc in [0, 512]` (including `1, 16, 31, 32, 33, 63, 64, 65, 128, 256`) and all 32-bit powers of two `±1`;
- `top_p_target_u64(mass, top_p)` boundary behavior (`mass=0`, `1`, `top_p` in `{0.0, 0.1, 0.5, 0.9, 0.95, 1.0}`, large 64-bit masses) against an FP64 reference;
- Source lockstep assertions confirming `arcane/src/models/muse_glimmer_sample.hpp` still contains the `_WIN32` + `__SYCL_DEVICE_ONLY__` `sycl::clz` formulas.

| Toolchain | Flags | Result |
|---|---|---|
| GCC 13 (`g++`) on WSL | `-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1`) | `MUSE_SAMPLE_WIN_MATH_385_CPU PASS checks=5255 failures=0` |
| Clang (`clang++`) on WSL | `-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined` | `MUSE_SAMPLE_WIN_MATH_385_CPU PASS checks=5255 failures=0` |

## 3. Process & Windows Event Log Hygiene

- **Orphan `arcane.exe` processes after run:** `0` (`orphan_arcane_processes: []`)
- **Windows System Event Log (`WHEA-Logger`, `Display`, `igfx*`, `igdkmd*`, `dxgkrnl`, `nvlddmkm`, `amdkmdag`):** `0` events during the run window
- **Windows Application Event Log (`arcane.exe` crash/fault events):** `0` events during the run window
