# Arcane on Windows · Port and validation plan

**All 6 CPU tests passed on Linux with the Wave-17C diff.**
The full Xe2 build and GPU output still need validation on Windows.
The first hardware milestone is a clean, single-card run whose generated token
IDs match Linux exactly.

## Xe-LPG dense worker

For a Core Ultra 7 265K (`8086:7D67`), use the separate SIMD build.
This GPU exposes 64 KiB of local memory per workgroup and no DPAS.
The worker reuses Arcane's dense graph, SIMD16 projections and attention,
native tokenizer and pipe protocol. The normal Xe2 build stays the default.
Selecting `spir64` alone still compiles matrix kernels.

From an x64 oneAPI shell with Visual Studio C++ tools, CMake and Ninja,
run these commands at the repository root. Set `$model` to the local
[Qwen2.5-0.5B-Instruct Q8_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf).

```powershell
./arcane/scripts/build_windows.ps1 -XeLpg -Compiler icx-cl
$engine = './arcane/build/windows-xe-lpg/arcane.exe'
& $engine --model $model --card 0 --ctx 512 --chat 'What is 2 + 2?' --gen 24
python -B arcane/tests/check_xe_lpg.py $engine $model
```

For CMake, set `-DB70_XE_LPG=ON -DB70_AOT_TARGET=spir64` in a fresh build
directory. Use one GPU, a dense text GGUF and FP16 KV. The first prompt
can take several seconds while the driver compiles the kernels. MoE,
Gemma 4, Qwen3.5+, vision, MTP and multi-card inference are excluded.

**Windows 11 validation, December 12, 2026.** With driver `32.0.101.6881`
and oneAPI `2026.2.1`, the [worker test](../arcane/tests/check_xe_lpg.py)
matched 73 greedy IDs for Qwen2.5 Q8_0 and 80 for
[Qwen3-0.6B Q4_K_M](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf).
Pass the second file as another test argument to check both. For each
prediction, an independent CPU calculation used dequantized FP32 weights,
FP32 activations and FP16 KV. A separate llama.cpp CPU comparison matched
seven of the ten complete sequences. Linux B70 parity remains untested.

## M1 status

| Status | Component | What it covers |
| --- | --- | --- |
| Landed in Git | [`ze_dyn_loader.hpp`](../arcane/include/runtime/ze_dyn_loader.hpp) | Looks up Level Zero exports in `ze_loader.dll` or `libze_loader.so.1` without initializing a device. |
| Landed in Git | [`CMakeLists.txt`](../arcane/CMakeLists.txt) | Builds the host tokenizer and seven engine translation units. Applies the SYCL target at compile and device link time. |
| Landed in Git | [`build_windows.ps1`](../arcane/scripts/build_windows.ps1) | Checks tools, the patch marker, compiler inputs and nonempty executables. |
| Landed in Git | [`test_windows_portability_cpu.py`](../arcane/tests/test_windows_portability_cpu.py) | Checks build inputs, loader behavior, file offsets, binary pipes and mocked Windows inventory. |
| Landed in Git | [`platform.hpp`](../arcane/include/runtime/platform.hpp) | The `_WIN32` stub opens and maps a GGUF. Only the POSIX side has `MappedFile::read_at` at M1. |
| Staged for Wave-17C | Windows file I/O | Adds `ReadFile` with a per-call event and `OVERLAPPED` for concurrent 64-bit `read_at`, including short reads. |
| Staged for Wave-17C | Engine and tokenizer | Sets stdin and stdout to `_O_BINARY` before framing. Adds `#ifdef _WIN32` guards for allocation and file checks, and uses `ZeDynLoader` in TP and virtual-memory code. |
| Staged for Wave-17C | [`hardware.py`](../cli/b70_cli/hardware.py) for `b70 doctor` | Adds Windows CIM display inventory, DLL discovery, memory reporting and lock checks. ReBAR remains unknown. |

## 1. Prepare the validation copy

The staged changes live in **`scratch/w17c_windows_portability.diff`**, outside
the repository. On Linux, start at the repository root. Adjust `port` to
the diff's location. The second test run uses GNU `patch` on temporary
copies of seven files.

```bash
port="$PWD/../scratch/w17c_windows_portability.diff"
python3 -B arcane/tests/test_windows_portability_cpu.py
ARCANE_WINDOWS_PATCH="$port" python3 -B arcane/tests/test_windows_portability_cpu.py
```

At M1 the plain run passes three tests and skips the integration class.
The patched run must print **`Ran 6 tests` and `OK` with zero skips**.
The M1 run used diff SHA-256
`a624bc13d40fc37775518f007485c1f92c73f5e1b58e9e6867011419ce92efd0`.

For the Windows build, run the following once at the root of a **separate
validation copy** on Linux, then transfer that copy to Windows. Skip this
patch step if Wave-17C is already integrated.

```bash
patch -p1 --batch --forward --fuzz=0 -i "$port"
```

The test's temporary copy disappears on exit. The PowerShell wrapper checks
for `set_binary_stdio(` in the actual build tree, even with `-ConfigureOnly`.

## 2. Check the Windows host

| Prerequisite | Required setup |
| --- | --- |
| OS | Windows 10 or Windows 11, 64-bit (x64). |
| GPU and driver | Intel Arc GPU with its matching Windows driver, Level Zero runtime and x64 `ze_loader.dll`. |
| Firmware | Resizable BAR (ReBAR) enabled in BIOS. Verify separately in firmware or Intel's graphics utility. |
| Compiler | Intel oneAPI Base Toolkit with DPC++/`icx`, SYCL, Level Zero headers, Visual Studio C++ build tools and the x64 Windows SDK. |
| Build | CMake 3.25+ and Ninja for both routes. The `build_windows.ps1` wrapper runs them from PowerShell 7 (`pwsh`). |
| Tests | Python 3.12+ on PATH as `python`. Use a supported single-file GGUF that fits one card and has a matching Linux reference. |

Open the **x64 Intel oneAPI command prompt**, start `pwsh`, then change to
the validation copy's root. Keep this shell for the remaining steps.
Stop at the first unexpected nonzero exit.

```powershell
Get-Command icx, cmake, ninja, python, sycl-ls
icx --version
cmake --version
ninja --version
python --version
where.exe ze_loader.dll
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, PNPDeviceID
$env:ONEAPI_DEVICE_SELECTOR = 'level_zero:*'
sycl-ls
```

Confirm the intended Arc appears as a Level Zero GPU. Use its **Level Zero
index** for `--card`. Windows CIM order can differ from the engine's order.

## 3. Choose one target and build

| `B70_AOT_TARGET` | Use |
| --- | --- |
| `intel_gpu_bmg_g31` | Arc Pro B70, the default ahead-of-time build. |
| `intel_gpu_bmg_g21` | Battlemage G21, including B580/B570, with a compiler that supports this target. |
| `spir64` | Portable SPIR-V for driver JIT. Record this as a separate build. |

Set the target once. Use a fresh build directory when changing targets.

```powershell
$target = 'intel_gpu_bmg_g31'
```

### Option A · PowerShell wrapper

```powershell
pwsh -File arcane/scripts/build_windows.ps1 -B70_AOT_TARGET $target -ConfigureOnly
pwsh -File arcane/scripts/build_windows.ps1 -B70_AOT_TARGET $target
$bin = ".\arcane\build\windows-$target"
```

The first invocation checks `compile_commands.json` for seven engine sources
and one tokenizer source, then explicitly skips compilation. The second
builds both executables. Use `-TokenizerOnly` to isolate a host build failure.

### Option B · Direct CMake and Ninja

```powershell
cmake -B build -S arcane -G Ninja `
  -DCMAKE_CXX_COMPILER=icx -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DB70_BUILD_ENGINE=ON `
  "-DB70_AOT_TARGET=$target" -DB70_LINK_JOBS=1
cmake --build build --parallel 1 --target arcane_tokenizer b70_engine
$bin = '.\build'
```

## 4. Smoke-test Windows

### Check the host code and inventory

Run the suite against the patched sources. For a real high-offset read,
set `ARCANE_TEST_FILE` to a local file larger than **4 GiB + 6 bytes**.
Otherwise the suite uses a tiny fixture.

```powershell
Remove-Item Env:ARCANE_WINDOWS_PATCH -ErrorAction SilentlyContinue
# Optional for a file larger than 4 GiB + 6 bytes
# $env:ARCANE_TEST_FILE = 'C:\models\large.gguf'
python -B arcane/tests/test_windows_portability_cpu.py

@'
import json, sys
sys.path.insert(0, "cli")
from b70_cli.hardware import report_to_dict, run_doctor
print(json.dumps(report_to_dict(run_doctor()), indent=2))
'@ | python -B -
```

Require six passes. Check the GPU list, SYCL runtime and Level Zero loader.
For B70 look for PCI `8086:e223`. A null ReBAR field means unknown.

The direct call exercises the staged doctor backend. The full CLI still
imports Unix-only `fcntl` in [`downloader.py`](../cli/b70_cli/downloader.py).
Once that import is portable, check the entry point with
`python -B cli/b70 doctor --json` (installed equivalent `b70 doctor --json`).

### Check both executables

The CMake target `b70_engine` produces `arcane.exe` on Windows. A hard link
named `b70_engine.exe` keeps older launchers working without a second copy.
Use a build directory on a filesystem that supports hard links, such as NTFS.

Replace the example model path and card index. The Python subprocess sends
literal LF bytes and checks the tokenizer's complete reply.

```powershell
$model = 'C:\models\smoke.gguf'
$card = 0
$engine = Join-Path $bin 'arcane.exe'
$tokenizer = Join-Path $bin 'arcane_tokenizer.exe'
Get-FileHash -Algorithm SHA256 -LiteralPath $model
& $engine --help

@'
import subprocess, sys
reply = subprocess.check_output(sys.argv[1:], input=b"Q\n", timeout=30)
if reply != b"@@READY tokenizer\n@@BYE\n":
    raise SystemExit(f"Unexpected tokenizer framing {reply!r}")
'@ | python -B - $tokenizer $model

& $engine --model $model --tokenize-only --prompt 'Hello'
```

Expect exit 0 and a nonempty `TOKENS` line from the engine. These checks
exercise startup and tokenization. The next command runs the GPU.

### Verify one card

```powershell
$smoke = @('--model', $model, '--ctx', '512', '--mode', 'lossless', '--kv', 'f16',
           '--temp', '0', '--tokens', '1,2,3', '--gen', '8')
& $engine --card $card @smoke
```

Require exit 0, `PREFILL 3 tok`, `DECODE` and at least two generated IDs in
`TOKENS`. Prefill supplies the first ID. An immediate stop leaves decode
untested. Compare the full ID list with Linux using the same source revision,
GGUF hash, prompt IDs, topology and lossless settings. Treat timings as
diagnostics only.

### Verify two cards when available

Use a model that supports two-way tensor parallelism and two verified indices.
Set the environment explicitly because the engine's `--p2p` handoff via
`setenv` is Linux-only.

```powershell
$env:B70_TP_P2P = '0'
& $engine --cards '0,1' --p2p off @smoke
if ($LASTEXITCODE -ne 0) { throw 'Host staging failed' }

$env:B70_TP_P2P = '1'
& $engine --cards '0,1' --p2p auto @smoke
Remove-Item Env:B70_TP_P2P
```

Compare both `TOKENS` lines with the matching two-card Linux reference.
Record the actual transfer path from stderr. A successful fallback counts
only as host-staged coverage.

## 5. Watch for Windows-specific failures

**Long prefill chunks.** Windows Display Driver Model (WDDM) timeout detection
and recovery (TDR) can reset a GPU when a task cannot finish or be preempted.
The [default two-second wait](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery)
applies to preemption. A request can span many GPU tasks. Grow prompts
gradually from the smoke case. On a reset, stop launches, save stderr and
the Windows System event log, and check device health. Reduce the prefill
chunk size before resuming (Inkling-2 reads `B70_PREFILL_CHUNK`). Leave TDR
settings alone.

**Peer transfers.** Linux DRM results do not establish WDDM peer access.
[`device.hpp`](../arcane/include/runtime/device.hpp) currently enables the
Level Zero IPC path only on Linux. Expect host staging on Windows, including
with `auto`. Direct P2P needs peer access and a successful IPC import for
every ordered pair, followed by the same token check.

**Paths and bytes.** Quote paths, use `Join-Path` and use `;` between Windows
PATH entries. Start with an ASCII model path, then test spaces and non-ASCII
names separately. `CreateFileA` uses the [active Windows code page](https://learn.microsoft.com/en-us/windows/apps/design/globalizing/use-utf8-code-page).
UTF-8 source compilation alone cannot guarantee UTF-8 filenames. Keep pipe
tests byte-oriented so CR/LF conversion or `0x1A` truncation is visible.

Save the Windows build number, driver and compiler versions, target, device
order, GGUF hash, commands, outputs and any reset events with the result.
Report Windows build, single-card parity, host staging and direct P2P separately.
