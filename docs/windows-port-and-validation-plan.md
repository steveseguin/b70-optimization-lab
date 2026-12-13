# Arcane on Windows

The Windows build uses the same C++ engine and tokenizer as Linux.
Choose **B70** for the default Xe2 build or **Xe-LPG** for the experimental
single-GPU worker tested on a Core Ultra 7 265K.

For a graphical setup wizard, see the [optional Windows installer](../arcane/windows/README.md).

## Validation status

Tested December 12, 2026 on Windows 11 build 26200 with oneAPI 2026.2.1.
The only Intel GPU on this host was a Core Ultra 7 265K iGPU (`8086:7D67`).

| Windows build | Verified here | Still to verify |
| --- | --- | --- |
| B70 Xe2 (`intel_gpu_bmg_g31`) | All seven engine sources compiled, device linking succeeded, and the [startup and tokenizer check](../arcane/tests/check_windows_build.py) passed. | [Run one physical B70](#verify-one-card) and compare token IDs against Linux before testing multiple cards. |
| Portable Xe2 (`spir64`) | Build, startup and CPU tokenization passed. | Driver compilation and inference on Xe2 hardware. |
| [Xe-LPG](#xe-lpg-dense-worker) (`-XeLpg`) | GPU inference matched 153 reference token IDs across ten prompts on two small Qwen models. | Other iGPU models and workloads. |

**Impact on the Linux lab.** The [Linux build](../arcane/scripts/build.sh)
keeps its G31 default, per-source kernel grouping and `b70_engine` executable.
The [CMake build](../arcane/CMakeLists.txt) limits the per-kernel workaround
and Clang CPU helper library to Windows Xe2. Xe-LPG requires explicit selection.
The Windows checks establish compatibility for the cases above. Linux B70
performance and model qualification remain separate.

## 1. Get the Windows build sources

If you already have the repository, work from its root. For a new source
snapshot, export just the Arcane tree with Git for Windows. This avoids
unrelated lab captures with colons in their filenames. Run from a fresh folder.

```powershell
git clone --bare --depth 1 --filter=blob:none --branch main https://github.com/steveseguin/b70-optimization-lab.git arcane-source.git
git --git-dir=arcane-source.git archive --prefix=arcane/ -o arcane-src.zip main:arcane
Expand-Archive -LiteralPath .\arcane-src.zip -DestinationPath .
```

The engine, tokenizer and Xe-LPG checks are self-contained under `arcane\`.
For the optional CLI inventory and host tests, also export `cli\`.

```powershell
git --git-dir=arcane-source.git archive --prefix=cli/ -o cli-src.zip main:cli
Expand-Archive -LiteralPath .\cli-src.zip -DestinationPath .
```

## 2. Check the Windows host

| Prerequisite | Required setup |
| --- | --- |
| OS | Windows 10 or Windows 11, 64-bit (x64). |
| GPU and driver | Supported Intel GPU with its matching Windows driver, Level Zero runtime and x64 `ze_loader.dll`. |
| Firmware | For discrete Arc cards, check Resizable BAR (ReBAR) in firmware or Intel’s graphics utility. |
| Compiler | Intel oneAPI Base Toolkit with DPC++/`icx`, SYCL, Level Zero and OpenCL headers, `ocloc` for ahead-of-time compilation, Visual Studio C++ build tools and the x64 Windows SDK. |
| Build | CMake 3.25+, Ninja and Windows PowerShell 5.1 or PowerShell 7. Use an NTFS build folder for hard links. |
| Tests | Python 3.12+ on PATH as `python`. Use a supported single-file GGUF that fits one card and has a matching Linux reference. |

Open the **x64 Intel oneAPI command prompt**, start PowerShell, then change
to the folder containing `arcane\`. Use this shell to build.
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

Confirm the intended Intel GPU appears as a Level Zero GPU. Use its **Level Zero
index** for `--card`. Windows CIM order can differ from the engine's order.

## 3. Choose one target and build

| `B70_AOT_TARGET` | Use |
| --- | --- |
| `intel_gpu_bmg_g31` | Arc Pro B70, the default ahead-of-time build. |
| `intel_gpu_bmg_g21` | Battlemage G21, including B580/B570, with a compiler that supports this target. |
| `spir64` | Portable SPIR-V for driver JIT. Record this as a separate build. |

For **Xe-LPG**, go directly to the [Xe-LPG instructions](#xe-lpg-dense-worker).
For **Xe2**, set the target below. Use a fresh build directory when changing
targets or compilers.

```powershell
$target = 'intel_gpu_bmg_g31'
```

### Xe2 with PowerShell

```powershell
./arcane/scripts/build_windows.ps1 -B70_AOT_TARGET $target -StageRuntime
$bin = ".\arcane\build\windows-$target"
```

[The wrapper](../arcane/scripts/build_windows.ps1) checks the compiler inputs
and builds the engine and tokenizer. Add `-ConfigureOnly` to check the build
plan or `-TokenizerOnly` to build just the CPU tokenizer.

`-StageRuntime` copies the Intel release DLLs from the compiler's bin folder
beside the executables. You can then use `arcane.exe` from ordinary PowerShell
without changing your system PATH. Keep those files together. The Intel GPU
driver and x64 Visual C++ runtime are still required. Omit the switch to
keep using a configured oneAPI shell. No DLLs are downloaded by the wrapper.

The Windows Xe2 build compiles kernels separately to avoid an Intel compiler
failure when processing a group of matrix kernels. This increases link time
and binary size. On a machine with enough memory, `-Jobs 4 -LinkJobs 4`
allows parallel compilation and linking. Linux and Xe-LPG keep the existing
per-source setting.

### Xe-LPG dense worker

For a Core Ultra 7 265K (`8086:7D67`), use the separate SIMD build.
This GPU exposes 64 KiB of local memory per workgroup and no DPAS.
The worker reuses Arcane's dense graph, SIMD16 projections and attention,
native tokenizer and pipe protocol. The normal Xe2 build stays the default.
Selecting `spir64` alone still compiles matrix kernels.

In the oneAPI shell, set `$model` to your local
[Qwen2.5-0.5B-Instruct Q8_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf).

```powershell
./arcane/scripts/build_windows.ps1 -XeLpg -StageRuntime
$bin = '.\arcane\build\windows-xe-lpg'
$engine = Join-Path $bin 'arcane.exe'
& $engine --model $model --card 0 --ctx 512 --chat 'What is 2 + 2?' --gen 24
python -B arcane/tests/check_xe_lpg.py $engine $model
```

For CMake, set `-DB70_XE_LPG=ON -DB70_AOT_TARGET=spir64` in a fresh build
directory. Use one GPU, a dense text GGUF and FP16 KV. The first prompt
can take several seconds while the driver compiles the kernels. MoE,
Gemma 4, Qwen3.5+, vision, MTP and multi-card inference are excluded.

**Windows 11 validation, December 12, 2026.** With oneAPI `2026.2.1`
and drivers `32.0.101.6881` and `32.0.101.9261`, the [worker test](../arcane/tests/check_xe_lpg.py)
matched 73 greedy IDs for Qwen2.5 Q8_0 and 80 for
[Qwen3-0.6B Q4_K_M](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf).
Pass the second file as another test argument to check both. For each
prediction, an independent CPU calculation used dequantized FP32 weights,
FP32 activations and FP16 KV. A separate llama.cpp CPU comparison matched
seven of the ten complete sequences. Linux B70 parity remains untested.

### Xe2 with direct CMake and Ninja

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

With both `arcane` and `cli` present, run the host suite in the oneAPI shell.
For a real high-offset read, set `ARCANE_TEST_FILE` to a local file larger
than **4 GiB + 6 bytes**.
Otherwise the suite uses a tiny fixture.

```powershell
# Optional for a file larger than 4 GiB + 6 bytes
# $env:ARCANE_TEST_FILE = 'C:\models\large.gguf'
python -B arcane/tests/test_windows_portability_cpu.py

python -B cli/b70 doctor --json
```

Require six passes from the host tests. Check the GPU list, SYCL runtime
and Level Zero loader. For B70 look for PCI `8086:e223`. A null ReBAR field
means unknown.

### Check both executables

The CMake target `b70_engine` produces `arcane.exe` on Windows. A hard link
named `b70_engine.exe` keeps older launchers working without a second copy.
Set `$bin` to the output folder and replace the example model path and card
index. These checks run on the CPU, even for a B70 build on an iGPU host.

```powershell
$model = 'C:\models\smoke.gguf'
$card = 0
$engine = Join-Path $bin 'arcane.exe'
Get-FileHash -Algorithm SHA256 -LiteralPath $model
& $engine --help
& $engine --model $model --tokenize-only --prompt 'Hello'
```

Expect exit 0 and a nonempty `TOKENS` line. For a `-StageRuntime` build,
[check both executables](../arcane/tests/check_windows_build.py) with only
Windows system directories on the child processes' PATH. This verifies
the hard link, UTF-8 prompt handling and exact tokenizer pipe framing.

```powershell
python -B arcane/tests/check_windows_build.py $bin $model
```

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

**Paths and bytes.** Both executables embed a [UTF-8 manifest](../arcane/scripts/utf8.manifest).
Windows 10 version 1903 and later honor its [process code page](https://learn.microsoft.com/en-us/windows/apps/design/globalizing/use-utf8-code-page).
Quote model paths with spaces. Keep pipe tests byte-oriented so CR/LF
conversion or `0x1A` truncation is visible.

Save the Windows build number, driver and compiler versions, target, device
order, GGUF hash, commands, outputs and any reset events with the result.
Report Windows build, single-card parity, host staging and direct P2P separately.
