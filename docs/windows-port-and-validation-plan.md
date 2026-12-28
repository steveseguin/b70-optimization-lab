# Arcane on Windows

The Windows build uses the same C++ engine and tokenizer as Linux.
Choose **B70** for the default Xe2 build or **Xe-LPG** for the experimental
single-GPU worker tested on a Core Ultra 7 265K.

For a graphical setup wizard, see the [optional Windows installer](../arcane/windows/README.md).

## Validation status

Initial tests on December 12, 2026 used Windows 11 build 26200 and oneAPI 2026.2.1.
The only Intel GPU on this host was a Core Ultra 7 265K iGPU (`8086:7D67`).

| Windows build | Verified here | Still to verify |
| --- | --- | --- |
| B70 Xe2 (`intel_gpu_bmg_g31`) | All eight engine sources compiled on December 27, device linking succeeded, and the [startup and tokenizer check](../arcane/tests/check_windows_build.py) passed. Wave 2AM required [IGC 9261 on this PC](../notes/windows-xe-lpg/windows-g31-compiler.md). | [Run one physical B70](#verify-one-card) and compare token IDs against Linux before testing multiple cards. |
| Portable Xe2 (`spir64`) | Build, startup and CPU tokenization passed. | Driver compilation and inference on Xe2 hardware. |
| [Xe-LPG](#xe-lpg-dense-worker) (`-XeLpg`) | GPU inference matched 153 reference token IDs across ten prompts on two small Qwen models. Gemma 4 E4B ran text. Gemma 4 12B and Muse Glimmer INT4 ran text and red/blue image tests. | [LFM2-VL hardware checks](#gemma-4-and-lfm2-vl-on-xe-lpg). |

**Impact on the Linux lab.** The [Linux build](../arcane/scripts/build.sh)
keeps its G31 default, per-source kernel grouping and `b70_engine` executable.
The [CMake build](../arcane/CMakeLists.txt) uses per-kernel grouping on
Windows and links the Clang CPU helper library only on Windows Xe2. Xe-LPG requires explicit selection.
The Windows checks establish compatibility for the cases above. Linux B70
performance and model qualification remain separate.

## 1. Get the Windows build sources

If you already have the repository, work from its root. For a new source
snapshot, export just the Arcane tree with Git for Windows. The current tree
no longer has colon-named captures, but an ordinary Windows checkout can still
fail on deeply nested historical archive paths ([#604](https://github.com/steveseguin/b70-optimization-lab/issues/604)).
The targeted export avoids those archives without changing Git or Windows
path settings. Run from a fresh folder.

```powershell
git clone --bare --depth 1 --filter=blob:none --branch main https://github.com/steveseguin/b70-optimization-lab.git arcane-source.git
git --git-dir=arcane-source.git archive --prefix=arcane/ -o arcane-src.zip main:arcane
Expand-Archive -LiteralPath .\arcane-src.zip -DestinationPath .
```

The engine, tokenizer and Xe-LPG checks are self-contained under `arcane\`.
For the optional CLI inventory and host tests, also export `cli\` and the two
documents checked by the portability suite.

```powershell
git --git-dir=arcane-source.git archive -o host-checks.zip main cli docs/windows-port-and-validation-plan.md docs/intel-gpu-support-matrix.md
Expand-Archive -LiteralPath .\host-checks.zip -DestinationPath .
```

### Working on the source with Git

For contributions, create a sparse working copy instead of extracting ZIPs.
This retains Git metadata and intentionally leaves the nested archival trees
outside the working directory. Run in a new, empty folder:

```powershell
git init
git remote add origin https://github.com/steveseguin/b70-optimization-lab.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git fetch --no-tags --depth=1 --filter=blob:none origin main
git sparse-checkout init --cone
git sparse-checkout set arcane cli docs tools
git checkout --detach FETCH_HEAD
git status --short
```

The two Git configuration entries are local to this new repository. Replace
`main` with a specific commit in the fetch command if reproducing a result.
Create a local branch before editing (for example, `git switch -c my-change`).
Do not expand the sparse checkout to the whole archive on Windows while #604
is unresolved. This restricted checkout is not a full lab checkout.

On [Wave26I's exact Windows runner check](https://github.com/steveseguin/b70-optimization-lab/actions/runs/51229298473/job/158238369356)
the selected directories and root files materialized cleanly without
long-path settings changes; 19 Windows Python serving smoke tests passed.
This does not establish a Windows compiler build or native GPU inference.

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
allows parallel compilation and linking. The Windows Xe-LPG build also splits
kernels so a first image request can compile only the required operations.
Linux keeps the existing per-source setting.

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
directory. The Xe-LPG build uses four engine sources, `other_models_tu.cpp`,
`lfm3_tu.cpp`, `muse_tu.cpp` and `b70_engine.cpp`. Use one GPU and FP16 KV. The first prompt
can take several seconds while the driver compiles the kernels. MoE,
Qwen3.5+, MTP and multi-card inference remain excluded.

**Windows 11 validation, December 12, 2026.** With oneAPI `2026.2.1`
and drivers `32.0.101.6881` and `32.0.101.9261`, the [worker test](../arcane/tests/check_xe_lpg.py)
matched 73 greedy IDs for Qwen2.5 Q8_0 and 80 for
[Qwen3-0.6B Q4_K_M](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf).
Pass the second file as another test argument to check both. For each
prediction, an independent CPU calculation used dequantized FP32 weights,
FP32 activations and FP16 KV. A separate llama.cpp CPU comparison matched
seven of the ten complete sequences. Linux B70 parity remains untested.

#### Gemma 4 and LFM2-VL on Xe-LPG

These paths are **experimental**. LFM2-VL still needs a hardware run. The Qwen
reference IDs above cover only the two named Qwen files. Use the same `$engine`
from the `-XeLpg` build, one GPU and `--slots 1`. Check that weights, FP16 KV,
workspace and any projector fit the [shared memory budget](intel-gpu-support-matrix.md#adjust-for-real-memory).

**#385 · Dense Gemma 4 E4B and 12B** (`gemma4`). Set `$gemma` to the
local GGUF path and run each model separately. The [graph](../arcane/src/models/gemma4_graph.hpp)
keeps the raw GGUF layout. Token embeddings and projections, including E4B
per-layer embeddings, accept `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`,
`Q4_K`, `Q5_K` and `Q6_K`. Each tensor must qualify even in a mixed-quant
file. Gemma 4 MoE and Gemma drafting are unavailable on Xe-LPG.

```powershell
& $engine --model $gemma --card 0 --slots 1 --ctx 512 --mode lossless --kv f16 --temp 0 --tokens '1,2,3' --gen 8
```

Compare the generated IDs with a matching reference as in [Verify one card](#verify-one-card).
For image input use the unified 12B model and its matching Gemma4UV projector.
E4B has per-layer embeddings and supports text only. In Desktop, keep
`arcane-build-provenance.json` next to the portable worker and the
matching `mmproj-*.gguf` next to the model. Check for `vision=1` before
sending images. The native Windows chat test identified solid red and blue
384 × 384 images on driver `32.0.101.9261`.

```powershell
& $engine --model $gemma12 --card 0 --slots 1 --ctx 1024 --mode lossless --kv f16 --serve --vision $gemma12Projector
```

**Muse Glimmer 1.5 30B** (`muse-glimmer`). Tested text generation with
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`. The worker reported about 15 GiB
at 512 tokens. Allow room for the prompt and internal reasoning. A short
generation can finish before any answer appears. Windows Xe-LPG reads
matrix rows into its reusable staging buffer. Set
`B70_XE_LPG_MUSE_READ_AT=0` to compare the previous mapped upload.
Set `B70_XE_LPG_MUSE_TILES=0` to compare the previous prefill schedule.

For images on Windows, pair the INT4 model with
`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`. Current Desktop builds look for
`muse_glimmer` and `muse_vision` in the Xe-LPG manifest and require the
worker's `vision=1` capability. Use one slot and allow time for the vision
encoder. Keep the projector separate for text-only use.

For text, the matching `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
assistant is an experimental command-line option. Add `--draft $assistant`
and `--spec 1`, `2` or `3` to the one-shot command. This requires lossless
mode, FP16 KV and a single slot. Combining the assistant with vision,
prompt lookup or the interactive server is unsupported.

```powershell
& $engine --model $muse --card 0 --slots 1 --ctx 512 --mode lossless --kv f16 --temp 0 --reasoning-effort low --chat 'What is 9 times 7? Answer with just the number.' --gen 192
& $engine --model $muse --card 0 --slots 1 --ctx 4096 --mode lossless --kv f16 --serve --vision $museProjector
python -B arcane/tests/check_xe_lpg_models.py $engine --gemma $gemmaE4B $gemma12 --muse $muse
```

The [optional model check](../arcane/tests/check_xe_lpg_models.py) compares
greedy IDs with the earlier SIMD loop in four fresh processes per model.
`B70_XE_LPG_Q8_R4=0` disables four-row Q8_0 decode and
`B70_XE_LPG_FULL_TILES=0` disables grouped Q8_0 and Q4_K prompt processing.
Both switches affect only the Xe-LPG build. The [projection test](../arcane/tests/test_xe_lpg_projection_gpu.cpp)
also checks individual float outputs, tails, bias and accumulation.

For Gemma 4 E4B and 12B, the Windows worker recognizes the 64-CU Xe-LPG
iGPU with PCI ID `8086:7d67` at model load. With one slot, FP16 KV and lossless
mode, it automatically uses [tiled Q8_0 prompt projections](../arcane/tests/xe_lpg_265k/README.md#automatic-gemma-4-q8_0-prefill-on-windows-xe-lpg)
for the measured shapes at 8–256 tokens per batch. This batch size is independent
of the context limit. Unsupported shapes, verification and decoding use the
existing dispatcher. Set `B70_XE_LPG_GEMMA_TILES=0` to disable only this change.
The existing `B70_XE_LPG_FULL_TILES=0` also disables the Gemma tiles.

```powershell
cmake --build $bin --target test_xe_lpg_projection_gpu
& (Join-Path $bin 'test_xe_lpg_projection_gpu.exe')
```

**#417 · Dense LFM2 with optional vision** (`lfm2`). For LFM2-VL, set `$models`
to the directory holding this matching pair. The [vision transformer](../arcane/src/models/lfm3_vision.hpp)
(ViT) uses pure SIMT kernels on Xe-LPG. The worker excludes `lfm2moe` and
`lfm3` NVFP4.

```powershell
$lfm = Join-Path $models 'LFM2-VL-1.6B-Q8_0.gguf'
$proj = Join-Path $models 'mmproj-LFM2-VL-1.6B-F16.gguf'
& $engine --model $lfm --card 0 --slots 1 --ctx 2048 --mode lossless --kv f16 --serve --vision $proj
```

Check for `vision=1` on the `@@CAP` line and `arch=lfm2` on `@@READY`.
Exercise the [pipe commands](../arcane/tools/b70_engine.cpp) in order.

1. Send `I <key> <width> <height> <rgb-file>` with a path without spaces.
   The file must contain exactly `width × height × 3` bytes of 8-bit RGB, top
   row first. Read `@@IMG <key> <rows> <first-id> <seconds>`.
2. Send `F` followed by the prompt token IDs, inserting every image ID from
   `first-id` through `first-id + rows - 1` in order at the image position.
   Check for `@@FED` and compare its next token with the same image and prompt
   on the reference build.
3. Send `R` to reset the sequence and expect `@@OK`. Send `Q` to exit.

For text only, omit `--vision $proj`. Check for `vision=0` on `@@CAP`.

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

With the [host test files](#1-get-the-windows-build-sources) present, run the host suite in the oneAPI shell.
For a real high-offset read, set `ARCANE_TEST_FILE` to a local file larger
than **4 GiB + 6 bytes**.
Otherwise the suite uses a tiny fixture.

```powershell
# Optional for a file larger than 4 GiB + 6 bytes
# $env:ARCANE_TEST_FILE = 'C:\models\large.gguf'
python -B arcane/tests/test_windows_portability_cpu.py

python -B cli/b70 doctor --json
```

Require the host suite to pass. Check the GPU list, SYCL runtime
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
