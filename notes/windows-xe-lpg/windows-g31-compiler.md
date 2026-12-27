# Checking the Windows G31 compiler with Muse Wave 2AM

The Q3_K DPAS kernels for widths 8, 16 and 32 provide a short offline check before a full Windows G31 link. No GPU or weights are needed. Use an x64 Visual Studio and oneAPI shell. The source capture needs the G31 build's compile commands. The check needs the compiled Muse object, which also exists after an offline link failure.

On the 265K test PC, the oneAPI 2026.2.1 package included ocloc and IGC 32.0.101.9176. The offline compiler reported an internal error on three images. Wave 2AM without the Windows Xe-LPG changes generated exactly the same three inputs and had the same failures. A private copy of ocloc with the installed Intel graphics driver's 32.0.101.9261 compiler libraries compiled all three. The [compiler comparison](../../data/2026-12-27-windows-g31-2am.json) records the hashes. This tests offline compilation and startup only. No physical B70 was attached.

## Reproduce the check

From the lab root, select an existing G31 build directory. The two output directories below must be new.

```powershell
$build = Resolve-Path arcane/build/windows-g31
$work = Join-Path $env:TEMP ("arcane-g31-" + [guid]::NewGuid())
$object = Join-Path $build "CMakeFiles/b70_engine.dir/src/models/muse_tu.cpp.obj"
$ocloc = (Get-Command ocloc.exe -CommandType Application | Select-Object -First 1).Source
python -B arcane/tests/check_xe_lpg_g31_isolation.py capture $build "$work/capture" muse_tu.cpp
if ($LASTEXITCODE) { throw 'G31 capture failed' }
python -B arcane/tests/check_windows_g31_muse_q3k.py "$work/capture" $object "$work/first" --ocloc $ocloc
```

Use the same `icx`, `sycl-post-link` and `llvm-spirv` as the build. The check gets the translator options from the compiler's dry run. An unrestricted translator extension list can introduce an unrelated `SPV_KHR_float_controls2` rejection. Check the individual logs and `images.json` before proceeding.

## Tested process-local compiler selection

The failed build used the compiler shipped with oneAPI. To reproduce the second configuration, set `$driver` to the installed Intel display driver's directory under `Windows/System32/DriverStore/FileRepository` containing the **9261** 64-bit libraries. Check the provider and version on this PC. Use one consistent set of driver files. The following copies go to the temporary test directory. They stay out of installed tools, the driver store, Git and the app.

```powershell
$ErrorActionPreference = 'Stop'
$local = New-Item -ItemType Directory -Path "$work/compiler"
$toolDir = Split-Path -Parent $ocloc
foreach ($name in 'ocloc.exe','ocloc64.dll') {
    Copy-Item -LiteralPath (Join-Path $toolDir $name) -Destination $local.FullName
}
if ((Get-Item -LiteralPath (Join-Path $driver 'igc64.dll')).VersionInfo.ProductVersion -ne '32.0.101.9261') {
    throw 'Different compiler version. Verify independently before using this recipe.'
}
foreach ($name in 'igc64.dll','igc-default64.dll','igc-fallback64.dll','igdfcl64.dll','iga64.dll','opencl-clang264.dll') {
    Copy-Item -LiteralPath (Join-Path $driver $name) -Destination $local.FullName
}
python -B arcane/tests/check_windows_g31_muse_q3k.py "$work/capture" $object "$work/second" --ocloc "$work/compiler/ocloc.exe"
if ($LASTEXITCODE) { throw 'G31 offline check failed' }
$oldPath = $env:Path
try {
    $env:Path = "$work/compiler;$oldPath"
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File arcane/scripts/build_windows.ps1 -BuildDir "$work/g31" -Jobs 2 -LinkJobs 4 -StageRuntime
    if ($LASTEXITCODE) { throw 'G31 build failed' }
    python -B arcane/tests/check_windows_build.py "$work/g31" $smallQwen
    if ($LASTEXITCODE) { throw 'Windows startup failed' }
} finally {
    $env:Path = $oldPath
}
```

Set `$smallQwen` to the Qwen3 0.6B Q4_K_M GGUF before the startup test. Use short paths for the build and work directory. Preserve the existing Linux toolchain, G31 flags and kernel choices. Coordinate an idle hardware window before drawing performance conclusions on a B70.
