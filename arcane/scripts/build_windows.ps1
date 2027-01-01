# Run from PowerShell in an x64 oneAPI environment. CMake owns the compiler
# and device-link flags. Check its actual source list before compiling.
[CmdletBinding()]
param(
    [ValidateSet('intel_gpu_bmg_g31', 'intel_gpu_bmg_g21', 'spir64')]
    [string]$B70_AOT_TARGET = $(if ($env:B70_AOT_TARGET) { $env:B70_AOT_TARGET } else { 'intel_gpu_bmg_g31' }),
    [string]$BuildDir,
    [string]$Compiler = 'icx',
    [ValidateRange(1, 256)][int]$Jobs = 1,
    [ValidateRange(1, 256)][int]$LinkJobs = 1,
    [switch]$XeLpg,
    [switch]$ConfigureOnly,
    [switch]$TokenizerOnly,
    [switch]$StageRuntime,
    [switch]$BuildLtx25,
    [switch]$BuildMinimaxH3
)
$ErrorActionPreference = 'Stop'
if ($BuildLtx25) {
    throw 'arcane_ltx25 is POSIX-only today (requires pread/posix_spawnp and POSIX file semantics); Windows port is not yet implemented.'
}
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($XeLpg) {
    if ($PSBoundParameters.ContainsKey('B70_AOT_TARGET') -and $B70_AOT_TARGET -ne 'spir64') {
        throw 'Xe-LPG requires spir64.'
    }
    $B70_AOT_TARGET = 'spir64'
    if (!$BuildDir) { $BuildDir = Join-Path $root 'build/windows-xe-lpg' }
}
if (!$BuildDir) {
    $BuildDir = Join-Path $root "build/windows-$B70_AOT_TARGET"
}
$engineSources = @(
    'src/models/inkling2_tu.cpp'
    'src/models/qwen4_tu.cpp'
    'src/models/qwen35_tu.cpp'
    'src/models/other_models_tu.cpp'
    'src/models/mla_moe_tu.cpp'
    'src/models/lfm3_tu.cpp'
    'src/models/muse_tu.cpp'
    'src/models/nemochonk_tu.cpp'
    'tools/b70_engine.cpp'  # b70_engine_main
)
$tokenizerSource = 'tools/arcane_tokenizer.cpp'
$activeEngineSources = $engineSources
if ($XeLpg) {
    $activeEngineSources = @(
        'src\models\other_models_tu.cpp'
        'src\models\lfm3_tu.cpp'
        'src\models\muse_tu.cpp'
        'tools\b70_engine.cpp'
    )
}
foreach ($tool in @('cmake', 'ninja', $Compiler)) {
    if (!(Get-Command $tool -CommandType Application -ErrorAction SilentlyContinue)) {
        throw "Cannot find $tool. Start PowerShell from the x64 Intel oneAPI command prompt."
    }
}
$config = @(
    '-S', $root, '-B', $BuildDir, '-G', 'Ninja'
    "-DCMAKE_CXX_COMPILER=$Compiler", '-DCMAKE_BUILD_TYPE=Release'
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DB70_BUILD_ENGINE=ON'
    "-DB70_AOT_TARGET=$B70_AOT_TARGET", "-DB70_LINK_JOBS=$LinkJobs"
    "-DB70_XE_LPG=$($XeLpg.IsPresent)"
)
& cmake @config
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

$database = Get-Content -Raw -LiteralPath (Join-Path $BuildDir 'compile_commands.json') | ConvertFrom-Json
$actual = @($database | ForEach-Object { [IO.Path]::GetFullPath($_.file) })
$expected = @(($activeEngineSources + $tokenizerSource) | ForEach-Object { [IO.Path]::GetFullPath((Join-Path $root $_)) })
if (Compare-Object -ReferenceObject $expected -DifferenceObject $actual) {
    throw 'Unexpected compiler inputs. Check scripts/build.sh, CMakeLists.txt and build_windows.ps1.'
}
if ($ConfigureOnly) {
    Write-Host "SKIPPED compilation and link (-ConfigureOnly). Verified $($activeEngineSources.Count) engine sources and the tokenizer."
    return
}
$targets = @('arcane_tokenizer')
if ($TokenizerOnly) {
    Write-Host 'SKIPPED b70_engine (-TokenizerOnly).'
} else {
    $targets += 'b70_engine'
}
& cmake --build $BuildDir --parallel $Jobs --target @targets
if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }
$outputs = @('arcane_tokenizer.exe')
if (!$TokenizerOnly) { $outputs += 'arcane.exe', 'b70_engine.exe' }
foreach ($name in $outputs) {
    $output = Get-Item -LiteralPath (Join-Path $BuildDir $name)
    if (!$output.Length) { throw "Empty executable $output" }
    Write-Host "Built $($output.FullName)"
}
if (!$TokenizerOnly) {
    $exeHash = (Get-FileHash -Algorithm SHA256 -LiteralPath "$BuildDir\arcane.exe").Hash.ToLowerInvariant()
    $provenance = [ordered]@{
        aot_target = $B70_AOT_TARGET
        xe_lpg = [bool]$XeLpg.IsPresent
        gemma4uv = $true
        muse_glimmer = $true
        arcane_exe_sha256 = $exeHash
    }
    if ($XeLpg) { $provenance['muse_vision'] = $true }
    $provenance | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $BuildDir 'arcane-build-provenance.json') -Encoding UTF8
}

# -BuildLtx25 is rejected upfront at script entry (POSIX-only).

# Optional standalone MiniMax-H3 generator (only when -BuildMinimaxH3 is passed). Links only the 5 MiniMax-H3 TUs.
if ($BuildMinimaxH3 -and $TokenizerOnly) {
    Write-Host 'SKIPPED arcane_minimax_h3.exe (-TokenizerOnly).'
} elseif ($BuildMinimaxH3) {
    throw 'arcane_minimax_h3 is POSIX-only today (requires pread/posix_fadvise/posix_spawnp); Windows port is not yet implemented.'
}

# Optional local deployment for shells without the oneAPI environment.
# Resolve the release DLLs from the same oneAPI installation, never from the system PATH.
if ($StageRuntime) {
    $bin = Split-Path -Parent (Get-Command $Compiler -CommandType Application).Source
    $oneApiRoot = if ($env:ONEAPI_ROOT) { $env:ONEAPI_ROOT } else { Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $bin)) }
    $searchDirs = @($bin)
    foreach ($sub in @('umf\latest\bin', 'tcm\latest\bin')) {
        $cand = Join-Path $oneApiRoot $sub
        if (Test-Path -LiteralPath $cand) { $searchDirs += $cand }
    }
    $resolveDll = {
        param([string]$DllName)
        foreach ($dir in $searchDirs) {
            $path = Join-Path $dir $DllName
            if (Test-Path -LiteralPath $path) {
                $item = Get-Item -LiteralPath $path
                if ($item.LinkType -and $item.Target) {
                    $target = @($item.Target)[0]
                    if (![IO.Path]::IsPathRooted($target)) { $target = Join-Path $dir $target }
                    return Get-Item -LiteralPath $target
                }
                return $item
            }
        }
        throw "Cannot find required Intel runtime DLL '$DllName' under: $($searchDirs -join '; ')"
    }

    $runtime = @('libmmd.dll')
    $staleDlls = @()
    if (!$TokenizerOnly) {
        $sycl = @(Get-ChildItem -LiteralPath $bin -File -Filter 'sycl*.dll' |
            Where-Object Name -Match '^sycl[0-9]+\.dll$')
        if ($sycl.Count -ne 1) { throw "Expected one release SYCL runtime in $bin" }
        $runtime += $sycl[0].Name, 'ur_win_proxy_loader.dll'
        if (Test-Path -LiteralPath (Join-Path $bin 'ur_loader_shared.dll')) {
            # oneAPI 2026.3+ consolidates Level Zero / OpenCL adapters into ur_loader_shared.dll.
            $runtime += 'ur_loader_shared.dll'
            $staleDlls += 'ur_adapter_level_zero.dll', 'ur_adapter_level_zero_v2.dll'
        } else {
            # oneAPI <= 2026.2 ships separate Level Zero UR adapter DLLs.
            $runtime += 'ur_adapter_level_zero.dll', 'ur_adapter_level_zero_v2.dll'
            $staleDlls += 'ur_loader_shared.dll'
        }
        $runtime += 'umf.dll', 'libhwloc-15.dll'
    }
    foreach ($stale in $staleDlls) {
        $stalePath = Join-Path $BuildDir $stale
        if (Test-Path -LiteralPath $stalePath) { Remove-Item -Force -LiteralPath $stalePath }
    }
    $files = foreach ($name in $runtime) { & $resolveDll $name }
    foreach ($file in $files) {
        $dst = Join-Path $BuildDir $file.Name
        Copy-Item -Force -LiteralPath $file.FullName -Destination $dst
        $staged = Get-Item -LiteralPath $dst
        if (!$staged.Length) { throw "Staged DLL is empty: $dst" }
    }
    Write-Host "Staged $($runtime.Count) Intel runtime DLL(s) in $BuildDir"
}
