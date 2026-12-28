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

# Optional standalone LTX 2.5 generator (only when -BuildLtx25 is passed). Compiled directly with icx (MSVC/clang-cl
# front end on Windows) so the default CMake target set and its compile_commands.json check above stay untouched.
if ($BuildLtx25 -and $TokenizerOnly) {
    Write-Host 'SKIPPED arcane_ltx25.exe (-TokenizerOnly).'
} elseif ($BuildLtx25) {
    $ltx25Sources = @(
        'src/models/ltx25_tu.cpp'
        'src/models/ltx25_dit_tu.cpp'
        'src/models/ltx25_video_vae_tu.cpp'
        'src/models/ltx25_upscaler_audio_tu.cpp'
        'tools/arcane_ltx25.cpp'
    )
    foreach ($rel in $ltx25Sources) {
        if (!(Test-Path -LiteralPath (Join-Path $root $rel))) {
            throw "Missing LTX 2.5 source $rel"
        }
    }
    $ltxObjDir = Join-Path $BuildDir 'ltx25-obj'
    New-Item -ItemType Directory -Force -Path $ltxObjDir | Out-Null
    $incDirs = @('include', 'include/runtime', 'include/loaders', 'include/kernels/video', 'src/models')
    foreach ($sub in @('dpas', 'moe', 'attention', 'ssm', 'norm_hc', 'quant', 'sampling')) {
        $incDirs += "include/kernels/$sub"
    }
    $useIcx = $Compiler -notmatch 'icpx'
    if ($useIcx) {
        $incFlags = @($incDirs | ForEach-Object { "/I$(Join-Path $root $_)" })
        $ltxFlags = @(
            '/nologo', '/std:c++20', '/O2', '/W4', '/EHsc', '/bigobj', '/utf-8', '/fp:precise'
            '/clang:-ffp-contract=off', '-foffload-fp32-prec-div', '-foffload-fp32-prec-sqrt', '-Wno-overriding-option'
            '/DNOMINMAX', '/DWIN32_LEAN_AND_MEAN', '/D_CRT_SECURE_NO_WARNINGS', '/D_CRT_NONSTDC_NO_WARNINGS'
            '-fsycl', "-fsycl-targets=$B70_AOT_TARGET", '-fsycl-device-code-split=per_kernel'
        )
        $ltxLinkFlags = @(
            '-fsycl', "-fsycl-targets=$B70_AOT_TARGET", '-fsycl-device-code-split=per_kernel'
            "-fsycl-max-parallel-link-jobs=$LinkJobs"
        )
    } else {
        $incFlags = @($incDirs | ForEach-Object { "-I$(Join-Path $root $_)" })
        $ltxFlags = @(
            '-fsycl', '-O2', '-std=c++20', '-Wall', '-Wextra'
            '-fp-model=precise', '-ffp-contract=off'
            '-foffload-fp32-prec-div', '-foffload-fp32-prec-sqrt', '-Wno-overriding-option'
            "-fsycl-targets=$B70_AOT_TARGET", '-fsycl-device-code-split=per_kernel'
        )
        $ltxLinkFlags = $ltxFlags + @("-fsycl-max-parallel-link-jobs=$LinkJobs")
    }
    $ltxObjs = @()
    foreach ($rel in $ltx25Sources) {
        $obj = Join-Path $ltxObjDir (([IO.Path]::GetFileNameWithoutExtension($rel)) + '.obj')
        $srcPath = Join-Path $root $rel
        if ($useIcx) {
            & $Compiler @ltxFlags @incFlags '/c' $srcPath "/Fo:$obj"
        } else {
            & $Compiler @ltxFlags @incFlags '-c' $srcPath '-o' $obj
        }
        if ($LASTEXITCODE -ne 0) { throw "LTX 2.5 compile failed for $rel ($LASTEXITCODE)" }
        $objItem = Get-Item -LiteralPath $obj -ErrorAction Stop
        if (!$objItem.Length) { throw "Empty object $obj" }
        $ltxObjs += $obj
    }
    $ltxExe = Join-Path $BuildDir 'arcane_ltx25.exe'
    $ltxTmp = "$ltxExe.tmp"
    Remove-Item -LiteralPath $ltxTmp -Force -ErrorAction SilentlyContinue
    try {
        if ($useIcx) {
            & $Compiler @ltxLinkFlags @ltxObjs "/Fe:$ltxTmp"
        } else {
            & $Compiler @ltxLinkFlags @ltxObjs '-o' $ltxTmp
        }
        if ($LASTEXITCODE -ne 0) { throw "arcane_ltx25 link failed ($LASTEXITCODE)" }
        $ltxItem = Get-Item -LiteralPath $ltxTmp -ErrorAction Stop
        if (!$ltxItem.Length) { throw "Empty staged executable $ltxTmp" }
        Move-Item -LiteralPath $ltxTmp -Destination $ltxExe -Force
    } finally {
        if (Test-Path -LiteralPath $ltxTmp) { Remove-Item -LiteralPath $ltxTmp -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "Built $ltxExe"
}

# Optional standalone MiniMax-H3 generator (only when -BuildMinimaxH3 is passed). Links only the 5 MiniMax-H3 TUs.
if ($BuildMinimaxH3 -and $TokenizerOnly) {
    Write-Host 'SKIPPED arcane_minimax_h3.exe (-TokenizerOnly).'
} elseif ($BuildMinimaxH3) {
    throw 'arcane_minimax_h3 is POSIX-only today (requires pread/posix_fadvise/posix_spawnp); Windows port is not yet implemented.'
}

# Optional local deployment for shells without the oneAPI environment.
# Resolve the release DLLs from the same compiler, never from the system PATH.
if ($StageRuntime) {
    $bin = Split-Path -Parent (Get-Command $Compiler -CommandType Application).Source
    $runtime = @('libmmd.dll')
    if (!$TokenizerOnly) {
        $sycl = @(Get-ChildItem -LiteralPath $bin -File -Filter 'sycl*.dll' |
            Where-Object Name -Match '^sycl[0-9]+\.dll$')
        if ($sycl.Count -ne 1) { throw "Expected one release SYCL runtime in $bin" }
        $runtime += $sycl[0].Name, 'ur_win_proxy_loader.dll', 'ur_adapter_level_zero.dll',
                    'ur_adapter_level_zero_v2.dll', 'umf.dll', 'libhwloc-15.dll'
    }
    $files = foreach ($name in $runtime) {
        Get-Item -LiteralPath (Join-Path $bin $name)
    }
    $files | Copy-Item -Destination $BuildDir
    Write-Host "Staged $($runtime.Count) Intel runtime DLL(s) in $BuildDir"
}
