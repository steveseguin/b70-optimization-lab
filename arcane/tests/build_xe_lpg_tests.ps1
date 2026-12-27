# Build the standalone Windows Xe-LPG checks from an Intel oneAPI x64 developer shell.
# Uses the generated win32 headers. Never adds these files to an engine target.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][string]$OutputDir,
    [ValidateSet('qwen4_expert','qwen4_ops','qwen4_q6_head','muse_tiles','muse_draft')]
    [string[]]$Tests = @('qwen4_expert','qwen4_ops','qwen4_q6_head','muse_tiles','muse_draft')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$build = (Resolve-Path -LiteralPath $BuildDir).Path
$cache = Get-Content -LiteralPath (Join-Path $build 'CMakeCache.txt')
if (!($cache -match '^B70_XE_LPG:BOOL=(ON|TRUE|1)$') -or !($cache -match '^B70_AOT_TARGET:STRING=spir64$')) {
    throw 'Pass the Windows -XeLpg build directory.'
}
$out = (New-Item -ItemType Directory -Force -Path $OutputDir).FullName
$includes = @('include','include/runtime','include/loaders','src','src/models','tools')
$includes += @('dpas','moe','attention','ssm','norm_hc','quant','sampling') | ForEach-Object { "include/kernels/$_" }
$flags = @(
    '/nologo','/EHsc','/O2','/Ob2','/DNDEBUG','-Qstd:c++20','-MD','/bigobj','/utf-8',
    '-DB70_XE_LPG=1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_CRT_NONSTDC_NO_WARNINGS',
    '-D_CRT_SECURE_NO_WARNINGS','/DWIN32','/D_WINDOWS','-fsycl','-fsycl-targets=spir64',
    '/fp:precise','/clang:-ffp-contract=off','-foffload-fp32-prec-div','-foffload-fp32-prec-sqrt',
    '-fsycl-device-code-split=per_kernel','-fsycl-max-parallel-link-jobs=4',
    '-Wno-overriding-option','-Wno-deprecated-declarations',"-I$build/win32"
)
$flags += $includes | ForEach-Object { "-I$root/$_" }
Push-Location -LiteralPath $out
try {
    foreach ($test in $Tests) {
        $stem = "test_xe_lpg_$test"
        & icx @flags "$PSScriptRoot/$stem.cpp" "/Fe:$stem.exe"
        if ($LASTEXITCODE) { throw "Build failed for $stem ($LASTEXITCODE)" }
        if ($test.StartsWith('qwen4_')) {
            $preset = @('--' + $test.Replace('_','-'))
            if ($test -eq 'qwen4_q6_head') {
                $preset = @('--match','launch_gemm_typedILj14ELi8ELb0E','--match','Q6HeadKernelILi1E',
                            '--match','Q6HeadKernelILi2E','--match','Q6HeadKernelILi4E')
            }
            & python "$PSScriptRoot/check_xe_lpg_images.py" "$stem.exe" @preset --json "$stem.json"
            if ($LASTEXITCODE) { throw "Offline compilation failed for $stem" }
        }
    }
} finally {
    Pop-Location
}
