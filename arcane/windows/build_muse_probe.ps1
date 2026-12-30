# Run after build_windows.ps1 -XeLpg in an x64 Intel oneAPI shell.
param([switch]$IQuant)
$name = if ($IQuant) { 'muse_iq_probe' } else { 'muse_probe' }
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot\..").Path
$inc = @('include','include/runtime','include/loaders','build/windows-xe-lpg/win32') +
       @('dpas','moe','attention','ssm','norm_hc','quant','sampling' | ForEach-Object {"include/kernels/$_"})
$flags=$inc | ForEach-Object {"-I$root/$_"}
$dest="$root\build\windows-xe-lpg"
Push-Location $dest
try {
    & icx @flags /EHsc /O2 /MD /bigobj /utf-8 -Qstd:c++20 -DB70_XE_LPG=1 -DNOMINMAX -DWIN32_LEAN_AND_MEAN `
        -fsycl -fsycl-targets=spir64 -fsycl-max-parallel-link-jobs=4 -fsycl-device-code-split=per_kernel /fp:precise /clang:-ffp-contract=off `
        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt "$PSScriptRoot\${name}.cpp" "/Fe:${name}.exe"
    if ($LASTEXITCODE) { throw "Probe build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
