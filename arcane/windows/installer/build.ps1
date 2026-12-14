# Local Windows packaging only. Run after build_windows.ps1 -StageRuntime.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('b70','xe-lpg')][string]$Target,
    [Parameter(Mandatory)][string]$Bin,
    [Parameter(Mandatory)][string]$IntelLicense,
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [string]$MakeNSIS = "${env:ProgramFiles(x86)}\NSIS\makensis.exe",
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$Target = $Target.ToLowerInvariant()
$Bin = (Resolve-Path -LiteralPath $Bin).Path
$IntelLicense = (Resolve-Path -LiteralPath $IntelLicense).Path
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").Path
$out = Join-Path $root 'build\installers'
$obj = Join-Path $root 'build\installer-obj'
$compile = @('/nologo','/target:winexe','/platform:x64','/optimize+','/r:System.Web.Extensions.dll')
$defines = @("/DVERSION=$Version", "/DTARGET=$Target", "/DBIN=$Bin", "/DINTELLICENSE=$IntelLicense")
if ($Smoke) {
    $out = $obj = Join-Path $root 'build\installer-smoke'
    $compile += '/define:SMOKE'
    $defines += "/DSMOKE=$out"
}
$exeHash = (Get-FileHash -Algorithm SHA256 -LiteralPath "$Bin\arcane.exe").Hash.ToLowerInvariant()
$provPath = Join-Path $Bin 'arcane-build-provenance.json'
$cache = Join-Path $Bin 'CMakeCache.txt'
if (Test-Path -LiteralPath $provPath) {
    $prov = Get-Content -Raw -LiteralPath $provPath -Encoding UTF8 | ConvertFrom-Json
    if ($prov.aot_target -isnot [string] -or $prov.xe_lpg -isnot [bool] -or
        $prov.arcane_exe_sha256 -isnot [string]) {
        throw "Invalid build provenance in $provPath"
    }
    $targetMatches = if ($Target -eq 'b70') {
        $prov.aot_target -ceq 'intel_gpu_bmg_g31' -and $prov.xe_lpg -eq $false
    } else {
        $prov.aot_target -ceq 'spir64' -and $prov.xe_lpg -eq $true
    }
    if (!$targetMatches) {
        throw "Cannot package $Target with aot_target=$($prov.aot_target) xe_lpg=$($prov.xe_lpg) from $provPath"
    }
    $hashMatches = $prov.arcane_exe_sha256 -ceq $exeHash
    if (!$hashMatches) {
        throw "arcane.exe SHA-256 does not match $provPath. Rebuild with build_windows.ps1."
    }
} elseif ($Target -eq 'b70') {
    throw "Missing $provPath. Build the G31 engine with build_windows.ps1 before packaging B70."
}
if ($Target -eq 'b70' -and (Test-Path -LiteralPath $cache)) {
    if (!(Select-String -LiteralPath $cache -Quiet -CaseSensitive -Pattern '^B70_AOT_TARGET:STRING=intel_gpu_bmg_g31$') -or
        (Select-String -LiteralPath $cache -Quiet -Pattern '^B70_XE_LPG:BOOL=(ON|TRUE|1)$')) {
        throw "Expected a G31 build with Xe-LPG disabled in $cache"
    }
}
$help = @(& "$Bin\arcane.exe" --help)
$signature = if ($Target -eq 'xe-lpg') { 'Xe-LPG SIMD' } else { 'Xe2 SYCL' }
if ($LASTEXITCODE -ne 0 -or !$help -or $help[0] -notmatch $signature) {
    throw "Expected a staged $Target build in $Bin"
}
Write-Host "Verified target=$Target arcane.exe sha256=$exeHash"
New-Item -ItemType Directory -Path $out -Force | Out-Null
New-Item -ItemType Directory -Path $obj -Force | Out-Null
$helper = Join-Path $obj 'ArcaneSetupHelper.exe'
$setup = Join-Path $out "Arcane-Setup-x64-$Target-$Version.exe"
& $csc @compile "/out:$helper" "$PSScriptRoot\SetupHelper.cs"
if ($LASTEXITCODE) { throw 'Setup helper compilation failed' }
& $MakeNSIS /V2 @defines "/DHELPERFILE=$helper" "/DOUTPUT=$setup" "$PSScriptRoot\Arcane.nsi"
if ($LASTEXITCODE) { throw 'Installer compilation failed' }
Get-FileHash -LiteralPath $setup
