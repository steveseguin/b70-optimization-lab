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
$help = & "$Bin\arcane.exe" --help
$signature = if ($Target -eq 'xe-lpg') { 'Xe-LPG SIMD' } else { 'Xe2 SYCL' }
if ($LASTEXITCODE -ne 0 -or !$help -or $help[0] -notmatch $signature) {
    throw "Expected a staged $Target build in $Bin"
}
$cache = Join-Path $Bin 'CMakeCache.txt'
if ($Target -eq 'b70' -and (Test-Path -LiteralPath $cache) -and
    !(Select-String -LiteralPath $cache -Quiet -Pattern '^B70_AOT_TARGET:STRING=intel_gpu_bmg_g31$')) {
    throw 'Choose a G31 build for the B70 installer.'
}
New-Item -ItemType Directory -Path $out -Force | Out-Null
New-Item -ItemType Directory -Path $obj -Force | Out-Null
$helper = Join-Path $obj 'ArcaneSetupHelper.exe'
$setup = Join-Path $out "Arcane-Setup-x64-$Target-$Version.exe"
& $csc @compile "/out:$helper" "$PSScriptRoot\SetupHelper.cs"
if ($LASTEXITCODE) { throw 'Setup helper compilation failed' }
& $MakeNSIS /V2 @defines "/DHELPERFILE=$helper" "/DOUTPUT=$setup" "$PSScriptRoot\Arcane.nsi"
if ($LASTEXITCODE) { throw 'Installer compilation failed' }
Get-FileHash -LiteralPath $setup
