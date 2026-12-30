# Run in a fresh PowerShell process. Only the SMOKE build touches the test keys.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('b70','xe-lpg')][string]$Target,
    [Parameter(Mandatory)][string]$Bin,
    [Parameter(Mandatory)][string]$IntelLicense,
    [Parameter(Mandatory)][string]$Model,
    [ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version = '0.1.0'
)
$ErrorActionPreference = 'Stop'
$base = 'HKCU:\Software\ArcaneSetupSmoke'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").Path
$out = Join-Path $root 'build\installer-smoke'
$dest = Join-Path $out 'Arcane'
$setup = Join-Path $out "Arcane-Setup-x64-$Target-$Version.exe"
if ((Test-Path $base) -or (Test-Path -LiteralPath $dest)) { throw 'Check previous smoke test state first.' }
& "$PSScriptRoot\build.ps1" -Smoke -Version $Version -Target $Target -Bin $Bin -IntelLicense $IntelLicense

function Invoke-SetupTest([string]$File) {
    $p = Start-Process -FilePath $File -ArgumentList '/S' -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode) { throw "Setup failed with exit code $($p.ExitCode)" }
}
function Get-TestPathValue {
    (Get-Item "$base\Environment").GetValue('Path', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
}
function Assert-TestPath([string]$Expected, [string]$Kind, [string]$Step) {
    if ((Get-TestPathValue) -cne $Expected -or
        (Get-Item "$base\Environment").GetValueKind('Path').ToString() -cne $Kind) {
        throw "Unexpected PATH value or registry type during $Step"
    }
}
function Get-TestUpdateCommand {
    (Get-Item "$base\Run").GetValue('ArcaneEngineUpdateCheck')
}

New-Item -Path "$base\Environment" -Force | Out-Null
# The smoke install lives under $out. Give the helper an expandable alias for that folder.
$env:ARCANE_SMOKE_ROOT = $out
$aliasEntry = '%ARCANE_SMOKE_ROOT%\Arcane'
$plain = 'C:\first;;C:\last'
$lower = $dest.ToLowerInvariant()
$longPath = '%USERPROFILE%\bin;' + ('C:\example\path;' * 160) + 'C:\other'
if ($longPath.Length -le 2048) { throw 'Long PATH fixture is too short' }
$pathCases = @(
    @{ Name='normal'; Before=$plain; Expected=$plain; Kind='String' }
    @{ Name='pre-existing literal'; Before="$plain;$dest"; Preexisting=$true; Expected="$plain;$dest" }
    @{ Name='pre-existing alias'; Before="$plain;$aliasEntry"; Preexisting=$true; Expected="$plain;$aliasEntry" }
    @{ Name='alias appended'; Before=$plain; Edited="$plain;$dest;$aliasEntry"; Expected="$plain;$aliasEntry" }
    @{ Name='alias substituted'; Before=$plain; Edited="$plain;$aliasEntry"; Expected="$plain;$aliasEntry" }
    @{ Name='case changed'; Before=$plain; Edited="$plain;$lower"; Expected="$plain;$lower" }
    @{ Name='exact duplicates'; Before=$plain; Edited="$plain;$dest;$dest"; Expected="$plain;$dest;$dest" }
    @{ Name='long PATH'; Before=$longPath; Edited="$longPath;$dest;C:\new"; Expected="$longPath;C:\new" }
)
foreach ($action in 'preferences-off','uninstall') {
    foreach ($case in $pathCases) {
        $step = "$action / $($case.Name)"
        $kind = if ($case.Kind) { $case.Kind } else { 'ExpandString' }
        New-ItemProperty "$base\Environment" -Name Path -PropertyType $kind -Value $case.Before -Force | Out-Null
        Invoke-SetupTest $setup
        $installed = if ($case.Preexisting) { $case.Before } else { "$($case.Before);$dest" }
        Assert-TestPath $installed $kind "install / $step"
        $state = Get-ItemProperty "$base\App"
        if ($case.Preexisting) {
            if ($null -ne $state.PathOwned -or $null -ne $state.PathAddedEntry) { throw "Claimed $step" }
        } elseif ($state.PathOwned -ne 1 -or $state.PathAddedEntry -cne $dest) {
            throw "Missing PATH ownership for $step"
        }
        if ($action -eq 'preferences-off' -and $case.Name -eq 'normal') {
            if ((Get-TestUpdateCommand) -notlike "* check $Target $Version") { throw 'Missing default update check' }
            $metadata = 'arcane-build-provenance.json'
            if ((Test-Path -LiteralPath "$Bin\$metadata") -and
                (Get-FileHash -LiteralPath "$Bin\$metadata").Hash -ne (Get-FileHash -LiteralPath "$dest\$metadata").Hash) {
                throw 'Installed engine capabilities differ from the staged build'
            }
            python -B "$root\tests\check_windows_build.py" $dest $Model
            if ($LASTEXITCODE) { throw 'Installed engine check failed' }
            Invoke-SetupTest $setup
            Assert-TestPath $installed $kind 'upgrade'
        }
        if ($case.Edited) {
            New-ItemProperty "$base\Environment" -Name Path -PropertyType $kind -Value $case.Edited -Force | Out-Null
        }
        if ($action -eq 'preferences-off') {
            Set-ItemProperty "$base\App" -Name PathEnabled -Value 0
            Set-ItemProperty "$base\App" -Name UpdatesEnabled -Value 0
            Invoke-SetupTest $setup
            Assert-TestPath $case.Expected $kind $step
            $state = Get-ItemProperty "$base\App"
            if ($null -ne $state.PathOwned -or $null -ne $state.PathAddedEntry -or (Get-TestUpdateCommand)) {
                throw "Saved choices ignored for $step"
            }
        }
        Set-Content -LiteralPath "$dest\user-notes.txt" -Value 'Keep'
        Invoke-SetupTest "$dest\Uninstall.exe"
        Assert-TestPath $case.Expected $kind "uninstall / $step"
        if ((Test-Path "$base\App") -or (Test-Path "$dest\arcane.exe") -or
            !(Test-Path "$dest\user-notes.txt") -or (Get-TestUpdateCommand)) { throw "Uninstall failed for $step" }
        Remove-Item -LiteralPath "$dest\user-notes.txt"
        [IO.Directory]::Delete($dest)
    }
}
foreach ($key in 'Run','Environment','') {
    [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKey("Software\ArcaneSetupSmoke\$key".TrimEnd('\'))
}

# Exercise release selection offline. Only stable installers for the same GPU qualify.
$assembly = [Reflection.Assembly]::LoadFrom("$out\ArcaneSetupHelper.exe")
$latest = $assembly.GetType('SetupHelper').GetMethod('Latest', [Reflection.BindingFlags]'NonPublic, Static')
$feed = @'
[
 {"draft":true,"assets":[{"name":"Arcane-Setup-x64-xe-lpg-9.0.0.exe"}]},
 {"prerelease":true,"assets":[{"name":"Arcane-Setup-x64-xe-lpg-7.0.0.exe"}]},
 {"assets":[{"name":"Arcane-Setup-x64-b70-8.0.0.exe"},{"name":"Arcane-Setup-x64-xe-lpg-0.12.0.exe"},
            {"name":"Arcane-Setup-x64-xe-lpg-0.9.0.exe"},{"name":"arcane-v6.0.0-ubuntu.tar.gz"}]}
]
'@
foreach ($case in @(@('xe-lpg','0.1.0','0.12.0'), @('b70','0.4.0','8.0.0'), @('xe-lpg','1.0.0','1.0.0'))) {
    $found = $latest.Invoke($null, @($feed, $case[0], [version]$case[1]))
    if ($found.ToString() -ne $case[2]) { throw "Unexpected release $found" }
}
Write-Host 'Installer, upgrade, uninstall and update selection passed.'
