# Run in a fresh PowerShell process. Only the SMOKE build touches the test keys.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('b70','xe-lpg')][string]$Target,
    [Parameter(Mandatory)][string]$Bin,
    [Parameter(Mandatory)][string]$IntelLicense,
    [Parameter(Mandatory)][string]$Model
)
$ErrorActionPreference = 'Stop'
$base = 'HKCU:\Software\ArcaneSetupSmoke'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").Path
$out = Join-Path $root 'build\installer-smoke'
$dest = Join-Path $out 'Arcane'
$setup = Join-Path $out "Arcane-Setup-x64-$Target-0.1.0.exe"
if ((Test-Path $base) -or (Test-Path -LiteralPath $dest)) { throw 'Check previous smoke test state first.' }
& "$PSScriptRoot\build.ps1" -Smoke -Version 0.1.0 -Target $Target -Bin $Bin -IntelLicense $IntelLicense

function Invoke-SetupTest([string]$File) {
    $p = Start-Process -FilePath $File -ArgumentList '/S' -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode) { throw "Setup failed with exit code $($p.ExitCode)" }
}
function Get-TestPathValue {
    (Get-Item "$base\Environment").GetValue('Path', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
}
function Get-TestUpdateCommand {
    (Get-Item "$base\Run").GetValue('ArcaneEngineUpdateCheck')
}

$original = '%USERPROFILE%\bin;' + ('C:\example\path;' * 110) + 'C:\other'
New-Item -Path "$base\Environment" -Force | Out-Null
New-ItemProperty -Path "$base\Environment" -Name Path -PropertyType ExpandString -Value $original | Out-Null
Invoke-SetupTest $setup
if ((Get-TestPathValue) -cne "$original;$dest") { throw 'PATH was truncated or expanded' }
if ((Get-TestUpdateCommand) -notlike "* check $Target 0.1.0") { throw 'Missing default update check' }
python -B "$root\tests\check_windows_build.py" $dest $Model
if ($LASTEXITCODE) { throw 'Installed engine check failed' }
Invoke-SetupTest $setup
if ((Get-TestPathValue) -cne "$original;$dest") { throw 'Duplicate PATH entry' }

# Simulate saved choices on an upgrade. Preserve unrelated files on uninstall.
Set-ItemProperty "$base\App" -Name PathEnabled -Value 0
Set-ItemProperty "$base\App" -Name UpdatesEnabled -Value 0
Invoke-SetupTest $setup
if ((Get-TestPathValue) -cne $original -or (Get-TestUpdateCommand)) { throw 'Saved choices ignored' }
Set-Content -LiteralPath "$dest\user-notes.txt" -Value 'Keep'
Invoke-SetupTest "$dest\Uninstall.exe"
if ((Test-Path "$base\App") -or (Test-Path "$dest\arcane.exe") -or
    !(Test-Path "$dest\user-notes.txt")) { throw 'Uninstall failed' }
Remove-Item -LiteralPath "$dest\user-notes.txt"
[IO.Directory]::Delete($dest)

Set-ItemProperty "$base\Environment" -Name Path -Value "$original;$dest"
Invoke-SetupTest $setup
Invoke-SetupTest "$dest\Uninstall.exe"
if ((Get-TestPathValue) -cne "$original;$dest" -or (Get-TestUpdateCommand)) { throw 'Preexisting PATH changed' }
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
