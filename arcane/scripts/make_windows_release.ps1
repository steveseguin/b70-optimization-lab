# make_windows_release.ps1 — Package a self-contained zero-oneAPI Windows 11 Arcane release ZIP.
# Mirrors arcane/scripts/make-release.sh with 100% serve/*.py parity and supports both
# Intel oneAPI <=2026.2 (split UR Level Zero adapters) and oneAPI 2026.3.0+ (ur_loader_shared.dll).
[CmdletBinding()]
param(
    [string]$BuildDir,
    [string]$OutDir,
    [string]$Version = 'v2.12-universal',
    [string]$Brand = 'arcane',
    [ValidateSet('', 'bmg_g31', 'bmg_g21', 'spir64', 'xe_lpg')]
    [string]$GpuTarget = '',
    [string]$EmbedPythonZip = '',
    [string]$EmbedPythonSha256 = '',
    [string]$EmbedPillowWheel = '',
    [switch]$SkipPillow,
    [switch]$VerifyBarePath
)
$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$engRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $engRoot '..')).Path

if (!$BuildDir) {
    $BuildDir = Join-Path $engRoot 'build\windows-intel_gpu_bmg_g31'
}
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).Path

if (!$OutDir) {
    $OutDir = Join-Path $engRoot 'build\releases'
}

if ([string]::IsNullOrWhiteSpace($Version) -or $Version -notmatch '^[A-Za-z0-9._-]+$') {
    throw "Invalid -Version value '$Version'"
}
if ($Version -notmatch '^v') { $Version = "v$Version" }
if ([string]::IsNullOrWhiteSpace($Brand) -or $Brand -notmatch '^[A-Za-z0-9._-]+$') {
    throw "Invalid -Brand value '$Brand'"
}

# Resolve target from arcane-build-provenance.json when omitted.
$provPath = Join-Path $BuildDir 'arcane-build-provenance.json'
$provObj = $null
if (Test-Path -LiteralPath $provPath) {
    $provObj = Get-Content -Raw -LiteralPath $provPath | ConvertFrom-Json
}
if (!$GpuTarget) {
    if ($provObj -and $provObj.xe_lpg) {
        $GpuTarget = 'xe_lpg'
    } elseif ($provObj -and $provObj.aot_target) {
        switch ($provObj.aot_target) {
            'intel_gpu_bmg_g31' { $GpuTarget = 'bmg_g31' }
            'intel_gpu_bmg_g21' { $GpuTarget = 'bmg_g21' }
            'spir64'            { $GpuTarget = 'spir64' }
            default             { $GpuTarget = 'bmg_g31' }
        }
    } else {
        $GpuTarget = 'bmg_g31'
    }
}

$targetInfo = @{
    'bmg_g31' = @{ sycl = 'intel_gpu_bmg_g31'; label = 'Intel Arc Pro B70 (BMG-G31)' }
    'bmg_g21' = @{ sycl = 'intel_gpu_bmg_g21'; label = 'Intel Arc BMG-G21 (Arc Pro B60/B50, Arc B580/B570)' }
    'spir64'  = @{ sycl = 'spir64';            label = 'Intel Xe portable SPIR64' }
    'xe_lpg'  = @{ sycl = 'spir64';            label = 'Intel Xe-LPG SIMD (experimental)' }
}[$GpuTarget]
$syclTarget = $targetInfo.sycl
$gpuLabel = $targetInfo.label

function Assert-NonEmptyFile([string]$Path, [string]$Label) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing required $Label`: $Path"
    }
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -le 0) {
        throw "Required $Label is empty (0 bytes): $Path"
    }
    return $item
}

function Get-Sha256Hex([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

if ($EmbedPythonSha256 -and !$EmbedPythonZip) {
    throw '-EmbedPythonSha256 requires -EmbedPythonZip'
}
if ($EmbedPillowWheel -and !$EmbedPythonZip) {
    throw '-EmbedPillowWheel requires -EmbedPythonZip'
}
if ($EmbedPillowWheel -and $SkipPillow) {
    throw '-EmbedPillowWheel cannot be combined with -SkipPillow'
}
$embedZipItem = $null
$embedZipSha = ''
$pillowWheelItem = $null
$pillowWheelSha = ''
$pillowDownloadDir = $null
if ($EmbedPythonZip) {
    $embedZipFull = (Resolve-Path -LiteralPath $EmbedPythonZip).Path
    $embedZipItem = Assert-NonEmptyFile $embedZipFull 'embeddable Python ZIP (-EmbedPythonZip)'
    $embedZipSha = Get-Sha256Hex $embedZipItem.FullName
    if ($EmbedPythonSha256) {
        $expectedEmbedSha = $EmbedPythonSha256.Trim().ToLowerInvariant()
        if ($expectedEmbedSha -notmatch '^[0-9a-f]{64}$') {
            throw "Invalid -EmbedPythonSha256 value '$EmbedPythonSha256' (expected 64 hex chars)"
        }
        if ($embedZipSha -ne $expectedEmbedSha) {
            throw "Embeddable Python ZIP SHA-256 mismatch for $($embedZipItem.Name): expected $expectedEmbedSha, got $embedZipSha"
        }
    }
    if (!$SkipPillow) {
        if ($EmbedPillowWheel) {
            $pillowWheelFull = (Resolve-Path -LiteralPath $EmbedPillowWheel).Path
            $pillowWheelItem = Assert-NonEmptyFile $pillowWheelFull 'Pillow wheel (-EmbedPillowWheel)'
            if ($pillowWheelItem.Extension -ine '.whl') {
                throw "Expected a .whl file for -EmbedPillowWheel, got: $($pillowWheelItem.Name)"
            }
        } else {
            # Check sibling directory of -EmbedPythonZip first, then $env:TEMP for cached cp312 win_amd64 wheel.
            $searchDirs = @((Split-Path -Parent $embedZipItem.FullName))
            if ($env:TEMP -and ($searchDirs -notcontains $env:TEMP)) {
                $searchDirs += $env:TEMP
            }
            foreach ($sdir in $searchDirs) {
                if ($sdir -and (Test-Path -LiteralPath $sdir -PathType Container)) {
                    $foundWhl = Get-ChildItem -LiteralPath $sdir -File -Filter 'pillow-*-cp312-cp312-win_amd64.whl' -ErrorAction SilentlyContinue |
                        Sort-Object Name -Descending | Select-Object -First 1
                    if ($foundWhl -and $foundWhl.Length -gt 0) {
                        $pillowWheelItem = $foundWhl
                        break
                    }
                }
            }
            if (!$pillowWheelItem) {
                $pillowDownloadDir = Join-Path $env:TEMP ("arcane-pillow-dl-" + [Guid]::NewGuid().ToString('N'))
                New-Item -ItemType Directory -Path $pillowDownloadDir -Force | Out-Null
                $dlOk = $false
                foreach ($pySpec in @(@('python', @()), @('py', @('-3')))) {
                    $cmdObj = Get-Command $pySpec[0] -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
                    if (!$cmdObj) { continue }
                    $pipArgs = @($pySpec[1]) + @('-m', 'pip', 'download', '--only-binary=:all:', '--platform', 'win_amd64', '--python-version', '312', '--no-deps', '--dest', $pillowDownloadDir, 'pillow')
                    & $cmdObj.Source @pipArgs | Out-Host
                    if ($LASTEXITCODE -eq 0) {
                        $dlOk = $true
                        break
                    }
                }
                if ($dlOk) {
                    $pillowWheelItem = Get-ChildItem -LiteralPath $pillowDownloadDir -File -Filter 'pillow-*-cp312-cp312-win_amd64.whl' |
                        Sort-Object Name -Descending | Select-Object -First 1
                }
                if (!$pillowWheelItem -or $pillowWheelItem.Length -le 0) {
                    throw "Failed to resolve cp312 win_amd64 Pillow wheel for embedded Python. Pass -EmbedPillowWheel <path.whl> or -SkipPillow."
                }
            }
        }
        $pillowWheelSha = Get-Sha256Hex $pillowWheelItem.FullName
    }
}

# 1. Validate Windows binaries.
$arcaneExe = Assert-NonEmptyFile (Join-Path $BuildDir 'arcane.exe') 'engine binary (arcane.exe)'
$tokExe = Assert-NonEmptyFile (Join-Path $BuildDir 'arcane_tokenizer.exe') 'native tokenizer (arcane_tokenizer.exe)'

# 2. Validate Intel SYCL + UR runtime DLLs (supports both oneAPI <=2026.2 and 2026.3.0+; fails closed on mixed/missing/0-byte).
$syclDlls = @(Get-ChildItem -LiteralPath $BuildDir -File -Filter 'sycl*.dll' |
    Where-Object { $_.Name -match '^sycl[0-9]+\.dll$' })
if ($syclDlls.Count -ne 1) {
    throw "Expected exactly one release sycl[0-9]+.dll in $BuildDir (found $($syclDlls.Count))"
}
$syclDll = Assert-NonEmptyFile $syclDlls[0].FullName "SYCL runtime ($($syclDlls[0].Name))"

$coreDllNames = @('libmmd.dll', 'ur_win_proxy_loader.dll', 'umf.dll', 'libhwloc-15.dll')
$dllItems = @($syclDll)
foreach ($name in $coreDllNames) {
    $dllItems += Assert-NonEmptyFile (Join-Path $BuildDir $name) "Intel runtime DLL ($name)"
}

$urSharedPath = Join-Path $BuildDir 'ur_loader_shared.dll'
$urL0Path = Join-Path $BuildDir 'ur_adapter_level_zero.dll'
$urL0V2Path = Join-Path $BuildDir 'ur_adapter_level_zero_v2.dll'
$hasUrShared = Test-Path -LiteralPath $urSharedPath -PathType Leaf
$hasUrL0 = Test-Path -LiteralPath $urL0Path -PathType Leaf
$hasUrL0V2 = Test-Path -LiteralPath $urL0V2Path -PathType Leaf

if ($hasUrShared) {
    if ($hasUrL0 -or $hasUrL0V2) {
        throw "Refusing to package mixed UR runtime layouts in ${BuildDir}: ur_loader_shared.dll coexists with stale ur_adapter_level_zero*.dll. Re-run build_windows.ps1 -StageRuntime."
    }
    $dllItems += Assert-NonEmptyFile $urSharedPath 'oneAPI 2026.3+ UR loader (ur_loader_shared.dll)'
    $oneApiMode = 'oneapi-2026.3+'
} elseif ($hasUrL0 -and $hasUrL0V2) {
    $dllItems += Assert-NonEmptyFile $urL0Path 'oneAPI <=2026.2 UR Level Zero adapter (ur_adapter_level_zero.dll)'
    $dllItems += Assert-NonEmptyFile $urL0V2Path 'oneAPI <=2026.2 UR Level Zero v2 adapter (ur_adapter_level_zero_v2.dll)'
    $oneApiMode = 'oneapi-2026.0-2026.2'
} else {
    throw "Missing Intel UR runtime DLLs in ${BuildDir}: require ur_loader_shared.dll (oneAPI 2026.3+) OR both ur_adapter_level_zero.dll and ur_adapter_level_zero_v2.dll (oneAPI <=2026.2)."
}

# 3. Validate all 10 serve/*.py runtime modules (100% parity with Linux make-release.sh + Connect Apps exporters).
$serveDir = Join-Path $engRoot 'serve'
$serveModules = @(
    @{ key = 'entrypoint';         file = 'universal_server.py' }
    @{ key = 'audio_helper';       file = 'audio_helper_server.py' }
    @{ key = 'tts_helper';         file = 'tts_helper_server.py' }
    @{ key = 'host_ram';           file = 'host_ram.py' }
    @{ key = 'residency';          file = 'residency.py' }
    @{ key = 'ws_stdlib';          file = 'ws_stdlib.py' }
    @{ key = 'realtime_bridge';    file = 'realtime_bridge.py' }
    @{ key = 'vision_shm_ring';    file = 'vision_shm_ring.py' }
    @{ key = 'omni_vision_policy'; file = 'omni_vision_policy.py' }
    @{ key = 'connect_exporters';  file = 'connect_exporters.py' }
)
$serveFiles = @{}
foreach ($m in $serveModules) {
    $serveFiles[$m.key] = Assert-NonEmptyFile (Join-Path $serveDir $m.file) "serve module ($($m.file))"
}

# Optional serve/examples files matching make-release.sh.
$exampleFiles = @()
foreach ($ex in @('tts_browser_demo.html', 'arcane-studio.example.json', 'arcane-studio.phase3.example.json')) {
    $exPath = Join-Path $serveDir "examples\$ex"
    if (Test-Path -LiteralPath $exPath -PathType Leaf) {
        $exampleFiles += @{ rel = "serve/examples/$ex"; item = (Get-Item -LiteralPath $exPath) }
    }
}

$gitCommit = 'unknown'
try {
    $head = (& git -C $repoRoot rev-parse --verify HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $head) { $gitCommit = $head.Trim() }
} catch {}

$tag = "$Brand-$Version"
$pkg = "$Brand-$Version-$GpuTarget-win64-x86_64"
$outFull = (New-Item -ItemType Directory -Path $OutDir -Force).FullName
$zipPath = Join-Path $outFull "$pkg.zip"

# Prepare text files in memory (README.md, INTEL-RUNTIME-NOTICE.txt) so zero huge uncompressed staging copy is written to C:.
$noticeText = @"
Redistributable Intel oneAPI DPC++/C++ Compiler & Unified Runtime libraries distributed under
the Intel Simplified Software License (Version October 2022) for zero-oneAPI Windows x64 execution on $gpuLabel (target $GpuTarget, runtime layout $oneApiMode).
"@ -replace "`r`n", "`n"

$pythonModeNote = if ($embedZipItem -and $pillowWheelItem) {
    "Bundled Windows embeddable Python (``python\python.exe``) with Pillow (``python\Lib\site-packages``) for HTTP PNG/JPEG decode, unified ``cli/b70``, ``b70-cli.cmd``, ``tools/contrib_kit.ps1``, and ``tools/gguf_security_preflight.py``; no system Python required."
} elseif ($embedZipItem) {
    "Bundled Windows embeddable Python (``python\python.exe``) with unified ``cli/b70``, ``b70-cli.cmd``, ``tools/contrib_kit.ps1``, and ``tools/gguf_security_preflight.py``; no system Python required."
} else {
    "Uses system Python 3.10+ on ``PATH`` (or re-package with ``-EmbedPythonZip`` for zero-Python execution). ``bin\arcane.exe`` CLI works without Python."
}

$readmeText = @"
# Arcane $Version — Portable Windows x64 Runtime ($gpuLabel)

Self-contained zero-oneAPI Windows 11 x64 bundle ($oneApiMode).

## Quick Start (Zero oneAPI Required)

1. Extract this ZIP anywhere (e.g. ``C:\Arcane\$pkg``).
2. Verify startup with a bare Windows PATH:
   ``````powershell
   .\bin\arcane.exe --help
   ``````
3. Launch the OpenAI / Anthropic / Codex Responses / Realtime Omni HTTP server and offline ``/ui``:
   ``````powershell
   .\arcane-serve.cmd --model C:\path\to\model.gguf --port 8001
   ``````
   (Direct Python equivalent: ``python -I -B .\serve\universal_server.py --engine-bin .\bin\arcane.exe --model C:\path\to\model.gguf --port 8001``)

- **Python runtime:** $pythonModeNote
- **Precision contract:** ``--kv f16 --mode lossless`` is the default. ``--mode balanced`` and ``--mode speed`` are opt-in.
- **Included serve modules (10/10 Linux v2.12 parity):** ``universal_server.py``, ``audio_helper_server.py``, ``tts_helper_server.py``, ``host_ram.py``, ``residency.py``, ``ws_stdlib.py``, ``realtime_bridge.py``, ``vision_shm_ring.py``, ``omni_vision_policy.py``, ``connect_exporters.py``.
- **Integrity:** verify ``SHA256SUMS.txt`` and ``manifest.json``.
"@ -replace "`r`n", "`n"

$arcaneServeCmdText = (@'
@echo off
setlocal EnableExtensions

set "ARCANE_ROOT=%~dp0"
set "ARCANE_SERVE=%ARCANE_ROOT%serve\universal_server.py"
if not exist "%ARCANE_SERVE%" (
  >&2 echo [arcane-serve] ERROR: Missing server entrypoint: "%ARCANE_SERVE%"
  exit /b 2
)

set "ARCANE_ENGINE=%ARCANE_ROOT%bin\arcane.exe"
if not exist "%ARCANE_ENGINE%" if exist "%ARCANE_ROOT%arcane.exe" set "ARCANE_ENGINE=%ARCANE_ROOT%arcane.exe"

if exist "%ARCANE_ROOT%python\python.exe" goto :use_bundled

where python >nul 2>nul
if errorlevel 1 goto :check_py
call python -I -B -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 goto :use_python

:check_py
where py >nul 2>nul
if errorlevel 1 goto :no_python
call py -3 -I -B -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 goto :use_py

:no_python
>&2 echo [arcane-serve] No Python 3.10+ interpreter found.
>&2 echo   arcane.exe CLI works without Python: "%ARCANE_ENGINE%" --help
>&2 echo   For HTTP /ui ^& /v1/models, install Python 3.10+ or use the embeddable-Python ZIP.
exit /b 2

:use_bundled
"%ARCANE_ROOT%python\python.exe" -I -B "%ARCANE_SERVE%" --engine-bin "%ARCANE_ENGINE%" %*
exit /b %ERRORLEVEL%

:use_python
python -I -B "%ARCANE_SERVE%" --engine-bin "%ARCANE_ENGINE%" %*
exit /b %ERRORLEVEL%

:use_py
py -3 -I -B "%ARCANE_SERVE%" --engine-bin "%ARCANE_ENGINE%" %*
exit /b %ERRORLEVEL%
'@ -replace "`r?`n", "`r`n") + "`r`n"

$b70CliCmdText = (@'
@echo off
setlocal EnableExtensions

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "B70_CLI_NAME=b70-cli.cmd"

set "ARCANE_ROOT=%~dp0"
set "B70_CLI_ENTRY=%ARCANE_ROOT%cli\b70"
if not exist "%B70_CLI_ENTRY%" (
  >&2 echo [b70-cli] ERROR: Missing CLI entrypoint: "%B70_CLI_ENTRY%"
  exit /b 2
)

if exist "%ARCANE_ROOT%python\python.exe" goto :use_bundled

where python >nul 2>nul
if errorlevel 1 goto :check_py
call python -I -B -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 goto :use_python

:check_py
where py >nul 2>nul
if errorlevel 1 goto :no_python
call py -3 -I -B -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 goto :use_py

:no_python
>&2 echo [b70-cli] No Python 3.10+ interpreter found.
>&2 echo   Install Python 3.10+ or use the unified embeddable-Python ZIP.
exit /b 2

:use_bundled
"%ARCANE_ROOT%python\python.exe" -I -B "%B70_CLI_ENTRY%" %*
exit /b %ERRORLEVEL%

:use_python
python -I -B "%B70_CLI_ENTRY%" %*
exit /b %ERRORLEVEL%

:use_py
py -3 -I -B "%B70_CLI_ENTRY%" %*
exit /b %ERRORLEVEL%
'@ -replace "`r?`n", "`r`n") + "`r`n"

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$sha256Alg = [System.Security.Cryptography.SHA256]::Create()

function Get-BytesSha256([byte[]]$Bytes) {
    $hash = $sha256Alg.ComputeHash($Bytes)
    return ([BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
}

# Build file entry list (relPath -> source file or raw bytes) + compute hashes once.
$entries = New-Object 'System.Collections.Generic.List[object]'
$entryByRel = @{}

function Add-FileEntry([string]$Rel, [System.IO.FileInfo]$Item) {
    $sha = Get-Sha256Hex $Item.FullName
    $rec = [ordered]@{
        rel    = $Rel
        source = $Item.FullName
        bytes  = [int64]$Item.Length
        sha256 = $sha
    }
    $entries.Add($rec) | Out-Null
    $entryByRel[$Rel] = $rec
}

function Add-BytesEntry([string]$Rel, [byte[]]$Raw) {
    $sha = Get-BytesSha256 $Raw
    $rec = [ordered]@{
        rel    = $Rel
        raw    = $Raw
        bytes  = [int64]$Raw.Length
        sha256 = $sha
    }
    $entries.Add($rec) | Out-Null
    $entryByRel[$Rel] = $rec
}

$embedStageDir = $null
try {
Add-FileEntry 'bin/arcane.exe' $arcaneExe
Add-FileEntry 'bin/arcane_tokenizer.exe' $tokExe
foreach ($dll in ($dllItems | Sort-Object Name)) {
    Add-FileEntry ("bin/" + $dll.Name) $dll
}
if (Test-Path -LiteralPath $provPath -PathType Leaf) {
    Add-FileEntry 'bin/arcane-build-provenance.json' (Get-Item -LiteralPath $provPath)
}
Add-BytesEntry 'bin/INTEL-RUNTIME-NOTICE.txt' ($utf8NoBom.GetBytes($noticeText))

foreach ($m in $serveModules) {
    Add-FileEntry ("serve/" + $m.file) $serveFiles[$m.key]
}
foreach ($ex in $exampleFiles) {
    Add-FileEntry $ex.rel $ex.item
}
Add-BytesEntry 'arcane-serve.cmd' ($utf8NoBom.GetBytes($arcaneServeCmdText))
Add-BytesEntry 'README.md' ($utf8NoBom.GetBytes($readmeText))

# Optional bundled Windows embeddable Python under python/ plus unified CLI & tools.
$pythonBundled = $false
$pythonRuntimeMeta = $null
$cliBundleMeta = $null
$toolsBundleMeta = $null
$embedFileCount = 0
[int64]$embedTotalBytes = 0
if ($embedZipItem) {
    $embedStageDir = Join-Path $env:TEMP ("arcane-embed-py-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $embedStageDir -Force | Out-Null
    $embedStageRoot = [System.IO.Path]::GetFullPath($embedStageDir)
    if (!$embedStageRoot.EndsWith('\')) { $embedStageRoot += '\' }

    $seenEmbedRels = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $embedArchive = [System.IO.Compression.ZipFile]::OpenRead($embedZipItem.FullName)
    try {
        foreach ($ze in $embedArchive.Entries) {
            $rawName = $ze.FullName -replace '\\', '/'
            if ([string]::IsNullOrEmpty($rawName) -or $rawName.EndsWith('/')) { continue }
            if ($rawName.StartsWith('/') -or $rawName -match '^[A-Za-z]:') {
                throw "Unsafe absolute path in -EmbedPythonZip: $($ze.FullName)"
            }
            $segments = $rawName.Split('/')
            if ($segments -contains '..' -or $segments -contains '.' -or $segments -contains '') {
                throw "Unsafe path segment in -EmbedPythonZip: $($ze.FullName)"
            }
            if (!$seenEmbedRels.Add($rawName)) {
                throw "Duplicate entry in -EmbedPythonZip: $rawName"
            }
            $destPath = [System.IO.Path]::GetFullPath((Join-Path $embedStageRoot ($rawName -replace '/', '\')))
            if (!$destPath.StartsWith($embedStageRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Path traversal detected in -EmbedPythonZip: $($ze.FullName)"
            }
            $destParent = Split-Path -Parent $destPath
            if ($destParent -and !(Test-Path -LiteralPath $destParent)) {
                New-Item -ItemType Directory -Path $destParent -Force | Out-Null
            }
            $inStream = $ze.Open()
            try {
                $outStream = [System.IO.File]::Open($destPath, [System.IO.FileMode]::CreateNew)
                try { $inStream.CopyTo($outStream) }
                finally { $outStream.Dispose() }
            } finally {
                $inStream.Dispose()
            }
            # Patch top-level python3*._pth so isolated zero-Python runtime resolves ../serve, ../cli, ../tools (and Lib/site-packages when Pillow is bundled).
            if ($rawName -match '^python[0-9]*\._pth$') {
                $pthText = [System.IO.File]::ReadAllText($destPath, $utf8NoBom)
                $pthLines = New-Object 'System.Collections.Generic.List[string]'
                foreach ($ln in ($pthText -split "`r?`n")) {
                    $pthLines.Add($ln) | Out-Null
                }
                while ($pthLines.Count -gt 0 -and $pthLines[$pthLines.Count - 1] -eq '') {
                    $pthLines.RemoveAt($pthLines.Count - 1)
                }
                $pthAdditions = @('../serve', '../cli', '../tools')
                if ($pillowWheelItem) {
                    $pthAdditions += 'Lib/site-packages'
                }
                foreach ($relAdd in $pthAdditions) {
                    $normAdd = $relAdd -replace '\\', '/'
                    $already = $false
                    foreach ($existing in $pthLines) {
                        if (($existing.Trim() -replace '\\', '/') -ieq $normAdd) {
                            $already = $true
                            break
                        }
                    }
                    if (!$already) {
                        $pthLines.Add($relAdd) | Out-Null
                    }
                }
                $newPthText = ($pthLines -join "`r`n") + "`r`n"
                [System.IO.File]::WriteAllText($destPath, $newPthText, $utf8NoBom)
            }
            $item = Get-Item -LiteralPath $destPath
            Add-FileEntry ("python/" + $rawName) $item
            $embedFileCount++
            $embedTotalBytes += [int64]$item.Length
        }
    } finally {
        $embedArchive.Dispose()
    }

    if (!$entryByRel.ContainsKey('python/python.exe') -or $entryByRel['python/python.exe'].bytes -le 0) {
        throw "Extracted -EmbedPythonZip is missing non-empty top-level python.exe: $($embedZipItem.FullName)"
    }

    # Optional Pillow wheel extraction into python/Lib/site-packages/ for HTTP PNG/JPEG decode.
    $pillowMeta = $null
    if ($pillowWheelItem) {
        $sitePackagesRoot = [System.IO.Path]::GetFullPath((Join-Path $embedStageRoot 'Lib\site-packages'))
        if (!$sitePackagesRoot.EndsWith('\')) { $sitePackagesRoot += '\' }
        New-Item -ItemType Directory -Path $sitePackagesRoot -Force | Out-Null
        $seenWheelRels = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
        $pillowFileCount = 0
        [int64]$pillowTotalBytes = 0
        $wheelArchive = [System.IO.Compression.ZipFile]::OpenRead($pillowWheelItem.FullName)
        try {
            foreach ($ze in $wheelArchive.Entries) {
                $rawName = $ze.FullName -replace '\\', '/'
                if ([string]::IsNullOrEmpty($rawName) -or $rawName.EndsWith('/')) { continue }
                if ($rawName.StartsWith('/') -or $rawName -match '^[A-Za-z]:') {
                    throw "Unsafe absolute path in Pillow wheel: $($ze.FullName)"
                }
                $segments = $rawName.Split('/')
                if ($segments -contains '..' -or $segments -contains '.' -or $segments -contains '') {
                    throw "Unsafe path segment in Pillow wheel: $($ze.FullName)"
                }
                if (!$seenWheelRels.Add($rawName)) {
                    throw "Duplicate entry in Pillow wheel: $rawName"
                }
                $destPath = [System.IO.Path]::GetFullPath((Join-Path $sitePackagesRoot ($rawName -replace '/', '\')))
                if (!$destPath.StartsWith($sitePackagesRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "Path traversal detected in Pillow wheel: $($ze.FullName)"
                }
                $destParent = Split-Path -Parent $destPath
                if ($destParent -and !(Test-Path -LiteralPath $destParent)) {
                    New-Item -ItemType Directory -Path $destParent -Force | Out-Null
                }
                $inStream = $ze.Open()
                try {
                    $outStream = [System.IO.File]::Open($destPath, [System.IO.FileMode]::CreateNew)
                    try { $inStream.CopyTo($outStream) }
                    finally { $outStream.Dispose() }
                } finally {
                    $inStream.Dispose()
                }
                $item = Get-Item -LiteralPath $destPath
                $entryRel = "python/Lib/site-packages/" + $rawName
                if ($entryByRel.ContainsKey($entryRel)) {
                    throw "Pillow wheel entry collides with embedded Python file: $entryRel"
                }
                Add-FileEntry $entryRel $item
                $embedFileCount++
                $embedTotalBytes += [int64]$item.Length
                $pillowFileCount++
                $pillowTotalBytes += [int64]$item.Length
            }
        } finally {
            $wheelArchive.Dispose()
        }
        $pillowMeta = [ordered]@{
            source_wheel  = $pillowWheelItem.Name
            source_bytes  = [int64]$pillowWheelItem.Length
            source_sha256 = $pillowWheelSha
            site_packages = 'python/Lib/site-packages'
            files         = $pillowFileCount
            total_bytes   = $pillowTotalBytes
        }
    }

    # Bundle unified CLI (cli/b70, cli/b70_cli/*.py, b70-cli.cmd) and zero-dep tools inside the single portable ZIP.
    $cliEntry = Assert-NonEmptyFile (Join-Path $repoRoot 'cli\b70') 'CLI entrypoint (cli/b70)'
    Add-FileEntry 'cli/b70' $cliEntry
    $cliPkgDir = Join-Path $repoRoot 'cli\b70_cli'
    $cliPyItems = @(Get-ChildItem -LiteralPath $cliPkgDir -File -Filter '*.py' | Sort-Object Name)
    if ($cliPyItems.Count -eq 0) {
        throw "No Python modules found in $cliPkgDir"
    }
    $cliRels = @('cli/b70')
    foreach ($ci in $cliPyItems) {
        $checkedCi = Assert-NonEmptyFile $ci.FullName "CLI module (cli/b70_cli/$($ci.Name))"
        $ciRel = "cli/b70_cli/$($checkedCi.Name)"
        Add-FileEntry $ciRel $checkedCi
        $cliRels += $ciRel
    }
    Add-BytesEntry 'b70-cli.cmd' ($utf8NoBom.GetBytes($b70CliCmdText))

    $toolFiles = @(
        @{ rel = 'tools/contrib_kit.ps1';            src = (Join-Path $repoRoot 'tools\contrib_kit.ps1');            label = 'contributor kit (tools/contrib_kit.ps1)' }
        @{ rel = 'tools/gguf_security_preflight.py'; src = (Join-Path $repoRoot 'tools\gguf_security_preflight.py'); label = 'GGUF security preflight (tools/gguf_security_preflight.py)' }
    )
    $toolRels = @()
    foreach ($tf in $toolFiles) {
        $ti = Assert-NonEmptyFile $tf.src $tf.label
        Add-FileEntry $tf.rel $ti
        $toolRels += $tf.rel
    }

    $pythonBundled = $true
    $pythonRuntimeMeta = [ordered]@{
        path          = 'python/python.exe'
        source_zip    = $embedZipItem.Name
        source_bytes  = [int64]$embedZipItem.Length
        source_sha256 = $embedZipSha
        files         = $embedFileCount
        total_bytes   = $embedTotalBytes
    }
    if ($pillowMeta) {
        $pythonRuntimeMeta['pillow'] = $pillowMeta
    }
    $cliBundleMeta = [ordered]@{
        entrypoint = 'cli/b70'
        launcher   = 'b70-cli.cmd'
        modules    = $cliPyItems.Count
        files      = $cliRels
    }
    $toolsBundleMeta = [ordered]@{
        files = $toolRels
    }
}

function Make-Finfo([string]$Rel) {
    $e = $entryByRel[$Rel]
    return [ordered]@{
        path   = $e.rel
        bytes  = $e.bytes
        sha256 = $e.sha256
    }
}

$dllMap = [ordered]@{}
foreach ($dll in ($dllItems | Sort-Object Name)) {
    $dllMap[$dll.Name] = Make-Finfo ("bin/" + $dll.Name)
}
$serverMap = [ordered]@{}
foreach ($m in $serveModules) {
    $serverMap[$m.key] = Make-Finfo ("serve/" + $m.file)
}

$manifestObj = [ordered]@{
    format               = 'b70-runtime-release-v1'
    engine               = $Brand
    brand                = 'Arcane'
    former_name          = 'b70_engine'
    version              = $Version
    release              = $tag
    tag                  = $tag
    git_commit           = $gitCommit
    gpu_target           = $syclTarget
    gpu_target_name      = $GpuTarget
    gpu_label            = $gpuLabel
    os                   = 'windows-x64'
    arch                 = 'x86_64'
    oneapi_runtime_mode  = $oneApiMode
    sycl_runtime         = "bundled ($oneApiMode; zero Intel oneAPI install required)"
    sycl_bundled         = $true
    native_tokenizer     = $true
    studio_residency     = $true
    realtime_bridge      = $true
    vision_shm_ring      = $true
    omni_vision_policy   = $true
    python_bundled       = $pythonBundled
    python_deps          = if ($pythonBundled -and $pillowWheelItem) { 'bundled Windows embeddable Python 3 (stdlib + Pillow for HTTP PNG/JPEG decode; zero system Python required)' } elseif ($pythonBundled) { 'bundled Windows embeddable Python 3 (stdlib only; zero system Python required)' } else { 'none (Python 3 stdlib only)' }
    binaries             = [ordered]@{
        engine           = Make-Finfo 'bin/arcane.exe'
        arcane           = Make-Finfo 'bin/arcane.exe'
        native_tokenizer = Make-Finfo 'bin/arcane_tokenizer.exe'
    }
    runtime_dlls         = $dllMap
    server               = $serverMap
    launcher             = Make-Finfo 'arcane-serve.cmd'
    bundle_readme        = Make-Finfo 'README.md'
}
if ($pythonRuntimeMeta) {
    $manifestObj['python_runtime'] = $pythonRuntimeMeta
}
if ($cliBundleMeta) {
    $manifestObj['cli_launcher'] = Make-Finfo 'b70-cli.cmd'
    $manifestObj['cli_bundle'] = $cliBundleMeta
}
if ($toolsBundleMeta) {
    $manifestObj['tools_bundle'] = $toolsBundleMeta
}

$manifestJson = (($manifestObj | ConvertTo-Json -Depth 8) -replace "`r`n", "`n") + "`n"
$manifestBytes = $utf8NoBom.GetBytes($manifestJson)
Add-BytesEntry 'manifest.json' $manifestBytes

# Build deterministic SHA256SUMS.txt covering every file inside the package (except SHA256SUMS.txt itself).
$sumLines = foreach ($e in ($entries | Sort-Object { $_.rel })) {
    "{0}  {1}" -f $e.sha256, $e.rel
}
$sumsText = ($sumLines -join "`n") + "`n"
$sumsBytes = $utf8NoBom.GetBytes($sumsText)
Add-BytesEntry 'SHA256SUMS.txt' $sumsBytes

# Stream directly into ZIP without creating an uncompressed copy on disk.
if (Test-Path -LiteralPath $zipPath) { Remove-Item -Force -LiteralPath $zipPath }
$zipStream = [System.IO.File]::Open($zipPath, [System.IO.FileMode]::CreateNew)
try {
    $archive = New-Object System.IO.Compression.ZipArchive($zipStream, [System.IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        foreach ($e in ($entries | Sort-Object { $_.rel })) {
            $entryName = "$pkg/$($e.rel)"
            $ze = $archive.CreateEntry($entryName, [System.IO.Compression.CompressionLevel]::Optimal)
            $outStream = $ze.Open()
            try {
                if ($e.Contains('source')) {
                    $inStream = [System.IO.File]::OpenRead($e.source)
                    try { $inStream.CopyTo($outStream) }
                    finally { $inStream.Dispose() }
                } else {
                    $outStream.Write($e.raw, 0, $e.raw.Length)
                }
            } finally {
                $outStream.Dispose()
            }
        }
    } finally {
        $archive.Dispose()
    }
} finally {
    $zipStream.Dispose()
}

# Write sidecar manifest.json and SHA256SUMS.txt in OutDir.
$outManifestPath = Join-Path $outFull 'manifest.json'
[System.IO.File]::WriteAllBytes($outManifestPath, $manifestBytes)
$zipSha = Get-Sha256Hex $zipPath
$manifestSha = Get-Sha256Hex $outManifestPath
$outSums = ("{0}  {1}`n{2}  manifest.json`n" -f $zipSha, "$pkg.zip", $manifestSha)
[System.IO.File]::WriteAllBytes((Join-Path $outFull 'SHA256SUMS.txt'), $utf8NoBom.GetBytes($outSums))

$zipInfo = Get-Item -LiteralPath $zipPath
Write-Host ("Packaged {0} ({1:N1} MiB, {2} bytes, sha256={3}, runtime={4}, python_bundled={5})" -f $zipInfo.FullName, ($zipInfo.Length / 1MB), $zipInfo.Length, $zipSha, $oneApiMode, $pythonBundled)
} finally {
    if ($embedStageDir -and (Test-Path -LiteralPath $embedStageDir)) {
        Remove-Item -Recurse -Force -LiteralPath $embedStageDir -ErrorAction SilentlyContinue
    }
    if ($pillowDownloadDir -and (Test-Path -LiteralPath $pillowDownloadDir)) {
        Remove-Item -Recurse -Force -LiteralPath $pillowDownloadDir -ErrorAction SilentlyContinue
    }
}

if ($VerifyBarePath) {
    $tmpVerify = Join-Path $env:TEMP ("arcane-win-verify-" + [Guid]::NewGuid().ToString('N'))
    try {
        New-Item -ItemType Directory -Path $tmpVerify -Force | Out-Null
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $tmpVerify)
        $root = Join-Path $tmpVerify $pkg
        if (!(Test-Path -LiteralPath $root -PathType Container)) {
            throw "Extracted ZIP missing root directory $pkg"
        }

        # Verify every hash in SHA256SUMS.txt.
        $checked = 0
        foreach ($line in (Get-Content -LiteralPath (Join-Path $root 'SHA256SUMS.txt'))) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            $parts = $line -split '  ', 2
            if ($parts.Count -ne 2) { throw "Malformed SHA256SUMS line: $line" }
            $targetFile = Join-Path $root ($parts[1] -replace '/', '\')
            $actual = Get-Sha256Hex $targetFile
            if ($actual -ne $parts[0]) {
                throw "SHA-256 mismatch for $($parts[1]): expected $($parts[0]), got $actual"
            }
            $checked++
        }
        Write-Host "Verified $checked file SHA-256 digests from extracted archive"

        $barePath = "$env:SystemRoot\System32;$env:SystemRoot"

        function Invoke-BarePath([string]$FileName, [string]$Arguments, [string]$WorkingDir, [int]$TimeoutMs = 30000) {
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = $FileName
            $psi.Arguments = $Arguments
            $psi.WorkingDirectory = $WorkingDir
            $psi.UseShellExecute = $false
            $psi.RedirectStandardOutput = $true
            $psi.RedirectStandardError = $true
            $psi.EnvironmentVariables['PATH'] = $barePath
            foreach ($dropKey in @('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')) {
                if ($psi.EnvironmentVariables.ContainsKey($dropKey)) {
                    $psi.EnvironmentVariables.Remove($dropKey)
                }
            }
            $proc = [System.Diagnostics.Process]::Start($psi)
            $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
            $stderrTask = $proc.StandardError.ReadToEndAsync()
            if (!$proc.WaitForExit($TimeoutMs)) {
                try { $proc.Kill() } catch {}
                throw "Timed out under bare Windows PATH: $FileName $Arguments"
            }
            $proc.WaitForExit()
            return [PSCustomObject]@{
                ExitCode = $proc.ExitCode
                Stdout   = $stdoutTask.Result
                Stderr   = $stderrTask.Result
            }
        }

        # Verify bin\arcane.exe --help runs cleanly with ONLY C:\Windows\System32;C:\Windows on PATH (zero oneAPI!).
        $engRes = Invoke-BarePath (Join-Path $root 'bin\arcane.exe') '--help' (Join-Path $root 'bin')
        if ($engRes.ExitCode -ne 0) {
            throw "Extracted arcane.exe --help failed under bare PATH (rc=$($engRes.ExitCode)): $($engRes.Stderr)"
        }
        $firstLine = ($engRes.Stdout -split "`r?`n")[0]
        Write-Host "Bare-PATH smoke PASS (rc=0): $firstLine"

        # Verify all 10 serve/*.py modules parse & import cleanly under isolated python -I -B.
        $verifyServePy = Join-Path $tmpVerify 'verify_serve.py'
        $serveCheck = @'
import ast, importlib, sys
from pathlib import Path
sdir = Path(sys.argv[1])
mods = ['universal_server', 'audio_helper_server', 'tts_helper_server', 'host_ram', 'residency', 'ws_stdlib', 'realtime_bridge', 'vision_shm_ring', 'omni_vision_policy', 'connect_exporters']
for m in mods:
    p = sdir / (m + '.py')
    assert p.is_file(), f'missing {p}'
    ast.parse(p.read_bytes())
sys.path.insert(0, str(sdir))
for m in mods:
    importlib.import_module(m)
print(f'Verified {len(mods)}/10 serve modules under python -I -B ({sys.executable})')
'@ -replace "`r`n", "`n"
        [System.IO.File]::WriteAllBytes($verifyServePy, $utf8NoBom.GetBytes($serveCheck))

        $bundledPyExe = Join-Path $root 'python\python.exe'
        $serveDirExtracted = Join-Path $root 'serve'
        if (Test-Path -LiteralPath $bundledPyExe -PathType Leaf) {
            # Strict bare PATH: ZERO system Python, ZERO oneAPI!
            $impRes = Invoke-BarePath $bundledPyExe ('-I -B "{0}" "{1}"' -f $verifyServePy, $serveDirExtracted) $root 60000
            if ($impRes.ExitCode -ne 0) {
                throw "Bundled python serve module import check failed under bare PATH (rc=$($impRes.ExitCode)): $($impRes.Stderr)"
            }
            Write-Host ($impRes.Stdout.Trim() + ' [BARE-PATH]')

            $launcherCmd = Join-Path $root 'arcane-serve.cmd'
            $cmdExe = Join-Path $env:SystemRoot 'System32\cmd.exe'
            $helpRes = Invoke-BarePath $cmdExe ('/d /c ""{0}" --help"' -f $launcherCmd) $root 30000
            if ($helpRes.ExitCode -ne 0 -or $helpRes.Stdout -notmatch '--engine-bin') {
                throw "Bundled arcane-serve.cmd --help failed under bare PATH (rc=$($helpRes.ExitCode)): $($helpRes.Stdout)`n$($helpRes.Stderr)"
            }
            Write-Host 'Bare-PATH arcane-serve.cmd --help PASS (rc=0, bundled python\python.exe)'

            $cliLauncherCmd = Join-Path $root 'b70-cli.cmd'
            if (Test-Path -LiteralPath $cliLauncherCmd -PathType Leaf) {
                $cliHelpRes = Invoke-BarePath $cmdExe ('/d /c ""{0}" --help"' -f $cliLauncherCmd) $root 30000
                if ($cliHelpRes.ExitCode -ne 0) {
                    throw "Bundled b70-cli.cmd --help failed under bare PATH (rc=$($cliHelpRes.ExitCode)): $($cliHelpRes.Stdout)`n$($cliHelpRes.Stderr)"
                }
                Write-Host 'Bare-PATH b70-cli.cmd --help PASS (rc=0, bundled python\python.exe)'
            }

            if (Test-Path -LiteralPath (Join-Path $root 'python\Lib\site-packages\PIL') -PathType Container) {
                $verifyPilPy = Join-Path $tmpVerify 'verify_pillow.py'
                $pilCheck = @'
import io
import PIL
from PIL import Image

img = Image.new("RGB", (4, 4), (17, 136, 221))
for fmt in ("PNG", "JPEG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    with Image.open(buf, formats=("PNG", "JPEG", "PPM", "GIF", "BMP", "WEBP", "TIFF")) as decoded:
        rgb = decoded.convert("RGB")
        assert rgb.size == (4, 4), f"{fmt} bad size {rgb.size}"
        assert len(rgb.tobytes()) == 4 * 4 * 3, f"{fmt} bad byte len"
print(f"Bare-PATH Pillow PNG+JPEG round-trip PASS (PIL {PIL.__version__})")
'@ -replace "`r`n", "`n"
                [System.IO.File]::WriteAllBytes($verifyPilPy, $utf8NoBom.GetBytes($pilCheck))
                $pilRes = Invoke-BarePath $bundledPyExe ('-I -B "{0}"' -f $verifyPilPy) $root 30000
                if ($pilRes.ExitCode -ne 0) {
                    throw "Bundled Pillow PNG+JPEG check failed under bare PATH (rc=$($pilRes.ExitCode)): $($pilRes.Stdout)`n$($pilRes.Stderr)"
                }
                Write-Host $pilRes.Stdout.Trim()
            }
        } else {
            $py = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($py) {
                & $py.Source -I -B $verifyServePy $serveDirExtracted
                if ($LASTEXITCODE -ne 0) {
                    throw "Serve module import check failed under python -I -B ($LASTEXITCODE)"
                }
            }
        }
    } finally {
        if (Test-Path -LiteralPath $tmpVerify) {
            Remove-Item -Recurse -Force -LiteralPath $tmpVerify -ErrorAction SilentlyContinue
        }
    }
}

$sha256Alg.Dispose()
