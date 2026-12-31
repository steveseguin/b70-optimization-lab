# make_windows_release.ps1 — Package a self-contained zero-oneAPI Windows 11 Arcane release ZIP.
# Mirrors arcane/scripts/make-release.sh with 100% serve/*.py parity and supports both
# Intel oneAPI <=2026.2 (split UR Level Zero adapters) and oneAPI 2026.3.0+ (ur_loader_shared.dll).
[CmdletBinding()]
param(
    [string]$BuildDir,
    [string]$OutDir,
    [string]$Version = 'v2.11-universal',
    [string]$Brand = 'arcane',
    [ValidateSet('', 'bmg_g31', 'bmg_g21', 'spir64', 'xe_lpg')]
    [string]$GpuTarget = '',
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

# 3. Validate all 9 serve/*.py runtime modules (100% parity with Linux make-release.sh).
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

$readmeText = @"
# Arcane $Version — Portable Windows x64 Runtime ($gpuLabel)

Self-contained zero-oneAPI Windows 11 x64 bundle ($oneApiMode).

## Quick Start (Zero oneAPI Required)

1. Extract this ZIP anywhere (e.g. ``C:\Arcane\$pkg``).
2. Verify startup with a bare Windows PATH:
   ``````powershell
   .\bin\arcane.exe --help
   ``````
3. Launch the OpenAI / Anthropic / Codex Responses / Realtime Omni HTTP server:
   ``````powershell
   python -B .\serve\universal_server.py --engine .\bin\arcane.exe --model C:\path\to\model.gguf --port 8001
   ``````

- **Precision contract:** ``--kv f16 --mode lossless`` is the default. ``--mode balanced`` and ``--mode speed`` are opt-in.
- **Included serve modules (9/9 Linux v2.11 parity):** ``universal_server.py``, ``audio_helper_server.py``, ``tts_helper_server.py``, ``host_ram.py``, ``residency.py``, ``ws_stdlib.py``, ``realtime_bridge.py``, ``vision_shm_ring.py``, ``omni_vision_policy.py``.
- **Integrity:** verify ``SHA256SUMS.txt`` and ``manifest.json``.
"@ -replace "`r`n", "`n"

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
Add-BytesEntry 'README.md' ($utf8NoBom.GetBytes($readmeText))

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
    python_deps          = 'none (Python 3 stdlib only)'
    binaries             = [ordered]@{
        engine           = Make-Finfo 'bin/arcane.exe'
        arcane           = Make-Finfo 'bin/arcane.exe'
        native_tokenizer = Make-Finfo 'bin/arcane_tokenizer.exe'
    }
    runtime_dlls         = $dllMap
    server               = $serverMap
    bundle_readme        = Make-Finfo 'README.md'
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
Write-Host ("Packaged {0} ({1:N1} MiB, {2} bytes, sha256={3}, runtime={4})" -f $zipInfo.FullName, ($zipInfo.Length / 1MB), $zipInfo.Length, $zipSha, $oneApiMode)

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

        # Verify bin\arcane.exe --help runs cleanly with ONLY C:\Windows\System32;C:\Windows on PATH (zero oneAPI!).
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = Join-Path $root 'bin\arcane.exe'
        $psi.Arguments = '--help'
        $psi.WorkingDirectory = Join-Path $root 'bin'
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
        $proc = [System.Diagnostics.Process]::Start($psi)
        $stdout = $proc.StandardOutput.ReadToEnd()
        $stderr = $proc.StandardError.ReadToEnd()
        if (!$proc.WaitForExit(30000)) {
            try { $proc.Kill() } catch {}
            throw 'Extracted arcane.exe --help timed out under bare Windows PATH'
        }
        if ($proc.ExitCode -ne 0) {
            throw "Extracted arcane.exe --help failed under bare PATH (rc=$($proc.ExitCode)): $stderr"
        }
        $firstLine = ($stdout -split "`r?`n")[0]
        Write-Host "Bare-PATH smoke PASS (rc=0): $firstLine"

        # Verify all 9 serve/*.py modules parse & import cleanly under isolated python -I -B.
        $py = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($py) {
            $serveCheck = @"
import ast, importlib, sys
from pathlib import Path
sdir = Path(sys.argv[1])
mods = ['universal_server', 'audio_helper_server', 'tts_helper_server', 'host_ram', 'residency', 'ws_stdlib', 'realtime_bridge', 'vision_shm_ring', 'omni_vision_policy']
for m in mods:
    p = sdir / (m + '.py')
    assert p.is_file(), f'missing {p}'
    ast.parse(p.read_bytes())
sys.path.insert(0, str(sdir))
for m in mods:
    importlib.import_module(m)
print(f'Verified {len(mods)}/9 serve modules under python -I -B')
"@
            & $py.Source -I -B -c $serveCheck (Join-Path $root 'serve')
            if ($LASTEXITCODE -ne 0) {
                throw "Serve module import check failed under python -I -B ($LASTEXITCODE)"
            }
        }
    } finally {
        if (Test-Path -LiteralPath $tmpVerify) {
            Remove-Item -Recurse -Force -LiteralPath $tmpVerify -ErrorAction SilentlyContinue
        }
    }
}

$sha256Alg.Dispose()
