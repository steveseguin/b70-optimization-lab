#Requires -Version 5.1

<#
.SYNOPSIS
    DRAFT ONLY [STEVE APPROVAL] -- Local Windows 11 x64 MSIX packaging script for Arcane Desktop.
.DESCRIPTION
    Packages a unified staged directory (ArcaneDesktop.exe + bundled arcane-engine/ + Assets/ + AppxManifest.xml)
    into an .msix archive using Windows SDK MakeAppx.exe, emits a SHA-256 sidecar file, and optionally signs
    using Azure Artifact Signing metadata JSON (Entra ID auth; zero stored credentials).
    Does NOT upload to Microsoft Store or any external endpoint.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$StageDir,

    [Parameter(Mandatory = $true)]
    [string]$OutputMsix,

    [ValidateSet("x64")]
    [string]$TargetArch = "x64",

    [ValidateSet("unified", "bmg_g31", "bmg_g21")]
    [string]$EngineVariant = "unified",

    [string]$MakeAppxPath = "",

    [switch]$SignWithAzureArtifactSigning,

    [string]$AzureSigningMetadataPath = "",

    [string]$TimestampUrl = "",

    [string]$SignToolPath = "",

    [string]$DlibPath = "",

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Assert-NoPathTraversal {
    param(
        [Parameter(Mandatory = $true)][string]$PathValue,
        [Parameter(Mandatory = $true)][string]$Label
    )
    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        throw "$Label must not be empty."
    }
    if ($PathValue.IndexOf([char]0) -ge 0) {
        throw "$Label must not contain null bytes."
    }
    $parts = $PathValue -split '[\\/]'
    if ($parts -contains '..') {
        throw "Refusing $Label with path traversal segment ('..'): $PathValue"
    }
}

function Resolve-FullPath {
    param([Parameter(Mandatory = $true)][string]$PathValue)
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PathValue)
}

function Find-WindowsSdkTool {
    param([Parameter(Mandatory = $true)][string]$ToolName)
    $pf86 = ${env:ProgramFiles(x86)}
    if ([string]::IsNullOrWhiteSpace($pf86)) {
        return ""
    }
    $kitsRoot = Join-Path $pf86 "Windows Kits\10\bin"
    if (-not (Test-Path -LiteralPath $kitsRoot)) {
        return ""
    }
    $candidate = Get-ChildItem -LiteralPath $kitsRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
        Sort-Object { [version]$_.Name } -Descending |
        ForEach-Object { Join-Path $_.FullName "x64\$ToolName" } |
        Where-Object { Test-Path -LiteralPath $_ } |
        Select-Object -First 1
    if ($null -eq $candidate) {
        return ""
    }
    return [string]$candidate
}

function Assert-SafeAzureMetadata {
    param([Parameter(Mandatory = $true)][string]$MetadataPath)
    Assert-NoPathTraversal -PathValue $MetadataPath -Label "AzureSigningMetadataPath"
    if (-not (Test-Path -LiteralPath $MetadataPath -PathType Leaf)) {
        throw "Azure signing metadata JSON not found: $MetadataPath"
    }
    $raw = Get-Content -LiteralPath $MetadataPath -Raw -Encoding UTF8
    $obj = $raw | ConvertFrom-Json
    if ($null -eq $obj) {
        throw "Azure signing metadata JSON is empty or invalid: $MetadataPath"
    }
    $allowedKeys = @(
        "Endpoint", "CodeSigningAccountName", "CertificateProfileName", "CorrelationId"
    )
    foreach ($prop in $obj.PSObject.Properties) {
        if ($allowedKeys -notcontains $prop.Name) {
            throw "Unexpected key '$($prop.Name)' in Azure signing metadata JSON; refusing to proceed."
        }
    }
    foreach ($req in @("Endpoint", "CodeSigningAccountName", "CertificateProfileName")) {
        $prop = $obj.PSObject.Properties[$req]
        $val = if ($null -eq $prop) { "" } else { [string]$prop.Value }
        if ([string]::IsNullOrWhiteSpace($val) -or $val -match '^REPLACE_WITH_') {
            throw "Azure signing metadata field '$req' is missing, placeholder, or empty."
        }
    }
    $epUri = $null
    if (-not [System.Uri]::TryCreate([string]$obj.Endpoint, [System.UriKind]::Absolute, [ref]$epUri) -or $epUri.Scheme -ne "https") {
        throw "Azure signing metadata Endpoint must be a valid https:// URL."
    }
    return $obj
}

Assert-NoPathTraversal -PathValue $StageDir -Label "StageDir"
Assert-NoPathTraversal -PathValue $OutputMsix -Label "OutputMsix"

$StageDir = Resolve-FullPath -PathValue $StageDir
$OutputMsix = Resolve-FullPath -PathValue $OutputMsix

if (-not $OutputMsix.ToLowerInvariant().EndsWith(".msix")) {
    throw "OutputMsix must end with '.msix': $OutputMsix"
}
if (-not (Test-Path -LiteralPath $StageDir -PathType Container)) {
    throw "StageDir does not exist: $StageDir"
}

$manifestPath = Join-Path $StageDir "AppxManifest.xml"
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Missing AppxManifest.xml in StageDir: $manifestPath"
}

# Parse AppxManifest.xml safely (DTD prohibited, no external resolver)
$xmlSettings = New-Object System.Xml.XmlReaderSettings
$xmlSettings.DtdProcessing = [System.Xml.DtdProcessing]::Prohibit
$xmlSettings.XmlResolver = $null
$reader = [System.Xml.XmlReader]::Create($manifestPath, $xmlSettings)
try {
    $manifestXml = New-Object System.Xml.XmlDocument
    $manifestXml.XmlResolver = $null
    $manifestXml.Load($reader)
}
finally {
    $reader.Dispose()
}

$nsMgr = New-Object System.Xml.XmlNamespaceManager($manifestXml.NameTable)
$nsMgr.AddNamespace("ns", "http://schemas.microsoft.com/appx/manifest/foundation/windows10")
$nsMgr.AddNamespace("uap5", "http://schemas.microsoft.com/appx/manifest/uap/windows10/5")

$identityNode = $manifestXml.SelectSingleNode("/ns:Package/ns:Identity", $nsMgr)
if ($null -eq $identityNode) {
    throw "AppxManifest.xml is missing Package/Identity."
}
if ($identityNode.GetAttribute("ProcessorArchitecture") -ne $TargetArch) {
    throw "AppxManifest.xml ProcessorArchitecture must match TargetArch '$TargetArch'."
}

# Confirm zero script entrypoints inside manifest
foreach ($node in $manifestXml.SelectNodes("//ns:Application | //uap5:Extension", $nsMgr)) {
    $exe = $node.GetAttribute("Executable")
    if ($exe -and $exe -match '\.(ps1|psm1|psd1|vbs|wsf|bat|cmd|js)$') {
        throw "Refusing script entrypoint in AppxManifest.xml: $exe"
    }
}

# Confirm unified layout folders/files exist
$engineDir = Join-Path $StageDir "arcane-engine"
if (-not (Test-Path -LiteralPath $engineDir -PathType Container)) {
    throw "Missing bundled 'arcane-engine/' directory in StageDir: $engineDir"
}

$scriptFiles = @(Get-ChildItem -LiteralPath $StageDir -Recurse -File -ErrorAction Stop |
    Where-Object { $_.Extension -match '^\.(ps1|psm1|psd1)$' })
if ($scriptFiles.Count -gt 0) {
    $first = $scriptFiles[0].FullName
    throw "Refusing PowerShell script inside MSIX stage directory (no .ps1 entrypoints allowed): $first"
}

$resolvedMakeAppx = if ($MakeAppxPath) {
    Assert-NoPathTraversal -PathValue $MakeAppxPath -Label "MakeAppxPath"
    Resolve-FullPath -PathValue $MakeAppxPath
}
else {
    Find-WindowsSdkTool -ToolName "MakeAppx.exe"
}
if (-not $DryRun) {
    if (-not $resolvedMakeAppx) {
        throw "MakeAppx.exe not found. Install Windows 11 SDK or pass -MakeAppxPath."
    }
    if (-not (Test-Path -LiteralPath $resolvedMakeAppx -PathType Leaf)) {
        throw "MakeAppx.exe not found at '$resolvedMakeAppx'. Install Windows 11 SDK or pass a valid -MakeAppxPath."
    }
}

$outParent = Split-Path -Path $OutputMsix -Parent
if ($outParent -and -not (Test-Path -LiteralPath $outParent)) {
    if (-not $DryRun) {
        New-Item -ItemType Directory -Path $outParent -Force | Out-Null
    }
}

Write-Host "[DRAFT] Packaging MSIX ($TargetArch, engine=$EngineVariant): $StageDir -> $OutputMsix" -ForegroundColor Cyan
if ($DryRun) {
    Write-Host "[DRY-RUN] Would run: `"$resolvedMakeAppx`" pack /d `"$StageDir`" /p `"$OutputMsix`" /o /v" -ForegroundColor Yellow
}
else {
    & $resolvedMakeAppx pack /d $StageDir /p $OutputMsix /o /v
    if ($LASTEXITCODE -ne 0) {
        throw "MakeAppx.exe failed with exit code $LASTEXITCODE."
    }
    $hash = (Get-FileHash -LiteralPath $OutputMsix -Algorithm SHA256).Hash.ToLowerInvariant()
    $sidecar = "$OutputMsix.sha256"
    $leaf = Split-Path -Path $OutputMsix -Leaf
    Set-Content -LiteralPath $sidecar -Value "$hash  $leaf" -Encoding ASCII
    Write-Host "[OK] SHA-256: $hash (saved to $sidecar)" -ForegroundColor Green
}

if ($SignWithAzureArtifactSigning) {
    if (-not $AzureSigningMetadataPath) {
        throw "-AzureSigningMetadataPath is required with -SignWithAzureArtifactSigning."
    }
    if (-not $DlibPath) {
        throw "-DlibPath (path to Azure.CodeSigning.Dlib.dll) is required with -SignWithAzureArtifactSigning."
    }
    if ([string]::IsNullOrWhiteSpace($TimestampUrl)) {
        throw "-TimestampUrl (RFC 3161 Azure timestamp server URL) is required with -SignWithAzureArtifactSigning."
    }
    $tsUri = $null
    if (-not [System.Uri]::TryCreate($TimestampUrl, [System.UriKind]::Absolute, [ref]$tsUri) -or @("http", "https") -notcontains $tsUri.Scheme) {
        throw "TimestampUrl must be a valid http:// or https:// URL."
    }
    Assert-NoPathTraversal -PathValue $DlibPath -Label "DlibPath"
    $DlibPath = Resolve-FullPath -PathValue $DlibPath
    $AzureSigningMetadataPath = Resolve-FullPath -PathValue $AzureSigningMetadataPath
    [void](Assert-SafeAzureMetadata -MetadataPath $AzureSigningMetadataPath)
    $resolvedSignTool = if ($SignToolPath) {
        Assert-NoPathTraversal -PathValue $SignToolPath -Label "SignToolPath"
        Resolve-FullPath -PathValue $SignToolPath
    }
    else {
        Find-WindowsSdkTool -ToolName "signtool.exe"
    }
    if (-not $DryRun) {
        if (-not $resolvedSignTool) {
            throw "signtool.exe not found. Install Windows 11 SDK or pass -SignToolPath."
        }
        if (-not (Test-Path -LiteralPath $resolvedSignTool -PathType Leaf)) {
            throw "signtool.exe not found at '$resolvedSignTool'. Install Windows 11 SDK or pass a valid -SignToolPath."
        }
    }
    if (-not $DryRun -and -not (Test-Path -LiteralPath $DlibPath -PathType Leaf)) {
        throw "Azure.CodeSigning.Dlib.dll not found: $DlibPath"
    }
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would sign with Azure Artifact Signing: `"$resolvedSignTool`" sign /v /fd SHA256 /tr `"$TimestampUrl`" /td SHA256 /dlib `"$DlibPath`" /dmdf `"$AzureSigningMetadataPath`" `"$OutputMsix`"" -ForegroundColor Yellow
    }
    else {
        & $resolvedSignTool sign /v /fd SHA256 /tr $TimestampUrl /td SHA256 /dlib $DlibPath /dmdf $AzureSigningMetadataPath $OutputMsix
        if ($LASTEXITCODE -ne 0) {
            throw "Azure Artifact Signing failed with exit code $LASTEXITCODE."
        }
        $signedHash = (Get-FileHash -LiteralPath $OutputMsix -Algorithm SHA256).Hash.ToLowerInvariant()
        $leaf = Split-Path -Path $OutputMsix -Leaf
        Set-Content -LiteralPath "$OutputMsix.sha256" -Value "$signedHash  $leaf" -Encoding ASCII
        Write-Host "[OK] Signed MSIX SHA-256: $signedHash" -ForegroundColor Green
    }
}
else {
    Write-Host "[NOTE] Package is unsigned (draft). Submit to Microsoft Store (auto-signed) or rerun with -SignWithAzureArtifactSigning for direct distribution." -ForegroundColor Yellow
}
