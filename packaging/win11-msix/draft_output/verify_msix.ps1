#Requires -Version 5.1

<#
.SYNOPSIS
    DRAFT ONLY [STEVE APPROVAL] -- Local read-only verifier for Windows 11 x64 MSIX packages.
.DESCRIPTION
    Checks path safety, SHA-256 digest, ZIP integrity, ZipSlip safety, required MSIX entries,
    AppxManifest.xml structure (XXE-safe), zero .ps1 entrypoints/files, placeholder flags, and
    absence of accidentally bundled credential patterns. Does NOT contact any network endpoint.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$MsixPath,

    [string]$ExpectedSha256 = "",

    [switch]$AllowMissingHash,

    [switch]$RequireSigned,

    [switch]$ReleaseCheck,

    [switch]$JsonOutput
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.IO.Compression.FileSystem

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

Assert-NoPathTraversal -PathValue $MsixPath -Label "MsixPath"
$MsixPath = Resolve-FullPath -PathValue $MsixPath
if (-not $MsixPath.ToLowerInvariant().EndsWith(".msix")) {
    throw "MsixPath must end with '.msix': $MsixPath"
}
if (-not (Test-Path -LiteralPath $MsixPath -PathType Leaf)) {
    throw "MSIX file not found: $MsixPath"
}

$errors = New-Object System.Collections.Generic.List[string]
$warnings = New-Object System.Collections.Generic.List[string]

# 1. SHA-256 verification
$actualSha256 = (Get-FileHash -LiteralPath $MsixPath -Algorithm SHA256).Hash.ToLowerInvariant()
if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256)) {
    $normExpected = $ExpectedSha256.Trim().ToLowerInvariant()
    if ($normExpected -notmatch '^[0-9a-f]{64}$') {
        $errors.Add("ExpectedSha256 is not a valid 64-character hex digest.")
    }
    elseif ($actualSha256 -ne $normExpected) {
        $errors.Add("SHA-256 mismatch: expected $normExpected, got $actualSha256.")
    }
}
elseif (-not $AllowMissingHash) {
    $warnings.Add("No -ExpectedSha256 provided; computed $actualSha256.")
}

# 2. ZIP structure, ZipSlip safety, required files, zero .ps1, text secret scan
$requiredEntries = @("AppxManifest.xml", "[Content_Types].xml", "AppxBlockMap.xml")
$textExtensions = @(".xml", ".json", ".yaml", ".yml", ".cmd", ".txt", ".ini", ".cfg", ".config", ".env")
$secretPatterns = @(
    'ghp_[A-Za-z0-9]{20,}',
    'github_pat_[A-Za-z0-9_]{20,}',
    'hf_[A-Za-z0-9]{20,}',
    'sk-[A-Za-z0-9\-_]{20,}',
    'AKIA[0-9A-Z]{16}',
    '-----BEGIN [A-Z ]*PRIVATE KEY-----',
    '(?i)(client_secret|api_key|access_token|bearer)\s*[:=]\s*["'']?(?!REPLACE_WITH_|PLACEHOLDER_|VERIFY_)[A-Za-z0-9\-_\.=]{16,}'
)

$manifestText = $null
$entryNames = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)

$zip = [System.IO.Compression.ZipFile]::OpenRead($MsixPath)
try {
    foreach ($entry in $zip.Entries) {
        $name = $entry.FullName
        if ($name -match '^([\\/]|[A-Za-z]:)' -or (($name -split '[\\/]') -contains '..')) {
            $errors.Add("Unsafe ZIP entry path (ZipSlip risk): $name")
            continue
        }
        $normName = $name -replace '\\', '/'
        [void]$entryNames.Add($normName)

        if ($normName -match '\.(ps1|psm1|psd1)$') {
            $errors.Add("Forbidden PowerShell script found inside MSIX: $normName")
        }

        if ($normName -ieq "AppxManifest.xml") {
            $stream = $entry.Open()
            try {
                $sr = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
                $manifestText = $sr.ReadToEnd()
                $sr.Dispose()
            }
            finally {
                $stream.Dispose()
            }
        }

        $ext = [System.IO.Path]::GetExtension($normName).ToLowerInvariant()
        if (($textExtensions -contains $ext) -and ($entry.Length -le 2MB)) {
            $stream = $entry.Open()
            try {
                $sr = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
                $content = $sr.ReadToEnd()
                $sr.Dispose()
                foreach ($pat in $secretPatterns) {
                    if ($content -match $pat) {
                        $errors.Add("Potential hardcoded credential pattern found in '$normName'.")
                        break
                    }
                }
            }
            finally {
                $stream.Dispose()
            }
        }
    }
}
finally {
    $zip.Dispose()
}

foreach ($req in $requiredEntries) {
    if (-not $entryNames.Contains($req)) {
        $errors.Add("Missing required MSIX entry: $req")
    }
}

# 3. Parse and validate AppxManifest.xml (XXE-safe)
$publisher = ""
$identityName = ""
$identityVersion = ""
$doc = $null
if ($null -ne $manifestText) {
    $xmlSettings = New-Object System.Xml.XmlReaderSettings
    $xmlSettings.DtdProcessing = [System.Xml.DtdProcessing]::Prohibit
    $xmlSettings.XmlResolver = $null
    $strReader = New-Object System.IO.StringReader($manifestText)
    $xmlReader = [System.Xml.XmlReader]::Create($strReader, $xmlSettings)
    try {
        $doc = New-Object System.Xml.XmlDocument
        $doc.XmlResolver = $null
        $doc.Load($xmlReader)
    }
    catch {
        $errors.Add("Invalid or disallowed AppxManifest.xml (DTD/XXE prohibited): $($_.Exception.Message)")
        $doc = $null
    }
    finally {
        $xmlReader.Dispose()
        $strReader.Dispose()
    }
}

if ($null -ne $doc) {
    $nsMgr = New-Object System.Xml.XmlNamespaceManager($doc.NameTable)
    $nsMgr.AddNamespace("ns", "http://schemas.microsoft.com/appx/manifest/foundation/windows10")
    $nsMgr.AddNamespace("uap5", "http://schemas.microsoft.com/appx/manifest/uap/windows10/5")
    $nsMgr.AddNamespace("rescap", "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities")

    $idNode = $doc.SelectSingleNode("/ns:Package/ns:Identity", $nsMgr)
    if ($null -eq $idNode) {
        $errors.Add("AppxManifest.xml missing Package/Identity.")
    }
    else {
        $identityName = $idNode.GetAttribute("Name")
        $publisher = $idNode.GetAttribute("Publisher")
        $identityVersion = $idNode.GetAttribute("Version")
        if ($idNode.GetAttribute("ProcessorArchitecture") -ne "x64") {
            $errors.Add("ProcessorArchitecture must be 'x64'.")
        }
        if ($publisher -match 'VERIFY_PARTNER_CENTER|REPLACE_WITH_') {
            $msg = "Identity/@Publisher is still a placeholder: $publisher"
            if ($ReleaseCheck) { $errors.Add($msg) } else { $warnings.Add($msg) }
        }
    }

    $pubDisplayNode = $doc.SelectSingleNode("/ns:Package/ns:Properties/ns:PublisherDisplayName", $nsMgr)
    if ($null -ne $pubDisplayNode -and $pubDisplayNode.InnerText -match 'VERIFY_PARTNER_CENTER|REPLACE_WITH_') {
        $msg = "PublisherDisplayName is still a placeholder: $($pubDisplayNode.InnerText)"
        if ($ReleaseCheck) { $errors.Add($msg) } else { $warnings.Add($msg) }
    }

    $tdfNode = $doc.SelectSingleNode("/ns:Package/ns:Dependencies/ns:TargetDeviceFamily[@Name='Windows.Desktop']", $nsMgr)
    if ($null -eq $tdfNode) {
        $errors.Add("Missing TargetDeviceFamily Name='Windows.Desktop'.")
    }
    else {
        try {
            $minVer = [version]$tdfNode.GetAttribute("MinVersion")
            if ($minVer -lt [version]"10.0.19041.0") {
                $errors.Add("TargetDeviceFamily MinVersion must be >= 10.0.19041.0 (got $minVer).")
            }
        }
        catch {
            $errors.Add("Invalid TargetDeviceFamily MinVersion: '$($tdfNode.GetAttribute("MinVersion"))'.")
        }
    }

    $fullTrust = $doc.SelectSingleNode("/ns:Package/ns:Capabilities/rescap:Capability[@Name='runFullTrust']", $nsMgr)
    if ($null -eq $fullTrust) {
        $errors.Add("Missing rescap:Capability Name='runFullTrust'.")
    }

    foreach ($node in $doc.SelectNodes("//ns:Application | //uap5:Extension", $nsMgr)) {
        $exe = $node.GetAttribute("Executable")
        if ($exe -and $exe -match '\.(ps1|psm1|psd1|vbs|wsf|bat|cmd|js)$') {
            $errors.Add("Forbidden script entrypoint in AppxManifest.xml: $exe")
        }
    }
    foreach ($aliasNode in $doc.SelectNodes("//uap5:ExecutionAlias", $nsMgr)) {
        $alias = $aliasNode.GetAttribute("Alias")
        if ($alias -and -not $alias.ToLowerInvariant().EndsWith(".exe")) {
            $errors.Add("AppExecutionAlias must end with '.exe': $alias")
        }
    }
}

# 4. Authenticode signature check
$sigStatus = "Unknown"
try {
    $sig = Get-AuthenticodeSignature -LiteralPath $MsixPath
    $sigStatus = [string]$sig.Status
    if ($RequireSigned -and $sig.Status -ne "Valid") {
        $errors.Add("MSIX signature is not Valid (status: $($sig.Status)).")
    }
    elseif ($sig.Status -ne "Valid") {
        $warnings.Add("MSIX signature status is '$($sig.Status)' (expected for unsigned draft builds).")
    }
}
catch {
    if ($RequireSigned) {
        $errors.Add("Failed to inspect Authenticode signature: $($_.Exception.Message)")
    }
    else {
        $warnings.Add("Could not inspect Authenticode signature: $($_.Exception.Message)")
    }
}

$passed = ($errors.Count -eq 0)
$report = [ordered]@{
    passed          = $passed
    msix_path       = $MsixPath
    sha256          = $actualSha256
    identity_name   = $identityName
    identity_version = $identityVersion
    publisher       = $publisher
    signature_status = $sigStatus
    entry_count     = $entryNames.Count
    errors          = @($errors)
    warnings        = @($warnings)
}

if ($JsonOutput) {
    $report | ConvertTo-Json -Depth 4
}
else {
    Write-Host "MSIX Verification: $(if ($passed) { 'PASS' } else { 'FAIL' })" -ForegroundColor $(if ($passed) { 'Green' } else { 'Red' })
    Write-Host "  SHA-256  : $actualSha256"
    Write-Host "  Identity : $identityName ($identityVersion)"
    Write-Host "  Signature: $sigStatus"
    Write-Host "  Entries  : $($entryNames.Count)"
    foreach ($w in $warnings) { Write-Host "  [WARN] $w" -ForegroundColor Yellow }
    foreach ($e in $errors) { Write-Host "  [ERROR] $e" -ForegroundColor Red }
}

if (-not $passed) {
    exit 1
}
