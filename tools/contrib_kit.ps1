# SPDX-License-Identifier: MIT-0
# Zero-PII Contributor Diagnostic Kit for Windows PowerShell 5.1+
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools/contrib_kit.ps1 [--out <dir>] [--dry-run] [--self-test]
# Exit codes:
#   0  Clean redacted diagnostic bundle generated (or self-test passed)
#   2  Zero-PII self-audit FAILED (fail closed; no unredacted bundle written)

$RawArgs = @($args)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# --- CLI Argument Parsing (supports both --flag and -Flag forms) ---
$OutDir = $null
$DryRun = $false
$SelfTest = $false
$ShowHelp = $false

$idx = 0
while ($idx -lt $RawArgs.Count) {
    $arg = [string]$RawArgs[$idx]
    switch -Regex ($arg) {
        '^(-h|--help|-Help)$' { $ShowHelp = $true }
        '^(--dry-run|-DryRun)$' { $DryRun = $true }
        '^(--self-test|-SelfTest)$' { $SelfTest = $true }
        '^(--out|-Out|-o)$' {
            if ($idx + 1 -ge $RawArgs.Count) {
                [Console]::Error.WriteLine("ERROR: Missing directory argument for $arg")
                exit 2
            }
            $idx++
            $OutDir = [string]$RawArgs[$idx]
        }
        '^--out=(.+)$' { $OutDir = $Matches[1] }
        '^-Out=(.+)$' { $OutDir = $Matches[1] }
        default {
            [Console]::Error.WriteLine("ERROR: Unknown argument: $arg")
            exit 2
        }
    }
    $idx++
}

if ($ShowHelp) {
    Write-Output "Usage: contrib_kit.ps1 [--out <dir>] [--dry-run] [--self-test]"
    exit 0
}

# --- Zero-PII Scrubber & Fail-Closed Self-Audit ---
function Get-PiiLiterals {
    $literals = New-Object 'System.Collections.Generic.List[string]'
    $envKeys = @('USERNAME', 'USERDOMAIN', 'COMPUTERNAME', 'USER', 'LOGNAME', 'HOSTNAME')
    foreach ($k in $envKeys) {
        $v = [Environment]::GetEnvironmentVariable($k)
        if (-not [string]::IsNullOrWhiteSpace($v)) {
            $trim = $v.Trim()
            if ($trim.Length -ge 3 -and $trim.ToLowerInvariant() -notin @('localhost', 'user', 'root', 'system', 'none', 'unknown')) {
                if (-not $literals.Contains($trim)) { $literals.Add($trim) }
            }
        }
    }
    $pathKeys = @('USERPROFILE', 'HOME', 'LOCALAPPDATA', 'APPDATA')
    foreach ($k in $pathKeys) {
        $v = [Environment]::GetEnvironmentVariable($k)
        if (-not [string]::IsNullOrWhiteSpace($v)) {
            $trim = $v.Trim().TrimEnd('\', '/')
            if ($trim.Length -ge 4) {
                if (-not $literals.Contains($trim)) { $literals.Add($trim) }
                $fwd = $trim -replace '\\', '/'
                if ($fwd -ne $trim -and -not $literals.Contains($fwd)) { $literals.Add($fwd) }
            }
        }
    }
    return $literals
}

function Format-SafeVersion {
    param([string]$Ver)
    if ([string]::IsNullOrWhiteSpace($Ver)) { return $null }
    $v = $Ver.Trim()
    # Avoid 4-octet all-<=255 driver/DLL versions triggering IPv4 leak scanners
    if ($v -match '^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$') {
        $o1 = [int]$Matches[1]; $o2 = [int]$Matches[2]; $o3 = [int]$Matches[3]; $o4 = [int]$Matches[4]
        if ($o1 -le 255 -and $o2 -le 255 -and $o3 -le 255 -and $o4 -le 255) {
            return "$o1.$o2.$o3-$o4"
        }
    }
    return $v
}

function Remove-PiiFromString {
    param(
        [AllowEmptyString()][string]$Text,
        [string[]]$ExtraLiterals = @()
    )
    if ([string]::IsNullOrEmpty($Text)) { return $Text }
    $s = $Text

    # 1. Home directory paths (Windows, JSON-escaped Windows, POSIX)
    $s = [regex]::Replace($s, '(?i)[A-Z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+[^\\/"''\s<>|:,;)\]}]+', '<REDACTED_HOME>')
    $s = [regex]::Replace($s, '(?<![A-Za-z0-9_])/(?:home|Users)/[^/"''\s<>|:,;)\]}]+', '<REDACTED_HOME>')
    $s = [regex]::Replace($s, '\\\\\\\\[A-Za-z0-9._-]{2,}\\\\[A-Za-z0-9._$-]+', '<REDACTED_UNC>')
    $s = [regex]::Replace($s, '\\\\[A-Za-z0-9._-]{2,}\\[A-Za-z0-9._$-]+', '<REDACTED_UNC>')

    # 2. Tokens, API keys, passwords
    $s = [regex]::Replace($s, '(?i)\b(Bearer\s+)(?!<REDACTED_TOKEN>)[A-Za-z0-9._~+/=-]{6,}', '$1<REDACTED_TOKEN>')
    $s = [regex]::Replace($s, '\bhf_[A-Za-z0-9]{8,}\b', '<REDACTED_TOKEN>')
    $s = [regex]::Replace($s, '\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b', '<REDACTED_TOKEN>')
    $s = [regex]::Replace($s, '\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}\b', '<REDACTED_TOKEN>')
    $s = [regex]::Replace($s, '\bAKIA[0-9A-Z]{16}\b', '<REDACTED_TOKEN>')
    $s = [regex]::Replace($s, '(?i)\b(NINJA_PASSWORD|PASSWORD|PASSWD|API_KEY|APIKEY|SECRET|ACCESS_TOKEN|AUTH_TOKEN|HF_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY|TOKEN)\b(\s*[:=]\s*["'']?)(?!<REDACTED_SECRET>)([^\s"'',;}\]]+)', '$1$2<REDACTED_SECRET>')

    # 3. Email addresses
    $s = [regex]::Replace($s, '\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', '<REDACTED_EMAIL>')

    # 4. UUIDs / GUIDs & serial key-values
    $s = [regex]::Replace($s, '\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b', '<REDACTED_UUID>')
    $s = [regex]::Replace($s, '(?i)\b(serial(?:[_\s-]*number)?|service[_\s-]*tag|asset[_\s-]*tag|bios[_\s-]*serial|uuid|guid|machine[_\s-]*id)\b(\s*[:=]\s*["'']?)(?!<REDACTED_(?:SERIAL|UUID)>)([^\s"'',;}\]]+)', '$1$2<REDACTED_SERIAL>')

    # 5. MAC addresses
    $s = [regex]::Replace($s, '\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b', '<REDACTED_MAC>')

    # 6. Non-loopback IPv4 (preserve 127.0.0.1)
    $s = [regex]::Replace($s, '(?<![.\d])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?![.\d])', {
        param($m)
        if ($m.Value -eq '127.0.0.1') { return $m.Value }
        return '<REDACTED_IP>'
    })

    # 7. Non-loopback IPv6 (preserve ::1)
    $ipv6Pattern = '(?<![0-9A-Fa-f:])(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,7}:|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}|(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}|(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}|(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}|[0-9A-Fa-f]{1,4}:(?::[0-9A-Fa-f]{1,4}){1,6}|:(?:(?::[0-9A-Fa-f]{1,4}){1,7}|:))(?![0-9A-Fa-f:])'
    $s = [regex]::Replace($s, $ipv6Pattern, {
        param($m)
        if ($m.Value -eq '::1') { return $m.Value }
        if ($m.Value -eq '::') { return $m.Value }
        return '<REDACTED_IP>'
    })

    # 8. Dynamic identity literals (longest first so paths win over bare usernames)
    $allLits = New-Object 'System.Collections.Generic.List[string]'
    foreach ($l in (Get-PiiLiterals)) { if (-not $allLits.Contains($l)) { $allLits.Add($l) } }
    foreach ($l in $ExtraLiterals) {
        if (-not [string]::IsNullOrWhiteSpace($l) -and $l.Length -ge 3 -and -not $allLits.Contains($l)) {
            $allLits.Add($l)
        }
    }
    $sorted = $allLits | Sort-Object Length -Descending
    foreach ($lit in $sorted) {
        $esc = [regex]::Escape($lit)
        if ($lit -match '[\\/]') {
            $s = [regex]::Replace($s, "(?i)$esc", '<REDACTED_HOME>')
            $escDbl = [regex]::Escape(($lit -replace '\\', '\\'))
            $s = [regex]::Replace($s, "(?i)$escDbl", '<REDACTED_HOME>')
        } else {
            $s = [regex]::Replace($s, "(?i)(?<![A-Za-z0-9])$esc(?![A-Za-z0-9])", '<REDACTED_ID>')
        }
    }
    return $s
}

function Invoke-ScrubObject {
    param(
        $Obj,
        [string[]]$ExtraLiterals = @()
    )
    if ($null -eq $Obj) { return $null }
    if ($Obj -is [string]) {
        return Remove-PiiFromString -Text $Obj -ExtraLiterals $ExtraLiterals
    }
    if ($Obj -is [System.Collections.IDictionary]) {
        $out = [ordered]@{}
        $sensitiveKeys = @('owner', 'username', 'user', 'hostname', 'computername', 'host', 'email', 'mac', 'serial', 'serial_number', 'uuid', 'machine_id')
        foreach ($k in $Obj.Keys) {
            $ks = [string]$k
            if ($ks.ToLowerInvariant() -in $sensitiveKeys -and $null -ne $Obj[$k] -and [string]$Obj[$k] -ne '') {
                $out[$ks] = '<REDACTED_ID>'
            } else {
                $out[$ks] = Invoke-ScrubObject -Obj $Obj[$k] -ExtraLiterals $ExtraLiterals
            }
        }
        return $out
    }
    if ($Obj -is [System.Collections.IEnumerable] -and -not ($Obj -is [string])) {
        $list = @()
        foreach ($item in $Obj) {
            $list += ,(Invoke-ScrubObject -Obj $item -ExtraLiterals $ExtraLiterals)
        }
        return $list
    }
    if ($Obj -is [pscustomobject]) {
        $out = [ordered]@{}
        $sensitiveKeys = @('owner', 'username', 'user', 'hostname', 'computername', 'host', 'email', 'mac', 'serial', 'serial_number', 'uuid', 'machine_id')
        foreach ($prop in $Obj.PSObject.Properties) {
            if ($prop.Name.ToLowerInvariant() -in $sensitiveKeys -and $null -ne $prop.Value -and [string]$prop.Value -ne '') {
                $out[$prop.Name] = '<REDACTED_ID>'
            } else {
                $out[$prop.Name] = Invoke-ScrubObject -Obj $prop.Value -ExtraLiterals $ExtraLiterals
            }
        }
        return $out
    }
    return $Obj
}

function Test-ZeroPiiAudit {
    param(
        [AllowEmptyString()][string]$Text,
        [string[]]$ExtraLiterals = @()
    )
    $hits = New-Object 'System.Collections.Generic.List[string]'

    if ([regex]::IsMatch($Text, '(?i)[A-Z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+(?!<REDACTED_HOME>)[^\\/"''\s<>|:,;)\]}]+')) {
        $hits.Add('WINDOWS_HOME_PATH')
    }
    if ([regex]::IsMatch($Text, '(?<![A-Za-z0-9_])/(?:home|Users)/(?!<REDACTED_HOME>)[^/"''\s<>|:,;)\]}]+')) {
        $hits.Add('POSIX_HOME_PATH')
    }
    if ([regex]::IsMatch($Text, '(?i)\bBearer\s+(?!<REDACTED_TOKEN>)[A-Za-z0-9._~+/=-]{6,}')) {
        $hits.Add('BEARER_TOKEN')
    }
    if ([regex]::IsMatch($Text, '\bhf_[A-Za-z0-9]{8,}\b')) { $hits.Add('HF_TOKEN') }
    if ([regex]::IsMatch($Text, '\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b')) { $hits.Add('API_KEY_SK') }
    if ([regex]::IsMatch($Text, '\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}\b')) { $hits.Add('GITHUB_TOKEN') }
    if ([regex]::IsMatch($Text, '\bAKIA[0-9A-Z]{16}\b')) { $hits.Add('AWS_KEY') }
    if ([regex]::IsMatch($Text, '(?i)\b(NINJA_PASSWORD|PASSWORD|PASSWD|API_KEY|APIKEY|SECRET|ACCESS_TOKEN|AUTH_TOKEN|HF_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY)\b\s*[:=]\s*["'']?(?!<REDACTED_SECRET>)[^\s"'',;}\]]+')) {
        $hits.Add('CREDENTIAL_KV')
    }
    if ([regex]::IsMatch($Text, '\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')) { $hits.Add('EMAIL') }
    if ([regex]::IsMatch($Text, '\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b')) { $hits.Add('UUID') }
    if ([regex]::IsMatch($Text, '\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b')) { $hits.Add('MAC_ADDRESS') }

    $ipv4Matches = [regex]::Matches($Text, '(?<![.\d])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?![.\d])')
    foreach ($m in $ipv4Matches) {
        if ($m.Value -ne '127.0.0.1') { $hits.Add('IPV4_ADDRESS'); break }
    }
    $ipv6Pattern = '(?<![0-9A-Fa-f:])(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,7}:|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}|(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}|(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}|(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}|[0-9A-Fa-f]{1,4}:(?::[0-9A-Fa-f]{1,4}){1,6}|:(?:(?::[0-9A-Fa-f]{1,4}){1,7}|:))(?![0-9A-Fa-f:])'
    $ipv6Matches = [regex]::Matches($Text, $ipv6Pattern)
    foreach ($m in $ipv6Matches) {
        if ($m.Value -ne '::1' -and $m.Value -ne '::') { $hits.Add('IPV6_ADDRESS'); break }
    }

    $allLits = New-Object 'System.Collections.Generic.List[string]'
    foreach ($l in (Get-PiiLiterals)) { if (-not $allLits.Contains($l)) { $allLits.Add($l) } }
    foreach ($l in $ExtraLiterals) {
        if (-not [string]::IsNullOrWhiteSpace($l) -and $l.Length -ge 3 -and -not $allLits.Contains($l)) { $allLits.Add($l) }
    }
    foreach ($lit in $allLits) {
        $esc = [regex]::Escape($lit)
        if ($lit -match '[\\/]') {
            $escDbl = [regex]::Escape(($lit -replace '\\', '\\'))
            if ([regex]::IsMatch($Text, "(?i)$esc") -or [regex]::IsMatch($Text, "(?i)$escDbl")) {
                $hits.Add('ENV_HOME_PATH'); break
            }
        } elseif ([regex]::IsMatch($Text, "(?i)(?<![A-Za-z0-9])$esc(?![A-Za-z0-9])")) {
            $hits.Add('ENV_IDENTITY_LITERAL'); break
        }
    }

    return @($hits | Select-Object -Unique)
}

# --- Self-Test Mode ---
if ($SelfTest) {
    $fakeUser = 'ZzFakeContributor99'
    $fakeHost = 'DESKTOP-FAKEHOST7'
    $planted = @"
user=$fakeUser
host=$fakeHost
win=C:\Users\$fakeUser\models\test.gguf
win_json=C:\\Users\\$fakeUser\\models\\test.gguf
posix=/home/$fakeUser/work/repo
ipv4=192.168.42.17
ipv4_pub=203.0.113.55
loopback=127.0.0.1
ipv6=fe80::1ff:fe23:4567:890a
ipv6_loop=::1
mac=AA:BB:CC:DD:EE:FF
uuid=12345678-1234-5678-9abc-def012345678
serial_number=SN99887766
email=fake.person@example.invalid
auth=Bearer abcdef1234567890
hf=hf_FakeTokenValue123456
openai=sk-FakeOpenAIKey1234567890
gh=ghp_FakeGitHubToken123456
pw=NINJA_PASSWORD=SuperSecretPass123!
"@
    $scrubbed = Remove-PiiFromString -Text $planted -ExtraLiterals @($fakeUser, $fakeHost)
    $scrubHits = @(Test-ZeroPiiAudit -Text $scrubbed -ExtraLiterals @($fakeUser, $fakeHost))
    if ($scrubHits.Count -gt 0) {
        [Console]::Error.WriteLine("SELF_TEST_FAIL: scrubber leaked categories: $($scrubHits -join ', ')")
        exit 2
    }
    if ($scrubbed -notmatch '127\.0\.0\.1' -or $scrubbed -notmatch '::1') {
        [Console]::Error.WriteLine("SELF_TEST_FAIL: loopback addresses were not preserved")
        exit 2
    }
    $leakHits = @(Test-ZeroPiiAudit -Text $planted -ExtraLiterals @($fakeUser, $fakeHost))
    if ($leakHits.Count -lt 6) {
        [Console]::Error.WriteLine("SELF_TEST_FAIL: audit failed to detect planted leaks (count=$($leakHits.Count))")
        exit 2
    }
    Write-Output "SELF_TEST_PASS: scrubber redacted all planted PII and audit caught $($leakHits.Count) categories (loopback preserved)"
    exit 0
}

# --- Hardware & Runtime Collectors ---
function Get-WindowsMemoryInfo {
    $reserveGiB = 2.0
    $ramTotal = $null
    $ramAvail = $null
    $commitLimit = $null
    $commitAvail = $null
    $pfAlloc = $null
    $pfUsed = $null

    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        if ($os.TotalVisibleMemorySize) { $ramTotal = [math]::Round(([double]$os.TotalVisibleMemorySize) / 1048576.0, 2) }
        if ($os.FreePhysicalMemory) { $ramAvail = [math]::Round(([double]$os.FreePhysicalMemory) / 1048576.0, 2) }
        if ($os.TotalVirtualMemorySize) { $commitLimit = [math]::Round(([double]$os.TotalVirtualMemorySize) / 1048576.0, 2) }
        if ($os.FreeVirtualMemory) { $commitAvail = [math]::Round(([double]$os.FreeVirtualMemory) / 1048576.0, 2) }
    } catch { }

    try {
        $pfs = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction Stop)
        if ($pfs.Count -gt 0) {
            $allocMb = 0.0
            $usedMb = 0.0
            foreach ($pf in $pfs) {
                $allocMb += [double]$pf.AllocatedBaseSize
                $usedMb += [double]$pf.CurrentUsage
            }
            $pfAlloc = [math]::Round($allocMb / 1024.0, 2)
            $pfUsed = [math]::Round($usedMb / 1024.0, 2)
        }
    } catch { }

    if ($null -eq $pfAlloc -and $null -ne $commitLimit -and $null -ne $ramTotal) {
        $pfAlloc = [math]::Round([math]::Max(0.0, $commitLimit - $ramTotal), 2)
    }
    $commitUsed = if ($null -ne $commitLimit -and $null -ne $commitAvail) {
        [math]::Round([math]::Max(0.0, $commitLimit - $commitAvail), 2)
    } else { $null }
    $headroom = if ($null -ne $commitAvail) {
        [math]::Round($commitAvail - $reserveGiB, 2)
    } else { $null }

    return [ordered]@{
        ram_total_gib = $ramTotal
        ram_avail_gib = $ramAvail
        commit_limit_gib = $commitLimit
        commit_avail_gib = $commitAvail
        commit_used_gib = $commitUsed
        pagefile_allocated_gib = $pfAlloc
        pagefile_used_gib = $pfUsed
        wddm_commit_reserve_gib = $reserveGiB
        wddm_commit_headroom_gib = $headroom
        wddm_commit_formula = 'commit_limit_gib = ram_total_gib + pagefile_allocated_gib; commit_used_gib = commit_limit_gib - commit_avail_gib; wddm_commit_headroom_gib = commit_avail_gib - wddm_commit_reserve_gib'
    }
}

function Get-DllRuntimeInfo {
    param([string[]]$DllNames)
    foreach ($dll in $DllNames) {
        $cmd = Get-Command $dll -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source)) {
            $ver = $null
            try {
                $vi = (Get-Item -LiteralPath $cmd.Source -ErrorAction Stop).VersionInfo
                $ver = Format-SafeVersion -Ver $vi.FileVersion
                if ([string]::IsNullOrWhiteSpace($ver)) { $ver = Format-SafeVersion -Ver $vi.ProductVersion }
            } catch { }
            return [ordered]@{ present = $true; library = $dll; version = $ver }
        }
        $sysPath = Join-Path $env:WINDIR "System32\$dll"
        if (Test-Path -LiteralPath $sysPath) {
            $ver = $null
            try {
                $vi = (Get-Item -LiteralPath $sysPath -ErrorAction Stop).VersionInfo
                $ver = Format-SafeVersion -Ver $vi.FileVersion
                if ([string]::IsNullOrWhiteSpace($ver)) { $ver = Format-SafeVersion -Ver $vi.ProductVersion }
            } catch { }
            return [ordered]@{ present = $true; library = $dll; version = $ver }
        }
    }
    return [ordered]@{ present = $false; library = $null; version = $null }
}

function Get-OneApiInfo {
    $root = [Environment]::GetEnvironmentVariable('ONEAPI_ROOT')
    $sycl = Get-DllRuntimeInfo -DllNames @('sycl9.dll', 'sycl8.dll', 'sycl7.dll')
    $ver = $null
    if (-not [string]::IsNullOrWhiteSpace($root) -and (Test-Path -LiteralPath $root)) {
        if ($root -match '(\d{4}\.\d+(?:\.\d+)?)') { $ver = $Matches[1] }
        elseif ($sycl.version) { $ver = $sycl.version }
        return [ordered]@{ present = $true; version = $ver; sycl_dll = $sycl.library; sycl_version = $sycl.version }
    }
    return [ordered]@{ present = [bool]$sycl.present; version = $sycl.version; sycl_dll = $sycl.library; sycl_version = $sycl.version }
}

function Convert-RegQwToUInt64 {
    param($Value)
    if ($null -eq $Value) { return $null }
    try {
        if ($Value -is [byte[]]) {
            if ($Value.Length -ge 8) { return [System.BitConverter]::ToUInt64($Value, 0) }
            if ($Value.Length -ge 4) { return [uint64][System.BitConverter]::ToUInt32($Value, 0) }
            return $null
        }
        if ($Value -is [uint64]) { return $Value }
        if ($Value -is [int64]) {
            if ($Value -ge 0) { return [uint64]$Value }
            return [System.BitConverter]::ToUInt64([System.BitConverter]::GetBytes($Value), 0)
        }
        if ($Value -is [uint32] -or $Value -is [int32]) {
            $u = [uint64][System.Convert]::ToUInt64($Value)
            return $u
        }
        $parsed = [uint64]0
        if ([uint64]::TryParse(([string]$Value).Trim(), [ref]$parsed)) { return $parsed }
    } catch { }
    return $null
}

function Get-RegistryGpuVramTable {
    $rows = @()
    $classPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    try {
        $subKeys = @(Get-ChildItem -LiteralPath $classPath -ErrorAction SilentlyContinue)
        foreach ($sk in $subKeys) {
            if ($null -eq $sk -or $sk.PSChildName -notmatch '^\d{4}$') { continue }
            try {
                $props = Get-ItemProperty -LiteralPath $sk.PSPath -ErrorAction Stop
                $qwProp = $props.PSObject.Properties['HardwareInformation.qwMemorySize']
                if ($null -eq $qwProp) { continue }
                $qwBytes = Convert-RegQwToUInt64 -Value $qwProp.Value
                if ($null -eq $qwBytes -or $qwBytes -eq 0) { continue }
                $midProp = $props.PSObject.Properties['MatchingDeviceId']
                $descProp = $props.PSObject.Properties['DriverDesc']
                $verProp = $props.PSObject.Properties['DriverVersion']
                $rows += ,([ordered]@{
                    matching_id = if ($midProp) { [string]$midProp.Value } else { '' }
                    driver_desc = if ($descProp) { [string]$descProp.Value } else { '' }
                    driver_ver  = if ($verProp) { [string]$verProp.Value } else { '' }
                    bytes       = $qwBytes
                })
            } catch { }
        }
    } catch { }
    return $rows
}

function Get-GpuList {
    $gpus = @()
    $regTable = @(Get-RegistryGpuVramTable)
    try {
        $items = @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop)
        foreach ($g in $items) {
            $vendor = $null
            $device = $null
            if ($g.PNPDeviceID -match '(?i)VEN_([0-9A-F]{4})') { $vendor = "0x$($Matches[1].ToLowerInvariant())" }
            if ($g.PNPDeviceID -match '(?i)DEV_([0-9A-F]{4})') { $device = "0x$($Matches[1].ToLowerInvariant())" }
            $pnpStr = [string]$g.PNPDeviceID
            $gName = [string]$g.Name
            $adapterRamGiB = $null
            $vramBytes = $null
            $vramSource = $null
            if ($g.AdapterRAM -and [double]$g.AdapterRAM -gt 0) {
                $adapterRamGiB = [math]::Round(([double]$g.AdapterRAM) / 1073741824.0, 2)
                $vramBytes = [uint64][double]$g.AdapterRAM
                $vramSource = 'win32_adapter_ram_u32'
            }
            $u32Capped = ($null -ne $adapterRamGiB -and [double]$g.AdapterRAM -ge 4293918720.0)
            $gDrv = [string]$g.DriverVersion
            if ($vendor -and $device -and $regTable.Count -gt 0) {
                $venHex = $vendor.Substring(2)
                $devHex = $device.Substring(2)
                $matched = $null
                foreach ($row in $regTable) {
                    $mid = $row.matching_id
                    if ($mid -and ($mid -match "(?i)VEN_${venHex}&DEV_${devHex}")) {
                        if ($pnpStr -and $mid -and ($pnpStr.IndexOf($mid, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)) {
                            $matched = $row; break
                        }
                        if (-not $matched -and ($row.driver_desc -eq $gName -or $row.driver_ver -eq $gDrv)) {
                            $matched = $row
                        }
                        if (-not $matched) { $matched = $row }
                    }
                }
                if ($null -ne $matched -and $matched.bytes -gt 0) {
                    $vramBytes = [uint64]$matched.bytes
                    $vramSource = 'registry_qwMemorySize'
                    $adapterRamGiB = [math]::Round(([double]$vramBytes) / 1073741824.0, 2)
                    $u32Capped = $false
                }
            }
            $gpus += ,([ordered]@{
                name = $gName
                vendor_id = $vendor
                device_id = $device
                driver_version = Format-SafeVersion -Ver ([string]$g.DriverVersion)
                adapter_ram_gib = $adapterRamGiB
                vram_source = $vramSource
                adapter_ram_capped_u32 = $u32Capped
            })
        }
    } catch { }
    return $gpus
}

$RepoRoot = Split-Path -Parent $PSScriptRoot

$osInfo = [ordered]@{
    platform = 'windows'
    caption = $null
    version = Format-SafeVersion -Ver ([System.Environment]::OSVersion.Version.ToString())
    build = $null
    architecture = $env:PROCESSOR_ARCHITECTURE
}
try {
    $wos = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
    $osInfo.caption = [string]$wos.Caption
    $osInfo.version = Format-SafeVersion -Ver ([string]$wos.Version)
    $osInfo.build = [string]$wos.BuildNumber
    $osInfo.architecture = [string]$wos.OSArchitecture
} catch { }

$cpuInfo = [ordered]@{
    model = $null
    physical_cores = $null
    logical_processors = [Environment]::ProcessorCount
}
try {
    $cpus = @(Get-CimInstance -ClassName Win32_Processor -ErrorAction Stop)
    if ($cpus.Count -gt 0) {
        $cpuInfo.model = ([string]$cpus[0].Name).Trim()
        $cores = 0
        $logical = 0
        foreach ($c in $cpus) {
            $cores += [int]$c.NumberOfCores
            $logical += [int]$c.NumberOfLogicalProcessors
        }
        $cpuInfo.physical_cores = $cores
        $cpuInfo.logical_processors = $logical
    }
} catch { }

$gitSha = $null
if (Get-Command git -ErrorAction SilentlyContinue) {
    try {
        $shaRaw = (& git -C $RepoRoot rev-parse --short HEAD 2>$null)
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($shaRaw)) {
            $gitSha = ([string]($shaRaw | Select-Object -First 1)).Trim()
        }
    } catch { }
}

function Find-PortableOrPathTool {
    param([string[]]$Names)
    $dirs = @($PSScriptRoot)
    try {
        $parentDir = Split-Path -Parent $PSScriptRoot
        if ($parentDir) {
            $dirs += $parentDir
            $dirs += (Join-Path $parentDir 'bin')
        }
    } catch { }
    $dirs += (Join-Path $PSScriptRoot 'bin')
    foreach ($dir in $dirs) {
        if ([string]::IsNullOrWhiteSpace($dir)) { continue }
        foreach ($name in $Names) {
            $cand = Join-Path $dir $name
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                return $cand
            }
        }
    }
    foreach ($name in $Names) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd -and $cmd.Source) { return [string]$cmd.Source }
    }
    return $null
}

$arcaneVersion = $null
$arcanePresent = $false
$arcanePath = Find-PortableOrPathTool -Names @('arcane.exe', 'b70_engine.exe', 'arcane')
if ($arcanePath) {
    $arcanePresent = $true
    try {
        $av = (& $arcanePath --version 2>$null)
        if ($LASTEXITCODE -eq 0 -and $av) {
            $arcaneVersion = ([string]($av | Select-Object -First 1)).Trim()
        }
    } catch { }
}

$b70Doctor = $null
$b70Path = Find-PortableOrPathTool -Names @('b70.exe', 'b70-cli.cmd', 'b70.cmd', 'b70')
if ($b70Path) {
    try {
        $rawDoc = (& $b70Path doctor --json 2>$null) | Out-String
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($rawDoc)) {
            $b70Doctor = $rawDoc | ConvertFrom-Json
        }
    } catch { }
}

$rawReport = [ordered]@{
    schema = 'b70.contrib_kit.v1'
    generated_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    os = $osInfo
    cpu = $cpuInfo
    memory = Get-WindowsMemoryInfo
    gpus = Get-GpuList
    runtimes = [ordered]@{
        level_zero = Get-DllRuntimeInfo -DllNames @('ze_loader.dll')
        opencl = Get-DllRuntimeInfo -DllNames @('OpenCL.dll')
        vulkan = Get-DllRuntimeInfo -DllNames @('vulkan-1.dll')
        oneapi = Get-OneApiInfo
    }
    arcane = [ordered]@{
        present = $arcanePresent
        version = $arcaneVersion
        git_short_sha = $gitSha
    }
    b70_doctor = $b70Doctor
}

$cleanReport = Invoke-ScrubObject -Obj $rawReport
$jsonText = $cleanReport | ConvertTo-Json -Depth 12

$mdLines = New-Object 'System.Collections.Generic.List[string]'
$mdLines.Add('# B70 Contributor Diagnostic Report (Zero-PII)')
$mdLines.Add('')
$mdLines.Add("- **Generated (UTC):** $($cleanReport.generated_utc)")
$mdLines.Add("- **OS:** $($cleanReport.os.caption) (version $($cleanReport.os.version), build $($cleanReport.os.build), arch $($cleanReport.os.architecture))")
$mdLines.Add("- **CPU:** $($cleanReport.cpu.model) ($($cleanReport.cpu.physical_cores) cores / $($cleanReport.cpu.logical_processors) logical)")
$mdLines.Add("- **RAM:** $($cleanReport.memory.ram_avail_gib) GiB avail / $($cleanReport.memory.ram_total_gib) GiB total")
$mdLines.Add("- **Commit / Pagefile (WDDM):** $($cleanReport.memory.commit_used_gib) / $($cleanReport.memory.commit_limit_gib) GiB (pagefile $($cleanReport.memory.pagefile_allocated_gib) GiB, headroom $($cleanReport.memory.wddm_commit_headroom_gib) GiB)")
$mdLines.Add("- **Formula:** ``$($cleanReport.memory.wddm_commit_formula)``")
$mdLines.Add("- **Arcane / Git:** present=$($cleanReport.arcane.present), version=$($cleanReport.arcane.version), git=$($cleanReport.arcane.git_short_sha)")
$mdLines.Add('')
$mdLines.Add('## GPUs')
$mdLines.Add('| Name | Vendor | Device | Driver |')
$mdLines.Add('|---|---|---|---|')
foreach ($g in $cleanReport.gpus) {
    $mdLines.Add("| $($g.name) | $($g.vendor_id) | $($g.device_id) | $($g.driver_version) |")
}
$mdLines.Add('')
$mdLines.Add('## Runtimes')
$mdLines.Add("- **Level Zero:** present=$($cleanReport.runtimes.level_zero.present) version=$($cleanReport.runtimes.level_zero.version)")
$mdLines.Add("- **OpenCL:** present=$($cleanReport.runtimes.opencl.present) version=$($cleanReport.runtimes.opencl.version)")
$mdLines.Add("- **Vulkan:** present=$($cleanReport.runtimes.vulkan.present) version=$($cleanReport.runtimes.vulkan.version)")
$mdLines.Add("- **oneAPI:** present=$($cleanReport.runtimes.oneapi.present) version=$($cleanReport.runtimes.oneapi.version)")
$mdText = ($mdLines -join "`n") + "`n"

# Fail-closed post-generation PII self-audit BEFORE writing anything to disk
$jsonHits = @(Test-ZeroPiiAudit -Text $jsonText)
$mdHits = @(Test-ZeroPiiAudit -Text $mdText)
$allHits = @($jsonHits + $mdHits | Select-Object -Unique)
if ($allHits.Count -gt 0) {
    [Console]::Error.WriteLine("PII_SELF_AUDIT_FAILED: detected unredacted categories: $($allHits -join ', ')")
    exit 2
}

if ($DryRun -or [string]::IsNullOrWhiteSpace($OutDir)) {
    Write-Output $jsonText
    exit 0
}

if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}
$jsonPath = Join-Path $OutDir 'contrib_report.json'
$mdPath = Join-Path $OutDir 'contrib_report.md'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($jsonPath, $jsonText + "`n", $utf8NoBom)
[System.IO.File]::WriteAllText($mdPath, $mdText, $utf8NoBom)
Write-Output "Wrote zero-PII diagnostic bundle: contrib_report.json, contrib_report.md"
exit 0
