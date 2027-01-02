#!/usr/bin/env python3
"""Zero-dependency Python 3 stdlib generator for a draft-only Windows 11 MSIX + winget + Scoop packaging kit.

DRAFT ONLY [STEVE APPROVAL]:
- Does NOT touch any git repository, Microsoft Store endpoint, or external URL.
- Does NOT generate certificates, private keys, tokens, or secrets.
- Flags all submission manifests and Partner Center fields with [STEVE APPROVAL] / [VERIFY_PARTNER_CENTER].
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlparse

NS_FOUNDATION = "http://schemas.microsoft.com/appx/manifest/foundation/windows10"
NS_UAP = "http://schemas.microsoft.com/appx/manifest/uap/windows10"
NS_UAP5 = "http://schemas.microsoft.com/appx/manifest/uap/windows10/5"
NS_RESCAP = "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"

ALLOWED_HOSTS = frozenset({"neural.download", "github.com"})
ALLOWED_GITHUB_PREFIX = "/steveseguin/"

MIN_WIN11_DESKTOP_VERSION = "10.0.19041.0"
MAX_VERSION_TESTED = "10.0.26100.0"

DISALLOWED_ENTRYPOINT_EXTS = (".ps1", ".psm1", ".psd1", ".vbs", ".wsf", ".bat", ".cmd", ".js")
RESERVED_WIN_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
IDENTITY_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.\-]{1,48}[A-Za-z0-9])$")
WINGET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*\.[A-Za-z0-9][A-Za-z0-9.\-]*$")
SCOOP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9\-]{0,49}$")
APP_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._\-]{0,63}$")
EXEC_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,60}\.exe$", re.IGNORECASE)
VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
PUBLISHER_DN_FORBIDDEN_RE = re.compile(r'[\x00-\x1f\x7f<>"]')


def _register_msix_namespaces() -> None:
    ET.register_namespace("", NS_FOUNDATION)
    ET.register_namespace("uap", NS_UAP)
    ET.register_namespace("uap5", NS_UAP5)
    ET.register_namespace("rescap", NS_RESCAP)


def _reject_control_chars(value: str, field_name: str, allow_newlines: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain null bytes.")
    if allow_newlines:
        cleaned = value.replace("\r", "").replace("\n", "").replace("\t", "")
        if CONTROL_CHAR_RE.search(cleaned):
            raise ValueError(f"{field_name} contains disallowed control characters.")
    else:
        if CONTROL_CHAR_RE.search(value):
            raise ValueError(f"{field_name} contains disallowed control characters.")
    return value


def validate_non_empty(value: str, field_name: str, allow_newlines: bool = False) -> str:
    _reject_control_chars(value, field_name, allow_newlines=allow_newlines)
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty.")
    return stripped


def validate_comment_safe(value: str, field_name: str) -> str:
    cleaned = validate_non_empty(value, field_name)
    if "--" in cleaned:
        raise ValueError(f"{field_name} must not contain '--' (invalid inside XML comments).")
    return cleaned


def validate_version(version: str) -> Tuple[str, str]:
    """Validate version and return (semver_3part, msix_4part)."""
    cleaned = validate_non_empty(version, "version")
    match = VERSION_RE.match(cleaned)
    if not match:
        raise ValueError(
            f"version '{cleaned}' must be MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH.REVISION."
        )
    parts = [int(p) for p in match.groups("0")]
    if any(p < 0 or p > 65535 for p in parts):
        raise ValueError("version numeric components must be between 0 and 65535.")
    if parts[3] != 0:
        # Microsoft Store reserves revision for store servicing; allow explicit nonzero only as warning-free valid MSIX.
        pass
    semver = f"{parts[0]}.{parts[1]}.{parts[2]}"
    msix_ver = f"{parts[0]}.{parts[1]}.{parts[2]}.{parts[3]}"
    return semver, msix_ver


def validate_safe_output_dir(path_str: str) -> Path:
    """Reject empty paths, null bytes, control chars, and explicit '..' traversal segments."""
    cleaned = validate_non_empty(path_str, "output_dir")
    if any(seg == ".." for seg in re.split(r"[\\/]+", cleaned)):
        raise ValueError(f"output_dir must not contain path traversal segments ('..'): {cleaned!r}")
    return Path(cleaned).expanduser()


def validate_relative_package_path(path_str: str, field_name: str, require_exe: bool = False) -> str:
    """Validate a Windows-relative path inside the MSIX package root (returns backslash form)."""
    cleaned = validate_non_empty(path_str, field_name)
    if cleaned.startswith(("/", "\\")):
        raise ValueError(f"{field_name} must be a relative path inside the package root: {cleaned!r}")
    if re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(f"{field_name} must not include a Windows drive letter: {cleaned!r}")
    segments = re.split(r"[\\/]+", cleaned)
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise ValueError(f"{field_name} contains unsafe path segment '{seg}': {cleaned!r}")
        if ":" in seg or "*" in seg or "?" in seg:
            raise ValueError(f"{field_name} contains invalid Windows path character: {cleaned!r}")
        stem = seg.split(".", 1)[0].upper()
        if stem in RESERVED_WIN_NAMES:
            raise ValueError(f"{field_name} uses reserved Windows device name '{seg}'.")
    win_path = "\\".join(segments)
    lower = win_path.lower()
    if require_exe:
        if any(lower.endswith(ext) for ext in DISALLOWED_ENTRYPOINT_EXTS):
            raise ValueError(
                f"{field_name} must be a native/managed .exe entrypoint, not script/shim '{win_path}'."
            )
        if not lower.endswith(".exe"):
            raise ValueError(f"{field_name} must end with '.exe': {cleaned!r}")
    return win_path


def validate_identity_name(name: str) -> str:
    cleaned = validate_non_empty(name, "identity_name")
    if ".." in cleaned or not IDENTITY_NAME_RE.match(cleaned):
        raise ValueError(
            f"identity_name '{cleaned}' must be 3-50 chars [A-Za-z0-9.-] without '..'."
        )
    return cleaned


def validate_publisher_cn(publisher_cn: str) -> str:
    cleaned = validate_non_empty(publisher_cn, "publisher_cn")
    if PUBLISHER_DN_FORBIDDEN_RE.search(cleaned):
        raise ValueError("publisher_cn contains forbidden characters (<, >, \", or control chars).")
    if not cleaned.startswith("CN=") or len(cleaned) <= 3:
        raise ValueError("publisher_cn must be an X.500 DN starting with 'CN=' and a non-empty value.")
    return cleaned


def validate_allowed_url(url: str, field_name: str) -> str:
    cleaned = validate_non_empty(url, field_name)
    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise ValueError(f"{field_name} must use https:// (got {parsed.scheme!r}).")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError(
            f"{field_name} host '{host}' is not in allowlist {sorted(ALLOWED_HOSTS)}."
        )
    if host == "github.com" and not parsed.path.startswith(ALLOWED_GITHUB_PREFIX):
        raise ValueError(
            f"{field_name} GitHub URL must live under 'https://github.com{ALLOWED_GITHUB_PREFIX}'."
        )
    if parsed.username or parsed.password:
        raise ValueError(f"{field_name} must not contain embedded credentials.")
    return cleaned


def _yaml_quote(value: str) -> str:
    """Safely double-quote any YAML scalar using JSON escaping (valid YAML 1.2 subset)."""
    return json.dumps(value, ensure_ascii=False)


@dataclass(frozen=True)
class KitConfig:
    """Configuration for generating the draft-only Win11 MSIX + winget + Scoop kit."""

    identity_name: str = "Arcane.Desktop"
    winget_id: str = "Arcane.Desktop"
    scoop_name: str = "arcane"
    version: str = "2.12.0"
    architecture: str = "x64"
    display_name: str = "Arcane Desktop"
    publisher_cn: str = "CN=VERIFY_PARTNER_CENTER_REPLACE_ME"
    publisher_display_name: str = "VERIFY_PARTNER_CENTER_DISPLAY_NAME"
    description: str = (
        "Fast, private local AI desktop chat with unified bundled arcane-engine "
        "(Intel Arc Battlemage bmg_g31/bmg_g21, zero Python, zero oneAPI)."
    )
    app_id: str = "ArcaneDesktop"
    executable: str = r"ArcaneDesktop.exe"
    cli_executable: str = r"arcane-engine\arcane.exe"
    cli_alias: str = "arcane.exe"
    legacy_cli_shim: str = r"arcane-engine\b70-cli.cmd"
    background_color: str = "#111827"
    store_logo: str = r"Assets\StoreLogo.png"
    square_44_logo: str = r"Assets\Square44x44Logo.png"
    square_150_logo: str = r"Assets\Square150x150Logo.png"
    wide_310_logo: str = r"Assets\Wide310x150Logo.png"
    large_tile_logo: str = r"Assets\LargeTile.png"
    splash_screen: str = r"Assets\SplashScreen.png"
    homepage_url: str = "https://neural.download"
    repo_url: str = "https://github.com/steveseguin/b70-optimization-lab"
    license_spdx: str = "MIT-0"
    min_os_version: str = MIN_WIN11_DESKTOP_VERSION
    max_os_tested: str = MAX_VERSION_TESTED
    tags: Tuple[str, ...] = field(
        default_factory=lambda: (
            "local-ai",
            "llm",
            "gguf",
            "intel-arc",
            "battlemage",
            "offline",
            "private",
        )
    )

    def validated(self) -> "KitConfig":
        semver, _ = validate_version(self.version)
        if self.architecture != "x64":
            raise ValueError(f"Unsupported architecture '{self.architecture}'; this kit targets 'x64' only.")
        identity_name = validate_identity_name(self.identity_name)
        winget_id = validate_non_empty(self.winget_id, "winget_id")
        if not WINGET_ID_RE.match(winget_id):
            raise ValueError(f"winget_id '{winget_id}' must match Publisher.Package format.")
        scoop_name = validate_non_empty(self.scoop_name, "scoop_name")
        if not SCOOP_NAME_RE.match(scoop_name):
            raise ValueError(f"scoop_name '{scoop_name}' must be lowercase [a-z0-9-].")
        app_id = validate_non_empty(self.app_id, "app_id")
        if not APP_ID_RE.match(app_id):
            raise ValueError(f"app_id '{app_id}' contains invalid characters.")
        cli_alias = validate_non_empty(self.cli_alias, "cli_alias")
        if not EXEC_ALIAS_RE.match(cli_alias):
            raise ValueError(f"cli_alias '{cli_alias}' must be a bare filename ending in .exe.")
        bg = validate_non_empty(self.background_color, "background_color")
        if not HEX_COLOR_RE.match(bg):
            raise ValueError(f"background_color '{bg}' must be #RRGGBB hex.")
        min_os_str = validate_non_empty(self.min_os_version, "min_os_version")
        max_os_str = validate_non_empty(self.max_os_tested, "max_os_tested")
        validate_version(min_os_str)
        validate_version(max_os_str)
        min_tuple = tuple(int(p) for p in min_os_str.split("."))
        if len(min_tuple) == 3:
            min_tuple = (*min_tuple, 0)
        if min_tuple < (10, 0, 19041, 0):
            raise ValueError("min_os_version must be at least 10.0.19041.0 for Win11/Desktop Bridge.")
        tags = tuple(validate_non_empty(t, "tag") for t in self.tags)
        if not tags:
            raise ValueError("tags must not be empty.")
        return KitConfig(
            identity_name=identity_name,
            winget_id=winget_id,
            scoop_name=scoop_name,
            version=semver,
            architecture=self.architecture,
            display_name=validate_non_empty(self.display_name, "display_name"),
            publisher_cn=validate_publisher_cn(self.publisher_cn),
            publisher_display_name=validate_non_empty(
                self.publisher_display_name, "publisher_display_name"
            ),
            description=validate_non_empty(self.description, "description"),
            app_id=app_id,
            executable=validate_relative_package_path(self.executable, "executable", require_exe=True),
            cli_executable=validate_relative_package_path(
                self.cli_executable, "cli_executable", require_exe=True
            ),
            cli_alias=cli_alias,
            legacy_cli_shim=validate_relative_package_path(
                self.legacy_cli_shim, "legacy_cli_shim", require_exe=False
            ),
            background_color=bg,
            store_logo=validate_relative_package_path(self.store_logo, "store_logo"),
            square_44_logo=validate_relative_package_path(self.square_44_logo, "square_44_logo"),
            square_150_logo=validate_relative_package_path(self.square_150_logo, "square_150_logo"),
            wide_310_logo=validate_relative_package_path(self.wide_310_logo, "wide_310_logo"),
            large_tile_logo=validate_relative_package_path(self.large_tile_logo, "large_tile_logo"),
            splash_screen=validate_relative_package_path(self.splash_screen, "splash_screen"),
            homepage_url=validate_allowed_url(self.homepage_url, "homepage_url").rstrip("/"),
            repo_url=validate_allowed_url(self.repo_url, "repo_url").rstrip("/"),
            license_spdx=validate_non_empty(self.license_spdx, "license_spdx"),
            min_os_version=validate_version(min_os_str)[1],
            max_os_tested=validate_version(max_os_str)[1],
            tags=tags,
        )


def render_appx_manifest(cfg: KitConfig) -> str:
    """Render a valid Win11 x64 MSIX AppxManifest.xml with proper XML escaping."""
    c = cfg.validated()
    _, msix_version = validate_version(c.version)
    _register_msix_namespaces()

    root = ET.Element(
        f"{{{NS_FOUNDATION}}}Package",
        attrib={"IgnorableNamespaces": "uap uap5 rescap"},
    )
    root.append(ET.Comment(" [STEVE APPROVAL] DRAFT ONLY — Do NOT submit to Microsoft Store until verified. "))
    root.append(
        ET.Comment(
            " [VERIFY_PARTNER_CENTER] Replace Identity/@Name, Identity/@Publisher (CN=...), "
            "Properties/PublisherDisplayName, and Assets/*.png with real Partner Center values. "
        )
    )
    root.append(
        ET.Comment(
            " Unified single portable layout: ArcaneDesktop.exe + bundled arcane-engine/ "
            "(bmg_g31/bmg_g21, zero Python/oneAPI). "
        )
    )

    ET.SubElement(
        root,
        f"{{{NS_FOUNDATION}}}Identity",
        attrib={
            "Name": c.identity_name,
            "Publisher": c.publisher_cn,
            "Version": msix_version,
            "ProcessorArchitecture": c.architecture,
        },
    )

    props = ET.SubElement(root, f"{{{NS_FOUNDATION}}}Properties")
    ET.SubElement(props, f"{{{NS_FOUNDATION}}}DisplayName").text = c.display_name
    ET.SubElement(props, f"{{{NS_FOUNDATION}}}PublisherDisplayName").text = c.publisher_display_name
    ET.SubElement(props, f"{{{NS_FOUNDATION}}}Description").text = c.description
    ET.SubElement(props, f"{{{NS_FOUNDATION}}}Logo").text = c.store_logo

    deps = ET.SubElement(root, f"{{{NS_FOUNDATION}}}Dependencies")
    ET.SubElement(
        deps,
        f"{{{NS_FOUNDATION}}}TargetDeviceFamily",
        attrib={
            "Name": "Windows.Desktop",
            "MinVersion": c.min_os_version,
            "MaxVersionTested": c.max_os_tested,
        },
    )

    resources = ET.SubElement(root, f"{{{NS_FOUNDATION}}}Resources")
    ET.SubElement(resources, f"{{{NS_FOUNDATION}}}Resource", attrib={"Language": "en-US"})

    apps = ET.SubElement(root, f"{{{NS_FOUNDATION}}}Applications")
    app = ET.SubElement(
        apps,
        f"{{{NS_FOUNDATION}}}Application",
        attrib={
            "Id": c.app_id,
            "Executable": c.executable,
            "EntryPoint": "Windows.FullTrustApplication",
        },
    )

    vis = ET.SubElement(
        app,
        f"{{{NS_UAP}}}VisualElements",
        attrib={
            "DisplayName": c.display_name,
            "Description": c.description,
            "BackgroundColor": c.background_color,
            "Square150x150Logo": c.square_150_logo,
            "Square44x44Logo": c.square_44_logo,
        },
    )
    ET.SubElement(
        vis,
        f"{{{NS_UAP}}}DefaultTile",
        attrib={
            "Wide310x150Logo": c.wide_310_logo,
            "Square310x310Logo": c.large_tile_logo,
        },
    )
    ET.SubElement(
        vis,
        f"{{{NS_UAP}}}SplashScreen",
        attrib={
            "Image": c.splash_screen,
            "BackgroundColor": c.background_color,
        },
    )

    exts = ET.SubElement(app, f"{{{NS_FOUNDATION}}}Extensions")
    alias_comment = validate_comment_safe(
        f" MSIX AppExecutionAlias requires a .exe target (not .cmd). "
        f"Legacy shim {c.legacy_cli_shim} stays inside the portable ZIP/Scoop layout. ",
        "alias_comment",
    )
    exts.append(ET.Comment(alias_comment))
    uap5_ext = ET.SubElement(
        exts,
        f"{{{NS_UAP5}}}Extension",
        attrib={
            "Category": "windows.appExecutionAlias",
            "Executable": c.cli_executable,
            "EntryPoint": "Windows.FullTrustApplication",
        },
    )
    app_exec_alias = ET.SubElement(uap5_ext, f"{{{NS_UAP5}}}AppExecutionAlias")
    ET.SubElement(app_exec_alias, f"{{{NS_UAP5}}}ExecutionAlias", attrib={"Alias": c.cli_alias})

    caps = ET.SubElement(root, f"{{{NS_FOUNDATION}}}Capabilities")
    ET.SubElement(caps, f"{{{NS_FOUNDATION}}}Capability", attrib={"Name": "internetClient"})
    caps.append(
        ET.Comment(
            " [VERIFY_PARTNER_CENTER] runFullTrust is required for Win32/Desktop Bridge bundled arcane-engine/. "
        )
    )
    ET.SubElement(caps, f"{{{NS_RESCAP}}}Capability", attrib={"Name": "runFullTrust"})

    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    xml_text = '<?xml version="1.0" encoding="utf-8"?>\n' + body + "\n"

    # Self-verify well-formed XML before returning.
    ET.fromstring(xml_text)
    return xml_text


def render_azure_signing_metadata_template() -> str:
    """Render a zero-secret Azure Artifact Signing /dmdf JSON template (4 Dlib fields only)."""
    payload = {
        "Endpoint": "REPLACE_WITH_AZURE_REGION_ENDPOINT",
        "CodeSigningAccountName": "REPLACE_WITH_SIGNING_ACCOUNT_NAME",
        "CertificateProfileName": "REPLACE_WITH_CERT_PROFILE_NAME",
        "CorrelationId": "DRAFT-ONLY-STEVE-APPROVAL-arcane-msix",
    }
    return json.dumps(payload, indent=2) + "\n"


def render_build_msix_ps1() -> str:
    """Render local PowerShell packaging helper using MakeAppx.exe + optional Azure Artifact Signing."""
    return r'''#Requires -Version 5.1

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
'''


def render_verify_msix_ps1() -> str:
    """Render local read-only MSIX verifier script."""
    return r'''#Requires -Version 5.1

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
'''


def render_winget_manifests(cfg: KitConfig) -> Dict[str, str]:
    """Render draft-only winget-pkgs v1.6.0 YAML manifests (MSIX primary, NO .ps1)."""
    c = cfg.validated()
    semver, msix_ver = validate_version(c.version)
    first_char = c.winget_id[0].lower()
    owner, pkg = c.winget_id.split(".", 1)
    pkg_parts = pkg.split(".")
    base = f"winget/manifests/{first_char}/{owner}/{'/'.join(pkg_parts)}/{semver}"

    msix_url = validate_allowed_url(
        f"{c.repo_url}/releases/download/v{semver}/ArcaneDesktop_{msix_ver}_{c.architecture}.msix",
        "winget_msix_url",
    )
    zip_url = validate_allowed_url(
        f"{c.repo_url}/releases/download/v{semver}/ArcaneDesktop-{semver}-win-{c.architecture}-portable.zip",
        "winget_zip_url",
    )
    issues_url = validate_allowed_url(f"{c.repo_url}/issues", "support_url")

    version_yaml = "\n".join(
        [
            "# DRAFT ONLY [STEVE APPROVAL] — Do NOT submit to microsoft/winget-pkgs until signed release exists.",
            "# Schema: winget-pkgs v1.6.0 (MSIX/MSI/APPX/EXE/ZIP only — NO .ps1 script installers allowed!)",
            "# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.1.6.0.schema.json",
            f"PackageIdentifier: {_yaml_quote(c.winget_id)}",
            f"PackageVersion: {_yaml_quote(semver)}",
            "DefaultLocale: en-US",
            "ManifestType: version",
            "ManifestVersion: 1.6.0",
            "",
        ]
    )

    installer_yaml = "\n".join(
        [
            "# DRAFT ONLY [STEVE APPROVAL] — Do NOT submit unfinished placeholder hashes to winget-pkgs.",
            "# winget-pkgs accepts MSIX/MSI/APPX/EXE (and ZIP w/ nested portable binary) — NEVER .ps1 scripts!",
            "# Replace PLACEHOLDER_SHA256_* and VERIFY_PARTNER_CENTER_* via `winget hash -m <signed.msix>`.",
            "# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.1.6.0.schema.json",
            f"PackageIdentifier: {_yaml_quote(c.winget_id)}",
            f"PackageVersion: {_yaml_quote(semver)}",
            "Platform:",
            "  - Windows.Desktop",
            f"MinimumOSVersion: {_yaml_quote(c.min_os_version)}",
            "InstallerType: msix",
            "Scope: user",
            "InstallModes:",
            "  - interactive",
            "  - silent",
            "UpgradeBehavior: install",
            "# ReleaseDate: YYYY-MM-DD  # [STEVE APPROVAL] Uncomment and set exact release date",
            "Installers:",
            f"  - Architecture: {_yaml_quote(c.architecture)}",
            f"    InstallerUrl: {_yaml_quote(msix_url)}",
            '    InstallerSha256: "PLACEHOLDER_SHA256_REPLACE_WITH_64_HEX_CHARS"',
            '    SignatureSha256: "PLACEHOLDER_SIGNATURE_SHA256_REPLACE_WITH_64_HEX_CHARS"',
            '    PackageFamilyName: "VERIFY_PARTNER_CENTER_PACKAGE_FAMILY_NAME"',
            "#",
            "# Optional alternative manifest variant (separate submission ONLY if shipping portable ZIP instead of MSIX):",
            "# InstallerType: zip",
            "# NestedInstallerType: portable",
            "# NestedInstallerFiles:",
            f"#   - RelativeFilePath: {_yaml_quote(c.executable)}",
            "#     PortableCommandAlias: arcane-desktop",
            f"#   - RelativeFilePath: {_yaml_quote(c.cli_executable)}",
            "#     PortableCommandAlias: arcane",
            f"# InstallerUrl: {_yaml_quote(zip_url)}",
            '# InstallerSha256: "PLACEHOLDER_SHA256_REPLACE_WITH_64_HEX_CHARS"',
            "ManifestType: installer",
            "ManifestVersion: 1.6.0",
            "",
        ]
    )

    tags_lines = [f"  - {_yaml_quote(t)}" for t in c.tags]
    locale_yaml = "\n".join(
        [
            "# DRAFT ONLY [STEVE APPROVAL] — Verify Publisher, URLs, License SPDX, and copy before submitting.",
            "# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.1.6.0.schema.json",
            f"PackageIdentifier: {_yaml_quote(c.winget_id)}",
            f"PackageVersion: {_yaml_quote(semver)}",
            "PackageLocale: en-US",
            f"Publisher: {_yaml_quote(c.publisher_display_name)}",
            f"PublisherUrl: {_yaml_quote(c.homepage_url)}",
            f"PublisherSupportUrl: {_yaml_quote(issues_url)}",
            f"PackageName: {_yaml_quote(c.display_name)}",
            f"PackageUrl: {_yaml_quote(c.homepage_url)}",
            f"License: {_yaml_quote(c.license_spdx)}  # [VERIFY] Confirm desktop + bundled engine SPDX license",
            'ShortDescription: "Fast, private local AI desktop chat with bundled Intel Arc Battlemage engine (zero Python, zero Docker)."',
            f"Description: {_yaml_quote(c.description)}",
            "Tags:",
            *tags_lines,
            "ManifestType: defaultLocale",
            "ManifestVersion: 1.6.0",
            "",
        ]
    )

    return {
        f"{base}/{c.winget_id}.yaml": version_yaml,
        f"{base}/{c.winget_id}.installer.yaml": installer_yaml,
        f"{base}/{c.winget_id}.locale.en-US.yaml": locale_yaml,
    }


def render_scoop_manifest(cfg: KitConfig) -> str:
    """Render draft-only Scoop bucket JSON manifest with explicit placeholder SHA-256 and [STEVE APPROVAL]."""
    c = cfg.validated()
    semver, _ = validate_version(c.version)
    zip_url = validate_allowed_url(
        f"{c.repo_url}/releases/download/v{semver}/ArcaneDesktop-{semver}-win-{c.architecture}-portable.zip",
        "scoop_zip_url",
    )
    manifest = {
        "##": [
            "DRAFT ONLY [STEVE APPROVAL] — Do NOT publish or submit until real signed release URL and SHA-256 are verified.",
            "Unified single portable ZIP layout: ArcaneDesktop.exe + bundled arcane-engine/ (bmg_g31/bmg_g21, zero Python/oneAPI).",
            "[VERIFY] Confirm exact license SPDX identifier and persistent data directories before publishing.",
        ],
        "version": semver,
        "description": c.description,
        "homepage": c.homepage_url,
        "license": c.license_spdx,
        "architecture": {
            "64bit": {
                "url": zip_url,
                "hash": "PLACEHOLDER_SHA256_REPLACE_WITH_64_HEX_CHARS",
            }
        },
        "bin": [
            [c.cli_executable, c.cli_alias.removesuffix(".exe")],
            [c.legacy_cli_shim, "b70-cli"],
        ],
        "shortcuts": [[c.executable, c.display_name]],
        "notes": [
            "[STEVE APPROVAL] DRAFT ONLY: Replace PLACEHOLDER_SHA256_REPLACE_WITH_64_HEX_CHARS before publishing.",
            "No Python, no Docker, no oneAPI installer required — bundled arcane-engine/ runs locally on Intel Arc Battlemage.",
            f"Legacy CLI compatibility shim included at {c.legacy_cli_shim}.",
        ],
    }
    return json.dumps(manifest, indent=2) + "\n"


def render_packaging_guide(cfg: KitConfig) -> str:
    """Render operator-facing PACKAGING_GUIDE.md explaining the signing & distribution path."""
    c = cfg.validated()
    semver, msix_ver = validate_version(c.version)
    return f"""# Windows 11 MSIX + winget + Scoop Packaging Guide

> **DRAFT ONLY — `[STEVE APPROVAL]` REQUIRED.**
> Nothing in this kit touches a git repository, submits to Microsoft Partner Center, opens a `winget-pkgs` PR, or publishes a Scoop bucket. Replace every `PLACEHOLDER_*` and `[VERIFY_PARTNER_CENTER]` marker and obtain Steve's explicit approval before any external release or submission.

---

## 1. Recommended Signing & Distribution Pair (Verified Nov 10, 2026 Docs)

Source context: Microsoft Learn `code-signing-options` (updated Nov 10, 2026) and `microsoft/winget-pkgs` requirements.

| Channel | Approx. Cost | SmartScreen / SAC | Role for Arcane Desktop | Key Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **Microsoft Store (MSIX)** | **$0** | **Zero warnings** (Microsoft re-signs) + auto-updates | **Primary beginner channel** (`{c.display_name}`) | `[VERIFY]` Partner Center individual vs organization terms & bundling local native GPU DLLs. |
| **Azure Artifact Signing** *(formerly Trusted Signing)* | **~$9.99/mo** | Reputation builds across signed releases | **Direct `.exe` / portable ZIP / MCP channel** | Individuals: **US & Canada only**; orgs: US/CA/EU/UK. `[UNVERIFIED]` Dec 10, 2026 blog cites 5,000 sigs/mo Basic cap — verify official Azure pricing page at signup. |
| **SignPath Foundation** | $0 | OV-equivalent reputation build | Fallback only | Bundled upstream DLL caveat (`ze_loader.dll`, runtime/oneAPI/Python DLLs — `casadi#4305` `[UNVERIFIED]`); check terms before relying on it for `arcane-engine/`. |
| **Traditional OV Cert** | $150–$300/yr | Same reputation path as Azure | Only if ineligible for Azure | Requires hardware security module / token since June 2023. |
| **EV Cert** | **$400+/yr** | **Same as OV since 2024 — NO SmartScreen bypass** | **SKIP / DO NOT BUY** | Microsoft explicitly stopped recommending EV certs for SmartScreen bypass. |
| **`winget-pkgs`** | $0 | Inherits installer signature | Primary Windows dev CLI/app channel | Accepts **MSIX / MSI / APPX / EXE** (and ZIP nested portable) **only — NO `.ps1` script installers.** |
| **`Scoop`** | $0 | SHA-256 hash-verified portable | Power-user portable ZIP channel | Great fit for the unified zero-Python portable ZIP. |

### Why EV Certs Are Skipped
EV code-signing certificates cost **$400+/yr** and no longer grant instant Microsoft Defender SmartScreen bypass (removed in 2024). Using **Microsoft Store MSIX ($0)** for Store installs plus **Azure Artifact Signing (~$9.99/mo)** for direct downloads gives better UX at a fraction of the cost with zero physical token shipping delays.

### SignPath Foundation Bundled-DLL Caveat
Do not assume free SignPath Foundation signing covers `arcane-engine/` third-party/upstream runtime DLLs. Upstream-binary bundling restrictions (referenced via `casadi#4305` `[UNVERIFIED]`) must be checked directly against SignPath Foundation terms before depending on it.

---

## 2. Unified Single Portable Package Layout

Stage the following layout before running `build_msix.ps1`:

```text
stage\\
  AppxManifest.xml
  {c.executable}
  Assets\\
    StoreLogo.png            (50x50   — [VERIFY_PARTNER_CENTER] real PNG required)
    Square44x44Logo.png      (44x44   — plus targetsize/scale variants as needed)
    Square150x150Logo.png    (150x150)
    Wide310x150Logo.png      (310x150)
    LargeTile.png            (310x310)
    SplashScreen.png         (620x300)
  arcane-engine\\
    arcane.exe               (unified CLI entrypoint; zero Python / zero oneAPI)
    b70-cli.cmd              (legacy shim — portable ZIP / Scoop only)
    ...                      (bmg_g31 / bmg_g21 runtime binaries & DLLs)
```

- **AppExecutionAlias note:** MSIX `uap5:ExecutionAlias` requires a `.exe` target (`{c.cli_alias}` -> `{c.cli_executable}`), **not** `.cmd`. Legacy `{c.legacy_cli_shim}` compatibility remains available inside the portable ZIP / Scoop layout (`bin` entry).
- **Zero `.ps1` inside MSIX:** Both `build_msix.ps1` and `verify_msix.ps1` reject PowerShell script files inside the staged package and reject any script entrypoints in `AppxManifest.xml`.

---

## 3. Microsoft Partner Center Checklist (`[VERIFY_PARTNER_CENTER]`)

- [ ] `[VERIFY]` Confirm individual (non-business) vs organization Partner Center account eligibility.
- [ ] `[VERIFY]` Reserve product display name (`{c.display_name}`) and copy exact:
  - `Identity/@Name` (currently `{c.identity_name}`)
  - `Identity/@Publisher` DN (currently `{c.publisher_cn}`)
  - `Properties/PublisherDisplayName` (currently `{c.publisher_display_name}`)
  - `PackageFamilyName` (needed for `winget-pkgs` MSIX manifest)
- [ ] `[VERIFY]` Provide clear restricted-capability justification for `runFullTrust` (desktop AI chat launching local bundled `arcane-engine/`).
- [ ] `[VERIFY]` Confirm Store certification policy allows bundling native local GPU inference binaries (`arcane-engine/`).
- [ ] `[VERIFY]` Replace all 6 draft PNG asset references in `Assets/` with real, crisp logos (no placeholder graphics).
- [ ] `[VERIFY]` Ensure `Identity/@Version` uses 4-part `{msix_ver}` (revision `0` for Microsoft Store submissions).
- [ ] `[VERIFY]` Complete privacy policy URL, IARC age rating, and offline-first data declaration.
- [ ] `[VERIFY]` Run Windows App Certification Kit (WACK) locally on a clean Windows 11 Home VM and confirm `<3 min` to first reply with zero SmartScreen blocks.

---

## 4. Local Draft Build & Verify Commands (Windows 11)

> **Stock Windows 11 PowerShell 5.1 note:** Default execution policy is `Restricted` (unsigned local scripts). Invoke draft scripts per-process without changing system policy: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build_msix.ps1 ...`

```powershell
# 1. Regenerate draft kit files (Python 3 stdlib only, zero external deps)
python gen_msix_kit.py --output-dir .\\out --version {semver}

# 2. Dry-run packaging check
.\\build_msix.ps1 -StageDir .\\stage -OutputMsix .\\dist\\ArcaneDesktop_{msix_ver}_x64.msix -DryRun

# 3. Build unsigned local draft MSIX + SHA-256 sidecar
.\\build_msix.ps1 -StageDir .\\stage -OutputMsix .\\dist\\ArcaneDesktop_{msix_ver}_x64.msix

# 4. Verify draft MSIX locally (no network)
.\\verify_msix.ps1 -MsixPath .\\dist\\ArcaneDesktop_{msix_ver}_x64.msix -AllowMissingHash

# 5. Optional direct-download signing via Azure Artifact Signing (after Entra ID login / OIDC setup)
# Copy azure-artifact-signing-metadata.template.json locally and replace REPLACE_WITH_* fields.
# Keep strictly to the 4 Dlib fields (Endpoint, CodeSigningAccountName, CertificateProfileName, CorrelationId) — zero secrets.
.\\build_msix.ps1 -StageDir .\\stage -OutputMsix .\\dist\\ArcaneDesktop_{msix_ver}_x64.msix `
  -SignWithAzureArtifactSigning `
  -AzureSigningMetadataPath .\\local\\azure-signing-metadata.json `
  -TimestampUrl "<azure-rfc3161-timestamp-url>" `
  -DlibPath "C:\\path\\to\\Azure.CodeSigning.Dlib.dll"

# 6. Strict release gate check before asking Steve for submission approval
.\\verify_msix.ps1 -MsixPath .\\dist\\ArcaneDesktop_{msix_ver}_x64.msix `
  -ExpectedSha256 <64-hex-sha256> -RequireSigned -ReleaseCheck
```

---

## 5. `winget-pkgs` & `Scoop` Draft Rules (`[STEVE APPROVAL]`)

- **`winget-pkgs` v1.6.0 manifests (`winget/manifests/...`):**
  - Strictly **NO `.ps1`** scripts! Primary manifest uses `InstallerType: msix`; optional commented snippet shows `InstallerType: zip` + `NestedInstallerType: portable`.
  - Compute real hashes locally on Windows (`winget hash -m <signed.msix>` or `Get-FileHash -Algorithm SHA256`) and replace `PLACEHOLDER_SHA256_*`, `PLACEHOLDER_SIGNATURE_SHA256_*`, and `VERIFY_PARTNER_CENTER_PACKAGE_FAMILY_NAME`.
- **`Scoop` bucket manifest (`scoop/bucket/{c.scoop_name}.json`):**
  - Targets the unified zero-Python portable ZIP on `github.com/steveseguin/...` or `neural.download`.
  - Replace `PLACEHOLDER_SHA256_REPLACE_WITH_64_HEX_CHARS`, confirm SPDX license (`{c.license_spdx}` `[VERIFY]`), and test `scoop install` locally before any bucket submission.
- **External approval gate:** Do NOT open PRs to `microsoft/winget-pkgs`, publish a Scoop bucket, upload to Partner Center, or cut a GitHub Release without Steve's explicit approval.

---

## 6. Open Verification Items

| Item | Status | Action Before Submission |
| :--- | :--- | :--- |
| Partner Center Publisher DN & PackageFamilyName | `[VERIFY_PARTNER_CENTER]` | Copy verbatim from Partner Center product identity page. |
| Store individual account & native GPU binary rules | `[VERIFY]` | Confirm current Store certification policies. |
| Azure Artifact Signing Basic tier cap (5,000 sigs/mo) | `[UNVERIFIED]` | Check official Azure pricing page at signup. |
| SignPath Foundation upstream DLL exclusion (`casadi#4305`) | `[UNVERIFIED]` | Review SignPath terms if ever used as fallback. |
| `Arcane Desktop` + bundled engine SPDX license string | `[VERIFY]` | Confirm `{c.license_spdx}` covers all distributed binaries. |
"""


def generate_kit(output_dir: str | Path, cfg: KitConfig | None = None) -> List[Path]:
    """Generate the complete draft-only packaging kit into output_dir and return written paths."""
    out_root = validate_safe_output_dir(str(output_dir))
    config = (cfg or KitConfig()).validated()

    files: Dict[str, str] = {
        "AppxManifest.xml": render_appx_manifest(config),
        "azure-artifact-signing-metadata.template.json": render_azure_signing_metadata_template(),
        "build_msix.ps1": render_build_msix_ps1(),
        "verify_msix.ps1": render_verify_msix_ps1(),
        f"scoop/bucket/{config.scoop_name}.json": render_scoop_manifest(config),
        "PACKAGING_GUIDE.md": render_packaging_guide(config),
    }
    files.update(render_winget_manifests(config))

    written: List[Path] = []
    for rel_path, content in sorted(files.items()):
        # Double-check generated relative paths cannot escape out_root.
        if any(seg == ".." for seg in rel_path.split("/")):
            raise ValueError(f"Refusing internal path traversal: {rel_path}")
        dest = out_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8", newline="\n")
        written.append(dest)
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a strictly local, draft-only [STEVE APPROVAL] Windows 11 MSIX + "
            "winget + Scoop packaging kit (Python 3 stdlib only)."
        )
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for generated draft kit files (traversal rejected).",
    )
    parser.add_argument("--version", default="2.12.0", help="Draft version (MAJOR.MINOR.PATCH).")
    parser.add_argument("--identity-name", default="Arcane.Desktop", help="MSIX Identity/@Name placeholder.")
    parser.add_argument("--winget-id", default="Arcane.Desktop", help="winget PackageIdentifier.")
    parser.add_argument("--scoop-name", default="arcane", help="Scoop manifest filename stem.")
    parser.add_argument("--display-name", default="Arcane Desktop", help="App display name.")
    parser.add_argument(
        "--publisher-cn",
        default="CN=VERIFY_PARTNER_CENTER_REPLACE_ME",
        help="Explicit placeholder Publisher DN (CN=...).",
    )
    parser.add_argument(
        "--publisher-display-name",
        default="VERIFY_PARTNER_CENTER_DISPLAY_NAME",
        help="PublisherDisplayName placeholder.",
    )
    parser.add_argument(
        "--executable",
        default=r"ArcaneDesktop.exe",
        help="Package-relative GUI executable path (.exe only).",
    )
    parser.add_argument(
        "--cli-executable",
        default=r"arcane-engine\arcane.exe",
        help="Package-relative CLI executable path (.exe only).",
    )
    parser.add_argument(
        "--cli-alias",
        default="arcane.exe",
        help="MSIX AppExecutionAlias (.exe only).",
    )
    parser.add_argument(
        "--homepage-url",
        default="https://neural.download",
        help="Homepage URL (allowlist: neural.download or github.com/steveseguin/*).",
    )
    parser.add_argument(
        "--repo-url",
        default="https://github.com/steveseguin/b70-optimization-lab",
        help="Repository URL (allowlist: github.com/steveseguin/*).",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = KitConfig(
        identity_name=args.identity_name,
        winget_id=args.winget_id,
        scoop_name=args.scoop_name,
        version=args.version,
        display_name=args.display_name,
        publisher_cn=args.publisher_cn,
        publisher_display_name=args.publisher_display_name,
        executable=args.executable,
        cli_executable=args.cli_executable,
        cli_alias=args.cli_alias,
        homepage_url=args.homepage_url,
        repo_url=args.repo_url,
    )
    written = generate_kit(args.output_dir, cfg)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
