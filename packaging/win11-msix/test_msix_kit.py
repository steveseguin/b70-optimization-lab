#!/usr/bin/env python3
"""Unit tests for gen_msix_kit.py (Windows 11 MSIX + winget + Scoop draft packaging kit)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import gen_msix_kit as gmk  # noqa: E402

NS = {
    "ns": gmk.NS_FOUNDATION,
    "uap": gmk.NS_UAP,
    "uap5": gmk.NS_UAP5,
    "rescap": gmk.NS_RESCAP,
}


def _parse_simple_yaml(text: str) -> dict:
    """Minimal zero-dependency parser for the flat/list winget v1.6.0 YAML subset."""
    data: dict = {}
    current_key = None
    in_installers = False
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not raw_line.startswith(" ") and ":" in line:
            key, rest = line.split(":", 1)
            key = key.strip()
            val = rest.split("  #", 1)[0].strip()
            if key == "Installers":
                data[key] = []
                current_key = key
                in_installers = True
            elif val == "":
                data[key] = []
                current_key = key
                in_installers = False
            else:
                data[key] = json.loads(val) if val.startswith('"') else val
                current_key = key
                in_installers = False
        elif in_installers and current_key == "Installers":
            stripped = line.strip()
            if stripped.startswith("- "):
                item_key, item_val = stripped[2:].split(":", 1)
                val = item_val.strip()
                data["Installers"].append(
                    {item_key.strip(): json.loads(val) if val.startswith('"') else val}
                )
            elif ":" in stripped and data["Installers"]:
                item_key, item_val = stripped.split(":", 1)
                val = item_val.strip()
                data["Installers"][-1][item_key.strip()] = (
                    json.loads(val) if val.startswith('"') else val
                )
        elif current_key and isinstance(data.get(current_key), list):
            stripped = line.strip()
            if stripped.startswith("- "):
                val = stripped[2:].strip()
                data[current_key].append(json.loads(val) if val.startswith('"') else val)
    return data


def _extract_urls(text: str) -> list[str]:
    return re.findall(r"https?://[^\s\"'>)\]]+", text)


class TestMsixKit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self._tmp.name) / "kit_out"
        self.written = gmk.generate_kit(self.out_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_generates_expected_file_tree(self) -> None:
        rel_paths = {p.relative_to(self.out_dir).as_posix() for p in self.written}
        expected = {
            "AppxManifest.xml",
            "azure-artifact-signing-metadata.template.json",
            "build_msix.ps1",
            "verify_msix.ps1",
            "PACKAGING_GUIDE.md",
            "scoop/bucket/arcane.json",
            "winget/manifests/a/Arcane/Desktop/2.12.0/Arcane.Desktop.yaml",
            "winget/manifests/a/Arcane/Desktop/2.12.0/Arcane.Desktop.installer.yaml",
            "winget/manifests/a/Arcane/Desktop/2.12.0/Arcane.Desktop.locale.en-US.yaml",
        }
        self.assertEqual(rel_paths, expected)

    def test_appx_manifest_namespaces_and_required_elements(self) -> None:
        xml_path = self.out_dir / "AppxManifest.xml"
        raw = xml_path.read_text(encoding="utf-8")
        self.assertIn("[STEVE APPROVAL]", raw)
        self.assertIn("[VERIFY_PARTNER_CENTER]", raw)
        self.assertIn(f'xmlns="{gmk.NS_FOUNDATION}"', raw)
        self.assertIn(f'xmlns:uap="{gmk.NS_UAP}"', raw)
        self.assertIn(f'xmlns:uap5="{gmk.NS_UAP5}"', raw)
        self.assertIn(f'xmlns:rescap="{gmk.NS_RESCAP}"', raw)
        self.assertIn("b70-cli.cmd", raw)

        root = ET.fromstring(raw)
        self.assertEqual(root.tag, f"{{{gmk.NS_FOUNDATION}}}Package")
        self.assertEqual(root.attrib.get("IgnorableNamespaces"), "uap uap5 rescap")

        identity = root.find("ns:Identity", NS)
        self.assertIsNotNone(identity)
        assert identity is not None
        self.assertEqual(identity.attrib["ProcessorArchitecture"], "x64")
        self.assertEqual(identity.attrib["Version"], "2.12.0.0")
        self.assertTrue(identity.attrib["Publisher"].startswith("CN="))
        self.assertIn("VERIFY_PARTNER_CENTER", identity.attrib["Publisher"])

        props = root.find("ns:Properties", NS)
        self.assertIsNotNone(props)
        assert props is not None
        self.assertEqual(props.findtext("ns:DisplayName", namespaces=NS), "Arcane Desktop")
        self.assertIn("VERIFY_PARTNER_CENTER", props.findtext("ns:PublisherDisplayName", namespaces=NS) or "")
        self.assertTrue((props.findtext("ns:Logo", namespaces=NS) or "").endswith(".png"))

        tdf = root.find("ns:Dependencies/ns:TargetDeviceFamily", NS)
        self.assertIsNotNone(tdf)
        assert tdf is not None
        self.assertEqual(tdf.attrib["Name"], "Windows.Desktop")
        self.assertEqual(tdf.attrib["MinVersion"], "10.0.19041.0")

        cap = root.find("ns:Capabilities/rescap:Capability[@Name='runFullTrust']", NS)
        self.assertIsNotNone(cap)

        app = root.find("ns:Applications/ns:Application", NS)
        self.assertIsNotNone(app)
        assert app is not None
        self.assertEqual(app.attrib["Executable"], "ArcaneDesktop.exe")
        self.assertEqual(app.attrib["EntryPoint"], "Windows.FullTrustApplication")

        vis = app.find("uap:VisualElements", NS)
        self.assertIsNotNone(vis)
        assert vis is not None
        self.assertEqual(vis.attrib["DisplayName"], "Arcane Desktop")

        alias = app.find(
            "ns:Extensions/uap5:Extension[@Category='windows.appExecutionAlias']"
            "/uap5:AppExecutionAlias/uap5:ExecutionAlias",
            NS,
        )
        self.assertIsNotNone(alias)
        assert alias is not None
        self.assertEqual(alias.attrib["Alias"], "arcane.exe")

        ext = app.find("ns:Extensions/uap5:Extension[@Category='windows.appExecutionAlias']", NS)
        self.assertIsNotNone(ext)
        assert ext is not None
        self.assertEqual(ext.attrib["Executable"], r"arcane-engine\arcane.exe")

    def test_appx_manifest_escapes_xml_injection_attempts(self) -> None:
        evil_name = 'Arcane" /><Injected x="1'
        evil_desc = '<script>alert(1)</script> & "quotes" <tag>'
        evil_pub_disp = 'Steve & Co <"Test">'
        cfg = gmk.KitConfig(
            display_name=evil_name,
            description=evil_desc,
            publisher_display_name=evil_pub_disp,
        )
        xml_text = gmk.render_appx_manifest(cfg)
        root = ET.fromstring(xml_text)

        self.assertIsNone(root.find(".//Injected"))
        self.assertIsNone(root.find(".//script"))
        self.assertIsNone(root.find(".//tag"))

        props = root.find("ns:Properties", NS)
        assert props is not None
        self.assertEqual(props.findtext("ns:DisplayName", namespaces=NS), evil_name)
        self.assertEqual(props.findtext("ns:Description", namespaces=NS), evil_desc)
        self.assertEqual(props.findtext("ns:PublisherDisplayName", namespaces=NS), evil_pub_disp)

        vis = root.find("ns:Applications/ns:Application/uap:VisualElements", NS)
        assert vis is not None
        self.assertEqual(vis.attrib["DisplayName"], evil_name)
        self.assertEqual(vis.attrib["Description"], evil_desc)

    def test_appx_manifest_rejects_bad_publisher_and_entrypoints(self) -> None:
        for bad_pub in ("", "Org=NoCN", "CN=", 'CN=Bad" /><X/>', "CN=Bad\nLine"):
            with self.assertRaises(ValueError, msg=f"Should reject publisher {bad_pub!r}"):
                gmk.render_appx_manifest(gmk.KitConfig(publisher_cn=bad_pub))

        for bad_exe in (
            "install.ps1",
            r"arcane-engine\run.psm1",
            r"arcane-engine\cli.cmd",
            r"..\escape\app.exe",
            r"C:\abs\app.exe",
            "/abs/app.exe",
            "CON.exe",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject executable {bad_exe!r}"):
                gmk.render_appx_manifest(gmk.KitConfig(executable=bad_exe))

        with self.assertRaises(ValueError):
            gmk.render_appx_manifest(gmk.KitConfig(cli_alias="b70-cli.cmd"))

        with self.assertRaises(ValueError):
            gmk.render_appx_manifest(gmk.KitConfig(architecture="arm64"))

    def test_winget_manifests_v160_schema_and_no_ps1(self) -> None:
        base = self.out_dir / "winget/manifests/a/Arcane/Desktop/2.12.0"
        ver_text = (base / "Arcane.Desktop.yaml").read_text(encoding="utf-8")
        inst_text = (base / "Arcane.Desktop.installer.yaml").read_text(encoding="utf-8")
        loc_text = (base / "Arcane.Desktop.locale.en-US.yaml").read_text(encoding="utf-8")

        for text in (ver_text, inst_text, loc_text):
            self.assertIn("[STEVE APPROVAL]", text)

        ver = _parse_simple_yaml(ver_text)
        self.assertEqual(ver["ManifestType"], "version")
        self.assertEqual(ver["ManifestVersion"], "1.6.0")
        self.assertEqual(ver["PackageIdentifier"], "Arcane.Desktop")
        self.assertEqual(ver["PackageVersion"], "2.12.0")
        self.assertEqual(ver["DefaultLocale"], "en-US")

        inst = _parse_simple_yaml(inst_text)
        self.assertEqual(inst["ManifestType"], "installer")
        self.assertEqual(inst["ManifestVersion"], "1.6.0")
        self.assertEqual(inst["InstallerType"], "msix")
        self.assertNotIn(inst["InstallerType"].lower(), {"script", "ps1", "powershell"})
        self.assertEqual(inst["MinimumOSVersion"], "10.0.19041.0")
        self.assertEqual(len(inst["Installers"]), 1)
        item = inst["Installers"][0]
        self.assertEqual(item["Architecture"], "x64")
        self.assertIn("PLACEHOLDER_SHA256", item["InstallerSha256"])
        self.assertIn("PLACEHOLDER_SIGNATURE_SHA256", item["SignatureSha256"])
        self.assertIn("VERIFY_PARTNER_CENTER", item["PackageFamilyName"])
        self.assertFalse(item["InstallerUrl"].lower().endswith(".ps1"))

        loc = _parse_simple_yaml(loc_text)
        self.assertEqual(loc["ManifestType"], "defaultLocale")
        self.assertEqual(loc["ManifestVersion"], "1.6.0")
        self.assertEqual(loc["PackageLocale"], "en-US")
        self.assertEqual(loc["PackageName"], "Arcane Desktop")
        self.assertIn("VERIFY_PARTNER_CENTER", loc["Publisher"])
        self.assertIn("gguf", loc["Tags"])

        # Ensure zero non-schema external URLs in manifests
        for text in (ver_text, inst_text, loc_text):
            for url in _extract_urls(text):
                parsed = urlparse(url)
                host = (parsed.hostname or "").lower()
                if host == "aka.ms":
                    self.assertIn("winget-manifest", parsed.path)
                else:
                    self.assertIn(host, gmk.ALLOWED_HOSTS)
                    if host == "github.com":
                        self.assertTrue(parsed.path.startswith("/steveseguin/"))

    def test_scoop_manifest_json_allowlist_and_zero_secrets(self) -> None:
        raw = (self.out_dir / "scoop/bucket/arcane.json").read_text(encoding="utf-8")
        data = json.loads(raw)

        for key in ("##", "version", "description", "homepage", "license", "architecture", "bin", "shortcuts", "notes"):
            self.assertIn(key, data)

        self.assertIn("[STEVE APPROVAL]", " ".join(data["##"]))
        self.assertEqual(data["version"], "2.12.0")
        arch64 = data["architecture"]["64bit"]
        self.assertIn("PLACEHOLDER_SHA256", arch64["hash"])

        for url in _extract_urls(raw):
            parsed = urlparse(url)
            self.assertEqual(parsed.scheme, "https")
            host = (parsed.hostname or "").lower()
            self.assertIn(host, gmk.ALLOWED_HOSTS)
            if host == "github.com":
                self.assertTrue(parsed.path.startswith("/steveseguin/"))

        for pat in (r"ghp_", r"github_pat_", r"hf_", r"sk-[A-Za-z0-9]{10,}", r"AKIA", r"PRIVATE KEY"):
            self.assertIsNone(re.search(pat, raw), f"Unexpected secret pattern {pat} in Scoop JSON")

        # Ensure no .ps1 binaries
        for bin_entry in data["bin"]:
            self.assertFalse(bin_entry[0].lower().endswith(".ps1"))

    def test_azure_signing_metadata_template_strict_4_fields(self) -> None:
        raw = (self.out_dir / "azure-artifact-signing-metadata.template.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertEqual(
            set(data.keys()),
            {"Endpoint", "CodeSigningAccountName", "CertificateProfileName", "CorrelationId"},
        )
        for req in ("Endpoint", "CodeSigningAccountName", "CertificateProfileName"):
            self.assertTrue(data[req].startswith("REPLACE_WITH_"))
        self.assertIn("STEVE-APPROVAL", data["CorrelationId"])

    def test_powershell_scripts_no_ev_cert_or_hardware_token_and_balanced_braces(self) -> None:
        build_ps1 = (self.out_dir / "build_msix.ps1").read_text(encoding="utf-8")
        verify_ps1 = (self.out_dir / "verify_msix.ps1").read_text(encoding="utf-8")

        forbidden_terms = (
            r"\bev\s+cert",
            r"extended\s+validation",
            r"hardware\s+token",
            r"smart\s*card",
            r"\bhsm\b",
            r"\betoken\b",
            r"\bsafenet\b",
            r"\byubikey\b",
            r"/csp\b",
            r"/kc\b",
            r"\.pfx\b",
            r"\.p12\b",
            r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----",
            r"\bghp_[A-Za-z0-9]{10,}",
            r"\bsk-[A-Za-z0-9]{10,}",
        )
        for name, script in (("build_msix.ps1", build_ps1), ("verify_msix.ps1", verify_ps1)):
            self.assertIn("[STEVE APPROVAL]", script)
            self.assertIn("Assert-NoPathTraversal", script)
            self.assertEqual(script.count("{"), script.count("}"), f"Unbalanced braces in {name}")
            self.assertNotIn("Invoke-WebRequest", script)
            self.assertNotIn("Invoke-RestMethod", script)
            for pat in forbidden_terms:
                self.assertIsNone(
                    re.search(pat, script, re.IGNORECASE),
                    f"Forbidden term matching {pat!r} found in {name}",
                )

        self.assertIn("MakeAppx.exe", build_ps1)
        self.assertIn("SignWithAzureArtifactSigning", build_ps1)
        self.assertIn("DtdProcessing", build_ps1)
        self.assertIn("DtdProcessing", verify_ps1)
        self.assertIn("Get-FileHash", verify_ps1)
        self.assertIn("ZipFile", verify_ps1)
        self.assertIn("runFullTrust", verify_ps1)

    def test_packaging_guide_covers_required_decisions(self) -> None:
        guide = (self.out_dir / "PACKAGING_GUIDE.md").read_text(encoding="utf-8")
        for token in (
            "[STEVE APPROVAL]",
            "Nov 10, 2026",
            "$0",
            "~$9.99/mo",
            "Azure Artifact Signing",
            "Microsoft Store (MSIX)",
            "EV Cert",
            "2024",
            "SignPath Foundation",
            "casadi#4305",
            "NO `.ps1`",
            "[VERIFY_PARTNER_CENTER]",
            "b70-cli.cmd",
            "arcane-engine",
            "-TimestampUrl",
        ):
            self.assertIn(token, guide)

    def test_rejects_path_traversal_and_invalid_urls(self) -> None:
        for bad_dir in ("", "   ", "../escape", "sub/../../escape", r"a\..\b", "/tmp/x/../y", "bad\x00dir"):
            with self.assertRaises(ValueError, msg=f"Should reject output_dir {bad_dir!r}"):
                gmk.generate_kit(bad_dir)

        for bad_url in (
            "http://neural.download",
            "https://evil.example.com/pkg",
            "https://github.com/otheruser/repo",
            "https://github.com/steveseguin-evil/repo",
            "https://user:pass@neural.download",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject URL {bad_url!r}"):
                gmk.validate_allowed_url(bad_url, "test_url")

        for bad_ver in ("", "2.12", "v2.12.0", "2.12.0.0.1", "2.99999.0", "abc.def.ghi"):
            with self.assertRaises(ValueError, msg=f"Should reject version {bad_ver!r}"):
                gmk.validate_version(bad_ver)

    def test_cli_invocation_in_tempdir(self) -> None:
        cli_out = Path(self._tmp.name) / "cli_out"
        proc = subprocess.run(
            [
                sys.executable,
                str(KIT_DIR / "gen_msix_kit.py"),
                "--output-dir",
                str(cli_out),
                "--version",
                "2.13.1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertTrue((cli_out / "AppxManifest.xml").is_file())
        self.assertTrue(
            (cli_out / "winget/manifests/a/Arcane/Desktop/2.13.1/Arcane.Desktop.yaml").is_file()
        )
        self.assertIn("wrote ", proc.stdout)

        bad_proc = subprocess.run(
            [
                sys.executable,
                str(KIT_DIR / "gen_msix_kit.py"),
                "--output-dir",
                "../bad_traversal",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("path traversal", bad_proc.stderr.lower())


if __name__ == "__main__":
    unittest.main()
