# Windows 11 MSIX + winget + Scoop Packaging Guide

> **DRAFT ONLY — `[STEVE APPROVAL]` REQUIRED.**
> Nothing in this kit touches a git repository, submits to Microsoft Partner Center, opens a `winget-pkgs` PR, or publishes a Scoop bucket. Replace every `PLACEHOLDER_*` and `[VERIFY_PARTNER_CENTER]` marker and obtain Steve's explicit approval before any external release or submission.

---

## 1. Recommended Signing & Distribution Pair (Verified Nov 10, 2026 Docs)

Source context: Microsoft Learn `code-signing-options` (updated Nov 10, 2026) and `microsoft/winget-pkgs` requirements.

| Channel | Approx. Cost | SmartScreen / SAC | Role for Arcane Desktop | Key Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **Microsoft Store (MSIX)** | **$0** | **Zero warnings** (Microsoft re-signs) + auto-updates | **Primary beginner channel** (`Arcane Desktop`) | `[VERIFY]` Partner Center individual vs organization terms & bundling local native GPU DLLs. |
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
stage\
  AppxManifest.xml
  ArcaneDesktop.exe
  Assets\
    StoreLogo.png            (50x50   — [VERIFY_PARTNER_CENTER] real PNG required)
    Square44x44Logo.png      (44x44   — plus targetsize/scale variants as needed)
    Square150x150Logo.png    (150x150)
    Wide310x150Logo.png      (310x150)
    LargeTile.png            (310x310)
    SplashScreen.png         (620x300)
  arcane-engine\
    arcane.exe               (unified CLI entrypoint; zero Python / zero oneAPI)
    b70-cli.cmd              (legacy shim — portable ZIP / Scoop only)
    ...                      (bmg_g31 / bmg_g21 runtime binaries & DLLs)
```

- **AppExecutionAlias note:** MSIX `uap5:ExecutionAlias` requires a `.exe` target (`arcane.exe` -> `arcane-engine\arcane.exe`), **not** `.cmd`. Legacy `arcane-engine\b70-cli.cmd` compatibility remains available inside the portable ZIP / Scoop layout (`bin` entry).
- **Zero `.ps1` inside MSIX:** Both `build_msix.ps1` and `verify_msix.ps1` reject PowerShell script files inside the staged package and reject any script entrypoints in `AppxManifest.xml`.

---

## 3. Microsoft Partner Center Checklist (`[VERIFY_PARTNER_CENTER]`)

- [ ] `[VERIFY]` Confirm individual (non-business) vs organization Partner Center account eligibility.
- [ ] `[VERIFY]` Reserve product display name (`Arcane Desktop`) and copy exact:
  - `Identity/@Name` (currently `Arcane.Desktop`)
  - `Identity/@Publisher` DN (currently `CN=VERIFY_PARTNER_CENTER_REPLACE_ME`)
  - `Properties/PublisherDisplayName` (currently `VERIFY_PARTNER_CENTER_DISPLAY_NAME`)
  - `PackageFamilyName` (needed for `winget-pkgs` MSIX manifest)
- [ ] `[VERIFY]` Provide clear restricted-capability justification for `runFullTrust` (desktop AI chat launching local bundled `arcane-engine/`).
- [ ] `[VERIFY]` Confirm Store certification policy allows bundling native local GPU inference binaries (`arcane-engine/`).
- [ ] `[VERIFY]` Replace all 6 draft PNG asset references in `Assets/` with real, crisp logos (no placeholder graphics).
- [ ] `[VERIFY]` Ensure `Identity/@Version` uses 4-part `2.12.0.0` (revision `0` for Microsoft Store submissions).
- [ ] `[VERIFY]` Complete privacy policy URL, IARC age rating, and offline-first data declaration.
- [ ] `[VERIFY]` Run Windows App Certification Kit (WACK) locally on a clean Windows 11 Home VM and confirm `<3 min` to first reply with zero SmartScreen blocks.

---

## 4. Local Draft Build & Verify Commands (Windows 11)

> **Stock Windows 11 PowerShell 5.1 note:** Default execution policy is `Restricted` (unsigned local scripts). Invoke draft scripts per-process without changing system policy: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .uild_msix.ps1 ...`

```powershell
# 1. Regenerate draft kit files (Python 3 stdlib only, zero external deps)
python gen_msix_kit.py --output-dir .\out --version 2.12.0

# 2. Dry-run packaging check
.\build_msix.ps1 -StageDir .\stage -OutputMsix .\dist\ArcaneDesktop_2.12.0.0_x64.msix -DryRun

# 3. Build unsigned local draft MSIX + SHA-256 sidecar
.\build_msix.ps1 -StageDir .\stage -OutputMsix .\dist\ArcaneDesktop_2.12.0.0_x64.msix

# 4. Verify draft MSIX locally (no network)
.\verify_msix.ps1 -MsixPath .\dist\ArcaneDesktop_2.12.0.0_x64.msix -AllowMissingHash

# 5. Optional direct-download signing via Azure Artifact Signing (after Entra ID login / OIDC setup)
# Copy azure-artifact-signing-metadata.template.json locally and replace REPLACE_WITH_* fields.
# Keep strictly to the 4 Dlib fields (Endpoint, CodeSigningAccountName, CertificateProfileName, CorrelationId) — zero secrets.
.\build_msix.ps1 -StageDir .\stage -OutputMsix .\dist\ArcaneDesktop_2.12.0.0_x64.msix `
  -SignWithAzureArtifactSigning `
  -AzureSigningMetadataPath .\local\azure-signing-metadata.json `
  -TimestampUrl "<azure-rfc3161-timestamp-url>" `
  -DlibPath "C:\path\to\Azure.CodeSigning.Dlib.dll"

# 6. Strict release gate check before asking Steve for submission approval
.\verify_msix.ps1 -MsixPath .\dist\ArcaneDesktop_2.12.0.0_x64.msix `
  -ExpectedSha256 <64-hex-sha256> -RequireSigned -ReleaseCheck
```

---

## 5. `winget-pkgs` & `Scoop` Draft Rules (`[STEVE APPROVAL]`)

- **`winget-pkgs` v1.6.0 manifests (`winget/manifests/...`):**
  - Strictly **NO `.ps1`** scripts! Primary manifest uses `InstallerType: msix`; optional commented snippet shows `InstallerType: zip` + `NestedInstallerType: portable`.
  - Compute real hashes locally on Windows (`winget hash -m <signed.msix>` or `Get-FileHash -Algorithm SHA256`) and replace `PLACEHOLDER_SHA256_*`, `PLACEHOLDER_SIGNATURE_SHA256_*`, and `VERIFY_PARTNER_CENTER_PACKAGE_FAMILY_NAME`.
- **`Scoop` bucket manifest (`scoop/bucket/arcane.json`):**
  - Targets the unified zero-Python portable ZIP on `github.com/steveseguin/...` or `neural.download`.
  - Replace `PLACEHOLDER_SHA256_REPLACE_WITH_64_HEX_CHARS`, confirm SPDX license (`MIT-0` `[VERIFY]`), and test `scoop install` locally before any bucket submission.
- **External approval gate:** Do NOT open PRs to `microsoft/winget-pkgs`, publish a Scoop bucket, upload to Partner Center, or cut a GitHub Release without Steve's explicit approval.

---

## 6. Open Verification Items

| Item | Status | Action Before Submission |
| :--- | :--- | :--- |
| Partner Center Publisher DN & PackageFamilyName | `[VERIFY_PARTNER_CENTER]` | Copy verbatim from Partner Center product identity page. |
| Store individual account & native GPU binary rules | `[VERIFY]` | Confirm current Store certification policies. |
| Azure Artifact Signing Basic tier cap (5,000 sigs/mo) | `[UNVERIFIED]` | Check official Azure pricing page at signup. |
| SignPath Foundation upstream DLL exclusion (`casadi#4305`) | `[UNVERIFIED]` | Review SignPath terms if ever used as fallback. |
| `Arcane Desktop` + bundled engine SPDX license string | `[VERIFY]` | Confirm `MIT-0` covers all distributed binaries. |
