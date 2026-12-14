# Arcane for Windows

[Build and validate the engine](../../docs/windows-port-and-validation-plan.md)
before packaging. Setup is an optional command-line engine installer with a
graphical wizard. Building Arcane on Linux or Windows never runs it.

## Install or change preferences

Choose **B70** for an Arc Pro B70 or **Xe-LPG** for the experimental Core
Ultra 7 265K worker. Setup installs one edition per account in
`%LOCALAPPDATA%\Programs\Arcane`. Close the engine before upgrading.
Uninstall the current edition in Windows Settings before switching GPUs.

The two choices start checked. Run the same installer again to change them.
Upgrades remember your selections.

- **Add Arcane to my user PATH** makes `arcane --help` available in new
  terminals. If an existing entry points to the install folder, even through
  an alias like `%LOCALAPPDATA%\Programs\Arcane`, Setup leaves it alone.
- **Check GitHub for updates when I sign in** registers a one-shot check in
  the current user's Windows Run key. At sign-in the helper reads the
  [public releases](https://github.com/steveseguin/b70-optimization-lab/releases)
  and exits. If a stable installer for this GPU has a newer version, it
  asks whether to open the releases page. You choose what to download
  and run. Clearing the option removes the sign-in command.

Clearing the PATH option (`PathEnabled=0`) and uninstalling follow the same
rule. Setup removes the exact entry it added only if it appears once. An
alias you append later stays in place. If you replace the entry with an
alias, change its capitalization, delete it or create an exact duplicate,
Setup leaves PATH untouched. It preserves entry order, the registry value
type and unexpanded variables such as `%USERPROFILE%`, even on paths longer
than 2 KiB.

The installer contains the engine, the tokenizer, Intel runtime DLLs,
notices, the setup helper and an uninstaller. Supply your own GGUF and
Intel graphics driver. The x64 Visual C++ runtime and .NET Framework 4.8
must be available. Store models outside the installation folder.

## Build a local installer

Use NSIS 3.11 and Windows PowerShell 5.1 from the repository root. The
example uses the staged oneAPI 2026.2.1 runtime and the Intel license file
from that toolchain. If you exported only the Arcane source tree, also
export the repository's root `LICENSE` beside the `arcane` directory.

```powershell
$setup = @{
    Target = 'xe-lpg'
    Bin = '.\arcane\build\windows-xe-lpg'
    IntelLicense = 'C:\path\to\Intel Developer Tools EULA.rtf'
}
.\arcane\windows\installer\build.ps1 @setup -Version 0.1.0
.\arcane\windows\installer\test.ps1 @setup -Model 'C:\models\qwen2.5-0.5b-instruct-q8_0.gguf'
```

For B70 set `Target` to `b70` and `Bin` to the staged G31 output folder.
Keep `arcane-build-provenance.json` from `build_windows.ps1` beside
`arcane.exe`. B70 packaging requires a matching G31 target and executable
SHA-256 and checks `CMakeCache.txt` when present. Xe-LPG packaging checks
the `Xe-LPG SIMD` help banner and verifies the provenance file if present.

The [test](installer/test.ps1) builds a separate installer under
`arcane\build\installer-smoke` and redirects settings to
`HKCU\Software\ArcaneSetupSmoke`. It exercises local installation, tokenization,
upgrades, removal, PATH preservation and offline release selection.

The [build script](installer/build.ps1) writes unsigned files to
`arcane\build\installers`. The Windows package version is independent of
Linux release tags. The checker examines up to 100 releases for assets named
`Arcane-Setup-x64-<target>-<major>.<minor>.<patch>.exe`. Drafts, prereleases
and packages for other targets are ignored. Packaging does not publish
anything. Check runtime redistribution notices and sign the final installer
before public distribution.

## Desktop app plan

Keep the engine installer here so each build packages its matching DLLs.
Develop the chat app in a separate repository when UI work begins. Give
it its own installer, version and preferences. The engine can then be
upgraded or used from a terminal without installing the app.

1. **Find the engine.** Read the per-user `ArcaneEngine` uninstall entry
   for the installed path, edition and version. Allow a manual selection of
   `arcane.exe` for a portable build. Display the selected path and GPU.
2. **Run a local chat.** Start with a native C# Windows app, a GGUF file picker,
   model load status and a streaming conversation. Launch the selected engine
   as a child process using the [worker pipe protocol](../ARCHITECTURE.md#worker-pipe-protocol).
   Read capabilities before enabling controls, serialize requests and drain
   diagnostics separately. Use the model's native chat template.
3. **Own only the app's process.** Handle cancellation and model changes,
   report driver or model errors, and send `Q` on exit. Leave independently
   launched workers alone. Keep chats local and require no listening port.
4. **Validate independently.** Test on a clean Windows account without
   oneAPI, including spaces and Unicode in model paths, offline startup and
   PATH disabled. Exercise the full chat flow on Xe-LPG and repeat it on a
   physical B70 before claiming B70 inference support.
