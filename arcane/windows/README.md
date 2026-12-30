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

## Desktop and local checks

[Arcane Desktop](https://github.com/steveseguin/arcane-desktop) ships separately.
It reads `InstallLocation`, `Target` and `DisplayVersion` from
`HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\ArcaneEngine`.
For a portable build, choose `arcane.exe` in Desktop and keep its provenance
file alongside it. The installed Xe-LPG 0.1.0 worker has a smaller feature
set. Projector support depends on both the worker build and the loaded model.

A local chat uses the [worker pipe protocol](../ARCHITECTURE.md#worker-pipe-protocol).
Check `@@CAP` and `@@READY` before sending a prompt. Read diagnostics separately.
Send `X` during generation only with `cancel=1`, drain to `@@DONE`, then reset
with `R`. Send `Q` and wait for `@@BYE`, EOF and process exit when finished.

The following optional tests require real Xe-LPG hardware, Python 3.10 or
newer, and the named local weights. Run in a Windows console, from the
repository root. Each test starts and stops its own workers and creates a
new output directory. The gateway tests also start loopback listeners.
They do not modify the installed engine or use a microphone.

```powershell
$worker = 'arcane\build\windows-xe-lpg\arcane.exe'
$run = 'arcane\build\check-' + [guid]::NewGuid().ToString('N')
$small = 'C:\Models\qwen2.5-0.5b-instruct-q8_0.gguf'
$vl = 'C:\Models\Arcane\LFM2-VL-1.6B'
py -3 -B arcane/windows/check_worker.py $worker $small "$run\chat" --cancel
py -3 -B arcane/windows/check_gateway.py $worker "$vl\LFM2-VL-1.6B-Q8_0.gguf" "$run\image" --vision "$vl\mmproj-LFM2-VL-1.6B-F16.gguf"
```

For Studio, first [build the CPU voice worker](../voice/WINDOWS.md) and
[prepare the speech weights](voice/README.md). Both are separate from the
engine installer. The Studio test creates a temporary pairing token for
the child processes and uses the Social Stream origin for CORS and
private-network preflight.

```powershell
py -3 -B arcane/windows/check_gateway.py $worker $small "$run\studio" --voice arcane/build/voice-win/arcane-voice.exe --weights arcane/build/voice-data
```

See [Windows install and voice results](../../results/windows-xelpg-voice-and-install.md)
and [Xe-LPG model measurements](../../results/windows-xelpg-muse-and-models.md)
for the tested configurations, limits and repeatable Muse probe commands.

For voice latency, use the [paced realtime test](voice/README.md) and
[stage timings](../../results/windows-xelpg-realtime.md). For Muse Glimmer
1.5 on the 265K, choose uniform INT4 for speed. The mixed Unsloth
UD-IQ3_XXS checkpoint uses less memory. See the [32K comparisons and
Qwen4 limitations](../../results/windows-xelpg-muse-iq-and-installer.md).

To check the mixed projection kernels against CPU results with the same
checkpoint, run this after a default `-XeLpg` build from an x64 oneAPI
PowerShell session.

```powershell
.\arcane\windows\build_muse_probe.ps1 -IQuant
.\arcane\build\windows-xe-lpg\muse_iq_probe.exe 'C:\Models\Arcane\Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf'
```

### Historical archive paths

For Windows development, use a short local checkout root. All tracked build
inputs fit the standard runner root. Some historical archive paths exceed
260 characters even with a short root. If Git reports a filename-too-long
error while checking out the archive, review
[the Windows path audit](../../docs/windows-long-path-archive-plan.md).
For a new checkout on Git for Windows, `git clone --config core.longpaths=true`
followed by the repository URL enables long paths for just that checkout.
The engine build and installer leave machine settings alone.
