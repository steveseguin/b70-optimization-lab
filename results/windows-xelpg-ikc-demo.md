# Windows IKC v1.0 sign-off evidence

29 December 2026 · AI-5090 · Intel Core Ultra 7 265K · 64 GiB installed · Windows 11 Pro 25H2 26200.7840 x64 · Intel Graphics Xe-LPG 8086:7d67, 64 CUs, driver 32.0.101.9261 · Intel oneAPI icx 2026.2.1 build 20261118

- models: opus=none kimi=none astra=none carbon=none codex=windows-integration+voice+serving+weights
- Workload — no model weights, CPU demonstration only
- playbook: no-change(portability check of existing fixtures)

At `4eb4c04265868897001059550d55691e0272e7ad` CPython 3.12.10 x64 built a 28,937-byte zipapp. SHA-256 was `0b687c0685aa33e0f913651bed1638559a0645ae5ddfb067b9e48f6db089d1a0`.

```powershell
python -B tools/ikc/build_pyz.py --out arcane/build/ikc.pyz
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$zip = (Resolve-Path arcane/build/ikc.pyz).Path
$env:Path = "$env:SystemRoot\System32;$env:SystemRoot"
& $python -B -S -s $zip check --demo
```

Exit 0 in 0.095 s. The JSON reported `pass` and caught all four cases, `corrupted_packing`, `fma_drift`, `spill` and `invalid_timing`. The measured child used a fresh empty temporary directory with a space and an accented character. It inherited only Windows paths, temp paths, COMSPEC and UTF-8 mode. No site packages, oneAPI environment or device were required. This is a clean-shell test on an existing Windows installation. It does not establish device execution or a clean-machine installation.

After the main pull to `2afd494a60`, the same clean-shell check rebuilt a 29,083-byte zipapp with SHA-256 `88c5314f6cf31ac35f6baef8af8052adc161d08e39219eeb8dbd2802cfe91aa9`. The demo again exited zero and detected all four cases in 0.107 s. The WSL portability, Muse benchmark and IKC multi-profile CPU selection passed 27 tests. No changes to the IKC package were required.

The next pull to `8c06bbaacd` added offline AMD and NVIDIA profile packages. The new 36,184-byte Windows zipapp, SHA-256 `988b34d95961db0e21ef39093fb21b588e1c0a386a4c3b08fb3302034c802beb`, passed the same four demo cases in 0.101 s. The Windows offline and default-profile suites passed 40 tests. WSL passed those suites together with portability and the Muse benchmark checks, 61 tests in all. No device was used for the demo.
