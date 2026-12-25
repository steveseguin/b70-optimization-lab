# Single B70 maintenance, December 25, 2026 EST

The owner requested the remaining updates and asked to defer the reboot.
This follows the [release and source checks](2026-12-24-steve-b70s-first-run.md).
The machine is still running Ubuntu 24.04.5 on kernel `7.0.0-42-generic`
with GuC 70.44.1. Keep optimization on hold through the next boot check.

## Installed and staged

- Applied all 150 pending APT upgrades plus 61 dependencies. Installed 11
  additional packages for the matching 2026.3 compiler. No packages removed.
  Refreshed seven snaps including Firefox and Firmware Updater. APT and Snap
  showed no remaining updates. APT dependency checks, dpkg audit, kernel
  and graphics firmware package verification and systemd failed-unit checks
  passed. Deferred network, D-Bus, memory and power daemon reloads during
  package setup. The temporary package service policy was removed.
- GRUB syntax passed. The first normal boot entry selects the matching
  `7.0.0-56-generic` image and initramfs. The previous `7.0.0-42-generic`
  pair is available in Advanced options. Checked the B70 PCI ID in the
  new xe module and the NVMe driver and AMD microcode in the initramfs.
  Ubuntu reports a reboot pending. No reboot, driver reload, power or
  memory changes. Memory blocks 53–57 were all offline.
- Ubuntu's updated Intel graphics firmware package still ships the same
  GuC and HuC files. Staged the upstream [Battlemage GuC 70.83.0](https://gitlab.com/kernel-firmware/linux-firmware/-/commit/f51d6d83dbadf2890b7639be6bd6e35803fd02f5)
  at `/usr/lib/firmware/updates/7.0.0-56-generic/xe/bmg_guc_70.bin`.
  The binary header, commit contents and SHA256 agreed
  (`dcb24691903fb670b867bf8fb4f4048dabef2021afd95296bfa80ba27c9a3f8c`).
  The [kernel search order](https://docs.kernel.org/driver-api/firmware/fw_search_path.html)
  limits this override to the new kernel. The xe module loads from the
  root filesystem on this setup. Recheck firmware on subsequent kernel
  changes. The stock files and fallback kernel remain available.
- fwupd 2.0.20 refreshed its catalogs. No offered onboard update for B70
  GFX 31.1062 or Samsung 980 PRO 5B2QGXA7. Catalog coverage is limited.
  Supermicro's [board download](https://www.supermicro.com/en/support/resources/downloadcenter/firmware/MBD-M12SWA-TF/BIOS)
  listed the installed 2.4a, while its [October advisory](https://www.supermicro.com/en/support/security_BIOS_Oct_2026)
  names 2.4b. The [BMC download](https://www.supermicro.com/en/support/resources/downloadcenter/firmware/MBD-M12SWA-TF/BMC)
  lists 01.06.34. Local IPMI reports 1.00 with auxiliary bytes
  14 03 00 00 in hex. Confirm the full version in the management interface.
  The vendor requires license acceptance. No board, controller or SSD flash.

## Checks on the running kernel

After the upgrade, oneAPI selected a runtime-only compiler directory. The
matching DPC++ compiler package restored `icpx` and `sycl-ls` in the
standard setvars environment. Level Zero and OpenCL both detected the B70.
The [embedding check](2026-12-24-steve-b70s-single-card.md) initially
failed to build with `-Werror` because oneAPI 2026.3 deprecates SYCL
barrier calls. Repeated the same compile with just
`-Wno-error=deprecated-declarations` added. All 200 GPU cases matched at
0 ULP. Production source and flags are unchanged.

The existing Wave-29A binary built with oneAPI 2026.0 loaded with 2026.3
libraries. The Qwen3.5-4B Q4_K_M one-shot check at 8192 context, card 0,
TP1, one slot, lossless, FP16 KV, MTP off returned Paris for the capital
of France. No new GPU faults. VA-API reported iHD 26.4.3. No server remains.

## Storage and next boot

Three pairs of previously separate historical `libattn_kernels_xe_2.so`
copies now use hard links, saving 4.64 GiB. The pairs under
`/mnt/fast-ai/qwen38-build` and `/mnt/fast-ai/home-src-archive` matched
in content, permissions, timestamps, ownership and extended attributes.
All paths passed their original SHA256 checks afterward. Replace a linked
file atomically if changing one copy. Avoid in-place edits. Root had 51.1
GiB free after maintenance, just above the 50 GiB reserve.

The kernel logged one USB reset at 00:22:52. RAID8TB stayed mounted
read-only. The LFM2.5-2.6B file passed a repeat SHA256 check. No I/O
errors appeared. The mount is session-only. Verify the volume label and
restore the read-only mount after reboot before using external weights.

Evidence lives in `~/b70-host-diagnostics/2026-12-25-maintenance/`.
See `changes.tsv`, `apt-upgrade.log`, `firmware.sha256`, `boot.sha256`,
`hardlink.log`, `duplicate.sha256`, `embedding.log`, `qwen-cmd.json`
and `qwen-runtime.log`. Run the read-only `check-boot.sh` there after
reboot. Confirm both GuC instances, memory exclusion and device health
before repeating the embedding and one-shot checks.
