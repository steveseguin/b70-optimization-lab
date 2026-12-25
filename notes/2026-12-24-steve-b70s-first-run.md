# Arcane first run on the single B70, December 24, 2026 EST

The goal for `steve-b70s` is small-model optimization and independent checks
of changes from the six-card host. Use one card with a matching model,
quantization, precision, prompt suite and code revision for comparisons.

## Release quickstart

On checkout `cb026f2876` the CLI from `bash scripts/install-b70.sh` reported
0.8.0. The default home had no engine or model. The following commands
worked on the first attempt without a manual runtime install.

```bash
b70 doctor
b70 list
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."
```

Arcane v2.5 loaded Unsloth Qwen3.5-4B Q4_K_M, BF16 projector, TP1 on
`0000:43:00.0`, 8,192 context, one slot, lossless mode, FP16 KV and MTP off.
The log reported 3.92 GiB VRAM. The reply correctly described the Moon
blocking sunlight and casting a shadow on Earth. The worker exited cleanly.
This exercised text with a loaded projector. It did not test image input
or establish a throughput baseline.

| File | SHA256 |
| --- | --- |
| Released Arcane executable | `030b8306d924e8490d712b16f1dfafc10ac32baf1252253d71e11bffd6cba82f` |
| Qwen3.5-4B-Q4_K_M.gguf | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` |
| mmproj-BF16.gguf | `302b92d565080b9cc0281186979ae75a7429ec23d14f6f7607a035539b21f3a6` |

First-run fixes in `419c6d73d5` align the installer with the README,
remove the irrelevant legacy Python warning and install prompt on native
Linux, label the VRAM reserve in `info`, and explain how to check drivers,
firmware and [the selected engine](../cli/README.md#download-weights-or-use-a-local-file).

## Machine and storage

The local evidence directory is `~/b70-host-diagnostics/2026-12-24-one-card/`.
See `MODELS.md`, `models.json`, `package-changes.tsv`, `rollback/`,
`pending-packages.txt`, `quickstart.sha256` and the build and run logs.

- The existing Ubuntu and Intel graphics package sources provided 283 upgrades
  including the December 25 media follow-up.
  The compute runtime moved from 26.18.38308.1 to 26.44.40734.11, IGC from
  2.34.4 to 2.43.10, Level Zero loader from 1.28.2 to 1.34.0 and XPU-SMI
  from 1.3.6 to 2.4.0. Repacked 15 previous packages before replacing the
  GPU stack, including the older compiler libraries under `/usr/local/lib`.
  The new libraries resolve under the system library path. APT and dpkg
  checks passed. The remaining 150 updates
  (55 listed via Ubuntu security) include kernel, firmware,
  network, service and power-management packages. Ubuntu requested a reboot
  after libc6. The host stayed on kernel 7.0.0-42. No reboot, reset or
  power, swap, page-cache or memory-setting changes.
- The kernel loaded Battlemage GuC 70.44.1 and recommended 70.54.0.
  The newer Ubuntu `linux-firmware-intel-graphics` candidate
  `20240318.git3b128b60-0ubuntu3.1` had byte-identical GuC and HuC files.
  The [upstream inventory](https://gitlab.com/kernel-firmware/linux-firmware/-/blob/6569e83cfaab540272bc7ae4a28957a00e9f8d1a/WHENCE#L5556)
  lists GuC 70.83.0. That version is untested here. Privileged XPU-SMI
  reported normal onboard GFX firmware BMG__31.1062. Refreshed fwupd
  metadata offered no update for this device. No firmware was written.
- The internal SSD passed SMART with zero media errors. Before the USB
  RAID attached, 26 model links were unresolved. See the December 25
  update below for the results after mounting it.
  The local cache contains Qwen3.5-0.8B, Qwen3.8 Flash-Next FP8 (131 shards),
  five LTX components and several draft models. Inference compatibility remains
  untested for those files.
- The [pre-update archive](2026-12-24-steve-b70s-single-card.md) now keeps
  its stage2 subtree in `stage2.tar.zst` (10.2 GiB). GNU tar compared all
  members against the originals before consolidation. All 538,840 file
  and symlink paths matched the list. The checksum, extraction instructions,
  member list and five edited files are in the same private directory.
  The archive shares the internal SSD. Free space rose from 28.6 to
  58.5 GiB before pulling weights.

## Current source and API checks

The last change under `arcane/` was `396e98a264`. In a fresh shell at the
repository root, the build and launch commands were as follows.

```bash
source /opt/intel/oneapi/setvars.sh
TMPDIR="$(mktemp -d /dev/shm/arcane-compile.XXXXXX)" \
  B70_REUSE_OBJ=1 B70_COMPILE_JOBS=8 B70_LINK_JOBS=6 \
  bash arcane/scripts/build.sh arcane/build/b70_engine
b70 serve qwen3.5-4b --engine "$PWD/arcane/build/b70_engine" --ctx 8k --port 8001
```

For a later run, source oneAPI and skip the build if the engine is current.
In a fresh shell here, `ldd` only resolved `libsycl.so.9` for the source
binary after oneAPI setup. The managed release has its own library.

The oneAPI 2026.0 BMG-G31 build took about 10.5 minutes. See `build.log`
for LLVM data layout and target warnings and an undefined subgroup function
warning for Inkling 2. That model remains untested. The SHA256 of the local
engine was `8200b8dbbf36be2269792efe7649975e3684f2e703a39edebcba9d229cbbfb7a`.

The first verification script hit a permission error reading another user's
process under `/proc` before making an API request. It shut down the app
cleanly. After limiting the check to this account, one controlled application
relaunch verified the live executable path. Health reported card 0, TP1,
lossless and FP16 KV. HTTP 200 on `/health`, `/v1/models`, `/ui` and
`/v1/chat/completions`. The constrained answer was `{"city":"Ottawa"}`.
The app exited with status 0 and the journal showed no new device faults.
See `source-check-verified.py`, `source-result-verified.log` and `top.log`.

During the run, `b70 top --once` showed card 0 as FREE next to a resident
Qwen slot. The status code relied on lock files for GPU ownership.
Change `b1d9ac575f` includes live slot and helper cards in both daemon
status endpoints. A CPU regression test covers these cards, an independent
lock and worker exit. Recheck with a loaded model on the next run. Standalone
hardware discovery still relies on locks. The CLI, dashboard and admission
suites ran 242 tests with 3 skipped after the USB follow-up. All 47 guide workflow commands passed.
The updated CLI is installed. No server remains running.

## USB RAID follow-up, December 25 EST

The JMicron H/W RAID1 enclosure appeared on USB at 5 Gb/s at 23:59:50
and its 8 TB disk was ready at 00:00:04. The NTFS label was `RAID8TB`.
The UUID matched the [September storage check](2026-09-13-ltx25-focus-and-storage-review.md).
`ntfsfix -n` passed the MFT mirror and alternate boot sector checks.
Mounted with NTFS-3G read-only, norecover, noexec, nodev and nosuid under
`/mnt/raid-models` for this session. Available space was 3.15 TiB.
No fstab change, repair or write test. The bridge returned incomplete
SMART data. Individual drive health and mirror status remain unverified.

Read headers and file tails of 51 GGUF and 55 safetensors files across
the model directories. All seven safetensors indexes resolved. The full
LFM2.5-2.6B Q8_0 SHA256 matched its November receipt. No new I/O errors
appeared. Other small candidates include MiniCPM5-2B, Qwen3.5-4B and 9B
in FP8 and W4A16, Qwen3.5-9B Q8_0 and Ornith-1.5-9B. The local inventory
also covers Kimi K3, DeepSeek V4 Flash, Qwen3.8, LTX, YuE2 and draft models.
See `MODELS.md` and `models.json` in the evidence directory.

The Laguna S 2.1, Muse Glimmer draft and Muse target metadata links now
resolve. Of the 23 remaining missing paths, 21 reference a different
volume at `/mnt/usb-models` and two point to internal staging or cache paths.

## Media driver and local model discovery, December 25

On this machine `vainfo --display drm --device /dev/dri/renderD128`
initially tried `xe_drv_video.so` and returned -1. Repacked the prior 13
packages under `rollback-media/` and upgraded the VA, VPL and Intel
metrics libraries and drivers using the configured graphics source.
Intel iHD 26.4.3 initialized correctly. FFmpeg encoded 24 test frames
with `h264_vaapi` and decoded all 24 using VA-API. See `vainfo-before.log`,
`vainfo-after.log`, `encode-check.log`, `decode-check.log` and
`decoded-test.md5` in the local evidence directory.

The LFM2.5-2.6B Q8_0 file's embedded name was a 40-character hex string.
Change `88cc8f2629` displays its filename stem. Verified with the installed
CLI. Of 18 local paths checked with `b70 info` at 8K, five GGUFs have
a native route and fit the single-card estimate. These are Qwen3.5-4B
Q4_K_M and Q8_0 variants of LFM2.5-2.6B, LFM2.5-24B-A2B, Ornith-1.5-9B
and Qwen3.5-9B. See `cli-route-checks.json`. The checked Qwen3.5 and
MiniCPM5 safetensors directories need another loader or suitable GGUFs.

## Latest source build and inference from the RAID

The other host pushed [Wave-29A](../results/deepseek41-wave29a.md)
during setup. Synced `076d0830e4` and rebuilt with the command above.
Only `mla_moe_tu.o` changed among the eight objects. The DeepSeek host
stage guard passed 9/9 checks. DeepSeek GPU kernels were not tested here.
The rebuilt engine SHA256 is
`49cac9ab771555674d6cd32ac6e42d4d2e703303fe1d82abbe136ee97b64e8f2`.
The prior executable was kept in the local evidence directory.

From the checkout root with oneAPI loaded, the direct CLI ran as follows.

```bash
model=/mnt/raid-models/models/nvme-offload-20261108/lfm2.5-2.6b-q8/LFM2.5-2.6B-Q8_0.gguf
arcane/build/b70_engine --model "$model" --card 0 --ctx 8192 --slots 1 \
  --kv f16 --mode lossless --chat 'What is the capital of Canada? Answer with just the city name.' --gen 256
```

The first 16-token cap cut the reply short. With room for 256 tokens the
model finished after 56 and answered Ottawa. Both one-shot processes exited
with code 0. No new device faults or USB read errors. See `build-w29.log`,
`w29-stage.log`, `lfm-check-256.log` and `lfm-source-256.log`. These were
functional checks. No speed comparison was attempted.
