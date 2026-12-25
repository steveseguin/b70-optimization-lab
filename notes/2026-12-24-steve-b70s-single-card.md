# Single B70 check on steve-b70s, December 24, 2026 EST

The owner reduced this machine from four B70s to one. The other lab host
was outside this check. Use [Arcane](../arcane/README.md) and the
[b70 CLI](../cli/README.md) for current work. The four-card SC117 service
and split LTX recipes describe earlier hardware.

## What passed

On Ubuntu 24.04.4, kernel `7.0.0-42-generic`, NEO `26.18.38308.1-0` and
oneAPI 2026.0, XPU-SMI, the CLI and Arcane agreed on one 32 GiB B70 at
`0000:43:00.0`. Arcane selected Level Zero device 0. At `396e98a264`,
[the Q5_0 test](../arcane/tests/test_w17z_q5_0_embed_gpu.cpp) matched its
CPU reference bit for bit across all 200 cases. No matching GPU faults
appeared in the kernel journal and the device was free afterward.
This checks one embedding kernel. Model loading, generation and throughput
remain untested on this configuration.

The user-local CLI came from `bash scripts/install-b70.sh` (0.8.0).
Sourcing the compiler environment alone yielded no SYCL platforms.
The full oneAPI environment exposed the card. The test used the following
flags from `arcane/` with a fresh output directory in `$out`.

```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Werror -Wno-overriding-option \
  -fp-model=precise -ffp-contract=off -Iinclude/{runtime,loaders,kernels/{dpas,moe,quant}} \
  tests/test_w17z_q5_0_embed_gpu.cpp -o "$out/w17z_embed"
ONEAPI_DEVICE_SELECTOR=level_zero:0 "$out/w17z_embed"
```

Local build directory `~/own-xpu-runtime-results/arcane-one-b70-20261224.EvtrDr/`.
Binary SHA256 `2acd30f1159806749f72f07cdcc0ae6cfca2e68e310b7e8032dec06fd1eb18f2`.
The test used a fresh temporary cache on `/dev/shm`. The old LAN port
18160 was idle. Blocks 53–57 were all offline and the exclusion service
was enabled. No host settings changed.

## Storage and preserved files

The checkout advanced from `48ca9e4c44` to `396e98a264`. Before the update
the local changes under `experiments/own-xpu-runtime/` moved on the same
filesystem to `~/git-archives/b70-20261224-pre-arcane/`, keeping relative
paths. The archive includes five edited files and 544,996 other files
(17,905 untracked and 527,091 ignored). The manifest records the moved
entries and original Git revision. Every listed file was present after
the move. This local archive shares the system drive.

The old directories are now symlinks. The edits remain separate from
upstream. To check the saved patch against the new legacy paths without
applying it, use this command from the repository root.

```bash
git apply --check -p3 --directory=archive/own-xpu-runtime-legacy \
  "$HOME/git-archives/b70-20261224-pre-arcane/tracked.patch"
```

The system drive had 28.6 GiB free. I checked space with `df` before the
small test build but ran the [storage check](../docs/local-ops.md#local-model-storage)
only afterward. A 1 GiB request on the root filesystem failed the default
50 GiB reserve. No model or engine bundle was downloaded. The old USB and
RAID model mounts were absent and 26 links under `/mnt/fast-ai/llm-models`
were unresolved. The largest storage candidates for review are the LTX
baseline runs (195 GiB) and Qwen3.8 Flash-Next FP8 weights (173 GiB).
Preserve evidence and verify any relocation before reclaiming space.
