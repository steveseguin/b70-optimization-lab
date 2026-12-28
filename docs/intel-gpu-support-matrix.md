# Intel GPU support matrix for Arcane

**Arc Pro B70 (BMG-G31, 32 GB) is the qualified target for the
[Arcane v2.0 Linux bundle](release-notes/arcane-v2.0-universal.md#download).**
For a B60, B50, B580 or B570, start with the experimental G21 source build.
For other Intel GPUs, use the profiles below to plan a test.

[Hardware](#hardware) · [Model sizing](#model-sizing) · [Multiple cards](#multiple-cards) ·
[Builds and distribution](#builds-and-distribution) · [Kernel audit](#kernel-audit) ·
[Wave-17C+ plan](#wave-17c-adaptation-plan)

| Status | What you can rely on |
| --- | --- |
| **Qualified** | The lab ran the linked lossless configuration on B70. Evidence applies to that model, quantization, card count and build. |
| **Experimental** | A development build path exists. Hardware validation is pending for the named board. |
| **Planned** | A profile or design exists. The board, distribution target or topology still needs implementation or qualification. |

## Hardware

Read the PCI device ID as hexadecimal under Intel vendor `8086`. The
[profile matcher](../cli/b70_cli/gpu_profiles.py#L124-L152) prefers a known
ID over a name. With an Intel vendor and no recognized ID it tries the model
name. Labels such as `Intel Arc Graphics`, `BMG-G21` and `PVC` alone leave
the [device unknown](../cli/test_intel_gpu_profiles.py#L57-L78).

| Intel GPU                                    | Architecture and chip | PCI device IDs         | Xe cores |        Memory | Arcane        |
| -------------------------------------------- | --------------------- | ---------------------- | -------: | ------------: | ------------- |
| Arc Pro B70                                  | Xe2-HPG · BMG-G31     | `E223`                 |       32 |         32 GB | **Qualified** |
| Arc Pro B60                                  | Xe2-HPG · BMG-G21     | `E211`                 |       20 |         24 GB | Experimental  |
| Arc Pro B50                                  | Xe2-HPG · BMG-G21     | `E212`                 |       16 |         16 GB | Experimental  |
| Arc B580                                     | Xe2-HPG · BMG-G21     | `E20B`, `E209`         |       20 |         12 GB | Experimental  |
| Arc B570                                     | Xe2-HPG · BMG-G21     | `E20C`                 |       18 |         10 GB | Experimental  |
| Arc A770                                     | Xe-HPG · ACM-G10      | `56A0`                 |       32 | 16 GB or 8 GB | Planned       |
| Core Ultra 200V · Lunar Lake                 | Xe2-LPG · LNL-M       | `6420`, `64A0`, `64B0` |   Varies |        Shared | Planned       |
| Core Ultra 200H · Arrow Lake-H               | Xe-LPG+ · ARL-H       | `7D51`, `7DD1`         |   Varies |        Shared | Planned       |
| Core Ultra 7 265K · Arrow Lake-S             | Xe-LPG · ARL          | `7D67`                 |        4 |        Shared | [Experimental SIMD](windows-port-and-validation-plan.md#xe-lpg-dense-worker) |
| Core Ultra · other or unspecified Arrow Lake | Xe-LPG · ARL          | `7D41`, `B640`         |   Varies |        Shared | Planned       |
| Data Center GPU Max 1100                     | Xe-HPC · PVC          | `0BD9`, `0BDA`, `0BDB` |       56 |         48 GB | Planned       |
| Data Center GPU Max 1550                     | Xe-HPC · PVC          | `0BD5`, `0BD6`         |      128 |        128 GB | Planned       |

These are [Arcane's profile mappings](../cli/b70_cli/gpu_profiles.py#L65-L120)
and [tested aliases](../cli/test_intel_gpu_profiles.py#L11-L55). Check the
[Intel PCI table](https://dgpu-docs.intel.com/overview/support-matrix/omix-support-matrix.html),
[Linux device families](https://raw.githubusercontent.com/torvalds/linux/master/include/drm/intel/pciids.h)
and [PCI ID registry](https://raw.githubusercontent.com/pciutils/pciids/master/pci.ids)
when identifying a board. For example, Intel lists `E20B` for B580. Linux groups
`E209` under G21 and Arcane treats it as a B580 alias. Confirm capacity on the device.

### Kernel and peer expectations

The SLM column gives the shared local memory limit **per work-group**.
Subgroup sizes are lane counts. DPAS is the matrix instruction used by XMX kernels. The
[profile fields](../cli/b70_cli/gpu_profiles.py#L15-L36) and
[capability tests](../cli/test_intel_gpu_profiles.py#L80-L110) describe what
to probe. A positive DPAS flag alone cannot validate a particular kernel.

| Profile family                  |     SLM | Subgroup sizes | DPAS    | Peer transfer expectation | Build target        |
| ------------------------------- | ------: | -------------- | ------- | ------------------------- | ------------------- |
| B70                             | 128 KiB | 16, 32         | Yes     | Probe each pair           | `intel_gpu_bmg_g31` |
| B60, B50                        | 128 KiB | 16, 32         | Yes     | Probe each pair           | `intel_gpu_bmg_g21` |
| B580, B570                      | 128 KiB | 16, 32         | Yes     | Stage through host        | `intel_gpu_bmg_g21` |
| A770                            |  64 KiB | 8, 16, 32      | Yes     | Stage through host        | `spir64`            |
| Lunar Lake                      | 128 KiB | 16, 32         | Yes     | None                      | `intel_gpu_lnl_m`   |
| Arrow Lake-H                    |  64 KiB | 8, 16, 32      | Yes     | None                      | `spir64`            |
| Arrow Lake-S (265K, measured)    |  64 KiB | 8, 16, 32      | No      | None                      | `spir64` + `B70_XE_LPG=ON` |
| Other or unspecified Arrow Lake |  64 KiB | 8, 16, 32      | Unknown | None                      | `spir64`            |
| Max 1100, Max 1550              | 128 KiB | 16, 32         | Yes     | Probe Xe Link             | `spir64`            |

Intel's [Xe architecture tables](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html)
distinguish the per-core SLM pool from the work-group limit. Compare the
[Arc Pro B-series specifications](https://dgpu-docs.intel.com/overview/architecture/gpu-architecture.html)
for an example of boards that share an architecture but have different core counts.

### Xe-LPG model coverage

On the Core Ultra 7 265K, select `-XeLpg` or configure CMake with
`-DB70_XE_LPG=ON -DB70_AOT_TARGET=spir64`. The [Windows validation](windows-port-and-validation-plan.md#xe-lpg-dense-worker)
on this GPU covers Qwen2.5-0.5B Q8_0 and Qwen3-0.6B Q4_K_M. The December 27
Windows runs also exercised Gemma 4 and Muse Glimmer with one GPU,
`--slots 1` and FP16 KV. Qwen4-35B uses MoE and remains outside this build.

| Experimental model | Xe-LPG scope | Exclusions |
| --- | --- | --- |
| #385 · Dense Gemma 4 E4B and 12B (`gemma4`) | Q8_0 text on both models, plus image input on the unified 12B model with its Gemma4UV projector | E4B vision, MoE, MTP (`--draft`) and tensor parallelism |
| Muse Glimmer 1.5 30B (`muse-glimmer`) | INT4 Q4_K text with low reasoning effort | Vision, drafting and multi-card serving |
| #417 · Dense LFM2 (`lfm2`) | Text or optional `--vision` with the pure SIMT LFM2-VL vision transformer (ViT), pending hardware checks | `lfm2moe` and `lfm3` NVFP4 |

The Windows build automatically selects [Gemma 4 Q8_0 prefill tiles](../arcane/tests/xe_lpg_265k/README.md#automatic-gemma-4-q8_0-prefill-on-windows-xe-lpg)
on the 64-CU 265K iGPU for the validated dense shapes in single-slot lossless mode
with FP16 KV. Model selection stays with the user.

The SIMD16 worker accepts raw `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`,
`Q4_K`, `Q5_K` and `Q6_K` projection weights. Gemma and LFM2 skip Xe2 planar
repacking. For the [image test](windows-port-and-validation-plan.md#gemma-4-and-lfm2-vl-on-xe-lpg),
pair `LFM2-VL-1.6B-Q8_0.gguf` with `--serve --vision mmproj-LFM2-VL-1.6B-F16.gguf`.
Expect `vision=1` on the `@@CAP` line before using `I` to register RGB pixels,
`F` to feed the prompt with the returned image IDs and `R` to reset.

## Model sizing

Start with the **smallest available budget per card**. The following are the
[first suggestions](../cli/test_intel_gpu_profiles.py#L157-L167) for a short
text request on an idle card. GB labels identify board tiers. The
[sizing function](../cli/b70_cli/gpu_profiles.py#L38-L62) treats those nominal
numbers as GiB and subtracts a reserve. Keep the [full 16-bit key/value (KV)
cache](../AGENTS.md#quality-rules-no-cheating-summary) and compare each weight
quantization with its own reference.

| Board tier | Budget | First model to check | Weight quantization | Status |
| --- | ---: | --- | --- | --- |
| 10 GB · B570 | 8.75 GiB | Qwen3.5-4B | `Q4_K_M` | Experimental |
| 12 GB · B580 | 10.5 GiB | Qwen3.5-9B | `Q8_0` | Experimental |
| 16 GB · B50 or confirmed A770 | 14 GiB | Gemma-4-12B | `Q8_0` | Experimental on B50, planned on A770 |
| 24 GB · B60 | 21 GiB | Qwen3.8-27B | `Q4_K_M` | Experimental |
| 32 GB · B70 G31 | 28 GiB | Gemma-4-26B-A4B | `UD-Q8_K_XL` | [**Qualified** with MTP](release-notes/arcane-v2.0-sweep-receipts.json) |
| 48 or 128 GB · Max 1100 or 1550 | 42 or 112 GiB | Qwen4-35B-A3B | `UD-Q4_K_XL` | Planned |

### Check a different card offline

The [current detector](../cli/b70_cli/hardware.py#L350-L370) gives other display
GPUs a 16 GiB placeholder. The [current estimator](../cli/b70_cli/planner.py#L1916-L1930)
uses B70 capacity. To check another card from the repository root, supply its
PCI ID and available memory directly. This example uses a B580 with 12 GiB free.

```bash
python3 -B - <<'PY'
from cli.b70_cli.gpu_profiles import match_gpu, recommend_models

card = match_gpu("8086:e20b")
budget = card.safe_vram_gib(vram_gib=12, free_gib=12)
print(card.name, budget, "GiB")
for model in recommend_models([budget]):
    print(model.model_id, model.quant)
PY
```

The first suggestion is `qwen3.5-9b Q8_0`. If free memory falls to 11 GiB,
the budget falls to 9.5 GiB and `qwen3.5-4b Q4_K_M` becomes the first choice.
The [helper](../cli/b70_cli/gpu_profiles.py#L166-L198) only lists candidates.
It leaves the selected weights and KV precision unchanged.

### Adjust for real memory

Let `C` be the smaller of the profile capacity and
device-visible capacity. If free memory is known, cap it at `C`. Otherwise use
`C` as free. The budget in GiB is `max(0, free − max(1, C / 8))`.
For example, a B70 with 24 GiB free has a 20 GiB budget.

- **A770** shares one ID across two sizes. PCI alone gives a 7 GiB budget.
  Supply a measured 16 GiB capacity to reach 14 GiB. A Max 1550 exposing only
  64 GiB to a rank gives it 56 GiB. See the [capacity tests](../cli/test_intel_gpu_profiles.py#L113-L135).

- **Integrated GPUs** start with `min(MemAvailable / 2, max(0, MemAvailable − 4))`
  in GiB, then apply the visible limit, free-memory cap and reserve. With
  16 GiB available and no tighter limit, the budget is 7 GiB. Count that host
  pool once. Missing host capacity, an unknown GPU or exhausted memory gives
  [zero budget](../cli/test_intel_gpu_profiles.py#L137-L154).

- **Longer contexts and extra models** need a fresh estimate. Include weights,
  KV at the requested context, draft model, vision projector and workspace.
  The [runtime allocation guard](../arcane/include/runtime/device.hpp#L506-L537)
  separately tracks device allocations against total memory with a default
  512 MiB reserve. It does not measure current free memory.

## Multiple cards

Tensor parallelism (TP) splits one model across cards, with one rank per card.
A replica holds another copy for independent requests. The
[profile table](../cli/b70_cli/gpu_profiles.py#L155-L198) lists suggested
minimum budgets (floors) for **one, two or four ranks**. Each rank must meet
the floor. Mixed-device TP is unverified. A missing floor gives no recommendation.

| Cards | Layout | Model and quantization | Profile floor per rank | Status |
| --- | --- | --- | ---: | --- |
| 2× B70 | TP2 | Qwen4-35B-A3B `UD-Q4_K_XL` + DFlash-2 | 19 GiB | [**Qualified**](release-notes/arcane-v2.0-sweep-receipts.json) |
| 2× B580 | TP2 | Inkling-2-Mini `UD-IQ4_XS` | 10 GiB | Experimental |
| 3× B70 | Three single-card replicas | Qwen3.5-4B `Q4_K_M` | 5 GiB | Planned example |
| 4× B70 | TP4 | Inkling-2-Mini `UD-IQ4_XS` + DFlash-2 | 6 GiB | [**Qualified**](release-notes/arcane-v2.0-sweep-receipts.json) |
| 4× B570 | TP4 | Ornith-1.5-35B-A3B `Q4_K_M` | 7 GiB | Experimental |
| 5× B70 | Five single-card replicas | Qwen3.5-4B `Q4_K_M` | 5 GiB | Planned example |
| 6× B70 | Three TP2 replicas | Qwen4-35B-A3B `UD-Q4_K_XL` | 19 GiB | Planned example |

The floors are advisory. For example, the Qwen4 GGUF floor is **36 GiB**
on one card, yet the [v2.0 lossless run](release-notes/arcane-v2.0-sweep-receipts.json)
worked on one B70. The [release sweep](release-notes/arcane-v2.0-universal.md#how-to-read-the-numbers)
used an 8,192-token window, three short prompts and a 256-token generation
limit. A run at that setting establishes no larger context limit.

For three, five or six cards, [size each replica separately](../cli/b70_cli/planner.py#L1266-L1324).
The [profile tests](../cli/test_intel_gpu_profiles.py#L169-L199) confirm that
`recommend_models` returns no single-group suggestion for TP3, TP5 or TP6.
See the [CLI examples](../cli/README.md#multiple-gpus) for replica selection. The
[six-stage DeepSeek pipeline proposal](../notes/2026-12-11-arcane-prioritized-backlog.md#c1--six-physical-b70s-six-consecutive-pipeline-stages)
is a separate design.

## Builds and distribution

**Windows source builds.** See [Windows validation status](windows-port-and-validation-plan.md#validation-status)
for B70 build coverage and the separate Xe-LPG inference tests. The B70
qualification above applies to the linked Linux configuration.

**Using the prebuilt Linux engine on B70.** The [CLI release pin](../cli/b70_cli/catalog.py#L21-L39)
selects `arcane-v2.0-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`. “Universal”
refers to the model families in the binary. The bundle includes SYCL and
Level Zero libraries. The host still needs an Intel GPU driver. See the
[installation guide](../cli/README.md#install) and
[archive checksums](release-notes/arcane-v2.0-universal.md#download).

**Building from source on Linux.** Run the command for your target from the repository
root with Intel oneAPI `icpx`. Ahead-of-time (AOT) builds embed a device image.
The just-in-time (JIT) build lets the driver compile kernels on first use.

```bash
# B70 · default G31 AOT
B70_AOT_TARGET=intel_gpu_bmg_g31 bash arcane/scripts/build.sh

# B60, B50, B580, B570 · experimental G21 AOT
B70_AOT_TARGET=intel_gpu_bmg_g21 B70_REUSE_OBJ=0 bash arcane/scripts/build.sh

# Development fallback · spir64 JIT
bash arcane/scripts/build_dev.sh /tmp/arcane-dev/arcane_dev
```

The [build selector](../arcane/scripts/build.sh#L21-L49) keeps the G31
output in `/tmp/b70-engine-build/b70_engine` and G21 in
`/tmp/arcane-g21-build/arcane-g21`. Use separate output and object directories.
The target travels through the [common flags](../arcane/scripts/build.sh#L87-L94),
[object stamp](../arcane/scripts/build.sh#L133-L137),
[compile](../arcane/scripts/build.sh#L193-L204) and
[link](../arcane/scripts/build.sh#L252-L266). Passing `-fsycl-targets` in
`B70_CFLAGS` is rejected. G31 can select the staged
[NEO compiler automatically](../arcane/scripts/build.sh#L78-L85). G21 uses
the active toolchain by default.

### Wave-17C distribution targets

The table distinguishes the checked-in scripts from the proposal in
`w17c_multi_intel_gpu.diff` (lines 11–87). In this checkout `build.sh` accepts
only the two AOT selections above. Other values exit with code 2.

| Proposed setting for `build.sh` | Intended contents | Availability |
| --- | --- | --- |
| `B70_AOT_TARGET=xe2_fat` | Two AOT images, `intel_gpu_bmg_g31,intel_gpu_bmg_g21`. Lunar Lake is separate. | Planned |
| `B70_AOT_TARGET=intel_gpu_lnl_m` | One Lunar Lake AOT image. | Planned |
| `B70_AOT_TARGET=spir64` | SPIR-V for driver JIT. Skip staged `ocloc` selection and its version probe. | Planned selector. [Development JIT](../arcane/scripts/build_dev.sh#L24-L37) exists today. |

JIT changes when kernels compile. Each kernel still needs compatible subgroup,
matrix and memory operations. The current [packager](../arcane/scripts/make-release.sh#L9-L36)
sets `GPU_TARGET="bmg_g31"` and writes that target to the
[manifest](../arcane/scripts/make-release.sh#L123-L135). Before distributing
another build, verify its embedded images, label the archive and manifest with
the resolved targets, and record separate checksums and hardware results for
each image. Keep the G31 download pin until a matching bundle is verified.

## Kernel audit

The following examples from [`arcane/include/kernels/`](../arcane/include/kernels/)
separate tuning choices from conditions a launch must satisfy. A work-group
(WG) contains one or more subgroups. A register or SLM choice can change how
many groups run concurrently.

### Scheduling tuned for 32 Xe cores

| Kernel | Decision in the source | What needs to change |
| --- | --- | --- |
| QSA decode | [`kThreadBudget = 2048`](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L96-L112) assumes 32 × 8 × 8 at 128 registers. `pick_parts_for` tries 4, 2, then 1 part per head. [Dense direct dispatch](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L1331-L1344) uses half the budget and at least 64 keys in FP16. | Derive both thresholds from one per-device budget. Preserve the block-length and precision checks. |
| XeBit4 prefill | [INT8](../arcane/include/kernels/quant/xe2_xebit4.hpp#L3110-L3128) and [FP16](../arcane/include/kernels/quant/xe2_xebit4.hpp#L3160-L3189) decline grids below 32 WGs. The [cooperative route](../arcane/include/kernels/quant/xe2_xebit4.hpp#L3520-L3543) repeats those tests. | Share the grid threshold across all three places. Preserve padding, alignment and [K-split checks](../arcane/include/kernels/quant/xe2_xebit4.hpp#L3627-L3644). Splitting a sum can change rounding. |
| Gated DeltaNet (GDN) prefill | [`gdn_xmx_default_npair`](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L1051-L1068) chooses 16, 8 or 4 pairs from the value-head count, targeting at least 32 WGs. | Compare only legal variants. The [sequence grid](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L1100-L1116) has `H_v × 16 / NPAIR` groups. |

### Shared local memory

The default [split FP16 GDN path](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L1119-L1135)
uses [two parts](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L172-L176).
Substituting `NP = 2` into the [sequence kernel layout](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L303-L327)
gives `SLM_TOT = 60,608 + 4,096 × NPAIR` bytes per WG. These are
[requested sizes](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L440-L444),
computed from the source.

| Thread pairs | Requested bytes | Fits 64 KiB? | Fits 128 KiB? |
| -----------: | --------------: | :----------: | :-----------: |
|            4 |          76,992 | No           | Yes           |
|            8 |          93,376 | No           | Yes           |
|           16 |         126,144 | No           | Yes           |

**Even four pairs exceed 64 KiB.** The [launcher](../arcane/include/kernels/ssm/xe2_gdn_xmx.hpp#L1157-L1175)
checks size and alignment but lacks a device SLM check. On a 64 KiB target,
exclude oversized variants and test the existing
[chunkwise fallback](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L4447-L4455)
for parity, or retile the split kernel. Preserve the split precision.

Check each specialization individually. For example, the
[MLA decode layout](../arcane/include/kernels/attention/xe2_mla_attn.hpp#L478-L509)
asserts a 128 KiB ceiling, yet its [FP16 variant with four groups, five heads
per group and two rows](../arcane/include/kernels/attention/xe2_mla_attn.hpp#L1923-L1948)
requests 64,160 bytes. The [HC down projection](../arcane/include/kernels/norm_hc/xe2_hc_dpas_m8.hpp#L255-L273)
requests 32 KiB. A compile-time ceiling alone says little about occupancy.

### Subgroups, XMX and arithmetic

- **Subgroup width.** Dense GEMV fixes [`B70_SG = 16`](../arcane/include/kernels/dpas/xe2_gemv.hpp#L32-L35).
  Its [Q8_0 code](../arcane/include/kernels/dpas/xe2_gemv.hpp#L2152-L2189)
  pairs `lane` with `lane + 16` and [reduces within the subgroup](../arcane/include/kernels/dpas/xe2_gemv.hpp#L2287-L2296).
  Changing only `sub_group_size` would break the indexing. The
  [ViT ESIMD kernel](../arcane/include/kernels/dpas/xe2_vit_ops.hpp#L32-L60)
  uses explicit vectors with `sub_group_size<1>`. Handle that path separately.

- **Matrix shape and depth.** [Dense joint matrices](../arcane/include/kernels/dpas/xe2_gemv.hpp#L2875-L2885)
  multiply 8×16 by packed 16×16 into 8×16 FP32 accumulators. The
  [quantized ESIMD path](../arcane/include/kernels/dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp#L597-L604)
  calls [`xmx::dpas<8, RC, float>`](../arcane/include/kernels/dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp#L681-L689).
  The first argument is systolic depth 8. The repeat count is 4 or 8.
  [Intel's DPAS header](https://raw.githubusercontent.com/intel/llvm/sycl/sycl/include/sycl/ext/intel/esimd/xmx/dpas.hpp)
  checks depth at compile time. A smaller core count does not imply a smaller depth.

- **G31 numerical behavior.** [Gemma MoE](../arcane/include/kernels/moe/xe2_gemma4_moe_esimd.hpp#L16-L26)
  follows the G31 compiler's `tanh` lowering and uses an explicit add to control
  rounding. Recheck this operator and the [XeBit4 register and spill requirements](../arcane/include/kernels/quant/xe2_xebit4.hpp#L4-L10)
  for each compiler and device image.

## Wave-17C+ adaptation plan

The proposed Wave-17C patch adds build selection, device reporting and CLI
sizing. Kernel selection and per-board validation remain follow-up work.
The line references below identify the proposal in `w17c_multi_intel_gpu.diff`
(SHA-256 prefix `48594ce333e55055`).

1. **Identify each physical card.** Keep [one context per device](../arcane/include/runtime/device.hpp#L458-L467).
   Match the [Level Zero index](../arcane/include/runtime/device.hpp#L1740-L1748)
   to the [PCI address in the load log](../arcane/include/runtime/device.hpp#L2086-L2103).
   Driver order can differ from PCI order. The proposal (lines 95–163) adds
   `device_arch_name` and `DeviceContext::log_geometry()` to both constructors
   that take a device. Log the name, architecture, `max_compute_units`,
   `local_mem_size`, `sub_group_sizes` and `global_mem_size` by default.
   `B70_LOG_DEVICE=0` would silence the log. An unavailable architecture stays
   `unknown`. Cache capabilities independently of logging.

2. **Use the right memory budget.** Lines 167–270 and 290–409 propose
   matching Intel PCI display devices and known
   PVC accelerators, exposing the profile in `doctor`, preferring a homogeneous
   group and reporting `safe_budget_per_rank_gib` and `model_suggestions` in
   `info`. Flag explicit mixed groups, limit them by the smallest budget and
   keep shared-memory devices to one rank. Recheck actual free bytes before load.

3. **Select a legal kernel before tuning it.** Use `max_compute_units` as a
   backend-specific input. Calibrate the work-group and thread budgets per
   architecture and register mode. Do not substitute that raw count for 32 Xe
   cores. Check work-group size, the complete SLM request against
   `local_mem_size`, and the required subgroup width against `sub_group_sizes`.
   Keep the G31 choices as the reference. For another width, compile and test
   a matching lane layout and reduction order. Check XMX operand types, depth,
   repeat count and packed layout with a small operator test. If a requirement
   fails, use a verified exact alternative or report the unsupported operation
   before launch.

4. **Verify peer-to-peer (P2P) transfers per group.** The existing
   [Level Zero API lookup](../arcane/include/runtime/device.hpp#L1905-L1916)
   sets `ipc_ok` when the peer and interprocess communication (IPC) functions
   resolve. [`TPAllReduce::init_p2p`](../arcane/include/runtime/tp_allreduce.hpp#L1802-L1874)
   checks `zeDeviceCanAccessPeer` in **both directions for every pair**,
   exports each partial buffer's allocation and imports it into each reader's context with its
   original offset. The [self-test](../arcane/include/runtime/tp_allreduce.hpp#L1876-L1920)
   checks alignment, rank tags and sums. On setup failure, release mappings,
   report the reason and [stage through the host](../arcane/src/models/qwen4_graph.hpp#L4344-L4360).
   Keep [Inkling's separate exchange-pool checks](../arcane/include/runtime/tp_p2p_ink.hpp#L1399-L1434).
   Compare automatic selection against [`--no-p2p` or `B70_TP_P2P=0`](../arcane/tools/b70_engine.cpp#L1070-L1074)
   with the same [FP32 reduction order](../arcane/include/runtime/tp_allreduce.hpp#L4-L13).

5. **Qualify one board and configuration at a time.** Record the PCI ID,
   driver, image and kernel actually used. Run the
   [shared-expert canary](../arcane/README.md#fast-iteration-vs-g21-aot-validation),
   inspect [compiler and device-image spill diagnostics](XE2_BMG_HARDWARE_LAWS.md#2-intel-oneapi-20261--igc-compiler-traps-do-not-repeat),
   then compare prefill and greedy decode with the same checkpoint, flags and
   prompts on G31. Require exact token IDs and zero new GPU faults. Exercise
   reset and context growth, and record memory use. Repeat for each card count and transfer
   path. The [G21 validation plan](../notes/2026-12-11-arcane-prioritized-backlog.md#d3--g21-qualification-is-per-board)
   tracks B580 and B60 independently.

### Check the profiles without a GPU

From the repository root, run the [CPU-only tests](../cli/test_intel_gpu_profiles.py).
They check identification, memory limits, catalog quantizations and TP floors.
Hardware execution and token parity require the separate checks above.

```bash
python3 -B -m unittest cli/test_intel_gpu_profiles.py
```
