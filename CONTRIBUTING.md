# Contributing

We welcome code, documentation, reproducible measurements and negative results
from Intel Arc Pro B50, B60, B65, B70 and other systems. The reference lab
uses B70s. A B70 rerun only establishes what happened on the tested B70 setup.
Hardware-specific scores stay community-reported until independently checked
on matching hardware.

| I want to… | Start here |
| --- | --- |
| Try a model or report a bug | [Quickstart](README.md#60-second-quickstart) · [Troubleshooting](#troubleshooting) · [What to include](#before-opening-an-issue-discussion-or-pull-request) |
| Change Arcane | [CPU-only checks](#cpu-only-checks) · [Build and test](#develop-arcane) · [Architecture](arcane/ARCHITECTURE.md) |
| Share a patch, recipe or measurement | [Contribution layouts](#pull-requests) · [Verification](#review-and-verification) |

## Develop Arcane

Run the examples in Bash from the **repository root**. Check [CURRENT.md](CURRENT.md)
for protected work on shared lab hosts. Replace paths like `/mnt/fast-ai/llm-models/`
and `/mnt/usb-models/` with your own [model directory](docs/reference-lab-storage.md).

### CPU-only checks

You can test a first change on Linux with Python 3, Git and a C++20 compiler.
No GPU, oneAPI installation or model download is required.

```bash
python3 -B -m unittest tools/test_repository_hygiene.py
python3 -B arcane/scripts/lint-do-not-repeat.py
python3 -B arcane/tests/test_b70_engine_cli_flags.py
python3 -B arcane/tests/test_loader_and_build_safety.py
```

The hygiene tests use disposable repositories. The linter checks the four columns
of the experiment ledger. The two Arcane tests compile host programs in temporary
directories to exercise argument parsing, file loading and build cache behavior.

For changes to quantization, routing, tokenization or reductions, run the
[shared CPU suite](arcane/tests/test_shared_cpu.cpp). Its optional checkpoint
checks print a skip when the lab files are absent.

```bash
test_dir="$(mktemp -d)"
g++ -std=c++20 -O2 -pthread -DB70_SHARED_HOST_ONLY \
  -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
  -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling} \
  arcane/tests/test_shared_cpu.cpp -o "$test_dir/test_shared_cpu" &&
  "$test_dir/test_shared_cpu"
```

### Find the translation unit

Arcane links **seven translation units (TUs)** into one engine. The
[CPU tokenizer](arcane/tools/arcane_tokenizer.cpp) builds separately.

| Change | Source |
| --- | --- |
| CLI, dispatch and worker protocol | [`tools/b70_engine.cpp`](arcane/tools/b70_engine.cpp) |
| Qwen4 GGUF and safetensors | [`qwen4_tu.cpp`](arcane/src/models/qwen4_tu.cpp) |
| Inkling single and wide execution | [`inkling2_tu.cpp`](arcane/src/models/inkling2_tu.cpp) |
| Qwen3.5/3.6/3.8, Ornith and Bonsai | [`qwen35_tu.cpp`](arcane/src/models/qwen35_tu.cpp) |
| LFM3, LFM2/2.5 and LFM2-VL | [`lfm3_tu.cpp`](arcane/src/models/lfm3_tu.cpp) |
| GLM, DeepSeek MLA and DeepSeek-V4.1-Flash | [`mla_moe_tu.cpp`](arcane/src/models/mla_moe_tu.cpp) |
| Gemma-4, DenseGraph and shared XeBit4 switches | [`other_models_tu.cpp`](arcane/src/models/other_models_tu.cpp) |

Keep device headers behind [model factories](arcane/src/models/model_factories.hpp)
so the CLI stays host-only. Use members or function-local statics in inline
functions for shared state. A mutable namespace-scope `static` in a header creates
a separate copy per TU. When [adding a family](arcane/ARCHITECTURE.md#adding-a-model-family),
update dispatch and register any new TU in both `TUS` and `SRCS`.

### Build and test on a B70

Install Intel oneAPI with `icpx` and the Level Zero driver. Use the
[development build](arcane/scripts/build_dev.sh) for the edit and test loop.
It emits portable `spir64` and leaves kernel compilation to the driver.
The first launch pays that cost. Use the same model and prompt for each build.

```bash
source /opt/intel/oneapi/setvars.sh
MODEL=/path/to/Qwen3.5-4B-Q4_K_M.gguf
bash arcane/scripts/build_dev.sh
SYCL_CACHE_PERSISTENT=1 arcane/build/arcane_dev --model "$MODEL" --chat "Explain a solar eclipse." --gen 64
```

Use the [G31 ahead-of-time build](arcane/scripts/build.sh) to check the final
device code. Repeat the same command after an edit. `B70_REUSE_OBJ=1` reuses
objects only when the `.d` dependencies exist and are current and the `.stamp`
still matches the flags, paths and toolchain. The linker always runs.

```bash
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine
arcane/build/arcane --model "$MODEL" --print-dispatch
arcane/build/arcane --model "$MODEL" --chat "Explain a solar eclipse." --gen 64
```

`--print-dispatch` checks routing before loading weights. For HTTP changes,
[run the checkout's server](arcane/README.md#use-your-build-with-b70) and check
the advertised capabilities at `/health`. Stop the foreground server with Ctrl+C.

### B70 hardware invariants

- **128 GRFs and SG16.** Keep the 128-GRF register budget. Use 16-lane subgroups
  for subgroup kernels. Check the final G31 AOT `.ze_info` for **zero spills**
  and record spill/fill, private and scratch bytes for changed kernels.
- **Pageable host RAM only.** Use 4096-byte-aligned pageable buffers for
  [host transfers](arcane/include/runtime/tp_allreduce.hpp) and
  [snapshots](arcane/include/runtime/xe2_host_cache.hpp). Never pin them with
  `sycl::malloc_host` or `mlock`. Give each card its own
  [SYCL context](arcane/include/runtime/device.hpp) and check free VRAM before loading.
- **Exact output.** Keep `-fp-model=precise` and `-ffp-contract=off` across all
  seven TUs. Reserve `B70_SHARED_HOST_ONLY` for host tests and the CPU tokenizer.
  Check the changed kernel against its reference for 0 ULP difference, then
  compare greedy token IDs against the unchanged target at the same quantization
  with full 16-bit KV. Report any lossy result separately.

For speed claims, use fresh prompts with no prompt, KV or response reuse. Record
the workload and repeats from at least two fresh server starts. Keep JIT startup,
prefill, time to first token and decode measurements separate. See the
[quality rules](AGENTS.md#quality-rules-no-cheating-summary).

### Troubleshooting

| Symptom | Next check |
| --- | --- |
| `icpx` missing or wrong device target | Source `/opt/intel/oneapi/setvars.sh`. Use `B70_AOT_TARGET` for [experimental G21 builds](arcane/README.md#experimental-arc-b580b570-developer-build-battlemage-g21). B70 defaults to G31. |
| Build stalls or runs out of memory | Builds sharing an object directory wait on a lock. Inspect `arcane/build/obj/logs/`. Allow at least 5 GiB available for AOT and set `B70_COMPILE_JOBS=1 B70_LINK_JOBS=1` to reduce parallelism. |
| Unexpected rebuild or stale behavior | Check the object's `.d` and `.stamp`. Rebuild with `B70_REUSE_OBJ=0` for a clean comparison. Verify [which server the CLI loads](arcane/README.md#troubleshooting). |
| JIT works but AOT changes output | Compare the build flags, device target, physical card IDs, quantization, KV and draft settings. Include the first differing token and the kernel test result in the report. |

## Before Opening An Issue, Discussion, Or Pull Request

Include, or link to, all of the following:

- GPU model, count, VRAM, and relevant interconnect details, including the
  negotiated PCIe generation/width per selected card and any shared chipset
  uplink, riser, bifurcation, or external enclosure;
- OS, kernel, driver, compiler, and accelerator runtime versions;
- model name and exact revision;
- quantization and any draft/speculative model;
- engine/runtime and exact source commits;
- exact command and relevant environment variables;
- prompt, output, and context lengths, batch size, and concurrency;
- cold/warm/cache and speculative-decoding policy;
- quality gate, its outcome, and any known quality tradeoff;
- output metric definition, score, variance/repeats, and TTFT where available;
- result JSON and log paths or durable public links;
- the closest known-good run and exactly what changed;
- the exact original contribution that should receive credit: a patch/commit,
  recipe delta, measurement packet, or model/intake lead. Keep pre-existing
  project work and third-party material separate.

Never include model weights, API keys, access tokens, passwords, private user
data, or other secrets.

## Pull Requests

Keep changes focused. Preserve successful and failed experiment evidence, and
do not silently replace an old result. Put chronological investigations in
`notes/`, source deltas in `patches/`, reasonable structured artifacts in
`data/`, promoted summaries in `results/`, active research in `experiments/`,
and runnable promoted recipes in `repro/`.

**If you are contributing from outside the reference lab, your work belongs in
`community/`, not in `repro/` or `results/`.** Runnable recipes, patches, and
configurations use `community/<your-handle>-<model>-<topic>/` plus a
`STATUS.md` started from
[`community/STATUS-TEMPLATE.md`](community/STATUS-TEMPLATE.md). Maintainer-run
validation is recorded in the same entry, and the work may be promoted into
`repro/` or `results/` if and when it reproduces on B70.

Measurements or observations without runnable assets belong in
`community/field-reports/<your-handle>/<system-or-topic>/`. They remain
`community-reported`, are not recipe or validation resources, and do not need
a recipe-style `STATUS.md`. Maintainers may check links and arithmetic without
independently validating the benchmark. See
[`community/README.md`](community/README.md) for both layouts. Placing an
unverified result directly into the promoted ledger is the most common reason
a contribution needs maintainer correction.

`CURRENT.md` is the sole authority for active and protected work. Do not move,
rename, clean, rebuild, or otherwise disturb the listed files, processes,
result directories, or external source trees unless the maintainer explicitly
puts them in scope. Treat any locally modified runtime tree as active until
confirmed otherwise.

By submitting a contribution, you represent that you have the right to submit
it and that it may be distributed under this repository's [LICENSE](LICENSE).
Identify code, data, or ideas derived from another source and preserve required
attribution. Do not submit confidential material or code whose license is
incompatible with this repository.

## Review And Verification

Review is manual and task-specific. There is no promise that a submission will
be run, merged, ranked, or submitted elsewhere. Maintainers may inspect a patch
without executing it, request more evidence, reproduce only part of a claim,
or decline changes that are unsafe, too broad, untraceable, or impractical to
validate.

Results must say which of these descriptions applies:

- **community-reported**: evidence supplied by a contributor but not
  independently reproduced here;
- **B70-tested**: the patch was exercised in the reference B70 lab, without
  necessarily reproducing the submitted score;
- **B70-verified**: the stated result and quality gate were produced in the
  reference B70 lab, either as maintainer work or an independent reproduction;
- **matching-hardware verified**: independently checked on the hardware class
  named by the result;
- **invalid or superseded**: failed validation or replaced by better evidence.

See [docs/contribution-verification.md](docs/contribution-verification.md) for
the review procedure. LocalMaxxing is a downstream publication target for
eligible, verified records; it is not the source of truth for this repository.
When a concrete contributed delta is adopted, its contributor and exact source
remain attached to the promoted result. Similar performance or an outside
compilation of existing project work does not transfer authorship of the lab's
recipe or optimization history.

## Risk

Optimization patches can crash software, corrupt output, reduce model quality,
consume substantial power, or destabilize a system. Read [DISCLAIMER.md](DISCLAIMER.md)
and the [LICENSE](LICENSE). Use isolated environments and backups, review every
command, and assume responsibility for your own hardware, data, accounts, and
results.
