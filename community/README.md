# Community Contributions

This tree holds work contributed from outside the reference lab. It exists so
that contributed evidence can be preserved and credited without being mixed
into the promoted ledger before it has been checked here. Runnable
contributions and informational field reports have different layouts and
different promotion paths.

Nothing in this directory is a lab result unless its entry explicitly records
a reference-lab run. A recipe here may be correct, partially correct,
hardware-specific, or wrong. Read the `STATUS.md` of a runnable entry before
running anything from it. Material under `field-reports/` is informational and
must not be treated as a recipe.

## Boundary Rule

| Directory | Contains | Who may add |
| --- | --- | --- |
| `results/` | Promoted, closed-out result packets | Maintainer, `B70-tested` or better |
| `repro/` | Copy-ready recipes for promoted results | Maintainer, `B70-tested` or better |
| `community/<entry>/` | Contributed runnable work and its validation history | Anyone |
| `community/field-reports/` | Unverified observations from community systems; no runnable assets | Anyone |

A runnable contribution enters `community/` first. It moves into `repro/` or
`results/` only after it reaches `B70-tested` or higher in this lab, and the
move is a separate maintainer commit that records what was actually run. A
`community-reported` entry never enters those directories, however useful it
is. A field report is not a promotion candidate by itself; a separately
identified recipe or result packet must be reproduced before promotion.

This boundary is about evidence provenance, not contributor trust. A careful
contributor with no B70 access produces `community-reported` work by
definition, because the reference hardware is here.

## Runnable Entry Layout

```
community/<contributor>-<model>-<topic>/
  STATUS.md      required; evidence label, provenance, what was tested here
  README.md      the contribution, or a clearly documented maintainer-corrected recipe
  reported/      optional; contributor-reported measurements and source artifacts
  validation/    logs, JSON, and commands from any local validation attempt
```

`STATUS.md` is mandatory and is the first file a reader should open. Copy
[`STATUS-TEMPLATE.md`](STATUS-TEMPLATE.md) to start one. An entry without a
current `STATUS.md` is incomplete regardless of how good its README is.

Material under an entry's `reported/` directory remains
`community-reported`, even when that entry also has separate reference-lab
validation. It is the right place for contributor CSVs, screenshots, and
results that are useful to preserve but have not been reproduced. Keep those
artifacts out of `validation/`, `repro/`, `results/`, `patches/`, and runnable
recipe paths so their evidence status is unambiguous.

The submitted state must remain recoverable from Git history. Maintainers may
correct a contributed `README.md` when that is safer or more useful than
carrying a known-bad copy-ready command, but the correction must be explicit:
identify it in the maintainer note and `STATUS.md`, preserve contributor
authorship/history, and keep contributor-reported claims separate from local
findings. Never silently rewrite provenance or turn a maintainer result into a
contributor claim.

One exception: a maintainer note may be added at the top of a contributed
README, clearly labelled as such and separated from the contributor's text by a
horizontal rule. Its purpose is to stop a reader who lands directly on the file
from mistaking a pending submission for a lab result, and to point at
`STATUS.md`. It states status and directs the reader; it does not argue with
the contribution.

## Field Report Layout

Community measurements and operational observations that do not contribute a
runnable recipe, patch, or configuration belong under
[`field-reports/`](field-reports/):

```
community/field-reports/<contributor>/<system-or-topic>/
  README.md      provenance, environment, review limits, and report index
  <report>.md    reported measurements with narrowly scoped maintainer notes
```

Field reports are always `community-reported` until a separate reference-lab
result reproduces a claim. Link and arithmetic checks may be recorded, but
they do not change the evidence level. Do not put launchers, patches, copy-ready
commands, model resources, or validation artifacts in this tree. If a
submission includes those assets, split them into a normal runnable community
entry and link the field report to it.

The contributor's submitted text remains recoverable from Git history.
Maintainers may reorganize and narrow a report before publication so that an
observation is not mistaken for a project recommendation or a controlled
comparison.

## Evidence Labels

Labels are defined in
[`docs/contribution-verification.md`](../docs/contribution-verification.md) and
are used unchanged here: `community-reported`, `B70-tested`, `B70-verified`,
`matching-hardware verified`, `invalid`, `superseded`.

Two fields are tracked separately in every `STATUS.md` and must not be
collapsed into one:

- **Evidence level** — what this lab has confirmed about the *claim*.
- **Patch review status** — whether the *content* has been read for safety.

A contribution can be safe to read and merge while its performance claim
remains entirely unverified. That is the normal state of a new entry.

## Validation Procedure

Local validation of runnable entries follows the eight-step procedure in
[`docs/contribution-verification.md`](../docs/contribution-verification.md).
Two points matter most in practice and are restated here:

1. **Protect current work.** `CURRENT.md` is authoritative for active lanes.
   Contributed work is validated only when the reference GPUs are free, in
   isolated trees, ports, and result directories, and never by disturbing an
   active runtime tree.
2. **Record negative results.** A contribution that fails to run here is
   evidence, not a non-event. Keep the logs in `validation/` and say plainly in
   `STATUS.md` what failed, on what host identity, and what remains unknown.

When a validation attempt is blocked by local infrastructure rather than by the
contribution itself, say so explicitly. "Not tested here because the box lacked
a container runtime" and "tested here and failed" are different findings and
must not be recorded the same way.

## Runnable Contribution Index

For the wider ecosystem, including Intel’s vLLM stack and independent Arc engines, browse the [B70, Arc and XPU repository directory](../suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory).

| Entry | Contributor | Source | Evidence level | Tested here |
| --- | --- | --- | --- | --- |
| [`vllm-hf-int4-g16-xpu` (`v0.4.1`) 6× B70 bare-metal sweep](sergiiob-vllm-hf-int4-g16-xpu/README.md) ([status](sergiiob-vllm-hf-int4-g16-xpu/STATUS.md)) | [SergiioB](https://github.com/SergiioB) | [vllm-hf-int4-g16-xpu `v0.4.1`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) | `B70-tested` | Yes; bare-metal source kernel build (52/52, 0 spills), 962/970 pytest, 2×/4×/6× `oneCCL`, `TP=1` native pass on Qwen3.8-27B (`32.11`), Nanbeige4.3-33B (`28.63`), Gemma-4-26B-A4B-it (`90.32` / `209.33` C=4), plus first coherent `TP=2`/`TP=4` (`4× B70`, `40.96 tok/s` Nanbeige4.3 eager) and 6 upstream bug findings |
| [Inkling long-prompt attention and Qwen Q8_0 decode candidates](ljedrz-inkling2-sycl/STATUS.md) | ljedrz | [llama.cpp fork](https://github.com/ljedrz/llama.cpp) · [Issue #87](https://github.com/steveseguin/b70-optimization-lab/issues/87) | `community-reported` | Static kernel review and local GGUF tensor-header checks only |
| [Dual-R9700 MXFP4 / DFlash2 throughput review](1337hero-r9700-qwen38-radiance/STATUS.md) | 1337Hero; Radiance and DFlash authors credited in review | [LocalMaxxing run](https://www.localmaxxing.com/en/models/amd/Qwen3.8-27B-Quark-AWQ-MXFP4?run=cmtx76rb70aj0ps014d8a37v9) | `community-reported` | Static image/source review and metric arithmetic only; no AMD/B70 benchmark or integration |
| [Qwen3.8 FP8 prefill/decode classifier fix](dominick253-qwen38-27b-fp8-uniform-decode-alias/STATUS.md) | [dominick253](https://github.com/dominick253); upstream fix by [allenzz-dev](https://github.com/allenzz-dev) | [PR #45](https://github.com/steveseguin/b70-optimization-lab/pull/45) | `community-reported` incident | Original classifier: 15 CPU cases/copy, local tiny-screen failure remains. Separate maintainer GDN phase guard: 120/120 probes and two fresh compiled 12/12 normal-suite comparisons pass; multi-hour incident unverified |
| [Qwen3.8 Flash-Next llama.cpp harness](bbeartheancient-flashnext-harness/STATUS.md) | [bbeartheancient](https://github.com/bbeartheancient) | [reviewed repository commit](https://github.com/bbeartheancient/flashnext-harness/commit/138cb88f326587d1cd9776510b2db0bd6a35455b) | `community-reported` | No contributed code/model run; full static read and clean patch apply check; no FP8 kernel transferable, MTP semantics retained as a cross-check |
| [Qwen3.8 27B Q4_K_M llama.cpp Docker](0xsero-qwen38-27b-q4km-docker/STATUS.md) | [0xSero](https://github.com/0xSero) | [public recipe at reviewed commit](https://github.com/0xSero/qwen38-b70/tree/17323a6b8948a7b4483633e24ba796df0fdb43a9) | `community-reported` | No container/model run; source read and both patch digests matched the lab artifacts; link-only because no source license was present |
| [Qwen3.6 27B FP8 TP2 Docker](dominick253-qwen36-27b-fp8-tp2-docker/STATUS.md) | dominick253 | [PR #9](https://github.com/steveseguin/b70-optimization-lab/pull/9) | `B70-tested` | Yes; recipe runs at 30.171 tok/s median decode, inside the reported range |
| [Qwen3.6 35B UD-Q8_K_XL llama.cpp SYCL](dominick253-qwen36-35b-llamacpp-sycl/STATUS.md) | dominick253 | [PR #14](https://github.com/steveseguin/b70-optimization-lab/pull/14) | `B70-tested` | Yes; corrected MTP-off recipe, semantic/concurrency gates, 34,649-token retrieval, and cold fixed suite |
| [Qwen3.6 35B dynamic-FP8 vLLM Docker](dominick253-qwen36-35b-vllm-fp8/STATUS.md) | dominick253 | [PR #15](https://github.com/steveseguin/b70-optimization-lab/pull/15) | `B70-tested` | Yes; corrected exact-revision TP2 replay and functional gates; the contributor's 128–135 tok/s benchmark was not reproduced |
| [Qwen3.6 27B/35B INT4 vLLM Docker (B2, TP1)](dominick253-qwen36-int4-b2-1gpu/STATUS.md) | dominick253 | [PR #18](https://github.com/steveseguin/b70-optimization-lab/pull/18) | `community-reported` | No reference-lab model run; contributor artifacts preserved and offline-reviewed |
| [Qwen3.6 35B offline-FP8 vLLM B2 TP2](dominick253-qwen36-35b-fp8-b2-tp2/STATUS.md) | dominick253 | [PR #18](https://github.com/steveseguin/b70-optimization-lab/pull/18) | `B70-tested` | Yes; contributor reported 432.17 c12 tok/s; exact model/image/runtime replay reached 268.87 hardened and 286.00 contributor-privilege control; Gen4/Gen3 A/B did not explain the gap |
| [Qwen3.6 27B MTP Q4_K_M llama.cpp SYCL](dominick253-qwen36-27b-llamacpp-sycl/STATUS.md) | dominick253 | [PR #19](https://github.com/steveseguin/b70-optimization-lab/pull/19) | `B70-tested` | Yes; matching-name-and-size official artifact, exact engine commit, one greedy visible-output match, and 2K/32K/120K depth checks passed |
| [Qwen3.6 27B Q8_0 optimized llama.cpp SYCL fork](mndodd-qwen36-27b-llamacpp-sycl/STATUS.md) | [mndodd](https://github.com/mndodd) | [public fork](https://github.com/mndodd/llama.cpp/tree/intel-sycl-optimization) | `B70-verified` target-only TP1/TP2; speculative rows `B70-tested` | Yes; pinned fork plus separated lab patch, matched upstream-derived A/B, TP2 exact-output and TP1/TP2 logits gates, negative graph/profiler findings, and copy-ready build/launch/benchmark recipes |
| [Qwen3.8 27B GPTQ INT4 + native MTP vLLM XPU](sergiiob-qwen38-27b-vllm-xpu/STATUS.md) | SergiioB | [archived intake capsule](sergiiob-qwen38-27b-vllm-xpu/reported/source-manifest.json) | `B70-tested/performance`, `quality-rejected` as the no-loss default | Yes; native FP16 KV reached 34.1605 target-only and 87.6054 MTP4, with MTP parity to its target, but the GPTQ target failed a deterministic Python-result canary passed by Q8/Q4; [decision](sergiiob-qwen38-27b-vllm-xpu/validation/2026-08-16-quality-kv-dtype-decision.md) |
| [Qwen3.8 27B Cold Fusion MTP llama.cpp SYCL](dominick253-qwen38-27b-coldfusion-mtp-llamacpp-sycl/STATUS.md) | dominick253 | [PR #34](https://github.com/steveseguin/b70-optimization-lab/pull/34) | `community-reported` | No reference-lab run; b10472 short probe 38.4 tok/s retained; 2026-08-18 refresh on b10488-7 / kernel 7.0.0-30 re-measured 22.73 tok/s |
| [Qwen3.6 35B-A3B uniform-decode shape-alias repro & fix](bosd-qwen36-35b-a3b-uniform-decode-alias/STATUS.md) | [bosd](https://github.com/bosd) | [PR #47](https://github.com/steveseguin/b70-optimization-lab/pull/47) | `community-reported` | No reference-lab run; independent second-host repro corroborating [PR #45](https://github.com/steveseguin/b70-optimization-lab/pull/45) and upstream `vllm#53059` |
| [Strata / Flash-Next quantization intake](niko1221-strata-flash-next-quants/STATUS.md) | [Niko1221](https://github.com/Niko1221) | [Strata `61b3fb5`](https://github.com/Niko1221/Strata/tree/61b3fb5dd3f1e8ec09cf7e4e05208bc6d3c46406) | `community-reported` | Bounded source, JSON, and size-arithmetic review only; no model payload or B70 run |
| [OpenVINO GenAI on Arc Pro B70 (Qwen2.5-7B INT4)](bosd-openvino-genai-b70/STATUS.md) | [bosd](https://github.com/bosd) | [PR #77](https://github.com/steveseguin/b70-optimization-lab/pull/77) | `B70-verified` (throughput/install; greedy-repeat caveat) | Yes (2026-10-23); both OpenVINO arms and llama.cpp-SYCL baseline reproduced within 2% on one B70; no exactness gate |
| [Qwen3.6 35B-A3B GPTQ-Int4 vLLM TP2 (llm-scaler 0.31.0-b1-experimental)](bosd-qwen36-35b-a3b-tp2/STATUS.md) | [bosd](https://github.com/bosd) | [PR #86](https://github.com/steveseguin/b70-optimization-lab/pull/86), [PR #126](https://github.com/steveseguin/b70-optimization-lab/pull/126) | `community-reported` | No; local GPTQ export with no published source. Static read, link, and arithmetic checks; PR #126 resolved the cold-start c1 (10.6 vs warm `lmx` 16.1), explained `(x/y)` stream counts, added `ZE_AFFINITY_MASK` override, and recorded Docker Hub digests |
| [Qwen4 35B-A3B FP8 vLLM XPU TP2 (MTP2, Engram RAM, online FP8 dense)](dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/STATUS.md) | [dominick253](https://github.com/dominick253) | [PR #125](https://github.com/steveseguin/b70-optimization-lab/pull/125) · [vLLM fork `1cdfe5e09`](https://github.com/dominick253/vllm/tree/dom/qwen4-xpu-b70-hcfp8) | `community-reported` | No reference-lab run yet; static audit verified `SHA256SUMS`, patch hash, JSONL/quality numbers, and hygiene; claim registered in [`claims/dominick253-qwen4-35b-a3b-fp8-vllm-tp2.json`](../claims/dominick253-qwen4-35b-a3b-fp8-vllm-tp2.json) |

## Field Report Index

| Collection | Contributor | Source | Evidence level | Reviewed here |
| --- | --- | --- | --- | --- |
| [TRX50 with Arc Pro B70/B60](field-reports/bosd/trx50-2xb70/README.md) | bosd | [PR #16](https://github.com/steveseguin/b70-optimization-lab/pull/16), [PR #17](https://github.com/steveseguin/b70-optimization-lab/pull/17) | `community-reported` | Documentation, links, semantics, and arithmetic only; benchmarks not reproduced |
| [Qwen3.8 on Arc Pro B65](field-reports/boyter/arc-pro-b65-qwen38/README.md) | boyter | X post relayed by maintainer; source URL/raw logs not captured | `community-reported` | Hardware specifications cross-checked; benchmark not reproduced and comparison identity incomplete |
| [mlx.fast Qwen3.8 27B Apple Silicon challenge](field-reports/kydo/mlxfast-qwen38-27b-mlx-challenge/README.md) | Kydo (`@0xkydo`) | X post relayed by maintainer 2026-08-21; original URL not captured | `community-reported` | Reviewed for transferable spec-decode ideas and scoring/gate design; Apple Silicon numbers not reproduced and not B70-applicable |

## External Xe2 / B70 & LLM Inference Optimization Sources Radar

We monitor these sources for ideas, implementation comparisons and attribution.
Contributor results remain `community-reported`. Each linked `STATUS.md` records
what the lab tested separately. For lab-verified Arcane measurements, see the
[Arcane v1.6 results and verification records](../docs/release-notes/arcane-v1.6-universal.md#how-to-read-the-numbers).
Credit any technique we adopt at the point of use, with the source revision
and the matching lab comparison.

### Runtimes and forks

The [December 12 Xe2 deep dive](../notes/2026-12-12-xe2-competitor-deep-dive.md)
compares source, launch geometry and offline BMG-G31 compiler metadata against Arcane.
The [engineering matrix](../notes/2026-12-12-xe2-competitor-deep-dive.md#ranked-engineering-matrix)
separates experiments worth screening from work Arcane already covers. No model ran in this review.

| Source | Revision reviewed | Status and useful comparison |
| --- | --- | --- |
| [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) | [`7673686f5c`](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/version.hpp) | v0.14.1 with the v0.14.0 pack. Follow [paged KV admission](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/kv_pool_admission.hpp), [long-row QSA](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_qsa_topk.hpp), [host COW](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/qwen4_prefix_cache.hpp) and [Gemma-4 reuse](https://github.com/SergiioB/xe-serve/blob/7673686f5c70dc4375b8d9001a13ad379e3b026d/src/gemma4_prefix_cache.hpp). The [v0.9.0 release](https://github.com/SergiioB/xe-serve/releases/tag/v0.9.0) is the historical starting point. |
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | [`a834609124`](https://github.com/ashhart/TensorFold/blob/a834609124c43dba0c854c0fced66268fd63c61f/zig/src/native/xpu_flashnext.zig#L154-L164) | Upstream OpenCL/Level Zero dispatch. Both tolewis series below merged. Several paths remain opt-in. [Recorded command lists #6771](https://github.com/ashhart/TensorFold/pull/6771) remained open at review. |
| [tolewis/TensorFold](https://github.com/tolewis/TensorFold) | [`cc4d03a2fe`](https://github.com/tolewis/TensorFold/blob/cc4d03a2feac8f7720fa2b0182061b5b8d4d2cb2/zig/kernels/xpu/flashnext/fn_hc_prefill.cl#L337) | Fork-specific HC kernels coexist with earlier and later selectors. Trace [exact GDN #6769](https://github.com/ashhart/TensorFold/pull/6769), [DF2 #6796](https://github.com/ashhart/TensorFold/pull/6796) and [host snapshots #6767](https://github.com/ashhart/TensorFold/pull/6767) through the upstream PRs. |
| [supernovae/TensorFold](https://github.com/supernovae/TensorFold) | [`6bc82acac4`](https://github.com/supernovae/TensorFold/tree/6bc82acac41737e7159f2b597b562d12bf437291) | Main predates the B70 work. Use merged [four-card sparse-index exchange #6432](https://github.com/ashhart/TensorFold/pull/6432) and [FP8 GDN prefill #6433](https://github.com/ashhart/TensorFold/pull/6433) for implementation and negative controls. |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | [`8498899ac1`](https://github.com/vllm-project/vllm/blob/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13/vllm/models/qwen4_exp/xpu/ops/qsa.py#L658-L698) | [Artur Fierka’s XPU #71939](https://github.com/vllm-project/vllm/pull/71939) merged December 8. Compare BF16 QSA splits and PLE staging separately from [dominick253’s earlier fork packet](dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/STATUS.md). |
| [ljedrz/llama.cpp](https://github.com/ljedrz/llama.cpp) | [Pinned review](ljedrz-inkling2-sycl/STATUS.md) | Inkling long-prompt attention and Q8_0 decode. Source and tensor headers only. |
| [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Discovery | Weight layouts, repacking and CPU/GPU expert placement. |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Upstream SYCL | Use a matched upstream control for forks. [mndodd’s review](mndodd-qwen36-27b-llamacpp-sycl/STATUS.md) separates verified target-only TP1/TP2 from tested speculation. |

### Contributor and patch index

| Contributor | Specific work and evidence limits |
| --- | --- |
| [Danmoreng](https://github.com/Danmoreng) | [xe-serve pool proposal #25](https://github.com/SergiioB/xe-serve/issues/25) and [Qwen4 kernels #53](https://github.com/SergiioB/xe-serve/pull/53). The reported XeBit4 bundle uses INT8 KV. |
| [vogeligor-oss](https://github.com/SergiioB/xe-serve/issues/43) and [timnevits](https://github.com/SergiioB/xe-serve/issues/55) | B580 observations, [mixed B70 workload](https://github.com/SergiioB/xe-serve/issues/25) and B65 concurrency and cache-miss reports. Keep device identities separate. |
| [jonasrodrigues93](https://github.com/SergiioB/xe-serve/pull/105) | [Gemma-4 E4B #76](https://github.com/SergiioB/xe-serve/pull/76) and mmap-backed Tier-2 block release in #105. Eviction accounting and resident host memory can diverge. |
| [tolewis](https://github.com/tolewis) · #7348–7353 | [Shared expert](https://github.com/ashhart/TensorFold/pull/7348), [phase arena and PLE](https://github.com/ashhart/TensorFold/pull/7349), [single-launch QSA](https://github.com/ashhart/TensorFold/pull/7350), [shortlist and TP top-16](https://github.com/ashhart/TensorFold/pull/7351), [async DF2](https://github.com/ashhart/TensorFold/pull/7352), [TP2 spin and HC](https://github.com/ashhart/TensorFold/pull/7353). The offline [spill comparison](../notes/2026-12-12-xe2-competitor-deep-dive.md#router-and-experts) found higher SLM and no reported spill on either build. |
| tolewis · #7480–7485 | [Compaction barrier](https://github.com/ashhart/TensorFold/pull/7480), [host-cache DMA](https://github.com/ashhart/TensorFold/pull/7481), [PLE lookahead](https://github.com/ashhart/TensorFold/pull/7482), [WY and norm](https://github.com/ashhart/TensorFold/pull/7483), [upmix, router and combine](https://github.com/ashhart/TensorFold/pull/7484), [sequence-parallel HC](https://github.com/ashhart/TensorFold/pull/7485). The enabled WY run reported 199/320 matching positions. It fails the lossless gate. |
| [SergiioB](https://github.com/SergiioB) | The [INT4 G16 sweep](sergiiob-vllm-hf-int4-g16-xpu/STATUS.md) and [GPTQ MTP quality decision](sergiiob-qwen38-27b-vllm-xpu/STATUS.md) have separate lab records. Neither validates xe-serve performance. |

### Technique lookup

[lxe/inference-optimization](https://github.com/lxe/inference-optimization) is a CC0 discovery index.
[`eae24f7053`](https://github.com/lxe/inference-optimization/tree/eae24f705385ac425f33048988bb196db53dc083/techniques)
contained 824 Markdown entries, consistent with the [December 10 survey](../suggestions/findings/sources.md#b70--inference-optimization-community-sources-added-2026-12-10).
Search the [FTS5 JSON API](https://inference-optimization.lxe.co/api/techniques) or follow
[unread final-layer work](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/prefill-batching/unread-last-layer-skip-breakable-cuda-graph.md),
[rejected-row proposals](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/reanchor-drafts-from-rejected-rows.md) and
[draft index reuse](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/attention-kernels/sparse-indexer-reuse-across-draft-steps.md).
Follow each entry’s lineage to the original author before assigning credit.

### B70 recipes and field reports

- [dominick253/b70-benchmark-lab](https://github.com/dominick253/b70-benchmark-lab)
  and [dominick253/vLLM](https://github.com/dominick253/vllm) cover B70 benchmarking and XPU work.
  - **vLLM XPU** · Qwen3.6 [27B FP8 TP2](dominick253-qwen36-27b-fp8-tp2-docker/STATUS.md), [35B dynamic FP8](dominick253-qwen36-35b-vllm-fp8/STATUS.md), [35B offline FP8](dominick253-qwen36-35b-fp8-b2-tp2/STATUS.md) and [INT4](dominick253-qwen36-int4-b2-1gpu/STATUS.md) · [Qwen3.8 decode dispatch](dominick253-qwen38-27b-fp8-uniform-decode-alias/STATUS.md) · [Qwen4 FP8 TP2](dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/STATUS.md)
  - **llama.cpp SYCL** · Qwen3.6 [27B Q4_K_M](dominick253-qwen36-27b-llamacpp-sycl/STATUS.md) and [35B UD-Q8_K_XL](dominick253-qwen36-35b-llamacpp-sycl/STATUS.md) · [Qwen3.8 Cold Fusion MTP](dominick253-qwen38-27b-coldfusion-mtp-llamacpp-sycl/STATUS.md)
- [bosd](https://github.com/bosd) contributed the `bosd-*` lanes for
  [OpenVINO GenAI](bosd-openvino-genai-b70/STATUS.md),
  [vLLM TP2](bosd-qwen36-35b-a3b-tp2/STATUS.md) and
  [uniform-decode aliasing](bosd-qwen36-35b-a3b-uniform-decode-alias/STATUS.md),
  plus the [TRX50 B70/B60 field reports](field-reports/bosd/trx50-2xb70/README.md).
- [thebaronofsd’s Arcane tool-calling recipe](https://github.com/thebaronofsd/arcane-tool-calling-recipe)
  accompanies reports on [Qwen4 prefix-cache restoration (#272)](https://github.com/steveseguin/b70-optimization-lab/issues/272),
  [`chatml_qwen` name-tag parsing (#278)](https://github.com/steveseguin/b70-optimization-lab/issues/278)
  and [dual-B70 serving and agent errors (#327)](https://github.com/steveseguin/b70-optimization-lab/issues/327).
  For Open WebUI integration, compare [Arcane’s model discovery and tool-call handling](../docs/release-notes/arcane-v1.6-universal.md#sampling-serving-and-tools).
  Keep prefix-cache replay timings separate from cold prompts.
