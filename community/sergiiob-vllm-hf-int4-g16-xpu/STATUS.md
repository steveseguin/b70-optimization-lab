# `vllm-hf-int4-g16-xpu` (`v0.4.1`) 6× B70 Bare-Metal Multi-GPU Verification

## Classification

| Field | Value |
| --- | --- |
| Evidence level | `B70-tested` |
| Patch review status | read and executed here (source-built 52/52 `bmg_g31` Level Zero kernels + `_l0_native.cpp`) |
| Tested in reference lab | yes (full bare-metal sweep across all 3 checkpoints, `TP=1/2/4` + `6×` `oneCCL` & `TP=2×PP=3` probe) |
| Safe to merge as documentation | yes |
| Eligible for `repro/` or `results/` | community validation report; upstream plugin maintained by `@SergiioB` |

## Provenance

- Contributor: Sergio Barrientos (`@SergiioB` / `@SergiiioBS`)
- Source URL: [`https://github.com/SergiioB/vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu)
- Plugin tag / commit: `v0.4.1` (`6dbc774196582d4dae76540675351be4d8d65940`)
- Checkpoints tested:
  - `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (`6f9d85979264f248c360957e17994a20ca4ce5dd`)
  - `SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ` (`51a0a8570b82715f057f47e700ceb03e1fbb781a`)
  - `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ` (`f216daa33b3b58263e8f168c53cbbcaf9755dc31`)
- Third-party material and attribution: All plugin code and checkpoints by `@SergiioB`; generalized `TP>=2` worker-affinity patch adapted from `SergiioB/intel-arc-pro-b70-inference-cookbook/patches/patch_vllm_worker_affinity.py`.

## Reference Lab Environment

- 6× Intel Arc Pro B70 32 GB (`8086:e223`, `bmg_g31`, PCIe Gen4 ×16 upstream bridges; 4× at 230 W, 2× at 275 W)
- AMD EPYC 9015 (8-core / 16-thread), 15.5 GiB RAM + 36 GiB NVMe swap
- Ubuntu 24.04.4 LTS, Linux `7.0.0-38-generic`, Intel OpenCL / Level Zero / `ocloc` `26.22.38646.7-1~24.04~ppa1`
- Bare-metal isolated Python 3.12 venv: `torch==2.14.0+xpu`, `triton-xpu==3.8.0`, `vllm==0.31.0+xpu`, `vllm-xpu-kernels==0.1.15.4`, `transformers==5.17.0`, `oneccl==2022.1.1`

## What Was Actually Run Here

1. Source rebuild of all 52/52 `bmg_g31` kernels from `hf_int4_kernels.cl` via `ocloc 26.22.38646.7` (0 register spills) and source build of `_l0_native.cpp`.
2. GPU `pytest` suite (`962/970` passed, `1` skipped, `0` functional failures; 8 `128-1408-2816` tests in `wave9d.py` hit `earlyoom` on 15.5 GiB host RAM).
3. Bare-metal `oneCCL/xccl` microbenchmark across 2×, 4×, and 6× B70 (`13.2 µs`, `23.5 µs`, `54.7 µs` for 10 KB BF16 allreduce).
4. Live `vllm serve` + `vllm bench serve` + 3-prompt greedy coherence checks across `Qwen3.8-27B` (`TP=1/2/4` + `6×` attempt), `Nanbeige4.3-33B` (`TP=1/2/4` + `6×` attempt), and `Gemma-4-26B-A4B-it` (`TP=1` eager & XPU graphs).

See [`README.md`](README.md) (or the drop-in upstream template [`2026-12-03-6xb70-steveseguin.md`](2026-12-03-6xb70-steveseguin.md)) for the full tables and all 6 actionable findings.

## Known Issues Found

1. **Silent `TP>=2` decode corruption under default XPU graph capture on `vllm 0.31.0`:** `[onecclAllReduce] ext_oneapi_get_graph()` causes immediate empty EOS (`""`) on greedy prompts while throughput counters still report ~56 tok/s. Workaround: `-cc.cudagraph_mode=none` or `--enforce-eager`.
2. **`TP>=2` `RowParallelLinear` Triton prefill fallback (`M > 8`):** ~7–10 tok/s prefill at `TP=2` triggers vLLM's 60s `shm_broadcast` timeout at default `--max-num-batched-tokens 2048`. Workaround: `--max-num-batched-tokens 256`.
3. **Un-isolated multi-GPU `GPUActive` host RAM mirroring on Linux 7.0 `xe`:** Requires spawn-time per-worker `ZE_AFFINITY_MASK=<card>` isolation generalized to `TP*PP >= 2` (`validation/patch_vllm_worker_affinity_general.py`).
4. **`Qwen3.8-27B` `TP=4` GDN `N=24` decode fallback:** 48 GDN projections shard to `N=24 < 32`, falling off the native decode path (`9.53 tok/s`), whereas `Nanbeige4.3-33B` stays 100% native at `TP=4` (`40.96 tok/s` eager).
5. **`hf_int4_g16_xpu/native_l0.py:128-130`:** Hardcodes Docker `/opt/venv/{include,lib}` instead of `sys.prefix` / `ONEAPI_ROOT`.

## Disposition

Published as a reference-lab `B70-tested` community verification report for `@SergiioB` and multi-B70 users.
