# `b70_engine` — Single-Binary Unified Xe2 SYCL/ESIMD/XMX GGUF Engine (`v0.9-universal`)

One single native Xe2 SYCL/ESIMD/XMX executable (`bin/b70_engine`, strict-IEEE `-fp-model=precise -ffp-contract=off`, `intel_gpu_bmg_g31` AOT) running **every** native Arc Pro B70 model architecture — **zero `llama.cpp`, zero Intel oneAPI install required** — shipped in the `89.2 MiB` zero-oneAPI release ([`b70-runtime-v0.9-universal`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.9-universal)).

## Unified Architectures in One Binary (`b70_engine`)
- **Qwen4-35B-A3B (`qwen4exp`, Wave-4):** Hyper-Connections (`HC=4`), lazy-`mmap` + multi-threaded `pread()` PLE, hybrid GDN + QSA, planar `Q6_K_P` + 2×-occupancy `grf_size<128>` 256×8 MoE XMX DPAS, extended `--mtp 0..7` + 100% lossless confidence-gated `--mtp-adaptive`, replicated local `blk.40` MTP, dedicated hardware Level Zero BCS||CCS pipelined TP=1/2/4 prefill, and continuous wide-batching (`--slots 1..32`).
- **Inkling-2-Mini (`inkling2` / `inkling2_loop`, Mega-Win #62 embedded):** Both `ink_run` (1×/TP2/TP4, DFlash2, DSpark, Vision, Cache, Split) and `ink_run_multi` (Wide `B=1..32`, Ring9, 2× Split+Pipe, `-multi-bench`) compiled directly into `b70_engine` via `-fsycl-device-code-split=per_source` (0 codegen drift across all 7,993 `.ze_info` kernels), with auto-dispatch on GGUF architecture plus compatibility symlinks `ink_run`, `ink_run_multi`, `inkling2` -> `b70_engine`.
- **Universal Shared Xe2 Core:** `gemma4` (dense & 128-expert MoE), `qwen35` / `qwen35moe` / `qwen3.8` (hybrid Gated DeltaNet), `qwen3` / `qwen3moe`, `qwen2`, `llama`, and `phi3` with native zero-dependency GGUF BPE tokenizer, FP16 (`lossless`) & Q8_0 (`balanced`, `-47%` KV VRAM) KV caches, 1×/2×/4× TP, and Grouped MoE exact-split Xe2 XMX DPAS prefill.
- **Zero-oneAPI & Zero-Python-Dependency Serving:** Bundles all 9 redistributable Intel SYCL + Level Zero UR + UMF libraries in `lib/`, plus Python stdlib-only `serve/universal_server.py` (continuous wide-batching `--slots 2..32`, multi-replica DP `--replicas`, `--mtp 0..7 --mtp-adaptive`) and `server.py`.

## Verified Hardware Highlights (`b70_engine v0.9-universal`, Intel Arc Pro B70)

| Model | Topology | Decode / Prefill (FP16 KV) | Parity & Receipts |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `1× B70` | **120.5** plain / **182.6** MTP (`190.5` Adapt5) · **2,952–2,998** P256 · **643.9** Wide-32 | **161.76 tok/s LMX #5** (beats RTX PRO 6000 Blackwell @ `152.50`! `cmx97auu201dwmf01vpe87791`); 128/128 & 32/32 exact |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `2× B70 TP=2` | **213.2** Adapt5 · **4,065** warm P512 | **190.06 tok/s LMX #4** (`cmx97av2p01e1mf01fkcqzi8b`); exact |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `4× B70 TP=4` | **253.0–267.1** Adapt5 · **3,743–4,027** P512 | **221.28 tok/s LMX #1 OVERALL** (`cmx97avch01e6mf01uu5t8q0q`); 128/128 & 32/32 exact |
| **Inkling-2-Mini** (`UD-IQ4_XS`+DF2) | `1× / 4× / Wide` | **110.5** 1× Plain / **254.8** 1× DF2 / **338.9** 4× DF2 / **697.9** 1× `W=32` (`806.6` 2×) | 128/128 & 319/319 bit-exact + `W=32` `IDENTICAL` vs frozen Win #19 oracle |
| **Gemma 4 26B-A4B** (`UD-Q8_K_XL`) | `1× B70` | **62.2–68.3 tok/s** dec · **854.1 tok/s** 256t Grouped MoE XMX pref | 32/32 exact |
| **Qwen3.8-27B** (`Q4_K_M`) | `1× / 2× B70` | **16.6–23.7** (1×) / **23.6** (2× TP=2) · **291.6 tok/s** 256t XMX pref | 96/96 exact |

## Quick Start

```bash
# Via b70 CLI (auto-downloads b70-runtime-v0.9-universal with SHA-256 verification)
b70 run qwen4-35b-a3b                          # 1x B70 (or --gpus 2 / --gpus 4)
b70 run inkling-2-mini                         # Embedded Mega-Win #62 single/TP/wide
b70 serve /path/to/any-model.gguf              # Gemma 4, Qwen 3.5/3.6/3.8, Llama, Qwen2/3, Phi-3/4

# Or build from source (requires Intel oneAPI icpx)
bash arcane/scripts/build.sh arcane/build/b70_engine
```


## Qwen4: replay a full prompt or append new tokens

For direct single-slot `arcane --serve` clients, the two operations are different:

| What the client is sending | Worker sequence |
| --- | --- |
| A fresh, identical, or growing **full prompt** | `R`, wait for `@@OK`, then `F <all prompt IDs>`, wait for `@@FED`, then `G <limit>`. |
| More unprocessed IDs for the **same live sequence** | `F <new IDs only>`. Without `R`, `F` appends at the current position, subject to the remaining context limit. |

A bare `F` is not a prefix-match or rewind request. `@@FED` means that the submitted IDs were accepted. It does not establish that they replaced the previous prompt. Do not send the full transcript again without resetting, even if the worker accepts it.

[Arcane v1.5’s Qwen4 graph](https://github.com/steveseguin/b70-optimization-lab/blob/fcfd381a4cd166694fe929e71caaf9abd6d8f1d5/experiments/own-xpu-runtime/b70-engine/src/models/qwen4_graph.hpp#L4489-L4546) can match a retained prefix **after** `R` clears the live sequence. This is the in-process pageable host cache, not Inkling’s `--cache-load` / `--cache-save` file format. On builds with this cache, `B70_HOST_CACHE=auto` enables it for single-slot serving, `B70_HOST_CACHE=0` is the control, and `B70_HOST_CACHE_MB` caps its budget (default 1,024 MiB). It does not persist across worker restarts. Do not assume older binaries have the same cache support.

Check `@@FED ... restored=N eval=M` for each request. A hit has `N > 0`; `N + M` should equal the submitted count. A miss evaluates the prompt normally. Budget, a compatible retained token prefix, and the model/worker settings all matter. For a first test, use one greedy worker and the same model and flags for all runs. Compare cold, identical, and growing **reset** requests, then repeat with cache disabled. With sampling, Qwen4 can reuse an eligible prefix but still evaluates at least the last prompt token and does not save a sampled next token.

### Qwen4 prefix reuse over HTTP

Start with one replica and one slot. Send a cold prompt, the same full prompt again, then a growing full prompt, with the same model, flags, and greedy settings. Compare with a fresh process using `B70_HOST_CACHE=0`. Check [`usage.prompt_tokens_details.cached_tokens` in the v1.5 HTTP server](https://github.com/steveseguin/b70-optimization-lab/blob/fcfd381a4cd166694fe929e71caaf9abd6d8f1d5/experiments/own-xpu-runtime/b70-engine/serve/universal_server.py#L3536-L3544). For OpenAI-style streaming, send `"stream_options": {"include_usage": true}` and read usage from the final frame. Do not count an initial SSE metadata frame as the first generated token. Missing cache accounting is not a confirmed miss.

[Contributor report on v1.5](https://github.com/steveseguin/b70-optimization-lab/issues/272#issuecomment-7601540615): one Arc Pro B70, one slot, Qwen4-35B-A3B UD-Q4_K_XL, Q8_0 KV, balanced mode, 4,096 MiB host-cache budget. Reported time to first token was **11.70 s cold**, **0.20 s for an identical 22,334-token replay** (22,334 cached tokens), and **0.24 s for a growing replay**. These are the contributor’s measurements for that workload, not fresh-prompt performance or a 44K measurement.

The cache is per worker. An identical follow-up can go to a different, still-cold replica because [v1.5 routing does not look at cached prefixes](https://github.com/steveseguin/b70-optimization-lab/blob/fcfd381a4cd166694fe929e71caaf9abd6d8f1d5/experiments/own-xpu-runtime/b70-engine/serve/universal_server.py#L2925-L2952). Test multiple replicas separately and check at least the first three identical requests from a cold start.

## Experimental Arc B580/B570 developer build (Battlemage G21)

The released Arc Pro B70 build still defaults to `intel_gpu_bmg_g31`. For kernel development on Intel's [Arc B580/B570 G21 target](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-1/ahead-of-time-compilation.html), use an installed oneAPI toolchain that advertises `intel_gpu_bmg_g21`:

```bash
B70_AOT_TARGET=intel_gpu_bmg_g21 B70_REUSE_OBJ=0 \
  bash arcane/scripts/build.sh
```

That builds `/tmp/arcane-g21-build/arcane-g21` with a separate `obj-g21` directory. For a custom output path use a separate directory from B70 builds. Use `B70_AOT_TARGET`, not `-fsycl-targets` in the compile-only `B70_CFLAGS`. G21 uses the active oneAPI toolchain by default instead of automatically selecting the project's staged G31-tuned ocloc; explicitly set `B70_USE_NEO2644_OCLOC=1` only for a separately pinned comparison. This mode does not change release packaging, the CLI's installed engine, or GPU selection.

Before relying on this build, verify the embedded device image targets G21, isolate one G21 device, and compare the same small GGUF, flags, prompt, and generated token IDs against a known-good B70 build. Include one kernel canary relevant to the code you plan to develop, with device faults and build spill/scratch diagnostics recorded. A successful host option test does not establish compatibility or performance on the card.

### Fast iteration vs. G21 AOT validation

For kernel iteration, the existing `build_dev.sh` is a separate, portable SPIR-V JIT path. It doesn't need `B70_AOT_TARGET`; the selected card and driver compile the kernels at runtime. A successful JIT test is useful, but it does not validate the G21 ahead-of-time (AOT) image or its spill/scratch behavior.

```bash
bash arcane/scripts/build_dev.sh /tmp/arcane-g21-dev/arcane_dev
```

For an AOT canary that needs **no model download**, compile the existing XeBit4 shared-expert test for G21. Set `G21_CARD` to the intended card's Level Zero index under PCI device ordering and confirm the test's printed device name before interpreting the result.

```bash
: "${G21_CARD:?Set G21_CARD to the verified Level Zero index of the G21 card}"
ARCANE_INC=(-Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders)
for k in dpas moe attention ssm norm_hc quant sampling; do ARCANE_INC+=("-Iarcane/include/kernels/$k"); done
icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -Wall -Wextra \
  -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
  -Wno-overriding-option "${ARCANE_INC[@]}" arcane/tests/test_shexp_hc_gpu.cpp \
  -o /tmp/arcane-g21-shexp-gate
ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZE_AFFINITY_MASK="$G21_CARD" \
  ONEAPI_DEVICE_SELECTOR='level_zero:*' /tmp/arcane-g21-shexp-gate gate
```

A pass checks the shared-expert gate/up and down kernels and HC/FWHT against their references with synthetic inputs. It does not validate every Arcane kernel or replace the full-engine token-parity test above. Keep G31 AOT validation for B70 changes.
