# Arcane (`b70_engine`) architecture

One binary, every model family. `b70_engine` (alias `arcane`) is the lab's own Xe2 SYCL/ESIMD inference runtime for
the Arc Pro B70. It is built from four translation units (Wave-8Z, 2026-12-08) on one shared kernel library.

## Layout

Wave-16A (2026-12-11) made Arcane a top-level tree, `arcane/`, organized by responsibility. It was moved with
`git mv` from `experiments/own-xpu-runtime/b70-engine/` and `experiments/own-xpu-runtime/shared/`, so
`git log --follow` reaches the full history.

```text
arcane/
  include/                 the kernel and runtime library every model uses (formerly ../shared/)
    runtime/               platform.hpp, device.hpp, dispatch_m.hpp, adaptive_mtp_config.hpp, tp_allreduce.hpp,
                           tp_p2p_hc_fused.hpp, tp_p2p_ink.hpp, tp_p2p_ink_host.hpp, xe2_host_cache.hpp, xe2_vmm_kv.hpp
    loaders/               gguf.hpp, safetensors.hpp, tokenizer.hpp, tokenizer_unicode_classes.hpp (+ its generator)
    kernels/dpas/          xe2_gemv.hpp, dense K-quant/IQ4_XS, Q8_0_P, Q4_0_P DPAS, xe2_f32_smalln.hpp
    kernels/moe/           K-quant / IQ3 / IQ1-2 / NVFP4 MoE DPAS, GGUF MoE fast path, Gemma4 MoE ESIMD, shared-expert DPAS
    kernels/attention/     FA2 ESIMD, GQA XMX / split-K, SWA rel-PE, DFlash-2 attention, QSA decode / score / sparse
    kernels/ssm/           GDN XMX, fused GDN, GDN beta/alpha fused, Qwen3.5 fused GDN
    kernels/norm_hc/       xe2_ops.hpp (norms, RoPE, GQA, GLU, routing), HC DPAS, depth mix
    kernels/quant/         XeBit4 (+ DPAS), GGUF I-quants, NVFP4, Inkling ops
    kernels/sampling/      xe2_sampler.hpp
  src/                     engine.hpp + models/ (one graph per architecture, the three model TUs)
  tools/                   b70_engine.cpp (TU 4), b70_cli_args.hpp, ink2_parity.cpp, prompt-lookup capture/replay
  serve/                   universal_server.py + its tests; legacy_inkling2/ (the Inkling-2 server.py/chat.html that
                           release packaging ships)
  share/                   dsp-vocab-freq.txt (DFlash-2 draft shortlist; also copied to <release>/share)
  tests/                   CPU and GPU unit tests (former b70-engine/tests and shared/test_*.cpp), arcane_include.py
  scripts/                 build.sh, build_dev.sh, make-release.sh, run_neo2644.sh, lint-do-not-repeat.py
  build/                   untracked build output (b70_engine, the arcane -> b70_engine alias, objects)
```

Headers keep their file names, and `scripts/build.sh` / `build_dev.sh` put every `include/` directory on the include
path, so `#include "xe2_gemv.hpp"` keeps working unchanged. New code may also write the layout out, for example
`#include "kernels/attention/xe2_fa2_esimd.hpp"`. A test or tool built outside the build scripts needs the same `-I`
list: `tests/arcane_include.py` provides it for Python harnesses, and the CI commands in
`.github/workflows/repository-hygiene.yml` spell it out.

Compatibility: `experiments/own-xpu-runtime/b70-engine` is a committed symlink to `arcane/`, and
`experiments/own-xpu-runtime/shared/` holds one committed symlink per former file (into `arcane/include/...` or
`arcane/tests/`), so frozen packets, `-I experiments/own-xpu-runtime/shared` and old command lines still resolve.
The October/November runtime silos (`engine`, `inkling2`, `stage1`, `stage2`, `research`, `gsq-rco-iq3s`, `ops`,
`serving`, `integration`, `common`, `notes`, `data` and the old top-level plans) live in
`archive/own-xpu-runtime-legacy/`, with a committed symlink at each old path.

| Path | What lives there |
| --- | --- |
| `include/` | The kernel and runtime library every model uses: device/queue/allocation (`runtime/device.hpp`), GGUF and safetensors loaders and tokenizer (`loaders/`), XMX/ESIMD kernels by family (`kernels/*/xe2_*.hpp`), TP allreduce and P2P (`runtime/tp_*.hpp`), quality-mode switches (`runtime/dispatch_m.hpp`). The CPU unit test is `tests/test_shared_cpu.cpp`. |
| `src/engine.hpp` | `b70::UniversalEngine`: host-only facade that loads a GGUF / safetensors model and dispatches it to a graph via the factories below. |
| `src/models/*_graph.hpp`, `inkling2_*.hpp`, `qwen4_dflash2*.hpp` | One thin graph per architecture (`ModelGraph` interface in `model_graph.hpp`). |
| `src/models/model_factories.hpp` | Light, host-only declarations: `make_qwen4_graph_{gguf,safetensors}`, `make_dense_graph`, `make_gemma4_graph`, `make_qwen35_graph`, `b70::NativeInklingEngine`, and the shared XeBit4 runtime switches. No kernel header may be included here. |
| `src/models/qwen4_tu.cpp` | TU 1: Qwen4 (`qwen4exp`). The only file that includes `qwen4_graph.hpp`. |
| `src/models/inkling2_tu.cpp` | TU 2: Inkling-2-Mini native graphs (`Inkling2Graph` 1x/TP2/TP4 + DFlash-2, vision and prefix cache; `Inkling2WideGraph` B<=32), behind `NativeInklingEngine`. |
| `src/models/other_models_tu.cpp` | TU 3: Dense (llama/qwen2/qwen3/phi3/qwen3moe), Gemma4, Qwen3.5/3.6/3.8, plus `engine_set_shared_multi_gpu` / `engine_apply_xebit4_int8_prefill`. |
| `tools/b70_engine.cpp` | TU 4: the CLI, `--serve` stdin/stdout worker protocol, `--wide-bench`, tokenizer front end and the retired-M9 exits (code 2). Host only: its device image is empty. |
| `tools/b70_cli_args.hpp` | Header-only argument and serve-field parsing, shared with `tests/test_shared_cpu.cpp`. |
| `serve/universal_server.py` | OpenAI-compatible HTTP server that drives `b70_engine --serve` workers. |
| `scripts/build.sh` | AOT build (`intel_gpu_bmg_g31`): compiles the 4 TUs in parallel (`B70_COMPILE_JOBS`, default 2), links with `-fsycl-device-code-split=per_source`. Compiler scratch goes to `/mnt/fast-ai/arcane-cache/tmp` when `/mnt/fast-ai` is writable. |
| `scripts/build_dev.sh` | Fast JIT (`spir64`) dev build of the same 4 TUs. Not a merge gate. |
| `scripts/make-release.sh` | Packages the built binary, server and runtime libraries into a release tarball. |

## Build rules

- `B70_REUSE_OBJ=1 scripts/build.sh` reuses an object only if its source and **every header the compiler saw**
  (the `-MMD` list saved as `<obj>.d`) are older than the object. So editing `qwen4_graph.hpp` recompiles only
  `qwen4_tu.o`, editing `inkling2_wide.hpp` only `inkling2_tu.o`, and editing an `include/` header recompiles the
  TUs that include it. Never hand-maintain header lists.
- Every TU is built with the same `COMMON_FLAGS`. A per-TU `-D` that changes a shared header's inline code is an ODR
  violation. In particular, never define `B70_SHARED_HOST_ONLY` in an engine TU; it is for `test_shared_cpu` only.
- Process-wide switches (`xebit4_set_multi_gpu`, `set_xebit4_int8_prefill_enabled`, `set_esimd_hc_up_enabled`,
  `set_verify_chunk_width`, scratch pools, `XeBit4MetaRegistry`, profiler sinks) keep their state in function-local
  statics of `inline` functions or class members, which the linker merges across TUs. Never put mutable state at
  namespace scope as `static` or inside an anonymous namespace in a shared header: every TU would get its own copy.
  A switch set in one TU would then silently not reach kernels compiled in another.
- `tools/b70_engine.cpp` and `src/engine.hpp` include only host-side headers (`gguf`, `safetensors`, `tokenizer`,
  `platform`, `dispatch_m`, `tp_p2p_ink_host`, `adaptive_mtp_config`, `model_graph`, `model_factories`). A new
  model feature that the CLI needs goes behind a function in `model_factories.hpp`, not a graph include.

## Adding a model family

1. Write `src/models/<family>_graph.hpp` implementing `ModelGraph` on top of `include/`.
2. Add its factory to `model_factories.hpp` and implement it in a TU. For a large family, add a new
   `<family>_tu.cpp` and a row in the `TUS` table in `scripts/build.sh` and `SRCS` in `scripts/build_dev.sh`.
3. Dispatch it by architecture name in `UniversalEngine`. The CLI, `--serve`, `--wide-bench` and
   `universal_server.py` then work unchanged.

## No more silos

There is exactly one engine. Never create a standalone per-model engine binary, a copied kernel tree, a
private loader or tokenizer, or a wrapper TU that embeds another runtime. The embedded Mega-Win #62 Inkling
backend was exactly that kind of silo, and it was retired in M9. New kernels go into
`include/kernels/<family>/`, new models into `src/models/`, new CLI behaviour into `tools/`, and every model ships in `b70_engine`.
Experiments may prototype elsewhere (for example the archived `archive/own-xpu-runtime-legacy/inkling2/` benches), but nothing ships until it is ported
here and passes the same gates.
