# Arcane (`b70_engine`) architecture

One binary, every model family. `b70_engine` (alias `arcane`) is the lab's own Xe2 SYCL/ESIMD inference runtime for
the Arc Pro B70. It is built from four translation units (Wave-8Z, 2026-12-08) on one shared kernel library.

## Layout

| Path | What lives there |
| --- | --- |
| `../shared/` | The kernel and runtime library every model uses: device/queue/allocation (`device.hpp`), GGUF and safetensors loaders, tokenizer, XMX/ESIMD GEMV and MoE kernels (`xe2_*.hpp`), TP allreduce and P2P (`tp_*.hpp`), quality-mode switches (`dispatch_m.hpp`), plus the CPU unit test `test_shared_cpu.cpp`. |
| `src/engine.hpp` | `b70::UniversalEngine`: host-only facade that loads a GGUF / safetensors model and dispatches it to a graph via the factories below. |
| `src/models/*_graph.hpp`, `inkling2_*.hpp`, `qwen4_dflash2*.hpp` | One thin graph per architecture (`ModelGraph` interface in `model_graph.hpp`). |
| `src/models/model_factories.hpp` | Light, host-only declarations: `make_qwen4_graph_{gguf,safetensors}`, `make_dense_graph`, `make_gemma4_graph`, `make_qwen35_graph`, `b70::NativeInklingEngine`, and the shared XeBit4 runtime switches. No kernel header may be included here. |
| `src/models/qwen4_tu.cpp` | TU 1: Qwen4 (`qwen4exp`). The only file that includes `qwen4_graph.hpp`. |
| `src/models/inkling2_tu.cpp` | TU 2: Inkling-2-Mini native graphs (`Inkling2Graph` 1x/TP2/TP4 + DFlash-2, vision and prefix cache; `Inkling2WideGraph` B<=32), behind `NativeInklingEngine`. |
| `src/models/other_models_tu.cpp` | TU 3: Dense (llama/qwen2/qwen3/phi3/qwen3moe), Gemma4, Qwen3.5/3.6/3.8, plus `engine_set_shared_multi_gpu` / `engine_apply_xebit4_int8_prefill`. |
| `tools/b70_engine.cpp` | TU 4: the CLI, `--serve` stdin/stdout worker protocol, `--wide-bench`, tokenizer front end and the retired-M9 exits (code 2). Host only: its device image is empty. |
| `tools/b70_cli_args.hpp` | Header-only argument and serve-field parsing, shared with `test_shared_cpu.cpp`. |
| `serve/universal_server.py` | OpenAI-compatible HTTP server that drives `b70_engine --serve` workers. |
| `scripts/build.sh` | AOT build (`intel_gpu_bmg_g31`): compiles the 4 TUs in parallel (`B70_COMPILE_JOBS`, default 2), links with `-fsycl-device-code-split=per_source`. |
| `scripts/build_dev.sh` | Fast JIT (`spir64`) dev build of the same 4 TUs. Not a merge gate. |
| `scripts/make-release.sh` | Packages the built binary, server and runtime libraries into a release tarball. |

## Build rules

- `B70_REUSE_OBJ=1 scripts/build.sh` reuses an object only if its source and **every header the compiler saw**
  (the `-MMD` list saved as `<obj>.d`) are older than the object. So editing `qwen4_graph.hpp` recompiles only
  `qwen4_tu.o`, editing `inkling2_wide.hpp` only `inkling2_tu.o`, and editing a `shared/` header recompiles the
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

1. Write `src/models/<family>_graph.hpp` implementing `ModelGraph` on top of `shared/`.
2. Add its factory to `model_factories.hpp` and implement it in a TU. For a large family, add a new
   `<family>_tu.cpp` and a row in the `TUS` table in `scripts/build.sh` and `SRCS` in `scripts/build_dev.sh`.
3. Dispatch it by architecture name in `UniversalEngine`. The CLI, `--serve`, `--wide-bench` and
   `universal_server.py` then work unchanged.

## No more silos

There is exactly one engine. Never create a standalone per-model engine binary, a copied kernel tree, a
private loader or tokenizer, or a wrapper TU that embeds another runtime. The embedded Mega-Win #62 Inkling
backend was exactly that kind of silo, and it was retired in M9. New kernels go into
`shared/`, new models into `src/models/`, new CLI behaviour into `tools/`, and every model ships in `b70_engine`.
Experiments may prototype elsewhere (for example `../inkling2/` benches), but nothing ships until it is ported
here and passes the same gates.
