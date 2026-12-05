#pragma once
// inkling2_backend.hpp — Embedded Mega-Win #62 Inkling-2-Mini backend entrypoints
// compiled directly from experiments/own-xpu-runtime/inkling2/ into the single unified b70_engine binary.
//
// Each backend lives in its own isolated SYCL translation unit (-fsycl-device-code-split=per_source)
// preserving 100% of Mega-Win #62's hand-tuned ESIMD/SYCL/XMX kernels and 0-ULP numerics with zero
// cross-TU device module contamination for Qwen4 / Gemma4 / Qwen3.5 / Dense graphs.

#ifdef B70_NO_INKLING
#include <cstdio>
namespace b70 {
inline int inkling2_single_main(int, char**) {
    std::fprintf(stderr, "[arcane] built with B70_NO_INKLING=1 (Inkling-2-Mini backend omitted)\n");
    return 2;
}
inline int inkling2_wide_main(int, char**) {
    std::fprintf(stderr, "[arcane] built with B70_NO_INKLING=1 (Inkling-2-Mini wide backend omitted)\n");
    return 2;
}
} // namespace b70
#else
namespace b70 {

// Exact Mega-Win #62 Inkling-2-Mini backend:
//   1x B70 / TP=2 / TP=4, DFlash2 & DSpark speculative decoding, Vision (mmproj), KV cache files, Split.
int inkling2_single_main(int argc, char** argv);

// Exact Mega-Win #62 Inkling-2-Mini Wide backend:
//   B=1..32 multi-sequence decode, Ring9 auto-admission, 2x B70 Split+Pipe, -multi-bench protocol.
int inkling2_wide_main(int argc, char** argv);

} // namespace b70
#endif
