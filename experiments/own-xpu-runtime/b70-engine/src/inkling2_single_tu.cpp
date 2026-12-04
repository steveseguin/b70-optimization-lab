// inkling2_single_tu.cpp — Isolated SYCL/ESIMD translation unit compiling Inkling-2-Mini Mega-Win #62
// (1x / TP=2 / TP=4 / DFlash2 / DSpark / Vision / Split) directly into the unified b70_engine binary.
// Single source of truth: includes ../../inkling2/tools/ink_run.cpp without duplicating any kernel code.

#include "inkling2_backend.hpp"

#define INK_EMBEDDED_ENTRY b70_inkling2_single_entry

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wignored-attributes"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wconstant-logical-operand"
#pragma clang diagnostic ignored "-Wpsabi"
#endif

#include "../../inkling2/tools/ink_run.cpp"

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#undef INK_EMBEDDED_ENTRY

namespace b70 {

int inkling2_single_main(int argc, char** argv) {
    return b70_inkling2_single_entry(argc, argv);
}

} // namespace b70
