// isa_wide_dense: compiles only the compact wide attention-projection kernels (src/xmx_dense_wide.hpp: the eight
// XWideEJ instantiations, four shapes x local memory for 9 / 12 groups, at 128 GRF) and the splits they read
// (xd::splite<16> / <32>), for IGC_ShaderDumpEnable machine-code counts (spills, sends, DPAS) and to check that they
// compile alone (IGC 2026.1 crashed on one XDGroupEJ form). The runbook reads the kernels' identities from inside the
// dump's native .asm files (//.kernel), not from file names. Nothing runs on a card: the launches below are reached only
// with --refuse <card>, on an empty job list, and their launcher refuses it before any submission.
//   isa_wide_dense --mode: the build mode (fma or INK_NO_FMA, from INK_CFLAGS), nothing opened; anything else: usage, 2
#include "../../src/xmx_dense_wide.hpp"
#include <cstdio>
#include <cstring>
using namespace ink;
int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "fma";
#endif
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) { std::printf("isa_wide_dense build: %s\n", mode); return 0; }
    if (argc != 3 || std::strcmp(argv[1], "--refuse") != 0) {
        std::fprintf(stderr, "usage: isa_wide_dense --mode | --refuse <card>   (exit 2: usage)\n");
        return 2;
    }
    Device dev(std::atoi(argv[2]));
    xd::EJobs jb; // (nj == 0: every launch below throws in xdw::refuse_jobs, after the kernels are instantiated)
    for (int s = 0; s < 4; ++s)
        for (int cols : {2304, 3072}) {
            try {
                xdw::wide(dev.q, s, jb, cols, xdw::shape_mp(s));
            } catch (const std::exception &) {
            }
        }
    try {
        xdw::split(dev.q, 16, nullptr, 2304, 1, 2304, nullptr);
    } catch (const std::exception &) {
    }
    try {
        xdw::split(dev.q, 32, nullptr, 2304, 1, 2304, nullptr);
    } catch (const std::exception &) {
    }
    return 0;
}
