// isa_xsmall3: compiles only the engine's 2-8-token NVFP4 expert kernels, xm::small3<8, 0, 4, 1, 0, 2> (gate|up) and
// xm::small3<8, 1, 4, 1, 0, 2> (down), for IGC_ShaderDumpEnable machine code read against the unpatched tree's: the
// local-memory arguments (bs, hs) and sends, the barrier, spills and instruction counts (Round 12a: the zero tiles and
// their barrier gone, joint_matrix_fill instead). Nothing runs; the dump holds these two kernels only.
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_xsmall3 <out>
#include "../../src/xmx_moe.hpp"
using namespace ink;
__attribute__((noinline))
void isa_xsmall3_probe(sycl::queue &q, MoeGroups g, int tiles) {
    xm::small3<8, 0, 4, 1, 0, 2>(q, nullptr, 0, 2304, 1152, 2304, 72, g, tiles, nullptr, 2304, false, nullptr);
    xm::small3<8, 1, 4, 1, 0, 2>(q, nullptr, 0, 1152, 1152, 2304, 72, g, tiles, nullptr, 1152, false, nullptr);
}
int main() { return 0; }
