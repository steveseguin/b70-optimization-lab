// isa_wide_moe: compiles only the wide chain's kernels (src/xmx_moe_wide.hpp: plan_wide, split_gather_wide,
// split_once_wide, XSmall3W<0> gate|up, fold_act_wide, XSmall3W<1> down, fold_out_wide) for IGC_ShaderDumpEnable
// machine code, read against isa_xsmall3's dump of the production XSmall3<8, 0/1, 4, 1, 0, 2>: the same body<1/2/4/8>
// (DPAS per body and repeat counts, 2D block loads and stores), no local memory and no barrier in the product kernels,
// spills, GRF mode, instruction counts. Nothing runs; the dump holds these kernels only.
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_wide_moe <out>
#include "../../src/xmx_moe_wide.hpp"
using namespace ink;
__attribute__((noinline))
void isa_wide_moe_probe(sycl::queue &q, MoeGroups g, xw::Plan w, const int32_t *ids, const float *x, uint16_t *P, uint16_t *Hp, float *S, float *Y) {
    constexpr int E = 2304, NFF = 1152, NU = 8, B = 32, K = B * NU, CH = xw::chunk_bound(K, 128), PRS = xw::padded_bound(K);
    const size_t pp = (size_t)PRS * E, hpp = (size_t)PRS * NFF;
    xw::plan_wide(q, ids, K, 128, g, w);
    xw::split_gather_wide(q, g, w, K, x, E, NU, E, P, pp);
    xw::split_once_wide(q, w, B, NU, x, E, E, P, pp);
    xw::small3_wide<0>(q, nullptr, 0, E, NFF, 2 * NFF, NFF / 16, w, CH, P, pp, S, PRS);
    xw::fold_act_wide(q, w, CH, 9, PRS, S, NFF, xm::ActOp{}, Hp, hpp);
    xw::small3_wide<1>(q, nullptr, 0, NFF, NFF, E, E / 32, w, CH, Hp, hpp, S, PRS);
    xw::fold_out_wide(q, w, K, 5, PRS, S, E, Y, E);
}
int main() { return 0; }
