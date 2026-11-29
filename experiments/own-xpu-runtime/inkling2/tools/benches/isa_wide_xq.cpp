// isa_wide_xq: compilation-only probe for every new XSmallQWide product and its plan/gather/sum chain. Nothing runs.
// Dump with IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_wide_xq <out>; inspect numGRF=128,
// GRF/flag spills, local memory/barriers and the unchanged XFullQ body<1/2/4/8> DPAS sequences.
#include "../../src/xmx_q_wide.hpp"
using namespace ink;
__attribute__((noinline))
void isa_wide_xq_probe(sycl::queue &q, MoeGroups g, xqw::WideQ &w, const int32_t *ids, const float *x, float *X, float *Y) {
    constexpr int B = 32, K = B * 8, NE = 128, E = 2304, NFF = 1152, CH = xw::chunk_bound(K, NE), PRS = xw::padded_bound(K);
    const xm::ActOp op{nullptr, 4.0f, 25.0f};
    xw::plan_wide(q, ids, K, NE, g, w.p);
    xw::split_gather_wide(q, g, w.p, K, x, E, 8, E, w.P, w.pp);
    xw::split_once_wide(q, w.p, B, 8, x, E, E, w.P, w.pp);
    xq::xsum(q, x, E, nullptr, 0, B, E, X);
    xqw::small_q_wide_f<xq::F_Q5_K, 0>(q, nullptr, 0, E, NFF, 2 * NFF, g, w.p, CH, PRS, w.P, w.pp, X, 8, op, w.Hp, w.hpp, nullptr, 0);
    xqw::small_q_wide_f<xq::F_Q4_K, 0>(q, nullptr, 0, E, NFF, 2 * NFF, g, w.p, CH, PRS, w.P, w.pp, X, 8, op, w.Hp, w.hpp, nullptr, 0);
    xqw::small_q_wide_f<xq::F_IQ4_XS, 0>(q, nullptr, 0, E, NFF, 2 * NFF, g, w.p, CH, PRS, w.P, w.pp, X, 8, op, w.Hp, w.hpp, nullptr, 0);
    xqw::small_q_wide_f<xq::F_Q5_0, 1>(q, nullptr, 0, NFF, NFF, E, g, w.p, CH, PRS, w.Hp, w.hpp, nullptr, 8, op, nullptr, 0, Y, E);
    xqw::small_q_wide_f<xq::F_IQ4_NL, 1>(q, nullptr, 0, NFF, NFF, E, g, w.p, CH, PRS, w.Hp, w.hpp, nullptr, 8, op, nullptr, 0, Y, E);
}
int main() { return 0; }
