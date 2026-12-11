// isa_wide_moe_v2: compiles only the wide study kernels of src/xmx_moe_wide_v2.hpp, next to the production wide product
// kernels they are measured against, for IGC_ShaderDumpEnable machine code: spills / private bytes, GRF mode (128), no
// local memory and no barrier in XFullWide, DPAS and send counts per body<1/2/4/8>, instruction counts.
//   Arm A  xw2::XSmall3W<0 / 1, 4> and <0 / 1, 2> (XSmall3::body<M> with PF-step passes: 4 code loads + 1 scale load
//          per pass at PF 4)
//   Arm B  xw2::XFullWide<0, 1 / 2 / 4> (gate|up + SITU + split3 into Hp) and XFullWide<1, 1 / 2 / 4, NB 2 / 1>
//          (down scattered to yk)
//   control xw::XSmall3W<0 / 1> (the production PF 1 chunk kernels, xw::small3_wide)
// Nothing runs; the dump holds these kernels only (the folds, plan and split are isa_wide_moe's).
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_wide_moe_v2 <out>
// Spill check without a dump: bench_wide_moe_v2 prints each kernel's spill / private bytes (section R).
#define INK_WIDE_V2_PF2 1
#include "../../src/xmx_moe_wide_v2.hpp"
using namespace ink;
__attribute__((noinline))
void isa_wide_moe_v2_probe(sycl::queue &q, xw::Plan w, const int32_t *slots, const uint16_t *P, uint16_t *Hp, float *S, float *Y) {
    constexpr int E = 2304, NFF = 1152, NU = 8, B = 32, K = B * NU, CH = xw::chunk_bound(K, 128), PRS = xw::padded_bound(K);
    const size_t pp = (size_t)PRS * E, hpp = (size_t)PRS * NFF;
    const uint8_t *Wg = reinterpret_cast<const uint8_t *>(P), *Wd = reinterpret_cast<const uint8_t *>(Hp); // stand-ins: never launched
    const size_t gs = 0, ds = 0;
    const xm::ActOp op{};
    // control: the production chunk kernels (PF 1)
    xw::small3_wide<0>(q, Wg, gs, E, NFF, 2 * NFF, NFF / 16, w, CH, P, pp, S, PRS);
    xw::small3_wide<1>(q, Wd, ds, NFF, NFF, E, E / 32, w, CH, Hp, hpp, S, PRS);
    // Arm A
    xw2::small3_wide_pf<0, 4>(q, Wg, gs, E, NFF, 2 * NFF, NFF / 16, w, CH, P, pp, S, PRS);
    xw2::small3_wide_pf<1, 4>(q, Wd, ds, NFF, NFF, E, E / 32, w, CH, Hp, hpp, S, PRS);
    xw2::small3_wide_pf<0, 2>(q, Wg, gs, E, NFF, 2 * NFF, NFF / 16, w, CH, P, pp, S, PRS);
    xw2::small3_wide_pf<1, 2>(q, Wd, ds, NFF, NFF, E, E / 32, w, CH, Hp, hpp, S, PRS);
    // Arm B gate|up
    xw2::full_wide_gu<1>(q, Wg, gs, E, NFF, w, CH, P, pp, PRS, op, Hp, hpp);
    xw2::full_wide_gu<2>(q, Wg, gs, E, NFF, w, CH, P, pp, PRS, op, Hp, hpp);
    xw2::full_wide_gu<4>(q, Wg, gs, E, NFF, w, CH, P, pp, PRS, op, Hp, hpp);
    // Arm B down
    xw2::full_wide_dn<1, 2>(q, Wd, ds, NFF, E, w, CH, slots, Hp, hpp, PRS, Y, E);
    xw2::full_wide_dn<2, 2>(q, Wd, ds, NFF, E, w, CH, slots, Hp, hpp, PRS, Y, E);
    xw2::full_wide_dn<4, 2>(q, Wd, ds, NFF, E, w, CH, slots, Hp, hpp, PRS, Y, E);
    xw2::full_wide_dn<1, 1>(q, Wd, ds, NFF, E, w, CH, slots, Hp, hpp, PRS, Y, E);
    xw2::full_wide_dn<2, 1>(q, Wd, ds, NFF, E, w, CH, slots, Hp, hpp, PRS, Y, E);
    xw2::full_wide_dn<4, 1>(q, Wd, ds, NFF, E, w, CH, slots, Hp, hpp, PRS, Y, E);
}
int main() { return 0; }
