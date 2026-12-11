// isa_prod2_ppair: compiles only the Round 15 XPROD2-PPAIR kernels of src/xmx_prod2_ppair.hpp next to the production
// prompt products they are measured against, for IGC_ShaderDumpEnable machine code. Nothing runs (main returns 0; the
// probe function below is never called, it only instantiates the kernels).
//   control  xm::XProd2<4, 4, 4, 0, 2, 0> gate|up and <4, 4, 4, 1, 2, 0> down   (xm::prod2: the engine's prompt products)
//   ARM 1    pp2::XProd2PP<4, 4, 4, 0 / 1, PROD, 1>        (PPAIR producer, XProd2's joint_matrix consumer)
//   ARM 2    pp2::XProd2PP<4, 4, 4, 0 / 1, DIRECT, 1>      (PPAIR producer, dpas builtin, B by sub-group block read)
//   diag     pp2::XProd2PP<4, 4, 4, 0 / 1, DIRECT, 0>      (ARM 2 with B as 8 lane loads: instruction-count reference only)
//   probe    pp2::AProbe                                   (bench_prod2_ppair section Q)
// What to read per kernel (.asm of each kernel; mangled names contain XProd2ILi4ELi4ELi4ELi<MODE>ELi2ELi0E for the
// control and XProd2PPILi4ELi4ELi4ELi<MODE>ELi<ARM>ELi<BLD>E for the arms):
//   //.thread_config numGRF=256 (all eight product kernels: grf_size<256>); spills: 0 (the .asm and the bench's R. line
//   "spill 0 B"); dpas: 48 = one chunk body (4 steps x 2 row tiles x 2 B tiles x 3 parts; the control's R12 dump:
//   dpas=48, b2d=24, 8,192 lines, spills=0), the same in every arm; A 2-D block loads (b2d): 24 in every arm; no "call";
//   sends: the control's B joint_matrix_load from local memory vs ARM 2's block read (BLD 1) / 8 lane loads (BLD 0);
//   instruction lines of the decode (put) sections: ARM 1 / 2 vs the control (the PPAIR scale and the unmasked pack).
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_prod2_ppair <out>
//   (and INK_CFLAGS=-DINK_NO_FMA for the no-FMA build: the eight product kernels' .asm must be identical to the FMA build's)
#include "../../src/xmx_prod2_ppair.hpp"
using namespace ink;

__attribute__((noinline))
void isa_prod2_ppair_probe(sycl::queue &q, MoeGroups g, xm::Super st, const uint8_t *Wg, const uint8_t *Wd, const uint16_t *P,
                           uint16_t *Hp, float *Y, uint16_t *po, uint32_t *rc) {
    constexpr int E = 2304, NFF = 1152, stb = 1;
    const xm::ActOp op{};
    // control: the engine's prompt products (engine.hpp: xm::prod2<4, 4, 4, 0 / 1>)
    xm::prod2<4, 4, 4, 0>(q, Wg, 0, E, NFF, NFF / 16, g, st, stb, P, op, Hp, nullptr, 0);
    xm::prod2<4, 4, 4, 1>(q, Wd, 0, NFF, NFF, E / 32, g, st, stb, Hp, op, nullptr, Y, E);
    // ARM 1 PROD
    pp2::prod2pp<4, 4, 4, 0, pp2::PROD>(q, Wg, 0, E, NFF, NFF / 16, g, st, stb, P, op, Hp, nullptr, 0);
    pp2::prod2pp<4, 4, 4, 1, pp2::PROD>(q, Wd, 0, NFF, NFF, E / 32, g, st, stb, Hp, op, nullptr, Y, E);
    // ARM 2 DIRECT (BLD 1: sub-group block read of B)
    pp2::prod2pp<4, 4, 4, 0, pp2::DIRECT, 1>(q, Wg, 0, E, NFF, NFF / 16, g, st, stb, P, op, Hp, nullptr, 0);
    pp2::prod2pp<4, 4, 4, 1, pp2::DIRECT, 1>(q, Wd, 0, NFF, NFF, E / 32, g, st, stb, Hp, op, nullptr, Y, E);
    // diagnostic: ARM 2 with B as 8 lane loads (BLD 0)
    pp2::prod2pp<4, 4, 4, 0, pp2::DIRECT, 0>(q, Wg, 0, E, NFF, NFF / 16, g, st, stb, P, op, Hp, nullptr, 0);
    pp2::prod2pp<4, 4, 4, 1, pp2::DIRECT, 0>(q, Wd, 0, NFF, NFF, E / 32, g, st, stb, Hp, op, nullptr, Y, E);
    // the A probe
    pp2::a_probe(q, P, 32, po, rc);
}
int main() { return 0; }
