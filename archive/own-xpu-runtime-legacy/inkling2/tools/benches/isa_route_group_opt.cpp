// isa_route_group_opt: compilation-only probe of the 2-8-token grouped router, for IGC_ShaderDumpEnable machine code:
// the incumbent moe_group.hpp moe_route_group (its unnamed lambda kernel, run-time ne / nu exactly as engine.hpp
// passes h.n_expert / h.n_used) and the three rgo arms of src/moe_route_group_opt.hpp (named kernels
// ink::rgo::RouteGroupOptK<1> SORT_ONLY, <2> SORT_PLUS_GRP, <3> SORT_PLUS_MASK, launched through the unchecked
// rgo::detail::route_group_arm<A> and through the checked dispatcher). Nothing runs and no device is opened (main only
// returns). The probe is an external noinline function (it could be called from another translation unit, so it is
// emitted with every launch in it) and every kernel argument -- logits, bias, wscale, ids, weights, ntok, ne / nu for
// the incumbent, all ten MoeGroups pointers, sloc included, and the dispatcher's capacities -- is one of its run-time
// parameters: no literal nullptr or constant reaches a kernel, so none can be specialised on a null bias / sloc or a
// fixed token count, and none is dropped from the device image (the device compiler builds every kernel the probe
// submits).
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_route_group_opt /tmp/isa_route_group_opt
//   INK_CFLAGS=-DINK_NO_FMA IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir2> scripts/build.sh isa_route_group_opt /tmp/x
// Read each kernel's native .asm (the moe_route_group lambda: its name holds "moe_route_group"; the arms: "RouteGroupOptK"):
// numGRF=128 and zero GRF / flag spill bytes and instructions required ("spill" / "scratch" in the asm header and
// stats); compare instruction counts, the barrier count ("barrier" / "sync.bar": incumbent 2, SORT_ONLY 2,
// SORT_PLUS_GRP 1, SORT_PLUS_MASK 2), SLM sends, and "call" (0: every ro:: / rgo:: function inlined). Arms 2 / 3: the
// pick bytes (local_accessor<uint8_t>) should be SLM sends, not generic ones; count the byte stores (8 per lane) and the
// loads behind rgo::mask_word (8 bytes per mask: 8 per lane in Arm 3, 8 + 7 x 8 in Arm 2; fewer if IGC merges them).
// This source does not assert an unobserved compiler result.
#include "../../src/moe_route_group_opt.hpp"
#include <cstdint>

using namespace ink;

__attribute__((noinline))
void isa_route_group_opt_probe(sycl::queue &q, const float *logits, const float *bias, int ne, int nu, float wscale,
                               int32_t *ids, float *wts, int ntok, MoeGroups g, const rgo::BufCaps &caps) {
    moe_route_group(q, logits, bias, ne, nu, wscale, ids, wts, ntok, g);                // incumbent (engine.hpp's call)
    rgo::detail::route_group_arm<1>(q, logits, bias, wscale, ids, wts, ntok, g);         // Arm 1 SORT_ONLY
    rgo::detail::route_group_arm<2>(q, logits, bias, wscale, ids, wts, ntok, g);         // Arm 2 SORT_PLUS_GRP
    rgo::detail::route_group_arm<3>(q, logits, bias, wscale, ids, wts, ntok, g);         // Arm 3 SORT_PLUS_MASK (diagnostic)
    rgo::moe_route_group_opt(q, logits, bias, ne, nu, wscale, ids, wts, ntok, g, caps, rgo::Arm::SORT_PLUS_GRP); // dispatcher
}

int main() { return 0; }
