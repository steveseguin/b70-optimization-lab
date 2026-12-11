// isa_ctl_out_pack64: compilation probe of the Round 16 rank 2 kernels (src/ctl_out_pack64.hpp) beside the incumbent,
// for IGC_ShaderDumpEnable machine code. Every kernel takes its pointers and sizes from the probe's run-time parameters
// (nothing is a compile-time null or constant the compiler could fold away), and the probe validates them first.
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_ctl_out_pack64 /tmp/isa_ctl_out_pack64
//   (again with INK_CFLAGS=-DINK_NO_FMA)
// Inspect each native .asm (per kernel; names as the dump lists them):
//   _ZTSN3ink7CtlRowsILb1EEE                          Arm 0: multi.hpp CtlRows<true> (the incumbent, as ctl_rows launches it)
//   _ZTSN3ink5ctl646Rows64ILi1ENS_5CtlOpEEE           Arm 1: CTL64_ORIG with the engine's CtlOp
//   _ZTSN3ink5ctl646Rows64ILi2ENS_5CtlOpEEE           Arm 2: CTL64_PACK16 with the engine's CtlOp
//   _ZTSN3ink5ctl646Rows64ILi1ENS0_5DotOpEEE / ILi2   the bench's dot-value forms of both arms
//   _ZTSN3ink5ctl648Repack64E                         repack_ctl64_hi16
// Required: numGRF=128 (no grf_size property anywhere here), 0 spill / scratch bytes, 0 flag spills, call=0 (CtlOp's
// tanh inlined, no subroutine), and the instruction / send counts recorded per kernel (Arm 2 has the most sends: one
// 64-byte line per pair; Arm 0/1 four 16-byte gathers per chunk). This source asserts nothing about compiler output.
// Nothing runs and no device is opened unless the first argument is --launch. Then each of the 6 kernels above
// (both arms with both ops) is launched once on card 0 with real device buffers and waited with wait_and_throw.
#include "../../src/ctl_out_pack64.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>

using namespace ink;
namespace c64 = ink::ctl64;

__attribute__((noinline))
void isa_ctl_out_pack64_probe(sycl::queue &q, const CtlJobs &cj, const c64::JobsT<CtlOp> &jc, const c64::JobsT<c64::DotOp> &jd,
                              const uint16_t *src_hi16, uint32_t *dst_packed) {
    // Arm 0 exactly as ctl_rows launches it (work-groups of 64), without ctl_rows' CtlRows<false> branch
    if (cj.kind != K_F32H || cj.nj < 1 || cj.nsg < 1 || cj.nt < 1) throw std::invalid_argument("isa_ctl_out_pack64: incumbent jobs");
    const int ngr = (cj.nsg * cj.nt + 63) / 64;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ngr * 64), sycl::range<1>(64)), CtlRows<true>{cj});
    // Arms 1 and 2 with both ops: all four Rows64 kernels launched (make_plan validates every pointer, shape and overlap)
    c64::run(q, c64::make_plan(jc, c64::CTL64_ORIG));
    c64::run(q, c64::make_plan(jc, c64::CTL64_PACK16));
    c64::run(q, c64::make_plan(jd, c64::CTL64_ORIG));
    c64::run(q, c64::make_plan(jd, c64::CTL64_PACK16));
    c64::repack_ctl64_hi16(q, src_hi16, dst_packed, c64::ROWS, c64::COLS);
}

int main(int argc, char **argv) {
    if (argc < 2 || std::strcmp(argv[1], "--launch") != 0) return 0; // compilation probe: nothing runs
    try {
        constexpr int E = c64::ROWS, R = c64::COLS, NM = 3, M = 2;
        Device d(0);
        uint8_t *slot[2 * NM];
        for (uint8_t *&s : slot) {
            s = d.alloc<uint8_t>(c64::F32_BYTES);
            d.q.memset(s, 0, c64::F32_BYTES).wait_and_throw();
        }
        float *x = d.alloc_zero<float>((size_t)NM * M * R);
        float *cur = d.alloc_zero<float>((size_t)NM * M * E), *msg = d.alloc_zero<float>((size_t)NM * M * E);
        float *y = d.alloc_zero<float>((size_t)NM * M * E), *dg = d.alloc_zero<float>((size_t)NM * M * E);
        float *df = d.alloc_zero<float>((size_t)NM * M * E);
        CtlJobs cj;
        cj.kind = K_F32H;
        cj.nt = M;
        c64::JobsT<CtlOp> jc;
        c64::JobsT<c64::DotOp> jd;
        jc.nm = jd.nm = NM;
        jc.nt = jd.nt = M;
        for (int j = 0; j < NM; ++j) {
            const size_t o = (size_t)j * M * E;
            const CtlOp op{cur + o, msg + o, y + o, E};
            cj.j[j] = CJob{slot[2 * j], slot[2 * j + 1], (size_t)2 * R, E, R, x + (size_t)j * M * R, op, cj.nsg, R};
            cj.nsg += E;
            ++cj.nj;
            jc.m[j] = c64::ModT<CtlOp>{slot[2 * j], slot[2 * j + 1], x + (size_t)j * M * R, R, op};
            jd.m[j] = c64::ModT<c64::DotOp>{slot[2 * j], slot[2 * j + 1], x + (size_t)j * M * R, R, c64::DotOp{dg + o, df + o, E}};
        }
        for (uint8_t *s : slot) c64::repack_ctl64_home(d.q, s, c64::F32_BYTES).wait_and_throw();
        isa_ctl_out_pack64_probe(d.q, cj, jc, jd, (const uint16_t *)slot[0], (uint32_t *)(slot[0] + c64::PACK_OFFSET));
        d.q.wait_and_throw();
        std::printf("isa_ctl_out_pack64: all 6 probe kernels launched once on card 0 (CtlRows<true>; Rows64 ORIG / PACK16 x CtlOp / "
                    "DotOp; Repack64) (%s)\n", d.name().c_str());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "isa_ctl_out_pack64: %s\n", e.what());
        return 1;
    }
}
