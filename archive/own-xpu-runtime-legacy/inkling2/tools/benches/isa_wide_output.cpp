// isa_wide_output: compilation-only probe of the six real-shape K_Q6_KP output-tile kernels. Nothing runs and no
// device is opened. The noinline external probe keeps all launches in the device image for IGC_ShaderDumpEnable.
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_wide_output /tmp/isa_wide_output
// Inspect each DenseT<pl::Q6_KP,1/2/4> and DenseT2<pl::Q6_KP,1/2/4> native .asm body: numGRF=128 and zero GRF/flag
// spill bytes/instructions are required; this source itself does not assert an unobserved compiler result.
#include "../../src/tok_tiles.hpp"
#include <cstddef>
#include <cstdint>

using namespace ink;

__attribute__((noinline))
void isa_wide_output_probe(sycl::queue &q, const uint8_t *W, size_t rb, const float *Xd, float *y) {
    constexpr int rows = 201024, cols = 2304, M = 32, tiles = 2, sgw = 1;
    auto single = [&]<int R>() {
        constexpr int nsg = rows / R;
        const sycl::nd_range<2> nr(sycl::range<2>(tiles, (size_t)nsg * SG), sycl::range<2>(1, SG));
        q.parallel_for(nr, DenseT<pl::Q6_KP, R>{W, rb, rows, cols, M, Xd, y, rows, sgw});
    };
    auto paired = [&]<int R>() {
        constexpr int nsg = rows / R;
        const sycl::nd_range<2> nr(sycl::range<2>((tiles + 1) / 2, (size_t)nsg * SG), sycl::range<2>(1, SG));
        q.parallel_for(nr, DenseT2<pl::Q6_KP, R>{W, rb, rows, cols, M, tiles, Xd, y, rows, sgw});
    };
    single.template operator()<1>();
    single.template operator()<2>();
    single.template operator()<4>();
    paired.template operator()<1>();
    paired.template operator()<2>();
    paired.template operator()<4>();
}

int main() { return 0; }
