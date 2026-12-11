// isa_ctl_down_fused: compilation-only probe instantiating the incumbent 1-row loop-control kernels
// (fz::rms_norm_multi, gemv_split_t<true>, GemvMulti<true>) alongside all six fused CtlDownFusedK<2|4|8, 1|3>
// specializations with runtime non-null arguments (no constant-null DCE) for IGC_ShaderDumpEnable=1 inspection
// of numGRF=128, spills=0, bar, inst, send, and call=0. Nothing runs and no device is opened.
//
//   IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> scripts/build.sh isa_ctl_down_fused /tmp/isa_ctl_down_fused
#include "../../src/ctl_down_fused.hpp"
#include <array>
#include <cstdint>

using namespace ink;

__attribute__((noinline))
void isa_ctl_down_fused_probe(sycl::queue &q,
                              const float *a0, const float *a1, const float *a2,
                              const float *b0, const float *b1, const float *b2,
                              const uint8_t *W0, const uint8_t *W1, const uint8_t *W2,
                              float *ctl_h, float *z0, float *z1, float *z2,
                              const Tensor *t0, const Tensor *t1, const Tensor *t2,
                              float eps) {
    // 1. Incumbent 1-mod MLP control: rms_norm_multi(2 jobs) + gemv_split(K_F32H)
    const fz::NormJob jobs1[2] = {
        {a0, ctl_h, nullptr, cdf::E, cdf::COLS, nullptr},
        {b0, ctl_h + cdf::E, nullptr, cdf::E, cdf::COLS, nullptr},
    };
    fz::rms_norm_multi(q, jobs1, 2, cdf::E, 1, eps);
    const WView wv0{t0, W0, cdf::ROW_BYTES_F32H, K_F32H};
    const WView wv1{t1, W1, cdf::ROW_BYTES_F32H, K_F32H};
    const WView wv2{t2, W2, cdf::ROW_BYTES_F32H, K_F32H};
    SplitJobs sj{};
    split_add(sj, wv0, ctl_h, z0);
    gemv_split(q, sj);

    // 2. Incumbent 3-mod Attn control: rms_norm_multi(6 jobs) + gemv_multi(K_F32H)
    const fz::NormJob jobs3[6] = {
        {a0, ctl_h + 0 * cdf::COLS, nullptr, cdf::E, cdf::COLS, nullptr},
        {b0, ctl_h + 0 * cdf::COLS + cdf::E, nullptr, cdf::E, cdf::COLS, nullptr},
        {a1, ctl_h + 1 * cdf::COLS, nullptr, cdf::E, cdf::COLS, nullptr},
        {b1, ctl_h + 1 * cdf::COLS + cdf::E, nullptr, cdf::E, cdf::COLS, nullptr},
        {a2, ctl_h + 2 * cdf::COLS, nullptr, cdf::E, cdf::COLS, nullptr},
        {b2, ctl_h + 2 * cdf::COLS + cdf::E, nullptr, cdf::E, cdf::COLS, nullptr},
    };
    fz::rms_norm_multi(q, jobs3, 6, cdf::E, 1, eps);
    MultiJobs mj{};
    multi_add(mj, wv0, ctl_h + 0 * cdf::COLS, z0, 1, cdf::COLS, cdf::ROWS);
    multi_add(mj, wv1, ctl_h + 1 * cdf::COLS, z1, 1, cdf::COLS, cdf::ROWS);
    multi_add(mj, wv2, ctl_h + 2 * cdf::COLS, z2, 1, cdf::COLS, cdf::ROWS);
    gemv_multi(q, mj, 2);

    // 3. Fused 1-mod MLP control: CtlDownFusedK<2|4|8, 1>
    const std::array<cdf::ModuleInput, 1> in1 = {
        cdf::from_wview(wv0, a0, cdf::E, b0, cdf::E, cdf::W_BYTES_F32H, z0, cdf::ROWS)
    };
    cdf::launch_rwg<2, 1>(q, cdf::Plan<1>::make(in1, 2, eps));
    cdf::launch_rwg<4, 1>(q, cdf::Plan<1>::make(in1, 4, eps));
    cdf::launch_rwg<8, 1>(q, cdf::Plan<1>::make(in1, 8, eps));

    // 4. Fused 3-mod Attn control: CtlDownFusedK<2|4|8, 3>
    const std::array<cdf::ModuleInput, 3> in3 = {
        cdf::from_wview(wv0, a0, cdf::E, b0, cdf::E, cdf::W_BYTES_F32H, z0, cdf::ROWS),
        cdf::from_wview(wv1, a1, cdf::E, b1, cdf::E, cdf::W_BYTES_F32H, z1, cdf::ROWS),
        cdf::from_wview(wv2, a2, cdf::E, b2, cdf::E, cdf::W_BYTES_F32H, z2, cdf::ROWS),
    };
    cdf::launch_rwg<2, 3>(q, cdf::Plan<3>::make(in3, 2, eps));
    cdf::launch_rwg<4, 3>(q, cdf::Plan<3>::make(in3, 4, eps));
    cdf::launch_rwg<8, 3>(q, cdf::Plan<3>::make(in3, 8, eps));
}

int main() { return 0; }
