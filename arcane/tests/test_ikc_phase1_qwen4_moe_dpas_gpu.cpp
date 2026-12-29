// SPDX-License-Identifier: MIT-0
// IKC Phase 1 (Wave-72) Track 1B: measure oracles_v0.json domain qwen4_iq3_iq12_moe_dpas.
// All 7 type_keys (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S), M in {1,2,4,8},
// top_k in {1,4,8}, E=2048, FF in {256,512}. Two separate input regimes are measured per type:
//   - stress_fp16_max: declared Gaussian + heavy-tail inputs clamped to [-65504, 65504].
//   - normal_bounded: bounded Gaussian inputs (std=16/sqrt(dim), clipped to +-6*std, RMS ~0.35) keeping
//     SwiGLU intermediates well inside FP16 normal range (typical LLM activation regime).
// Reference is FP32 unpermuted reader arithmetic (b70::dequant_row weights = xe2_iquant_gguf.hpp
// tables, FP32 inputs, FP32 row dots, FP32 unclipped SwiGLU matching act_mul). Bound = 0.001 in BOTH.
//
// Exact standalone icpx compile command (from repo root, B70 / BMG-G31 AOT):
// icpx -std=c++20 -O2 -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wno-unused-command-line-argument -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels -Iarcane/include/kernels/moe -Iarcane/include/kernels/quant -Iarcane/include/kernels/dpas -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/attention arcane/tests/test_ikc_phase1_qwen4_moe_dpas_gpu.cpp -o /tmp/test_ikc_phase1_qwen4_moe_dpas_gpu
//
// Kernel footprint: instantiates only the 23 production MoE kernels (2 IQ3 convert + 5 IQ12 convert,
// 2 IQ3 gate_up + 5 IQ12 gate_up, 2 IQ3 down<false> + 5 IQ12 down<false>, 1 PackX, 1 slot reduce).
// No model umbrella headers, no device_lut cache, no runtime activation conversion (ACT_IS_FP32=false).

#include "kernels/moe/xe2_iq12_moe_dpas_m8.hpp"
#include "kernels/quant/xe2_iquant_gguf.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using b70::GGML_IQ1_M;
using b70::GGML_IQ1_S;
using b70::GGML_IQ2_S;
using b70::GGML_IQ2_XS;
using b70::GGML_IQ2_XXS;
using b70::GGML_IQ3_S;
using b70::GGML_IQ3_XXS;

constexpr int kE = 2048;            // hidden width: gate/up K and down output rows
constexpr int kMaxFF = 512;
constexpr int kMaxSlots = 64;       // M <= 8, top_k <= 8
constexpr int kNumExperts = 32;     // exp_lo = 0, exp_hi = 32 (unique groups <= 32 <= 64)
constexpr double kBound = 0.001;

struct TypeSpec {
    uint32_t wtype;
    const char* name;
};

const TypeSpec kTypes[] = {
    {GGML_IQ3_S,   "IQ3_S"},
    {GGML_IQ3_XXS, "IQ3_XXS"},
    {GGML_IQ2_S,   "IQ2_S"},
    {GGML_IQ2_XS,  "IQ2_XS"},
    {GGML_IQ2_XXS, "IQ2_XXS"},
    {GGML_IQ1_M,   "IQ1_M"},
    {GGML_IQ1_S,   "IQ1_S"},
};

std::vector<sycl::device> enum_gpus() {
    auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> l0;
    for (const auto& d : all) {
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) l0.push_back(d);
    }
    return l0.empty() ? all : l0;
}

// RAII queue drain guard: declared AFTER `q` and BEFORE USM buffers so that on scope exit
// (normal or exception) local USM buffers are destroyed first (each draining `q` before free)
// and this guard drains `q` again before `q` itself (and any outer host vectors) unwinds.
class QueueDrainGuard {
public:
    explicit QueueDrainGuard(sycl::queue& q) noexcept : q_(q) {}
    QueueDrainGuard(const QueueDrainGuard&) = delete;
    QueueDrainGuard& operator=(const QueueDrainGuard&) = delete;
    ~QueueDrainGuard() {
        try { q_.wait(); } catch (...) {}
    }
private:
    sycl::queue& q_;
};

// RAII USM device buffer: drains its queue (when supplied) and frees with sycl::free on ctx_.
class Usm {
public:
    Usm(sycl::context ctx, sycl::device dev, size_t bytes, sycl::queue* q = nullptr)
        : ctx_(ctx), q_(q), bytes_(bytes) {
        p_ = sycl::malloc_device(bytes ? bytes : 64, dev, ctx_);
        if (!p_) throw std::bad_alloc();
    }
    Usm(const Usm&) = delete;
    Usm& operator=(const Usm&) = delete;
    Usm(Usm&& o) noexcept
        : ctx_(o.ctx_), q_(o.q_), p_(o.p_), bytes_(o.bytes_) {
        o.p_ = nullptr;
        o.bytes_ = 0;
        o.q_ = nullptr;
    }
    Usm& operator=(Usm&& o) noexcept {
        if (this != &o) {
            reset();
            ctx_ = o.ctx_;
            q_ = o.q_;
            p_ = o.p_;
            bytes_ = o.bytes_;
            o.p_ = nullptr;
            o.bytes_ = 0;
            o.q_ = nullptr;
        }
        return *this;
    }
    ~Usm() { reset(); }

    void reset() noexcept {
        if (q_) {
            try { q_->wait(); } catch (...) {}
        }
        if (p_) {
            try { sycl::free(p_, ctx_); } catch (...) {}
            p_ = nullptr;
        }
        bytes_ = 0;
    }

    void* get() const { return p_; }
    template <typename T> T* as() const { return static_cast<T*>(p_); }
    size_t bytes() const { return bytes_; }

private:
    sycl::context ctx_{};
    sycl::queue* q_ = nullptr;
    void* p_ = nullptr;
    size_t bytes_ = 0;
};

uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

void wr_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

// Synthesize valid GGML I-quant blocks: random grid/sign/high-bit/subscale payloads and
// finite positive normal FP16 scale d (~0.004..0.03) placed at each format's exact scale bytes.
std::vector<uint8_t> make_synth_weights(uint32_t wtype, int rows, int cols, uint64_t seed) {
    const size_t bb = b70::ggml_block_bytes(wtype);
    const size_t row_b = b70::ggml_row_bytes(wtype, static_cast<uint64_t>(cols));
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * row_b);
    std::mt19937_64 rng(seed);
    for (size_t off = 0; off < buf.size(); off += bb) {
        uint8_t* blk = buf.data() + off;
        for (size_t i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
        double d_lo = 0.005, d_hi = 0.02;
        if (wtype == GGML_IQ1_S || wtype == GGML_IQ2_XXS || wtype == GGML_IQ3_XXS) {
            d_lo = 0.003; d_hi = 0.012;
        } else if (wtype == GGML_IQ1_M) {
            d_lo = 0.010; d_hi = 0.030;
        }
        const double u = static_cast<double>(rng() % 100000u) / 100000.0;
        const float d_val = static_cast<float>(d_lo + (d_hi - d_lo) * u);
        const uint16_t dbits = std::bit_cast<uint16_t>(static_cast<_Float16>(d_val));
        if (wtype == GGML_IQ1_M) {
            // dbits spread over the top nibbles of the four uint16 sub-scales at 48,50,52,54.
            for (int k = 0; k < 4; ++k) {
                uint16_t sc = rd_u16(blk + 48 + 2 * k);
                sc = static_cast<uint16_t>((sc & 0x0FFFu) | ((dbits >> (4 * k)) & 0x0Fu) << 12);
                wr_u16(blk + 48 + 2 * k, sc);
            }
        } else {
            wr_u16(blk, dbits);
        }
    }
    return buf;
}

std::vector<float> dequant_weights(uint32_t wtype, const std::vector<uint8_t>& raw,
                                   int n_experts, size_t elems_per_expert) {
    const size_t bytes_per_expert = (elems_per_expert / 256u) * b70::ggml_block_bytes(wtype);
    std::vector<float> out(static_cast<size_t>(n_experts) * elems_per_expert);
    for (int e = 0; e < n_experts; ++e) {
        b70::dequant_row(wtype, raw.data() + static_cast<size_t>(e) * bytes_per_expert,
                         out.data() + static_cast<size_t>(e) * elems_per_expert,
                         static_cast<int>(elems_per_expert));
    }
    return out;
}

struct Scratch {
    QueueDrainGuard drain;  // declared first -> destroyed after all USM members below
    Usm n_unique, u_exp, u_cnt, u_tok, u_slot, px, sx_t, act_hf, down_slot;
    Usm d_X, d_ids, d_wts, d_out;
    // LUT device buffers
    Usm lut_iq3s, lut_iq3xxs, lut_iq2s, lut_iq2xs, lut_iq2xxs, lut_iq1m;
    b70::kquant_moe_dpas::MoeDpasScratchM8 ws{};
    b70::iq3_moe_dpas::MoeIq3ScratchM8 ws3{};
    b70::iq12_moe_dpas::MoeIq12ScratchM8 ws12{};

    template <typename T, size_t N>
    static Usm make_lut(sycl::context ctx, sycl::device dev, sycl::queue& q, const std::array<T, N>& arr) {
        Usm u(ctx, dev, N * sizeof(T), &q);
        q.memcpy(u.get(), arr.data(), N * sizeof(T)).wait_and_throw();
        return u;
    }

    Scratch(sycl::context ctx, sycl::device dev, sycl::queue& q)
        : drain(q),
          n_unique(ctx, dev, 64, &q),
          u_exp(ctx, dev, 64 * sizeof(int32_t), &q),
          u_cnt(ctx, dev, 64 * sizeof(int32_t), &q),
          u_tok(ctx, dev, 64 * 8 * sizeof(int32_t), &q),
          u_slot(ctx, dev, 64 * 8 * sizeof(int32_t), &q),
          px(ctx, dev, size_t(kE) * 8 * sizeof(sycl::half), &q),
          sx_t(ctx, dev, size_t(kE / 32) * 8 * sizeof(float), &q),
          act_hf(ctx, dev, size_t(kMaxSlots) * kMaxFF * sizeof(sycl::half), &q),
          down_slot(ctx, dev, size_t(kMaxSlots) * kE * sizeof(float), &q),
          d_X(ctx, dev, size_t(8) * kE * sizeof(float), &q),
          d_ids(ctx, dev, kMaxSlots * sizeof(int32_t), &q),
          d_wts(ctx, dev, kMaxSlots * sizeof(float), &q),
          d_out(ctx, dev, size_t(8) * kE * sizeof(float), &q),
          lut_iq3s(make_lut(ctx, dev, q, b70::iq3_moe_dpas::iq3s_hf)),
          lut_iq3xxs(make_lut(ctx, dev, q, b70::iq3_moe_dpas::iq3xxs_hf)),
          lut_iq2s(make_lut(ctx, dev, q, b70::iq12_moe_dpas::iq2s_hf)),
          lut_iq2xs(make_lut(ctx, dev, q, b70::iq12_moe_dpas::iq2xs_hf)),
          lut_iq2xxs(make_lut(ctx, dev, q, b70::iq12_moe_dpas::iq2xxs_hf)),
          lut_iq1m(make_lut(ctx, dev, q, b70::iq12_moe_dpas::iq1m_hf)) {
        q.wait_and_throw();
        ws = b70::kquant_moe_dpas::MoeDpasScratchM8{
            n_unique.as<int32_t>(), u_exp.as<int32_t>(), u_cnt.as<int32_t>(),
            u_tok.as<int32_t>(), u_slot.as<int32_t>(), px.as<sycl::half>(),
            sx_t.as<float>(), act_hf.as<sycl::half>(), down_slot.as<float>()};
        ws3 = b70::iq3_moe_dpas::MoeIq3ScratchM8{
            ws, lut_iq3s.as<uint32_t>(), lut_iq3xxs.as<uint32_t>()};
        ws12 = b70::iq12_moe_dpas::MoeIq12ScratchM8{
            ws, lut_iq2s.as<uint32_t>(), lut_iq2xs.as<uint32_t>(),
            lut_iq2xxs.as<uint32_t>(), lut_iq1m.as<uint32_t>()};
    }
};

struct TypeMetrics {
    std::string name;
    std::string regime;
    std::string input_distribution;
    uint32_t wtype = 0;
    double max_rel_l2 = 0.0;
    double max_abs_err = 0.0;
    double min_cosine = 1.0;
    double min_case_cosine = 1.0;
    uint64_t swiglu_fp16_overflow_count = 0;
    uint64_t nan_count = 0;
    uint64_t inf_count = 0;
    int cases = 0;
    double declared_bound = kBound;
    bool pass = false;
};

constexpr const char* kStressRegime = "stress_fp16_max";
constexpr const char* kNormalRegime = "normal_bounded";
constexpr const char* kStressDistDesc =
    "Gaussian(std=1) + 0.5% heavy-tail outliers (incl. >65504), clamped to [-65504,65504], FP32 (no half rounding)";
constexpr const char* kNormalDistDesc =
    "Bounded Gaussian(std=16/sqrt(dim) [RMS~0.35], clipped to +-6*std), FP32; keeps SwiGLU inside FP16 normal range";

template <uint32_t WT>
void run_moe_case(sycl::queue& q, Scratch& s, const uint8_t* d_Wg, const uint8_t* d_Wu,
                  const uint8_t* d_Wd, int M, int top_k, int FF) {
    const int E = kE, K = kE;
    const int exp_lo = 0, exp_hi = kNumExperts;
    const size_t max_u = size_t(M) * top_k;

    b70::kquant_moe_dpas::launch_fused_dedup_packx_m8(
        q, s.d_ids.as<const int32_t>(), s.d_X.as<const float>(), M, top_k, K, exp_lo, exp_hi, s.ws);

    if constexpr (WT == GGML_IQ3_S || WT == GGML_IQ3_XXS) {
        using Kernel = b70::iq3_moe_dpas::EsimdMoeGateUpIq3DpasKernel<WT>;
        const uint32_t* lut = (WT == GGML_IQ3_S) ? s.ws3.d_iq3s_hf : s.ws3.d_iq3xxs_hf;
        const size_t up_dw_iq3 = size_t(K / 256) * b70::iq3_moe_dpas::block_bytes(WT) * size_t(FF) / sizeof(uint32_t);
        q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(max_u, size_t(FF / 16)), sycl::range<2>(1, size_t(Kernel::WG_N))),
            Kernel{reinterpret_cast<const uint32_t*>(d_Wg), reinterpret_cast<const uint32_t*>(d_Wu),
                   s.ws.d_px, lut, s.ws.d_n_unique, s.ws.d_u_exp, s.ws.d_u_cnt,
                   s.ws.d_u_tok, s.ws.d_u_slot, s.ws.d_act_hf,
                   up_dw_iq3, up_dw_iq3, FF, K});
        b70::iq3_moe_dpas::launch_down<false>(
            q, WT, d_Wd, s.ws.d_act_hf, s.ws3, max_u, E, FF);
    } else {
        static_assert(b70::iq12_moe_dpas::is_iq12_dpas_type(WT));
        b70::iq12_moe_dpas::launch_iq12_gate_up_dpas_m8<false, false>(
            q, WT, d_Wg, d_Wu, s.ws12, max_u, FF, K);
        b70::iq12_moe_dpas::launch_iq12_down_dpas_m8<false, false, false>(
            q, WT, d_Wd, s.ws.d_act_hf, s.ws12, max_u, E, FF);
    }

    b70::kquant_moe_dpas::launch_moe_slot_reduce(
        q, s.ws.d_down_slot, s.d_ids.as<const int32_t>(), s.d_wts.as<const float>(),
        s.d_out.as<float>(), M, top_k, E, false, exp_lo, exp_hi);
}

// Unpermuted FP32 reference MoE matching the grouped reader arithmetic of
// xe2_iquant_gguf.hpp (GateUpKernel act_mul at 931-963, DownKernel accumulation at 1012-1030),
// using b70::dequant_row weights (bit-identical tables to the device readers):
//   - FP32 inputs x (the exact input floats uploaded to d_X; NO half rounding, NO extra clip)
//   - FP32 row dots (float gv, uv, sd accumulated in FP32)
//   - FP32 unclipped SwiGLU: act = gv / (1 + exp(-gv)) * uv
//   - FP32 router-weight accumulation: ym[n] += wt * sd
// Counts SwiGLU intermediates that exceed FP16 max (or are non-finite) so callers can see
// where `act_hf` FP16 storage overflows without clipping or weakening the reference.
void cpu_reference_moe(int M, int top_k, int FF, const std::vector<float>& x,
                       const std::vector<int32_t>& ids, const std::vector<float>& wts,
                       const std::vector<float>& Wg_f, const std::vector<float>& Wu_f,
                       const std::vector<float>& Wd_f, std::vector<float>& out_ref,
                       uint64_t& swiglu_fp16_overflow_count) {
    out_ref.assign(size_t(M) * kE, 0.0f);
    std::vector<float> act(size_t(FF), 0.0f);
    swiglu_fp16_overflow_count = 0;
    for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * kE;
        float* ym = out_ref.data() + size_t(m) * kE;
        for (int t = 0; t < top_k; ++t) {
            const size_t slot = size_t(m) * top_k + t;
            const int eid = ids[slot];
            const float wt = wts[slot];
            if (eid < 0 || eid >= kNumExperts) continue;
            const float* wg_e = Wg_f.data() + size_t(eid) * FF * kE;
            const float* wu_e = Wu_f.data() + size_t(eid) * FF * kE;
            const float* wd_e = Wd_f.data() + size_t(eid) * kE * FF;
            for (int j = 0; j < FF; ++j) {
                const float* wgr = wg_e + size_t(j) * kE;
                const float* wur = wu_e + size_t(j) * kE;
                float gv = 0.0f, uv = 0.0f;
                for (int k = 0; k < kE; ++k) {
                    gv += wgr[k] * xm[k];
                    uv += wur[k] * xm[k];
                }
                const float a = (gv / (1.0f + std::exp(-gv))) * uv;
                act[j] = a;
                if (!std::isfinite(a) || std::fabs(a) > 65504.0f) {
                    ++swiglu_fp16_overflow_count;
                }
            }
            for (int n = 0; n < kE; ++n) {
                const float* wdr = wd_e + size_t(n) * FF;
                float sd = 0.0f;
                for (int j = 0; j < FF; ++j) sd += wdr[j] * act[j];
                ym[n] += wt * sd;
            }
        }
    }
}

void update_metrics_for_case(TypeMetrics& tm, const std::vector<float>& got,
                             const std::vector<float>& ref, int M) {
    double sum_err2 = 0.0, sum_ref2 = 0.0;
    size_t local_nan = 0, local_inf = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = got[i], r = ref[i];
        if (std::isnan(g)) { ++local_nan; continue; }
        if (std::isinf(g)) { ++local_inf; continue; }
        if (!std::isfinite(r)) { ++local_nan; continue; }
        const double d = double(g) - double(r);
        sum_err2 += d * d;
        sum_ref2 += double(r) * double(r);
        const double ad = std::abs(d);
        if (ad > tm.max_abs_err) tm.max_abs_err = ad;
    }
    tm.nan_count += local_nan;
    tm.inf_count += local_inf;
    if (local_nan == 0 && local_inf == 0 && sum_ref2 > 0.0) {
        const double case_rel_l2 = std::sqrt(sum_err2 / sum_ref2);
        if (case_rel_l2 > tm.max_rel_l2) tm.max_rel_l2 = case_rel_l2;
    } else {
        tm.max_rel_l2 = std::numeric_limits<double>::infinity();
    }
    // Per-token-row cosine (and case-level cosine for completeness). Non-finite entries fail closed.
    for (int m = 0; m < M; ++m) {
        double dot = 0.0, ng = 0.0, nr = 0.0;
        bool bad = false;
        for (int e = 0; e < kE; ++e) {
            const double a = double(got[size_t(m) * kE + e]);
            const double b = double(ref[size_t(m) * kE + e]);
            if (!std::isfinite(a) || !std::isfinite(b)) { bad = true; break; }
            dot += a * b;
            ng += a * a;
            nr += b * b;
        }
        const double cos_r = bad ? -1.0 : ((ng > 0.0 && nr > 0.0) ? dot / std::sqrt(ng * nr) : 0.0);
        if (cos_r < tm.min_cosine) tm.min_cosine = cos_r;
    }
    {
        double dot = 0.0, ng = 0.0, nr = 0.0;
        bool bad = false;
        for (size_t i = 0; i < got.size(); ++i) {
            const double a = double(got[i]), b = double(ref[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) { bad = true; break; }
            dot += a * b;
            ng += a * a;
            nr += b * b;
        }
        const double cos_c = bad ? -1.0 : ((ng > 0.0 && nr > 0.0) ? dot / std::sqrt(ng * nr) : 0.0);
        if (cos_c < tm.min_case_cosine) tm.min_case_cosine = cos_c;
    }
    tm.cases++;
}

template <uint32_t WT>
void test_one_type(sycl::queue& q, Scratch& s, uint32_t wtype, const char* name,
                   TypeMetrics& tm_stress, TypeMetrics& tm_normal) {
    QueueDrainGuard drain(q);  // after q, before local USM buffers d_Wg/d_Wu/d_Wd below
    tm_stress.name = name;
    tm_stress.regime = kStressRegime;
    tm_stress.input_distribution = kStressDistDesc;
    tm_stress.wtype = wtype;
    tm_normal.name = name;
    tm_normal.regime = kNormalRegime;
    tm_normal.input_distribution = kNormalDistDesc;
    tm_normal.wtype = wtype;

    const int K = kE, E = kE, n_experts = kNumExperts;
    for (int FF : {256, 512}) {
        const uint64_t seed_base = 0x9E3779B97F4A7C15ULL ^ (uint64_t(wtype) * 0x100000001B3ULL) ^
                                  (uint64_t(FF) << 32);
        std::mt19937_64 wrng(seed_base);
        auto rand_seed = [&]() -> uint64_t { return wrng(); };

        // Unpermuted GGML bytes: gate/up [n_experts, FF, K], down [n_experts, E, FF].
        std::vector<uint8_t> raw_g = make_synth_weights(wtype, n_experts * FF, K, rand_seed());
        std::vector<uint8_t> raw_u = make_synth_weights(wtype, n_experts * FF, K, rand_seed());
        std::vector<uint8_t> raw_d = make_synth_weights(wtype, n_experts * E, FF, rand_seed());

        // Host unpermuted FP32 reference matrices via b70::dequant_row (unmodified raw bytes).
        std::vector<float> Wg_f = dequant_weights(wtype, raw_g, n_experts, FF * K);
        std::vector<float> Wu_f = dequant_weights(wtype, raw_u, n_experts, FF * K);
        std::vector<float> Wd_f = dequant_weights(wtype, raw_d, n_experts, E * FF);

        const size_t gu_bytes = static_cast<size_t>(n_experts) * b70::ggml_row_bytes(wtype, K) * FF;
        const size_t dn_bytes = static_cast<size_t>(n_experts) * b70::ggml_row_bytes(wtype, FF) * E;
        Usm d_Wg(q.get_context(), q.get_device(), gu_bytes, &q);
        Usm d_Wu(q.get_context(), q.get_device(), gu_bytes, &q);
        Usm d_Wd(q.get_context(), q.get_device(), dn_bytes, &q);
        q.memcpy(d_Wg.get(), raw_g.data(), gu_bytes).wait_and_throw();
        q.memcpy(d_Wu.get(), raw_u.data(), gu_bytes).wait_and_throw();
        q.memcpy(d_Wd.get(), raw_d.data(), dn_bytes).wait_and_throw();

        // Release raw host byte buffers before running GPU sweeps (free host RAM early).
        std::vector<uint8_t>().swap(raw_g);
        std::vector<uint8_t>().swap(raw_u);
        std::vector<uint8_t>().swap(raw_d);

        if (wtype == GGML_IQ3_S || wtype == GGML_IQ3_XXS) {
            if (!b70::iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace(
                    q, wtype, d_Wg.as<uint8_t>(), n_experts, FF, K) ||
                !b70::iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace(
                    q, wtype, d_Wu.as<uint8_t>(), n_experts, FF, K) ||
                !b70::iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace(
                    q, wtype, d_Wd.as<uint8_t>(), n_experts, E, FF)) {
                throw std::runtime_error(std::string(name) + ": IQ3 XMX repack rejected weights");
            }
        } else {
            if (!b70::iq12_moe_dpas::repack_iq12_to_xmx_gpu_inplace(
                    q, wtype, d_Wg.as<uint8_t>(), n_experts, FF, K) ||
                !b70::iq12_moe_dpas::repack_iq12_to_xmx_gpu_inplace(
                    q, wtype, d_Wu.as<uint8_t>(), n_experts, FF, K) ||
                !b70::iq12_moe_dpas::repack_iq12_to_xmx_gpu_inplace(
                    q, wtype, d_Wd.as<uint8_t>(), n_experts, E, FF)) {
                throw std::runtime_error(std::string(name) + ": IQ12 XMX repack rejected weights");
            }
        }
        q.wait_and_throw();

        for (int regime_idx = 0; regime_idx < 2; ++regime_idx) {
            const bool stress = (regime_idx == 0);
            TypeMetrics& tm = stress ? tm_stress : tm_normal;
            for (int M : {1, 2, 4, 8}) {
                for (int top_k : {1, 4, 8}) {
                    const uint64_t case_seed = seed_base ^ (uint64_t(M) * 0x9E3779B97F4A7C15ULL) ^
                                              (uint64_t(top_k) * 0xBF58476D1CE4E5B9ULL) ^
                                              (stress ? 0ULL : 0x517CC1B727220A95ULL);
                    std::mt19937_64 rng(case_seed);
                    std::normal_distribution<double> gauss(0.0, 1.0);
                    std::vector<float> X(size_t(M) * K);
                    if (stress) {
                        // EXACT declared stress distribution (unchanged), clamped to FP16 max.
                        for (size_t i = 0; i < X.size(); ++i) {
                            double v = gauss(rng);
                            if (rng() % 200u == 0u) {
                                const double sign = (rng() & 1u) ? 1.0 : -1.0;
                                double mag = 64.0 + double(rng() % 8000u);
                                if (rng() % 32u == 0u) mag = 70000.0 + double(rng() % 10000u);
                                v = sign * mag;
                            }
                            v = std::clamp(v, -65504.0, 65504.0);
                            X[i] = static_cast<float>(v);
                        }
                    } else {
                        // Bounded Gaussian std = 16/sqrt(dim), clipped to +-6*std (~+-2.12 for K=2048,
                        // RMS ~0.35): SwiGLU intermediates stay around ~1e-2..10, well above FP16
                        // subnormal floor (6.1e-5) and well below FP16 max (65504).
                        const double sigma = 16.0 / std::sqrt(static_cast<double>(K));
                        const double lim = 6.0 * sigma;
                        for (size_t i = 0; i < X.size(); ++i) {
                            const double v = std::clamp(gauss(rng) * sigma, -lim, lim);
                            X[i] = static_cast<float>(v);
                        }
                    }

                    std::vector<int32_t> ids(size_t(M) * top_k);
                    std::vector<float> wts(size_t(M) * top_k);
                    for (int m = 0; m < M; ++m) {
                        double wsum = 0.0;
                        for (int t = 0; t < top_k; ++t) {
                            const size_t idx = size_t(m) * top_k + t;
                            ids[idx] = static_cast<int32_t>(rng() % uint64_t(n_experts));
                            wts[idx] = static_cast<float>(0.05 + double(rng() % 10000u) / 10000.0);
                            wsum += wts[idx];
                        }
                        for (int t = 0; t < top_k; ++t) wts[size_t(m) * top_k + t] /= static_cast<float>(wsum);
                    }

                    // Upload inputs; NaN-poison output so untouched elements always fail nan_count.
                    q.memcpy(s.d_X.get(), X.data(), X.size() * sizeof(float));
                    q.memcpy(s.d_ids.get(), ids.data(), ids.size() * sizeof(int32_t));
                    q.memcpy(s.d_wts.get(), wts.data(), wts.size() * sizeof(float));
                    std::vector<float> poison(size_t(8) * E, std::numeric_limits<float>::quiet_NaN());
                    q.memcpy(s.d_out.get(), poison.data(), poison.size() * sizeof(float)).wait_and_throw();

                    run_moe_case<WT>(q, s, d_Wg.as<uint8_t>(), d_Wu.as<uint8_t>(), d_Wd.as<uint8_t>(),
                                     M, top_k, FF);
                    q.wait_and_throw();

                    std::vector<float> got(size_t(M) * E);
                    q.memcpy(got.data(), s.d_out.get(), got.size() * sizeof(float)).wait_and_throw();

                    std::vector<float> ref;
                    uint64_t overflow_cnt = 0;
                    cpu_reference_moe(M, top_k, FF, X, ids, wts, Wg_f, Wu_f, Wd_f, ref, overflow_cnt);
                    tm.swiglu_fp16_overflow_count += overflow_cnt;
                    update_metrics_for_case(tm, got, ref, M);
                }
            }
        }
        q.wait_and_throw();
        // d_Wg, d_Wu, d_Wd freed here at end of each FF scope; their Usm dtors drain q first.
    }
    for (TypeMetrics* tm : {&tm_stress, &tm_normal}) {
        if (!std::isfinite(tm->max_rel_l2)) tm->max_rel_l2 = 1.0e9;
        tm->pass = (tm->cases == 24 && tm->nan_count == 0 && tm->inf_count == 0 &&
                    std::isfinite(tm->max_rel_l2) && tm->max_rel_l2 <= tm->declared_bound);
    }
    q.wait_and_throw();
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    out += "\"";
    return out;
}

int run_all(int device_idx, const std::string& json_path) {
    auto gpus = enum_gpus();
    if (device_idx < 0 || static_cast<size_t>(device_idx) >= gpus.size()) {
        std::fprintf(stderr, "ERROR: --device %d out of range (%zu Level-Zero GPU(s))\n",
                     device_idx, gpus.size());
        return 2;
    }
    sycl::device dev = gpus[size_t(device_idx)];
    sycl::context ctx(dev);  // dedicated single-device context (never spill into host RAM)
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
    QueueDrainGuard q_drain(q);  // declared AFTER q and BEFORE USM buffers / host result vectors

    std::vector<TypeMetrics> stress_results, normal_results;
    stress_results.reserve(7);
    normal_results.reserve(7);
    try {
        {
            Scratch s(ctx, dev, q);
            for (const auto& ts : kTypes) {
                TypeMetrics tm_stress, tm_normal;
                switch (ts.wtype) {
                    case GGML_IQ3_S:   test_one_type<GGML_IQ3_S>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    case GGML_IQ3_XXS: test_one_type<GGML_IQ3_XXS>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    case GGML_IQ2_S:   test_one_type<GGML_IQ2_S>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    case GGML_IQ2_XS:  test_one_type<GGML_IQ2_XS>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    case GGML_IQ2_XXS: test_one_type<GGML_IQ2_XXS>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    case GGML_IQ1_M:   test_one_type<GGML_IQ1_M>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    case GGML_IQ1_S:   test_one_type<GGML_IQ1_S>(q, s, ts.wtype, ts.name, tm_stress, tm_normal); break;
                    default: throw std::runtime_error("unexpected type");
                }
                for (const TypeMetrics* ptm : {&tm_stress, &tm_normal}) {
                    const TypeMetrics& tm = *ptm;
                    std::printf("%-8s %-16s cases=%2d max_rel_l2=%.6e swiglu_fp16_ovf=%llu max_abs_err=%.6e "
                                "min_cosine=%.9f nan=%llu inf=%llu bound=%.3f %s\n",
                                tm.name.c_str(), tm.regime.c_str(), tm.cases, tm.max_rel_l2,
                                static_cast<unsigned long long>(tm.swiglu_fp16_overflow_count),
                                tm.max_abs_err, tm.min_cosine,
                                static_cast<unsigned long long>(tm.nan_count),
                                static_cast<unsigned long long>(tm.inf_count),
                                tm.declared_bound, tm.pass ? "PASS" : "FAIL");
                    std::fflush(stdout);
                }
                stress_results.push_back(tm_stress);
                normal_results.push_back(tm_normal);
            }
            q.wait_and_throw();
        }  // all Scratch USM buffers drain q and free here
    } catch (...) {
        try { q.wait(); } catch (...) {}
        throw;
    }

    auto suite_pass = [](const std::vector<TypeMetrics>& v) {
        if (v.size() != 7) return false;
        for (const auto& r : v) if (!r.pass || r.cases != 24) return false;
        return true;
    };
    const bool stress_pass = suite_pass(stress_results);
    const bool normal_pass = suite_pass(normal_results);
    const bool overall = stress_pass && normal_pass;

    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(10);

    auto type_obj_json = [](std::ostringstream& stream, const TypeMetrics& r) {
        stream << "{\"type_name\": \"" << r.name << "\", \"regime\": \"" << r.regime << "\", "
               << "\"input_distribution\": " << json_escape(r.input_distribution) << ", "
               << "\"wtype\": " << r.wtype << ", "
               << "\"cases\": " << r.cases << ", "
               << "\"max_rel_l2\": " << r.max_rel_l2 << ", "
               << "\"swiglu_fp16_overflow_count\": " << r.swiglu_fp16_overflow_count << ", "
               << "\"max_abs_err\": " << r.max_abs_err << ", "
               << "\"min_cosine\": " << r.min_cosine << ", "
               << "\"min_case_cosine\": " << r.min_case_cosine << ", "
               << "\"nan_count\": " << r.nan_count << ", \"inf_count\": " << r.inf_count << ", "
               << "\"declared_bound\": " << r.declared_bound << ", "
               << "\"pass\": " << (r.pass ? "true" : "false") << "}";
    };
    auto write_suite_json = [&](const char* key, const char* desc, const std::vector<TypeMetrics>& v,
                               bool suite_ok, bool last_suite) {
        double max_rel = 0.0, min_cos = 1.0;
        uint64_t ovf = 0, nans = 0, infs = 0;
        for (const auto& r : v) {
            max_rel = std::max(max_rel, r.max_rel_l2);
            min_cos = std::min(min_cos, r.min_cosine);
            ovf += r.swiglu_fp16_overflow_count;
            nans += r.nan_count;
            infs += r.inf_count;
        }
        os << "    \"" << key << "\": {\n";
        os << "      \"declared_bound\": " << kBound << ",\n";
        os << "      \"input_distribution\": " << json_escape(desc) << ",\n";
        os << "      \"per_type\": {\n";
        for (size_t i = 0; i < v.size(); ++i) {
            os << "        \"" << v[i].name << "\": ";
            type_obj_json(os, v[i]);
            os << (i + 1 < v.size() ? ",\n" : "\n");
        }
        os << "      },\n      \"results\": [\n";
        for (size_t i = 0; i < v.size(); ++i) {
            os << "        ";
            type_obj_json(os, v[i]);
            os << (i + 1 < v.size() ? ",\n" : "\n");
        }
        os << "      ],\n";
        os << "      \"overall_max_rel_l2\": " << max_rel << ",\n";
        os << "      \"overall_min_cosine\": " << min_cos << ",\n";
        os << "      \"swiglu_fp16_overflow_count\": " << ovf << ",\n";
        os << "      \"nan_count\": " << nans << ",\n";
        os << "      \"inf_count\": " << infs << ",\n";
        os << "      \"pass\": " << (suite_ok ? "true" : "false") << "\n";
        os << "    }" << (last_suite ? "\n" : ",\n");
    };

    os << "{\n  \"oracle_id\": \"qwen4_iq3_iq12_moe_dpas\",\n";
    os << "  \"mode\": \"LOSSY\",\n  \"declared_bound\": " << kBound << ",\n";
    os << "  \"device_index\": " << device_idx << ",\n";
    os << "  \"device_name\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n";
    os << "  \"E\": " << kE << ",\n  \"M_values\": [1, 2, 4, 8],\n";
    os << "  \"top_k_values\": [1, 4, 8],\n  \"FF_values\": [256, 512],\n";
    os << "  \"reference\": \"unpermuted FP32 MoE via b70::dequant_row (FP32 X, FP32 row dots, FP32 unclipped SwiGLU act_mul)\",\n";
    os << "  \"suites\": {\n";
    write_suite_json(kStressRegime, kStressDistDesc, stress_results, stress_pass, false);
    write_suite_json(kNormalRegime, kNormalDistDesc, normal_results, normal_pass, true);
    os << "  },\n";
    // Per-type view separating both regimes side by side (never masks either suite).
    os << "  \"per_type\": {\n";
    for (size_t i = 0; i < stress_results.size() && i < normal_results.size(); ++i) {
        os << "    \"" << stress_results[i].name << "\": {\n";
        os << "      \"" << kStressRegime << "\": ";
        type_obj_json(os, stress_results[i]);
        os << ",\n      \"" << kNormalRegime << "\": ";
        type_obj_json(os, normal_results[i]);
        os << "\n    }" << (i + 1 < stress_results.size() ? ",\n" : "\n");
    }
    os << "  },\n";
    os << "  \"results\": [\n";
    for (size_t i = 0; i < stress_results.size(); ++i) {
        os << "    ";
        type_obj_json(os, stress_results[i]);
        os << ",\n";
    }
    for (size_t i = 0; i < normal_results.size(); ++i) {
        os << "    ";
        type_obj_json(os, normal_results[i]);
        os << (i + 1 < normal_results.size() ? ",\n" : "\n");
    }
    os << "  ],\n";
    os << "  \"stress_fp16_max_pass\": " << (stress_pass ? "true" : "false") << ",\n";
    os << "  \"normal_bounded_pass\": " << (normal_pass ? "true" : "false") << ",\n";
    os << "  \"pass\": " << (overall ? "true" : "false") << "\n}\n";

    if (!json_path.empty()) {
        std::filesystem::path jp(json_path);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
        std::ofstream f(json_path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot open --json path: " + json_path);
        f << os.str();
        f.close();
    }
    std::printf("OVERALL %s (json=%s)\n", overall ? "PASS" : "FAIL",
                json_path.empty() ? "<none>" : json_path.c_str());
    return overall ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    int device_idx = 0;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (a == "--device" && i + 1 < argc) {
            device_idx = std::stoi(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--device <idx>] [--json <path>]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    try {
        return run_all(device_idx, json_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }
}
