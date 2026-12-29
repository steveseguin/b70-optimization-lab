// Card-5 0-ULP parity and latency test for b70::iquant_moe_small_m.
// Compile with Arcane's exact FP flags:
//   -O3 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
#include "device.hpp"
#include "iquant_lut_cache.hpp"
#include "kernel_plan_config.hpp"
#include "../src/models/xe2_iquant_moe_small_m.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;

void exact_bits(sycl::queue& q, const char* label, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n), b(n + 1);
    q.memcpy(a.data(), ref, n * sizeof(float));
    q.memcpy(b.data(), got, (n + 1) * sizeof(float));
    q.wait_and_throw();
    if (std::bit_cast<uint32_t>(b[n]) != UINT32_MAX) {
        throw std::runtime_error(std::string(label) + " wrote past trailing canary");
    }
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
            std::fprintf(stderr, "%s[%zu] ref=%a (0x%08x) got=%a (0x%08x)\n",
                         label, i, a[i], std::bit_cast<uint32_t>(a[i]),
                         b[i], std::bit_cast<uint32_t>(b[i]));
            break;
        }
        throw std::runtime_error(std::string(label) + " 0-ULP mismatch");
    }
}

struct IquantBank {
    size_t row_bytes = 0;
    size_t exp_bytes = 0;
    uint8_t* ptr = nullptr;

    void init(DeviceContext& dev, std::mt19937& rng, uint32_t wtype, int n_exp, int rows, int K) {
        row_bytes = iquant_detail::row_bytes(wtype, K);
        exp_bytes = row_bytes * static_cast<size_t>(rows);
        const size_t blk_bytes = iquant_detail::block_bytes(wtype);
        const size_t total = exp_bytes * static_cast<size_t>(n_exp);
        ptr = dev.alloc_dev<uint8_t>(total);
        std::vector<uint8_t> buf(exp_bytes);
        for (int e = 0; e < n_exp; ++e) {
            for (auto& b : buf) b = static_cast<uint8_t>(rng());
            for (size_t off = 0; off < exp_bytes; off += blk_bytes) {
                if (wtype == GGML_IQ1_M) {
                    // Ensure half_float(dbits) is finite and small by fixing the top scale nibble (sc3[15:12]).
                    const uint16_t sc3_hi = static_cast<uint16_t>(0x1000u + ((rng() & 0x07u) << 8));
                    buf[off + 54] = static_cast<uint8_t>(buf[off + 54] & 0xFFu);
                    buf[off + 55] = static_cast<uint8_t>((sc3_hi >> 8) | (buf[off + 55] & 0x0Fu));
                    // Keep combined exponent bits bounded cleanly to finite non-zero FP16 values (~0.002..0.05).
                    const uint16_t d = static_cast<uint16_t>(0x2400u + (rng() & 0x03FFu));
                    buf[off + 48] = static_cast<uint8_t>((buf[off + 48] & 0xFFu));
                    buf[off + 49] = static_cast<uint8_t>((buf[off + 49] & 0x0Fu) | ((d & 0x000Fu) << 4));
                    buf[off + 50] = static_cast<uint8_t>((buf[off + 50] & 0xFFu));
                    buf[off + 51] = static_cast<uint8_t>((buf[off + 51] & 0x0Fu) | (d & 0x00F0u));
                    buf[off + 52] = static_cast<uint8_t>((buf[off + 52] & 0xFFu));
                    buf[off + 53] = static_cast<uint8_t>((buf[off + 53] & 0x0Fu) | ((d >> 4) & 0x00F0u));
                    buf[off + 55] = static_cast<uint8_t>((buf[off + 55] & 0x0Fu) | ((d >> 8) & 0x00F0u));
                } else {
                    const uint16_t scale = static_cast<uint16_t>((wtype == GGML_IQ1_S ? 0x2400u : 0x1800u) + (rng() & 0x07FFu));
                    buf[off + 0] = static_cast<uint8_t>(scale);
                    buf[off + 1] = static_cast<uint8_t>(scale >> 8);
                }
            }
            dev.q.memcpy(ptr + static_cast<size_t>(e) * exp_bytes, buf.data(), exp_bytes);
            dev.q.wait_and_throw();
        }
    }
};

void negative_validation_tests(DeviceContext& dev) {
    auto& q = dev.q;
    sycl::queue unordered(dev.ctx, dev.dev);
    auto* dummy_u8 = dev.alloc_dev<uint8_t>(64);
    auto* dummy_f  = dev.alloc_dev<float>(64);
    auto* dummy_i  = dev.alloc_dev<int32_t>(64);
    auto* mis_f    = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dummy_f) + 2);
    auto* mis_i    = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(dummy_i) + 2);

    if (iquant_moe_small_m::type_supported(GGML_Q4_K) || iquant_moe_small_m::type_supported(GGML_Q8_0) ||
        iquant_moe_small_m::type_supported(GGML_Q2_0) || iquant_moe_small_m::type_supported(GGML_IQ4_XS) ||
        !iquant_moe_small_m::type_supported(GGML_IQ3_S) || !iquant_moe_small_m::type_supported(GGML_IQ1_M)) {
        throw std::runtime_error("type_supported contract failed");
    }
    if (iquant_moe_small_m::can_launch_gate_up(q, GGML_Q2_0, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, nullptr, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, mis_i, dummy_f, 2, 8, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, mis_f, 2, 8, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 0, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 17, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 0, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 256, 128, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 256, 256, -1, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 256, 256, 10, 10)) {
        throw std::runtime_error("can_launch_gate_up accepted invalid arg");
    }
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 1, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted M=1");
    if (iquant_moe_small_m::can_launch_ffn(unordered, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted unordered queue");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           mis_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted misaligned X");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, mis_f, dummy_f, dummy_f, 2, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted misaligned exp_wts");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, mis_f, 2, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted misaligned out");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 65, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted M*top_k > 512");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 256, 256, 256, 0, 513))
        throw std::runtime_error("accepted exp span > 512");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 128, 256, 256, 0, 64))
        throw std::runtime_error("accepted FF%256 != 0");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 256, 0, 256, 0, 64))
        throw std::runtime_error("accepted E=0");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 256, std::numeric_limits<int>::max(), 256, 0, 2))
        throw std::runtime_error("accepted M*E > INT_MAX");
    if (iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 8, 8, 0x7fffff00, 256, 0x7fffff00, 0, 512))
        throw std::runtime_error("accepted routed_extents_fit overflow");
    if (iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8 + 1, nullptr, dummy_f, dummy_i, dummy_f, 2, 8, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_gate_up(q, GGML_IQ3_S, dummy_u8, dummy_u8 + 1, dummy_f, dummy_i, dummy_f, 2, 8, 256, 256, 0, 64) ||
        iquant_moe_small_m::can_launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, dummy_u8, nullptr, dummy_u8 + 1,
                                           dummy_f, dummy_i, dummy_f, dummy_f, dummy_f, 2, 8, 256, 256, 256, 0, 64))
        throw std::runtime_error("accepted odd IQ3_S weight address");
    std::puts("PASS negative validation tests");
}

void verify_case(
    DeviceContext& dev, std::mt19937& rng,
    uint32_t w_gu_type, uint32_t w_down_type,
    bool fused_gu, bool use_geglu, bool add_to_out,
    int n_exp, int exp_lo, int exp_hi,
    int M, int top_k, int E, int FF, int K,
    int x_float_offset = 0, bool force_all_oob = false, bool test_ffn_direct = false
) {
    auto& q = dev.q;
    const int n_local = exp_hi - exp_lo;
    IquantBank wg, wu, wd;
    wg.init(dev, rng, w_gu_type, n_local, fused_gu ? (2 * FF) : FF, K);
    if (!fused_gu) wu.init(dev, rng, w_gu_type, n_local, FF, K);
    wd.init(dev, rng, w_down_type, n_local, E, FF);

    std::vector<float> hx(size_t(M) * K + x_float_offset);
    for (float& v : hx) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    std::vector<float> hbase(size_t(M) * E);
    for (float& v : hbase) v = float(rng() >> 8) * 0x1p-24f - 0.5f;

    std::vector<int32_t> hids(size_t(M) * top_k);
    std::vector<float> hwts(size_t(M) * top_k);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const size_t idx = size_t(m) * top_k + k;
            if (force_all_oob) {
                hids[idx] = (k % 3 == 0) ? -1 : ((k & 1) ? (exp_lo > 0 ? 0 : exp_hi) : (exp_hi + (k % 5)));
            } else if ((m % 3 == 0) && (k < 2) && (exp_lo > 0 || exp_hi < n_exp)) {
                // Inject out-of-range IDs (including negative ID -1) to exercise EP slice filtering.
                hids[idx] = (k == 0 && (m & 1)) ? -1 : ((exp_lo > 0 && (k == 0)) ? 0 : exp_hi);
            } else if (m < 7 && k == 0 && n_local > 1) {
                // Guarantee cnt >= 4 (up to 7 hits on a single expert) in the same batch!
                hids[idx] = exp_lo + 1;
            } else {
                hids[idx] = exp_lo + static_cast<int>(rng() % static_cast<uint32_t>(std::min(n_local, 10)));
            }
            hwts[idx] = (idx % 7 == 0) ? -0.0f : (static_cast<float>(1 + (rng() % 19)) / 32.0f);
        }
    }

    auto* d_x_alloc = dev.alloc_dev<float>(hx.size());
    const float* d_x = d_x_alloc + x_float_offset;
    auto* d_ids = dev.alloc_dev<int32_t>(hids.size());
    auto* d_wts = dev.alloc_dev<float>(hwts.size());
    auto* d_act_ref = dev.alloc_dev<float>(size_t(M) * top_k * FF);
    auto* d_act_got = dev.alloc_dev<float>(size_t(M) * top_k * FF + 1);
    auto* d_out_ref = dev.alloc_dev<float>(size_t(M) * E);
    auto* d_out_got = dev.alloc_dev<float>(size_t(M) * E + 1);

    q.memcpy(d_x_alloc, hx.data(), hx.size() * sizeof(float));
    q.memcpy(d_ids, hids.data(), hids.size() * sizeof(int32_t));
    q.memcpy(d_wts, hwts.data(), hwts.size() * sizeof(float));
    q.memcpy(d_out_ref, hbase.data(), hbase.size() * sizeof(float));
    q.memcpy(d_out_got, hbase.data(), hbase.size() * sizeof(float));
    q.memset(d_act_ref, 0xA5, size_t(M) * top_k * FF * sizeof(float));
    q.memset(d_act_got, 0xFF, (size_t(M) * top_k * FF + 1) * sizeof(float));
    q.memset(d_out_got + size_t(M) * E, 0xFF, sizeof(float));
    q.wait_and_throw();

    const uint8_t* wup_ptr = fused_gu ? nullptr : wu.ptr;
    // Reference: xe2_iquant_gguf.hpp ungrouped GateUp + Down
    if (!try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), w_gu_type, use_geglu, wg.ptr, wup_ptr, d_x, d_ids, d_act_ref,
                                           M, top_k, FF, K, exp_lo, exp_hi)) {
        throw std::runtime_error("reference gate_up launch failed");
    }
    if (!try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), w_down_type, wd.ptr, d_act_ref, d_ids, d_wts, d_out_ref,
                                           M, top_k, E, FF, add_to_out, exp_lo, exp_hi)) {
        throw std::runtime_error("reference down launch failed");
    }

    if (!iquant_moe_small_m::can_launch_ffn(q, w_gu_type, w_down_type, wg.ptr, wup_ptr, wd.ptr,
                                            d_x, d_ids, d_wts, d_act_got, d_out_got,
                                            M, top_k, FF, E, K, exp_lo, exp_hi)) {
        throw std::runtime_error("can_launch_ffn unexpectedly returned false");
    }
    if (test_ffn_direct) {
        // NaN-poison OOB act_scratch to verify zero_oob_slots=false inside launch_ffn is safe!
        iquant_moe_small_m::launch_ffn(
            q, w_gu_type, w_down_type, use_geglu, wg.ptr, wup_ptr, wd.ptr,
            d_x, d_ids, d_wts, d_act_got, d_out_got, M, top_k, FF, E, K, add_to_out, exp_lo, exp_hi);
    } else {
        const auto pp = iquant_moe_small_m::prepare_and_launch_gate_up(
            q, w_gu_type, use_geglu, wg.ptr, wup_ptr, d_x, d_ids, d_act_got,
            M, top_k, FF, K, exp_lo, exp_hi, E, /*zero_oob_slots=*/true);
        iquant_moe_small_m::launch_down_and_reduce(
            q, w_down_type, wd.ptr, d_act_got, d_ids, d_wts, d_out_got,
            M, top_k, E, FF, add_to_out, exp_lo, exp_hi, pp);
    }
    q.wait_and_throw();

    const std::string tag = "t_gu=" + std::to_string(w_gu_type) + " t_dn=" + std::to_string(w_down_type) +
        " M=" + std::to_string(M) + " E=" + std::to_string(E) + " FF=" + std::to_string(FF) +
        " fused=" + std::to_string(fused_gu) + " geglu=" + std::to_string(use_geglu) +
        " add=" + std::to_string(add_to_out) + " xo=" + std::to_string(x_float_offset) +
        " oob=" + std::to_string(force_all_oob) + " direct=" + std::to_string(test_ffn_direct);
    if (!test_ffn_direct) {
        exact_bits(q, (tag + " act").c_str(), d_act_ref, d_act_got, size_t(M) * top_k * FF);
    }
    exact_bits(q, (tag + " out").c_str(), d_out_ref, d_out_got, size_t(M) * E);

    // Hybrid path check: grouped GateUp (E_for_down_slot=0, zero_oob_slots=false) + ungrouped Down.
    q.memcpy(d_out_got, hbase.data(), hbase.size() * sizeof(float));
    q.memset(d_act_got, 0xFF, (size_t(M) * top_k * FF + 1) * sizeof(float));
    q.memset(d_out_got + size_t(M) * E, 0xFF, sizeof(float));
    q.wait_and_throw();
    (void)iquant_moe_small_m::prepare_and_launch_gate_up(
        q, w_gu_type, use_geglu, wg.ptr, wup_ptr, d_x, d_ids, d_act_got,
        M, top_k, FF, K, exp_lo, exp_hi, /*E_for_down_slot=*/0, /*zero_oob_slots=*/false);
    if (!try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), w_down_type, wd.ptr, d_act_got, d_ids, d_wts, d_out_got,
                                           M, top_k, E, FF, add_to_out, exp_lo, exp_hi)) {
        throw std::runtime_error("hybrid reference down launch failed");
    }
    q.wait_and_throw();
    exact_bits(q, (tag + " hybrid_out").c_str(), d_out_ref, d_out_got, size_t(M) * E);
}

void verify_down_matrix(DeviceContext& dev, std::mt19937& rng, int FF) {
    auto& q = dev.q;
    constexpr int E = 259, K = 256, max_pairs = 64;
    constexpr std::array<uint32_t, 5> types{GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ2_S, GGML_IQ2_XS, GGML_IQ2_XXS};
    // Reuse banks and buffers across shapes. DeviceContext holds allocations until teardown.
    IquantBank gu;
    gu.init(dev, rng, GGML_IQ3_S, 256, 2 * FF, K);
    std::array<IquantBank, types.size()> wd;
    for (size_t t = 0; t < types.size(); ++t) wd[t].init(dev, rng, types[t], 256, E, FF);
    std::vector<float> hx(8 * K), base(8 * E);
    for (float& v : hx) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    for (float& v : base) v = float(rng() >> 8) * 0x1p-24f - 0.5f;
    auto* x = dev.alloc_dev<float>(hx.size());
    auto* ids = dev.alloc_dev<int32_t>(max_pairs);
    auto* wts = dev.alloc_dev<float>(max_pairs);
    auto* ref_act = dev.alloc_dev<float>(max_pairs * FF);
    auto* ref_out = dev.alloc_dev<float>(base.size());
    auto* act_buf = dev.alloc_dev<float>(max_pairs * FF + 2);
    auto* out_buf = dev.alloc_dev<float>(base.size() + 2);
    q.memcpy(x, hx.data(), hx.size() * sizeof(float));

    // Keep nine pairs for every negative launch so a plan mismatch cannot mask a bad guard.
    q.memset(ids, 0, 9 * sizeof(int32_t));
    const auto plan = iquant_moe_small_m::prepare_and_launch_gate_up(
        q, GGML_IQ3_S, false, gu.ptr, nullptr, x, ids, act_buf, 3, 3, FF, K, 0, 256, 0);
    auto reject = [&](uint32_t type, int m, int k, const float* act, const uint8_t* weights) {
        if (iquant_moe_small_m::can_launch_verify_down(q, type, weights, act, ids, wts, out_buf, m, k, E, FF, 0, 256))
            throw std::runtime_error("can_launch_verify_down accepted invalid arguments");
        try {
            iquant_moe_small_m::launch_verify_down_and_reduce(
                q, type, weights, act, ids, wts, out_buf, m, k, E, FF, false, 0, 256, plan);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("verify down did not throw std::invalid_argument");
    };
    reject(GGML_IQ1_S, 3, 3, act_buf, wd[0].ptr);
    reject(GGML_IQ3_S, 1, 9, act_buf, wd[0].ptr);
    reject(GGML_IQ3_S, 9, 1, act_buf, wd[0].ptr);
    reject(GGML_IQ3_S, 3, 3, reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(act_buf) + 2), wd[0].ptr);
    reject(GGML_IQ3_S, 3, 3, act_buf, wd[0].ptr + 1);
    reject(GGML_IQ3_XXS, 3, 3, act_buf, wd[1].ptr + 2);
    if (!iquant_moe_small_m::can_launch_verify_down(q, GGML_IQ3_S, wd[0].ptr + 2, act_buf, ids, wts, out_buf,
                                                    3, 3, E, FF, 0, 256))
        throw std::runtime_error("verify down rejected 2-byte aligned IQ3_S weights");

    struct Routes { int lo, hi, offset; bool all_oob; };
    constexpr Routes routes[] = {{0, 1, 0, false}, {0, 256, 1, false}, {16, 48, 1, false}, {16, 48, 1, true}};
    for (int M = 2; M <= 8; ++M) for (int top_k : {1, 8, 16}) {
        const int pairs = M * top_k;
        if (pairs > max_pairs) {
            if (iquant_moe_small_m::can_launch_verify_down(q, GGML_IQ3_S, wd[0].ptr, act_buf, ids, wts, out_buf,
                                                           M, top_k, E, FF, 0, 256))
                throw std::runtime_error("verify down accepted more than 64 pairs");
            continue;
        }
        for (const auto [lo, hi, offset, all_oob] : routes) {
            std::array<int32_t, max_pairs> hids;
            std::array<float, max_pairs> hwts;
            for (int i = 0; i < pairs; ++i) {
                // Split repeated hits into groups of four, hit all 64 unique slots, or mix local and remote IDs.
                if (hi == 1) hids[i] = 0;
                else if (hi == 256) hids[i] = 255 - i;
                else if (all_oob || i % 5 == 0) hids[i] = (i & 1) ? hi : lo - 1;
                else hids[i] = lo + i % 7;
                hwts[i] = (hids[i] < lo || hids[i] >= hi) ? std::numeric_limits<float>::quiet_NaN()
                                                          : float(rng() >> 8) * 0x1p-24f;
            }
            float* act = act_buf + offset;
            float* out = out_buf + offset;
            q.memcpy(ids, hids.data(), pairs * sizeof(int32_t));
            q.memcpy(wts, hwts.data(), pairs * sizeof(float));
            q.memset(act, 0xff, (pairs * FF + 1) * sizeof(float));
            if (!try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, false, gu.ptr, nullptr, x, ids, ref_act,
                                                   M, top_k, FF, K, lo, hi))
                throw std::runtime_error("verify reference GateUp failed");
            auto pp = iquant_moe_small_m::prepare_and_launch_gate_up(
                q, GGML_IQ3_S, false, gu.ptr, nullptr, x, ids, act, M, top_k, FF, K, lo, hi,
                /*E_for_down_slot=*/0, /*zero_oob_slots=*/true);
            if (pp.E_for_down_slot != 0) throw std::runtime_error("unexpected down scratch extent");
            pp.d_down_slot = nullptr; // The single-pass kernel must only consume the routing plan.
            const std::string tag = "VerifyDown M=" + std::to_string(M) + " top_k=" + std::to_string(top_k) +
                " FF=" + std::to_string(FF) + " local=" + std::to_string(hi - lo) + " oob=" + std::to_string(all_oob);
            exact_bits(q, (tag + " act").c_str(), ref_act, act, pairs * FF);
            for (size_t t = 0; t < types.size(); ++t) for (bool add : {false, true}) {
                q.memcpy(ref_out, base.data(), M * E * sizeof(float));
                q.memcpy(out, base.data(), M * E * sizeof(float));
                q.memset(out + M * E, 0xff, sizeof(float));
                if (!try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), types[t], wd[t].ptr, ref_act, ids, wts, ref_out,
                                                       M, top_k, E, FF, add, lo, hi))
                    throw std::runtime_error("verify reference Down failed");
                iquant_moe_small_m::launch_verify_down_and_reduce(
                    q, types[t], wd[t].ptr, act, ids, wts, out, M, top_k, E, FF, add, lo, hi, pp);
                const auto label = tag + " type=" + std::to_string(types[t]) + " add=" + std::to_string(add);
                exact_bits(q, label.c_str(), ref_out, out, M * E);
            }
        }
    }
    std::printf("PASS VerifyDown FF=%d, all five formats, M=2..8, E=259, add/overwrite, EP, validation, 0-ULP\n", FF);
}

void verify_iq3s_sg16_paths(DeviceContext& dev, std::mt19937& rng) {
    auto& q = dev.q;
    // Verify decoupled env defaults (only SmallMDown is enabled by default).
    unsetenv("B70_IQUANT_MOE_SG_VERIFY");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM_GU");
    if (iquant_moe_small_m::sg_verify_enabled() || !iquant_moe_small_m::sg_smallm_enabled() ||
        iquant_moe_small_m::sg_smallm_gu_enabled()) {
        throw std::runtime_error("SG16 default env flag contract failed");
    }
    // Verify independent switch isolation (no cross-wired env names).
    setenv("B70_IQUANT_MOE_SG_VERIFY", "1", 1);
    if (!iquant_moe_small_m::sg_verify_enabled() || !iquant_moe_small_m::sg_smallm_enabled() ||
        iquant_moe_small_m::sg_smallm_gu_enabled()) {
        throw std::runtime_error("SG_VERIFY independent toggle failed");
    }
    setenv("B70_IQUANT_MOE_SG_SMALLM", "0", 1);
    if (!iquant_moe_small_m::sg_verify_enabled() || iquant_moe_small_m::sg_smallm_enabled() ||
        iquant_moe_small_m::sg_smallm_gu_enabled()) {
        throw std::runtime_error("SG_SMALLM explicit disable failed");
    }
    setenv("B70_IQUANT_MOE_SG_VERIFY", "0", 1);
    setenv("B70_IQUANT_MOE_SG_SMALLM_GU", "1", 1);
    if (iquant_moe_small_m::sg_verify_enabled() || iquant_moe_small_m::sg_smallm_enabled() ||
        !iquant_moe_small_m::sg_smallm_gu_enabled()) {
        throw std::runtime_error("SG_SMALLM_GU independent toggle failed");
    }
    unsetenv("B70_IQUANT_MOE_SG_VERIFY");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM_GU");

    auto fill_iq3s = [&](std::vector<uint8_t>& buf) {
        for (size_t off = 0; off < buf.size(); off += 110u) {
            const uint16_t d = static_cast<uint16_t>(0x1800u + (rng() & 0x07FFu));
            buf[off + 0] = static_cast<uint8_t>(d);
            buf[off + 1] = static_cast<uint8_t>(d >> 8);
            for (size_t j = 2; j < 110u; ++j) buf[off + j] = static_cast<uint8_t>(rng());
        }
    };

    // 1. Page-end flush tail-allocation & addr%4==2 guard test across M in {2, 4, 7, 8, 41}, FF in {256, 512}.
    constexpr int E_exp = 3, K = 512, E_out = 259, top_k = 8, max_M = 41;
    std::vector<float> hx(size_t(max_M) * K);
    for (float& v : hx) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    std::vector<float> hbase(size_t(max_M) * E_out);
    for (float& v : hbase) v = float(rng() >> 8) * 0x1p-24f - 0.5f;

    auto* d_x = dev.alloc_dev<float>(hx.size());
    auto* d_ids = dev.alloc_dev<int32_t>(size_t(max_M) * top_k);
    auto* d_wts = dev.alloc_dev<float>(size_t(max_M) * top_k);
    auto* d_act_ref = dev.alloc_dev<float>(size_t(max_M) * top_k * 512);
    auto* d_act_got = dev.alloc_dev<float>(size_t(max_M) * top_k * 512 + 1);
    auto* d_out_ref = dev.alloc_dev<float>(size_t(max_M) * E_out);
    auto* d_out_got = dev.alloc_dev<float>(size_t(max_M) * E_out + 1);
    q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
    q.wait_and_throw();

    auto round64k = [](size_t n) { return ((n + 65535u) / 65536u) * 65536u; };
    for (int FF : {256, 512}) {
        const size_t gu_rb = size_t(K / 256) * 110u;
        const size_t dn_rb = size_t(FF / 256) * 110u;
        const size_t gu_bytes = size_t(E_exp) * FF * gu_rb;
        const size_t dn_bytes = size_t(E_exp) * E_out * dn_rb;
        const size_t gu_alloc = round64k(gu_bytes + 64u);
        const size_t dn_alloc = round64k(dn_bytes + 64u);

        auto* raw_wg = dev.alloc_dev<uint8_t>(gu_alloc);
        auto* raw_wu = dev.alloc_dev<uint8_t>(gu_alloc);
        auto* raw_wd = dev.alloc_dev<uint8_t>(dn_alloc);
        std::vector<uint8_t> hwg(gu_bytes), hwu(gu_bytes), hwd(dn_bytes);
        fill_iq3s(hwg);
        fill_iq3s(hwu);
        fill_iq3s(hwd);

        for (int align_mod4 : {0, 2}) {
            // Note: ordinary sycl::malloc_device allocations have no unmapped guard page;
            // exact_bits checks trailing output canaries, while align_mod4==2 & dn_bytes%4==2
            // places the final mod-2 block flush at raw + alloc_size.
            const size_t gu_off = (align_mod4 == 2) ? (gu_alloc - gu_bytes - ((gu_alloc - gu_bytes) % 4 == 2 ? 0u : 2u))
                                                    : (gu_alloc - gu_bytes - ((gu_alloc - gu_bytes) % 4 == 0 ? 0u : 2u));
            const size_t dn_off = (align_mod4 == 2) ? (dn_alloc - dn_bytes - ((dn_alloc - dn_bytes) % 4 == 2 ? 0u : 2u))
                                                    : (dn_alloc - dn_bytes - ((dn_alloc - dn_bytes) % 4 == 0 ? 0u : 2u));
            uint8_t* wg_ptr = raw_wg + gu_off;
            uint8_t* wu_ptr = raw_wu + gu_off;
            uint8_t* wd_ptr = raw_wd + dn_off;
            if ((reinterpret_cast<uintptr_t>(wg_ptr) & 3u) != static_cast<uintptr_t>(align_mod4) ||
                (reinterpret_cast<uintptr_t>(wd_ptr) & 3u) != static_cast<uintptr_t>(align_mod4)) {
                throw std::runtime_error("unexpected SG16 test weight alignment");
            }
            q.memcpy(wg_ptr, hwg.data(), gu_bytes);
            q.memcpy(wu_ptr, hwu.data(), gu_bytes);
            q.memcpy(wd_ptr, hwd.data(), dn_bytes);
            q.wait_and_throw();

            for (int M : {2, 4, 7, 8, 9, 41}) {
                std::vector<int32_t> hids(size_t(M) * top_k);
                std::vector<float> hwts(size_t(M) * top_k);
                for (int i = 0; i < M * top_k; ++i) {
                    hids[i] = (i % 5 == 0) ? (E_exp - 1) : (i % E_exp);
                    hwts[i] = float(1 + (rng() % 17)) / 32.0f;
                }
                q.memcpy(d_ids, hids.data(), hids.size() * sizeof(int32_t));
                q.memcpy(d_wts, hwts.data(), hwts.size() * sizeof(float));
                q.wait_and_throw();

                if (!try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, false, wg_ptr, wu_ptr, d_x, d_ids, d_act_ref,
                                                       M, top_k, FF, K, 0, E_exp)) {
                    throw std::runtime_error("SG16 ref gate_up failed");
                }

                // Exercise explicit disable ("0","0","0") vs isolated single-switch & all-on at M=8/9 boundary.
                for (bool add : {false, true}) {
                    const bool use_geglu = (align_mod4 == 2 && add);
                    if (!try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, use_geglu, wg_ptr, wu_ptr, d_x, d_ids, d_act_ref,
                                                           M, top_k, FF, K, 0, E_exp)) {
                        throw std::runtime_error("SG16 ref gate_up failed");
                    }
                    q.memcpy(d_out_ref, hbase.data(), size_t(M) * E_out * sizeof(float));
                    if (!try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, wd_ptr, d_act_ref, d_ids, d_wts, d_out_ref,
                                                           M, top_k, E_out, FF, add, 0, E_exp)) {
                        throw std::runtime_error("SG16 ref down failed");
                    }
                    for (bool all_on : {false, true}) {
                        setenv("B70_IQUANT_MOE_SG_VERIFY", (all_on || (M <= 8 && FF == 256)) ? "1" : "0", 1);
                        setenv("B70_IQUANT_MOE_SG_SMALLM", (all_on || (M >= 9 && FF == 512)) ? "1" : "0", 1);
                        setenv("B70_IQUANT_MOE_SG_SMALLM_GU", (all_on || (M >= 9 && FF == 256)) ? "1" : "0", 1);
                        q.memcpy(d_out_got, hbase.data(), size_t(M) * E_out * sizeof(float));
                        q.memset(d_act_got, 0xff, (size_t(M) * top_k * FF + 1) * sizeof(float));
                        q.memset(d_out_got + size_t(M) * E_out, 0xff, sizeof(float));

                        const auto pp = iquant_moe_small_m::prepare_and_launch_gate_up(
                            q, GGML_IQ3_S, use_geglu, wg_ptr, wu_ptr, d_x, d_ids, d_act_got,
                            M, top_k, FF, K, 0, E_exp, E_out, false);
                        const std::string tag = "SG16 FF=" + std::to_string(FF) + " M=" + std::to_string(M) +
                            " mod4=" + std::to_string(align_mod4) + " add=" + std::to_string(add) +
                            " geglu=" + std::to_string(use_geglu) + " on=" + std::to_string(all_on);
                        exact_bits(q, (tag + " GU").c_str(), d_act_ref, d_act_got, size_t(M) * top_k * FF);

                        if (M <= 8) {
                            iquant_moe_small_m::launch_verify_down_and_reduce(
                                q, GGML_IQ3_S, wd_ptr, d_act_got, d_ids, d_wts, d_out_got,
                                M, top_k, E_out, FF, add, 0, E_exp, pp);
                            exact_bits(q, (tag + " VDN").c_str(), d_out_ref, d_out_got, size_t(M) * E_out);
                            q.memcpy(d_out_got, hbase.data(), size_t(M) * E_out * sizeof(float));
                            q.memset(d_out_got + size_t(M) * E_out, 0xff, sizeof(float));
                        }
                        iquant_moe_small_m::launch_down_and_reduce(
                            q, GGML_IQ3_S, wd_ptr, d_act_got, d_ids, d_wts, d_out_got,
                            M, top_k, E_out, FF, add, 0, E_exp, pp);
                        exact_bits(q, (tag + " SMDN").c_str(), d_out_ref, d_out_got, size_t(M) * E_out);
                    }
                }
            }
        }
    }
    unsetenv("B70_IQUANT_MOE_SG_VERIFY");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM_GU");
    std::puts("PASS SG16 coalesced IQ3_S Verify & SmallM (M=2,4,7,8,41, FF=256/512, addr%4==2 flush tail, 0-ULP)");
}

void bench_qwen4_shape(DeviceContext& dev, std::mt19937& rng, int M, int FF, int top_k = 8) {
    auto& q = dev.q;
    constexpr int E = 2048;
    constexpr int K = 2048;
    constexpr int n_exp = 64;
    IquantBank wg, wu, wd;
    wg.init(dev, rng, GGML_IQ3_S, n_exp, FF, K);
    wu.init(dev, rng, GGML_IQ3_S, n_exp, FF, K);
    wd.init(dev, rng, GGML_IQ3_S, n_exp, E, FF);

    std::vector<float> hx(size_t(M) * K);
    for (float& v : hx) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    // Realistic ~55% unique experts (mix of cnt=1..4) as seen in live M=8 verify & M=42 prefill
    std::vector<int32_t> hids(size_t(M) * top_k);
    std::vector<float> hwts(size_t(M) * top_k);
    const int pool_e = std::max(12, (M * top_k) / 2);
    for (size_t i = 0; i < hids.size(); ++i) {
        hids[i] = static_cast<int32_t>(rng() % static_cast<uint32_t>(pool_e));
        hwts[i] = 0.125f;
    }

    auto* d_x = dev.alloc_dev<float>(hx.size());
    auto* d_ids = dev.alloc_dev<int32_t>(hids.size());
    auto* d_wts = dev.alloc_dev<float>(hwts.size());
    auto* d_act_ref = dev.alloc_dev<float>(size_t(M) * top_k * FF);
    auto* d_act_got = dev.alloc_dev<float>(size_t(M) * top_k * FF);
    auto* d_out_ref = dev.alloc_dev<float>(size_t(M) * E);
    auto* d_out_got = dev.alloc_dev<float>(size_t(M) * E + 1);
    q.memcpy(d_x, hx.data(), hx.size() * sizeof(float));
    q.memcpy(d_ids, hids.data(), hids.size() * sizeof(int32_t));
    q.memcpy(d_wts, hwts.data(), hwts.size() * sizeof(float));
    q.wait_and_throw();

    // 0-ULP check on exact Qwen4 shape before timing
    q.memset(d_out_got, 0xff, (size_t(M) * E + 1) * sizeof(float));
    try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, false, wg.ptr, wu.ptr, d_x, d_ids, d_act_ref, M, top_k, FF, K, 0, n_exp);
    try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, wd.ptr, d_act_ref, d_ids, d_wts, d_out_ref, M, top_k, E, FF, false, 0, n_exp);
    iquant_moe_small_m::launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, false, wg.ptr, wu.ptr, wd.ptr,
                                   d_x, d_ids, d_wts, d_act_got, d_out_got, M, top_k, FF, E, K, false, 0, n_exp);
    exact_bits(q, "Qwen4 shape DN+red", d_out_ref, d_out_got, size_t(M) * E);
    auto verify_dn = [&](const iquant_moe_small_m::PreparedPlan& pp) {
        iquant_moe_small_m::launch_verify_down_and_reduce(
            q, GGML_IQ3_S, wd.ptr, d_act_got, d_ids, d_wts, d_out_got, M, top_k, E, FF, false, 0, n_exp, pp);
    };
    if (M <= 8) {
        q.memset(d_out_got, 0xff, (size_t(M) * E + 1) * sizeof(float));
        verify_dn(iquant_moe_small_m::prepare_and_launch_gate_up(
            q, GGML_IQ3_S, false, wg.ptr, wu.ptr, d_x, d_ids, d_act_got, M, top_k, FF, K, 0, n_exp, 0));
        exact_bits(q, "Qwen4 shape V-DN+red", d_out_ref, d_out_got, size_t(M) * E);
    }

    auto median_us = [&](auto&& fn) {
        for (int w = 0; w < 5; ++w) { fn(); q.wait_and_throw(); }
        std::vector<double> ts;
        ts.reserve(40);
        for (int it = 0; it < 40; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            q.wait_and_throw();
            const auto t1 = std::chrono::steady_clock::now();
            ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    const double base_gu_us = median_us([&] {
        try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, false, wg.ptr, wu.ptr, d_x, d_ids, d_act_ref, M, top_k, FF, K, 0, n_exp);
    });
    const double base_dn_us = median_us([&] {
        try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(), GGML_IQ3_S, wd.ptr, d_act_ref, d_ids, d_wts, d_out_ref, M, top_k, E, FF, false, 0, n_exp);
    });

    auto bench_arm = [&](const char* vval, const char* sg_smallm_val, double& gu_us, double& dn_us, double& vdn_us, double& tot_us) {
        setenv("B70_IQUANT_MOE_FAST_V2", vval, 1);
        setenv("B70_IQUANT_MOE_SG_VERIFY", "0", 1);
        setenv("B70_IQUANT_MOE_SG_SMALLM", sg_smallm_val, 1);
        setenv("B70_IQUANT_MOE_SG_SMALLM_GU", "0", 1);
        const auto pp = iquant_moe_small_m::prepare_and_launch_gate_up(
            q, GGML_IQ3_S, false, wg.ptr, wu.ptr, d_x, d_ids, d_act_got, M, top_k, FF, K, 0, n_exp, E, false);
        q.wait_and_throw();
        gu_us = median_us([&] {
            (void)iquant_moe_small_m::prepare_and_launch_gate_up(
                q, GGML_IQ3_S, false, wg.ptr, wu.ptr, d_x, d_ids, d_act_got, M, top_k, FF, K, 0, n_exp, E, false);
        });
        dn_us = median_us([&] {
            iquant_moe_small_m::launch_down_and_reduce(
                q, GGML_IQ3_S, wd.ptr, d_act_got, d_ids, d_wts, d_out_got, M, top_k, E, FF, false, 0, n_exp, pp);
        });
        vdn_us = (M <= 8) ? median_us([&] { verify_dn(pp); }) : 0.0;
        tot_us = median_us([&] {
            iquant_moe_small_m::launch_ffn(q, GGML_IQ3_S, GGML_IQ3_S, false, wg.ptr, wu.ptr, wd.ptr,
                                           d_x, d_ids, d_wts, d_act_got, d_out_got, M, top_k, FF, E, K, false, 0, n_exp);
        });
    };

    double v1_gu = 0, v1_dn = 0, v1_vdn = 0, v1_tot = 0;
    double v2_gu = 0, v2_dn = 0, v2_vdn = 0, v2_tot = 0;
    double sg_gu = 0, sg_dn = 0, sg_vdn = 0, sg_tot = 0;
    bench_arm("0", "0", v1_gu, v1_dn, v1_vdn, v1_tot);
    bench_arm("1", "0", v2_gu, v2_dn, v2_vdn, v2_tot);
    bench_arm("0", "1", sg_gu, sg_dn, sg_vdn, sg_tot);
    unsetenv("B70_IQUANT_MOE_FAST_V2");
    unsetenv("B70_IQUANT_MOE_SG_VERIFY");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM");
    unsetenv("B70_IQUANT_MOE_SG_SMALLM_GU");

    std::printf("[Card5 BENCH IQ3_S] M=%2d FF=%3d (n_exp=%d, pool=%d): ungrp %.1f | tot V1 %.1f -> V2 %.1f (%.3fx) -> SG16 %.1f (%.3fx) | GU V1 %.1f -> V2 %.1f (%.3fx) | DN+red V1 %.1f -> V2 %.1f (%.3fx) -> SG16 %.1f (%.3fx)",
                M, FF, n_exp, pool_e, base_gu_us + base_dn_us,
                v1_tot, v2_tot, v1_tot / v2_tot, sg_tot, v1_tot / sg_tot,
                v1_gu, v2_gu, v1_gu / v2_gu,
                v1_dn, v2_dn, v1_dn / v2_dn, sg_dn, v1_dn / sg_dn);
    if (M <= 8) std::printf(" | V-DN+red V1 %.1f -> V2 %.1f (%.3fx)", v1_vdn, v2_vdn, v1_vdn / v2_vdn);
    std::putchar('\n');
}

} // namespace

int main() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (!selector || std::strcmp(selector, "level_zero:5") != 0) {
        std::fprintf(stderr, "Refusing GPU test without ONEAPI_DEVICE_SELECTOR=level_zero:5\n");
        return 2;
    }
    try {
        DeviceContext dev(sycl::device{sycl::gpu_selector_v}, 5);
        std::mt19937 rng(0x17B70u);

        negative_validation_tests(dev);

        // 1. All 7 I-quant formats (fused & unfused, SwiGLU & GeGLU, add_to_out=false/true) across V2=0 and V2=1
        const uint32_t all7[] = {
            GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ2_S, GGML_IQ2_XS, GGML_IQ2_XXS, GGML_IQ1_M, GGML_IQ1_S
        };
        for (int v2 : {0, 1}) {
            setenv("B70_IQUANT_MOE_FAST_V2", v2 ? "1" : "0", 1);
            for (uint32_t t : all7) {
                verify_case(dev, rng, t, t, /*fused=*/false, /*geglu=*/false, /*add=*/false, 48, 0, 48, 8, 8, 256, 256, 256);
                verify_case(dev, rng, t, t, /*fused=*/true,  /*geglu=*/true,  /*add=*/true,  64, 16, 48, 3, 8, 260, 256, 512);
            }
            verify_case(dev, rng, GGML_IQ3_S, GGML_IQ3_S, false, false, false, 64, 0, 64, 42, 8, 512, 256, 512, 0, false, true);
        }
        std::puts("PASS all 7 I-quant formats 0-ULP (V2=0 & V2=1, fused/unfused, SwiGLU/GeGLU, OOB EP slice)");

        // 2. Mixed Qwen4-GSQ-RCO combinations, pairs=65..72 threshold, top_k={1,2,16}, odd E=259, K=1024, FF=512, launch_ffn
        verify_case(dev, rng, GGML_IQ1_M,   GGML_IQ3_S, false, false, false, 64, 0, 64, 5,  8, 512, 256, 512);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 9,  8, 259, 512, 1024, 0, false, true);  // pairs=72, odd E, FF=512, direct
        verify_case(dev, rng, GGML_IQ3_XXS, GGML_IQ3_S, false, false, true,  64, 0, 64, 16, 8, 512, 256, 512);
        verify_case(dev, rng, GGML_IQ2_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 42, 8, 512, 256, 512, 0, false, true);  // direct launch_ffn
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 64, 8, 256, 256, 512);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 11, 1, 259, 256, 512);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 17, 2, 256, 256, 512);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 10, 16, 256, 256, 512);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 64, 0, 64, 2,  8, 256, 256, 512, /*x_offset=*/2);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, true,  64, 16, 48, 8, 8, 256, 256, 512, 0, /*all_oob=*/true, true);
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 1,  0, 1,  8,  8, 256, 256, 512);  // n_local = 1
        verify_case(dev, rng, GGML_IQ3_S,   GGML_IQ3_S, false, false, false, 256,0, 256,8,  8, 256, 256, 512);  // n_local = 256
        std::puts("PASS mixed formats, M=2..64, pairs=72, odd E, unaligned X, and all-OOB 0-ULP");

        // 3. Keep the benchmark's existing RNG stream independent of the verify matrix.
        std::mt19937 verify_rng(0x17B7095u);
        for (int FF : {256, 512}) {
            setenv("B70_IQUANT_MOE_FAST_V2", "0", 1);
            verify_down_matrix(dev, verify_rng, FF);
            setenv("B70_IQUANT_MOE_FAST_V2", "1", 1);
            verify_down_matrix(dev, verify_rng, FF);
        }

        verify_iq3s_sg16_paths(dev, verify_rng);

        // 4. Card-5 40-rep Qwen4 shape microbenchmarks (V1 vs V2)
        bench_qwen4_shape(dev, rng, 8,  512);
        bench_qwen4_shape(dev, rng, 42, 512);
        bench_qwen4_shape(dev, rng, 8,  256);
        bench_qwen4_shape(dev, rng, 42, 256);
        bench_qwen4_shape(dev, rng, 4,  512);

        std::puts("ALL PASS: Card 5 Qwen4 I-quant small-M grouped MoE, 0-ULP");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
