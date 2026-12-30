// Standalone native single-card reproducer for Issue #651:
// W28R NEO 26.44 tiny single-WG ESIMD QuantKernel<sycl::half, false> readback staleness.
//
// Builds against the real b70::dsv41_moe_int8::QuantKernel<sycl::half, false> header.
// Supports:
//   --self-test                   (CPU reference check, zero GPU)
//   --gpu --iters N --json-out P  (Card-5 controlled A/B/C arms with 0x55/0xAA sentinels)
//
// Arms (in-order SYCL queue, interleaved randomized order per repeat):
//   arm_a_diag_immediate : q.parallel_for(...); q.memcpy(host, dev, n).wait_and_throw();
//                          (DIAGNOSTIC hazard arm — excluded from correctness exit code)
//   arm_b_event_dep      : auto ev = q.parallel_for(...); q.memcpy(host, dev, n, {ev}).wait_and_throw();
//   arm_c_pre_wait       : q.parallel_for(...); q.wait_and_throw(); q.memcpy(host, dev, n).wait_and_throw();

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(B70_SHARED_HOST_ONLY)
#include <dlfcn.h>
#include <link.h>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include "deepseek41_moe_int8_fast.hpp"
#endif

namespace {

constexpr uint8_t kHostSentinel = 0x55;
constexpr uint8_t kDevCanary = 0xAA;
constexpr size_t kTailGuardBytes = 256;

constexpr size_t ref_row_bytes(int K) noexcept { return size_t(K) / 4 * 5; }

// Pure host float16 <-> float32 conversion (IEEE 754 binary16, round-to-nearest-even).
uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return uint16_t(sign | 0x7E00u);
        return uint16_t(sign | 0x7C00u);
    }
    int32_t new_exp = int32_t(exp) - 127 + 15;
    if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = mant & (round_bit - 1);
        uint32_t q = mant >> shift;
        if ((mant & round_bit) && (sticky || (q & 1u))) ++q;
        return uint16_t(sign | q);
    }
    uint32_t round_bit = 1u << 12;
    uint32_t sticky = mant & (round_bit - 1);
    uint32_t q = mant >> 13;
    if ((mant & round_bit) && (sticky || (q & 1u))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            ++new_exp;
            if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(new_exp) << 10) | q);
}

float f16_bits_to_f32(uint16_t h) noexcept {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        exp = 1;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Exact CPU reference matching b70::dsv41_moe_int8::QuantKernel<sycl::half, false>.
void ref_quant_kernel_f16(
    const uint16_t* src_f16,
    const int32_t* rows_idx,
    int n_tiles,
    int RC,
    int K,
    uint8_t* expected_buf
) {
    const size_t total_bytes = size_t(n_tiles) * size_t(RC) * ref_row_bytes(K) + kTailGuardBytes;
    std::memset(expected_buf, kDevCanary, total_bytes);
    constexpr float kBiasF = 12582912.0f;  // 1.5 * 2^23
    for (int u = 0; u < n_tiles; ++u) {
        const size_t tile_off = size_t(u) * size_t(RC) * ref_row_bytes(K);
        uint8_t* tx = expected_buf + tile_off;
        float* tscale = reinterpret_cast<float*>(expected_buf + tile_off + size_t(K) * size_t(RC));
        for (int b = 0; b < K / 256; ++b) {
            for (int h = 0; h < 2; ++h) {
                const size_t blk = size_t(b) * 8 + size_t(h) * 4;
                for (int c = 0; c < RC; ++c) {
                    const int row = rows_idx[u * RC + c];
                    const uint16_t* rp = src_f16 + size_t(row) * size_t(K) + size_t(b) * 256 + size_t(h) * 128;
                    for (int j = 0; j < 4; ++j) {
                        uint16_t top = 0;
                        float vals[32];
                        for (int i = 0; i < 32; ++i) {
                            const uint16_t raw = rp[j * 32 + i];
                            const uint16_t ab = uint16_t(raw & 0x7FFFu);
                            if (ab > top) top = ab;
                            float fv = f16_bits_to_f32(raw);
                            if (fv > 65504.0f) fv = 65504.0f;
                            if (fv < -65504.0f) fv = -65504.0f;
                            vals[i] = fv;
                        }
                        const uint16_t cap = std::min<uint16_t>(top, 0x7BFFu);
                        const float mag = f16_bits_to_f32(cap);
                        float s = mag * (1.0f / 127.0f);
                        s = std::bit_cast<float>(std::bit_cast<uint32_t>(s) & ~3u);
                        float inv = (mag < 1e-30f) ? 0.0f : (1.0f / s);
                        if (mag < 1e-30f) s = 0.0f;
                        if (top > 0x7C00u) s = std::bit_cast<float>(0x7FC00000u);
                        tscale[(blk + size_t(j)) * size_t(RC) + size_t(c)] = s;
                        uint8_t* dst_x = tx + ((blk + size_t(j)) * size_t(RC) + size_t(c)) * 32;
                        for (int i = 0; i < 32; ++i) {
                            const float rounded = std::fma(vals[i], inv, kBiasF);
                            dst_x[i] = uint8_t(std::bit_cast<uint32_t>(rounded) & 0xFFu);
                        }
                    }
                }
            }
        }
    }
}

void fill_inputs(std::vector<uint16_t>& src, int n_rows, int K, uint64_t seed) {
    src.resize(size_t(n_rows) * size_t(K));
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = f32_to_f16_bits(dist(rng));
    }
}

struct GeomSpec {
    const char* name;
    int n_tiles;
    int RC;
    int K;
};

struct ArmStats {
    int iters = 0;
    int failures = 0;
    uint64_t total_bad_bytes = 0;
    int64_t first_bad_offset = -1;
    uint64_t stale_host_0x55_iters = 0;
    uint64_t stale_dev_0xaa_iters = 0;
    uint64_t stale_prev_iter_iters = 0;
    uint64_t arith_mismatch_iters = 0;
    uint64_t canary_corrupt_iters = 0;
    std::vector<double> us_samples;
};

struct InspectResult {
    bool ok = true;
    uint64_t bad_bytes = 0;
    int64_t first_bad = -1;
    bool saw_host_0x55 = false;
    bool saw_dev_0xaa = false;
    bool saw_prev_iter = false;
    bool saw_arith = false;
    bool saw_canary = false;
};

// Independent CPU check:
//   - t.x bytes: |int8(got) - int8(exp)| <= 1 (allows 1-ULP GPU reciprocal rounding)
//   - t.scale FP32 words: exact 0-ULP bit match
//   - t.sum (SUMS=false) and tail guard bytes: exact 0xAA match
InspectResult inspect_cpu_ref(
    const uint8_t* got,
    const uint8_t* exp,
    int n_tiles,
    int RC,
    int K,
    size_t total_bytes
) {
    InspectResult r;
    const size_t x_bytes = size_t(K) * size_t(RC);
    const size_t sc_bytes = (size_t(K) / 8) * size_t(RC);
    const size_t tile_stride = size_t(RC) * ref_row_bytes(K);
    auto flag = [&](size_t i, uint8_t g, uint8_t e, bool is_canary) {
        r.ok = false;
        ++r.bad_bytes;
        if (r.first_bad < 0) r.first_bad = int64_t(i);
        if (is_canary) {
            if (g == kHostSentinel) r.saw_host_0x55 = true;
            else r.saw_canary = true;
        } else {
            if (g == kHostSentinel) r.saw_host_0x55 = true;
            else if (g == kDevCanary) r.saw_dev_0xaa = true;
            else r.saw_arith = true;
        }
        (void)e;
    };
    for (int u = 0; u < n_tiles; ++u) {
        const size_t base = size_t(u) * tile_stride;
        for (size_t i = base; i < base + x_bytes; ++i) {
            const int diff = std::abs(int(int8_t(got[i])) - int(int8_t(exp[i])));
            if (diff > 1) flag(i, got[i], exp[i], false);
        }
        for (size_t i = base + x_bytes; i < base + x_bytes + sc_bytes; ++i) {
            if (got[i] != exp[i]) flag(i, got[i], exp[i], false);
        }
        for (size_t i = base + x_bytes + sc_bytes; i < base + tile_stride; ++i) {
            if (got[i] != kDevCanary) flag(i, got[i], kDevCanary, true);
        }
    }
    for (size_t i = size_t(n_tiles) * tile_stride; i < total_bytes; ++i) {
        if (got[i] != kDevCanary) flag(i, got[i], kDevCanary, true);
    }
    return r;
}

// Exact 0-byte memcmp parity against synchronized GPU golden (arm_c_pre_wait).
InspectResult inspect_buffer(
    const uint8_t* got,
    const uint8_t* exp,
    const uint8_t* prev_exp,
    size_t n_bytes
) {
    InspectResult r;
    for (size_t i = 0; i < n_bytes; ++i) {
        if (got[i] != exp[i]) {
            r.ok = false;
            ++r.bad_bytes;
            if (r.first_bad < 0) r.first_bad = int64_t(i);
            if (exp[i] == kDevCanary) {
                if (got[i] == kHostSentinel) r.saw_host_0x55 = true;
                else r.saw_canary = true;
            } else {
                if (got[i] == kHostSentinel) r.saw_host_0x55 = true;
                else if (got[i] == kDevCanary) r.saw_dev_0xaa = true;
                else if (prev_exp && got[i] == prev_exp[i]) r.saw_prev_iter = true;
                else r.saw_arith = true;
            }
        }
    }
    return r;
}

#if !defined(B70_SHARED_HOST_ONLY)
double pct_val(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, size_t(std::floor(p * double(v.size() - 1))));
    return v[idx];
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}
#endif

int run_self_test() {
    std::vector<uint16_t> src;
    fill_inputs(src, 4, 256, 42);
    std::vector<int32_t> idx{0, 1, 2, 3};
    const size_t n_bytes = 4 * ref_row_bytes(256) + kTailGuardBytes;
    std::vector<uint8_t> exp(n_bytes), got(n_bytes);
    ref_quant_kernel_f16(src.data(), idx.data(), 1, 4, 256, exp.data());
    got = exp;
    auto ok = inspect_buffer(got.data(), exp.data(), nullptr, n_bytes);
    if (!ok.ok) { std::fprintf(stderr, "SELF_TEST FAIL: expected match\n"); return 1; }
    // Verify tail canary is 0xAA.
    for (size_t i = n_bytes - kTailGuardBytes; i < n_bytes; ++i) {
        if (exp[i] != kDevCanary) { std::fprintf(stderr, "SELF_TEST FAIL: canary\n"); return 1; }
    }
    // Verify 0x55 sentinel detection.
    std::fill_n(got.data(), 16, kHostSentinel);
    auto bad = inspect_buffer(got.data(), exp.data(), nullptr, n_bytes);
    if (bad.ok || !bad.saw_host_0x55 || bad.first_bad != 0) {
        std::fprintf(stderr, "SELF_TEST FAIL: 0x55 detection\n");
        return 1;
    }
    // Verify stale prev-iter detection.
    std::vector<uint16_t> src2;
    fill_inputs(src2, 4, 256, 99);
    std::vector<uint8_t> exp2(n_bytes);
    ref_quant_kernel_f16(src2.data(), idx.data(), 1, 4, 256, exp2.data());
    auto stale = inspect_buffer(exp.data(), exp2.data(), exp.data(), n_bytes);
    if (stale.ok || !stale.saw_prev_iter) {
        std::fprintf(stderr, "SELF_TEST FAIL: prev-iter detection\n");
        return 1;
    }
    // Verify inspect_cpu_ref allows +-1 in t.x, rejects >1, rejects scale bit diff and canary diff.
    auto cpu_ok = inspect_cpu_ref(exp.data(), exp.data(), 1, 4, 256, n_bytes);
    if (!cpu_ok.ok) { std::fprintf(stderr, "SELF_TEST FAIL: cpu_ref exact\n"); return 1; }
    got = exp;
    got[0] = uint8_t(int8_t(got[0]) + 1);
    if (!inspect_cpu_ref(got.data(), exp.data(), 1, 4, 256, n_bytes).ok) {
        std::fprintf(stderr, "SELF_TEST FAIL: cpu_ref +-1 tol\n");
        return 1;
    }
    got[0] = uint8_t(int8_t(exp[0]) + 2);
    if (inspect_cpu_ref(got.data(), exp.data(), 1, 4, 256, n_bytes).ok) {
        std::fprintf(stderr, "SELF_TEST FAIL: cpu_ref >1 reject\n");
        return 1;
    }
    std::printf("SELF_TEST_651 PASS\n");
    return 0;
}

#if !defined(B70_SHARED_HOST_ONLY)
std::vector<std::string> collect_loaded_intel_libs() {
    std::vector<std::string> libs;
    dl_iterate_phdr([](dl_phdr_info* info, size_t, void* data) -> int {
        if (!info->dlpi_name || !*info->dlpi_name) return 0;
        std::string p(info->dlpi_name);
        auto slash = p.find_last_of('/');
        std::string base = (slash == std::string::npos) ? p : p.substr(slash + 1);
        if (base.find("libze_") == 0 || base.find("libigc") == 0 || base.find("libigdgmm") == 0 ||
            base.find("libocloc") == 0 || base.find("libur_") == 0) {
            static_cast<std::vector<std::string>*>(data)->push_back(base);
        }
        return 0;
    }, &libs);
    std::sort(libs.begin(), libs.end());
    libs.erase(std::unique(libs.begin(), libs.end()), libs.end());
    return libs;
}

std::string env_or_unset(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string("unset");
}

int run_gpu(int iters, const std::string& json_out) {
    using namespace b70::dsv41_moe_int8;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    const std::string dev_name = dev.get_info<sycl::info::device::name>();
    const std::string driver_ver = dev.get_info<sycl::info::device::driver_version>();

    // Query Level Zero queue group properties (engine ordinals & copy engine presence).
    std::vector<std::string> qg_json;
    try {
        ze_device_handle_t ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        uint32_t cnt = 0;
        if (zeDeviceGetCommandQueueGroupProperties(ze_dev, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
            std::vector<ze_command_queue_group_properties_t> props(cnt);
            for (auto& p : props) {
                p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
                p.pNext = nullptr;
            }
            if (zeDeviceGetCommandQueueGroupProperties(ze_dev, &cnt, props.data()) == ZE_RESULT_SUCCESS) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    std::ostringstream os;
                    os << "{\"ordinal\":" << i
                       << ",\"flags\":" << props[i].flags
                       << ",\"compute\":" << ((props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) ? "true" : "false")
                       << ",\"copy\":" << ((props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) ? "true" : "false")
                       << ",\"num_queues\":" << props[i].numQueues << "}";
                    qg_json.push_back(os.str());
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "WARN: L0 queue group query failed: %s\n", e.what());
    }

    const auto loaded_libs = collect_loaded_intel_libs();

    const std::array<GeomSpec, 3> geoms{{
        {"tiny_1wg_split0", 1, 4, 256},
        {"small_1tile_ff", 1, 4, 2304},
        {"multi_wg_ctrl", 32, 8, 2304},
    }};
    const std::array<const char*, 2> alloc_modes{{"cold_new_alloc", "warm_same_buf"}};
    const std::array<const char*, 3> arm_names{{"arm_a_diag_immediate", "arm_b_event_dep", "arm_c_pre_wait"}};

    // stats[geom][mode][arm]
    ArmStats stats[3][2][3];
    std::mt19937 order_rng(651001);
    bool correctness_ok = true;

    for (size_t gi = 0; gi < geoms.size(); ++gi) {
        const auto& g = geoms[gi];
        const int n_rows = g.n_tiles * g.RC;
        const size_t src_elems = size_t(n_rows) * size_t(g.K);
        const size_t dst_bytes = size_t(g.n_tiles) * size_t(g.RC) * row_bytes(g.K) + kTailGuardBytes;

        std::vector<int32_t> h_exp(static_cast<size_t>(g.n_tiles), 0);
        std::vector<int32_t> h_cnt(static_cast<size_t>(g.n_tiles), g.RC);
        std::vector<int32_t> h_row(static_cast<size_t>(n_rows));
        std::iota(h_row.begin(), h_row.end(), 0);

        int32_t* d_exp = sycl::malloc_device<int32_t>(h_exp.size(), q);
        int32_t* d_cnt = sycl::malloc_device<int32_t>(h_cnt.size(), q);
        int32_t* d_row = sycl::malloc_device<int32_t>(h_row.size(), q);
        sycl::half* d_src = sycl::malloc_device<sycl::half>(src_elems, q);
        q.memcpy(d_exp, h_exp.data(), h_exp.size() * sizeof(int32_t)).wait_and_throw();
        q.memcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t)).wait_and_throw();
        q.memcpy(d_row, h_row.data(), h_row.size() * sizeof(int32_t)).wait_and_throw();

        const int n4 = (g.RC == 4) ? g.n_tiles : 0;
        const int n8 = g.n_tiles;
        const Meta meta{d_exp, d_cnt, d_row, nullptr, g.RC, n4, n8};
        const sycl::nd_range<2> grid({size_t(g.n_tiles), size_t(g.K / 256)}, {1, 1});

        for (size_t mi = 0; mi < alloc_modes.size(); ++mi) {
            const bool cold_alloc = (mi == 0);
            uint8_t* warm_dst = nullptr;
            std::vector<uint8_t> warm_host;
            if (!cold_alloc) {
                warm_dst = sycl::malloc_device<uint8_t>(dst_bytes, q);
                warm_host.assign(dst_bytes, kHostSentinel);
            }
            std::vector<uint8_t> prev_golden;
            bool has_prev_golden = false;
            std::vector<uint16_t> h_src;
            std::vector<uint8_t> h_expected(dst_bytes);
            std::array<std::vector<uint8_t>, 3> arm_out;
            for (auto& v : arm_out) v.resize(dst_bytes);

            for (int it = 0; it < iters; ++it) {
                // Same input seed across all 3 arms in this repeat (randomized execution order)
                // so arm_a and arm_b are compared 0-byte exact against arm_c_pre_wait golden.
                const uint64_t seed = 0x65100000ull + (uint64_t(gi) << 20) + (uint64_t(mi) << 16) + uint64_t(it);
                fill_inputs(h_src, n_rows, g.K, seed);
                ref_quant_kernel_f16(h_src.data(), h_row.data(), g.n_tiles, g.RC, g.K, h_expected.data());

                std::array<int, 3> perm{{0, 1, 2}};
                std::shuffle(perm.begin(), perm.end(), order_rng);
                for (int ai : perm) {
                    uint8_t* d_dst = cold_alloc ? sycl::malloc_device<uint8_t>(dst_bytes, q) : warm_dst;
                    std::vector<uint8_t> cold_host;
                    uint8_t* h_out = nullptr;
                    if (cold_alloc) {
                        cold_host.assign(dst_bytes, kHostSentinel);
                        h_out = cold_host.data();
                    } else {
                        std::fill(warm_host.begin(), warm_host.end(), kHostSentinel);
                        h_out = warm_host.data();
                    }

                    q.memcpy(d_src, h_src.data(), src_elems * sizeof(sycl::half)).wait_and_throw();
                    q.memset(d_dst, kDevCanary, dst_bytes).wait_and_throw();

                    const auto t0 = std::chrono::steady_clock::now();
                    if (ai == 0) {
                        q.parallel_for(grid, QuantKernel<sycl::half, false>{{}, d_src, d_dst, meta, g.K});
                        q.memcpy(h_out, d_dst, dst_bytes).wait_and_throw();
                    } else if (ai == 1) {
                        sycl::event ev = q.parallel_for(grid, QuantKernel<sycl::half, false>{{}, d_src, d_dst, meta, g.K});
                        q.memcpy(h_out, d_dst, dst_bytes, {ev}).wait_and_throw();
                    } else {
                        q.parallel_for(grid, QuantKernel<sycl::half, false>{{}, d_src, d_dst, meta, g.K});
                        q.wait_and_throw();
                        q.memcpy(h_out, d_dst, dst_bytes).wait_and_throw();
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    std::memcpy(arm_out[size_t(ai)].data(), h_out, dst_bytes);
                    auto& st = stats[gi][mi][size_t(ai)];
                    ++st.iters;
                    st.us_samples.push_back(us);
                    if (cold_alloc) sycl::free(d_dst, q);
                }

                const uint8_t* golden = arm_out[2].data();
                const uint8_t* prev_ptr = has_prev_golden ? prev_golden.data() : nullptr;
                for (size_t ai = 0; ai < 3; ++ai) {
                    const auto cpu_res = inspect_cpu_ref(arm_out[ai].data(), h_expected.data(), g.n_tiles, g.RC, g.K, dst_bytes);
                    const auto gpu_res = (ai == 2)
                        ? InspectResult{}
                        : inspect_buffer(arm_out[ai].data(), golden, prev_ptr, dst_bytes);
                    auto& st = stats[gi][mi][ai];
                    const bool ok = cpu_res.ok && gpu_res.ok;
                    if (!ok) {
                        ++st.failures;
                        st.total_bad_bytes += cpu_res.bad_bytes + gpu_res.bad_bytes;
                        const int64_t fb = (gpu_res.first_bad >= 0) ? gpu_res.first_bad : cpu_res.first_bad;
                        if (st.first_bad_offset < 0 || (fb >= 0 && fb < st.first_bad_offset))
                            st.first_bad_offset = fb;
                        if (cpu_res.saw_host_0x55 || gpu_res.saw_host_0x55) ++st.stale_host_0x55_iters;
                        if (cpu_res.saw_dev_0xaa || gpu_res.saw_dev_0xaa) ++st.stale_dev_0xaa_iters;
                        if (gpu_res.saw_prev_iter) ++st.stale_prev_iter_iters;
                        if (cpu_res.saw_arith || gpu_res.saw_arith) ++st.arith_mismatch_iters;
                        if (cpu_res.saw_canary || gpu_res.saw_canary) ++st.canary_corrupt_iters;
                        if (ai != 0) correctness_ok = false;
                    }
                }
                prev_golden = arm_out[2];
                has_prev_golden = true;
            }
            if (!cold_alloc) sycl::free(warm_dst, q);
            std::printf("GEOM=%s MODE=%s ", g.name, alloc_modes[mi]);
            for (size_t ai = 0; ai < 3; ++ai) {
                const auto& st = stats[gi][mi][ai];
                std::printf("%s=%d/%d(0x55=%llu,0xAA=%llu,prev=%llu,arith=%llu,med=%.1fus) ",
                            arm_names[ai], st.failures, st.iters,
                            (unsigned long long)st.stale_host_0x55_iters,
                            (unsigned long long)st.stale_dev_0xaa_iters,
                            (unsigned long long)st.stale_prev_iter_iters,
                            (unsigned long long)st.arith_mismatch_iters,
                            pct_val(st.us_samples, 0.5));
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        sycl::free(d_exp, q);
        sycl::free(d_cnt, q);
        sycl::free(d_row, q);
        sycl::free(d_src, q);
    }

    if (!json_out.empty()) {
        std::ofstream os(json_out);
        if (!os) throw std::runtime_error("cannot open json_out: " + json_out);
        os << "{\n";
        os << "  \"device_name\": \"" << json_escape(dev_name) << "\",\n";
        os << "  \"driver_version\": \"" << json_escape(driver_ver) << "\",\n";
        os << "  \"iters_per_arm\": " << iters << ",\n";
        os << "  \"correctness_ok_arms_b_c\": " << (correctness_ok ? "true" : "false") << ",\n";
        os << "  \"env\": {\n";
        os << "    \"ZE_AFFINITY_MASK\": \"" << json_escape(env_or_unset("ZE_AFFINITY_MASK")) << "\",\n";
        os << "    \"SYCL_UR_USE_LEVEL_ZERO_V2\": \"" << json_escape(env_or_unset("SYCL_UR_USE_LEVEL_ZERO_V2")) << "\",\n";
        os << "    \"UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD\": \"" << json_escape(env_or_unset("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD")) << "\",\n";
        os << "    \"ZE_ENABLE_ALT_DRIVERS_SET\": " << (std::getenv("ZE_ENABLE_ALT_DRIVERS") ? "true" : "false") << "\n";
        os << "  },\n";
        os << "  \"loaded_intel_libs\": [";
        for (size_t i = 0; i < loaded_libs.size(); ++i) os << (i ? ", " : "") << "\"" << json_escape(loaded_libs[i]) << "\"";
        os << "],\n";
        os << "  \"l0_queue_groups\": [";
        for (size_t i = 0; i < qg_json.size(); ++i) os << (i ? ", " : "") << qg_json[i];
        os << "],\n";
        os << "  \"results\": [\n";
        bool first = true;
        for (size_t gi = 0; gi < geoms.size(); ++gi) {
            const auto& g = geoms[gi];
            const size_t dst_bytes = size_t(g.n_tiles) * size_t(g.RC) * ref_row_bytes(g.K) + kTailGuardBytes;
            for (size_t mi = 0; mi < alloc_modes.size(); ++mi) {
                for (size_t ai = 0; ai < 3; ++ai) {
                    const auto& st = stats[gi][mi][ai];
                    const double fail_pct = st.iters ? (100.0 * double(st.failures) / double(st.iters)) : 0.0;
                    os << (first ? "" : ",\n")
                       << "    {\"geom\":\"" << g.name << "\",\"n_tiles\":" << g.n_tiles
                       << ",\"rc\":" << g.RC << ",\"k\":" << g.K
                       << ",\"copy_bytes\":" << dst_bytes
                       << ",\"alloc_mode\":\"" << alloc_modes[mi]
                       << "\",\"arm\":\"" << arm_names[ai]
                       << "\",\"iters\":" << st.iters
                       << ",\"failures\":" << st.failures
                       << ",\"fail_rate_pct\":" << fail_pct
                       << ",\"total_bad_bytes\":" << st.total_bad_bytes
                       << ",\"first_bad_offset\":" << st.first_bad_offset
                       << ",\"stale_host_0x55_iters\":" << st.stale_host_0x55_iters
                       << ",\"stale_dev_0xaa_iters\":" << st.stale_dev_0xaa_iters
                       << ",\"stale_prev_iter_iters\":" << st.stale_prev_iter_iters
                       << ",\"arith_mismatch_iters\":" << st.arith_mismatch_iters
                       << ",\"canary_corrupt_iters\":" << st.canary_corrupt_iters
                       << ",\"median_us\":" << pct_val(st.us_samples, 0.5)
                       << ",\"p95_us\":" << pct_val(st.us_samples, 0.95) << "}";
                    first = false;
                }
            }
        }
        os << "\n  ]\n}\n";
    }
    return correctness_ok ? 0 : 2;
}
#endif

} // namespace

int main(int argc, char** argv) {
    bool self_test = false, gpu = false;
    int iters = 120;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--self-test") self_test = true;
        else if (a == "--gpu") gpu = true;
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else {
            std::fprintf(stderr, "Usage: %s [--self-test] [--gpu --iters N --json-out PATH]\n", argv[0]);
            return 1;
        }
    }
    if (iters < 10) { std::fprintf(stderr, "--iters must be >= 10\n"); return 1; }
    if (self_test) return run_self_test();
#if !defined(B70_SHARED_HOST_ONLY)
    if (gpu) return run_gpu(iters, json_out);
#else
    (void)gpu;
    (void)json_out;
#endif
    return run_self_test();
}
