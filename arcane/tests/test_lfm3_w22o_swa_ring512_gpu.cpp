// Wave-22O / Issue #212: LFM3 512-row SWA KV ring host and Card-5 gate.
#include "lfm3_swa_kv_ring.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

using Schedule = std::vector<int>;
const std::array<Schedule, 6> kSchedules{{
    {1}, {256}, {255, 1}, {17, 239, 256, 3, 251}, {128, 127, 1, 256}, {31, 225, 64, 192, 7, 249}
}};

void host_checks() {
    using namespace b70;
    require(kLfm3SwaKvRingRows == 512 && kLfm3SwaKvRingMask == 511, "ring constants");
    for (uint32_t p : {0u, 1u, 255u, 256u, 510u, 511u, 512u, 513u, 8191u, 8192u, 32767u, 262143u})
        require(lfm3_swa_kv_ring_row(p) == (p & 511u), "physical mask");
    auto eligible = [&](bool enabled = true, bool wide = false, bool swa = true, bool ordered = true,
                        int M = 256, int max_chunk = 256, int W = 256, int ctx = 8192) {
        return lfm3_swa_kv_ring_eligible(enabled, wide, swa, ordered, M, max_chunk, W, ctx);
    };
    require(eligible(), "nominal eligibility");
    for (int m : {1, 2, 255, 256}) require(eligible(true, false, true, true, m), "M boundary admission");
    require(!eligible(true, false, true, true, 0), "M=0 rejected");
    require(!eligible(true, false, true, true, 257), "M>256 rejected");
    require(!eligible(true, false, true, true, 256, 255), "M>chunk cap rejected");
    require(!eligible(false), "disabled rejected");
    require(!eligible(true, true), "wide rejected");
    require(!eligible(true, false, false), "global attention rejected");
    require(!eligible(true, false, true, false), "out-of-order rejected");
    require(!eligible(true, false, true, true, 256, 256, 0), "W=0 rejected");
    require(!eligible(true, false, true, true, 256, 256, 257), "W>256 rejected");
    require(!eligible(true, false, true, true, 256, 256, 256, 512), "small context stays linear");
    require(eligible(true, false, true, true, 256, 256, 256, 513), "large context admitted");

    const char* key = "B70_LFM3_SWA_KV_RING";
    struct EnvCase { const char* value; bool enabled; };
    for (const auto& c : {EnvCase{nullptr, true}, EnvCase{"", true}, EnvCase{"1", true},
                          EnvCase{"0", false}, EnvCase{"off", false}, EnvCase{"OFF", false},
                          EnvCase{"false", false}, EnvCase{"yes", true}}) {
        if (c.value) ::setenv(key, c.value, 1); else ::unsetenv(key);
        require(lfm3_swa_kv_ring_env_enabled() == c.enabled, "env toggle");
    }
    ::unsetenv(key);
    require(lfm3_swa_kv_ring_saved_bytes(8192, 5, 512, false) == 78643200u, "FP16 8K savings");
    require(lfm3_swa_kv_ring_saved_bytes(32768, 5, 512, false) == 330301440u, "FP16 32K savings");
    require(lfm3_swa_kv_ring_saved_bytes(8192, 5, 512, true) == 41779200u, "Q8 8K savings");
    require(lfm3_swa_kv_ring_saved_bytes(32768, 5, 512, true) == 175472640u, "Q8 32K savings");
    require(lfm3_swa_kv_ring_saved_bytes(512, 5, 512, false) == 0, "small context savings");
    std::printf("SAVINGS ctx=8192 fp16_bytes=%zu q8_bytes=%zu ctx=32768 fp16_bytes=%zu q8_bytes=%zu\n",
                lfm3_swa_kv_ring_saved_bytes(8192, 5, 512, false),
                lfm3_swa_kv_ring_saved_bytes(8192, 5, 512, true),
                lfm3_swa_kv_ring_saved_bytes(32768, 5, 512, false),
                lfm3_swa_kv_ring_saved_bytes(32768, 5, 512, true));

    // Exhaust every write and every live SWA read in all six schedules. A row is valid only when it
    // still names the newest logical writer; active windows must also remain bijective.
    uint64_t write_probes = 0, read_probes = 0;
    for (size_t si = 0; si < kSchedules.size(); ++si) {
        std::array<int, 512> latest{};
        latest.fill(-1);
        uint32_t pos = 0;
        size_t step = 0;
        while (pos < 262144u) {
            const int M = std::min(kSchedules[si][step++ % kSchedules[si].size()], int(262144u - pos));
            for (int m = 0; m < M; ++m) {
                const uint32_t logical = pos + uint32_t(m);
                const uint32_t phys = lfm3_swa_kv_ring_row(logical);
                if (latest[phys] >= 0) {
                    const uint32_t old = uint32_t(latest[phys]);
                    require(old + 512u == logical, "ring alias distance");
                    require(logical - old >= 256u, "live row overwritten early");
                }
                latest[phys] = int(logical);
                ++write_probes;
            }
            for (int m = 0; m < M; ++m) {
                const uint32_t logical = pos + uint32_t(m);
                const uint32_t start = logical >= 255u ? logical - 255u : 0u;
                for (uint32_t t = start; t <= logical; ++t) {
                    const uint32_t phys = lfm3_swa_kv_ring_row(t);
                    require(latest[phys] == int(t), "wrong physical row in live window");
                    ++read_probes;
                }
                // Full 512-bit uniqueness, independent of the scalar probes above.
                std::array<uint64_t, 8> unique{};
                for (uint32_t t = start; t <= logical; ++t) {
                    const uint32_t phys = lfm3_swa_kv_ring_row(t);
                    uint64_t& word = unique[phys >> 6];
                    const uint64_t bit = uint64_t(1) << (phys & 63u);
                    require((word & bit) == 0, "duplicate live physical row");
                    word |= bit;
                }
            }
            pos += uint32_t(M);
        }
    }
    require(write_probes == 6u * 262144u, "exhaustive write coverage");
    require(read_probes > 400000000u, "exhaustive live-read coverage");

    // Negative controls model a whole chunk written before any attention. Both caps destroy the first
    // required row at the 511/512 chunk boundaries even though a 256-row cap can hold one decode window.
    for (uint32_t cap : {256u, 510u}) {
        for (uint32_t last : {511u, 512u}) {
            const uint32_t pos0 = last - 255u;
            std::array<int, 512> physical{};
            physical.fill(-1);
            for (uint32_t p = pos0; p <= last; ++p) physical[lfm3_swa_kv_ring_row_cap(p, cap)] = int(p);
            const uint32_t needed = pos0 + 1u - 256u;
            require(physical[lfm3_swa_kv_ring_row_cap(needed, cap)] != int(needed), "bad cap corrupts boundary read");
            require(lfm3_swa_kv_ring_row_cap(needed + cap, cap) == lfm3_swa_kv_ring_row_cap(needed, cap),
                    "negative-control alias identity");
        }
    }
    std::printf("CPU W22O_SWA_RING512 checks=%zu failures=0 schedules=6 logical_positions=%u "
                "write_probes=%llu read_probes=%llu negative_caps=256,510 env_default=1\n",
                checks, 262144u, (unsigned long long)write_probes, (unsigned long long)read_probes);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr int kGuard = 64;
constexpr int kHeads = 8;
constexpr int kKvHeads = 4;
constexpr int kHd = 128;
constexpr int kKvDim = kKvHeads * kHd;
constexpr int kWindow = 256;
constexpr float kScale = 0.08838834764831845f;

template <class T>
struct Shared {
    Shared(sycl::queue& q_, size_t n, bool guarded = false) : q(q_), count(n + (guarded ? 2 * kGuard : 0)) {
        base = sycl::malloc_shared<T>(count, q);
        if (!base) throw std::bad_alloc();
        ptr = base + (guarded ? kGuard : 0);
        std::memset(base, 0xa5, count * sizeof(T));
    }
    ~Shared() { sycl::free(base, q); }
    Shared(const Shared&) = delete;
    Shared& operator=(const Shared&) = delete;
    void guards() const {
        const auto* bytes = reinterpret_cast<const uint8_t*>(base);
        for (size_t i = 0; i < size_t(kGuard) * sizeof(T); ++i) require(bytes[i] == 0xa5, "leading sentinel");
        for (size_t i = (count * sizeof(T)) - size_t(kGuard) * sizeof(T); i < count * sizeof(T); ++i)
            require(bytes[i] == 0xa5, "trailing sentinel");
    }
    sycl::queue& q;
    size_t count;
    T* base;
    T* ptr;
};

float input_value(uint32_t pos, int m, int c, bool value) {
    const uint32_t x = pos * 2654435761u + uint32_t(c) * 2246822519u + (value ? 3266489917u : 0u);
    const int centered = int((x >> 8) & 1023u) - 512;
    return float(centered) * 0.001953125f + float(m) * 0.0001220703125f;
}

void launch_attention(sycl::queue& q, bool q8, bool ring, const float* Q,
                      sycl::half* kf, sycl::half* vf, int8_t* kq, sycl::half* ks,
                      int8_t* vq, sycl::half* vs, float* out, int M, int pos0) {
    if (!q8 && !ring)
        b70::launch_lfm3_swa_ring512_gqa_attn<false, false>(q, Q, kf, vf, nullptr, nullptr, nullptr, nullptr,
                                                            out, M, pos0, kHeads, kKvHeads, kHd, kScale, kWindow);
    else if (!q8)
        b70::launch_lfm3_swa_ring512_gqa_attn<false, true>(q, Q, kf, vf, nullptr, nullptr, nullptr, nullptr,
                                                           out, M, pos0, kHeads, kKvHeads, kHd, kScale, kWindow);
    else if (!ring)
        b70::launch_lfm3_swa_ring512_gqa_attn<true, false>(q, Q, nullptr, nullptr, kq, ks, vq, vs,
                                                           out, M, pos0, kHeads, kKvHeads, kHd, kScale, kWindow);
    else
        b70::launch_lfm3_swa_ring512_gqa_attn<true, true>(q, Q, nullptr, nullptr, kq, ks, vq, vs,
                                                          out, M, pos0, kHeads, kKvHeads, kHd, kScale, kWindow);
}

void graph_ring_attention(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, bool q8, const float* Q,
                          const float* K, const float* V,
                          sycl::half* kf, sycl::half* vf, int8_t* kq, sycl::half* ks,
                          int8_t* vq, sycl::half* vs,
                          sycl::half* skf, sycl::half* svf, int8_t* skq, sycl::half* sks,
                          int8_t* svq, sycl::half* svs, float* out, int M, int pos0) {
    const bool optimized = M >= 32;
    if (!optimized) {
        if (!q8)
            b70::launch_lfm3_swa_ring512_kv_write_f16(q, K, V, kf, vf, M, pos0, kKvHeads, kHd);
        else
            b70::launch_lfm3_swa_ring512_kv_write_q8(q, K, V, kq, ks, vq, vs, M, pos0, kKvHeads, kHd);
        const bool split = !q8
            ? b70::launch_lfm3_swa_ring512_gqa_splitk_128<false>(q, splitk_ws, Q, kf, vf, nullptr, nullptr, nullptr, nullptr,
                                                                 out, M, pos0, kHeads, kKvHeads, kScale, kWindow)
            : b70::launch_lfm3_swa_ring512_gqa_splitk_128<true>(q, splitk_ws, Q, nullptr, nullptr, kq, ks, vq, vs,
                                                                out, M, pos0, kHeads, kKvHeads, kScale, kWindow);
        if (!split) launch_attention(q, q8, true, Q, kf, vf, kq, ks, vq, vs, out, M, pos0);
        return;
    }
    const int staged_pos = pos0 >= kWindow ? kWindow - 1 : pos0;
    if (!q8) {
        b70::launch_lfm3_swa_ring512_prefill_f16(q, K, V, kf, vf, skf, svf, M, pos0, kWindow, kKvHeads, kHd);
        b70::launch_gqa_attn_impl<false>(q, Q, skf, svf, nullptr, nullptr, nullptr, nullptr,
                                         out, M, staged_pos, kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
    } else {
        b70::launch_lfm3_swa_ring512_prefill_q8(q, K, V, kq, ks, vq, vs, skq, sks, svq, svs,
                                                M, pos0, kWindow, kKvHeads, kHd);
        b70::launch_gqa_attn_impl<true>(q, Q, nullptr, nullptr, skq, sks, svq, svs,
                                        out, M, staged_pos, kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
    }
}

void parity_case(sycl::queue& q, int total, const Schedule& schedule, bool q8, int repeats, int case_id) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, kWindow, kHeads, kHd, kWindow));
    const int linear_rows = total;
    Shared<sycl::half> lkf(q, size_t(linear_rows) * kKvDim), lvf(q, size_t(linear_rows) * kKvDim);
    Shared<sycl::half> rkf(q, size_t(512) * kKvDim, true), rvf(q, size_t(512) * kKvDim, true);
    Shared<int8_t> lk(q, size_t(linear_rows) * kKvDim), lv(q, size_t(linear_rows) * kKvDim);
    Shared<int8_t> rk(q, size_t(512) * kKvDim, true), rv(q, size_t(512) * kKvDim, true);
    Shared<sycl::half> lks(q, size_t(linear_rows) * (kKvDim / 32)), lvs(q, size_t(linear_rows) * (kKvDim / 32));
    Shared<sycl::half> rks(q, size_t(512) * (kKvDim / 32), true), rvs(q, size_t(512) * (kKvDim / 32), true);
    Shared<sycl::half> skf(q, size_t(511) * kKvDim), svf(q, size_t(511) * kKvDim);
    Shared<int8_t> skq(q, size_t(511) * kKvDim), svq(q, size_t(511) * kKvDim);
    Shared<sycl::half> sks(q, size_t(511) * (kKvDim / 32)), svs(q, size_t(511) * (kKvDim / 32));
    Shared<float> K(q, size_t(256) * kKvDim), V(q, size_t(256) * kKvDim);
    Shared<float> Q(q, size_t(256) * kHeads * kHd), out_l(q, Q.count), out_r(q, Q.count);
    uint64_t output_values = 0, kv_values = 0;
    for (int reset = 0; reset < repeats; ++reset) {
        std::memset(rkf.base, 0xa5, rkf.count * sizeof(sycl::half));
        std::memset(rvf.base, 0xa5, rvf.count * sizeof(sycl::half));
        std::memset(rk.base, 0xa5, rk.count * sizeof(int8_t));
        std::memset(rv.base, 0xa5, rv.count * sizeof(int8_t));
        std::memset(rks.base, 0xa5, rks.count * sizeof(sycl::half));
        std::memset(rvs.base, 0xa5, rvs.count * sizeof(sycl::half));
        std::array<int, 512> latest{};
        latest.fill(-1);
        int pos = 0, chunks = 0;
        size_t step = 0;
        while (pos < total) {
            const int M = std::min(schedule[step++ % schedule.size()], total - pos);
            for (int m = 0; m < M; ++m) {
                for (int c = 0; c < kKvDim; ++c) {
                    K.ptr[size_t(m) * kKvDim + c] = input_value(uint32_t(pos + m), m, c, false);
                    V.ptr[size_t(m) * kKvDim + c] = input_value(uint32_t(pos + m), m, c, true);
                }
                for (int h = 0; h < kHeads; ++h)
                    for (int d = 0; d < kHd; ++d)
                        Q.ptr[(size_t(m) * kHeads + h) * kHd + d] =
                            input_value(uint32_t(pos + m), m, h * kHd + d, false) * 0.5f;
            }
            if (!q8) {
                b70::launch_kv_write_f16(q, K.ptr, V.ptr, lkf.ptr, lvf.ptr, M, pos, kKvHeads, kHd);
                b70::launch_gqa_attn_impl<false>(q, Q.ptr, lkf.ptr, lvf.ptr, nullptr, nullptr, nullptr, nullptr,
                                                 out_l.ptr, M, pos, kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
            } else {
                b70::launch_kv_write_q8(q, K.ptr, V.ptr, lk.ptr, lks.ptr, lv.ptr, lvs.ptr, M, pos, kKvHeads, kHd);
                b70::launch_gqa_attn_impl<true>(q, Q.ptr, nullptr, nullptr, lk.ptr, lks.ptr, lv.ptr, lvs.ptr,
                                                out_l.ptr, M, pos, kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
            }
            graph_ring_attention(q, splitk_ws, q8, Q.ptr, K.ptr, V.ptr,
                                 rkf.ptr, rvf.ptr, rk.ptr, rks.ptr, rv.ptr, rvs.ptr,
                                 skf.ptr, svf.ptr, skq.ptr, sks.ptr, svq.ptr, svs.ptr, out_r.ptr, M, pos);
            q.wait_and_throw();
            const size_t out_count = size_t(M) * kHeads * kHd;
            require(std::memcmp(out_l.ptr, out_r.ptr, out_count * sizeof(float)) == 0, "attention memcmp != 0");
            output_values += out_count;
            for (int m = 0; m < M; ++m) latest[b70::lfm3_swa_kv_ring_row(uint32_t(pos + m))] = pos + m;
            pos += M;
            ++chunks;
        }
        // Every physical row must equal its newest logical writer, for FP16 data and Q8_0 data+scales alike.
        for (uint32_t row = 0; row < 512; ++row) {
            const int logical = latest[row];
            if (logical < 0) continue;
            const size_t off = size_t(row) * kKvDim, lin = size_t(logical) * kKvDim;
            if (!q8) {
                require(std::memcmp(rkf.ptr + off, lkf.ptr + lin, kKvDim * sizeof(sycl::half)) == 0, "ring K FP16");
                require(std::memcmp(rvf.ptr + off, lvf.ptr + lin, kKvDim * sizeof(sycl::half)) == 0, "ring V FP16");
            } else {
                require(std::memcmp(rk.ptr + off, lk.ptr + lin, kKvDim) == 0, "ring K Q8");
                require(std::memcmp(rv.ptr + off, lv.ptr + lin, kKvDim) == 0, "ring V Q8");
                require(std::memcmp(rks.ptr + off / 32, lks.ptr + lin / 32, (kKvDim / 32) * sizeof(sycl::half)) == 0,
                        "ring K scales");
                require(std::memcmp(rvs.ptr + off / 32, lvs.ptr + lin / 32, (kKvDim / 32) * sizeof(sycl::half)) == 0,
                        "ring V scales");
                kv_values += 2 * (kKvDim / 32);
            }
            kv_values += 2 * kKvDim;
        }
        rkf.guards(); rvf.guards(); rk.guards(); rv.guards(); rks.guards(); rvs.guards();
        std::printf("PARITY case=%d reset=%d kv=%s total=%d chunks=%d outputs=%llu memcmp=0 max_ulp_diff=0\n",
                    case_id, reset, q8 ? "q8_0" : "fp16", total, chunks,
                    (unsigned long long)output_values);
    }
    std::printf("KV_PARITY case=%d kv=%s total=%d resets=%d values=%llu memcmp=0 sentinels=OK\n",
                case_id, q8 ? "q8_0" : "fp16", total, repeats, (unsigned long long)kv_values);
}

void extra_edge_checks(sycl::queue& q) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, kWindow, kHeads, kHd, kWindow));
    Shared<float> K(q, size_t(256) * kKvDim), V(q, K.count), Q(q, size_t(256) * kHeads * kHd);
    Shared<float> out_l(q, Q.count), out_r(q, Q.count);
    Shared<sycl::half> lkf(q, size_t(800) * kKvDim), lvf(q, size_t(800) * kKvDim);
    Shared<sycl::half> rkf(q, size_t(512) * kKvDim, true), rvf(q, size_t(512) * kKvDim, true);
    Shared<sycl::half> skf(q, size_t(511) * kKvDim), svf(q, size_t(511) * kKvDim);
    std::fill_n(K.ptr, K.count, 0.03125f);
    std::fill_n(V.ptr, V.count, -0.0625f);
    std::fill_n(Q.ptr, Q.count, 0.125f);

    bool threw_swa0 = false;
    try {
        b70::launch_lfm3_swa_ring512_prefill_f16(q, K.ptr, V.ptr, rkf.ptr, rvf.ptr, skf.ptr, svf.ptr,
                                                 64, 128, 0, kKvHeads, kHd);
    } catch (const std::invalid_argument&) {
        threw_swa0 = true;
    }
    require(threw_swa0, "swa_window=0 must throw in prefill_f16");

    // Verifying M=4 straddling 128 (pos0=126 -> 126..129) via rows=1 decode vs linear serial decode.
    for (int p = 0; p < 126; ++p) {
        b70::launch_kv_write_f16(q, K.ptr, V.ptr, lkf.ptr, lvf.ptr, 1, p, kKvHeads, kHd);
        b70::launch_lfm3_swa_ring512_kv_write_f16(q, K.ptr, V.ptr, rkf.ptr, rvf.ptr, 1, p, kKvHeads, kHd);
    }
    b70::launch_kv_write_f16(q, K.ptr, V.ptr, lkf.ptr, lvf.ptr, 4, 126, kKvHeads, kHd);
    b70::launch_lfm3_swa_ring512_kv_write_f16(q, K.ptr, V.ptr, rkf.ptr, rvf.ptr, 4, 126, kKvHeads, kHd);
    for (int m = 0; m < 4; ++m) {
        b70::launch_gqa_attn_impl<false>(q, Q.ptr + size_t(m) * kHeads * kHd, lkf.ptr, lvf.ptr,
                                         nullptr, nullptr, nullptr, nullptr,
                                         out_l.ptr + size_t(m) * kHeads * kHd, 1, 126 + m,
                                         kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
        if (!b70::launch_lfm3_swa_ring512_gqa_splitk_128<false>(
                q, splitk_ws, Q.ptr + size_t(m) * kHeads * kHd, rkf.ptr, rvf.ptr, nullptr, nullptr, nullptr, nullptr,
                out_r.ptr + size_t(m) * kHeads * kHd, 1, 126 + m, kHeads, kKvHeads, kScale, kWindow)) {
            launch_attention(q, false, true, Q.ptr + size_t(m) * kHeads * kHd, rkf.ptr, rvf.ptr,
                             nullptr, nullptr, nullptr, nullptr, out_r.ptr + size_t(m) * kHeads * kHd, 1, 126 + m);
        }
    }
    q.wait_and_throw();
    require(std::memcmp(out_l.ptr, out_r.ptr, size_t(4) * kHeads * kHd * sizeof(float)) == 0, "verifying straddle 128");

    // head_dim=64 + M=256 > swa_window=64 across wrap (total=768).
    constexpr int hd64 = 64, kv_heads64 = 8, heads64 = 16;
    for (int pos = 0; pos < 768; pos += 256) {
        const int M = 256, swa = 64;
        const int staged_pos = pos >= swa ? swa - 1 : pos;
        b70::launch_kv_write_f16(q, K.ptr, V.ptr, lkf.ptr, lvf.ptr, M, pos, kv_heads64, hd64);
        b70::launch_gqa_attn_impl<false>(q, Q.ptr, lkf.ptr, lvf.ptr, nullptr, nullptr, nullptr, nullptr,
                                         out_l.ptr, M, pos, heads64, kv_heads64, hd64, kScale, swa, nullptr, 0, &splitk_ws);
        b70::launch_lfm3_swa_ring512_prefill_f16(q, K.ptr, V.ptr, rkf.ptr, rvf.ptr, skf.ptr, svf.ptr,
                                                 M, pos, swa, kv_heads64, hd64);
        b70::launch_gqa_attn_impl<false>(q, Q.ptr, skf.ptr, svf.ptr, nullptr, nullptr, nullptr, nullptr,
                                         out_r.ptr, M, staged_pos, heads64, kv_heads64, hd64, kScale, swa, nullptr, 0, &splitk_ws);
        q.wait_and_throw();
        require(std::memcmp(out_l.ptr, out_r.ptr, size_t(M) * heads64 * hd64 * sizeof(float)) == 0, "hd64 M>swa wrap");
    }
    rkf.guards(); rvf.guards();
    std::printf("EDGE_PARITY neg_swa0=OK verify_straddle128=OK hd64_m_gt_swa=OK\n");
}

void gpu_parity(sycl::queue& q) {
    int case_id = 0;
    const Schedule ragged{255, 1, 256, 3, 17, 239, 128, 127};
    for (bool q8 : {false, true}) {
        for (int total : {255, 256, 257, 511, 512, 513})
            parity_case(q, total, (total & 1) ? ragged : kSchedules[1], q8, total == 513 ? 3 : 1, ++case_id);
        parity_case(q, 8192, kSchedules[1], q8, 1, ++case_id);
        parity_case(q, 8192, ragged, q8, 1, ++case_id);
        parity_case(q, 32768, kSchedules[1], q8, 1, ++case_id);
        parity_case(q, 32768, ragged, q8, 1, ++case_id);
    }
    extra_edge_checks(q);
    std::printf("W22O_SWA_RING512_PARITY cases=%d memcmp=0 max_ulp_diff=0 NEW_GPU_FAULTS=0\n", case_id);
}

template <class F>
double measure_us(sycl::queue& q, int rounds, F&& fn) {
    fn(); q.wait_and_throw();
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / rounds;
}

void gpu_bench(sycl::queue& q, bool ring, int ctx, bool q8) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, kWindow, kHeads, kHd, kWindow));
    const int rows = ctx + 512;
    const size_t cache_rows = ring ? 512u : size_t(rows);
    Shared<sycl::half> kf(q, cache_rows * kKvDim), vf(q, cache_rows * kKvDim);
    Shared<int8_t> kq(q, cache_rows * kKvDim), vq(q, cache_rows * kKvDim);
    Shared<sycl::half> ks(q, cache_rows * (kKvDim / 32)), vs(q, cache_rows * (kKvDim / 32));
    Shared<float> K(q, size_t(256) * kKvDim), V(q, K.count), Q(q, size_t(256) * kHeads * kHd), out(q, Q.count);
    Shared<sycl::half> skf(q, size_t(511) * kKvDim), svf(q, size_t(511) * kKvDim);
    Shared<int8_t> skq(q, size_t(511) * kKvDim), svq(q, size_t(511) * kKvDim);
    Shared<sycl::half> sks(q, size_t(511) * (kKvDim / 32)), svs(q, size_t(511) * (kKvDim / 32));
    std::fill_n(K.ptr, K.count, 0.03125f);
    std::fill_n(V.ptr, V.count, -0.0625f);
    std::fill_n(Q.ptr, Q.count, 0.125f);
    for (int pos = 0; pos < ctx; pos += 256) {
        const int M = std::min(256, ctx - pos);
        if (!q8 && !ring) b70::launch_kv_write_f16(q, K.ptr, V.ptr, kf.ptr, vf.ptr, M, pos, kKvHeads, kHd);
        else if (!q8) b70::launch_lfm3_swa_ring512_kv_write_f16(q, K.ptr, V.ptr, kf.ptr, vf.ptr, M, pos, kKvHeads, kHd);
        else if (!ring) b70::launch_kv_write_q8(q, K.ptr, V.ptr, kq.ptr, ks.ptr, vq.ptr, vs.ptr, M, pos, kKvHeads, kHd);
        else b70::launch_lfm3_swa_ring512_kv_write_q8(q, K.ptr, V.ptr, kq.ptr, ks.ptr, vq.ptr, vs.ptr,
                                                       M, pos, kKvHeads, kHd);
    }
    q.wait_and_throw();
    auto attn = [&](int M, int pos) {
        if (ring) {
            graph_ring_attention(q, splitk_ws, q8, Q.ptr, K.ptr, V.ptr,
                                 kf.ptr, vf.ptr, kq.ptr, ks.ptr, vq.ptr, vs.ptr,
                                 skf.ptr, svf.ptr, skq.ptr, sks.ptr, svq.ptr, svs.ptr, out.ptr, M, pos);
        } else if (!q8) {
            b70::launch_kv_write_f16(q, K.ptr, V.ptr, kf.ptr, vf.ptr, M, pos, kKvHeads, kHd);
            b70::launch_gqa_attn_impl<false>(q, Q.ptr, kf.ptr, vf.ptr, nullptr, nullptr, nullptr, nullptr,
                                             out.ptr, M, pos, kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
        } else {
            b70::launch_kv_write_q8(q, K.ptr, V.ptr, kq.ptr, ks.ptr, vq.ptr, vs.ptr, M, pos, kKvHeads, kHd);
            b70::launch_gqa_attn_impl<true>(q, Q.ptr, nullptr, nullptr, kq.ptr, ks.ptr, vq.ptr, vs.ptr,
                                            out.ptr, M, pos, kHeads, kKvHeads, kHd, kScale, kWindow, nullptr, 0, &splitk_ws);
        }
    };
    auto prefill = [&] { attn(256, ctx); };
    auto decode = [&] { attn(1, ctx + 256); };
    const double prefill_us = measure_us(q, 12, prefill);
    const double decode_us = measure_us(q, 64, decode);
    std::printf("BENCH ctx=%d kv=%s ring=%d prefill_us=%.6f decode_us=%.6f\n",
                ctx, q8 ? "q8_0" : "fp16", ring ? 1 : 0, prefill_us, decode_us);
}

sycl::queue card5_queue() {
    const char* affinity = std::getenv("ZE_AFFINITY_MASK");
    require(affinity && std::strcmp(affinity, "5") == 0, "ZE_AFFINITY_MASK=5 required");
    const sycl::device dev{sycl::gpu_selector_v};
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
            name.find("B70") != std::string::npos, "Card 5 B70 required");
    std::printf("DEVICE name=%s pci=%s affinity=%s\n", name.c_str(), pci.c_str(), affinity);
    return sycl::queue(dev, sycl::property::queue::in_order{});
}
#endif
} // namespace

int main(int argc, char** argv) try {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)argc; (void)argv;
    host_checks();
    return 0;
#else
    if (argc == 1) { host_checks(); return 0; }
    const std::string mode = argv[1];
    sycl::queue q = card5_queue();
    if (mode == "--gpu-parity" && argc == 2) gpu_parity(q);
    else if (mode == "--gpu-bench" && argc == 5)
        gpu_bench(q, std::string(argv[2]) == "1", std::stoi(argv[3]), std::string(argv[4]) == "q8");
    else throw std::invalid_argument("use --gpu-parity or --gpu-bench RING CTX f16|q8");
    q.wait_and_throw();
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
