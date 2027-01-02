// GPU test of the two-stage gate/up used for split MoE experts of two different types (b70::qwen4_mixed_gu).
// Standalone: the kernels below are a COPY of StageKernel in src/models/qwen4_graph.hpp and of the Q4_K/Q5_K/Q6_K
// branches of dot_row_sg_multi<T, 1> in xe2_gemv.hpp. It proves the algorithm, not that the copy is current.
// Compile with Arcane's exact FP flags:
//   -fsycl -std=c++20 -O3 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int SG = 16;
enum Type : uint32_t { Q4_K = 12, Q5_K = 13, Q6_K = 14 };
constexpr size_t block_bytes(uint32_t t) { return t == Q4_K ? 144 : t == Q5_K ? 176 : 210; }
const char* name(uint32_t t) { return t == Q4_K ? "Q4_K" : t == Q5_K ? "Q5_K" : "Q6_K"; }

// ---- device: copy of the production row dot ----

inline float mac(float acc, float a, float b) { return sycl::fma(a, b, acc); }
inline float half_bits(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }
inline uint32_t rd_u32_a2(const uint8_t* ptr) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    if ((a & 2u) == 0u) return p4[0];
    return (p4[0] >> 16) | (p4[1] << 16);
}
inline float dot4(const float (&w)[4], const sycl::float4& x) {
    return mac(mac(mac(w[0] * x.x(), w[1], x.y()), w[2], x.z()), w[3], x.w());
}

template <uint32_t WType>
inline float dot_row(sycl::sub_group sg, int lane, const uint8_t* wrow, const float* x, int K) {
    float acc = 0.0f;
    const int nb = K / 256, hi8 = lane >> 3, l4 = (lane & 7) * 4;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * block_bytes(WType);
        if constexpr (WType == Q6_K) {
            const int is = (lane >> 2) & 1;
            const float d = half_bits(*reinterpret_cast<const uint16_t*>(blk + 208));
            for (int h = 0; h < 2; ++h) {
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);
                const float sc_lo = d * static_cast<float>(sc[hi8 * 2 + is]);
                const float sc_hi = d * static_cast<float>(sc[4 + hi8 * 2 + is]);
                const uint32_t ql = rd_u32_a2(blk + h * 64 + lane * 4), qh = rd_u32_a2(blk + 128 + h * 32 + l4);
                float wl[4], wh[4];
                for (int i = 0; i < 4; ++i) {
                    wl[i] = static_cast<float>(static_cast<int>(((ql >> (8 * i)) & 15u) | (((qh >> (8 * i + hi8 * 2)) & 3u) << 4)) - 32);
                    wh[i] = static_cast<float>(static_cast<int>(((ql >> (8 * i + 4)) & 15u) | (((qh >> (8 * i + 4 + hi8 * 2)) & 3u) << 4)) - 32);
                }
                const float* xp = x + b * 256 + h * 128 + hi8 * 32 + l4;
                const float dl = dot4(wl, *reinterpret_cast<const sycl::float4*>(xp));
                const float dh = dot4(wh, *reinterpret_cast<const sycl::float4*>(xp + 64));
                acc = mac(mac(acc, sc_lo, dl), sc_hi, dh);
            }
        } else {
            const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
            const uint32_t s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
            const int sh = hi8 * 16;
            const float d = half_bits(static_cast<uint16_t>(hdr.x() & 0xFFFFu)), dmin = half_bits(static_cast<uint16_t>(hdr.x() >> 16));
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + (WType == Q4_K ? 16 : 48));
            uint32_t hv = 0;
            if constexpr (WType == Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
            for (int h = 0; h < 2; ++h) {
                uint32_t sc[2], mn[2];
                for (int j = 0; j < 2; ++j) {
                    const int s = sh + 8 * j;
                    if (h == 0) {
                        sc[j] = (s0 >> s) & 63u;
                        mn[j] = (s1 >> s) & 63u;
                    } else {
                        const uint32_t lo = (s2 >> s) & 0xFFu;
                        sc[j] = (lo & 15u) | (((s0 >> s) & 0xC0u) >> 2);
                        mn[j] = (lo >> 4) | (((s1 >> s) & 0xC0u) >> 2);
                    }
                }
                const uint32_t qv = q32[h * 16 + lane];
                const int bit = (h * 2 + hi8) * 2;
                float wl[4], wh[4];
                for (int i = 0; i < 4; ++i) {
                    wl[i] = static_cast<float>(((qv >> (8 * i)) & 15u) + (((hv >> (8 * i + bit)) & 1u) << 4));
                    wh[i] = static_cast<float>(((qv >> (8 * i + 4)) & 15u) + (((hv >> (8 * i + bit + 1)) & 1u) << 4));
                }
                const float* xp = x + b * 256 + (h * 2 + hi8) * 64 + l4;
                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp);
                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp + 32);
                const float sl = dot4(wl, xl), xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                const float su = dot4(wh, xh), xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                acc = mac(mac(mac(mac(acc, d * static_cast<float>(sc[0]), sl), -(dmin * static_cast<float>(mn[0])), xl_s),
                              d * static_cast<float>(sc[1]), su), -(dmin * static_cast<float>(mn[1])), xh_s);
            }
        }
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

struct Args {
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    const int32_t* ids;
    float* act;
    size_t rows;
    int top_k, ff, K, lo, hi;
};

enum class Stage { Gate, UpSilu, OneShot };   // OneShot: both dots in one work-item, as the single-type kernel does

template <uint32_t G, uint32_t U, Stage S>
struct Kernel {
    static constexpr int WG_SG = 8;
    Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t out = it.get_group(0) * WG_SG + sg.get_group_linear_id();
        if (out >= a.rows) return;
        const size_t mk = out / static_cast<size_t>(a.ff), row = out % static_cast<size_t>(a.ff);
        const int eid = a.ids[mk];
        if (eid < a.lo || eid >= a.hi) {
            if constexpr (S != Stage::UpSilu) {
                if (lane == 0) a.act[out] = 0.0f;
            }
            return;
        }
        const size_t local_row = static_cast<size_t>(eid - a.lo) * static_cast<size_t>(a.ff) + row;
        const float* x = a.x + (mk / static_cast<size_t>(a.top_k)) * static_cast<size_t>(a.K);
        const size_t nb = static_cast<size_t>(a.K) / 256;
        float gv = 0.0f, uv = 0.0f;
        if constexpr (S != Stage::UpSilu) gv = dot_row<G>(sg, lane, a.gate + local_row * nb * block_bytes(G), x, a.K);
        if constexpr (S != Stage::Gate) uv = dot_row<U>(sg, lane, a.up + local_row * nb * block_bytes(U), x, a.K);
        if (lane != 0) return;
        if constexpr (S == Stage::Gate) {
            a.act[out] = gv;
        } else {
            if constexpr (S == Stage::UpSilu) gv = a.act[out];
            a.act[out] = (gv / (1.0f + sycl::exp(-gv))) * uv;
        }
    }
};

template <uint32_t G, uint32_t U, Stage S>
void launch(sycl::queue& q, const Args& a) {
    using Fn = Kernel<G, U, S>;
    constexpr size_t wg = static_cast<size_t>(Fn::WG_SG) * SG;
    q.parallel_for(sycl::nd_range<1>((a.rows + Fn::WG_SG - 1) / Fn::WG_SG * wg, wg), Fn{a});
}

// ---- host: reference dequant in ggml element order ----

float half_host(uint16_t h) {   // finite values only
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(static_cast<float>(1024 + m), e - 25) : std::ldexp(static_cast<float>(m), -24);
    return (h & 0x8000u) ? -v : v;
}
uint16_t half_of(float v) {   // v must be a normal half
    int e = 0;
    const float f = std::frexp(v, &e);
    return static_cast<uint16_t>(((e + 14) << 10) | (static_cast<int>(f * 2048.0f) - 1024));
}
float half_at(const uint8_t* p) { return half_host(static_cast<uint16_t>(p[0] | (p[1] << 8))); }

void dequant_block(uint32_t t, const uint8_t* b, float* out) {
    if (t == Q6_K) {
        const float d = half_at(b + 208);
        for (int i = 0; i < 256; ++i) {
            const int h = i / 128, r = i % 128, part = r / 32, j = r % 32;
            const int lo = (b[h * 64 + (part & 1) * 32 + j] >> (4 * (part >> 1))) & 15;
            const int hi = (b[128 + h * 32 + j] >> (2 * part)) & 3;
            out[i] = d * static_cast<float>(static_cast<int8_t>(b[192 + i / 16])) * static_cast<float>((lo | (hi << 4)) - 32);
        }
        return;
    }
    const float d = half_at(b), dmin = half_at(b + 2);
    const uint8_t* s = b + 4;
    const uint8_t* ql = b + (t == Q4_K ? 16 : 48);
    for (int i = 0; i < 256; ++i) {
        const int j = i / 32, g = i / 64, hi = j & 1, e = i % 32;
        const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        const int mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        int v = (ql[g * 32 + e] >> (4 * hi)) & 15;
        if (t == Q5_K) v += ((b[16 + e] >> (2 * g + hi)) & 1) << 4;
        out[i] = d * static_cast<float>(sc) * static_cast<float>(v) - dmin * static_cast<float>(mn);
    }
}

struct Bank {
    std::vector<uint8_t> raw;
    std::vector<float> f32;
};

// Random codes and scales with block steps that keep |weight| below about 0.15.
Bank make_bank(uint32_t t, size_t rows, int K, std::mt19937& rng) {
    const size_t blocks = rows * static_cast<size_t>(K) / 256, bb = block_bytes(t);
    Bank w{std::vector<uint8_t>(blocks * bb), std::vector<float>(blocks * 256)};
    for (auto& v : w.raw) v = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> jitter(0.75f, 1.25f);
    for (size_t i = 0; i < blocks; ++i) {
        uint8_t* b = w.raw.data() + i * bb;
        auto put = [&](size_t off, float v) {
            const uint16_t h = half_of(v);
            b[off] = static_cast<uint8_t>(h & 255);
            b[off + 1] = static_cast<uint8_t>(h >> 8);
        };
        if (t == Q6_K) {
            for (int j = 0; j < 16; ++j) b[192 + j] = static_cast<uint8_t>(static_cast<int>(rng() % 63) - 31);
            put(208, 1.2e-4f * jitter(rng));
        } else {
            put(0, (t == Q4_K ? 2.0e-4f : 1.0e-4f) * jitter(rng));
            put(2, 1.5e-3f * jitter(rng));
        }
        dequant_block(t, b, w.f32.data() + i * 256);
    }
    return w;
}

struct DeviceMem {
    sycl::queue& q;
    std::vector<void*> ptrs;
    template <class T>
    T* make(size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("device allocation failed");
        ptrs.push_back(p);
        return p;
    }
    template <class T>
    T* copy(const T* src, size_t n) {
        T* p = make<T>(n);
        q.memcpy(p, src, n * sizeof(T)).wait_and_throw();
        return p;
    }
    ~DeviceMem() {
        try { q.wait(); } catch (...) {}
        for (void* p : ptrs) sycl::free(p, q);
    }
};

template <uint32_t G, uint32_t U>
bool run_case(sycl::queue& q, int M, int lo, int hi) {
    constexpr int K = 512, ff = 64, top_k = 8, n_exp = 16;
    std::mt19937 rng(G * 1000003u + U * 101u + static_cast<uint32_t>(M * 64 + lo * 8 + hi));
    const size_t exp_rows = static_cast<size_t>(n_exp) * ff, slots = static_cast<size_t>(M) * top_k, rows = slots * ff;
    const Bank gate = make_bank(G, exp_rows, K, rng), up = make_bank(U, exp_rows, K, rng);

    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(M) * K);
    for (float& v : x) v = ux(rng);
    std::vector<int32_t> ids(slots);
    for (auto& id : ids) id = static_cast<int32_t>(rng() % n_exp);
    ids[0] = lo;
    ids[1] = hi - 1;
    ids[2] = -1;       // no expert
    ids[3] = hi;       // first expert past this rank's range
    if (lo > 0) ids[4] = lo - 1;

    std::vector<float> got(rows + 1), one(rows + 1);
    DeviceMem mem{q, {}};
    // As a TP rank does, upload only experts [lo, hi).
    auto slice = [&](const Bank& w, uint32_t t) {
        const size_t eb = static_cast<size_t>(ff) * (K / 256) * block_bytes(t);
        return mem.copy(w.raw.data() + static_cast<size_t>(lo) * eb, static_cast<size_t>(hi - lo) * eb);
    };
    const uint32_t canary = 0x7FC0BEEFu;
    const std::vector<uint32_t> fill(rows + 1, canary);
    float* act2 = reinterpret_cast<float*>(mem.copy(fill.data(), fill.size()));
    float* act1 = reinterpret_cast<float*>(mem.copy(fill.data(), fill.size()));
    Args a{slice(gate, G), slice(up, U), mem.copy(x.data(), x.size()), mem.copy(ids.data(), ids.size()), act2,
           rows, top_k, ff, K, lo, hi};
    launch<G, U, Stage::Gate>(q, a);
    launch<G, U, Stage::UpSilu>(q, a);
    a.act = act1;
    launch<G, U, Stage::OneShot>(q, a);
    q.memcpy(got.data(), act2, got.size() * sizeof(float));
    q.memcpy(one.data(), act1, one.size() * sizeof(float));
    q.wait_and_throw();

    double max_err = 0.0, max_ref = 0.0;
    size_t bit_diff = 0, bad_zero = 0, bad_nonfinite = 0, owned = 0;
    for (size_t i = 0; i < rows; ++i) {
        bit_diff += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(one[i]);
        const size_t mk = i / ff;
        const int eid = ids[mk];
        if (eid < lo || eid >= hi) {
            bad_zero += std::bit_cast<uint32_t>(got[i]) != 0u;
            continue;
        }
        ++owned;
        const size_t w0 = (static_cast<size_t>(eid) * ff + i % ff) * K, x0 = mk / top_k * K;
        double g = 0.0, u = 0.0;
        for (size_t k = 0; k < static_cast<size_t>(K); ++k) {
            g += static_cast<double>(gate.f32[w0 + k]) * x[x0 + k];
            u += static_cast<double>(up.f32[w0 + k]) * x[x0 + k];
        }
        const double ref = g / (1.0 + std::exp(-g)) * u;
        const double err = std::abs(static_cast<double>(got[i]) - ref);
        if (!std::isfinite(err) || !std::isfinite(got[i]) || !std::isfinite(ref)) ++bad_nonfinite;
        else if (err > max_err) max_err = err;
        max_ref = std::max(max_ref, std::abs(ref));
    }
    const bool canary_ok = std::bit_cast<uint32_t>(got[rows]) == canary && std::bit_cast<uint32_t>(one[rows]) == canary;
    const bool ok = max_err <= 1e-5 && max_ref > 0.05 && bit_diff == 0 && bad_zero == 0 && bad_nonfinite == 0 && canary_ok && owned > 0;
    std::printf("%s gate=%s up=%s M=%d experts=[%d,%d) max_err=%.3e max_ref=%.3f bit_diff=%zu nonzero_skipped=%zu canary=%s\n",
                ok ? "PASS" : "FAIL", name(G), name(U), M, lo, hi, max_err, max_ref, bit_diff, bad_zero, canary_ok ? "ok" : "BAD");
    return ok;
}

} // namespace

int main() {
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        bool ok = true;
        for (int M : {1, 16}) {
            for (const auto& [lo, hi] : {std::pair{0, 16}, std::pair{4, 12}}) {
                ok &= run_case<Q4_K, Q5_K>(q, M, lo, hi);
                ok &= run_case<Q5_K, Q6_K>(q, M, lo, hi);
            }
        }
        std::printf("QWEN4_MIXED_GU_GPU %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "QWEN4_MIXED_GU_GPU FAIL: %s\n", e.what());
        return 1;
    }
}
