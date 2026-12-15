// Wave-20Z Track A. Fast balanced MLA DPAS variants 11..14 (H32 split Q2P1 / Q1P1,
// H64 shared Q1P1, AUTO_FAST_V2). The Python driver runs the BMG AOT and spir64 JIT
// gates on Card 4 only (level_zero:4).
//
// Oracles:
//  * accuracy: the FP32 attend_and_update_window reference (fast_rope=false,
//    fuse_derope=false), per case cosine / relative RMSE over the whole output;
//  * legacy: H32_SPLIT_SLM FP32 output memcmp == H16_SHARED_SLM (the Wave-20O
//    0-ULP relation), so the Q2P2 kernels are unchanged by the Q1 path;
//  * fused pack: memcmp == the same variant's FP32 output followed by a verbatim
//    copy of PackF16SumKernel<false> (the Python driver checks the copy's text
//    against deepseek41_prefill_fast.hpp).
#include "../include/kernels/attention/xe2_dsv41_mla_dpas.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using V = MlaDpasVariant;
int checks = 0;

void require_ok(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
    ++checks;
}

#ifdef B70_SHARED_HOST_ONLY
void test_cpu() {
    using dpas_detail::resolve_variant;
    using dpas_detail::supports_fused_pack;
    // Legacy 1..9 exactly as Wave-20O defines them; Wave-21A adds H64_SPLIT_SLM.
    for (int i : {-1, 0, 3, 10, 16, 255}) {
        bool threw = false;
        try { (void)resolve_variant(V(i), 1); } catch (const std::invalid_argument&) { threw = true; }
        require_ok(threw, "invalid variant accepted");
    }
    static_assert(int(V::H32_SPLIT_Q2P1) == 11 && int(V::H32_SPLIT_Q1P1) == 12 &&
                  int(V::H64_SHARED_Q1P1) == 13 && int(V::AUTO_FAST_V2) == 14);
    static_assert(int(V::H64_SPLIT_SLM) == 15);
    constexpr int measured[] = {1, 6, 16, 64, 256, 512};
    for (int m = 1; m <= 4096; ++m) {
        for (int i : {1, 2, 4, 5, 6, 7, 8, 11, 12, 13, 15})
            require_ok(resolve_variant(V(i), m) == V(i), "explicit variant remapped");
        const bool meas = std::find(std::begin(measured), std::end(measured), m) != std::end(measured);
        require_ok(resolve_variant(V::AUTO_FAST, m) == (meas ? V::H32_SPLIT_SLM : V::H16_SHARED_SLM),
                   "AUTO_FAST changed");
        const V v2 = resolve_variant(V::AUTO_FAST_V2, m);
        require_ok(v2 == dpas_detail::auto_fast_v2(m), "AUTO_FAST_V2 table");
        require_ok(supports_fused_pack(v2), "AUTO_FAST_V2 resolves to a pack-capable variant");
        // The variant's (& 15) HostCache key bits stay distinct and nonzero.
        require_ok((int(v2) & 15) == int(v2) && int(v2) != 0, "variant fits the 4-bit cache key");
    }
    for (int i = -1; i <= 16; ++i) {
        const bool want = i == 5 || i == 11 || i == 12 || i == 13 || i == 15;
        require_ok(supports_fused_pack(V(i)) == want, "supports_fused_pack table");
    }
    // q1_head_exponent: scaled max in [2^14, 2^15) (FP16 normal, no overflow),
    // clamp to [-114, 126], and both 2^-e and scale * 2^e finite FP32 normals.
    const float scale = 1.0f / std::sqrt(512.0f);
    for (uint32_t ef = 0; ef < 255; ++ef) {
        for (uint32_t mant : {0u, 1u, 0x400000u, 0x7fffffu}) {
            const uint32_t bits = (ef << 23) | mant;
            const int e = dpas_detail::q1_head_exponent(bits);
            if (bits == 0) { require_ok(e == 0, "zero max -> e = 0"); continue; }
            require_ok(e >= -114 && e <= 126, "exponent clamp");
            const float mx = std::bit_cast<float>(bits);
            const float scaled = std::ldexp(mx, -e);
            require_ok(scaled < 65504.0f, "scaled max overflows FP16");
            if (ef >= 14 + 127 - 114 && ef <= 126 + 127 + 14)
                require_ok(scaled >= 16384.0f && scaled < 32768.0f, "scaled max in [2^14, 2^15)");
            const float down = std::ldexp(1.0f, -e), up = scale * std::ldexp(1.0f, e);
            require_ok(std::isnormal(down) && std::isnormal(up), "power-of-two factors normal");
            require_ok(up == std::ldexp(scale, e), "scale * 2^e exact");
        }
    }
    std::printf("CPU PASS w20z dispatch checks=%d\n", checks);
}
#else
using Half = sycl::half;
using Clock = std::chrono::steady_clock;
namespace es = sycl::ext::intel::esimd;
constexpr int ring_size = kSwa * kHeadDim;
constexpr int kRow = kHeads * kHeadDim;
static_assert(kSwa == 128 && kTopK == 512 && kHeads == 64);
// Wave-20O budgets unchanged; Wave-20Z budgets.
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, true>::SLM_TOTAL_BYTES == 51392);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>::SLM_TOTAL_BYTES == 51392);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, false>::SLM_TOTAL_BYTES == 50368);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, false, false>::SLM_TOTAL_BYTES == 50368);
static_assert(dpas_detail::GroupedMlaDpasKernel<8, true, false, false>::SLM_TOTAL_BYTES == 51520);

namespace w20z_mirror {
// Verbatim copy of b70::dsv41_prefill_fast::PackF16SumKernel (deepseek41_prefill_fast.hpp).
// BEGIN PackF16SumKernel
template<bool SWIGLU>
struct PackF16SumKernel {
    const float* a;   // X or gate
    const float* b;   // up (SwiGLU only)
    sycl::half* y;
    float* sx;
    size_t blocks;
    float limit;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    float value(size_t i) const {
        if constexpr (SWIGLU) {
            // Same formula as SwiGluClampF16Kernel (gate clamped above only).
            const float g = sycl::fmin(a[i], limit);
            const float u = sycl::fmax(-limit, sycl::fmin(b[i], limit));
            return (g / (1.0f + sycl::exp(-g))) * u;
        } else {
            return a[i];
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t blk = it.get_global_linear_id() / 16;
        if (blk >= blocks) return;  // uniform per sub-group
        const auto sg = it.get_sub_group();
        const size_t l = sg.get_local_linear_id();
        const size_t i = blk * 32 + l;
        const float lo = value(i), hi = value(i + 16);
        const sycl::vec<float, 1> vlo(sycl::clamp(lo, -65504.0f, 65504.0f));
        const sycl::vec<float, 1> vhi(sycl::clamp(hi, -65504.0f, 65504.0f));
        y[i] = vlo.convert<sycl::half, sycl::rounding_mode::rte>()[0];
        y[i + 16] = vhi.convert<sycl::half, sycl::rounding_mode::rte>()[0];
        float v = lo + hi;
        #pragma unroll
        for (int d = 1; d < 16; d *= 2) {
            const float o = sycl::shift_group_left(sg, v, d);
            v = v + o;
        }
        if (l == 0) sx[blk] = v;
    }
};
// END PackF16SumKernel

// Same launch geometry as launch_pack_f32_to_fp16_sum.
inline void pack(sycl::queue& q, const float* x, sycl::half* y, float* sx, int M) {
    const size_t blocks = size_t(M) * size_t(kRow / 32);
    q.parallel_for(sycl::nd_range<1>((blocks + 15) / 16 * 256, 256),
                   PackF16SumKernel<false>{x, nullptr, y, sx, blocks, 0.0f});
}
} // namespace w20z_mirror

const char* name(V v) {
    switch (v) {
    case V::H16_SHARED_SLM: return "H16_SHARED_SLM";
    case V::H16_Q2P1_OPT: return "H16_Q2P1_OPT";
    case V::H32_SHARED_SLM: return "H32_SHARED_SLM";
    case V::H32_SPLIT_SLM: return "H32_SPLIT_SLM";
    case V::H64_SHARED_SLM: return "H64_SHARED_SLM";
    case V::H32_Q2P1: return "H32_Q2P1";
    case V::H64_Q2P1: return "H64_Q2P1";
    case V::AUTO_FAST: return "AUTO_FAST";
    case V::H32_SPLIT_Q2P1: return "H32_SPLIT_Q2P1";
    case V::H32_SPLIT_Q1P1: return "H32_SPLIT_Q1P1";
    case V::H64_SHARED_Q1P1: return "H64_SHARED_Q1P1";
    case V::AUTO_FAST_V2: return "AUTO_FAST_V2";
    case V::H64_SPLIT_SLM: return "H64_SPLIT_SLM";
    }
    return "?";
}

template<class T> struct Buf {
    sycl::queue& q;
    size_t n;
    T* p;
    Buf(sycl::queue& q, size_t n) : q(q), n(n), p(sycl::aligned_alloc_device<T>(64, n ? n : 1, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buf(sycl::queue& q, const std::vector<T>& v) : Buf(q, v.size()) {
        if (n) q.memcpy(p, v.data(), bytes()).wait_and_throw();
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
    size_t bytes() const { return n * sizeof(T); }
    std::vector<T> read() const {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, bytes()).wait_and_throw();
        return v;
    }
};

uint32_t xorshift(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

template<class T> std::vector<T> values(size_t n, uint32_t seed, float scale = 1.f) {
    std::vector<T> v(n);
    for (auto& x : v) x = T(float(int32_t(xorshift(seed) >> 8) - 8388608) * (scale / 8388608.f));
    return v;
}

enum class Mask { Dense, Holes, All, Tiny };
const char* mask_name(Mask m) {
    switch (m) {
    case Mask::Dense: return "Dense";
    case Mask::Holes: return "Holes";
    case Mask::All: return "All";
    case Mask::Tiny: return "Tiny";
    }
    return "?";
}

struct Case {
    int pos, m, ratio, k;
    Mask mask;
    float qscale = 1.5f;
    int selected() const { return ratio ? k : 0; }
    int rows() const { return selected() ? (pos + m) / ratio : 0; }
    std::vector<int32_t> ids(uint32_t seed) const {
        std::vector<int32_t> data(size_t(m) * selected(), -1);
        if (data.empty() || mask == Mask::All || mask == Mask::Tiny) return data;
        for (int i = 0; i < m; ++i) {
            const int visible = (pos + i + 1) / ratio;
            auto first = data.begin() + size_t(i) * k;
            if (mask == Mask::Dense) {
                // Sorted sample without replacement: realistic scattered rows.
                int left = std::min(visible, k);
                for (int j = 0; j < visible && left; ++j)
                    if (int(xorshift(seed) % (visible - j)) < left) first[k - left--] = j;
            } else {
                for (int j = 0; j < k; ++j) {
                    if ((j >= 32 && j < 48) || j % 7 == 3) continue;
                    if (j % 11 == 5) first[j] = visible + 1;
                    else if (visible) first[j] = int(xorshift(seed) % visible);
                }
            }
        }
        return data;
    }
    std::string str() const {
        char b[128];
        std::snprintf(b, sizeof b, "pos=%d M=%d ratio=%d k=%d mask=%s q=%g", pos, m, ratio, k, mask_name(mask),
                      qscale);
        return b;
    }
};

struct Stat {
    double min_cos = 1, max_rel_rmse = 0, min_row_cos = 1;
    size_t nonfinite = 0;
    int cases = 0, det = 0, pack = 0;
    std::string worst;
    // Same gate excluding the |Q| = 1e3 cases (informational).
    double min_cos_q = 1, max_rel_rmse_q = 0;
};

struct Mla {
    sycl::queue& q;
    Case c;
    Buf<float> query, kv, sinks, out;
    Buf<Half> comp;
    Buf<int32_t> ids;
    Buf<Half> initial, ring, scratch, out_hf, ref_hf;
    Buf<float> out_sx, ref_sx;

    static std::vector<float> sink_values(uint32_t seed) {
        auto s = values<float>(kHeads, seed + 100, 3.f);
        s[0] = 0.f;
        s[1] = 20.f;
        s[2] = -std::numeric_limits<float>::infinity();
        return s;
    }
    Mla(sycl::queue& q, Case c, uint32_t seed)
        : q(q), c(c), query(q, values<float>(size_t(c.m) * kRow, seed, c.qscale)),
          kv(q, values<float>(size_t(c.m) * kHeadDim, seed + 200, c.mask == Mask::Tiny ? 0x1p-23f : 1.f)),
          sinks(q, sink_values(seed)), out(q, size_t(c.m) * kRow),
          comp(q, values<Half>(std::max<size_t>(1, size_t(c.rows()) * kCompRowHalfs), seed + 300)),
          ids(q, std::max<size_t>(1, size_t(c.m) * c.selected())),
          initial(q, values<Half>(ring_size, seed + 500, c.mask == Mask::Tiny ? 0x1p-23f : 1.f)),
          ring(q, ring_size), scratch(q, size_t(c.m + kSwa) * kHeadDim), out_hf(q, size_t(c.m) * kRow),
          ref_hf(q, size_t(c.m) * kRow), out_sx(q, size_t(c.m) * kRow / 32), ref_sx(q, size_t(c.m) * kRow / 32) {
        const auto h = c.ids(seed + 400);
        if (!h.empty()) q.memcpy(ids.p, h.data(), h.size() * sizeof(int32_t)).wait_and_throw();
    }
    void reset() {
        q.memcpy(ring.p, initial.p, ring.bytes());
        q.memset(scratch.p, 0xa5, scratch.bytes());
    }
    void run(V v, Half* ring_p, bool pack) {
        RawWindowCache cache{ring_p, ring.bytes()};
        attend_and_update_window_dpas(q, cache, query.p, kv.p, sinks.p, c.rows() ? comp.p : nullptr,
                                      c.selected() ? ids.p : nullptr, c.k, c.pos, c.m, c.ratio, scratch.p,
                                      pack ? nullptr : out.p, v, pack ? out_hf.p : nullptr,
                                      pack ? out_sx.p : nullptr);
    }
    std::vector<float> reference() {
        reset();
        q.memset(out.p, 0xff, out.bytes());
        RawWindowCache cache{ring.p, ring.bytes()};
        attend_and_update_window(q, cache, query.p, kv.p, sinks.p, c.rows() ? comp.p : nullptr,
                                 c.selected() ? ids.p : nullptr, c.k, c.pos, c.m, c.ratio, scratch.p, out.p,
                                 false, false);
        return out.read();
    }
    std::vector<float> fp32(V v) {
        reset();
        q.memset(out.p, 0xff, out.bytes());
        run(v, ring.p, false);
        return out.read();
    }
};

template<class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

constexpr V kCandidates[] = {V::H32_SPLIT_SLM, V::H32_SPLIT_Q2P1, V::H32_SPLIT_Q1P1, V::H64_SHARED_Q1P1,
                             V::AUTO_FAST_V2};

void check_case(sycl::queue& q, const Case& c, uint32_t seed, std::array<Stat, 5>& stats) {
    Mla t(q, c, seed);
    const auto ref = t.reference();
    for (float f : ref) require_ok(std::isfinite(f), "nonfinite FP32 reference");
    // Legacy: H32_SPLIT_SLM == H16_SHARED_SLM bit for bit (Wave-20O relation).
    const auto h16 = t.fp32(V::H16_SHARED_SLM);
    const auto h16_ring = t.ring.read(), h16_scratch = t.scratch.read();
    for (size_t vi = 0; vi < std::size(kCandidates); ++vi) {
        const V v = kCandidates[vi];
        Stat& s = stats[vi];
        const auto got = t.fp32(v);
        require_ok(same(t.ring.read(), h16_ring), "ring mismatch");
        require_ok(same(t.scratch.read(), h16_scratch), "scratch mismatch");
        if (v == V::H32_SPLIT_SLM && !same(got, h16)) throw std::runtime_error("H32_SPLIT_SLM != H16 (legacy)");
        for (int rep = 0; rep < 2; ++rep) {
            require_ok(same(t.fp32(v), got), "nondeterministic output");
            ++s.det;
        }
        double dot = 0, a = 0, b = 0, d2 = 0;
        const size_t n_rows = ref.size() / kHeadDim;
        std::vector<double> row_ref(n_rows), row_dot(n_rows), row_got(n_rows);
        for (size_t r = 0; r < n_rows; ++r) {
            double rd = 0, ra = 0, rb = 0;
            for (int i = 0; i < kHeadDim; ++i) {
                const double x = ref[r * kHeadDim + i], y = got[r * kHeadDim + i];
                if (!std::isfinite(y)) { ++s.nonfinite; continue; }
                rd += x * y; ra += x * x; rb += y * y;
                d2 += (x - y) * (x - y);
            }
            dot += rd; a += ra; b += rb;
            row_ref[r] = ra; row_dot[r] = rd; row_got[r] = rb;
        }
        // Per-row cosine over rows carrying at least 1e-6 of the mean row energy
        // (a sink-dominated head's output underflows FP16 P on every DPAS path).
        for (size_t r = 0; r < n_rows; ++r) {
            if (row_ref[r] < 1e-6 * a / double(n_rows)) continue;
            const double rc = row_got[r] ? row_dot[r] / std::sqrt(row_ref[r] * row_got[r]) : 0.0;
            s.min_row_cos = std::min(s.min_row_cos, rc);
        }
        const double cos = a && b ? dot / std::sqrt(a * b) : double(a == b);
        const double rel = a ? std::sqrt(d2 / a) : std::sqrt(d2);
        if (cos < s.min_cos || rel > s.max_rel_rmse) s.worst = c.str();
        s.min_cos = std::min(s.min_cos, cos);
        s.max_rel_rmse = std::max(s.max_rel_rmse, rel);
        if (c.qscale != 1e3f) {
            s.min_cos_q = std::min(s.min_cos_q, cos);
            s.max_rel_rmse_q = std::max(s.max_rel_rmse_q, rel);
        }
        ++s.cases;
        // Fused pack == this variant's FP32 output -> PackF16SumKernel<false>.
        q.memcpy(t.out.p, got.data(), t.out.bytes());
        w20z_mirror::pack(q, t.out.p, t.ref_hf.p, t.ref_sx.p, c.m);
        t.reset();
        q.memset(t.out_hf.p, 0xff, t.out_hf.bytes());
        q.memset(t.out_sx.p, 0xff, t.out_sx.bytes());
        t.run(v, t.ring.p, true);
        if (!same(t.out_hf.read(), t.ref_hf.read()) || !same(t.out_sx.read(), t.ref_sx.read())) {
            std::fprintf(stderr, "%s %s\n", name(v), c.str().c_str());
            throw std::runtime_error("fused pack != FP32 -> PackF16SumKernel<false>");
        }
        require_ok(same(t.ring.read(), h16_ring), "pack ring mismatch");
        ++s.pack;
    }
}

// Whole call (stage + attention + ring update) with PACK outputs. Each
// repetition starts from its own copy of the ring; copies are untimed.
void abba(sycl::queue& q, int pos, int m, V b_arm) {
    const Case c{pos, m, 1, 512, Mask::Dense};
    Mla t(q, c, 0x20Au + pos + m);
    const int reps = m <= 16 ? 32 : (m <= 64 ? 8 : 4);
    Buf<Half> rings(q, size_t(reps) * ring_size);
    auto block = [&](V v) {
        for (int i = 0; i < reps; ++i) q.memcpy(rings.p + size_t(i) * ring_size, t.initial.p, t.initial.bytes());
        q.wait_and_throw();
        const auto start = Clock::now();
        for (int i = 0; i < reps; ++i) t.run(v, rings.p + size_t(i) * ring_size, true);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / reps;
    };
    block(V::H32_SPLIT_SLM);
    block(b_arm);
    constexpr int rounds = 9;
    std::array<double, rounds> a{}, b{};
    for (int i = 0; i < rounds; ++i) {
        const double a1 = block(V::H32_SPLIT_SLM), b1 = block(b_arm), b2 = block(b_arm),
                     a2 = block(V::H32_SPLIT_SLM);
        a[i] = (a1 + a2) / 2;
        b[i] = (b1 + b2) / 2;
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const double au = a[rounds / 2], bu = b[rounds / 2];
    std::printf("ABBA pos=%d M=%d B=%s impl=%s A_us=%.3f B_us=%.3f speedup=%.4fx\n", pos, m, name(b_arm),
                name(dpas_detail::resolve_variant(b_arm, m)), au, bu, au / bu);
    std::fflush(stdout);
}

void test_gpu(bool bench) {
    const char* device = std::getenv("ONEAPI_DEVICE_SELECTOR");
    require_ok(device && !std::strcmp(device, "level_zero:4"), "requires ONEAPI_DEVICE_SELECTOR=level_zero:4");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("%s %s\n", device, q.get_device().get_info<sycl::info::device::name>().c_str());

    std::vector<Case> cases;
    using enum Mask;
    // 128 SWA + 512 selected, all masks, every gated batch size.
    for (int m : {1, 6, 16, 64, 128, 256, 512})
        for (Mask mk : {Dense, Holes, All, Tiny}) cases.push_back({2048, m, 1, 512, mk});
    // k_sel = 0, ratio = 0, wrap / partial / odd selections, ratio 2.
    for (Case c : {Case{2048, 1, 1, 0, Dense}, {2048, 64, 1, 0, Dense}, {2048, 6, 0, 512, Dense},
                   {0, 1, 1, 17, Holes}, {127, 130, 1, 512, Holes}, {513, 6, 2, 512, Dense},
                   {2048, 16, 2, 511, Holes}, {125, 6, 1, 17, All}})
        cases.push_back(c);
    // Extreme Q magnitudes.
    for (float qs : {1e-5f, 1e3f, 0.0f})
        for (int m : {1, 64, 256}) cases.push_back({2048, m, 1, 512, Dense, qs});

    std::array<Stat, 5> stats;
    uint32_t seed = 7000;
    for (const Case& c : cases) check_case(q, c, seed++, stats);
    for (size_t i = 0; i < stats.size(); ++i) {
        const Stat& s = stats[i];
        const bool pass = s.min_cos >= 0.99995 && s.max_rel_rmse <= 0.002 && s.nonfinite == 0;
        std::printf("GATE %s cases=%d min_cos=%.9f max_rel_rmse=%.3e min_row_cos=%.9f nonfinite=%zu "
                    "det_repeats=%d pack_exact=%d pass=%d worst=[%s]\n",
                    name(kCandidates[i]), s.cases, s.min_cos, s.max_rel_rmse, s.min_row_cos, s.nonfinite, s.det,
                    s.pack, int(pass), s.worst.c_str());
        std::printf("INFO %s excluding |Q|=1e3: min_cos=%.9f max_rel_rmse=%.3e\n", name(kCandidates[i]),
                    s.min_cos_q, s.max_rel_rmse_q);
    }
    std::fflush(stdout);
    if (bench) {
        for (int pos : {1536, 7680})
            for (int m : {1, 6, 64, 256, 512})
                for (V v : {V::H32_SPLIT_Q2P1, V::H32_SPLIT_Q1P1, V::H64_SHARED_Q1P1, V::AUTO_FAST_V2})
                    abba(q, pos, m, v);
    }
    std::printf("GPU PASS w20z cases=%zu checks=%d\n", cases.size(), checks);
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argc; (void)argv;
    test_cpu();
#else
    test_gpu(argc > 1 && !std::strcmp(argv[1], "bench"));
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
