// Wave-21A Track A. H64_SPLIT_SLM (variant 15, exact Q2P2, 64 heads per WG,
// aliased P / alpha SLM) and split-K flash decoding (MlaSplitKScratch, M <= 16).
// The Python driver runs spir64 JIT gates on Card 4 only (level_zero:4).
//
// Oracles:
//  * accuracy: the FP32 attend_and_update_window reference (fast_rope=false,
//    fuse_derope=false), whole-output cosine per case (gate >= 0.999999);
//  * legacy: H32_SPLIT_SLM memcmp == H16_SHARED_SLM (Wave-20O 0-ULP relation, the
//    refactored body still produces the old bits) and H64_SPLIT_SLM memcmp ==
//    H32_SPLIT_SLM (same per-tile Q2P2 reduction order);
//  * fused pack: memcmp == the same path's FP32 output followed by a verbatim
//    copy of PackF16SumKernel<false> (Python checks the copy's text).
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
    using dpas_detail::splitk_splits;
    for (int i : {-1, 0, 3, 10, 16, 17, 255}) {
        bool threw = false;
        try { (void)resolve_variant(V(i), 1); } catch (const std::invalid_argument&) { threw = true; }
        require_ok(threw, "invalid variant accepted");
    }
    static_assert(int(V::H64_SPLIT_SLM) == 15 && int(V::AUTO_FAST_V2) == 14);
    for (int m = 1; m <= 4096; ++m) {
        for (int i : {1, 2, 4, 5, 6, 7, 8, 11, 12, 13, 15})
            require_ok(resolve_variant(V(i), m) == V(i), "explicit variant remapped");
        require_ok(resolve_variant(V::AUTO_FAST_V2, m) == V::H32_SPLIT_SLM, "AUTO_FAST_V2 changed");
        require_ok((int(V::H64_SPLIT_SLM) & 15) == 15, "variant fits the 4-bit cache key");
    }
    for (int i = -1; i <= 17; ++i) {
        const bool want = i == 5 || i == 11 || i == 12 || i == 13 || i == 15;
        require_ok(supports_fused_pack(V(i)) == want, "supports_fused_pack table");
        const bool q2p2 = i == 1 || i == 4 || i == 5 || i == 6 || i == 15;
        require_ok(dpas_detail::is_exact_q2p2(V(i)) == q2p2, "is_exact_q2p2 table");
    }
    require_ok(dpas_detail::mla_total_tiles(1536, 512) == 40 && dpas_detail::mla_total_tiles(64, 512) == 37 &&
               dpas_detail::mla_total_tiles(0, 0) == 1, "mla_total_tiles");
    for (int m = 1; m <= 8; ++m) require_ok(splitk_splits(m, 40) == 8, "S = 8 for M <= 8");
    for (int m = 9; m <= 16; ++m) require_ok(splitk_splits(m, 40) == 64 / m, "S = 64 / M for M = 9..16");
    for (int m = 1; m <= 16; ++m) require_ok(m * splitk_splits(m, 40) <= dpas_detail::kSplitKMaxSlots, "slots");
    require_ok(splitk_splits(17, 40) == 0 && splitk_splits(0, 40) == 0 && splitk_splits(1, 15) == 0 &&
               splitk_splits(1, 16) == 4 && splitk_splits(1, 37) == 8 && splitk_splits(16, 40) == 4,
               "split-K eligibility");
    std::printf("CPU PASS w21a dispatch checks=%d\n", checks);
}
#else
using Half = sycl::half;
using Clock = std::chrono::steady_clock;
namespace es = sycl::ext::intel::esimd;
constexpr int ring_size = kSwa * kHeadDim;
constexpr int kRow = kHeads * kHeadDim;
static_assert(kSwa == 128 && kTopK == 512 && kHeads == 64);
// Existing budgets unchanged; H64 split fills exactly 64 KiB.
static_assert(dpas_detail::GroupedMlaDpasKernel<4, true, true, true>::SLM_TOTAL_BYTES == 35008);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, true>::SLM_TOTAL_BYTES == 51392);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>::SLM_TOTAL_BYTES == 51392);
static_assert(dpas_detail::GroupedMlaDpasKernel<8, true, true, true>::SLM_TOTAL_BYTES == 53568);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, false>::SLM_TOTAL_BYTES == 50368);
static_assert(dpas_detail::GroupedMlaDpasKernel<8, true, false, false>::SLM_TOTAL_BYTES == 51520);
using H64S = dpas_detail::GroupedMlaDpasKernel<8, false, true, true>;
static_assert(H64S::SLM_TOTAL_BYTES == 65536 && H64S::WG_THREADS == 64 && H64S::WGs_PER_TOKEN == 1);
static_assert(H64S::SLM_PHI_OFF == 0 && H64S::SLM_MASK_OFF == 4352 && H64S::SLM_V_OFF == 16384 &&
              H64S::SLM_SCORE_OFF == 32768);
static_assert(MlaSplitKScratch::kPartialOFloats * 4 + MlaSplitKScratch::kPartialMLFloats * 4 == 8421376);

namespace w21a_mirror {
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
} // namespace w21a_mirror

enum class Path { H32, H64S, SplitK };
const char* name(Path p) {
    switch (p) {
    case Path::H32: return "H32_SPLIT_SLM";
    case Path::H64S: return "H64_SPLIT_SLM";
    case Path::SplitK: return "SPLITK_H32";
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
    double min_cos = 1, max_rel_rmse = 0;
    size_t nonfinite = 0;
    int cases = 0, det = 0, pack = 0, legacy = 0;
    std::string worst;
};

struct Mla {
    sycl::queue& q;
    Case c;
    MlaSplitKScratch& ws;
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
    Mla(sycl::queue& q, Case c, uint32_t seed, MlaSplitKScratch& ws)
        : q(q), c(c), ws(ws), query(q, values<float>(size_t(c.m) * kRow, seed, c.qscale)),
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
    void run(V v, bool splitk, Half* ring_p, bool pack) {
        RawWindowCache cache{ring_p, ring.bytes()};
        attend_and_update_window_dpas(q, cache, query.p, kv.p, sinks.p, c.rows() ? comp.p : nullptr,
                                      c.selected() ? ids.p : nullptr, c.k, c.pos, c.m, c.ratio, scratch.p,
                                      pack ? nullptr : out.p, v, pack ? out_hf.p : nullptr,
                                      pack ? out_sx.p : nullptr, splitk ? &ws : nullptr, splitk);
    }
    void run(Path p, Half* ring_p, bool pack) {
        run(p == Path::H64S ? V::H64_SPLIT_SLM : V::H32_SPLIT_SLM, p == Path::SplitK, ring_p, pack);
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
    template<class R> std::vector<float> fp32(R r) {
        reset();
        q.memset(out.p, 0xff, out.bytes());
        r();
        return out.read();
    }
};

template<class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

bool splitk_active(const Case& c) {
    return dpas_detail::splitk_splits(c.m, dpas_detail::mla_total_tiles(c.pos, c.selected())) > 0;
}

void check_case(sycl::queue& q, MlaSplitKScratch& ws, const Case& c, uint32_t seed, std::array<Stat, 3>& stats) {
    Mla t(q, c, seed, ws);
    const auto ref = t.reference();
    for (float f : ref) require_ok(std::isfinite(f), "nonfinite FP32 reference");
    const auto h16 = t.fp32([&] { t.run(V::H16_SHARED_SLM, false, t.ring.p, false); });
    const auto h16_ring = t.ring.read(), h16_scratch = t.scratch.read();
    std::vector<float> h32;
    for (Path p : {Path::H32, Path::H64S, Path::SplitK}) {
        if (p == Path::SplitK && !splitk_active(c)) continue;
        Stat& s = stats[size_t(p)];
        const auto got = t.fp32([&] { t.run(p, t.ring.p, false); });
        require_ok(same(t.ring.read(), h16_ring), "ring mismatch");
        require_ok(same(t.scratch.read(), h16_scratch), "scratch mismatch");
        if (p == Path::H32) {
            if (!same(got, h16)) throw std::runtime_error("H32_SPLIT_SLM != H16_SHARED_SLM (legacy 0-ULP)");
            h32 = got;
            ++s.legacy;
        } else if (p == Path::H64S) {
            if (!same(got, h32)) {
                std::fprintf(stderr, "%s\n", c.str().c_str());
                throw std::runtime_error("H64_SPLIT_SLM != H32_SPLIT_SLM (0-ULP)");
            }
            ++s.legacy;
        }
        for (int rep = 0; rep < 2; ++rep) {
            require_ok(same(t.fp32([&] { t.run(p, t.ring.p, false); }), got), "nondeterministic output");
            ++s.det;
        }
        double dot = 0, a = 0, b = 0, d2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double x = ref[i], y = got[i];
            if (!std::isfinite(y)) { ++s.nonfinite; continue; }
            dot += x * y; a += x * x; b += y * y; d2 += (x - y) * (x - y);
        }
        const double cos = a && b ? dot / std::sqrt(a * b) : double(a == b);
        const double rel = a ? std::sqrt(d2 / a) : std::sqrt(d2);
        if (cos < s.min_cos) s.worst = c.str();
        s.min_cos = std::min(s.min_cos, cos);
        s.max_rel_rmse = std::max(s.max_rel_rmse, rel);
        ++s.cases;
        // Fused pack == this path's FP32 output -> PackF16SumKernel<false>.
        q.memcpy(t.out.p, got.data(), t.out.bytes());
        w21a_mirror::pack(q, t.out.p, t.ref_hf.p, t.ref_sx.p, c.m);
        t.reset();
        q.memset(t.out_hf.p, 0xff, t.out_hf.bytes());
        q.memset(t.out_sx.p, 0xff, t.out_sx.bytes());
        t.run(p, t.ring.p, true);
        if (!same(t.out_hf.read(), t.ref_hf.read()) || !same(t.out_sx.read(), t.ref_sx.read())) {
            std::fprintf(stderr, "%s %s\n", name(p), c.str().c_str());
            throw std::runtime_error("fused pack != FP32 -> PackF16SumKernel<false>");
        }
        require_ok(same(t.ring.read(), h16_ring), "pack ring mismatch");
        ++s.pack;
    }
}

// Whole call (stage + attention [+ merge] + ring update) with PACK outputs. Each
// repetition starts from its own copy of the ring; copies are untimed.
void abba(sycl::queue& q, MlaSplitKScratch& ws, int pos, int m, Path b_arm) {
    const Case c{pos, m, 1, 512, Mask::Dense};
    Mla t(q, c, 0x21Au + pos + m, ws);
    const int reps = m <= 16 ? 32 : (m <= 64 ? 8 : 4);
    Buf<Half> rings(q, size_t(reps) * ring_size);
    auto block = [&](Path p) {
        for (int i = 0; i < reps; ++i) q.memcpy(rings.p + size_t(i) * ring_size, t.initial.p, t.initial.bytes());
        q.wait_and_throw();
        const auto start = Clock::now();
        for (int i = 0; i < reps; ++i) t.run(p, rings.p + size_t(i) * ring_size, true);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / reps;
    };
    block(Path::H32);
    block(b_arm);
    constexpr int rounds = 9;
    std::array<double, rounds> a{}, b{};
    for (int i = 0; i < rounds; ++i) {
        const double a1 = block(Path::H32), b1 = block(b_arm), b2 = block(b_arm), a2 = block(Path::H32);
        a[i] = (a1 + a2) / 2;
        b[i] = (b1 + b2) / 2;
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const double au = a[rounds / 2], bu = b[rounds / 2];
    std::printf("ABBA pos=%d M=%d A=H32_SPLIT_SLM B=%s A_us=%.3f B_us=%.3f speedup=%.4fx\n", pos, m, name(b_arm),
                au, bu, au / bu);
    std::fflush(stdout);
}

void test_gpu(bool bench) {
    const char* device = std::getenv("ONEAPI_DEVICE_SELECTOR");
    require_ok(device && !std::strcmp(device, "level_zero:4"), "requires ONEAPI_DEVICE_SELECTOR=level_zero:4");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("%s %s\n", device, q.get_device().get_info<sycl::info::device::name>().c_str());
    MlaSplitKScratch ws;
    ws.allocate(q);
    std::printf("splitk_scratch_bytes=%zu\n", ws.vram_bytes);

    std::vector<Case> cases;
    using enum Mask;
    for (int pos : {64, 512, 1536, 7680})
        for (int m : {1, 2, 4, 6, 16, 128, 256, 512}) cases.push_back({pos, m, 1, 512, Dense});
    // Masks, k_sel = 0, ratio = 0 / 2, partial / odd selections, wrap.
    for (Case c : {Case{1536, 4, 1, 512, Holes}, {1536, 16, 1, 512, All}, {1536, 64, 1, 512, Holes},
                   {2048, 1, 1, 0, Dense}, {2048, 6, 0, 512, Dense}, {513, 6, 2, 512, Dense},
                   {2048, 16, 2, 511, Holes}, {0, 1, 1, 17, Holes}, {127, 130, 1, 512, Holes},
                   {300, 8, 1, 200, Dense}})
        cases.push_back(c);
    // Extreme Q magnitude.
    for (int m : {1, 6, 16, 64, 256}) cases.push_back({1536, m, 1, 512, Dense, 1e3f});
    cases.push_back({7680, 2, 1, 512, Dense, 1e3f});

    std::array<Stat, 3> stats;
    uint32_t seed = 21000;
    for (const Case& c : cases) check_case(q, ws, c, seed++, stats);
    bool all = true;
    for (Path p : {Path::H32, Path::H64S, Path::SplitK}) {
        const Stat& s = stats[size_t(p)];
        const bool pass = s.min_cos >= 0.999999 && s.nonfinite == 0 && s.pack == s.cases && s.det == 2 * s.cases;
        all = all && pass;
        std::printf("GATE %s cases=%d min_cos=%.9f max_rel_rmse=%.3e nonfinite=%zu det_repeats=%d pack_exact=%d "
                    "legacy_0ulp=%d pass=%d worst=[%s]\n",
                    name(p), s.cases, s.min_cos, s.max_rel_rmse, s.nonfinite, s.det, s.pack, s.legacy, int(pass),
                    s.worst.c_str());
    }
    std::fflush(stdout);
    if (bench) {
        for (int pos : {1536, 7680}) {
            for (int m : {1, 2, 4, 6, 16}) abba(q, ws, pos, m, Path::SplitK);
            for (int m : {64, 128, 256, 512}) abba(q, ws, pos, m, Path::H64S);
        }
    }
    ws.free(q);
    std::printf("GPU %s w21a cases=%zu checks=%d\n", all ? "PASS" : "FAIL", cases.size(), checks);
    if (!all) throw std::runtime_error("accuracy gate");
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
