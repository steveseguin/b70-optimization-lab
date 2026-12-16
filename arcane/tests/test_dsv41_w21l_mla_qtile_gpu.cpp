// Wave-21L Track A (Z160). Multi-query (QM = 8 / 16) MLA DPAS prefill
// (xe2_dsv41_mla_qtile.hpp) against H32_SPLIT_SLM with the fused PACK_HF_SX output.
// The Python driver runs the spir64 JIT gate on Card 4 only (level_zero:4).
//
// Gate per arm: packed FP16 (decoded) and per-32 FP32 sums vs H32_SPLIT_SLM:
// min_cos >= 0.99999, max_abs <= 5e-3, 2/2 repeat memcmp, ring memcmp; also reports
// the exact-match count. Bench: cold 40-slot rotational ABBA (A B B A), M = 512,
// pos 7680, k_sel 512 and 0, whole call (stage + attention + ring update).
#include "../include/kernels/attention/xe2_dsv41_mla_qtile.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using qtile_detail::QTileArm;
int checks = 0;

void require_ok(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
    ++checks;
}

#ifdef B70_SHARED_HOST_ONLY
void test_cpu() {
    using namespace qtile_detail;
    alignas(64) static float f[16];
    alignas(64) static int32_t ids[16];
    alignas(64) static char h[128];
    const void* g = f;
    auto why = [&](int M, int QM, int pos0, int ratio, int k, bool in_order, const void* comp, const void* topk,
                   const void* out_hf, const void* q_rot = nullptr) {
        return qtile_invalid_reason(M, QM, pos0, ratio, k, in_order, q_rot ? q_rot : g, g, g, comp, topk, h, h,
                                    out_hf, g);
    };
    require_ok(!why(512, 8, 7680, 1, 512, true, h, ids, h), "valid sparse call rejected");
    require_ok(!why(256, 16, 0, 2, 512, true, h, ids, h), "valid ratio 2 call rejected");
    require_ok(!why(512, 8, 1536, 1, 0, true, nullptr, nullptr, h), "valid SWA-only call rejected");
    require_ok(!why(512, 8, 1536, 0, 512, true, nullptr, nullptr, h), "ratio 0 ignores k_sel");
    require_ok(why(512, 8, 0, 1, 512, false, h, ids, h), "out-of-order queue accepted");
    for (int m : {0, 1, 6, 128, 255, 384, 1024}) require_ok(why(m, 8, 0, 1, 512, true, h, ids, h), "bad M accepted");
    for (int qm : {0, 1, 4, 12, 32}) require_ok(why(512, qm, 0, 1, 512, true, h, ids, h), "bad QM accepted");
    require_ok(why(512, 8, -1, 1, 512, true, h, ids, h) && why(512, 8, INT32_MAX - 100, 1, 512, true, h, ids, h),
               "bad pos accepted");
    require_ok(why(512, 8, 0, 3, 512, true, h, ids, h) && why(512, 8, 0, -1, 512, true, h, ids, h),
               "bad ratio accepted");
    require_ok(why(512, 8, 0, 1, 513, true, h, ids, h) && why(512, 8, 0, 1, -1, true, h, ids, h), "bad k accepted");
    require_ok(why(512, 8, 0, 1, 512, true, nullptr, ids, h) && why(512, 8, 0, 1, 512, true, h, nullptr, h),
               "sparse without comp / topk accepted");
    require_ok(why(512, 8, 0, 1, 512, true, h, ids, h + 2), "misaligned FP16 output accepted");
    require_ok(why(512, 8, 0, 1, 512, true, h, ids, h, h + 4), "misaligned Q accepted");
    require_ok(why(512, 8, 0, 1, 512, true, h + 2, ids, h), "misaligned comp rows accepted");
    for (int a = -1; a <= 4; ++a) require_ok(valid_arm(a) == (a >= 1 && a <= 3), "valid_arm table");
    require_ok(arm_qm(QTileArm::QM8_GATHER) == 8 && arm_qm(QTileArm::QM8_BLOCK) == 8 &&
               arm_qm(QTileArm::QM16_GATHER) == 16, "arm_qm");
    require_ok(arm_gather(QTileArm::QM8_GATHER) && !arm_gather(QTileArm::QM8_BLOCK) &&
               arm_gather(QTileArm::QM16_GATHER), "arm_gather");
    require_ok(qtile_work_groups(512, 8) == 128 && qtile_work_groups(256, 16) == 32 &&
               qtile_work_groups(512, 16) == 64, "work groups");
    require_ok(qtile_slm_bytes(8) == 53440u && qtile_slm_bytes(16) == 55488u && qtile_slm_bytes(16) <= 65536u,
               "SLM budget");
    require_ok(qtile_union_rows(7680, 8) == 135 && qtile_union_rows(7680, 16) == 143 && qtile_union_rows(0, 8) == 8,
               "union window rows");
    // A shared SWA window (K + V VNNI, 2 KiB per row) never fits one work-group's 64 KiB.
    require_ok(qtile_union_rows(7680, 8) * 2048 > 65536, "shared-window SLM bound");
    std::printf("CPU PASS w21l qtile checks=%d\n", checks);
}
#else
using Half = sycl::half;
using Clock = std::chrono::steady_clock;
constexpr int ring_size = kSwa * kHeadDim;
constexpr int kRow = kHeads * kHeadDim;
#ifndef B70_XE_LPG
static_assert(qtile_detail::Dsv41MlaQTilePrefillKernel<8, true>::SLM_TOTAL_BYTES == 53440u);
static_assert(qtile_detail::Dsv41MlaQTilePrefillKernel<16, true>::SLM_TOTAL_BYTES == 55488u);
#endif

template<class T> struct Buf {
    sycl::queue& q;
    size_t n;
    T* p;
    Buf(sycl::queue& q, size_t n) : q(q), n(n), p(sycl::aligned_alloc_device<T>(64, n ? n : 1, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
    size_t bytes() const { return n * sizeof(T); }
    void put(const std::vector<T>& v) { q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw(); }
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

struct Case {
    int pos, m, ratio, k;
    int selected() const { return ratio ? k : 0; }
    int rows() const { return selected() ? (pos + m) / ratio : 0; }
    std::vector<int32_t> ids(uint32_t seed) const {
        std::vector<int32_t> data(size_t(m) * selected(), -1);
        for (int i = 0; i < m && selected(); ++i) {
            const int visible = (pos + i + 1) / ratio;
            auto first = data.begin() + size_t(i) * k;
            int left = std::min(visible, k);   // sorted sample without replacement
            for (int j = 0; j < visible && left; ++j)
                if (int(xorshift(seed) % (visible - j)) < left) first[k - left--] = j;
        }
        return data;
    }
    std::string str() const {
        char b[96];
        std::snprintf(b, sizeof b, "M=%d pos=%d k_sel=%d ratio=%d", m, pos, k, ratio);
        return b;
    }
};

struct Inputs {
    sycl::queue& q;
    Case c;
    Buf<float> query, kv, sinks;
    Buf<Half> comp;
    Buf<int32_t> ids;
    Buf<Half> initial;
    Inputs(sycl::queue& q, Case c, uint32_t seed)
        : q(q), c(c), query(q, size_t(c.m) * kRow), kv(q, size_t(c.m) * kHeadDim), sinks(q, kHeads),
          comp(q, std::max<size_t>(1, size_t(c.rows()) * kCompRowHalfs)),
          ids(q, std::max<size_t>(1, size_t(c.m) * c.selected())), initial(q, ring_size) {
        query.put(values<float>(query.n, seed, 1.5f));
        kv.put(values<float>(kv.n, seed + 200));
        auto s = values<float>(kHeads, seed + 100, 3.f);
        s[0] = 0.f;
        s[1] = 20.f;
        s[2] = -std::numeric_limits<float>::infinity();
        sinks.put(s);
        comp.put(values<Half>(comp.n, seed + 300));
        if (c.selected()) ids.put(c.ids(seed + 400));
        initial.put(values<Half>(ring_size, seed + 500));
    }
};

struct Outs {
    Buf<Half> ring, scratch, hf;
    Buf<float> sx;
    Outs(sycl::queue& q, int m)
        : ring(q, ring_size), scratch(q, size_t(m + kSwa) * kHeadDim), hf(q, size_t(m) * kRow),
          sx(q, size_t(m) * kRow / 32) {}
};

// arm 0 = H32_SPLIT_SLM fused pack (reference / A arm).
void run(sycl::queue& q, const Inputs& in, Outs& o, Half* ring, int arm) {
    const Case& c = in.c;
    RawWindowCache cache{ring, size_t(ring_size) * sizeof(Half)};
    const Half* comp = c.rows() ? in.comp.p : nullptr;
    const int32_t* ids = c.selected() ? in.ids.p : nullptr;
    if (arm == 0) {
        attend_and_update_window_dpas(q, cache, in.query.p, in.kv.p, in.sinks.p, comp, ids, c.k, c.pos, c.m, c.ratio,
                                      o.scratch.p, nullptr, MlaDpasVariant::H32_SPLIT_SLM, o.hf.p, o.sx.p);
    } else {
        const bool ok = attend_and_update_window_qtile(q, cache, in.query.p, in.kv.p, in.sinks.p, comp, ids, c.k, c.pos,
                                                       c.m, c.ratio, o.scratch.p, o.hf.p, o.sx.p, QTileArm(arm));
        require_ok(ok, "qtile launcher declined on Xe2");
    }
}

struct Result { std::vector<Half> hf; std::vector<float> sx; std::vector<Half> ring; };

Result fresh(sycl::queue& q, const Inputs& in, Outs& o, int arm) {
    q.memcpy(o.ring.p, in.initial.p, in.initial.bytes());
    q.memset(o.scratch.p, 0xa5, o.scratch.bytes());
    q.memset(o.hf.p, 0xff, o.hf.bytes());
    q.memset(o.sx.p, 0xff, o.sx.bytes());
    run(q, in, o, o.ring.p, arm);
    return {o.hf.read(), o.sx.read(), o.ring.read()};
}

template<class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

struct Stat {
    double min_cos = 1, max_abs = 0, min_cos_sx = 1, max_abs_sx = 0;
    size_t nonfinite = 0, mism = 0, total = 0;
    int cases = 0, det = 0, ring_ok = 0, exact = 0;
    std::string worst;
};

void compare(const std::vector<float>& ref, const std::vector<float>& got, double& min_cos, double& max_abs,
             size_t& nonfinite) {
    double dot = 0, a = 0, b = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double x = ref[i], y = got[i];
        if (!std::isfinite(y) || !std::isfinite(x)) { ++nonfinite; continue; }
        dot += x * y; a += x * x; b += y * y;
        max_abs = std::max(max_abs, std::fabs(x - y));
    }
    const double cos = a && b ? dot / std::sqrt(a * b) : double(a == b);
    min_cos = std::min(min_cos, cos);
}

const char* arm_name(int arm) {
    switch (arm) {
    case 0: return "H32_SPLIT_SLM";
    case 1: return "QM8_GATHER";
    case 2: return "QM8_BLOCK";
    case 3: return "QM16_GATHER";
    }
    return "?";
}

void check_case(sycl::queue& q, const Case& c, uint32_t seed, std::array<Stat, 4>& stats) {
    Inputs in(q, c, seed);
    Outs o(q, c.m);
    const Result ref = fresh(q, in, o, 0);
    std::vector<float> ref_hf(ref.hf.begin(), ref.hf.end());
    for (int arm = 1; arm <= 3; ++arm) {
        Stat& s = stats[size_t(arm)];
        const Result got = fresh(q, in, o, arm);
        for (int rep = 0; rep < 2; ++rep) {
            const Result again = fresh(q, in, o, arm);
            require_ok(same(again.hf, got.hf) && same(again.sx, got.sx) && same(again.ring, got.ring),
                       "nondeterministic qtile output");
            ++s.det;
        }
        if (same(got.ring, ref.ring)) ++s.ring_ok;
        const bool exact = same(got.hf, ref.hf) && same(got.sx, ref.sx);
        s.exact += exact;
        for (size_t i = 0; i < got.hf.size(); ++i)
            s.mism += std::memcmp(&got.hf[i], &ref.hf[i], sizeof(Half)) != 0;
        s.total += got.hf.size();
        const double before = s.min_cos;
        compare(ref_hf, std::vector<float>(got.hf.begin(), got.hf.end()), s.min_cos, s.max_abs, s.nonfinite);
        size_t nf_sx = 0;
        compare(ref.sx, got.sx, s.min_cos_sx, s.max_abs_sx, nf_sx);
        s.nonfinite += nf_sx;
        if (s.min_cos < before || s.worst.empty()) s.worst = c.str();
        ++s.cases;
    }
    std::printf("CASE %s done\n", c.str().c_str());
    std::fflush(stdout);
}

// Cold rotational ABBA over 40 input slots (q / kv / comp / ids / ring per slot), whole call.
void abba(sycl::queue& q, int m, int k_sel, int arm, double& speedup) {
    constexpr int kSlots = 40;
    const Case c{7680, m, 1, k_sel};
    Inputs base(q, c, 0x21Lu + k_sel);
    Outs o(q, c.m);
    std::vector<std::unique_ptr<Buf<float>>> qs, kvs;
    std::vector<std::unique_ptr<Buf<Half>>> comps, rings;
    std::vector<std::unique_ptr<Buf<int32_t>>> idss;
    for (int s = 0; s < kSlots; ++s) {
        qs.emplace_back(new Buf<float>(q, base.query.n));
        kvs.emplace_back(new Buf<float>(q, base.kv.n));
        comps.emplace_back(new Buf<Half>(q, base.comp.n));
        idss.emplace_back(new Buf<int32_t>(q, base.ids.n));
        rings.emplace_back(new Buf<Half>(q, ring_size));
        q.memcpy(qs.back()->p, base.query.p, base.query.bytes());
        q.memcpy(kvs.back()->p, base.kv.p, base.kv.bytes());
        q.memcpy(comps.back()->p, base.comp.p, base.comp.bytes());
        q.memcpy(idss.back()->p, base.ids.p, base.ids.bytes());
        q.memcpy(rings.back()->p, base.initial.p, base.initial.bytes());
    }
    q.wait_and_throw();
    auto block = [&](int a) {
        const auto start = Clock::now();
        for (int s = 0; s < kSlots; ++s) {
            RawWindowCache cache{rings[s]->p, size_t(ring_size) * sizeof(Half)};
            const Half* comp = c.rows() ? comps[s]->p : nullptr;
            const int32_t* ids = c.selected() ? idss[s]->p : nullptr;
            if (a == 0)
                attend_and_update_window_dpas(q, cache, qs[s]->p, kvs[s]->p, base.sinks.p, comp, ids, c.k, c.pos,
                                              c.m, c.ratio, o.scratch.p, nullptr, MlaDpasVariant::H32_SPLIT_SLM,
                                              o.hf.p, o.sx.p);
            else
                attend_and_update_window_qtile(q, cache, qs[s]->p, kvs[s]->p, base.sinks.p, comp, ids, c.k, c.pos,
                                               c.m, c.ratio, o.scratch.p, o.hf.p, o.sx.p, QTileArm(a));
        }
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / kSlots;
    };
    block(0);
    block(arm);
    constexpr int rounds = 5;
    std::array<double, rounds> ta{}, tb{};
    for (int i = 0; i < rounds; ++i) {
        const double a1 = block(0), b1 = block(arm), b2 = block(arm), a2 = block(0);
        ta[i] = (a1 + a2) / 2;
        tb[i] = (b1 + b2) / 2;
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    const double au = ta[rounds / 2], bu = tb[rounds / 2];
    speedup = au / bu;
    std::printf("ABBA M=%d pos=7680 k_sel=%d slots=%d A=H32_SPLIT_SLM B=%s A_us=%.3f B_us=%.3f speedup=%.4fx\n",
                m, k_sel, kSlots, arm_name(arm), au, bu, speedup);
    std::fflush(stdout);
}

void test_gpu(bool bench, bool gate) {
    const char* device = std::getenv("ONEAPI_DEVICE_SELECTOR");
    require_ok(device && !std::strcmp(device, "level_zero:4"), "requires ONEAPI_DEVICE_SELECTOR=level_zero:4");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("%s %s\n", device, q.get_device().get_info<sycl::info::device::name>().c_str());
    bool all = true;
    if (gate) {
        std::array<Stat, 4> stats;
        uint32_t seed = 21120;
        for (int m : {256, 512})
            for (int pos : {0, 1536, 7680})
                for (int k : {0, 512})
                    for (int ratio : {1, 2}) check_case(q, Case{pos, m, ratio, k}, seed++, stats);
        for (int arm = 1; arm <= 3; ++arm) {
            const Stat& s = stats[size_t(arm)];
            const bool pass = s.min_cos >= 0.99999 && s.max_abs <= 5e-3 && s.min_cos_sx >= 0.99999 &&
                              s.nonfinite == 0 && s.det == 2 * s.cases && s.ring_ok == s.cases;
            all = all && pass;
            std::printf("GATE %s cases=%d min_cos=%.9f max_abs=%.3e min_cos_sx=%.9f max_abs_sx=%.3e nonfinite=%zu "
                        "det_repeats=%d ring_exact=%d exact_cases=%d hf_mismatch=%zu/%zu pass=%d worst=[%s]\n",
                        arm_name(arm), s.cases, s.min_cos, s.max_abs, s.min_cos_sx, s.max_abs_sx, s.nonfinite, s.det,
                        s.ring_ok, s.exact, s.mism, s.total, int(pass), s.worst.c_str());
        }
        std::fflush(stdout);
    }
    if (bench) {
        for (int arm = 1; arm <= 3; ++arm) {
            double s512 = 0, s0 = 0;
            abba(q, 512, 512, arm, s512);
            abba(q, 512, 0, arm, s0);
            const double w = 0.5 * s512 + 0.5 * s0;
            std::printf("CANDIDATE %s k512=%.4fx k0=%.4fx weighted=%.4fx GO=%d\n", arm_name(arm), s512, s0, w,
                        int(w >= 1.12 && s512 >= 1.0 && s0 >= 1.0));
            std::fflush(stdout);
        }
        // Informational: M = 256 (QM = 16 launches only 32 work-groups).
        for (int arm = 1; arm <= 3; ++arm) {
            double s512 = 0, s0 = 0;
            abba(q, 256, 512, arm, s512);
            abba(q, 256, 0, arm, s0);
            std::printf("INFO_M256 %s k512=%.4fx k0=%.4fx\n", arm_name(arm), s512, s0);
            std::fflush(stdout);
        }
    }
    std::printf("GPU %s w21l checks=%d\n", all ? "PASS" : "FAIL", checks);
    if (!all) throw std::runtime_error("accuracy gate");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argc; (void)argv;
    test_cpu();
#else
    bool bench = false, gate = true;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "bench")) bench = true;
        if (!std::strcmp(argv[i], "nogate")) gate = false;
    }
    test_gpu(bench, gate);
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
