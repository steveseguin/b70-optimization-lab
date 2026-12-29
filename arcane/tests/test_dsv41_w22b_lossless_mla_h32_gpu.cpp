// Wave-22B Track A: standalone Card-4 gate for lossless DSV41 MLA H32_T24_WG512 and the unlocked
// (ratio 0, k_sel < 512, M = 8..31) cells.
// --gpu --run=N              argument guards, 0-ULP parity vs attend_and_update_window, cold-DRAM ABBA
// --gpu --abba-only --run=N  cold-DRAM ABBA only (second fresh process)
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_dsv41_attn.hpp"
#endif
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_lossless_mla_fast.hpp"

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

#ifdef B70_SHARED_HOST_ONLY
int main() {
    using namespace b70::dsv41_attn;
    auto check = [](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            std::exit(1);
        }
    };
    size_t checks = 0;
    auto req = [&](bool ok, const char* msg) { ++checks; check(ok, msg); };

    for (int ratio : {0, 1, 2}) {
        for (int k : {0, 1, 128, 256, 511, 512}) {
            for (int m : {-1, 0, 1, 7, 8, 15, 513})
                req(select_lossless_mla_fast_variant_w22b(m, ratio, k) == LosslessMlaW22BVariant::none, "none M");
            for (int m : {16, 17, 23})
                req(select_lossless_mla_fast_variant_w22b(m, ratio, k) == LosslessMlaW22BVariant::h8_t8, "h8_t8");
            for (int m : {24, 31, 32, 256, 512})
                req(select_lossless_mla_fast_variant_w22b(m, ratio, k) == LosslessMlaW22BVariant::h16_t24, "h16_t24");
            req(select_lossless_mla_fast_variant_w22b(256, ratio, k) != LosslessMlaW22BVariant::h32_t24_wg512,
                "h32 never selected");
        }
    }
    req(select_lossless_mla_fast_variant_w22b(64, -1, 512) == LosslessMlaW22BVariant::none, "ratio < 0");
    req(select_lossless_mla_fast_variant_w22b(64, 3, 512) == LosslessMlaW22BVariant::none, "ratio > 2");
    req(select_lossless_mla_fast_variant_w22b(64, 1, -1) == LosslessMlaW22BVariant::none, "k < 0");
    req(select_lossless_mla_fast_variant_w22b(64, 1, 513) == LosslessMlaW22BVariant::none, "k > 512");

    req(select_lossless_mla_fast_dispatch(32, 0, 0, true) == LosslessMlaW22BVariant::h16_t24, "dispatch w22b on");
    req(select_lossless_mla_fast_dispatch(32, 0, 0, false) == LosslessMlaW22BVariant::none, "dispatch w21x r0");
    req(select_lossless_mla_fast_dispatch(32, 2, 256, false) == LosslessMlaW22BVariant::none, "dispatch w21x k256");
    req(select_lossless_mla_fast_dispatch(32, 2, 512, false) == LosslessMlaW22BVariant::h16_t24, "dispatch w21x k512");

    unsetenv("B70_DSV41_LOSSLESS_MLA_W22B");
    req(lossless_mla_w22b_enabled(b70::kernel_plan::dsv41_plan()), "env unset -> true");
    setenv("B70_DSV41_LOSSLESS_MLA_W22B", "0", 1);
    req(!lossless_mla_w22b_enabled(b70::kernel_plan::dsv41_plan()), "env 0 -> false");
    setenv("B70_DSV41_LOSSLESS_MLA_W22B", "1", 1);
    req(lossless_mla_w22b_enabled(b70::kernel_plan::dsv41_plan()), "env 1 -> true");
    unsetenv("B70_DSV41_LOSSLESS_MLA_W22B");

    alignas(16) unsigned char qbuf[16]{};
    alignas(16) unsigned char cbuf[16]{};
    req(!try_launch_attend_and_update_window_lossless_fast(
            *reinterpret_cast<sycl::queue*>(qbuf), *reinterpret_cast<RawWindowCache*>(cbuf), nullptr, nullptr,
            nullptr, nullptr, nullptr, 512, 0, 32, 2, nullptr, nullptr, true),
        "host stub returns false");
    std::printf("CPU W22B MLA host checks=%zu failures=0\n", checks);
    return 0;
}
#else

namespace {
using namespace b70::dsv41_attn;
using Clock = std::chrono::steady_clock;
constexpr size_t kRingHalfs = size_t(kSwa) * kHeadDim;
constexpr size_t kMaxOut = size_t(512) * kHeads * kHeadDim;
constexpr int kBenchPos = 4096;
constexpr size_t kFlushBytes = size_t(256) << 20;
constexpr std::array kParityM{1, 8, 9, 16, 24, 31, 32, 256, 512};
constexpr std::array kParityK{0, 37, 128, 256, 511, 512};
constexpr std::array kParityPos{0, 19, 127, 4096};
constexpr std::array kAbbaM{8, 16, 24, 32, 256, 512};
constexpr std::array kAbbaK{0, 128, 256, 512};

enum class Arm { ref, h8_t8, h16_t24, h32_wg512 };
const char* arm_name(Arm a) {
    switch (a) {
    case Arm::ref: return "REF";
    case Arm::h8_t8: return "H8_T8";
    case Arm::h16_t24: return "H16_T24";
    case Arm::h32_wg512: return "H32_T24_WG512";
    }
    return "INVALID";
}
const char* w22b_name(LosslessMlaW22BVariant v) {
    switch (v) {
    case LosslessMlaW22BVariant::none: return "NONE";
    case LosslessMlaW22BVariant::h8_t8: return "H8_T8";
    case LosslessMlaW22BVariant::h16_t24: return "H16_T24";
    case LosslessMlaW22BVariant::h32_t24_wg512: return "H32_T24_WG512";
    }
    return "INVALID";
}

void require_ok(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
float random_float(uint32_t& s, float scale) { return float(int32_t(xorshift(s) >> 8) - 8388608) * (scale / 8388608.0f); }
float edge_float(size_t i, float v) {
    if (i % 509 == 0) return -0.0f;
    if (i % 521 == 0) return std::numeric_limits<float>::denorm_min();
    if (i % 523 == 0) return -std::numeric_limits<float>::denorm_min();
    return v;
}

template<class T>
struct Device {
    sycl::queue& q;
    size_t n;
    T* p;
    Device(sycl::queue& q_, size_t count) : q(q_), n(count),
        p(sycl::aligned_alloc_device<T>(256, std::max<size_t>(count, 1), q_)) {
        require_ok(p != nullptr, "device allocation failed");
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { try { q.wait(); } catch (...) {} sycl::free(p, q); }
    void upload(const std::vector<T>& src) {
        require_ok(src.size() >= n, "short upload");
        if (n) q.memcpy(p, src.data(), n * sizeof(T)).wait_and_throw();
    }
    std::vector<T> read(size_t count) const {
        require_ok(count <= n, "read past allocation");
        std::vector<T> dst(count);
        if (count) q.memcpy(dst.data(), p, count * sizeof(T)).wait_and_throw();
        return dst;
    }
};

template<class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    require_ok(a.size() == b.size(), what + ": size mismatch");
    if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T))) {
        size_t i = 0;
        while (i < a.size() && !std::memcmp(&a[i], &b[i], sizeof(T))) ++i;
        throw std::runtime_error(what + ": memcmp mismatch at element " + std::to_string(i));
    }
}

void launch_arm(Arm arm, sycl::queue& q, RawWindowCache& cache, const float* query, const float* kv,
                const float* sinks, const sycl::half* comp, const int32_t* topk, int k_sel, int pos0, int M,
                int ratio, sycl::half* scratch, float* out) {
    switch (arm) {
    case Arm::ref:
        attend_and_update_window(q, cache, query, kv, sinks, comp, topk, k_sel, pos0, M, ratio, scratch, out, true);
        break;
    case Arm::h8_t8:
        detail::launch_lossless_mla_fast_hgroup<8, 8>(q, cache, query, kv, sinks, comp, topk, k_sel, pos0, M, ratio,
                                                      scratch, out);
        break;
    case Arm::h16_t24:
        detail::launch_lossless_mla_fast_hgroup<16, 24>(q, cache, query, kv, sinks, comp, topk, k_sel, pos0, M,
                                                        ratio, scratch, out);
        break;
    case Arm::h32_wg512:
        detail::launch_lossless_mla_fast_h32_wg512(q, cache, query, kv, sinks, comp, topk, k_sel, pos0, M, ratio,
                                                   scratch, out);
        break;
    }
}

struct ParityBuffers {
    sycl::queue& q;
    Device<float> query, kv, sinks, out_ref, out_fast;
    Device<sycl::half> comp, initial, ring_ref, ring_fast, scratch_ref, scratch_fast;
    Device<int32_t> topk;
    std::vector<sycl::half> initial_host;
    size_t cases = 0, exact_cases = 0, output_values = 0, ring_values = 0, try_launches = 0, declines = 0;

    explicit ParityBuffers(sycl::queue& q_) : q(q_),
        query(q_, kMaxOut), kv(q_, size_t(512) * kHeadDim), sinks(q_, kHeads), out_ref(q_, kMaxOut),
        out_fast(q_, kMaxOut), comp(q_, size_t(4608) * kCompRowHalfs), initial(q_, kRingHalfs),
        ring_ref(q_, kRingHalfs), ring_fast(q_, kRingHalfs), scratch_ref(q_, size_t(512 + kSwa) * kHeadDim),
        scratch_fast(q_, size_t(512 + kSwa) * kHeadDim), topk(q_, size_t(512) * kTopK) {
        uint32_t state = 0x22bu;
        initial_host.resize(kRingHalfs);
        for (size_t i = 0; i < initial_host.size(); ++i)
            initial_host[i] = sycl::half(edge_float(i, random_float(state, 2.0f)));
        initial.upload(initial_host);
        std::vector<float> s(kHeads);
        for (size_t i = 0; i < s.size(); ++i) s[i] = edge_float(i, random_float(state, 4.0f));
        sinks.upload(s);
    }

    void verify(int M, int ratio, int k_sel, int pos0) {
        const int selected = ratio ? k_sel : 0;
        const int n_comp = selected ? (pos0 + M) / ratio : 0;
        const size_t out_n = size_t(M) * kHeads * kHeadDim;
        uint32_t state = 0x22bu + uint32_t(cases * 131 + M * 17 + ratio * 7 + k_sel + pos0);
        std::vector<float> f(out_n);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 0.375f));
        q.memcpy(query.p, f.data(), out_n * sizeof(float)).wait();
        f.resize(size_t(M) * kHeadDim);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 1.5f));
        q.memcpy(kv.p, f.data(), f.size() * sizeof(float)).wait();
        std::vector<sycl::half> h(size_t(n_comp) * kCompRowHalfs);
        for (size_t i = 0; i < h.size(); ++i) h[i] = sycl::half(edge_float(i, random_float(state, 1.5f)));
        if (!h.empty()) q.memcpy(comp.p, h.data(), h.size() * sizeof(sycl::half)).wait();
        std::vector<int32_t> ids(size_t(M) * selected);
        for (int m = 0; m < M; ++m) {
            const int visible = ratio ? (pos0 + m + 1) / ratio : 0;
            for (int j = 0; j < selected; ++j) {
                int id = -1;
                switch (j & 7) {
                case 0: case 1: case 4: id = visible ? int(uint32_t(j * 37 + m * 11) % uint32_t(visible)) : -1; break;
                case 2: id = -1; break;
                case 3: id = visible + 3; break;
                case 5: id = n_comp + 7; break;
                case 6: id = j && visible ? ids[size_t(m) * selected + j - 1] : -1; break;
                case 7: id = visible ? visible - 1 : -1; break;
                }
                ids[size_t(m) * selected + j] = id;
            }
        }
        if (!ids.empty()) q.memcpy(topk.p, ids.data(), ids.size() * sizeof(int32_t)).wait();
        // ratio == 0 passes null comp/topk exactly as deepseek41_graph.hpp does.
        const sycl::half* comp_p = ratio ? comp.p : nullptr;
        const int32_t* topk_p = ratio ? topk.p : nullptr;
        q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
        q.memset(out_ref.p, 0xa5, out_n * sizeof(float));
        RawWindowCache ref_cache{ring_ref.p, kRingHalfs * sizeof(sycl::half)};
        launch_arm(Arm::ref, q, ref_cache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, M, ratio,
                   scratch_ref.p, out_ref.p);
        const auto want_out = out_ref.read(out_n);
        const auto want_ring = ring_ref.read(kRingHalfs);
        const std::string label = "M=" + std::to_string(M) + " ratio=" + std::to_string(ratio) + " k=" +
                                  std::to_string(k_sel) + " pos=" + std::to_string(pos0);
        auto check = [&](const std::string& what) {
            exact(want_out, out_fast.read(out_n), label + " " + what + " attn_out");
            exact(want_ring, ring_fast.read(kRingHalfs), label + " " + what + " raw_cache.ring_f16");
            ++exact_cases;
            output_values += out_n;
            ring_values += kRingHalfs;
        };
        for (Arm arm : {Arm::h8_t8, Arm::h16_t24, Arm::h32_wg512}) {
            q.memcpy(ring_fast.p, initial.p, kRingHalfs * sizeof(sycl::half));
            q.memset(out_fast.p, 0x5a, out_n * sizeof(float));
            RawWindowCache cache{ring_fast.p, kRingHalfs * sizeof(sycl::half)};
            launch_arm(arm, q, cache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, M, ratio,
                       scratch_fast.p, out_fast.p);
            check(arm_name(arm));
        }
        // Production entry point under both switch settings.
        for (bool w22b : {true, false}) {
            setenv("B70_DSV41_LOSSLESS_MLA_W22B", w22b ? "1" : "0", 1);
            const auto want = select_lossless_mla_fast_dispatch(M, ratio, k_sel, w22b);
            q.memcpy(ring_fast.p, initial.p, kRingHalfs * sizeof(sycl::half));
            q.memset(out_fast.p, 0x5a, out_n * sizeof(float));
            RawWindowCache cache{ring_fast.p, kRingHalfs * sizeof(sycl::half)};
            const bool launched = try_launch_attend_and_update_window_lossless_fast(
                q, cache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, M, ratio, scratch_fast.p,
                out_fast.p, true, b70::kernel_plan::dsv41_plan());
            require_ok(launched == (want != LosslessMlaW22BVariant::none),
                       label + ": try_launch disagrees with dispatch table w22b=" + std::to_string(w22b));
            if (launched) {
                check(std::string("try_launch_w22b=") + (w22b ? "1" : "0"));
                ++try_launches;
            } else {
                const auto untouched = out_fast.read(out_n);
                for (size_t i = 0; i < out_n; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &untouched[i], sizeof(bits));
                    require_ok(bits == 0x5a5a5a5au, label + ": declined fast path wrote attn_out");
                }
                exact(initial_host, ring_fast.read(kRingHalfs), label + ": declined fast path wrote ring");
                ++declines;
            }
        }
        setenv("B70_DSV41_LOSSLESS_MLA_W22B", "1", 1);
        ++cases;
    }
};

void guards(sycl::queue& q, ParityBuffers& b, int& checks) {
    auto expect_throw = [&](auto&& fn, const char* what) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        require_ok(threw, what);
        ++checks;
    };
    auto call = [&](int M, int ratio, int k_sel, const sycl::half* comp, const int32_t* topk) {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        return try_launch_attend_and_update_window_lossless_fast(
            q, cache, b.query.p, b.kv.p, b.sinks.p, comp, topk, k_sel, 0, M, ratio, b.scratch_fast.p, b.out_fast.p,
            true, b70::kernel_plan::dsv41_plan());
    };
    require_ok(!call(513, 1, 0, b.comp.p, b.topk.p), "M=513 must return false");
    ++checks;
    expect_throw([&] { (void)call(0, 1, 0, b.comp.p, b.topk.p); }, "M=0 accepted");
    expect_throw([&] { (void)call(8, 3, 0, b.comp.p, b.topk.p); }, "ratio=3 accepted");
    expect_throw([&] { (void)call(8, 1, 513, b.comp.p, b.topk.p); }, "k_sel=513 accepted");
    expect_throw([&] { (void)call(8, 1, -1, b.comp.p, b.topk.p); }, "k_sel=-1 accepted");
    expect_throw([&] { (void)call(64, 1, 512, b.comp.p, nullptr); }, "null topk with selected > 0 accepted");
    expect_throw([&] {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        (void)try_launch_attend_and_update_window_lossless_fast(q, cache, b.query.p, b.kv.p, b.sinks.p, b.comp.p,
            b.topk.p, 512, 0, 64, 1, b.scratch_fast.p, b.query.p);
    }, "overlapping output accepted");
    sycl::queue ooo(q.get_device());
    expect_throw([&] {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        (void)try_launch_attend_and_update_window_lossless_fast(ooo, cache, b.query.p, b.kv.p, b.sinks.p, nullptr,
            nullptr, 0, 0, 64, 0, b.scratch_fast.p, b.out_fast.p);
    }, "out-of-order queue accepted");
    // ratio == 0 with null comp/topk is the production call shape: must not throw.
    (void)call(64, 0, 0, nullptr, nullptr);
    ++checks;
    q.wait_and_throw();
    std::printf("GUARDS checks=%d failures=0\n", checks);
}

struct BenchSlot {
    sycl::queue& q;
    int M, k_sel, ratio;
    Device<float> query, kv, sinks, out_a, out_b;
    Device<sycl::half> comp, initial, ring_a, ring_b, scratch_a, scratch_b;
    Device<int32_t> topk;

    BenchSlot(sycl::queue& q_, int M_, int k_, int ratio_, int slot) : q(q_), M(M_), k_sel(k_), ratio(ratio_),
        query(q_, size_t(M_) * kHeads * kHeadDim), kv(q_, size_t(M_) * kHeadDim), sinks(q_, kHeads),
        out_a(q_, size_t(M_) * kHeads * kHeadDim), out_b(q_, size_t(M_) * kHeads * kHeadDim),
        comp(q_, size_t(ratio_ && k_ ? kBenchPos + M_ : 1) * kCompRowHalfs), initial(q_, kRingHalfs),
        ring_a(q_, kRingHalfs), ring_b(q_, kRingHalfs), scratch_a(q_, size_t(M_ + kSwa) * kHeadDim),
        scratch_b(q_, size_t(M_ + kSwa) * kHeadDim), topk(q_, size_t(M_) * (ratio_ ? k_ : 0)) {
        uint32_t state = 0x22b5u + uint32_t(M_ * 31 + slot * 1009 + ratio_ * 7 + k_);
        std::vector<float> f(query.n);
        for (float& x : f) x = random_float(state, 0.375f);
        query.upload(f);
        f.resize(kv.n);
        for (float& x : f) x = random_float(state, 1.5f);
        kv.upload(f);
        f.resize(kHeads);
        for (float& x : f) x = random_float(state, 4.0f);
        sinks.upload(f);
        std::vector<sycl::half> h(comp.n);
        for (auto& x : h) x = sycl::half(random_float(state, 1.5f));
        comp.upload(h);
        h.resize(kRingHalfs);
        for (auto& x : h) x = sycl::half(random_float(state, 2.0f));
        initial.upload(h);
        std::vector<int32_t> ids(topk.n);
        const int sel = ratio ? k_sel : 0;
        for (int m = 0; m < M && sel; ++m) {
            const int visible = (kBenchPos + m + 1) / ratio;
            for (int j = 0; j < sel; ++j) ids[size_t(m) * sel + j] = int(uint32_t(j * 37 + m * 11) % uint32_t(visible));
        }
        topk.upload(ids);
    }
    void reset(bool b) { q.memcpy(b ? ring_b.p : ring_a.p, initial.p, kRingHalfs * sizeof(sycl::half)); }
    void run(Arm arm, bool b) {
        RawWindowCache cache{b ? ring_b.p : ring_a.p, kRingHalfs * sizeof(sycl::half)};
        launch_arm(arm, q, cache, query.p, kv.p, sinks.p, ratio ? comp.p : nullptr, ratio ? topk.p : nullptr, k_sel,
                   kBenchPos, M, ratio, b ? scratch_b.p : scratch_a.p, b ? out_b.p : out_a.p);
    }
    void verify(const std::string& label) const {
        const size_t n = size_t(M) * kHeads * kHeadDim;
        exact(out_a.read(n), out_b.read(n), label + " attn_out");
        exact(ring_a.read(kRingHalfs), ring_b.read(kRingHalfs), label + " ring");
    }
};

struct Flusher {
    sycl::queue& q;
    Device<uint8_t> buf;
    int phase = 0;
    explicit Flusher(sycl::queue& q_) : q(q_), buf(q_, kFlushBytes) {}
    // Write a 256 MiB segment (> the B70 L2) so every timed sample starts from cold DRAM.
    void flush() { q.memset(buf.p, (phase++ & 1) ? 0x3c : 0xc3, kFlushBytes).wait_and_throw(); }
};

void abba(sycl::queue& q, Flusher& fl, int run, int M, int k_sel, int ratio, Arm base, Arm arm, int& exact_slots) {
    const int slots = M < 32 ? 16 : M < 256 ? 4 : 2;
    std::vector<std::unique_ptr<BenchSlot>> ws;
    for (int s = 0; s < slots; ++s) ws.emplace_back(std::make_unique<BenchSlot>(q, M, k_sel, ratio, s));
    auto sample = [&](bool b) {
        for (auto& w : ws) w->reset(b);
        fl.flush();
        q.wait_and_throw();
        const auto begin = Clock::now();
        for (auto& w : ws) w->run(b ? arm : base, b);
        q.wait_and_throw();
        return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    };
    (void)sample(false);
    (void)sample(true);
    for (int rep = 0; rep < 3; ++rep) {
        const long long a1 = sample(false), b1 = sample(true), b2 = sample(true), a2 = sample(false);
        std::printf("ABBA run=%d M=%d ratio=%d k=%d base=%s arm=%s slots=%d rep=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld "
                    "A2_ns=%lld\n", run, M, ratio, k_sel, arm_name(base), arm_name(arm), slots, rep, a1, b1, b2, a2);
        std::fflush(stdout);
    }
    for (auto& w : ws) {
        w->verify(std::string("ABBA M=") + std::to_string(M) + " ratio=" + std::to_string(ratio) + " k=" +
                  std::to_string(k_sel) + " " + arm_name(base) + " vs " + arm_name(arm));
        ++exact_slots;
    }
}

void gpu_main(bool parity, int run) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require_ok(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
               dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
               "expected Card 4 B70 (a3), got " + pci);
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require_ok(free_bytes >= (6ull << 30), "less than 6 GiB free on Card 4");
    std::printf("Card 4 PCI %s free_GiB=%.1f run=%d\n", pci.c_str(), double(free_bytes) / double(1ull << 30), run);
    sycl::queue q(dev, sycl::property::queue::in_order{});
    if (parity) {
        ParityBuffers b(q);
        int guard_checks = 0;
        guards(q, b, guard_checks);
        for (int M : kParityM) {
            for (int ratio : {0, 1, 2})
                for (int k_sel : kParityK)
                    for (int pos0 : kParityPos) b.verify(M, ratio, k_sel, pos0);
            std::printf("PARITY_PROGRESS M=%d cases=%zu exact=1\n", M, b.cases);
            std::fflush(stdout);
        }
        std::printf("GPU parity_cases=%zu exact_cases=%zu output_values=%zu ring_values=%zu try_launches=%zu "
                    "declines=%zu guards=%d failures=0\n", b.cases, b.exact_cases, b.output_values, b.ring_values,
                    b.try_launches, b.declines, guard_checks);
        std::fflush(stdout);
    }
    Flusher fl(q);
    int exact_slots = 0, cells = 0;
    for (int ratio : {0, 1, 2}) {
        for (int k_sel : kAbbaK) {
            for (int M : kAbbaM) {
                std::printf("DEFAULT M=%d ratio=%d k=%d w22b=%s w21x=%s\n", M, ratio, k_sel,
                            w22b_name(select_lossless_mla_fast_dispatch(M, ratio, k_sel, true)),
                            w22b_name(select_lossless_mla_fast_dispatch(M, ratio, k_sel, false)));
                if (ratio == 0 && k_sel != 0) {
                    std::printf("SKIPPED ABBA M=%d ratio=0 k=%d: identical workload to k=0 (selected=0)\n", M, k_sel);
                    continue;
                }
                for (Arm arm : {Arm::h8_t8, Arm::h16_t24, Arm::h32_wg512})
                    abba(q, fl, run, M, k_sel, ratio, Arm::ref, arm, exact_slots);
                if (M >= 32) abba(q, fl, run, M, k_sel, ratio, Arm::h16_t24, Arm::h32_wg512, exact_slots);
                ++cells;
            }
        }
    }
    std::printf("ABBA_DONE run=%d cells=%d exact_slots=%d failures=0\n", run, cells, exact_slots);
}

} // namespace

int main(int argc, char** argv) try {
    bool gpu = false, abba_only = false;
    int run = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--gpu")) gpu = true;
        else if (!std::strcmp(argv[i], "--abba-only")) abba_only = true;
        else if (!std::strncmp(argv[i], "--run=", 6)) run = std::atoi(argv[i] + 6);
        else throw std::runtime_error(std::string("unknown argument ") + argv[i]);
    }
    require_ok(gpu && run >= 1, "usage: test_dsv41_w22b_lossless_mla_h32_gpu --gpu [--abba-only] --run=N");
    gpu_main(!abba_only, run);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
#endif
