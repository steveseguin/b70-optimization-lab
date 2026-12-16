// Wave-21V Track B: standalone Card-5 lossless head-grouped MLA gate.
// --gpu       argument guards, full 0-ULP Cartesian parity, cold-slot ABBA
// --gpu-abba  cold-slot ABBA only (second fresh process)
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_lossless_mla_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using Clock = std::chrono::steady_clock;
constexpr size_t kRingHalfs = size_t(kSwa) * kHeadDim;
constexpr size_t kMaxOut = size_t(512) * kHeads * kHeadDim;
constexpr int kBenchPos = 4096;
constexpr std::array kParityM{1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 256, 512};
constexpr std::array kParityK{0, 1, 37, 511, 512};
constexpr std::array kParityPos{0, 1, 19, 127, 128, 1024, 4096};
constexpr std::array kAbbaM{1, 2, 5, 6, 8, 16, 32, 64, 256, 512};
constexpr std::array kAbbaK{0, 37, 512};

const char* variant_name(LosslessMlaFastVariant variant) {
    switch (variant) {
    case LosslessMlaFastVariant::none: return "NONE";
    case LosslessMlaFastVariant::h4_t8: return "H4_T8";
    case LosslessMlaFastVariant::h8_t8: return "H8_T8";
    case LosslessMlaFastVariant::h16_t16: return "H16_T16";
    case LosslessMlaFastVariant::h16_t24: return "H16_T24";
    case LosslessMlaFastVariant::h16_t32: return "H16_T32";
    }
    return "INVALID";
}

void require_ok(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

uint32_t xorshift(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float random_float(uint32_t& state, float scale) {
    return (float(int32_t(xorshift(state) >> 8) - 8388608) * (scale / 8388608.0f));
}

float edge_float(size_t i, float value) {
    if (i % 509 == 0) return -0.0f;
    if (i % 521 == 0) return std::numeric_limits<float>::denorm_min();
    if (i % 523 == 0) return -std::numeric_limits<float>::denorm_min();
    return value;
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
    ~Device() {
        try { q.wait(); } catch (...) {}
        sycl::free(p, q);
    }
    size_t bytes() const { return n * sizeof(T); }
    void upload(const std::vector<T>& src) {
        require_ok(src.size() >= n, "short host upload");
        if (n) q.memcpy(p, src.data(), bytes()).wait_and_throw();
    }
    std::vector<T> read() const { return read(n); }
    std::vector<T> read(size_t count) const {
        require_ok(count <= n, "device read past allocation");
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
        throw std::runtime_error(what + ": memcmp mismatch at element " + std::to_string(std::min(i, a.size() - 1)));
    }
}

struct ParityBuffers {
    sycl::queue& q;
    Device<float> query, kv, sinks, out_ref, out_fast;
    Device<sycl::half> comp, initial, ring_ref, ring_fast, scratch_ref, scratch_fast;
    Device<int32_t> topk;
    std::vector<sycl::half> initial_host;

    explicit ParityBuffers(sycl::queue& q_) : q(q_),
        query(q_, kMaxOut), kv(q_, size_t(512) * kHeadDim), sinks(q_, kHeads),
        out_ref(q_, kMaxOut), out_fast(q_, kMaxOut),
        comp(q_, size_t(4608) * kCompRowHalfs), initial(q_, kRingHalfs),
        ring_ref(q_, kRingHalfs), ring_fast(q_, kRingHalfs),
        scratch_ref(q_, size_t(512 + kSwa) * kHeadDim),
        scratch_fast(q_, size_t(512 + kSwa) * kHeadDim), topk(q_, size_t(512) * kTopK) {
        uint32_t state = 0x21u;
        initial_host.resize(kRingHalfs);
        for (size_t i = 0; i < initial_host.size(); ++i)
            initial_host[i] = sycl::half(edge_float(i, random_float(state, 2.0f)));
        initial.upload(initial_host);
        std::vector<float> s(kHeads);
        for (size_t i = 0; i < s.size(); ++i) s[i] = edge_float(i, random_float(state, 4.0f));
        sinks.upload(s);
    }

    void verify(int M, int ratio, int k_sel, int pos0, bool fast_rope, int case_index,
                size_t& output_values, size_t& ring_values) {
        const int selected = ratio ? k_sel : 0;
        const int n_comp = selected ? (pos0 + M) / ratio : 0;
        const size_t out_n = size_t(M) * kHeads * kHeadDim;
        uint32_t state = 0x21u + uint32_t(case_index * 131 + M * 17 + ratio * 7 + k_sel + pos0);
        std::vector<float> f(out_n);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 0.375f));
        q.memcpy(query.p, f.data(), out_n * sizeof(float));
        f.resize(size_t(M) * kHeadDim);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 1.5f));
        q.memcpy(kv.p, f.data(), f.size() * sizeof(float));
        std::vector<sycl::half> h(size_t(n_comp) * kCompRowHalfs);
        for (size_t i = 0; i < h.size(); ++i) h[i] = sycl::half(edge_float(i, random_float(state, 1.5f)));
        if (!h.empty()) q.memcpy(comp.p, h.data(), h.size() * sizeof(sycl::half));
        std::vector<int32_t> ids(size_t(M) * selected);
        for (int m = 0; m < M; ++m) {
            const int visible = ratio ? (pos0 + m + 1) / ratio : 0;
            for (int j = 0; j < selected; ++j) {
                int id = -1;
                switch (j & 7) {
                case 0: case 1: case 4:
                    id = visible ? int((uint32_t(j * 37 + m * 11) % uint32_t(visible))) : -1;
                    break;
                case 2: id = -1; break;
                case 3: id = visible + 3; break;
                case 5: id = n_comp + 7; break;
                case 6: id = j && visible ? ids[size_t(m) * selected + j - 1] : -1; break;
                case 7: id = visible ? visible - 1 : -1; break;
                }
                ids[size_t(m) * selected + j] = id;
            }
        }
        if (!ids.empty()) q.memcpy(topk.p, ids.data(), ids.size() * sizeof(int32_t));
        q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
        q.memset(out_ref.p, 0xa5, out_n * sizeof(float));
        RawWindowCache ref_cache{ring_ref.p, kRingHalfs * sizeof(sycl::half)};
        attend_and_update_window(q, ref_cache, query.p, kv.p, sinks.p, comp.p, topk.p,
                                 k_sel, pos0, M, ratio, scratch_ref.p, out_ref.p, fast_rope);
        const std::string label = "M=" + std::to_string(M) + " ratio=" + std::to_string(ratio) +
                                  " k=" + std::to_string(k_sel) + " pos=" + std::to_string(pos0) +
                                  " fast_rope=" + std::to_string(fast_rope);
        const auto default_variant = select_lossless_mla_fast_variant(M, ratio, k_sel);
        if (default_variant == LosslessMlaFastVariant::none) {
            q.memcpy(ring_fast.p, initial.p, kRingHalfs * sizeof(sycl::half));
            q.memset(out_fast.p, 0x5a, out_n * sizeof(float));
            RawWindowCache fast_cache{ring_fast.p, kRingHalfs * sizeof(sycl::half)};
            const bool launched = try_launch_attend_and_update_window_lossless_fast(
                q, fast_cache, query.p, kv.p, sinks.p, comp.p, topk.p, k_sel, pos0, M, ratio,
                scratch_fast.p, out_fast.p, fast_rope);
            require_ok(!launched, label + ": gated fast path launched");
            const auto untouched = out_fast.read(out_n);
            for (size_t i = 0; i < out_n; ++i) {
                uint32_t bits;
                std::memcpy(&bits, &untouched[i], sizeof(bits));
                require_ok(bits == 0x5a5a5a5au, label + ": gated fast path wrote attn_out index=" +
                           std::to_string(i) + " bits=" + std::to_string(bits));
            }
            exact(initial_host, ring_fast.read(), label + ": gated fast path wrote ring");
        }
        auto run_variant = [&](auto hc, auto tc, LosslessMlaFastVariant variant) {
            constexpr int H = decltype(hc)::value, T = decltype(tc)::value;
            q.memcpy(ring_fast.p, initial.p, kRingHalfs * sizeof(sycl::half));
            q.memset(out_fast.p, 0x5a, out_n * sizeof(float));
            RawWindowCache fast_cache{ring_fast.p, kRingHalfs * sizeof(sycl::half)};
            if (default_variant == variant) {
                const bool launched = try_launch_attend_and_update_window_lossless_fast(
                    q, fast_cache, query.p, kv.p, sinks.p, comp.p, topk.p, k_sel, pos0, M, ratio,
                    scratch_fast.p, out_fast.p, fast_rope);
                require_ok(launched, label + ": selected fast launch declined");
            } else {
                detail::launch_lossless_mla_fast_hgroup<H, T>(
                    q, fast_cache, query.p, kv.p, sinks.p, comp.p, topk.p, k_sel, pos0, M, ratio,
                    scratch_fast.p, out_fast.p);
            }
            const std::string variant_label = label + " variant=" + variant_name(variant);
            exact(out_ref.read(out_n), out_fast.read(out_n), variant_label + " attn_out");
            exact(ring_ref.read(), ring_fast.read(), variant_label + " raw_cache.ring_f16");
            output_values += out_n;
            ring_values += kRingHalfs;
        };
        const bool legacy_parity = M != 512 && (k_sel == 0 || k_sel == 37 || k_sel == 512) &&
            (pos0 == 0 || pos0 == 19 || pos0 == 127 || pos0 == 1024 || pos0 == 4096);
        if (legacy_parity) {
            run_variant(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{},
                        LosslessMlaFastVariant::h4_t8);
            run_variant(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                        LosslessMlaFastVariant::h8_t8);
            run_variant(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                        LosslessMlaFastVariant::h16_t16);
            run_variant(std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{},
                        LosslessMlaFastVariant::h16_t32);
        }
        run_variant(std::integral_constant<int, 16>{}, std::integral_constant<int, 24>{},
                    LosslessMlaFastVariant::h16_t24);
    }
};

void guards(sycl::queue& q, ParityBuffers& b, int& checks) {
    auto expect_throw = [&](auto&& fn, const char* what) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        require_ok(threw, what);
        ++checks;
    };
    auto call = [&](int M, int ratio, int k_sel, const float* query = nullptr) {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        return try_launch_attend_and_update_window_lossless_fast(
            q, cache, query ? query : b.query.p, b.kv.p, b.sinks.p, b.comp.p, b.topk.p,
            k_sel, 0, M, ratio, b.scratch_fast.p, b.out_fast.p);
    };
    require_ok(!call(513, 1, 0), "M=513 must return false");
    ++checks;
    const bool decode_launched = call(1, 1, 0);
    require_ok(decode_launched == (select_lossless_mla_fast_variant(1, 1, 0) != LosslessMlaFastVariant::none),
               "decode M=1 dispatch mismatch");
    ++checks;
    expect_throw([&] { (void)call(0, 1, 0); }, "M=0 accepted");
    expect_throw([&] { (void)call(1, 3, 0); }, "ratio=3 accepted");
    expect_throw([&] { (void)call(1, 1, 513); }, "k_sel=513 accepted");
    expect_throw([&] {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        (void)try_launch_attend_and_update_window_lossless_fast(
            q, cache, nullptr, b.kv.p, b.sinks.p, b.comp.p, b.topk.p, 512, 0, 64, 1,
            b.scratch_fast.p, b.out_fast.p);
    }, "null query buffer accepted");
    expect_throw([&] {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        (void)try_launch_attend_and_update_window_lossless_fast(
            q, cache, b.query.p, b.kv.p, b.sinks.p, b.comp.p, b.topk.p, 512, 0, 64, 1,
            b.scratch_fast.p, b.query.p);
    }, "overlapping output accepted");
    sycl::queue ooo(q.get_device());
    expect_throw([&] {
        RawWindowCache cache{b.ring_fast.p, kRingHalfs * sizeof(sycl::half)};
        (void)try_launch_attend_and_update_window_lossless_fast(
            ooo, cache, b.query.p, b.kv.p, b.sinks.p, b.comp.p, b.topk.p, 0, 0, 1, 1,
            b.scratch_fast.p, b.out_fast.p);
    }, "out-of-order queue accepted");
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
        comp(q_, size_t(k_ ? kBenchPos + M_ : 1) * kCompRowHalfs), initial(q_, kRingHalfs),
        ring_a(q_, kRingHalfs), ring_b(q_, kRingHalfs),
        scratch_a(q_, size_t(M_ + kSwa) * kHeadDim), scratch_b(q_, size_t(M_ + kSwa) * kHeadDim),
        topk(q_, size_t(M_) * k_) {
        uint32_t state = 0x21abu + uint32_t(M_ * 31 + slot * 1009);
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
        for (int m = 0; m < M; ++m) {
            const int visible = (kBenchPos + m + 1) / ratio;
            for (int j = 0; j < k_sel; ++j)
                ids[size_t(m) * k_sel + j] = int((uint32_t(j * 37 + m * 11) % uint32_t(visible)));
        }
        topk.upload(ids);
    }

    void reset(bool fast) {
        q.memcpy(fast ? ring_b.p : ring_a.p, initial.p, kRingHalfs * sizeof(sycl::half));
    }
    void base() {
        RawWindowCache cache{ring_a.p, kRingHalfs * sizeof(sycl::half)};
        attend_and_update_window(q, cache, query.p, kv.p, sinks.p, comp.p, topk.p, k_sel,
                                 kBenchPos, M, ratio, scratch_a.p, out_a.p, true);
    }
    template<int H, int T>
    void fast() {
        RawWindowCache cache{ring_b.p, kRingHalfs * sizeof(sycl::half)};
        detail::launch_lossless_mla_fast_hgroup<H, T>(q, cache, query.p, kv.p, sinks.p, comp.p, topk.p,
            k_sel, kBenchPos, M, ratio, scratch_b.p, out_b.p);
    }
    void verify() const {
        const auto a = out_a.read(), b = out_b.read();
        exact(a, b, "ABBA attn_out M=" + std::to_string(M));
        const auto ra = ring_a.read(), rb = ring_b.read();
        exact(ra, rb, "ABBA ring M=" + std::to_string(M));
    }
};

template<int H, int T>
void abba_variant(sycl::queue& q, int M, int k_sel, int ratio, int slots, const char* name, int& exact_slots) {
    std::vector<std::unique_ptr<BenchSlot>> ws;
    for (int s = 0; s < slots; ++s) ws.emplace_back(std::make_unique<BenchSlot>(q, M, k_sel, ratio, s));
    auto sample_base = [&] {
        for (auto& w : ws) w->reset(false);
        q.wait_and_throw();
        const auto begin = Clock::now();
        for (auto& w : ws) w->base();
        q.wait_and_throw();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    };
    auto sample_fast = [&] {
        for (auto& w : ws) w->reset(true);
        q.wait_and_throw();
        const auto begin = Clock::now();
        for (auto& w : ws) w->fast<H, T>();
        q.wait_and_throw();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    };
    (void)sample_base();
    (void)sample_fast();
    for (int rep = 0; rep < 3; ++rep) {
        const long long a1 = sample_base(), b1 = sample_fast(), b2 = sample_fast(), a2 = sample_base();
        std::printf("ABBA M=%d ratio=%d k=%d variant=%s slots=%d rep=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld\n",
                    M, ratio, k_sel, name, slots, rep, a1, b1, b2, a2);
        std::fflush(stdout);
    }
    for (auto& w : ws) {
        w->verify();
        ++exact_slots;
    }
}

void gpu_main(bool parity, bool tail = false) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require_ok(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
               dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
               "expected Card 5 B70 (e3)");
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require_ok(free_bytes >= (6ull << 30), "less than 6 GiB free on Card 5");
    std::printf("Card 5 PCI %s free_GiB=%.1f\n", pci.c_str(), double(free_bytes) / double(1ull << 30));
    sycl::queue q(dev, sycl::property::queue::in_order{});
    if (parity) {
        ParityBuffers buffers(q);
        int guard_checks = 0;
        guards(q, buffers, guard_checks);
        size_t cases = 0, output_values = 0, ring_values = 0;
        for (int M : kParityM) {
            if (tail ? M != 512 : M == 512) continue;
            for (int ratio : {0, 1, 2}) {
                for (int k_sel : kParityK) {
                    for (int pos0 : kParityPos) {
                        buffers.verify(M, ratio, k_sel, pos0, (cases & 1) == 0, int(cases),
                                       output_values, ring_values);
                        ++cases;
                    }
                }
            }
            std::printf("PARITY_PROGRESS M=%d cases=%zu exact=1\n", M, cases);
            std::fflush(stdout);
        }
        std::printf("GPU parity_cases=%zu exact_cases=%zu output_values=%zu ring_values=%zu guards=%d failures=0\n",
                    cases, cases + (tail ? 0 : 4 * (kParityM.size() - 1) * 3 * 3 * 5), output_values,
                    ring_values, guard_checks);
        std::fflush(stdout);
        return;
    }
    int exact_slots = 0;
    for (int M : kAbbaM) {
        const int slots = M < 32 ? 16 : 4;
        for (int ratio : {1, 2}) {
            for (int k_sel : kAbbaK) {
                std::printf("DEFAULT M=%d ratio=%d k=%d variant=%s\n", M, ratio, k_sel,
                            variant_name(select_lossless_mla_fast_variant(M, ratio, k_sel)));
                abba_variant<8, 8>(q, M, k_sel, ratio, slots, "H8_T8", exact_slots);
                abba_variant<16, 24>(q, M, k_sel, ratio, slots, "H16_T24", exact_slots);
            }
        }
    }
    std::printf("ABBA_DONE variants=2 exact_slots=%d failures=0\n", exact_slots);
}

} // namespace

int main(int argc, char** argv) try {
    require_ok(argc == 2 && (!std::strcmp(argv[1], "--gpu") || !std::strcmp(argv[1], "--gpu-tail") ||
               !std::strcmp(argv[1], "--gpu-abba")),
               "usage: test_dsv41_w21u_lossless_mla_gpu --gpu | --gpu-tail | --gpu-abba");
    gpu_main(std::strcmp(argv[1], "--gpu-abba") != 0, !std::strcmp(argv[1], "--gpu-tail"));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
