// Wave-22I Track A gate: 0-ULP Dsv41LosslessMlaH16V3Kernel (register-resident logits, zero spill/PTMB).
//
//   (host-only, -DB70_SHARED_HOST_ONLY=1)   policy, env toggle B70_DSV41_LOSSLESS_MLA_W22I checks
//   --parity                                 618 cases memcmp == 0 (out & ring) vs shipped V2<24> on Card 4
//   --bench base|cand                        cold-DRAM (>= 256 MiB ring) timing across M=16..512, ratio=0..2
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_lossless_mla_fast.hpp"

#include <algorithm>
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
using namespace b70::dsv41_attn;

size_t checks = 0;
void require_ok(bool ok, const std::string& msg) {
    ++checks;
    if (!ok) throw std::runtime_error(msg);
}

void host_checks() {
    const char* env = std::getenv("B70_DSV41_LOSSLESS_MLA_W22I");
    const bool expect_on = !(env && std::strcmp(env, "0") == 0);
    require_ok(lossless_mla_w22i_enabled(b70::kernel_plan::dsv41_plan()) == expect_on, "env B70_DSV41_LOSSLESS_MLA_W22I");
    require_ok(!select_lossless_mla_w22i(15, 1, 512), "M<16 excluded");
    require_ok(!select_lossless_mla_w22i(513, 1, 512), "M>512 excluded");
    require_ok(!select_lossless_mla_w22i(64, -1, 512), "ratio<0 excluded");
    require_ok(!select_lossless_mla_w22i(64, 3, 512), "ratio>2 excluded");
    require_ok(!select_lossless_mla_w22i(64, 1, -1), "k_sel<0 excluded");
    require_ok(!select_lossless_mla_w22i(64, 1, 513), "k_sel>512 excluded");
    for (int m : {16, 24, 32, 64, 128, 256, 512}) {
        require_ok(select_lossless_mla_w22i(m, 0, 0), "ratio=0 M");
        require_ok(select_lossless_mla_w22i(m, 1, 512), "ratio=1 M");
        require_ok(select_lossless_mla_w22i(m, 2, 256), "ratio=2 M");
    }
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr size_t kRingHalfs = size_t(kSwa) * kHeadDim;

uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
float random_float(uint32_t& s, float scale) {
    return float(int32_t(xorshift(s) >> 8) - 8388608) * (scale / 8388608.0f);
}
float edge_float(size_t i, float v) {
    if (i % 509 == 0) return -0.0f;
    if (i % 521 == 0) return std::numeric_limits<float>::denorm_min();
    if (i % 523 == 0) return -std::numeric_limits<float>::denorm_min();
    return v;
}

template <class T>
struct DevBuf {
    sycl::queue& q;
    T* p = nullptr;
    size_t n = 0;
    DevBuf(sycl::queue& q_, size_t count) : q(q_), n(count) {
        p = sycl::aligned_alloc_device<T>(256, std::max<size_t>(1, count), q);
        if (!p) throw std::bad_alloc();
    }
    ~DevBuf() { if (p) sycl::free(p, q); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> read(size_t count) const {
        q.wait_and_throw();
        std::vector<T> h(count);
        if (count) q.memcpy(h.data(), p, count * sizeof(T)).wait();
        return h;
    }
};

sycl::device card4() {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require_ok(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
                   dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
               "expected Card 4 B70 Level Zero at PCI 0000:a3:00.0, got " + pci);
    std::printf("DEVICE Card 4 PCI %s %s\n", pci.c_str(), dev.get_info<sycl::info::device::name>().c_str());
    return dev;
}

int parity(bool wide) {
    const auto dplan = b70::kernel_plan::dsv41_plan();
    require_ok(lossless_mla_w22b_enabled(dplan) && lossless_mla_w22e_enabled(dplan) && lossless_mla_w22i_enabled(dplan),
               "parity requires B70_DSV41_LOSSLESS_MLA_W22B/W22E/W22I enabled");
    sycl::queue q(card4(), sycl::property::queue::in_order{});
    const int kMaxM = wide ? 1024 : 512, kMaxPos = wide ? 16385 : 8192;
    const size_t max_out = size_t(kMaxM) * kHeads * kHeadDim;
    const size_t max_comp = size_t(kMaxPos + kMaxM) * kCompRowHalfs;
    DevBuf<float> query(q, max_out), kv(q, size_t(kMaxM) * kHeadDim), sinks(q, kHeads);
    DevBuf<float> out_a(q, max_out), out_b(q, max_out);
    DevBuf<sycl::half> comp(q, max_comp), initial(q, kRingHalfs), ring_a(q, kRingHalfs), ring_b(q, kRingHalfs);
    DevBuf<sycl::half> scr_a(q, size_t(kMaxM + kSwa) * kHeadDim), scr_b(q, size_t(kMaxM + kSwa) * kHeadDim);
    DevBuf<int32_t> topk(q, size_t(kMaxM) * kTopK);

    uint32_t state = 0x22a1u;
    std::vector<sycl::half> init_h(kRingHalfs);
    for (size_t i = 0; i < init_h.size(); ++i) init_h[i] = sycl::half(edge_float(i, random_float(state, 2.0f)));
    q.memcpy(initial.p, init_h.data(), init_h.size() * sizeof(sycl::half)).wait();
    std::vector<float> sk(kHeads);
    for (size_t i = 0; i < sk.size(); ++i) sk[i] = edge_float(i, random_float(state, 4.0f));
    sk[3] = 40.0f;
    sk[17] = -40.0f;
    q.memcpy(sinks.p, sk.data(), sk.size() * sizeof(float)).wait();
    {
        std::vector<sycl::half> ch(max_comp);
        for (size_t i = 0; i < ch.size(); ++i) ch[i] = sycl::half(edge_float(i, random_float(state, 1.5f)));
        q.memcpy(comp.p, ch.data(), ch.size() * sizeof(sycl::half)).wait();
    }

    struct Case { int pos0, M, ratio, k_sel, pattern; };
    std::vector<Case> cases;
    for (int pos0 : {0, 64, 256, 1024, 4096, 8192})
        for (int M : {16, 64, 256, 512}) {
            cases.push_back({pos0, M, 0, 0, 0});
            for (int ratio : {1, 2})
                for (int k : {128, 256, 512}) cases.push_back({pos0, M, ratio, k, (pos0 + M + k + ratio) % 3});
        }
    for (int pos0 : {1, 5, 23, 100, 127, 129, 777})
        for (int M : {17, 24, 33, 100})
            for (int k : {0, 1, 7, 37, 129, 255, 383, 511})
                for (int ratio : {1, 2}) cases.push_back({pos0, M, ratio, k, (pos0 + M + k) % 3});
    for (int M : {16, 512}) cases.push_back({4096, M, 1, 512, 3});

    if (wide) {
        cases.clear();
        for (int pos : {0, 127, 641, 2047, 16385})
            for (int rows : {513, 641, 1023, 1024})
                for (int ratio : {0, 1, 2})
                    cases.push_back({pos, rows, ratio, ratio ? 512 : 0, (pos + rows + ratio) % 3});
        for (int ks : {0, 1, 129, 511}) cases.push_back({8191, 1023, 2, ks, 2});
    }
    size_t n_exact = 0, out_vals = 0;
    for (const auto& c : cases) {
        const int selected = c.ratio ? c.k_sel : 0;
        const size_t out_n = size_t(c.M) * kHeads * kHeadDim;
        std::vector<float> f(out_n);
        const float qscale = c.pattern == 3 ? 6.0f : 0.375f;
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, qscale));
        q.memcpy(query.p, f.data(), out_n * sizeof(float)).wait();
        f.resize(size_t(c.M) * kHeadDim);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 1.5f));
        q.memcpy(kv.p, f.data(), f.size() * sizeof(float)).wait();
        std::vector<int32_t> ids(size_t(c.M) * selected);
        for (int m = 0; m < c.M; ++m) {
            const int visible = c.ratio ? (c.pos0 + m + 1) / c.ratio : 0;
            for (int j = 0; j < selected; ++j) {
                int id;
                if (c.pattern == 0) {
                    id = (j & 3) == 2 ? -1 : (visible ? int(uint32_t(j * 37 + m * 11) % uint32_t(visible)) : -1);
                } else if (c.pattern == 1) {
                    id = j < visible ? j : ((j & 1) ? -1 : visible + j);
                } else {
                    const uint32_t r = xorshift(state);
                    id = (r % 11 == 0) ? -int(r % 5 + 1) : (r % 13 == 0) ? visible + int(r % 7) :
                         (visible ? int(r % uint32_t(visible)) : -1);
                }
                ids[size_t(m) * selected + j] = id;
            }
        }
        if (!ids.empty()) q.memcpy(topk.p, ids.data(), ids.size() * sizeof(int32_t)).wait();
        const sycl::half* comp_p = c.ratio ? comp.p : nullptr;
        const int32_t* topk_p = c.ratio ? topk.p : nullptr;

        q.memcpy(ring_a.p, initial.p, kRingHalfs * sizeof(sycl::half));
        q.memcpy(ring_b.p, initial.p, kRingHalfs * sizeof(sycl::half));
        q.memset(out_a.p, 0xa5, out_n * sizeof(float));
        q.memset(out_b.p, 0x5a, out_n * sizeof(float));
        RawWindowCache ca{ring_a.p, kRingHalfs * sizeof(sycl::half)}, cb{ring_b.p, kRingHalfs * sizeof(sycl::half)};
        detail::launch_lossless_mla_fast_h16_v2<24>(q, ca, query.p, kv.p, sinks.p, comp_p, topk_p, c.k_sel,
                                                    c.pos0, c.M, c.ratio, scr_a.p, out_a.p);
        if (wide) {
            // The V2 oracle commits the entire input at once. The V3 graph uses two ordered updates.
            attend_and_update_window_tiled(q, cb, query.p, kv.p, sinks.p, comp_p, topk_p, c.k_sel, c.pos0,
                                           c.M, c.ratio, scr_b.p, out_b.p, true, true, true,
                                           b70::kernel_plan::dsv41_plan());
        } else {
            require_ok(try_launch_attend_and_update_window_lossless_fast(q, cb, query.p, kv.p, sinks.p, comp_p, topk_p,
                                                                         c.k_sel, c.pos0, c.M, c.ratio, scr_b.p, out_b.p,
                                                                         true, b70::kernel_plan::dsv41_plan()),
                       "public dispatch");
        }
        const auto oa = out_a.read(out_n), ob = out_b.read(out_n);
        const auto ra = ring_a.read(kRingHalfs), rb = ring_b.read(kRingHalfs);
        if (std::memcmp(oa.data(), ob.data(), out_n * sizeof(float)) == 0 &&
            std::memcmp(ra.data(), rb.data(), kRingHalfs * sizeof(sycl::half)) == 0) {
            ++n_exact;
        } else {
            std::printf("MISMATCH pos0=%d M=%d ratio=%d k=%d\n", c.pos0, c.M, c.ratio, c.k_sel);
        }
        out_vals += out_n;
    }
    std::printf("PARITY cases=%zu exact=%zu out_vals=%zu %s\n", cases.size(), n_exact, out_vals,
                n_exact == cases.size() ? "memcmp=0 ALL_PASS" : "FAIL");
    return n_exact == cases.size() ? 0 : 3;
}

struct GenF32 {
    float* p; size_t n; uint32_t seed; float scale;
    void operator()(sycl::id<1> i) const {
        uint32_t x = uint32_t(i[0]) * 0x9e3779b9u ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = float(int32_t(x >> 8) - 8388608) * (scale / 8388608.0f);
    }
};
struct GenF16 {
    sycl::half* p; size_t n; uint32_t seed; float scale;
    void operator()(sycl::id<1> i) const {
        uint32_t x = uint32_t(i[0]) * 0x85ebca6bu ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = sycl::half(float(int32_t(x >> 8) - 8388608) * (scale / 8388608.0f));
    }
};

void bench_one(sycl::queue& q, bool cand, int M, int pos0, int ratio, int k_sel, int iters) {
    const int selected = ratio ? k_sel : 0;
    const size_t n_comp = ratio ? size_t(pos0 + M) / ratio + 1 : 1;
    const size_t out_n = size_t(M) * kHeads * kHeadDim;
    struct Slot { float *query, *kv, *out; sycl::half *comp, *ring, *scratch; int32_t* topk; };
    const size_t slot_bytes = 2 * out_n * 4 + size_t(M) * kHeadDim * 4 + n_comp * kCompRowHalfs * 2 +
                              kRingHalfs * 2 + size_t(M + kSwa) * kHeadDim * 2 +
                              size_t(M) * std::max(selected, 1) * 4;
    const int slots = int(std::max<size_t>(3, ((size_t(256) << 20) + slot_bytes - 1) / slot_bytes + 1));
    DevBuf<float> sinks(q, kHeads);
    q.parallel_for(sycl::range<1>(kHeads), GenF32{sinks.p, kHeads, 0x51u, 4.0f});
    std::vector<Slot> S(static_cast<size_t>(slots));
    std::mt19937 rng(1234u + uint32_t(M) * 7u + uint32_t(pos0));
    for (int s = 0; s < slots; ++s) {
        Slot& x = S[size_t(s)];
        x.query = sycl::aligned_alloc_device<float>(256, out_n, q);
        x.out = sycl::aligned_alloc_device<float>(256, out_n, q);
        x.kv = sycl::aligned_alloc_device<float>(256, size_t(M) * kHeadDim, q);
        x.comp = sycl::aligned_alloc_device<sycl::half>(256, n_comp * kCompRowHalfs, q);
        x.ring = sycl::aligned_alloc_device<sycl::half>(256, kRingHalfs, q);
        x.scratch = sycl::aligned_alloc_device<sycl::half>(256, size_t(M + kSwa) * kHeadDim, q);
        x.topk = sycl::aligned_alloc_device<int32_t>(256, size_t(M) * std::max(selected, 1), q);
        require_ok(x.query && x.out && x.kv && x.comp && x.ring && x.scratch && x.topk, "slot alloc");
        const uint32_t sd = 0x1000u * uint32_t(s + 1);
        q.parallel_for(sycl::range<1>(out_n), GenF32{x.query, out_n, sd + 1, 0.375f});
        q.parallel_for(sycl::range<1>(size_t(M) * kHeadDim), GenF32{x.kv, size_t(M) * kHeadDim, sd + 2, 1.5f});
        q.parallel_for(sycl::range<1>(n_comp * kCompRowHalfs), GenF16{x.comp, n_comp * kCompRowHalfs, sd + 3, 1.5f});
        q.parallel_for(sycl::range<1>(kRingHalfs), GenF16{x.ring, kRingHalfs, sd + 4, 2.0f});
        q.memset(x.out, 0, out_n * 4);
        if (selected) {
            std::vector<int32_t> ids(size_t(M) * selected), pool;
            for (int m = 0; m < M; ++m) {
                const int visible = (pos0 + m + 1) / ratio;
                pool.resize(size_t(visible));
                for (int i = 0; i < visible; ++i) pool[size_t(i)] = i;
                const int take = std::min(visible, selected);
                for (int i = 0; i < take; ++i) std::swap(pool[size_t(i)], pool[size_t(i) + rng() % size_t(visible - i)]);
                std::sort(pool.begin(), pool.begin() + take);
                for (int j = 0; j < selected; ++j) ids[size_t(m) * selected + j] = j < take ? pool[size_t(j)] : -1;
            }
            q.memcpy(x.topk, ids.data(), ids.size() * 4).wait();
        }
    }
    q.wait_and_throw();
    const auto run_slot = [&](int s) {
        Slot& x = S[size_t(s)];
        RawWindowCache cache{x.ring, kRingHalfs * sizeof(sycl::half)};
        if (cand) {
            detail::launch_lossless_mla_fast_h16_v3(q, cache, x.query, x.kv, sinks.p, ratio ? x.comp : nullptr,
                                                    selected ? x.topk : nullptr, k_sel, pos0, M, ratio,
                                                    x.scratch, x.out);
        } else {
            detail::launch_lossless_mla_fast_h16_v2<24>(q, cache, x.query, x.kv, sinks.p, ratio ? x.comp : nullptr,
                                                        selected ? x.topk : nullptr, k_sel, pos0, M, ratio,
                                                        x.scratch, x.out);
        }
    };
    for (int s = 0; s < slots; ++s) run_slot(s);
    q.wait_and_throw();
    std::vector<double> ms;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run_slot(i % slots);
        q.wait_and_throw();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    double mean = 0;
    for (double v : ms) mean += v;
    mean /= double(ms.size());
    std::printf("BENCH arm=%s M=%d pos0=%d ratio=%d k=%d slots=%d ring_MiB=%.0f median_ms=%.4f mean_ms=%.4f\n",
                cand ? "cand" : "base", M, pos0, ratio, k_sel, slots, double(slot_bytes) * slots / 1048576.0,
                ms[ms.size() / 2], mean);
    std::fflush(stdout);
    for (auto& x : S) {
        sycl::free(x.query, q); sycl::free(x.out, q); sycl::free(x.kv, q); sycl::free(x.comp, q);
        sycl::free(x.ring, q); sycl::free(x.scratch, q); sycl::free(x.topk, q);
    }
}

int bench_all(bool cand) {
    sycl::queue q(card4(), sycl::property::queue::in_order{});
    struct Grid { int M, pos0, ratio, k, iters; };
    const Grid grid[] = {
        {16,  1024, 1, 512, 16},
        {24,  1024, 1, 512, 16},
        {32,  1024, 1, 512, 16},
        {64,  1024, 1, 512, 12},
        {128, 1024, 1, 512, 10},
        {256, 2048, 1, 512, 10},
        {512, 4096, 1, 512, 10},
        {256, 4096, 2, 512, 10},
        {256, 2048, 0, 0,   12},
        {512, 4096, 0, 0,   10},
    };
    for (const auto& g : grid) bench_one(q, cand, g.M, g.pos0, g.ratio, g.k, g.iters);
    std::printf("BENCH_DONE arm=%s\n", cand ? "cand" : "base");
    return 0;
}
#endif
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "";
    host_checks();
    std::printf("HOST checks=%zu failures=0\n", checks);
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)mode;
    std::printf("SKIPPED GPU stages (host/xe_lpg build)\n");
    return 0;
#else
    if (mode == "--parity" || mode == "--wide") return parity(mode == "--wide");
    if (mode == "--bench" && argc >= 3) {
        const std::string arm = argv[2];
        require_ok(arm == "base" || arm == "cand", "arm must be base|cand");
        return bench_all(arm == "cand");
    }
    std::printf("SKIPPED GPU stages (pass --parity or --bench base|cand)\n");
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
