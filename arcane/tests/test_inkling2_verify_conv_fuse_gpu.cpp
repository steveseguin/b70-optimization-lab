// Wave-17T. Standalone G31 AOT test. Use ZE_AFFINITY_MASK=5 and precise
// FP with -ffp-contract=off. TP sources are distinct local device buffers.
// Timings are medians of summed SYCL kernel times, excluding submission gaps.
#include "tp_p2p_ink.hpp"
#include "../src/models/xe2_swa_relpe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace nv = b70::nvfp4;
namespace ops = b70::inkling_ops;
namespace tp = b70::ink_p2p;
namespace sr = b70::swa_relpe;
using Tail = ops::VerifyConvTail;
constexpr int C = 2304, F = 1152, E = 16, rows = 8, cells = rows * C;
constexpr int attn_off = 2 * 1024, ffn_off = attn_off + C;
constexpr size_t visit = 3 * (ffn_off + C), pitch = 2 * visit + 16;
constexpr size_t result_size = 2 * cells + 8 * pitch;
constexpr int reps = 40;

struct Buffers {
    sycl::queue &q;
    std::vector<void *> ptrs;
    std::mt19937 rng{17020};

    explicit Buffers(sycl::queue &queue) : q(queue) {}
    ~Buffers() {
        q.wait();
        for (auto p : ptrs) sycl::free(p, q);
    }
    template<class T = float> T *alloc(size_t n) {
        T *p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        ptrs.push_back(p);
        return p;
    }
    template<class T> T *upload(const std::vector<T> &v) {
        T *p = alloc<T>(v.size());
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
        return p;
    }
    float *values(size_t n, bool edges = false) {
        std::vector<float> v(n);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &x : v) x = dist(rng);
        if (edges) {
            constexpr float special[] = {-0.f, 0.f, 0x1p-90f, -0x1p-90f, 0x1p60f, -0x1p60f, 1.00000012f};
            for (size_t i = 0; i < n; i += 71) v[i] = special[(i / 71) % std::size(special)];
        }
        return upload(v);
    }
    uint32_t *compact(int cols) {
        const size_t words = nv::tile_words(C, cols);
        std::vector<uint32_t> packed(E * words);
        std::vector<uint8_t> src(words * 4);
        for (int e = 0; e < E; ++e) {
            for (size_t i = 0; i < src.size(); ++i)
                src[i] = i % 36 < 4 ? 8 + rng() % 16 : rng() & 255;
            nv::pack_tiles_compact_host(src.data(), C, cols, packed.data() + e * words);
        }
        return upload(packed);
    }
};

void equal(sycl::queue &q, const char *label, const float *a, const float *b, size_t n) {
    std::vector<uint32_t> ref(n), got(n);
    q.memcpy(ref.data(), a, n * 4);
    q.memcpy(got.data(), b, n * 4).wait_and_throw();
    if (std::memcmp(ref.data(), got.data(), n * 4) == 0) return;
    size_t i = 0;
    while (ref[i] == got[i]) ++i;
    std::fprintf(stderr, "%s mismatch [%zu] %08x vs %08x\n", label, i, ref[i], got[i]);
    throw std::runtime_error("0-ULP gate failed");
}

template<class Launch>
double median(sycl::queue &q, int kernels, Launch launch) {
    launch();
    q.wait_and_throw();
    b70::ProfAccum events("verify", true);
    b70::ScopedProfSink sink(&events, "verify");
    for (int i = 0; i < reps; ++i) launch();
    q.wait_and_throw();
    if (events.pending.size() != size_t(kernels * reps)) throw std::runtime_error("unexpected kernel count");
    std::array<double, reps> us{};
    for (int i = 0; i < reps * kernels; ++i) {
        const auto &ev = events.pending[i].ev;
        using namespace sycl::info::event_profiling;
        auto start = ev.get_profiling_info<command_start>();
        auto end = ev.get_profiling_info<command_end>();
        if (end <= start) throw std::runtime_error("invalid kernel timestamp");
        us[i / kernels] += double(end - start) / 1000;
    }
    std::sort(us.begin(), us.end());
    return (us[reps / 2 - 1] + us[reps / 2]) * 0.5;
}

struct Fixture {
    Buffers &b;
    sycl::queue &q;
    float *w = b.values(C * 4), *in = b.values(pitch, true), *res = b.values(cells, true);
    float *ref = b.alloc(result_size), *got = b.alloc(result_size), *tmp = b.alloc(cells);
    float *wt = b.values(rows * 8), *scale = b.values(E);
    int32_t *ids;
    int checks = 0;

    explicit Fixture(Buffers &buf) : b(buf), q(buf.q) {
        std::vector<int32_t> route(rows * 8);
        // Four experts shared across all tokens force the n>4 SLM reuse.
        // Rotate the remaining slots over sparse experts and vary slot order.
        for (int t = 0; t < rows; ++t)
            for (int k = 0; k < 8; ++k)
                route[t * 8 + (k + t) % 8] = k < 4 ? k : 4 + (k - 4 + 3 * t) % (E - 4);
        ids = b.upload(route);
    }

    Tail tail(float *p, bool attn, bool boundary, bool snapshots) {
        Tail a{};
        a.w = w; a.st_in = in + visit; a.st_out = p + 2 * cells + visit;
        a.st_tok = snapshots ? a.st_out + pitch : nullptr;
        a.sst = pitch; a.st_off = attn ? attn_off : ffn_off;
        a.scale = 1.0f / std::sqrt(5.0f);
        if (boundary) a.y = p;
        else { a.res = res; a.out = p + cells; }
        return a;
    }
    void conv(int m, const Tail &a) {
        sr::ConvResArgs x{};
        x.ntok = m; x.C = C; x.scale = a.scale; x.x = tmp; x.w = a.w;
        x.st_in = a.st_in; x.st_out = a.st_out; x.st_off = a.st_off;
        x.st_tok = a.st_tok; x.sst = a.sst; x.y = a.y; x.res = a.res; x.out = a.out;
        sr::launch_conv_residual(q, x);
    }
    template<class Launch> void reference(Launch f) {
        q.memset(ref, 0xa5, result_size * sizeof(float));
        f();
    }
    template<class Launch> void compare(const char *name, Launch f) {
        q.memset(got, 0xa5, result_size * sizeof(float));
        f();
        // Includes all unwritten state, padding, absent outputs and snapshots.
        equal(q, name, ref, got, result_size);
        ++checks;
    }

    void peers(int tp_size, const float **src) {
        std::vector<int32_t> owner(E);
        for (int e = 0; e < E; ++e) owner[e] = (e * 3 + e / 4) % tp_size;
        auto map = b.upload(owner);
        for (int m = 2; m <= 8; ++m) {
            const bool time = m == 4 || m == 7 || m == 8;
            for (bool snapshots : {false, true}) {
                for (bool scaled : {false, true}) {
                    const float *ds = scaled ? scale : nullptr;
                    auto base = [&] {
                        tp::exact_combine(q, tp_size, src, ids, map, wt, ds, tmp, m);
                        conv(m, tail(ref, false, false, snapshots));
                    };
                    auto fused = [&] {
                        tp::exact_combine_conv(q, tp_size, src, ids, map, wt, ds, m, tail(got, false, false, snapshots));
                    };
                    reference(base);
                    compare("ExactCombineConv", fused);
                    if (time && snapshots && scaled)
                        std::printf("TP%d M%d exact us base=%.3f fused=%.3f\n", tp_size, m,
                                    median(q, 2, base), median(q, 1, fused));
                }
                for (bool boundary : {false, true}) for (bool prefix : {false, true}) {
                    auto base = [&] {
                        tp::wo_fold(q, tp_size, src, m, tmp, nullptr, prefix);
                        conv(m, tail(ref, true, boundary, snapshots));
                    };
                    Tail a = tail(got, true, boundary, snapshots);
                    auto scalar = [&] { tp::wo_fold_conv(q, tp_size, src, m, a, prefix); };
                    reference(base);
                    compare("WoFoldConv scalar", scalar);
                    if (time && snapshots && !boundary)
                        std::printf("TP%d M%d prefix=%d wo us base=%.3f scalar64=%.3f\n",
                                    tp_size, m, prefix, median(q, 2, base), median(q, 1, scalar));
                }
            }
        }
    }

    void single() {
        auto ws = nv::alloc_workspace(q, rows, 8, E, C, C);
        auto gu = b.compact(C), dn = b.compact(F);
        float *x = b.values(cells, true), *gs = b.values(E);
        float *h = b.alloc(rows * 8 * F), *saved_h = b.alloc(rows * 8 * F);
        float *slots = b.alloc(rows * 8 * C), *poison = b.alloc(rows * 8 * F);
        q.memset(poison, 0xff, rows * 8 * F * 4);
        for (int m = 2; m <= rows; ++m) {
            using namespace nv::detail;
            const int leaders = std::min(m * 8, E);
            for (bool snapshots : {false, true}) for (bool scaled : {false, true}) {
                const float *ds = scaled ? scale : nullptr;
                auto sum = [&] {
                    CombineK k;
                    k.Y = ws.y; k.ids = ids; k.wts = wt; k.escale = ds; k.out = tmp;
                    k.M = m; k.top_k = 8; k.E = C; k.exp_hi = E; k.full = true;
                    b70::prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(m), C}, {1, 256}), k));
                    conv(m, tail(ref, false, false, snapshots));
                };
                auto fused_sum = [&] {
                    ops::combine_conv(q, ws.y, ids, wt, ds, E, m, tail(got, false, false, snapshots));
                };
                // Recreate the pre-Wave-17T specialization choices. Calling the
                // new launchers twice would compare fixed steps with themselves.
                auto base = [&] {
                    launch_split_rows(q, ws, x, C, m, C, ids, 8, 0, E, ::b70::prof_emit);
                    auto gate = [&](auto k) {
                        k.W = gu; k.estride = nv::tile_words(C, C); k.K = C; k.steps = 144;
                        k.nseg = k.nw = 9; k.nout = F; k.top_k = 8; k.M = m;
                        k.Y = h; k.ldy = F; k.escale = gs; k.act = int(nv::Act::SITU);
                        k.P = ws.xparts; k.apitch = rc_for(m); k.Hp = ws.hparts; k.lead = ws.lead;
                        launch_prod(q, k, leaders, F / 16, ::b70::prof_emit);
                    };
                    if (m <= 4) gate(GuListK<true, true, true>{});
                    else gate(GuListK<true>{});
                    DnListK<true> k;
                    k.W = dn; k.estride = nv::tile_words(C, F); k.K = F; k.steps = 72;
                    k.nseg = k.nw = 5; k.nout = C; k.top_k = 8; k.M = m;
                    k.Y = ws.y; k.ldy = C; k.P = ws.hparts; k.lead = ws.lead;
                    launch_prod(q, k, leaders, C / 32, ::b70::prof_emit);
                    sum();
                };
                constexpr auto fmt = nv::WeightFormat::COMPACT;
                auto fused = [&] {
                    nv::launch_nvfp4_moe_gate_up_act(q, &ws, gu, x, ids, gs, h, m, 8, F, C, {}, 0, E, false,
                                                      fmt, nullptr, true, ::b70::prof_emit);
                    nv::launch_nvfp4_moe_down_reduce(q, &ws, dn, h, ids, wt, ds, tmp, m, 8, C, F, false,
                                                     0, E, true, fmt, true, nullptr, true, ::b70::prof_emit);
                    fused_sum();
                };
                reference(base);
                if (snapshots && scaled) {
                    q.memcpy(slots, ws.y, m * 8 * C * 4);
                    q.memcpy(saved_h, h, m * 8 * F * 4);
                    q.memset(h, 0xff, rows * 8 * F * 4);
                    nv::launch_nvfp4_moe_gate_up_act(q, &ws, gu, x, ids, gs, h, m, 8, F, C, {}, 0, E, false, fmt, nullptr, false, ::b70::prof_emit);
                    equal(q, "default H", saved_h, h, m * 8 * F);
                }
                q.memset(h, 0xff, rows * 8 * F * 4);
                q.memset(ws.y, 0xff, m * 8 * C * 4);
                q.memset(ws.hparts, 0xff, size_t(leaders) * F * 3 * 8 * sizeof(uint16_t));
                compare("GuListK + DnListK + CombineConvK", fused);
                if (snapshots && scaled) {
                    equal(q, "skipped H", poison, h, rows * 8 * F);
                    equal(q, "down slots", slots, ws.y, m * 8 * C);
                    if (m == 4 || m == 7 || m == 8)
                        std::printf("TP1 M%d us full_base=%.3f full_fused=%.3f combine_base=%.3f combine_fused=%.3f\n",
                                    m, median(q, 5, base), median(q, 4, fused), median(q, 2, sum), median(q, 1, fused_sum));
                }
            }
        }
        auto check_bad_skip = [&](int bad_m, nv::WeightFormat bad_fmt) {
            bool threw = false;
            try {
                nv::launch_nvfp4_moe_gate_up_act(q, &ws, gu, x, ids, gs, h, bad_m, 8, F, C, {}, 0, E, false,
                                                  bad_fmt, nullptr, true, ::b70::prof_emit);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            if (!threw) throw std::runtime_error("skip_h_write validation did not throw");
            ++checks;
        };
        check_bad_skip(1, nv::WeightFormat::COMPACT);
        check_bad_skip(4, nv::WeightFormat::NVT);
        nv::free_workspace(q, ws);
    }
};
} // namespace

int main() try {
    const char *mask = std::getenv("ZE_AFFINITY_MASK");
    if (!mask || std::strcmp(mask, "5")) throw std::runtime_error("requires ZE_AFFINITY_MASK=5");
    const sycl::device dev(sycl::gpu_selector_v);
    if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) throw std::runtime_error("requires Level Zero");
    std::printf("Card 5 %s %s | local TP buffers | %d-rep kernel medians\n",
                dev.get_info<sycl::info::device::name>().c_str(), b70::l0_device_pci_bdf(dev).c_str(), reps);
    sycl::queue q(sycl::context(dev), dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    Buffers b(q);
    Fixture fx(b);
    fx.single();
    const float *src[4];
    for (auto &p : src) p = b.values(8 * cells, true);
    for (int n : {2, 4}) fx.peers(n, src);
    q.wait_and_throw();
    std::printf("PASS %d output/state memcmp checks, 0 ULP, M=2..8\n", fx.checks);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
