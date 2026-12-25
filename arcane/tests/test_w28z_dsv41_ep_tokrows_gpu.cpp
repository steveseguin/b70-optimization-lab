// Wave-28Z Card 4 gate for the 8-bit pre-export of the DeepSeek-V4.1 EP6 exchange (B70_DSV41_EP_PREEXPORT_I8): six in-order
// queues in six contexts on ONE card, joined by Level Zero IPC. Token rows, the FP16 rows behind them, both in turn, the
// owner's view and every mismatch must give the bits of the FP16 pre-export. The rows here carry FP16 test data; the bits of
// ExportKernel belong to its own kernel gate.
//   icpx -fsycl -std=c++20 -O2 -fp-model=precise -ffp-contract=off <arcane includes> <this file> -lze_loader
#include <cstdio>
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() { std::puts("SKIPPED: needs a B70"); return 0; }
#else
#include "dsv41_ep.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ep = b70::dsv41_ep;
using hf = sycl::half;
constexpr int R = ep::kEpRanks, K = ep::kTopK, E = ep::kEmbd, MaxM = 512, H = int(ep::Ep6TokenRows::kRow / 2);
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)

int main() try {
    const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    CHECK(sel && !std::strcmp(sel, "level_zero:4"));
    const sycl::device dev(sycl::gpu_selector_v);
    std::vector<sycl::queue> q;
    std::array<sycl::queue*, R> qp{};
    for (int r = 0; r < R; ++r) q.emplace_back(sycl::context(dev), dev, sycl::property::queue::in_order{});
    for (int r = 0; r < R; ++r) qp[size_t(r)] = &q[size_t(r)];
    const auto put_env = [](const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v);
#else
        setenv(k, v, 1);
#endif
    };
    const auto make = [&](const char* i8, const char* parallel) {
        put_env("B70_DSV41_EP_PREEXPORT_I8", i8);
        put_env("B70_DSV41_EP6_PARALLEL_DISPATCH", parallel);
        return std::make_unique<ep::Dsv41Ep6Comm>(qp, MaxM, 0, 1, ep::EpP2pMode::On, false);
    };
    struct Hit { int32_t tok; float w; };
    std::array<Hit*, R> hd{};
    std::array<float*, R> x{}, sh{}, out{};
    std::array<hf*, R> seen{};   // what the shared expert reads through active_owner_x_hf
    for (int r = 0; r < R; ++r) {
        auto& d = q[size_t(r)];
        const size_t n = size_t(MaxM) * E;
        hd[size_t(r)] = sycl::malloc_host<Hit>(size_t(MaxM) * K, d);
        x[size_t(r)] = sycl::aligned_alloc_device<float>(256, n, d);
        sh[size_t(r)] = sycl::aligned_alloc_device<float>(256, n, d);
        out[size_t(r)] = sycl::aligned_alloc_device<float>(256, n, d);
        seen[size_t(r)] = sycl::aligned_alloc_device<hf>(256, n, d);
        for (float* p : {x[size_t(r)], sh[size_t(r)]}) {
            const uint32_t s = uint32_t(r * 2 + (p == sh[size_t(r)]) + 1);
            d.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                uint32_t v = uint32_t(i[0]) * 2654435761u ^ s * 0x9E3779B1u;
                v ^= v >> 15; v *= 2246822519u; v ^= v >> 13;
                p[i[0]] = (float(v & 0xFFFFFFu) - 8388608.f) * 0x1p-22f;
            });
        }
        d.wait_and_throw();
    }
    const auto bits = [&](int r, const void* p, size_t n) {
        std::vector<uint8_t> v(n);
        q[size_t(r)].wait_and_throw();
        q[size_t(r)].memcpy(v.data(), p, n).wait_and_throw();
        return v;
    };
    enum Read { Rows, Half, RowsThenHalf };   // what a rank does with its token rows; its result depends on Rows only
    int compared = 0;
    for (const char* parallel : {"1", "0"}) {
        auto on = make("1", parallel), off = make("0", parallel);
        CHECK(on->p2p_edge_count() == 30 && on->preexport_i8_enabled() && !off->preexport_i8_enabled());
        std::mt19937 rng(28);
        for (int M : {1, 17, 32, 194, 512})
            for (int owner : {0, 3, 5}) {
                const size_t n = size_t(M) * K, o = size_t(owner);
                std::vector<int32_t> ids(n);
                std::vector<float> w(n);
                for (size_t j = 0; j < n; ++j) ids[j] = int(rng() % 6) * 64 + int(j % 64), w[j] = float(rng() % 900 + 50) / 1024.f;
                for (int plan : {0, 1, 2, 3}) {   // 3: as 2, but the hints of the prepare callback are wrong
                    std::array<Read, R> read{};
                    for (int r = 0; r < R; ++r) read[size_t(r)] = plan == 0 ? Rows : plan == 1 ? Half : Read((r + M) % 3);
                    std::array<int, R> got_tok{};
                    // tok: a pre-export of token rows; else the FP16 one. fp32: the exchange then uses the FP32 wire.
                    const auto run = [&](ep::Dsv41Ep6Comm& c, bool tok, int pre_M, bool fp32) {
                        got_tok.fill(0);
                        q[o].memset(seen[o], 0, size_t(M) * E * 2);
                        const bool queued = tok ? c.try_enqueue_preexport_x_i8(owner, x[o], pre_M, [pre_M](sycl::queue& oq, const float* s, uint8_t* t, hf* h) {
                            CHECK(reinterpret_cast<uint8_t*>(h) == t + size_t(pre_M) * ep::Ep6TokenRows::kRow);
                            return oq.parallel_for(sycl::range<1>(size_t(pre_M) * E), [=](sycl::id<1> i) {
                                const size_t m = i[0] / E, k = i[0] % E;
                                h[i[0]] = hf(s[i[0]]);
                                if (k < size_t(H)) reinterpret_cast<hf*>(t)[m * H + k] = hf(s[i[0]]);
                            });
                        }) : c.try_enqueue_preexport_x_half(owner, x[o], pre_M);
                        CHECK(queued || (tok && &c == off.get()));
                        c.exchange_moe_ep6_prepared(owner, M, x[o], ids.data(), w.data(),
                            [&](int r, const ep::EpRankHit* h, int nh, const float* xf, float* y, const hf* xh, hf*, const ep::Ep6TokenRows* t = nullptr) {
                                const bool rows = read[size_t(r)] == Rows;
                                size_t stride = E;
                                got_tok[size_t(r)] = t != nullptr;
                                if (t) {
                                    CHECK(!xh);
                                    if (read[size_t(r)] != Half) xh = reinterpret_cast<const hf*>(t->rows()), stride = H;
                                    if (read[size_t(r)] != Rows) xh = t->half(), stride = E;
                                }
                                Hit* const d = hd[size_t(r)];
                                for (int j = 0; j < nh; ++j) d[j] = {h[j].token_idx, h[j].weight};
                                q[size_t(r)].parallel_for(sycl::range<1>(size_t(nh) * E), [=](sycl::id<1> i) {
                                    const size_t j = i[0] / E, k = rows ? i[0] % E % H : i[0] % E;
                                    y[i[0]] = (xh ? float(xh[size_t(d[j].tok) * stride + k]) : float(hf(xf[size_t(d[j].tok) * E + k]))) * d[j].w;
                                });
                            },
                            sh[o], out[o],
                            [&] { if (const hf* v = c.active_owner_x_hf()) q[o].memcpy(seen[o], v, size_t(M) * E * 2); },
                            [&](int r, const ep::EpRankHit*, int) -> bool { return (read[size_t(r)] != Half) != (plan == 3); }, nullptr, !fp32, false);
                        c.wait_pending_combines();
                        auto v = bits(owner, out[o], size_t(M) * E * 4);
                        if (!fp32) { const auto s = bits(owner, seen[o], size_t(M) * E * 2); v.insert(v.end(), s.begin(), s.end()); }
                        return v;
                    };
                    const auto ref = run(*off, false, M, false);
                    CHECK(std::any_of(ref.begin() + long(size_t(M) * E * 4), ref.end(), [](uint8_t b) { return b != 0; }));
                    for (int k = 0; k < 2; ++k) {
                        const uint64_t c0 = on->preexport_i8_consumed();
                        CHECK(run(*on, true, M, false) == ref);
                        CHECK(on->preexport_i8_consumed() == c0 + 1);
                        CHECK(std::any_of(got_tok.begin(), got_tok.end(), [](int t) { return t != 0; }));
                    }
                    const uint64_t c1 = on->preexport_i8_consumed();
                    const auto none = [&] { return on->preexport_i8_consumed() == c1 && std::none_of(got_tok.begin(), got_tok.end(), [](int t) { return t != 0; }); };
                    CHECK(run(*on, false, M, false) == ref && none());              // FP16 pre-export
                    if (M > 1) CHECK(run(*on, true, M - 1, false) == ref && none()); // other row count: packed again
                    CHECK(run(*off, true, M, false) == ref && none());              // switched off
                    const std::vector<uint8_t> f(ref.begin(), ref.begin() + long(size_t(M) * E * 4));
                    CHECK(run(*on, true, M, true) == f && none());                  // FP32 wire
                    compared += (M > 1 ? 6 : 5);   // against ref
                }
            }
        std::printf("dispatch parallel=%d ok\n", int(on->parallel_dispatch_enabled()));
        std::fflush(stdout);
    }
    std::printf("%d exchanges bit-equal\nw28z ep gpu PASS\n", compared);
    for (int r = 0; r < R; ++r) for (void* p : {(void*)hd[size_t(r)], (void*)x[size_t(r)], (void*)sh[size_t(r)], (void*)out[size_t(r)], (void*)seen[size_t(r)]}) sycl::free(p, q[size_t(r)]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
#endif
