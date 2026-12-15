// Wave-20R Track B (Z140). DeepSeek-V4.1-Flash-1214:
//  B1: cooperative SLM-unpacked Q5_K prefill V3 (EsimdDsv41Q5KPrefillV3Kernel), 0-ULP vs the
//      shipped V2/Wave-20M dispatch, Card 5 ABBA per shape and M.
//  B2: issue #440 lossless raw-Q5_K wo_a (one deinterleave + 8 raw project_rows + one interleave),
//      0-ULP vs 8 x (extract + project_rows + insert) for M = 1..8 incl. adversarial inputs, ABBA.
#include "deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

const void* A(uintptr_t v) { return reinterpret_cast<const void*>(v); }

void cpu_tests() {
    // V3 selection tables only produce encodings the dispatchers implement.
    for (int n : {5120, 32768, 2304, 1280, 512, 1024})
        for (int m : {16, 64, 256, 512, 1024}) {
            const int c = pf::q5k_v3_dense_cfg(n, m);
            check(c == 0 || c == 42 || c == 46 || c == 84, "dense v3 cfg");
        }
    for (int m : {16, 64, 256, 512, 1024}) {
        const int c = pf::q5k_v3_woa_cfg(m);
        check(c == 0 || c == 42, "woa v3 cfg (CAT_HF exchange needs RP * MT_M <= 16)");
    }
    check(pf::kWoaRawRowBytes == 2816, "raw Q5_K row bytes");
    // valid_lossless_woa_io.
    const uintptr_t w = 0x10000000, x = 0x40000000, c = 0x48000000, si = 0x50000000, so = 0x58000000;
    auto io = [&](uintptr_t W, uintptr_t X, uintptr_t C, uintptr_t SI, uintptr_t SO, int m) {
        return pf::valid_lossless_woa_io(A(W), A(X), A(C), A(SI), A(SO), m);
    };
    for (int m = 2; m <= 8; ++m) check(io(w, x, c, si, so, m), "lossless io ok");
    check(!io(w, x, c, si, so, 1) && !io(w, x, c, si, so, 9) && !io(w, x, c, si, so, 0), "lossless M range");
    check(!io(0, x, c, si, so, 2) && !io(w, 0, c, si, so, 2) && !io(w, x, 0, si, so, 2) && !io(w, x, c, 0, so, 2) &&
          !io(w, x, c, si, 0, 2), "lossless null");
    check(!io(w, x + 16, c, si, so, 2) && !io(w, x, c + 32, si, so, 2) && !io(w, x, c, si + 4, so, 2) &&
          !io(w, x, c, si, so + 48, 2), "lossless alignment");
    const size_t xb = size_t(8) * pf::kWoaXPitch * 4u, wb = size_t(8) * 1024 * 2816;
    check(!io(w, x, c, x + 64, so, 8) && !io(w, x, c, si, w + 64, 8) && !io(w, x, x, si, so, 2) &&
          !io(w, x, c, si, si + 64, 2) && !io(w, x, w + wb - 64, si, so, 2), "lossless overlap");
    check(io(w, x, c, x + xb, so, 8), "lossless adjacent");
    check(!io(w, x, c, UINTPTR_MAX - 4095, so, 2) && !io(w, x, UINTPTR_MAX - 4095, si, so, 2), "lossless wrap");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read(size_t count) const {
        std::vector<T> v(count);
        q.wait_and_throw();
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

Bytes weights(int N, int K, std::mt19937& rng) {
    const size_t block = ggml_block_bytes(GGML_Q5_K);
    Bytes w(size_t(N) * ggml_row_bytes(GGML_Q5_K, K));
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = (4u << 10) | (rng() & 1023u), dm = (8u << 10) | (rng() & 1023u);
        std::memcpy(w.data() + i, &d, 2);
        std::memcpy(w.data() + i + 2, &dm, 2);
    }
    return w;
}

template<class Launch>
double bench(sycl::queue& q, Launch launch, int iters) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < iters; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / iters;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

// A B B A; each arm a median of five means.
template<class Fa, class Fb>
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b, int iters = 10) {
    const double a1 = bench(q, a, iters), b1 = bench(q, b, iters), b2 = bench(q, b, iters), a2 = bench(q, a, iters);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

struct Row {
    std::string label, cand;
    int M;
    double base, us;
    bool exact;
};
std::vector<Row> ptable, ltable;
int parity_ok = 0, parity_total = 0;

void parity(bool ok, const char* what) {
    ++parity_total;
    parity_ok += ok;
    check(ok, what);
}

// ---- B1 dense: shipped V2/Wave-20M dispatch vs V3 candidates ----
void dense_prefill(sycl::queue& q, std::mt19937& rng) {
    struct Shape {
        const char* label;
        int N, K;
    };
    const Shape shapes[] = {{"wo_b", 5120, 8192},    {"wq_b", 32768, 1280}, {"wq_a", 1280, 5120},
                            {"wkv", 512, 5120},      {"sh_gate/up", 2304, 5120}, {"sh_down", 5120, 2304}};
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int MM = 512;
    for (const auto& s : shapes) {
        Buffer<uint8_t> w(q, weights(s.N, s.K, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, s.N, s.K), "repack");
        Floats x(size_t(MM) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), xs(q, size_t(MM) * s.K / 32), yb(q, size_t(MM) * s.N), yc(q, size_t(MM) * s.N);
        Buffer<hf> xh(q, size_t(MM) * s.K);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, s.K);
        for (int M : {64, 256, 512}) {
            // Shipped selection with allow_v3 = false, independent of the q5k_wins gate.
            auto base = [&] {
                if (pf::q5k_v2_dense_rp(s.N, M) == 4)
                    pf::launch_dsv41_q5k_wg1<4, 2, 4, false, false, true>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr,
                                                                           M, s.N, s.K, 1, s.K, s.N);
                else if (pf::q5k_rows_per_thread(s.N, M) == 2)
                    pf::launch_dsv41_q5k_wg1<4, 4, 2>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr, M, s.N, s.K, 1,
                                                      s.K, s.N);
                else
                    pf::launch_dsv41_q5k_wg1<4, 4, 1>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr, M, s.N, s.K, 1,
                                                      s.K, s.N);
            };
            base();
            const Floats ref = yb.read(size_t(M) * s.N);
            auto cand = [&](const char* name, auto launch) {
                q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
                launch();
                const Floats got = yc.read(size_t(MM) * s.N);
                const bool ok = std::memcmp(got.data(), ref.data(), ref.size() * 4) == 0 &&
                                std::all_of(got.begin() + ref.size(), got.end(), [](float v) { return v == -777.0f; });
                if (!ok) std::fprintf(stderr, "%s %s M=%d not 0-ULP vs V2\n", s.label, name, M);
                parity(ok, "dense v3 0-ULP");
                const auto [tb, tc] = abba(q, base, launch);
                ptable.push_back({s.label, name, M, tb, tc, ok});
            };
            cand("v3 MT4 WN2 RP4", [&] {
                pf::launch_dsv41_q5k_v3<4, 2, 4>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M, s.N, s.K, 1, s.K, s.N);
            });
            cand("v3 MT4 WN2 RP6", [&] {
                pf::launch_dsv41_q5k_v3<4, 2, 6>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M, s.N, s.K, 1, s.K, s.N);
            });
            cand("v3 MT8 WN2 RP4", [&] {
                pf::launch_dsv41_q5k_v3<8, 2, 4>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M, s.N, s.K, 1, s.K, s.N);
            });
            // Shipped entry: v3 on/off both 0-ULP.
            for (bool v3 : {true, false}) {
                q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
                if (pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, xs.p, yc.p, M, s.N, s.K, true, v3))
                    parity(same(yc.read(size_t(M) * s.N), ref), "dense entry 0-ULP");
            }
        }
    }
}

// ---- B1 grouped wo_a (CAT_HF, null FP32 cat as in production) ----
void woa_prefill(sycl::queue& q, std::mt19937& rng) {
    constexpr int G = pf::kWoaGroups, N = pf::kWoaN, K = pf::kWoaK, XP = pf::kWoaXPitch, YP = pf::kWoaYPitch;
    constexpr int MM = 512;
    const size_t gbytes = size_t(N) * ggml_row_bytes(GGML_Q5_K, K);
    Bytes raw;
    for (int g = 0; g < G; ++g) {
        const Bytes part = weights(N, K, rng);
        raw.insert(raw.end(), part.begin(), part.end());
    }
    Buffer<uint8_t> w(q, raw);
    for (int g = 0; g < G; ++g)
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p + g * gbytes, N, K), "repack");
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    Floats x(size_t(MM) * XP);
    for (auto& v : x) v = dist(rng);
    Buffer<float> dx(q, x), xs(q, size_t(MM) * XP / 32), yb(q, size_t(MM) * YP), ysb(q, size_t(MM) * YP / 32),
        yc(q, size_t(MM) * YP), ysc(q, size_t(MM) * YP / 32);
    Buffer<hf> xh(q, size_t(MM) * XP), yhb(q, size_t(MM) * YP), yhc(q, size_t(MM) * YP);
    pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, XP);
    for (int M : {64, 256, 512}) {
        // FP32 reference cat from Wave-20M (the V2 path never writes it).
        pf::launch_dsv41_q5k_wg1<4, 4, 1, true, true>(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p, M, N, K, G, XP, YP);
        const Floats rf = yb.read(size_t(M) * YP), rs = ysb.read(size_t(M) * YP / 32);
        const auto rh = yhb.read(size_t(M) * YP);
        auto base = [&] {
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhb.p, ysb.p, M, true, false),
                  "woa base");
        };
        auto cand = [&] {
            pf::launch_dsv41_q5k_v3<4, 2, 4, true, true>(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, M, N, K, G, XP,
                                                         YP);
        };
        q.fill(ysc.p, -777.0f, size_t(MM) * YP / 32);
        q.fill(yhc.p, hf(-777.0f), size_t(MM) * YP).wait_and_throw();
        cand();
        bool ok = same(yhc.read(size_t(M) * YP), rh) && same(ysc.read(size_t(M) * YP / 32), rs);
        // With an FP32 cat as well.
        q.fill(yc.p, -777.0f, size_t(MM) * YP).wait_and_throw();
        pf::launch_dsv41_q5k_v3<4, 2, 4, true, true>(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, M, N, K, G, XP, YP);
        ok = ok && same(yc.read(size_t(M) * YP), rf) && same(yhc.read(size_t(M) * YP), rh);
        if (!ok) std::fprintf(stderr, "wo_a v3 M=%d mismatch\n", M);
        parity(ok, "wo_a v3 0-ULP");
        const auto [tb, tc] = abba(q, base, cand);
        ptable.push_back({"wo_a(grp)", "v3 MT4 WN2 RP4", M, tb, tc, ok});
        for (bool v3 : {true, false}) {
            q.fill(yhc.p, hf(-777.0f), size_t(MM) * YP).wait_and_throw();
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, M, true, v3),
                  "woa entry");
            parity(same(yhc.read(size_t(M) * YP), rh) && same(ysc.read(size_t(M) * YP / 32), rs), "woa entry 0-ULP");
        }
    }
}

// ---- B2 lossless raw-Q5_K wo_a ----
void lossless_woa(sycl::queue& q, std::mt19937& rng) {
    constexpr int G = pf::kWoaGroups, N = pf::kWoaN, K = pf::kWoaK, XP = pf::kWoaXPitch, YP = pf::kWoaYPitch;
    Bytes raw;
    for (int g = 0; g < G; ++g) {
        const Bytes part = weights(N, K, rng);
        raw.insert(raw.end(), part.begin(), part.end());
    }
    check(raw.size() == size_t(G) * N * pf::kWoaRawRowBytes, "raw wo_a bytes");
    Buffer<uint8_t> w(q, raw);
    auto make_x = [&](int kind) {
        Floats x(size_t(8) * XP);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (int m = 0; m < 8; ++m) {
            float* r = x.data() + size_t(m) * XP;
            for (int k = 0; k < XP; ++k) {
                float v = dist(rng);
                if (kind == 1) {
                    switch (m) {
                        case 0: v = (k % 2 ? -1.0f : 1.0f) * 65536.0f + v * 1e-3f; break;   // cancellation
                        case 1: v = 1.0f; break;                                            // ties
                        case 2: v = (k % 3) ? -0.0f : 0.0f; break;                          // signed zeros
                        case 3: v = std::ldexp(v, -140); break;                             // subnormals
                        case 4: v = (k % 64 < 32) ? 3.0e4f : -3.0e4f; break;               // block cancel
                        case 5: v = std::ldexp(v, (k % 7) * 9 - 30); break;                // wide range
                        case 6: v = (k % 5 == 0) ? std::numeric_limits<float>::denorm_min() : -v; break;
                        default: break;
                    }
                }
                r[k] = v;
            }
        }
        return x;
    };
    Buffer<float> grp_in(q, size_t(8) * K), grp_out(q, size_t(8) * N), sin(q, size_t(8) * XP),
        sout(q, size_t(8) * YP), cb(q, size_t(8) * YP), cc(q, size_t(8) * YP);
    for (int kind : {0, 1}) {
        Buffer<float> dx(q, make_x(kind));
        for (int M = 1; M <= 8; ++M) {
            auto base = [&] {  // project_attn_out_dense lossless wo_a loop with project_rows
                for (int g = 0; g < G; ++g) {
                    const uint8_t* wg = w.p + size_t(g) * N * pf::kWoaRawRowBytes;
                    auto rows = [&](const float* x, float* y) {
                        for (int off = 0; off < M;) {
                            const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
                            launch_gemm(q, GGML_Q5_K, wg, x + size_t(off) * K, y + size_t(off) * N, N, K, n, nullptr,
                                        false, false, false, false);
                            off += n;
                        }
                    };
                    if (M == 1) {
                        rows(dx.p + size_t(g) * K, cb.p + size_t(g) * N);
                        continue;
                    }
                    dsv41_attn::extract_wo_a_group_in(q, dx.p, grp_in.p, M, g);
                    rows(grp_in.p, grp_out.p);
                    dsv41_attn::insert_wo_a_group_out(q, grp_out.p, cb.p, M, g);
                }
            };
            auto cand = [&] {
                check(pf::try_launch_dsv41_lossless_strided_woa_q5k(q, w.p, dx.p, cc.p, M, sin.p, sout.p),
                      "lossless entry ran");
            };
            q.fill(cb.p, -777.0f, size_t(8) * YP).wait_and_throw();
            base();
            const Floats ref = cb.read(size_t(8) * YP);
            if (M == 1) {
                check(!pf::try_launch_dsv41_lossless_strided_woa_q5k(q, w.p, dx.p, cc.p, 1, sin.p, sout.p),
                      "lossless M=1 declined");
                if (kind == 0) {
                    const double tb = bench(q, base, 20);
                    ltable.push_back({"wo_a raw", "M=1 not dispatched", 1, tb, tb, true});
                }
                continue;
            }
            q.fill(cc.p, -777.0f, size_t(8) * YP).wait_and_throw();
            cand();
            const Floats got = cc.read(size_t(8) * YP);
            const bool ok = same(got, ref);
            if (!ok) std::fprintf(stderr, "lossless wo_a kind=%d M=%d not 0-ULP\n", kind, M);
            parity(ok, "lossless wo_a 0-ULP");
            if (kind == 0 && (M == 5 || M == 6 || M == 8)) {
                const auto [tb, tc] = abba(q, base, cand, 20);
                ltable.push_back({"wo_a raw", "1 deint + 8 raw + 1 int", M, tb, tc, ok});
            }
        }
    }
    check(!pf::try_launch_dsv41_lossless_strided_woa_q5k(q, w.p, cb.p, cc.p, 9, sin.p, sout.p) &&
          !pf::try_launch_dsv41_lossless_strided_woa_q5k(q, w.p, cb.p, cb.p, 2, sin.p, sout.p), "lossless rejects");
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device=%s ZE_AFFINITY_MASK=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "(unset)");
    std::mt19937 rng(0x20e);
    lossless_woa(q, rng);
    woa_prefill(q, rng);
    dense_prefill(q, rng);
    auto print = [](const std::vector<Row>& t) {
        std::printf("\n%-11s %-24s %3s %10s %10s %8s %5s\n", "shape", "candidate", "M", "base_us", "cand_us",
                    "speedup", "0ULP");
        for (const auto& r : t)
            std::printf("%-11s %-24s %3d %10.2f %10.2f %8.3fx %5s\n", r.label.c_str(), r.cand.c_str(), r.M, r.base,
                        r.us, r.base / r.us, r.exact ? "yes" : "no");
    };
    print(ltable);
    print(ptable);
    std::printf("0-ULP parity memcmp==0: %d/%d\n", parity_ok, parity_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#ifdef TEST_GPU_MODE
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-20R FAIL: %s\n", e.what());
        return 1;
    }
}
