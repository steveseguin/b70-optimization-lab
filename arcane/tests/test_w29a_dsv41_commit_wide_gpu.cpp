// Wave-29A (Card 4): dsv41_commit_fast::try_commit_wide against M calls of commit_compressed_source, bit for bit.
// Modes: gate (memcmp of every slot's rows and pending state) | abba (the four sources of one step, idx_k included).
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        <arcane includes> -Isrc/models -fsycl-targets=intel_gpu_bmg_g31 <this file>
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY)
#include <cstdio>
int main() { std::puts("SKIPPED: needs SYCL GPU build"); return 0; }
#else
#include "deepseek41_commit_fast.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
namespace cf = b70::dsv41_commit_fast;
using hf = sycl::half;
namespace {
constexpr int S = 32, D = kHeadDim, IK = kIdxDim, CTX = 64, GUARD = 64;
constexpr float EPS = 1e-6f;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) {
    ++cases;
    if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); }
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(size_t i, uint32_t seed) {
    const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
}
struct Mat { bool matmul, gemm, dpas, slm; };   // the switches of matmul_f32_f32acc

struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    std::array<CompressedSourceCache, S> c[2];
    int slots;
    float *kv, *gate, *cn, *kn, *wk, *sc, *si;
    int32_t* sp;
    int ratio;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    void fill(float* p, size_t n, uint32_t seed, float s, float add = 0.f) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = uni(i, seed) * s + add; });
    }
    Rig(sycl::queue& queue, int r, int ctx = CTX, int n = S) : q(queue), slots(n), ratio(r) {
        for (auto& a : c) for (int s = 0; s < slots; ++s) a[size_t(s)].init(q, ratio, ctx);
        kv = get<float>(S * D); gate = get<float>(S * D); cn = get<float>(D); kn = get<float>(IK);
        wk = get<float>(IK * D); sc = get<float>(S * D + GUARD); si = get<float>(S * IK + GUARD); sp = get<int32_t>(S + GUARD);
        fill(cn, D, 3, .5f, 1.f); fill(kn, IK, 4, .5f, 1.f); fill(wk, IK * D, 5, .05f);
        state(1);
    }
    ~Rig() {
        q.wait();
        for (auto& a : c) for (auto& x : a) x.free(q);
        for (void* p : v) sycl::free(p, q);
    }
    void state(uint32_t seed) { fill(kv, S * D, seed * 2 + 100, 3.f); fill(gate, S * D, seed * 2 + 101, 4.f); }
    // Rows that are zero, subnormal, huge, Inf and NaN, and gates that saturate the exponentials.
    void special() {
        const float bad[6] = {INFINITY, NAN, -INFINITY, 3e38f, 1e-40f, -0.0f};
        q.memset(kv + 1 * D, 0, D * 4);
        q.parallel_for(sycl::range<1>(D), [k = kv](sycl::id<1> i) { k[4 * D + i] *= 1e-39f; k[7 * D + i] *= 1e37f; });
        q.memcpy(kv + 9 * D + 77, bad, 24).wait();
        q.memcpy(kv + 12 * D + 500, bad + 1, 4).wait();
        q.memcpy(kv + 15 * D + 3, bad + 3, 12).wait();
        q.memcpy(gate + 18 * D + 5, bad, 24).wait();
        q.parallel_for(sycl::range<1>(D), [g = gate](sycl::id<1> i) { g[21 * D + i] *= 1e3f; });
        q.wait();
    }
    auto idx(Mat x, bool swamp = false) {
        return [=, this](const float* a, float* o, int rows) {
            matmul_f32_f32acc(q, wk, a, o, rows, IK, D, nullptr, x.matmul, x.gemm, x.dpas, x.slm);
            if (swamp) q.parallel_for(sycl::range<1>(size_t(rows) * IK), [=](sycl::id<1> i) { if (i % 640 == 3) o[i] = 0.f; });
        };
    }
    void loop(const std::array<int32_t, S>& pos, const std::array<int, S>& slot, int M, Mat x) {
        for (int m = 0; m < M; ++m)
            commit_compressed_source(q, c[0][size_t(slot[size_t(m)])], kv + size_t(m) * D, ratio == 2 ? gate + size_t(m) * D : nullptr, cn, kn, pos[size_t(m)], 1, EPS,
                                     sc, si, sp, idx(x));
    }
    bool wide(const std::array<int32_t, S>& pos, const std::array<int, S>& slot, int M, Mat x, int arm = 1, bool swamp = false) {
        std::array<const CompressedSourceCache*, S> p{};
        for (int m = 0; m < M && m < S; ++m) p[size_t(m)] = &c[arm][size_t(slot[size_t(m)])];
        return cf::try_commit_wide(q, p, pos, M, kv, ratio == 2 ? gate : nullptr, cn, kn, EPS, sc, si, idx(x, swamp));
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
    // Both arms, all 32 slots, everything they own.
    bool same() {
        for (int s = 0; s < S; ++s) {
            const auto &a = c[0][size_t(s)], &b = c[1][size_t(s)];
            const size_t n = size_t(a.max_rows) * kCompRowHalfs;
            if (std::memcmp(rd(a.rows_f16, n).data(), rd(b.rows_f16, n).data(), n * 2)) return false;
            if (ratio == 2 && std::memcmp(rd(a.pending_kv, 2 * D).data(), rd(b.pending_kv, 2 * D).data(), 2 * D * 4)) return false;
        }
        return true;
    }
    void clear() { for (auto& a : c) for (auto& x : a) x.reset(q); }
};

const Mat mats[] = {{true, true, false, true}, {true, true, true, true}, {true, false, false, true},
                    {false, false, false, true}, {true, true, true, false}};
const char* mat_name[] = {"lossless esimd", "balanced f32_dpas", "lossless slm", "direct", "balanced dpas no slm"};

void gate(sycl::queue& q) {
    static float a[IK * D], b[S * D], o[S * IK];
    for (int M = 1; M <= S; ++M) {   // idx_k never takes the DPAS path in a wide step
        const auto p = detail::validate_matmul_f32(a, b, o, M, IK, D, nullptr, true, true, true, true);
        check(p == detail::F32Path::esimd, "idx_k path at M=" + std::to_string(M));
    }
    std::array<int, S> perm{};
    for (int m = 0; m < S; ++m) perm[size_t(m)] = (m * 13 + 5) % S;
    for (int ratio : {1, 2})
        for (int x = 0; x < 5; ++x) {
            Rig t(q, ratio);
            for (int M : {2, 3, 7, 8, 15, 16, 17, 31, 32})
                for (int pat = 0; pat < 7; ++pat) {
                    // 0 all even, 1 all odd, 2 mixed, 3 one odd row, 4 position 0, 5 the last position, 6 one even row
                    std::array<int32_t, S> pos{};
                    for (int m = 0; m < M; ++m)
                        pos[size_t(m)] = pat == 0 ? 2 * (m % 30) : pat == 1 ? 2 * (m % 30) + 1 : pat == 2 ? int(mix(uint32_t(m * 7 + M)) % CTX)
                                       : pat == 3 ? 2 * m + (m == M / 2) : pat == 4 ? 0 : pat == 5 ? CTX - 1 : 2 * (m % 30) + (m != M - 1);
                    t.clear();
                    bool ok = true;
                    // Four tokens in a row: pending rows written by one call are read by the next.
                    for (int step = 0; step < 4; ++step) {
                        t.state(uint32_t(step + pat * 4 + M * 64));
                        if (step == 2) t.special();
                        t.loop(pos, perm, M, mats[x]);
                        ok &= t.wide(pos, perm, M, mats[x]);
                        for (int m = 0; m < M; ++m) if (pos[size_t(m)] + 1 < CTX) ++pos[size_t(m)];
                    }
                    q.wait_and_throw();
                    check(ok && t.same(), "ratio " + std::to_string(ratio) + " " + mat_name[x] + " M=" + std::to_string(M) +
                          " pattern " + std::to_string(pat));
                }
        }
    // Long positions: 512 K tokens, two slots.
    for (int ratio : {1, 2}) {
        Rig t(q, ratio, 1 << 19, 2);
        for (int p : {65535, 262143, 524286, 524287}) {
            const std::array<int32_t, S> pos{p, p - 40001};
            t.state(uint32_t(p));
            t.loop(pos, {0, 1}, 2, mats[0]);
            bool ok = t.wide(pos, {0, 1}, 2, mats[0]);
            q.wait_and_throw();
            for (int m = 0; m < 2; ++m) {
                const size_t o = size_t(pos[size_t(m)] / ratio) * kCompRowHalfs;
                ok &= !std::memcmp(t.rd(t.c[0][size_t(m)].rows_f16 + o, kCompRowHalfs).data(),
                                   t.rd(t.c[1][size_t(m)].rows_f16 + o, kCompRowHalfs).data(), kCompRowHalfs * 2);
            }
            check(ok, "ratio " + std::to_string(ratio) + " position " + std::to_string(p));
        }
    }
    // Refusals. Nothing may be submitted: both arms stay equal to the reset caches, scratch keeps its fill.
    {
        Rig t(q, 2), one(q, 1);
        std::array<int32_t, S> pos{};
        std::array<int, S> slot{};
        for (int m = 0; m < S; ++m) { pos[size_t(m)] = m; slot[size_t(m)] = m; }
        q.memset(t.sc, 0x5a, (S * D + GUARD) * 4);
        auto dup = slot; dup[5] = 4;   // a shared slot: row 5 needs the pending row that row 4 writes
        check(!t.wide(pos, dup, 8, mats[0]), "refuses a shared slot");
        check(!t.wide(pos, slot, 1, mats[0]) && !t.wide(pos, slot, 0, mats[0]) && !t.wide(pos, slot, 33, mats[0]), "refuses M");
        for (int bad : {-1, CTX, INT32_MAX}) { auto p = pos; p[3] = bad; check(!t.wide(p, slot, 8, mats[0]), "refuses position " + std::to_string(bad)); }
        std::array<const CompressedSourceCache*, S> c{};
        for (int m = 0; m < 8; ++m) c[size_t(m)] = &t.c[1][size_t(m)];
        const auto go = [&](const float* kv, const float* gate, float* sc, float* si, float eps = EPS) {
            return cf::try_commit_wide(q, c, pos, 8, kv, gate, t.cn, t.kn, eps, sc, si, t.idx(mats[0]));
        };
        check(!go(t.kv, nullptr, t.sc, t.si) && !go(nullptr, t.gate, t.sc, t.si), "refuses null state");
        check(!go(t.kv, t.gate, t.kv, t.si) && !go(t.kv, t.gate, t.sc, t.sc + 8 * D - 1), "refuses overlapping scratch");
        check(!go(t.kv, t.gate, reinterpret_cast<float*>(reinterpret_cast<char*>(t.sc) + 2), t.si), "refuses misaligned");
        check(!go(t.kv, t.gate, t.sc, t.si, 0.f), "refuses epsilon");
        c[2] = &one.c[1][2];
        check(!go(t.kv, t.gate, t.sc, t.si), "refuses mixed ratios");
        c[2] = nullptr;
        check(!go(t.kv, t.gate, t.sc, t.si), "refuses a null cache");
        const auto h = t.rd(reinterpret_cast<const uint32_t*>(t.sc), S * D + GUARD);
        check(std::all_of(h.begin(), h.end(), [](uint32_t x) { return x == 0x5a5a5a5au; }) && t.same(), "refusals submit nothing");
        // The scratch past the completed rows stays, and a changed index key is noticed.
        check(t.wide(pos, slot, 32, mats[0]), "accepts");
        const auto g = t.rd(reinterpret_cast<const uint32_t*>(t.sc), S * D + GUARD);
        check(std::all_of(g.begin() + 16 * D, g.end(), [](uint32_t x) { return x == 0x5a5a5a5au; }), "scratch bound");
        t.clear();
        t.loop(pos, slot, 32, mats[0]);
        check(t.wide(pos, slot, 32, mats[0], 1, true) && !t.same(), "negative control");
    }
}

void abba(sycl::queue& q) {
    constexpr size_t N = (96u << 20) / 4;   // read-only eviction: no write-back is billed to the timed calls
    Rig one(q, 1), two(q, 2);
    uint32_t *ev = one.get<uint32_t>(N), *sink = one.get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    std::array<int, S> slot{};
    std::array<int32_t, S> pos{};
    for (int m = 0; m < S; ++m) { slot[size_t(m)] = m; pos[size_t(m)] = int(mix(uint32_t(m)) % CTX) / 2 * 2 + m % 2; }
    const auto time = [&](int arm, int M, int x, bool cold) {
        if (cold)
            q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) {
                uint32_t a = 0;
                for (size_t j = i[0]; j < N / 16; j += 4096) a += ev[j * 16];
                if (a == 0x12345678u) *sink = a;
            });
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        // One step: one source of ratio 1 and three of ratio 2, half of the slots at an odd position.
        for (int s = 0; s < 4; ++s) {
            Rig& t = s ? two : one;
            if (!arm) t.loop(pos, slot, M, mats[x]);
            else if (!t.wide(pos, slot, M, mats[x])) throw std::runtime_error("declined");
        }
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (const bool cold : {true, false})
        for (int x : {0, 1})
            for (int M : {2, 8, 16, 24, 32}) {
                std::vector<double> a, b;
                time(0, M, x, cold); time(1, M, x, cold);
                for (int r = 0; r < 11; ++r) {
                    a.push_back(time(0, M, x, cold)); b.push_back(time(1, M, x, cold));
                    b.push_back(time(1, M, x, cold)); a.push_back(time(0, M, x, cold));
                }
                printf("%s %-18s M=%-2d  4 sources  %8.1f -> %7.1f us  %.2fx\n", cold ? "cold" : "warm", mat_name[x], M, med(a), med(b), med(a) / med(b));
                fflush(stdout);
            }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "abba") { abba(q); return 0; }
    if (mode != "gate") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    gate(q);
    printf("%s commit: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
