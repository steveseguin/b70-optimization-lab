// Issue #242 (Wave-22Q): Gemma-4 mirrored SWA K/V ring, Card-4 0-ULP parity + ABBA timing.
// Linear K/V (ctx rows) vs ring K/V (2*cap rows), both written by the unchanged launch_kv_write_{f16,q8} and read
// by the unchanged launch_gqa_attn_impl with swa_window = W; the ring side uses the translated position
// (gemma4_ring::translate) and one mirror launch. Outputs must match bit for bit, FP16 and Q8_0.
#include "xe2_ops.hpp"
#include "gemma4_swa_kv_ring.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace R = b70::gemma4_ring;
using namespace b70;

constexpr int W = 512, NH = 8, NKV = 1, HD = 256, KVD = NKV * HD, CTX = 4608;
bool g_no_mirror = false;   // --no-mirror negative control: parity must then FAIL (the mirror is load-bearing)

template <class T> T* dev_alloc(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    if (!p) throw std::runtime_error("malloc_device");
    q.memset(p, 0, n * sizeof(T)).wait();
    return p;
}

struct Side {
    sycl::half *k16 = nullptr, *v16 = nullptr, *ksc = nullptr, *vsc = nullptr;
    int8_t *k8 = nullptr, *v8 = nullptr;
    void alloc(sycl::queue& q, int rows) {
        const size_t e = size_t(rows) * KVD, s = size_t(rows) * (KVD / 32);
        k16 = dev_alloc<sycl::half>(q, e); v16 = dev_alloc<sycl::half>(q, e);
        k8 = dev_alloc<int8_t>(q, e); v8 = dev_alloc<int8_t>(q, e);
        ksc = dev_alloc<sycl::half>(q, s); vsc = dev_alloc<sycl::half>(q, s);
    }
    void free(sycl::queue& q) { for (void* p : {(void*)k16, (void*)v16, (void*)ksc, (void*)vsc, (void*)k8, (void*)v8}) sycl::free(p, q); }
};

template <bool Q8>
void step(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, Side& s, const float* dq, const float* dk, const float* dv, float* out, int M, int pos,
          bool ring, int cap) {
    if constexpr (!Q8) launch_kv_write_f16(q, dk, dv, s.k16, s.v16, M, pos, NKV, HD);
    else launch_kv_write_q8(q, dk, dv, s.k8, s.ksc, s.v8, s.vsc, M, pos, NKV, HD);
    if (ring && !g_no_mirror) {
        if constexpr (!Q8) R::launch_mirror(q, false, s.k16, s.v16, nullptr, nullptr, pos, M, cap, KVD);
        else R::launch_mirror(q, true, s.k8, s.v8, s.ksc, s.vsc, pos, M, cap, KVD);
    }
    if constexpr (!Q8) launch_gqa_attn_impl<false>(q, dq, s.k16, s.v16, nullptr, nullptr, nullptr, nullptr, out, M, pos, NH, NKV, HD, 1.0f, W, nullptr, 0, &splitk_ws);
    else launch_gqa_attn_impl<true>(q, dq, nullptr, nullptr, s.k8, s.ksc, s.v8, s.vsc, out, M, pos, NH, NKV, HD, 1.0f, W, nullptr, 0, &splitk_ws);
}

template <bool Q8>
int parity(sycl::queue& q) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, W, NH, HD, W));
    const int cap = R::ring_cap(W);
    Side lin, rng;
    lin.alloc(q, CTX);
    rng.alloc(q, R::ring_rows(W));
    R::Config cfg; cfg.active = true; cfg.window = W; cfg.cap = cap;
    const int maxM = R::ring_max_m(W);
    float* dq = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* dk = dev_alloc<float>(q, size_t(maxM) * KVD);
    float* dv = dev_alloc<float>(q, size_t(maxM) * KVD);
    float* o1 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* o2 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    std::mt19937 rng_(Q8 ? 7 : 3);
    std::normal_distribution<float> nd(0.f, 1.f);
    // Prefill chunks (max M, odd sizes, split-K straddles), then decode / small MTP-like batches.
    std::vector<int> ms = {maxM, 1, 7, maxM, 300, 2, 8, 33, 64, 128, maxM, 5, 1, 1, 3, 255, 256, 257, maxM};
    int pos = 0, calls = 0, bad = 0;
    size_t idx = 0;
    std::vector<float> h1, h2, hq, hk, hv;
    while (pos < CTX - 1) {
        int M = ms[idx++ % ms.size()];
        if (idx > ms.size()) M = (idx % 3 == 0) ? 1 + int(idx % 8) : M;   // mix decode-sized steps late
        M = std::min(M, CTX - pos);
        hq.resize(size_t(M) * NH * HD); hk.resize(size_t(M) * KVD); hv.resize(size_t(M) * KVD);
        for (float& x : hq) x = nd(rng_);
        for (float& x : hk) x = nd(rng_);
        for (float& x : hv) x = nd(rng_);
        q.memcpy(dq, hq.data(), hq.size() * 4); q.memcpy(dk, hk.data(), hk.size() * 4); q.memcpy(dv, hv.data(), hv.size() * 4);
        step<Q8>(q, splitk_ws, lin, dq, dk, dv, o1, M, pos, false, cap);
        const int rp = R::translate(cfg, pos, M);
        step<Q8>(q, splitk_ws, rng, dq, dk, dv, o2, M, rp, true, cap);
        q.wait();
        h1.resize(size_t(M) * NH * HD); h2.resize(h1.size());
        q.memcpy(h1.data(), o1, h1.size() * 4); q.memcpy(h2.data(), o2, h2.size() * 4).wait();
        if (std::memcmp(h1.data(), h2.data(), h1.size() * 4) != 0) {
            size_t n = 0; for (size_t i = 0; i < h1.size(); ++i) n += std::memcmp(&h1[i], &h2[i], 4) != 0;
            std::printf("MISMATCH %s pos0=%d M=%d ring_pos0=%d diff_elems=%zu\n", Q8 ? "q8" : "f16", pos, M, rp, n);
            ++bad;
        }
        pos += M; ++calls;
    }
    // Rewind guard: a deep rewind must throw.
    bool threw = false;
    try { (void)R::translate(cfg, pos - cap, 1); } catch (const std::exception&) { threw = true; }
    // A short (speculative) rewind inside the slack stays legal and exact: covered by translate() bounds.
    std::printf("PARITY %s calls=%d final_pos=%d mismatches=%d deep_rewind_refused=%d\n", Q8 ? "q8" : "f16", calls, pos, bad,
                threw ? 1 : 0);
    lin.free(q); rng.free(q);
    for (float* p : {dq, dk, dv, o1, o2}) sycl::free(p, q);
    return bad + (threw ? 0 : 1);
}

template <bool Q8>
void abba(sycl::queue& q) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, W, NH, HD, W));
    const int cap = R::ring_cap(W);
    Side lin, rng;
    lin.alloc(q, CTX);
    rng.alloc(q, R::ring_rows(W));
    float* dq = dev_alloc<float>(q, size_t(NH) * HD);
    float* dk = dev_alloc<float>(q, KVD);
    float* dv = dev_alloc<float>(q, KVD);
    float* o = dev_alloc<float>(q, size_t(NH) * HD);
    const int pos0 = CTX - 600;
    auto run = [&](bool ring) {
        R::Config cfg; cfg.active = true; cfg.window = W; cfg.cap = cap;
        const int iters = 400;
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            const int pos = pos0 + i;
            if (ring) step<Q8>(q, splitk_ws, rng, dq, dk, dv, o, 1, R::translate(cfg, pos, 1), true, cap);
            else step<Q8>(q, splitk_ws, lin, dq, dk, dv, o, 1, pos, false, cap);
        }
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    run(false); run(true);   // JIT/first-touch only
    const double a1 = run(false), b1 = run(true), b2 = run(true), a2 = run(false);
    std::printf("ABBA %s decode step (write+attn[+mirror]) us: linear %.2f %.2f ring %.2f %.2f ratio %.3f\n",
                Q8 ? "q8" : "f16", a1, a2, b1, b2, (b1 + b2) / (a1 + a2));
    lin.free(q); rng.free(q);
    for (float* p : {dq, dk, dv, o}) sycl::free(p, q);
}
}  // namespace

int main(int argc, char** argv) {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device %s in_order=%d cap=%d rows=%d (linear %d) maxM=%d\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), q.is_in_order() ? 1 : 0,
                R::ring_cap(W), R::ring_rows(W), CTX, R::ring_max_m(W));
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    g_no_mirror = argc > 1 && std::string(argv[1]) == "--no-mirror";
    int bad = parity<false>(q) + parity<true>(q);
    if (bench) { abba<false>(q); abba<true>(q); }
    std::printf("%s\n", bad == 0 ? "PASS 0-ULP" : "FAIL");
    return bad == 0 ? 0 : 1;
}
