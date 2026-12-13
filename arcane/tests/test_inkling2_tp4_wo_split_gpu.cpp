// Wave-17U. Standalone G31 AOT test, ZE_AFFINITY_MASK=5, precise FP, contract off.
// Simulate all owners on one device. Time one rank's work, excluding barriers and P2P.
#include "tp_p2p_ink.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace tp = b70::ink_p2p;
constexpr int reps = 40, width = tp::width, cells = 8 * width;

struct Buffers {
    sycl::queue &q;
    std::vector<float *> ptrs;
    explicit Buffers(sycl::queue &queue) : q(queue) {}
    ~Buffers() {
        q.wait();
        for (float *p : ptrs) sycl::free(p, q);
    }
    float *alloc(size_t n) {
        float *p = sycl::aligned_alloc_device<float>(64, n + 1, q);
        if (!p) throw std::bad_alloc();
        ptrs.push_back(p);
        return p;
    }
};

template<class Launch>
double median(sycl::queue &q, int kernels, Launch launch) {
    launch();
    q.wait_and_throw();
    b70::ProfAccum events("wo", true);
    b70::ScopedProfSink sink(&events, "wo");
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

template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid launch accepted");
}

void check_args(Buffers &b) {
    auto &q = b.q;
    float *out = b.alloc(cells);
    const float *src[4];
    for (auto &p : src) p = b.alloc(cells) + 1;
    for (const float *p : src) {
        for (int off : {-1, 0, 1}) {
            reject([&] { tp::gather_wo_rows(q, 4, src, 2, const_cast<float *>(p) + off); });
            reject([&] { tp::wo_fold_split(q, 4, src, 2, const_cast<float *>(p) + off, false, 0); });
        }
        // Multi-segment overlap (segment 2 of 3 when not prefolded).
        reject([&] { tp::wo_fold_split(q, 4, src, 2, const_cast<float *>(p) + 5 * width, false, 0); });
    }
    reject([&] { tp::wo_fold_split(q, 4, src, 2, const_cast<float *>(src[0]) + width, true, 0); });
    reject([&] { tp::wo_fold_split(q, 4, src, 2, const_cast<float *>(src[3]) + 5 * width, true, 0); });
    reject([&] { tp::gather_wo_rows(q, 4, src, 0, out); });
    reject([&] { tp::gather_wo_rows(q, 4, src, 1, nullptr); });
    reject([&] { tp::wo_fold_split(q, 4, src, 0, out, false, 0); });
    reject([&] { tp::wo_fold_split(q, 4, src, 1, nullptr, false, 0); });
    for (int rank : {-1, 4})
        reject([&] { tp::wo_fold_split(q, 4, src, 1, out, false, rank); });
    src[3] = nullptr;
    reject([&] { tp::gather_wo_rows(q, 4, src, 1, out); });
    reject([&] { tp::wo_fold_split(q, 4, src, 1, out, false, 0); });
}

void equal(const uint32_t *ref, const uint32_t *got, size_t n, int rank, int t) {
    if (!std::memcmp(ref, got, n * sizeof(*ref))) return;
    size_t i = 0;
    while (ref[i] == got[i]) ++i;
    std::fprintf(stderr, "rank=%d row=%d [%zu] expected=%08x got=%08x\n", rank, t, i, ref[i], got[i]);
    throw std::runtime_error("0-ULP or row ownership check failed");
}

void run(sycl::queue &q, int n, int offset) {
    Buffers b(q);
    std::mt19937 rng(17021);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const float *src[4]{}, *src_done[4]{};
    float *done[4]{};
    float *ref = b.alloc(cells) + offset, *out = b.alloc(cells) + offset;
    for (int k = 0; k < n; ++k) {
        std::vector<float> v((12 / n) * cells);
        for (auto &x : v) x = dist(rng);
        for (size_t i = 0; i < v.size(); i += width) {
            v[i] = -0.0f;  // All segments negative zero, including the stored prefix.
            v[i + 1] = k == 0 ? -0.0f : 0.0f;
            v[i + 2] = k == 0 ? 0x1p60f : -0x1p60f;
        }
        float *p = b.alloc(v.size()) + offset;
        q.memcpy(p, v.data(), v.size() * sizeof(float)).wait_and_throw();
        src[k] = p;
        src_done[k] = done[k] = b.alloc(cells) + offset;
    }
    if (tp::burst::usable_exact(n, src, done[0]) != (offset == 0) ||
        tp::burst::usable_exact(n, src_done, out) != (offset == 0))
        throw std::runtime_error("unexpected SIMD path for alignment");

    std::vector<uint32_t> expected(cells), got(cells), poison(width, 0xa5a5a5a5u);
    for (bool prefix : {false, true}) {
        std::printf("TP%d %s prefix=%d", n, offset ? "SIMT" : "ESIMD", prefix);
        for (int m = 1; m <= 8; ++m) {
            const size_t count = size_t(m) * width;
            auto base = [&] { tp::wo_fold(q, n, src, m, ref, nullptr, prefix); };
            auto split = [&](int k) { tp::wo_fold_split(q, n, src, m, done[k], prefix, k); };
            auto gather = [&] { tp::gather_wo_rows(q, n, src_done, m, out); };
            base();
            q.memcpy(expected.data(), ref, count * sizeof(float)).wait_and_throw();
            for (int t = 0; t < m; ++t)
                if (expected[t * width] != (prefix ? 0x80000000u : 0u))
                    throw std::runtime_error("unexpected sign of zero in WoFold");
            for (int k = 0; k < n; ++k) {
                q.memset(done[k], 0xa5, cells * sizeof(float));
                split(k);
                q.memcpy(got.data(), done[k], cells * sizeof(float)).wait_and_throw();
                for (int t = 0; t < 8; ++t) {
                    const auto *row = t < m && t % n == k ? expected.data() + t * width : poison.data();
                    equal(row, got.data() + t * width, width, k, t);
                }
            }
            q.memset(out, 0xa5, cells * sizeof(float));
            gather();
            q.memcpy(got.data(), out, cells * sizeof(float)).wait_and_throw();
            equal(expected.data(), got.data(), count, -1, 0);
            for (int t = m; t < 8; ++t) equal(poison.data(), got.data() + t * width, width, -1, t);

            // Other owners' rows are already populated, as after the second mailbox barrier.
            if (m >= 4) {
                const double full = median(q, 1, base);
                const double part = median(q, 2, [&] { split(0); gather(); });
                std::printf(" M%d=%.3f/%.3f", m, full, part);
            }
        }
        std::puts("");
    }
}
} // namespace

int main() try {
    const char *mask = std::getenv("ZE_AFFINITY_MASK");
    if (!mask || std::strcmp(mask, "5")) throw std::runtime_error("requires ZE_AFFINITY_MASK=5");
    // Enable the aligned path before its first cached lookup. The +1 buffers still force SIMT.
    if (setenv("B70_INK_TP_ESIMD", "1", 1) || setenv("B70_INK_TP_ESIMD_EXACT", "1", 1))
        throw std::runtime_error("cannot enable ESIMD for alignment checks");
    const sycl::device dev(sycl::gpu_selector_v);
    if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) throw std::runtime_error("requires Level Zero");
    std::printf("Card 5 %s %s | local TP buffers | %d-rep kernel medians us WoFold/(rank0 split+gather)\n",
                dev.get_info<sycl::info::device::name>().c_str(), b70::l0_device_pci_bdf(dev).c_str(), reps);
    sycl::queue q(sycl::context(dev), dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    Buffers b(q);
    check_args(b);
    for (int n : {2, 4}) for (int offset : {0, 1}) run(q, n, offset);
    q.wait_and_throw();
    std::puts("PASS 64/64 cases, 0 ULP, M=1..8, signed zero, poison, argument guards");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
