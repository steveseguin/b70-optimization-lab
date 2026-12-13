// Waves 17U/17V. Standalone G31 AOT test, ZE_AFFINITY_MASK=5, precise FP, contract off.
// Simulate all owners on one device. Time one rank's work, excluding barriers and P2P.
#include "tp_p2p_ink.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace tp = b70::ink_p2p;
using b70::inkling_ops::ProjectionTail;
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

ProjectionTail make_tail(Buffers &b, const float *inputs) {
    ProjectionTail tail{};
    tail.w = inputs;
    tail.in = inputs + 4 * width;
    tail.residual = inputs + 7 * width;
    tail.scale = 1.0f / std::sqrt(5.0f);
    // Keep all three results contiguous for a single bitwise comparison.
    tail.y = b.alloc(5 * width);
    tail.out = tail.y + width;
    tail.state = tail.out + width;
    return tail;
}

void check_col_args(Buffers &b, int n) {
    auto &q = b.q;
    const int slice = width / n, segments = 12 / n;
    const float *src[4]{};
    for (int k = 0; k < n; ++k) {
        const size_t total = size_t(3 + 2 * segments + 4) * width;
        float *alloc_p = b.alloc(total);
        q.memset(alloc_p, 0, total * sizeof(float));
        src[k] = alloc_p + 3 * width;
    }
    q.wait_and_throw();
    float *out = b.alloc(2 * width);
    const auto tail = make_tail(b, b.alloc(cells));
    auto reject_tail = [&](auto field, float *value) {
        auto bad = tail;
        bad.*field = value;
        reject([&] { tp::gather_wo_cols(q, n, src, 1, nullptr, &bad); });
    };
    for (int k = 0; k < n; ++k) {
        float *p = const_cast<float *>(src[k]);
        // Overlap by just one float at either end, including the last segment.
        for (int off : {1 - 2 * slice, 0, 2 * segments * width - 1})
            reject([&] { tp::wo_fold_col_split(q, n, src, 2, p + off, false, 0); });
        const int last = 2 * (k == 0 ? 1 : segments) * width - 1;
        reject([&] { tp::wo_fold_col_split(q, n, src, 2, p + last, true, 0); });
        for (int off : {1 - 2 * width, 0, 2 * slice - 1})
            reject([&] { tp::gather_wo_cols(q, n, src, 2, p + off); });
        reject_tail(&ProjectionTail::y, p + slice - 1);
        reject_tail(&ProjectionTail::out, p - width + 1);
        reject_tail(&ProjectionTail::state, p - 3 * width + 1);
    }
    // Adjacent non-overlapping right at exclusive ends must be accepted cleanly.
    float *p0 = const_cast<float *>(src[0]);
    tp::wo_fold_col_split(q, n, src, 2, p0 + 2 * segments * width, false, 0);
    tp::wo_fold_col_split(q, n, src, 2, p0 + 2 * width, true, 0);
    tp::gather_wo_cols(q, n, src, 2, p0 + 2 * slice);
    {
        auto adj = tail;
        adj.y = p0 + slice;
        tp::gather_wo_cols(q, n, src, 1, nullptr, &adj);
    }
    q.wait_and_throw();

    reject([&] { tp::gather_wo_cols(q, n, src, 2, nullptr, &tail); });
    reject_tail(&ProjectionTail::w, nullptr);
    reject_tail(&ProjectionTail::in, nullptr);
    reject_tail(&ProjectionTail::state, nullptr);
    reject_tail(&ProjectionTail::residual, nullptr);
    reject([&] { tp::wo_fold_col_split(q, n, src, 0, out, false, 0); });
    reject([&] { tp::wo_fold_col_split(q, n, src, 1, nullptr, false, 0); });
    for (int rank : {-1, n})
        reject([&] { tp::wo_fold_col_split(q, n, src, 1, out, false, rank); });
    reject([&] { tp::gather_wo_cols(q, n, src, 0, out); });
    reject([&] { tp::gather_wo_cols(q, n, src, 1, nullptr); });
    reject([&] { tp::wo_fold_col_split(q, 3, src, 1, out, false, 0); });
    reject([&] { tp::gather_wo_cols(q, 3, src, 1, out); });
    src[n - 1] = nullptr;
    reject([&] { tp::wo_fold_col_split(q, n, src, 1, out, false, 0); });
    reject([&] { tp::gather_wo_cols(q, n, src, 1, out); });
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

void run_col(sycl::queue &q, int n, int offset) {
    Buffers b(q);
    std::mt19937 rng(17029 + n * 13 + offset);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int col_slice = width / n;
    const float *src[4]{}, *src_done[4]{};
    float *done[4]{};
    float *ref = b.alloc(cells) + offset, *out = b.alloc(cells) + offset;
    for (int k = 0; k < n; ++k) {
        std::vector<float> v((12 / n) * cells);
        for (auto &x : v) x = dist(rng);
        for (size_t i = 0; i < v.size(); i += width) {
            for (int s = 0; s < n; ++s) {
                const size_t base = i + size_t(s) * col_slice;
                v[base] = -0.0f;
                v[base + 1] = k == 0 ? -0.0f : 0.0f;
                v[base + 2] = k == 0 ? 0x1p60f : -0x1p60f;
            }
        }
        float *p = b.alloc(v.size()) + offset;
        q.memcpy(p, v.data(), v.size() * sizeof(float)).wait_and_throw();
        src[k] = p;
        src_done[k] = done[k] = b.alloc(cells) + offset;
    }
    if (tp::burst::usable_exact(n, src, done[0]) != (offset == 0) ||
        tp::burst::usable_exact(n, src_done, out) != (offset == 0))
        throw std::runtime_error("unexpected SIMD path for col alignment");

    std::vector<float> tail_inputs(8 * width);
    for (auto &x : tail_inputs) x = dist(rng);
    float *tail_inp_dev = b.alloc(tail_inputs.size());
    q.memcpy(tail_inp_dev, tail_inputs.data(), tail_inputs.size() * sizeof(float)).wait_and_throw();
    auto tail_ref = make_tail(b, tail_inp_dev);
    auto tail_got = make_tail(b, tail_inp_dev);
    std::vector<uint32_t> tail_ref_bits(5 * width), tail_got_bits(5 * width);

    std::vector<uint32_t> expected(cells), got(cells), poison(width, 0xa5a5a5a5u);
    for (bool prefix : {false, true}) {
        std::printf("COL TP%d %s prefix=%d", n, offset ? "SIMT" : "ESIMD", prefix);
        for (int m = 1; m <= 8; ++m) {
            const size_t count = size_t(m) * width;
            const size_t slice_count = size_t(m) * size_t(col_slice);
            auto base = [&] { tp::wo_fold(q, n, src, m, ref, nullptr, prefix); };
            auto split = [&](int k) { tp::wo_fold_col_split(q, n, src, m, done[k], prefix, k); };
            auto gather = [&] { tp::gather_wo_cols(q, n, src_done, m, out); };
            base();
            q.memcpy(expected.data(), ref, count * sizeof(float)).wait_and_throw();
            for (int t = 0; t < m; ++t)
                if (expected[t * width] != (prefix ? 0x80000000u : 0u))
                    throw std::runtime_error("unexpected sign of zero in WoFold col ref");
            for (int k = 0; k < n; ++k) {
                q.memset(done[k], 0xa5, cells * sizeof(float));
                split(k);
                q.memcpy(got.data(), done[k], cells * sizeof(float)).wait_and_throw();
                for (int t = 0; t < m; ++t)
                    equal(expected.data() + size_t(t) * width + size_t(k) * col_slice,
                          got.data() + size_t(t) * col_slice, size_t(col_slice), k, t);
                equal(poison.data(), got.data() + slice_count, width, k, m);
            }
            q.memset(out, 0xa5, cells * sizeof(float));
            gather();
            q.memcpy(got.data(), out, cells * sizeof(float)).wait_and_throw();
            equal(expected.data(), got.data(), count, -1, 0);
            for (int t = m; t < 8; ++t) equal(poison.data(), got.data() + size_t(t) * width, width, -1, t);

            if (m == 1) {
                // Variant 0: both y and out; Variant 1: !boundary no-dump (y == nullptr); Variant 2: boundary (out == nullptr).
                for (int var : {0, 1, 2}) {
                    auto tr = tail_ref, tg = tail_got;
                    if (var == 1) { tr.y = tg.y = nullptr; }
                    if (var == 2) { tr.out = tg.out = nullptr; tr.residual = tg.residual = nullptr; }
                    q.memset(tail_ref.y, 0xa5, 5 * width * sizeof(float));
                    q.memset(tail_got.y, 0xa5, 5 * width * sizeof(float));
                    tp::wo_fold(q, n, src, 1, nullptr, &tr, prefix);
                    tp::gather_wo_cols(q, n, src_done, 1, nullptr, &tg);
                    q.memcpy(tail_ref_bits.data(), tail_ref.y, 5 * width * sizeof(float)).wait_and_throw();
                    q.memcpy(tail_got_bits.data(), tail_got.y, 5 * width * sizeof(float)).wait_and_throw();
                    equal(tail_ref_bits.data(), tail_got_bits.data(), 5 * width, -2 - var, 0);
                }
            }
            const double full = median(q, 1, base);
            const double part = median(q, 2, [&] { split(0); gather(); });
            if (m == 1 || m == 2 || m == 4 || m == 8) std::printf(" M%d=%.3f/%.3f", m, full, part);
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
    for (int n : {2, 4}) check_col_args(b, n);
    for (int n : {2, 4}) for (int offset : {0, 1}) {
        run(q, n, offset);
        run_col(q, n, offset);
    }
    q.wait_and_throw();
    std::puts("PASS 128/128 cases (+ M=1 ProjectionTail), 0 ULP, M=1..8, signed zero, poison, argument guards");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
