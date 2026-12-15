// Wave-20W / issue #439: isolated strict-MLA inverse-RoPE profiling gate.
// The measured main kernel is byte-for-byte the algorithm in
// attend_and_update_window; every measured tuple is checked against that
// function's FP32 output and complete FP16 ring before a timing is accepted.
#include "../include/kernels/attention/xe2_dsv41_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using Clock = std::chrono::steady_clock;

sycl::queue& queue() {
    static sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    return q;
}

template<class T>
struct Device {
    T* p = nullptr;
    size_t n = 0;
    explicit Device(size_t count) : n(count) {
        p = sycl::malloc_device<T>(std::max<size_t>(count, 1), queue());
        if (!p) throw std::bad_alloc();
        queue().memset(p, 0, std::max<size_t>(count, 1) * sizeof(T)).wait_and_throw();
    }
    Device(const std::vector<T>& src) : Device(src.size()) {
        if (!src.empty()) queue().memcpy(p, src.data(), src.size() * sizeof(T)).wait_and_throw();
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        try { queue().wait(); } catch (...) {}
        if (p) sycl::free(p, queue());
    }
    std::vector<T> read() const {
        std::vector<T> out(n);
        if (n) queue().memcpy(out.data(), p, n * sizeof(T)).wait_and_throw();
        return out;
    }
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
void same(const Device<T>& a, const Device<T>& b, const char* what, int& checks) {
    const auto x = a.read(), y = b.read();
    require(x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size() * sizeof(T)), what);
    ++checks;
}

void stage(sycl::queue& q, const sycl::half* ring, const float* kv, sycl::half* scratch,
           int pos0, int M) {
    const int prev = std::min(pos0, kSwa - 1);
    detail::elements(q, (size_t(prev) + M) * kHeadDim, [=](size_t i) {
        const int t = i / kHeadDim;
        if (t < prev) {
            const int slot = (pos0 - prev + t) % kSwa;
            scratch[i] = ring[slot * kHeadDim + i % kHeadDim];
        } else {
            scratch[i] = sycl::half(kv[i - prev * kHeadDim]);
        }
    });
}

void strict_mla(sycl::queue& q, const float* query, const sycl::half* scratch,
                const float* sinks, const sycl::half* comp, const int32_t* topk,
                float* out, int selected, int pos0, int M, int ratio) {
    const int prev = std::min(pos0, kSwa - 1);
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    q.submit([&](sycl::handler& h) {
        detail::LocalFloats logits(kSwa + selected, h), partial(16, h);
        sycl::local_accessor<int32_t, 1> rows(std::max(1, selected), h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * kHeads * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
            const size_t head = it.get_group(0);
            const int m = head / kHeads, lane = it.get_local_linear_id();
            const auto sg = it.get_sub_group();
            const int pos = pos0 + m, visible = ratio ? (pos + 1) / ratio : 0;
            const int len = sycl::min(kSwa, pos + 1), count = len + selected;
            const auto* raw = scratch + size_t(prev + m + 1 - len) * kHeadDim;
            const float* qv = query + head * kHeadDim;
            const float sink = sinks[head % kHeads];
            for (int j = lane; j < selected; j += 256) {
                const int id = topk[size_t(m) * selected + j];
                rows[j] = id >= 0 && id < visible ? id : -1;
            }
            it.barrier(sycl::access::fence_space::local_space);
            const auto value = [&](int j) -> const sycl::half* {
                if (j < len) return raw + j * kHeadDim;
                const int id = rows[j - len];
                return id < 0 ? nullptr : comp + size_t(id) * kCompRowHalfs;
            };
            float mx = sink;
            for (int j = sg.get_group_linear_id(); j < count; j += 16) {
                const auto* v = value(j);
                float score = detail::neg_inf;
                if (v) {
                    float dot = 0;
#pragma unroll 4
                    for (int d = sg.get_local_linear_id(); d < kHeadDim; d += 16)
                        dot += qv[d] * float(v[d]);
                    score = detail::sum16(sg, dot) * scale;
                }
                if (sg.get_local_linear_id() == 0) logits[j] = score;
                mx = sycl::fmax(mx, score);
            }
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            it.barrier(sycl::access::fence_space::local_space);
            float sum = 0;
            for (int j = lane; j < count; j += 256) {
                const float weight = sycl::exp(logits[j] - mx);
                logits[j] = weight;
                sum += weight;
            }
            const float inv = 1.0f / (detail::sum256(it, partial, sum) + sycl::exp(sink - mx));
            float lo = 0, hi = 0;
            for (int j = 0; j < count; ++j) {
                const auto* v = value(j);
                if (v) {
                    lo += logits[j] * float(v[lane]);
                    hi += logits[j] * float(v[lane + 256]);
                }
            }
            out[head * kHeadDim + lane] = lo * inv;
            out[head * kHeadDim + lane + 256] = hi * inv;
        }});
    });
}

void commit(sycl::queue& q, const sycl::half* scratch, sycl::half* ring, int pos0, int M) {
    const int prev = std::min(pos0, kSwa - 1);
    const int retained = std::min(M, kSwa);
    detail::elements(q, size_t(retained) * kHeadDim, [=](size_t i) {
        const int m = M - retained + int(i / kHeadDim);
        ring[((pos0 + m) % kSwa) * kHeadDim + i % kHeadDim] =
            scratch[size_t(prev + m) * kHeadDim + i % kHeadDim];
    });
}

template<class F>
double time_us(F&& fn) {
    for (int i = 0; i < 2; ++i) { fn(); queue().wait_and_throw(); }
    std::vector<double> samples;
    for (int i = 0; i < 7; ++i) {
        const auto begin = Clock::now();
        fn();
        queue().wait_and_throw();
        samples.push_back(std::chrono::duration<double, std::micro>(Clock::now() - begin).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Case {
    Device<float> query, kv, sinks, out_ref, out_test;
    Device<sycl::half> comp, scratch_ref, scratch_test;
    Device<int32_t> topk;
    RawWindowCache ring_ref, ring_test;
    int M, ratio, selected, n_comp;

    Case(int m, int r, int pos, int k_sel) : query(size_t(m) * kHeads * kHeadDim),
        kv(size_t(m) * kHeadDim), sinks(kHeads), out_ref(size_t(m) * kHeads * kHeadDim),
        out_test(size_t(m) * kHeads * kHeadDim),
        comp(size_t(r ? (pos + m) / r : 0) * kCompRowHalfs),
        scratch_ref(size_t(kSwa + m) * kHeadDim), scratch_test(size_t(kSwa + m) * kHeadDim),
        topk(size_t(m) * (r ? k_sel : 0)), M(m), ratio(r), selected(r ? k_sel : 0),
        n_comp(r ? (pos + m) / r : 0) {
        auto& q = queue();
        ring_ref.init(q);
        ring_test.init(q);
        std::mt19937 rng(439u + unsigned(m * 7 + r * 131 + pos));
        std::uniform_real_distribution<float> dist(-0.125f, 0.125f);
        std::vector<float> v(query.n);
        for (float& x : v) x = dist(rng);
        q.memcpy(query.p, v.data(), v.size() * sizeof(float)).wait_and_throw();
        v.resize(kv.n);
        for (float& x : v) x = 4.0f * dist(rng);
        q.memcpy(kv.p, v.data(), v.size() * sizeof(float)).wait_and_throw();
        v.resize(sinks.n);
        for (float& x : v) x = 8.0f * dist(rng);
        q.memcpy(sinks.p, v.data(), v.size() * sizeof(float)).wait_and_throw();
        std::vector<sycl::half> halves(comp.n);
        for (auto& x : halves) x = sycl::half(4.0f * dist(rng));
        if (!halves.empty()) q.memcpy(comp.p, halves.data(), halves.size() * sizeof(sycl::half)).wait_and_throw();
        halves.resize(kSwa * kHeadDim);
        for (auto& x : halves) x = sycl::half(4.0f * dist(rng));
        q.memcpy(ring_ref.ring_f16, halves.data(), halves.size() * sizeof(sycl::half)).wait_and_throw();
        q.memcpy(ring_test.ring_f16, halves.data(), halves.size() * sizeof(sycl::half)).wait_and_throw();
        std::vector<int32_t> ids(topk.n);
        for (int m = 0; m < M; ++m) {
            const int visible = ratio ? (pos + m + 1) / ratio : 0;
            for (int j = 0; j < selected; ++j) {
                const int mode = j & 3;
                ids[size_t(m) * selected + j] = mode == 0 ? (n_comp ? j % n_comp : 0) :
                    mode == 1 ? -1 : mode == 2 ? visible + 17 : n_comp + 101;
            }
        }
        if (!ids.empty()) q.memcpy(topk.p, ids.data(), ids.size() * sizeof(int32_t)).wait_and_throw();
    }
    ~Case() {
        ring_ref.free(queue());
        ring_test.free(queue());
    }

    void verify(int pos0, int& checks) {
        auto& q = queue();
        attend_and_update_window(q, ring_ref, query.p, kv.p, sinks.p, comp.p, topk.p,
                                 selected, pos0, M, ratio, scratch_ref.p, out_ref.p);
        stage(q, ring_test.ring_f16, kv.p, scratch_test.p, pos0, M);
        strict_mla(q, query.p, scratch_test.p, sinks.p, comp.p, topk.p, out_test.p,
                   selected, pos0, M, ratio);
        rope_last64_inplace_f32(q, out_test.p, pos0, nullptr, M, kHeads, kHeadDim, ratio, false, true);
        commit(q, scratch_test.p, ring_test.ring_f16, pos0, M);
        same(out_ref, out_test, "strict stages differ from attend_and_update_window output", checks);
        same(scratch_ref, scratch_test, "ring stage mismatch", checks);
        std::vector<sycl::half> ra(kSwa * kHeadDim), rb(kSwa * kHeadDim);
        q.memcpy(ra.data(), ring_ref.ring_f16, ra.size() * sizeof(sycl::half)).wait_and_throw();
        q.memcpy(rb.data(), ring_test.ring_f16, rb.size() * sizeof(sycl::half)).wait_and_throw();
        require(!std::memcmp(ra.data(), rb.data(), ra.size() * sizeof(sycl::half)), "ring commit mismatch");
        ++checks;
    }

    void abba(int pos0, int& checks) {
        auto& q = queue();
        const auto off = [&] {
            attend_and_update_window(q, ring_ref, query.p, kv.p, sinks.p, comp.p, topk.p,
                                     selected, pos0, M, ratio, scratch_ref.p, out_ref.p, true, false);
        };
        const auto on = [&] {
            attend_and_update_window(q, ring_test, query.p, kv.p, sinks.p, comp.p, topk.p,
                                     selected, pos0, M, ratio, scratch_test.p, out_test.p, true, true);
        };
        off(); on();
        same(out_ref, out_test, "ABBA off/on output mismatch", checks);
        std::vector<double> a, b;
        for (int round = 0; round < 4; ++round) {
            for (int arm : {0, 1, 1, 0}) {
                const auto begin = Clock::now();
                if (arm) on(); else off();
                q.wait_and_throw();
                (arm ? b : a).push_back(std::chrono::duration<double, std::micro>(Clock::now() - begin).count());
            }
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        const double off_us = a[a.size() / 2], on_us = b[b.size() / 2];
        std::printf("ABBA M=%d ratio=%d off_us=%.3f on_us=%.3f speedup=%.4fx memcmp=0\n",
                    M, ratio, off_us, on_us, off_us / on_us);
    }

    void profile(int pos0) {
        auto& q = queue();
        const double ring_us = time_us([&] {
            stage(q, ring_test.ring_f16, kv.p, scratch_test.p, pos0, M);
            commit(q, scratch_test.p, ring_test.ring_f16, pos0, M);
        });
        const double main_us = time_us([&] {
            strict_mla(q, query.p, scratch_test.p, sinks.p, comp.p, topk.p, out_test.p,
                       selected, pos0, M, ratio);
        });
        const double rope_us = time_us([&] {
            rope_last64_inplace_f32(q, out_test.p, pos0, nullptr, M, kHeads, kHeadDim,
                                    ratio, false, true);
        });
        std::printf("PROFILE M=%d ratio=%d k_sel=%d pos0=%d main_us=%.3f rope_us=%.3f ring_us=%.3f rope_pct=%.4f\n",
                    M, ratio, selected, pos0, main_us, rope_us, ring_us, 100.0 * rope_us / main_us);
    }
};

} // namespace

int main() {
    try {
        auto& q = queue();
        std::printf("DEVICE=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        int checks = 0;
        bool noise = true;
        for (int ratio : {1, 2}) {
            for (int M : {1, 2, 5, 8, 128, 512}) {
                Case c(M, ratio, 2048, 512);
                c.verify(2048, checks);
                c.profile(2048);
                if (M <= 8) {
                    c.abba(2048, checks);
                    const double main_us = time_us([&] {
                        strict_mla(q, c.query.p, c.scratch_test.p, c.sinks.p, c.comp.p, c.topk.p,
                                   c.out_test.p, c.selected, 2048, M, ratio);
                    });
                    const double rope_us = time_us([&] {
                        rope_last64_inplace_f32(q, c.out_test.p, 2048, nullptr, M, kHeads, kHeadDim,
                                                ratio, false, true);
                    });
                    noise = noise && rope_us < 10.0 && rope_us < 0.015 * main_us;
                }
            }
        }
        for (int ratio : {0, 1, 2}) {
            for (int M : {1, 2, 5, 8, 16}) {
                Case c(M, ratio, 127, ratio ? 512 : 0);
                c.verify(127, checks);
            }
        }
        std::printf("GPU_BITEXACT_MEMCMP=%d FAILURES=0\n", checks);
        std::printf("DECISION_M_LE8_ROPE_NOISE=%d\n", noise ? 1 : 0);
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
