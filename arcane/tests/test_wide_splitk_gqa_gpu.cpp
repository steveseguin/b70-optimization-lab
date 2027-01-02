// GPU test of the production wide split-K GQA attention (kernels/attention/xe2_wide_splitk_gqa.hpp) through its public launcher.
//
//   correctness   FP64 oracle (max_abs <= 2e-3, no NaN/Inf) over linear, linear with a sliding window, and circular K/V; FP16 and
//                 Q8_0; HD = 128/256/512; G = 2/4/8; rows of different lengths in one batch. Every K/V row outside a live window
//                 is NaN, the slots are permuted with one unused, and the output has guard rows: a wrong stride or row shows up.
//   eligibility   shapes that must fall back to the old kernels, ring_row() against the ring header, NaN propagation
//   lossless      FP64 oracle at 1e-5, and memcmp batch independence: a row has the same bits alone and in any batch, across the
//                 64-key and 64-row boundaries and when little VRAM forces one-row launches
//   workspace     lazy growth, reuse, release, reuse after release, move
//   benchmark     against the kernels it replaces, at their production stripe counts (NSG = 16, or 8 for HD = 512): the real ring
//                 kernel, and a copy of launch_gqa_attn_kernel<Q8_KV, NSG, true> (xe2_ops.hpp is an umbrella header)
//
//   cd arcane
//   FLAGS="-fsycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div"
//   FLAGS="$FLAGS -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31"
//   icpx $FLAGS tests/test_wide_splitk_gqa_gpu.cpp -o /tmp/test_wide_splitk_gqa_gpu
//   ZE_AFFINITY_MASK=0 /tmp/test_wide_splitk_gqa_gpu [--correctness-only | --benchmark-only] [--quick]
//
// Prints WIDE_SPLITK_GQA_GPU_PASS and exits 0, or exits 1.

#include "../include/kernels/attention/xe2_wide_splitk_gqa.hpp"
#include "../src/models/gemma4_swa_kv_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace wsk = b70::wide_splitk_gqa;
namespace ring = b70::gemma4_ring::native;

constexpr double kTol = 2.0e-3;
constexpr double kLosslessTol = 1.0e-5;
constexpr float kGuard = -12345.5f;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

enum class Mode { Linear, LinearSwa, Ring };

struct Case {
    Mode mode;
    bool q8;
    int hd, G, n_kv, M, seq;
    bool peaked = false;     // larger Q: a few keys take most of the weight
    bool same_len = false;   // benchmark: every row has seq keys
    int n_heads() const { return G * n_kv; }
    int window() const { return mode == Mode::Linear ? 0 : seq >= 4096 ? 1024 : std::max(64, seq / 2); }
    int rows() const { return mode == Mode::Ring ? ring::ring_cap(window()) : seq + 3; }
    size_t row_floats() const { return static_cast<size_t>(n_heads()) * hd; }
    float scale() const { return peaked ? 1.0f : 1.0f / std::sqrt(static_cast<float>(hd)); }
    std::string name() const {
        const char* m = mode == Mode::Linear ? "LINEAR" : mode == Mode::LinearSwa ? "LINEAR_SWA" : "RING";
        return std::string(m) + (q8 ? " Q8_0" : " FP16") + " HD=" + std::to_string(hd) + " G=" + std::to_string(G) +
               " KVH=" + std::to_string(n_kv) + " M=" + std::to_string(M) + " seq=" + std::to_string(seq) +
               (peaked ? " peaked" : "");
    }
};

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
float uniform_signed(uint64_t x) { return static_cast<float>(mix64(x) >> 40) / static_cast<float>(0x800000) - 1.0f; }

template <class Fn>
void parallel_ranges(size_t n, Fn fn) {
    const size_t workers = std::min<size_t>(n, std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    std::vector<std::thread> pool;
    for (size_t w = 0; w < workers; ++w) pool.emplace_back([=] { fn(n * w / workers, n * (w + 1) / workers); });
    for (auto& t : pool) t.join();
}

struct Host {
    Case c;
    std::vector<float> q;
    std::vector<sycl::half> k16, v16, ksc, vsc;
    std::vector<int8_t> k8, v8;
    std::vector<int32_t> slot, pos;
    int64_t keys = 0;   // live keys of all rows

    size_t row_index(int m, int64_t t) const {
        const size_t row = c.mode == Mode::Ring ? ring::ring_row(static_cast<uint32_t>(t), static_cast<uint32_t>(c.rows()))
                                                : static_cast<size_t>(t);
        return static_cast<size_t>(slot[m]) * c.rows() + row;
    }
    int64_t first(int m) const {
        const int64_t end = int64_t{pos[m]} + 1;
        return c.window() > 0 && end > c.window() ? end - c.window() : 0;
    }
    // K (or V) of one key and KV head as the kernels must see it.
    void load(bool is_v, int m, int64_t t, int kvh, float* dst) const {
        const size_t base = (row_index(m, t) * c.n_kv + kvh) * c.hd;
        for (int d = 0; d < c.hd; ++d)
            dst[d] = c.q8 ? static_cast<float>((is_v ? vsc : ksc)[(base + d) / 32]) * static_cast<float>((is_v ? v8 : k8)[base + d])
                          : static_cast<float>((is_v ? v16 : k16)[base + d]);
    }
};

Host make_host(const Case& c, const std::vector<int32_t>& forced_pos = {}) {
    Host h;
    h.c = c;
    h.slot.resize(c.M);
    h.pos.resize(c.M);
    if (!forced_pos.empty() && forced_pos.size() != static_cast<size_t>(c.M)) throw std::invalid_argument("forced_pos size");
    const int lengths[] = {c.seq, 1, 17, 255, c.seq / 2, c.seq - 1, 63};
    for (int m = 0; m < c.M; ++m) {
        h.slot[m] = c.M - m;   // slot 0 stays unused
        h.pos[m] = !forced_pos.empty() ? forced_pos[m]
                                       : (c.same_len ? c.seq : std::clamp(lengths[m % 7], 1, c.seq)) - 1;
        h.keys += int64_t{h.pos[m]} + 1 - h.first(m);
    }
    const size_t kv_dim = static_cast<size_t>(c.n_kv) * c.hd;
    const size_t n_rows = static_cast<size_t>(c.M + 1) * c.rows(), elems = n_rows * kv_dim;
    std::vector<uint8_t> live(n_rows, 0);
    for (int m = 0; m < c.M; ++m)
        for (int64_t t = h.first(m); t <= h.pos[m]; ++t) live[h.row_index(m, t)] = 1;

    const uint64_t seed = mix64(c.hd * 131 + c.seq * 17 + c.M * 7 + c.G * 3 + c.q8 * 2 + static_cast<int>(c.mode) * 5);
    h.q.resize(c.M * c.row_floats());
    const float q_amp = c.peaked ? 2.0f : 0.25f;
    for (size_t i = 0; i < h.q.size(); ++i) h.q[i] = q_amp * uniform_signed(seed + i * 3);
    if (c.q8) {
        h.k8.resize(elems);
        h.v8.resize(elems);
        h.ksc.resize(elems / 32);
        h.vsc.resize(elems / 32);
    } else {
        h.k16.resize(elems);
        h.v16.resize(elems);
    }
    parallel_ranges(n_rows, [&](size_t lo, size_t hi) {
        for (size_t r = lo; r < hi; ++r) {
            for (size_t i = r * kv_dim; i < (r + 1) * kv_dim; ++i) {
                if (c.q8) {
                    h.k8[i] = static_cast<int8_t>(static_cast<int>(mix64(seed + i * 5 + 1) % 255) - 127);
                    h.v8[i] = static_cast<int8_t>(static_cast<int>(mix64(seed + i * 5 + 2) % 255) - 127);
                } else {
                    h.k16[i] = sycl::half(live[r] ? 0.5f * uniform_signed(seed + i * 5 + 1) : kNaN);
                    h.v16[i] = sycl::half(live[r] ? 0.5f * uniform_signed(seed + i * 5 + 2) : kNaN);
                }
            }
            // Scales as real caches have them: scale * int8 does not fit FP16 exactly.
            for (size_t i = r * kv_dim / 32; c.q8 && i < (r + 1) * kv_dim / 32; ++i) {
                h.ksc[i] = sycl::half(live[r] ? 0.004f * (1.0f + 0.3f * uniform_signed(seed + i * 7 + 3)) : kNaN);
                h.vsc[i] = sycl::half(live[r] ? 0.004f * (1.0f + 0.3f * uniform_signed(seed + i * 7 + 4)) : kNaN);
            }
        }
    });
    return h;
}

std::vector<double> oracle(const Host& h) {
    const Case& c = h.c;
    std::vector<double> out(h.q.size(), 0.0);
    parallel_ranges(static_cast<size_t>(c.M) * c.n_kv, [&](size_t lo, size_t hi) {
        std::vector<float> row(c.hd);
        for (size_t u = lo; u < hi; ++u) {
            const int m = static_cast<int>(u / c.n_kv), kvh = static_cast<int>(u % c.n_kv);
            const int64_t t0 = h.first(m), n = int64_t{h.pos[m]} + 1 - t0;
            const size_t off0 = (static_cast<size_t>(m) * c.n_heads() + kvh * c.G) * c.hd;
            std::vector<double> w(static_cast<size_t>(n) * c.G), top(c.G, -1e300), sum(c.G, 0.0);
            for (int64_t i = 0; i < n; ++i) {
                h.load(false, m, t0 + i, kvh, row.data());
                for (int g = 0; g < c.G; ++g) {
                    const float* qp = h.q.data() + off0 + static_cast<size_t>(g) * c.hd;
                    double dot = 0.0;
                    for (int d = 0; d < c.hd; ++d) dot += static_cast<double>(qp[d]) * row[d];
                    w[i * c.G + g] = dot * c.scale();
                    top[g] = std::max(top[g], w[i * c.G + g]);
                }
            }
            for (int64_t i = 0; i < n; ++i) {
                h.load(true, m, t0 + i, kvh, row.data());
                for (int g = 0; g < c.G; ++g) {
                    const double e = std::exp(w[i * c.G + g] - top[g]);
                    sum[g] += e;
                    double* op = out.data() + off0 + static_cast<size_t>(g) * c.hd;
                    for (int d = 0; d < c.hd; ++d) op[d] += e * row[d];
                }
            }
            for (int g = 0; g < c.G; ++g)
                for (int d = 0; d < c.hd; ++d) out[off0 + static_cast<size_t>(g) * c.hd + d] /= sum[g];
        }
    });
    return out;
}

// Device copies of one case. Frees them when it goes out of scope, after the queue has drained.
struct Device {
    sycl::queue& q;
    std::vector<void*> all;
    float *Q, *out;
    sycl::half *k16, *v16, *ksc, *vsc;
    int8_t *k8, *v8;
    int32_t *slot, *pos;
    size_t out_floats, guard_floats;

    template <class T>
    T* alloc(size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("device allocation failed");
        all.push_back(p);
        return p;
    }
    template <class T>
    T* copy(const std::vector<T>& v) {
        if (v.empty()) return nullptr;
        T* p = alloc<T>(v.size());
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
        return p;
    }
    Device(sycl::queue& queue, const Host& h) : q(queue), out_floats(h.q.size()), guard_floats(h.c.row_floats()) {
        Q = copy(h.q);
        k16 = copy(h.k16);
        v16 = copy(h.v16);
        k8 = copy(h.k8);
        ksc = copy(h.ksc);
        v8 = copy(h.v8);
        vsc = copy(h.vsc);
        slot = copy(h.slot);
        pos = copy(h.pos);
        out = copy(std::vector<float>(out_floats + 2 * guard_floats, kGuard)) + guard_floats;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        bool idle = false;
        try { q.wait(); idle = true; } catch (...) {}
        if (idle) {
            for (void* p : all) {
                try { sycl::free(p, q); } catch (...) {}
            }
        }
    }
    std::vector<float> read(bool* guards_ok = nullptr) {
        std::vector<float> v(out_floats + 2 * guard_floats);
        q.memcpy(v.data(), out - guard_floats, v.size() * sizeof(float)).wait_and_throw();
        if (guards_ok) {
            const auto clean = [](float x) { return x == kGuard; };
            *guards_ok = std::all_of(v.begin(), v.begin() + guard_floats, clean) && std::all_of(v.end() - guard_floats, v.end(), clean);
        }
        return {v.begin() + guard_floats, v.end() - guard_floats};
    }
};

template <bool Q8>
bool launch_new(sycl::queue& q, wsk::WideSplitKWorkspace& ws, const Host& h, const Device& d) {
    const Case& c = h.c;
    return wsk::try_launch_wide_splitk_gqa<Q8>(q, ws, d.Q, d.k16, d.v16, d.k8, d.ksc, d.v8, d.vsc, d.out, c.M, d.slot, d.pos,
                                               h.pos.data(), c.mode == Mode::Ring, c.rows(), c.n_heads(), c.n_kv, c.hd, c.scale(),
                                               c.window());
}
bool launch_new(sycl::queue& q, wsk::WideSplitKWorkspace& ws, const Host& h, const Device& d) {
    return h.c.q8 ? launch_new<true>(q, ws, h, d) : launch_new<false>(q, ws, h, d);
}
bool launch_lossless(sycl::queue& q, wsk::WideSplitKWorkspace& ws, const Host& h, const Device& d) {
    const Case& c = h.c;
    return wsk::try_launch_wide_splitk_gqa_lossless(q, ws, d.Q, d.k16, d.v16, d.out, c.M, d.slot, d.pos, h.pos.data(),
                                                    c.rows(), c.n_heads(), c.n_kv, c.hd, c.scale(), c.window());
}

// launch_gqa_attn_kernel<Q8_KV, NSG, WIDE = true> of xe2_ops.hpp, same arithmetic and same default GRF mode.
template <bool Q8_KV, int NSG>
void launch_old_linear(sycl::queue& q, const Host& h, const Device& dev) {
    constexpr int SG = 16;
    const float* Q = dev.Q;
    float* out = dev.out;
    const sycl::half *k_f16 = dev.k16, *v_f16 = dev.v16, *k_sc = dev.ksc, *v_sc = dev.vsc;
    const int8_t *k_q8 = dev.k8, *v_q8 = dev.v8;
    const int32_t *d_slot = dev.slot, *d_pos = dev.pos;
    const int head_dim = h.c.hd, n_heads = h.c.n_heads(), swa_window = h.c.window(), slot_ctx = h.c.rows();
    const int kv_dim = h.c.n_kv * head_dim, kv_blks = kv_dim / 32, hd_blks = head_dim / 32, gqa_ratio = h.c.G;
    const float scale = h.c.scale();
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> smax(NSG, cg), ssum(NSG, cg), sout(static_cast<size_t>(NSG) * head_dim, cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(h.c.M) * n_heads * NSG * SG, NSG * SG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int wg_id = static_cast<int>(it.get_group(0)), sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int m = wg_id / n_heads, qh = wg_id % n_heads, kvh = qh / gqa_ratio, n_per_lane = head_dim / SG;
            const int seq_len = d_pos[m] + 1;
            const size_t base_pos = static_cast<size_t>(d_slot[m]) * slot_ctx;
            const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
            const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
            float q_reg[32], acc[32];
            for (int j = 0; j < n_per_lane; ++j) { q_reg[j] = qptr[lane + j * SG]; acc[j] = 0.0f; }
            float max_s = -1e38f, sum_e = 0.0f;
            for (int t = t_start + sg_id; t < seq_len; t += NSG) {
                const size_t tg = base_pos + static_cast<size_t>(t);
                const size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * head_dim;
                const size_t sc_off = tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                float dot = 0.0f;
                for (int j = 0; j < n_per_lane; ++j) {
                    const int d = lane + j * SG;
                    if constexpr (!Q8_KV) dot += q_reg[j] * static_cast<float>(k_f16[kv_off + d]);
                    else dot += q_reg[j] * (static_cast<float>(k_sc[sc_off + (d >> 5)]) * static_cast<float>(k_q8[kv_off + d]));
                }
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                const float new_max = (score > max_s) ? score : max_s;
                const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                const float beta = sycl::exp(score - new_max);
                sum_e = sum_e * alpha + beta;
                max_s = new_max;
                for (int j = 0; j < n_per_lane; ++j) {
                    const int d = lane + j * SG;
                    if constexpr (!Q8_KV) acc[j] = acc[j] * alpha + beta * static_cast<float>(v_f16[kv_off + d]);
                    else acc[j] = acc[j] * alpha + beta * (static_cast<float>(v_sc[sc_off + (d >> 5)]) * static_cast<float>(v_q8[kv_off + d]));
                }
            }
            if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
            for (int j = 0; j < n_per_lane; ++j) sout[sg_id * head_dim + lane + j * SG] = acc[j];
            sycl::group_barrier(it.get_group());
            if (sg_id != 0) return;
            float g_max = -1e38f, g_sum = 0.0f, w[NSG];
            for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
            for (int s = 0; s < NSG; ++s) {
                w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                g_sum += ssum[s] * w[s];
            }
            const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
            for (int j = 0; j < n_per_lane; ++j) {
                float val = 0.0f;
                for (int s = 0; s < NSG; ++s) val += sout[s * head_dim + lane + j * SG] * w[s];
                optr[lane + j * SG] = val * inv_sum;
            }
        });
    });
}

template <bool Q8>
void launch_old(sycl::queue& q, const Host& h, const Device& d) {
    const Case& c = h.c;
    if (c.mode == Mode::Ring)
        ring::launch_gqa_attn_ring_auto<Q8, true>(q, d.Q, d.k16, d.v16, d.k8, d.ksc, d.v8, d.vsc, d.out, c.M, 0, d.slot, d.pos,
                                                  c.rows(), c.n_heads(), c.n_kv, c.hd, c.scale(), c.window());
    else if (c.hd > 256) launch_old_linear<Q8, 8>(q, h, d);
    else launch_old_linear<Q8, 16>(q, h, d);
}
void launch_old(sycl::queue& q, const Host& h, const Device& d) {
    if (h.c.q8) launch_old<true>(q, h, d);
    else launch_old<false>(q, h, d);
}

int failures = 0;
bool check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
    return ok;
}

struct Diff { double max_abs = 0.0; size_t bad = 0; };
Diff compare(const std::vector<float>& got, const std::vector<double>& ref) {
    Diff r;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) ++r.bad;
        else r.max_abs = std::max(r.max_abs, std::abs(got[i] - ref[i]));
    }
    return r;
}

double correctness(sycl::queue& q, bool quick) {
    std::vector<Case> cases;
    for (int hd : {128, 256, 512})
        for (int G : {2, 4, 8})
            for (bool q8 : {false, true})
                for (Mode mode : {Mode::Linear, Mode::LinearSwa, Mode::Ring}) {
                    // Long batches run at G = 4. Every other shape still launches each of its kernels.
                    for (int M : {1, 4}) cases.push_back({mode, q8, hd, G, 2, M, 257});
                    cases.push_back({mode, q8, hd, G, 2, 2, 600, /*peaked=*/true});
                    if (quick || G != 4) continue;
                    for (int M : {1, 12}) cases.push_back({mode, q8, hd, G, 2, M, 1024});
                    cases.push_back({mode, q8, hd, G, 2, 4, 7917});
                }
    // One shape per remaining path: the shortest eligible row, one KV head (32 splits), and the largest batch.
    for (bool q8 : {false, true}) {
        cases.push_back({Mode::Linear, q8, 256, 4, 2, 7, 64});
        cases.push_back({Mode::Ring, q8, 256, 8, 1, 2, quick ? 2100 : 5000});
        cases.push_back({Mode::Linear, q8, 128, 4, quick ? 1 : 8, wsk::kMaxRows, 130});
    }
    wsk::WideSplitKWorkspace ws;   // shared by all shapes, like the layers of a graph
    double worst = 0.0;
    for (const Case& c : cases) {
        const Host h = make_host(c);
        Device d(q, h);
        if (!check(launch_new(q, ws, h, d), c.name() + ": refused")) continue;
        bool guards_ok = false;
        const Diff r = compare(d.read(&guards_ok), oracle(h));
        worst = std::max(worst, r.max_abs);
        const bool ok = r.bad == 0 && r.max_abs <= kTol && guards_ok;
        char line[96];
        std::snprintf(line, sizeof line, ": max_abs=%.3e non_finite=%zu guards=%s", r.max_abs, r.bad, guards_ok ? "ok" : "WRITTEN");
        if (check(ok, c.name() + line)) std::printf("PASS %s%s\n", c.name().c_str(), line);
    }
    std::printf("Correctness cases=%zu global_max_abs=%.3e tolerance=%.1e\n", cases.size(), worst, kTol);
    return worst;
}

double lossless_correctness(sycl::queue& q, bool quick) {
    std::vector<Case> cases;
    const int batch_sizes[] = {1, 2, 4, 7, 16};
    size_t shape_index = 0;
    for (int hd : {128, 256, 512})
        for (int G : {2, 4, 8})
            for (Mode mode : {Mode::Linear, Mode::LinearSwa})
                for (int seq : {40, 64, 256, 257, 600, 1024, 4096}) {
                    if (quick && seq > 600 && G != 4) continue;
                    const int M = batch_sizes[shape_index++ % 5];
                    cases.push_back({mode, false, hd, G, 2, M, seq, /*peaked=*/seq == 600});
                }
    cases.push_back({Mode::Linear, false, 256, 4, 2, 256, 300});   // four launches: every pointer offset against the oracle
    wsk::WideSplitKWorkspace ws;
    double worst = 0.0;
    for (const Case& c : cases) {
        const Host h = make_host(c);
        Device d(q, h);
        const std::string name = "LOSSLESS " + c.name();
        if (!check(launch_lossless(q, ws, h, d), name + ": refused")) continue;
        bool guards_ok = false;
        const Diff r = compare(d.read(&guards_ok), oracle(h));
        worst = std::max(worst, r.max_abs);
        const bool ok = r.bad == 0 && r.max_abs <= kLosslessTol && guards_ok;
        char line[96];
        std::snprintf(line, sizeof line, ": max_abs=%.3e non_finite=%zu guards=%s", r.max_abs, r.bad,
                      guards_ok ? "ok" : "WRITTEN");
        if (check(ok, name + line)) std::printf("PASS %s%s\n", name.c_str(), line);
    }
    std::printf("Lossless correctness cases=%zu global_max_abs=%.3e tolerance=%.1e\n", cases.size(), worst, kLosslessTol);
    return worst;
}

void eligibility(sycl::queue& q) {
    const auto plan = [](std::vector<int32_t> pos, int heads, int kv, int hd, int win, bool on_ring, int rows, int target = 128) {
        return wsk::wide_splitk_plan(pos.data(), static_cast<int>(pos.size()), heads, kv, hd, win, on_ring, rows, target);
    };
    check(plan({63}, 8, 2, 256, 0, false, 64).ok, "64 keys are eligible");
    check(!plan({62}, 8, 2, 256, 0, false, 64).ok, "63 keys fall back");
    check(plan({0, 62, 63}, 8, 2, 256, 0, false, 64).ok, "the longest row decides");
    check(!plan({5000}, 8, 2, 256, 32, false, 8192).ok, "a 32-key window falls back");
    check(!plan({64}, 8, 2, 256, 0, false, 64).ok, "a position past the slot falls back");
    check(!plan({-1, 500}, 8, 2, 256, 0, false, 1024).ok, "a negative position falls back");
    check(!plan({500}, 8, 2, 64, 0, false, 1024).ok && !plan({500}, 8, 2, 384, 0, false, 1024).ok, "other head_dim fall back");
    check(!plan({500}, 8, 8, 256, 0, false, 1024).ok && !plan({500}, 48, 3, 256, 0, false, 1024).ok, "G = 1 and 16 fall back");
    check(!plan({500}, 9, 2, 256, 0, false, 1024).ok, "n_heads % n_kv_heads falls back");
    check(!plan(std::vector<int32_t>(65, 500), 8, 2, 256, 0, false, 1024).ok, "M = 65 falls back");
    check(!plan({500}, 8, 2, 256, 0, true, 1280).ok && !plan({500}, 8, 2, 256, 1281, true, 1280).ok, "a ring needs a window that fits");
    check(!wsk::wide_splitk_plan(nullptr, 1, 8, 2, 256, 0, false, 1024, 128).ok, "no host positions: fall back");
    check(plan({std::numeric_limits<int32_t>::max()}, 8, 2, 256, 1024, true, 1280).n_splits == 16, "INT32_MAX position on a ring");
    check(plan({7916, 7916, 7916, 7916}, 8, 2, 512, 0, false, 8192).n_splits == 16, "128 work-groups at M = 4, KVH = 2");
    check(plan({7916, 7916, 7916, 7916}, 8, 2, 512, 0, false, 8192, 80).n_splits == 10, "80 work-groups on BMG-G21");
    check(wsk::target_work_groups(256) == 128 && wsk::target_work_groups(160) == 80 && wsk::target_work_groups(128) == 64,
          "work-group targets");

    const auto lossless_plan = [](std::vector<int32_t> pos, int heads, int kv, int hd, int win, int rows) {
        return wsk::wide_splitk_lossless_plan(pos.data(), static_cast<int>(pos.size()), heads, kv, hd, win, rows);
    };
    // No minimum length here: a fallback by the longest row would give a short row other bits alone than in a batch.
    check(lossless_plan({63}, 8, 2, 256, 0, 64).ok, "lossless: 64 keys are eligible");
    check(lossless_plan({62}, 8, 2, 256, 0, 64).ok, "lossless: 63 keys are eligible");
    check(lossless_plan({0}, 8, 2, 256, 0, 64).ok, "lossless: one key is eligible");
    check(lossless_plan({255}, 8, 2, 256, 0, 256).n_splits == 1, "lossless: 256 keys use one split");
    const auto boundary = lossless_plan({256}, 8, 2, 256, 0, 257);
    check(boundary.ok && boundary.n_splits == 2 && boundary.partial_floats == 4096 && boundary.lse_floats == 32,
          "lossless: 257 keys use two splits with exact workspace geometry");
    const auto heterogeneous = lossless_plan({255, 8191}, 8, 2, 512, 0, 8192);
    check(heterogeneous.ok && heterogeneous.n_splits == 32 && heterogeneous.partial_floats == 2 * 8 * 32 * 512 &&
              heterogeneous.lse_floats == 2 * 8 * 32 * 2,
          "lossless: only the longest row sizes the launch grid");
    check(lossless_plan({5000}, 8, 2, 256, 256, 8192).n_splits == 1,
          "lossless: SWA splits depend on window length, not absolute position");
    check(lossless_plan({5000}, 8, 2, 256, 32, 8192).ok, "lossless: a 32-key window is eligible");
    check(!lossless_plan({-1, 500}, 8, 2, 256, 0, 1024).ok &&
              !wsk::wide_splitk_lossless_plan(nullptr, 1, 8, 2, 256, 0, 1024).ok,
          "lossless: invalid positions fall back");
    const auto m65 = lossless_plan(std::vector<int32_t>(65, 500), 8, 2, 256, 0, 1024);
    check(m65.ok && m65.chunk_rows == wsk::kMaxRows && m65.partial_floats == size_t{64} * 8 * 2 * 256,
          "lossless: M = 65 runs in launches of 64 rows");
    std::vector<int32_t> bad_tail(65, 500);
    bad_tail[64] = 1024;
    check(!lossless_plan(bad_tail, 8, 2, 256, 0, 1024).ok, "lossless: a bad row in the second launch refuses the whole batch");
    check(lossless_plan(std::vector<int32_t>(64, 8191), 1 << 20, 1 << 18, 128, 0, 8192).chunk_rows == 2 &&
              !lossless_plan({8191}, 1 << 22, 1 << 20, 128, 0, 8192).ok,
          "lossless: the launch grid stays within INT_MAX work-items");
    std::size_t overflow_out = 17;
    check(!wsk::checked_size_mul(std::numeric_limits<std::size_t>::max(), 2, overflow_out) && overflow_out == 17,
          "lossless: size_t multiplication overflow is refused without a partial result");
    for (uint32_t cap : {0u, 1u, 320u, 1280u, 4352u})
        for (uint32_t pos : {0u, 1u, 319u, 320u, 1279u, 1280u, 999999u, 0x7fffffffu, 0xffffffffu})
            check(wsk::ring_row(pos, cap) == ring::ring_row(pos, cap), "ring_row matches gemma4_swa_kv_ring.hpp");

    // A refused launch writes nothing and allocates nothing.
    const Host h = make_host({Mode::Linear, false, 256, 4, 2, 2, 40});
    Device d(q, h);
    wsk::WideSplitKWorkspace ws;
    check(!launch_new(q, ws, h, d) && ws.capacity_bytes() == 0, "a 40-key Balanced batch is refused without an allocation");
    const auto out = d.read();
    check(std::all_of(out.begin(), out.end(), [](float x) { return x == kGuard; }), "a refused launch leaves the output alone");
    wsk::WideSplitKWorkspace ws40;
    const bool launched40 = launch_lossless(q, ws40, h, d);
    const Diff r40 = launched40 ? compare(d.read(), oracle(h)) : Diff{1.0, 1};
    check(launched40 && r40.bad == 0 && r40.max_abs <= kLosslessTol, "the same 40-key batch runs on the lossless kernel");

    // Planes that the 8-element vector loads cannot read are refused too. The pointers are only compared, never read.
    const Host ok = make_host({Mode::Linear, false, 256, 4, 2, 2, 300}), ok8 = make_host({Mode::Linear, true, 256, 4, 2, 2, 300});
    Device f(q, ok), g(q, ok8);
    const auto shifted16 = [&](int k, int v) {
        return wsk::try_launch_wide_splitk_gqa<false>(q, ws, f.Q, f.k16 + k, f.v16 + v, nullptr, nullptr, nullptr, nullptr, f.out,
                                                      ok.c.M, f.slot, f.pos, ok.pos.data(), false, ok.c.rows(), ok.c.n_heads(),
                                                      ok.c.n_kv, ok.c.hd, ok.c.scale(), ok.c.window());
    };
    const auto shifted8 = [&](int k, int v) {
        return wsk::try_launch_wide_splitk_gqa<true>(q, ws, g.Q, nullptr, nullptr, g.k8 + k, g.ksc, g.v8 + v, g.vsc, g.out,
                                                     ok8.c.M, g.slot, g.pos, ok8.pos.data(), false, ok8.c.rows(), ok8.c.n_heads(),
                                                     ok8.c.n_kv, ok8.c.hd, ok8.c.scale(), ok8.c.window());
    };
    check(!shifted16(4, 0) && !shifted16(0, 1) && ws.capacity_bytes() == 0, "FP16 planes off a 16-byte boundary are refused");
    check(!shifted8(4, 0) && !shifted8(0, 1) && ws.capacity_bytes() == 0, "Q8_0 planes off an 8-byte boundary are refused");
    const auto shifted_lossless = [&](int k, int v) {
        return wsk::try_launch_wide_splitk_gqa_lossless(q, ws, f.Q, f.k16 + k, f.v16 + v, f.out, ok.c.M, f.slot, f.pos,
                                                        ok.pos.data(), ok.c.rows(), ok.c.n_heads(), ok.c.n_kv, ok.c.hd,
                                                        ok.c.scale(), ok.c.window());
    };
    check(!shifted_lossless(4, 0) && !shifted_lossless(0, 1) && ws.capacity_bytes() == 0,
          "lossless: FP16 planes off a 16-byte boundary are refused");
}

// One NaN key poisons the heads that read it, and no others.
void nan_propagation(sycl::queue& q) {
    Host h = make_host({Mode::Linear, false, 256, 4, 2, 2, 300});
    h.k16[(h.row_index(0, 150) * h.c.n_kv + 1) * h.c.hd + 7] = sycl::half(kNaN);
    Device d(q, h);
    wsk::WideSplitKWorkspace ws;
    if (!check(launch_new(q, ws, h, d), "NaN case refused")) return;
    const auto out = d.read();
    size_t wrong = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t head = i / h.c.hd;
        const bool reads_it = head >= 4 && head < 8;   // row 0, KV head 1
        if (std::isnan(out[i]) != reads_it) ++wrong;
    }
    check(wrong == 0, "NaN propagation: " + std::to_string(wrong) + " wrong values");
}

void lossless_nan_propagation(sycl::queue& q) {
    Host h = make_host({Mode::Linear, false, 256, 4, 2, 2, 300});
    h.k16[(h.row_index(0, 150) * h.c.n_kv + 1) * h.c.hd + 7] = sycl::half(kNaN);
    Device d(q, h);
    wsk::WideSplitKWorkspace ws;
    if (!check(launch_lossless(q, ws, h, d), "lossless NaN case refused")) return;
    const auto out = d.read();
    size_t wrong = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t head = i / h.c.hd;
        const bool reads_it = head >= 4 && head < 8;
        if (std::isnan(out[i]) != reads_it) ++wrong;
    }
    check(wrong == 0, "lossless NaN propagation: " + std::to_string(wrong) + " wrong values");
}

// Scores of -inf everywhere: every key weighs the same, in each tile, split and merge. inf - inf must not turn that into NaN.
void lossless_all_minus_inf(sycl::queue& q) {
    Host h = make_host({Mode::Linear, false, 256, 4, 2, 2, 600});   // three splits
    const int hd = h.c.hd;
    for (size_t i = 0; i < h.k16.size(); ++i) h.k16[i] = sycl::half(i % hd == 0 ? -std::numeric_limits<float>::infinity() : 0.0f);
    for (size_t i = 0; i < h.q.size(); i += hd) h.q[i] = 1.0f;
    std::vector<double> mean(h.q.size(), 0.0);
    std::vector<float> v(hd);
    for (int m = 0; m < h.c.M; ++m)
        for (int head = 0; head < h.c.n_heads(); ++head) {
            double* dst = mean.data() + (static_cast<size_t>(m) * h.c.n_heads() + head) * hd;
            const int64_t t0 = h.first(m), n = int64_t{h.pos[m]} + 1 - t0;
            for (int64_t i = 0; i < n; ++i) {
                h.load(true, m, t0 + i, head / h.c.G, v.data());
                for (int e = 0; e < hd; ++e) dst[e] += static_cast<double>(v[e]) / static_cast<double>(n);
            }
        }
    Device d(q, h);
    wsk::WideSplitKWorkspace ws;
    if (!check(launch_lossless(q, ws, h, d), "lossless -inf case refused")) return;
    const Diff r = compare(d.read(), mean);
    check(r.bad == 0 && r.max_abs <= kLosslessTol, "lossless: all scores -inf: non_finite=" + std::to_string(r.bad) +
                                                       " max_abs=" + std::to_string(r.max_abs));
}

// The host side of a batch made of some rows of `base`, in that order.
Host view_of(const Host& base, const std::vector<int>& rows) {
    Host view;
    view.c = base.c;
    view.c.M = static_cast<int>(rows.size());
    for (int row : rows) {
        const auto begin = base.q.begin() + static_cast<std::ptrdiff_t>(row * base.c.row_floats());
        view.q.insert(view.q.end(), begin, begin + static_cast<std::ptrdiff_t>(base.c.row_floats()));
        view.slot.push_back(base.slot[row]);
        view.pos.push_back(base.pos[row]);
    }
    for (int m = 0; m < view.c.M; ++m) view.keys += int64_t{view.pos[m]} + 1 - view.first(m);
    return view;
}

// Byte-for-byte comparison of batches of `base`'s rows with the same rows launched alone. All views share the base K/V planes;
// only Q, metadata and output are gathered, so a seed or slot-layout difference cannot masquerade as a geometry difference.
struct BatchChecker {
    sycl::queue& q;
    const Host& base;
    std::string what;
    Device base_device;
    wsk::WideSplitKWorkspace solo_ws;
    std::vector<std::vector<float>> single;
    size_t bit_diffs = 0, row_checks = 0;   // rows that differ, rows compared

    BatchChecker(sycl::queue& queue, const Host& b, std::string label)
        : q(queue), base(b), what(std::move(label)), base_device(queue, b), single(static_cast<size_t>(b.c.M)) {}

    std::vector<float> run(wsk::WideSplitKWorkspace& ws, const std::vector<int>& rows) {
        const Host view = view_of(base, rows);
        Device d(q, view);
        d.k16 = base_device.k16;
        d.v16 = base_device.v16;
        const bool launched = launch_lossless(q, ws, view, d);
        bool guards_ok = false;
        auto out = d.read(&guards_ok);
        check(launched && guards_ok, "lossless batch view launch/guards " + what);
        return out;
    }
    void compare_batch(wsk::WideSplitKWorkspace& ws, const char* label, const std::vector<int>& rows) {
        const auto got = run(ws, rows);
        const size_t n = base.c.row_floats();
        for (size_t j = 0; j < rows.size(); ++j) {
            auto& alone = single[static_cast<size_t>(rows[j])];
            if (alone.empty()) alone = run(solo_ws, {rows[j]});
            ++row_checks;
            const bool same = std::memcmp(got.data() + j * n, alone.data(), n * sizeof(float)) == 0;
            if (!same) ++bit_diffs;
            check(same, "lossless 0-bit batch independence " + std::string(label) + " " + what + " row=" + std::to_string(rows[j]));
        }
    }
};

std::vector<int> row_range(int n) {
    std::vector<int> rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) rows[static_cast<size_t>(i)] = i;
    return rows;
}

void lossless_batch_independence(sycl::queue& q) {
    size_t bit_diffs = 0, row_checks = 0;
    wsk::WideSplitKWorkspace ws;
    // Runs `body` on the rows at `positions` and prints PASS only if nothing failed meanwhile.
    const auto run_case = [&](const char* set, Mode mode, int hd, int G, const std::vector<int32_t>& positions, auto&& body) {
        const int failures_before = failures;
        const int max_seq = *std::max_element(positions.begin(), positions.end()) + 1;
        const Host base = make_host({mode, false, hd, G, 2, static_cast<int>(positions.size()), max_seq}, positions);
        BatchChecker b(q, base, std::string(set) + " " + base.c.name());
        body(b);
        bit_diffs += b.bit_diffs;
        row_checks += b.row_checks;
        std::printf("%s LOSSLESS_BATCH %s rows=%zu bit_diffs=%zu\n", failures == failures_before ? "PASS" : "FAIL", b.what.c_str(),
                    b.row_checks, b.bit_diffs);
    };

    const int32_t position_sets[][4] = {{63, 255, 511, 1023}, {127, 300, 900, 2047}};
    for (const auto& position_set : position_sets)
        for (int hd : {128, 256, 512})
            for (Mode mode : {Mode::Linear, Mode::LinearSwa}) {
                std::vector<int32_t> positions(16);
                for (int m = 0; m < 16; ++m) positions[m] = position_set[m % 4];
                run_case("mixed", mode, hd, 4, positions, [&](BatchChecker& b) {
                    const std::vector<int> all = row_range(16), reversed(all.rbegin(), all.rend());
                    b.compare_batch(ws, "M4", {0, 1, 2, 3});
                    b.compare_batch(ws, "M4-permuted", {2, 0, 3, 1});
                    b.compare_batch(ws, "M16", all);
                    b.compare_batch(ws, "M16-permuted", reversed);
                });
            }

    // Around 64 keys, the Balanced minimum: 63 keys alone and next to 64, and 10 keys alone and next to 501.
    for (int hd : {128, 256, 512})
        for (Mode mode : {Mode::Linear, Mode::LinearSwa})
            run_case("short", mode, hd, 4, {62, 63, 9, 500}, [&](BatchChecker& b) {
                b.compare_batch(ws, "63+64 keys", {0, 1});
                b.compare_batch(ws, "10+501 keys", {2, 3});
                b.compare_batch(ws, "all", {3, 2, 1, 0});
            });

    // Around 64 rows, the most of one launch: row 64 is alone in the second launch of M = 65.
    for (int hd : {128, 256, 512}) {
        std::vector<int32_t> positions(65);
        for (int m = 0; m < 65; ++m) positions[m] = (m * 37 + 5) % 300;
        positions[0] = 299;   // two splits in the first launch, one in the second
        positions[64] = 200;
        run_case("rows", Mode::Linear, hd, 4, positions, [&](BatchChecker& b) {
            b.compare_batch(ws, "M64", row_range(64));
            b.compare_batch(ws, "M65", row_range(65));
        });
    }

    // Scratch for exactly one row: G = 8, two KV heads, 32 splits and HD = 512 need the workspace's minimum allocation.
    run_case("tight VRAM", Mode::Linear, 512, 8, {8191, 300, 62, 4000}, [&](BatchChecker& b) {
        const std::vector<int> all = row_range(4);
        const size_t one_row = size_t{16} * 32 * 512, limit = (one_row + size_t{4} * 1024) * sizeof(float);
        size_t used = 0, used_refused = 0;   // outlive the workspaces that count in them
        wsk::WideSplitKWorkspace full, tight, refused;
        b.compare_batch(full, "full workspace", all);
        check(full.partial_capacity() == 4 * one_row, "the full workspace holds all four rows");
        tight.bind_vram_tracker(&used, limit);
        b.compare_batch(tight, "one-row launches", all);
        check(tight.partial_capacity() == one_row && used == limit, "the capped workspace holds one row");

        refused.bind_vram_tracker(&used_refused, limit - 1);
        const Host view = view_of(b.base, all);
        Device d(q, view);
        d.k16 = b.base_device.k16;
        d.v16 = b.base_device.v16;
        check(!launch_lossless(q, refused, view, d) && refused.capacity_bytes() == 0 && used_refused == 0,
              "no room for one row: refused without an allocation");
        const auto out = d.read();
        check(std::all_of(out.begin(), out.end(), [](float x) { return x == kGuard; }), "a refused lossless launch writes nothing");
    });
    // Exact tight-VRAM counterexample: HD=512, 32 heads (G=8, KV=4), limit = 1,064,960 B (< 2 MiB one-row worst case).
    // Both a 63-key solo row and [63-key, 8192-key] must refuse identically so companions cannot flip arithmetic.
    {
        const Host h_big = make_host({Mode::Linear, false, 512, 8, 4, 2, 8192});
        const int32_t pos_both[2] = {62, 8191};
        const int32_t pos_solo[1] = {62};
        const size_t lim = (size_t{256} * 1024 + size_t{4} * 1024) * sizeof(float);   // 1,064,960 B
        size_t used = 0;
        wsk::WideSplitKWorkspace ws_cap;
        ws_cap.bind_vram_tracker(&used, lim);
        Device d_cap(q, h_big);
        q.memcpy(d_cap.pos, pos_both, sizeof(pos_both)).wait_and_throw();
        const bool ok_solo = wsk::try_launch_wide_splitk_gqa_lossless(
            q, ws_cap, d_cap.Q, d_cap.k16, d_cap.v16, d_cap.out, 1, d_cap.slot, d_cap.pos, pos_solo, h_big.c.rows(),
            h_big.c.n_heads(), h_big.c.n_kv, h_big.c.hd, h_big.c.scale(), 0);
        const bool ok_both = wsk::try_launch_wide_splitk_gqa_lossless(
            q, ws_cap, d_cap.Q, d_cap.k16, d_cap.v16, d_cap.out, 2, d_cap.slot, d_cap.pos, pos_both, h_big.c.rows(),
            h_big.c.n_heads(), h_big.c.n_kv, h_big.c.hd, h_big.c.scale(), 0);
        check(!ok_solo && !ok_both && used == 0 && ws_cap.capacity_bytes() == 0,
              "32-head HD512 1,064,960 B cap refuses 63-key solo and [63, 8192] identically");
    }
    check(bit_diffs == 0, "lossless batch independence total bit_diffs=" + std::to_string(bit_diffs));
    std::printf("Lossless batch independence row_checks=%zu bit_diffs=%zu\n", row_checks, bit_diffs);
}

void workspace(sycl::queue& q) {
    wsk::WideSplitKWorkspace ws;
    check(ws.capacity_bytes() == 0 && !ws.d_partial && !ws.d_lse, "a new workspace owns nothing");
    const Host small = make_host({Mode::Linear, false, 256, 4, 2, 2, 300});
    Device ds(q, small);
    const auto ref = oracle(small);
    const auto run = [&](const char* when) {
        const bool launched = launch_new(q, ws, small, ds);
        const Diff r = launched ? compare(ds.read(), ref) : Diff{1.0, 1};
        check(launched && r.bad == 0 && r.max_abs <= kTol, std::string("workspace: launch ") + when);
    };
    run("on first use");
    float* const partial = ws.d_partial;
    float* const lse = ws.d_lse;
    const size_t cap_p = ws.partial_capacity(), cap_l = ws.lse_capacity();
    check(partial && lse, "first use allocates");
    run("again");
    check(ws.ensure(q, 1, 1) && ws.d_partial == partial && ws.d_lse == lse && ws.partial_capacity() == cap_p, "smaller requests reuse the buffers");
    // Grow with a launch in flight: the growth has to wait for it.
    check(launch_new(q, ws, small, ds) && ws.ensure(q, cap_p + 1, cap_l), "growth of one buffer");
    check(ws.partial_capacity() == cap_p + 1 && ws.d_lse == lse && ws.lse_capacity() == cap_l, "only the small buffer grew");
    const Diff in_flight = compare(ds.read(), ref);
    check(in_flight.bad == 0 && in_flight.max_abs <= kTol, "the launch before the growth is intact");
    run("after growth");
    wsk::WideSplitKWorkspace moved = std::move(ws);
    check(ws.capacity_bytes() == 0 && !ws.d_partial && moved.d_partial && moved.lse_capacity() == cap_l, "a move hands the buffers over");
    ws = std::move(moved);
    run("after two moves");
    sycl::queue other{q.get_context(), q.get_device(), sycl::property::queue::in_order{}};
    bool threw = false;
    try { (void)ws.ensure(other, 1, 1); } catch (const std::logic_error&) { threw = true; }
    check(threw, "another queue is refused");
    ws.release();
    check(ws.capacity_bytes() == 0 && !ws.d_partial && !ws.d_lse, "release frees both buffers");
    ws.release();
    check(ws.ensure(other, 1, 1), "a released workspace takes a new queue");
    ws.release();
    run("after release");
    std::printf("Workspace: growth, reuse, move and release checked\n");
}

void benchmark(sycl::queue& q) {
    const Case shapes[] = {
        {Mode::Linear, false, 512, 4, 2, 4, 7917}, {Mode::Linear, true, 512, 4, 2, 4, 7917},
        {Mode::Linear, false, 512, 4, 2, 4, 32509}, {Mode::Linear, true, 512, 4, 2, 4, 32509},
        {Mode::Linear, false, 128, 4, 8, 4, 7917}, {Mode::Linear, true, 128, 4, 8, 4, 7917},
        {Mode::LinearSwa, false, 256, 4, 2, 4, 7917}, {Mode::LinearSwa, true, 256, 4, 2, 4, 7917},
        {Mode::Ring, false, 256, 4, 2, 4, 7917}, {Mode::Ring, true, 256, 4, 2, 4, 7917},
        {Mode::Ring, false, 256, 4, 2, 16, 7917}, {Mode::Linear, false, 128, 4, 8, 32, 1024},
    };
    wsk::WideSplitKWorkspace ws;
    for (Case c : shapes) {
        c.same_len = true;
        const Host h = make_host(c);
        Device d(q, h);
        const auto time_us = [&](auto&& launch) {
            constexpr int kIters = 10;
            for (int i = 0; i < 2; ++i) launch();
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) launch();
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        };
        // Old, new, new, old: a clock ramp does not favour either.
        bool launched = true;
        const auto run_new = [&] { launched = launch_new(q, ws, h, d) && launched; };
        const auto run_old = [&] { launch_old(q, h, d); };
        double old_us = time_us(run_old);
        const auto old_out = d.read();
        double new_us = time_us(run_new);
        const auto new_out = d.read();
        new_us = 0.5 * (new_us + time_us(run_new));
        old_us = 0.5 * (old_us + time_us(run_old));
        const Diff r = compare(new_out, std::vector<double>(old_out.begin(), old_out.end()));
        // Live K/V bytes, each counted once. The old kernels read them G times.
        const double bytes = static_cast<double>(h.keys) * c.n_kv * (c.q8 ? 2.0 * c.hd + c.hd / 8.0 : 4.0 * c.hd);
        check(launched && r.bad == 0 && r.max_abs <= kTol, "bench " + c.name() + ": old and new differ");
        std::printf("BENCH %s\n  new %.1f us (%.1f GB/s)  old %.1f us (%.1f GB/s)  speedup %.2fx  new-old max_abs=%.3e\n",
                    c.name().c_str(), new_us, bytes / new_us / 1e3, old_us, bytes / old_us / 1e3, old_us / new_us, r.max_abs);
    }
}

void benchmark_lossless(sycl::queue& q) {
    const Case shapes[] = {
        {Mode::Linear, false, 512, 4, 2, 4, 7917},
        {Mode::Linear, false, 512, 4, 2, 4, 32509},
        {Mode::Linear, false, 128, 4, 8, 4, 7917},
        {Mode::LinearSwa, false, 256, 4, 2, 4, 7917},
        {Mode::Linear, false, 128, 4, 8, 32, 1024},
    };
    wsk::WideSplitKWorkspace ws;
    for (Case c : shapes) {
        c.same_len = true;
        const Host h = make_host(c);
        Device d(q, h);
        const auto time_us = [&](auto&& launch) {
            constexpr int kIters = 10;
            for (int i = 0; i < 2; ++i) launch();
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) launch();
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        };
        bool launched = true;
        const auto run_new = [&] { launched = launch_lossless(q, ws, h, d) && launched; };
        const auto run_old = [&] { launch_old<false>(q, h, d); };
        double old_us = time_us(run_old);
        const auto old_out = d.read();
        double new_us = time_us(run_new);
        const auto new_out = d.read();
        if (!launched) {
            check(false, "bench LOSSLESS " + c.name() + ": launch refused");
            continue;
        }
        new_us = 0.5 * (new_us + time_us(run_new));
        old_us = 0.5 * (old_us + time_us(run_old));
        if (!launched) {
            check(false, "bench LOSSLESS " + c.name() + ": launch refused on second pass");
            continue;
        }
        const Diff r = compare(new_out, std::vector<double>(old_out.begin(), old_out.end()));
        const double bytes = static_cast<double>(h.keys) * c.n_kv * 4.0 * c.hd;
        const bool valid = r.bad == 0 && r.max_abs <= kLosslessTol;
        check(valid, "bench LOSSLESS " + c.name() + ": old and new differ");
        if (!valid) continue;
        std::printf("BENCH_LOSSLESS %s\n  lossless %.1f us (%.1f GB/s)  old %.1f us (%.1f GB/s)  speedup %.2fx  max_abs=%.3e\n",
                    c.name().c_str(), new_us, bytes / new_us / 1e3, old_us, bytes / old_us / 1e3, old_us / new_us, r.max_abs);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool run_correctness = true, run_benchmark = true, quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--correctness-only") run_benchmark = false;
        else if (arg == "--benchmark-only") run_correctness = false;
        else if (arg == "--quick") quick = true;
        else {
            std::fprintf(stderr, "Usage: %s [--correctness-only | --benchmark-only] [--quick]\n", argv[0]);
            return 2;
        }
    }
    if (!run_correctness && !run_benchmark) {
        std::fprintf(stderr, "%s: --correctness-only and --benchmark-only exclude each other\n", argv[0]);
        return 2;
    }
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
        const auto cu = q.get_device().get_info<sycl::info::device::max_compute_units>();
        std::printf("Device: %s, %u compute units, %d work-groups targeted\n",
                    q.get_device().get_info<sycl::info::device::name>().c_str(), static_cast<unsigned>(cu), wsk::target_work_groups(cu));
        if (run_correctness) {
            eligibility(q);
            nan_propagation(q);
            workspace(q);
            correctness(q, quick);
            lossless_correctness(q, quick);
            lossless_nan_propagation(q);
            lossless_all_minus_inf(q);
            lossless_batch_independence(q);
        }
        if (run_benchmark) {
            benchmark(q);
            benchmark_lossless(q);
        }
    } catch (const std::exception& e) {   // sycl::exception too
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }
    if (failures) {
        std::printf("WIDE_SPLITK_GQA_GPU_FAIL failures=%d\n", failures);
        return 1;
    }
    std::printf("WIDE_SPLITK_GQA_GPU_PASS\n");
    return 0;
}
