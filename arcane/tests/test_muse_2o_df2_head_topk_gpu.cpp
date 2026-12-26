// Wave-2O: fused Q5_K / Q6_K head top-16 over base bands + arbitrary shortlist bands
// (try_df2_head_topk / Df2HeadTopKArgs in muse_glimmer_kq_int8.hpp). Decoupled: only that
// header is included (it pulls in xe2_sampler.hpp). Compile with build.sh's flags:
//   -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// Synthetic data only. K = 6656, logits_cap = 15 * 202048 * 4.
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_kq_int8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
namespace sm = b70::sampler;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;

namespace {
constexpr int kK = 6656, kVocab = 202048, kSmallVocab = 4096;
constexpr size_t kLogitsCap = size_t(15) * 202048 * 4;
constexpr size_t kFlushBytes = size_t(128) << 20;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
static_assert(sizeof(sm::Cand) == 8, "Cand layout");

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        if (++failures <= 60) std::printf("FAIL %s\n", what.c_str());
    }
}

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
}

uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const void* src, size_t bytes) {
        if (bytes > n * sizeof(T)) throw std::logic_error("put overflow");
        q.memcpy(p, src, bytes).wait_and_throw();
    }
    void get(void* dst, size_t bytes) const { q.memcpy(dst, p, bytes).wait_and_throw(); }
};

// Raw in-place KQ tiles (same synthetic tile writer as test_muse_2n): finite signed FP16 scales, random quants.
void fill_tiles(uint32_t type, uint8_t* p, size_t bytes, uint32_t seed) {
    parallel(bytes / 4096 + 1, [=](size_t c) {
        const size_t end = std::min(bytes, (c + 1) * 4096);
        for (size_t i = c * 4096; i + 4 <= end; i += 4) {
            const uint32_t v = mix(seed * 0x9e3779b9u + uint32_t(i / 4)) ^ uint32_t(i >> 34);
            std::memcpy(p + i, &v, 4);
        }
    });
    const size_t words = type == GGML_Q5_K ? kq::Q5::WORDS : kq::Q6::WORDS, tiles = bytes / (words * 4);
    parallel(tiles, [=](size_t t) {
        uint8_t* const tile = p + t * words * 4;
        for (int r = 0; r < 16; ++r) {
            const uint32_t s = mix(seed + uint32_t(t * 16) + uint32_t(r));
            const uint16_t h = uint16_t(0x0e00u + (mix(s ^ 0x5555u) & 0x0bffu) + ((mix(s ^ 0x5555u) & 0x4000u) ? 0x8000u : 0u));
            if (type == GGML_Q5_K) {
                const uint16_t d[2] = {h, uint16_t(0x0e00u + (mix(s ^ 0x7777u) & 0x0bffu))};
                std::memcpy(tile + r * 4, d, 4);
            } else {
                std::memcpy(tile + 832 * 4 + r * 2, &h, 2);
            }
        }
    });
}

std::vector<float> normal_x(int M, uint32_t seed) {
    std::vector<float> v(size_t(M) * kK);
    parallel(size_t(M), [&](size_t m) { for (int k = 0; k < kK; ++k) v[m * kK + k] = 0.05f * normal(mix(seed) + uint32_t(m * kK + k)); });
    return v;
}

// Row 0 all-zero (ties across every band), then NaN / +Inf / -Inf / extreme rows and sprinkled specials.
std::vector<float> edge_x(int M, uint32_t seed) {
    std::vector<float> v(size_t(M) * kK);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < kK; ++k) {
            float x = 0.05f * normal(mix(seed) + uint32_t(m * kK + k));
            if (m == 0) x = 0.0f;
            else if (m == 1) x *= 1e4f;
            else if (m == 2 && (k % 2)) x = 0.0f;
            v[size_t(m) * kK + k] = x;
        }
    for (int m = 1; m < M; ++m) {
        v[size_t(m) * kK + (m * 13) % kK] = (m % 3 == 0) ? kNan : (m % 3 == 1 ? kInf : -kInf);
        v[size_t(m) * kK + (m * 37 + 5) % kK] = kInf;
    }
    if (M > 1) {
        float* const last = &v[size_t(M - 1) * kK];
        last[0] = kNan; last[1] = kInf; last[2] = -kInf; last[3] = 0.0f;
    }
    return v;
}

// Full FP32 logits via SplitKernel<Q,1,1,4,false,L1C> on the same quantized activations.
template <class Q, int L1C>
void split_full(sycl::queue& q, const uint8_t* w, const float* x, void* act, float* y, int M, int vocab) {
    kq::launch_quant(q, x, act, M, kK);
    kq::Mats m{};
    m.type = Q::TYPE;
    m.add(w, y, vocab);
    kq::Args a = kq::args(m, kK, M);
    a.x = static_cast<const int8_t*>(act);
    a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * kK);
    a.pad = kq::pad32(M);
    kq::submit<kq::SplitKernel<Q, 1, 1, 4, false, L1C>>(q, a, vocab);
}

void cpu_top16(const std::vector<float>& logits, int M, int vocab, int base_bands, const std::vector<uint16_t>& extra,
               std::vector<uint8_t>& want_cand, std::vector<uint32_t>& want_counts, int* cross_band_ties = nullptr) {
    want_cand.assign(size_t(M) * 16 * sizeof(sm::Cand), 0x5a);
    want_counts.assign(size_t(M), 0);
    std::vector<int> bands;
    for (int b = 0; b < base_bands; ++b) bands.push_back(b);
    for (uint16_t b : extra) bands.push_back(b);
    if (cross_band_ties) *cross_band_ties = 0;
    std::vector<uint64_t> keys;
    for (int m = 0; m < M; ++m) {
        keys.clear();
        for (int b : bands)
            for (int c = 0; c < 16; ++c) {
                const float v = sm::canon_logit(logits[size_t(m) * vocab + size_t(b) * 16 + c]);
                if (sm::live_logit(v)) keys.push_back(sm::order_key(v, uint32_t(b * 16 + c)));
            }
        const size_t take = std::min<size_t>(16, keys.size());
        std::partial_sort(keys.begin(), keys.begin() + take, keys.end());
        want_counts[size_t(m)] = uint32_t(take);
        for (size_t k = 0; k < take; ++k) {
            const sm::Cand c{sm::key_logit(keys[k]), uint32_t(keys[k])};
            std::memcpy(want_cand.data() + (size_t(m) * 16 + k) * sizeof(sm::Cand), &c, sizeof(c));
            if (cross_band_ties && k + 1 < take && uint32_t(keys[k] & 0xFFFFFFFFull) / 16u != uint32_t(keys[k + 1] & 0xFFFFFFFFull) / 16u &&
                sm::key_logit(keys[k]) == sm::key_logit(keys[k + 1]))
                ++*cross_band_ties;
        }
    }
}

struct Bufs {
    sycl::queue& q;
    Buffer<uint8_t> act, logits;
    Buffer<float> x, full;
    Buffer<sm::Cand> cand;
    Buffer<uint32_t> counts;
    explicit Bufs(sycl::queue& q_)
        : q(q_), act(q_, kq::scratch_bytes(15, kK)), logits(q_, kLogitsCap),
          x(q_, 15 * size_t(kK)), full(q_, 15 * size_t(kVocab)), cand(q_, 15 * 16), counts(q_, 15) {}

    kq::Df2HeadTopKArgs args(uint32_t type, const uint8_t* w, int vocab, int M, int base_bands,
                             const std::vector<uint16_t>& extra, size_t logits_cap = kLogitsCap) {
        kq::Df2HeadTopKArgs a{};
        a.type = type; a.w = w; a.x = x.p; a.act_scratch = act.p; a.act_cap = act.n;
        a.logits_buf = reinterpret_cast<float*>(logits.p); a.logits_cap = logits_cap; a.cand_out = cand.p; a.counts_out = counts.p;
        a.vocab = vocab; a.K = kK; a.M = M; a.base_bands = base_bands;
        a.extra_bands_host = extra.empty() ? nullptr : extra.data();
        a.num_extra = int(extra.size());
        return a;
    }

    void run_case(uint32_t type, const uint8_t* w, int vocab, int M, int base_bands, const std::vector<uint16_t>& extra,
                  const std::vector<float>& xv, const std::string& tag, bool expect_ties = false) {
        q.memcpy(x.p, xv.data(), size_t(M) * kK * sizeof(float)).wait_and_throw();
        std::vector<float> fl(size_t(M) * vocab);
        if (type == GGML_Q5_K) split_full<kq::Q5, kq::kPastL2>(q, w, x.p, act.p, full.p, M, vocab);
        else split_full<kq::Q6, 0>(q, w, x.p, act.p, full.p, M, vocab);
        full.get(fl.data(), fl.size() * sizeof(float));
        std::vector<uint8_t> want_c, got_c(size_t(M) * 16 * sizeof(sm::Cand));
        std::vector<uint32_t> want_n, got_n(static_cast<size_t>(M));
        cpu_top16(fl, M, vocab, base_bands, extra, want_c, want_n);
        q.memset(cand.p, 0x5a, size_t(M) * 16 * sizeof(sm::Cand)).wait_and_throw();
        q.memset(counts.p, 0x5a, size_t(M) * sizeof(uint32_t)).wait_and_throw();
        kq::Df2HeadTopKArgs a = args(type, w, vocab, M, base_bands, extra);
        const bool ok = kq::try_df2_head_topk(q, a);
        q.wait_and_throw();
        cand.get(got_c.data(), got_c.size());
        counts.get(got_n.data(), got_n.size() * sizeof(uint32_t));
        check(ok, tag + " accepted");
        check(std::memcmp(got_c.data(), want_c.data(), got_c.size()) == 0, tag + " Cand memcmp");
        check(std::memcmp(got_n.data(), want_n.data(), got_n.size() * sizeof(uint32_t)) == 0, tag + " counts memcmp");
        if (expect_ties) {
            // Confirm the CPU reference genuinely saw cross-band exact ties inside the top 16.
            std::vector<uint64_t> keys;
            for (int b = 0; b < base_bands; ++b)
                for (int c = 0; c < 16; ++c) {
                    const float v = sm::canon_logit(fl[size_t(b) * 16 + c]);
                    if (sm::live_logit(v)) keys.push_back(sm::order_key(v, uint32_t(b * 16 + c)));
                }
            for (uint16_t b : extra)
                for (int c = 0; c < 16; ++c) {
                    const float v = sm::canon_logit(fl[size_t(b) * 16 + c]);
                    if (sm::live_logit(v)) keys.push_back(sm::order_key(v, uint32_t(b * 16 + c)));
                }
            std::sort(keys.begin(), keys.end());
            const size_t n = std::min<size_t>(16, keys.size());
            int ties = 0;
            for (size_t k = 1; k < n; ++k)
                if (sm::key_logit(keys[k]) == sm::key_logit(keys[k - 1]) &&
                    (keys[k] & 0xFFFFFFFFull) / 16u != (keys[k - 1] & 0xFFFFFFFFull) / 16u) ++ties;
            check(ties > 0, tag + " exercises cross-band ties");
        }
    }

    void refusal_tests(uint32_t type, const uint8_t* w) {
        const std::vector<uint16_t> ex{200, 131, 255, 199};
        kq::Df2HeadTopKArgs base = args(type, w, kSmallVocab, 7, 128, ex);
        check(kq::try_df2_head_topk(q, base), "refusal baseline accepted");
        q.wait_and_throw();
        auto reject = [&](const char* name, kq::Df2HeadTopKArgs a) { check(!kq::try_df2_head_topk(q, a), std::string("refuses ") + name); };
        { auto a = base; a.M = 1; reject("M=1", a); }
        { auto a = base; a.M = 16; reject("M=16", a); }
        { auto a = base; a.base_bands = 130; reject("base_bands%4!=0", a); }
        std::vector<uint16_t> many(513, 500);
        { auto a = base; a.num_extra = 513; a.extra_bands_host = many.data(); reject("num_extra>512", a); }
        { auto a = base; a.num_extra = 3; a.extra_bands_host = nullptr; reject("null extra_bands_host", a); }
        const size_t part = kq::df2_head_topk_partials_bytes(base.base_bands + base.num_extra, base.M);
        { auto a = base; a.logits_cap = part; reject("logits_cap overlaps extra tail", a); }
        { auto a = base; a.logits_cap = part + kq::kDf2HeadTopKExtraBytes - 64; reject("logits_cap too small", a); }
        { auto a = base; a.act_cap = kq::scratch_bytes(base.M, base.K) - 64; reject("act_cap too small", a); }
        { auto a = base; a.logits_buf = reinterpret_cast<float*>(a.act_scratch); reject("overlap logits_buf/act_scratch", a); }
        { auto a = base; a.cand_out = reinterpret_cast<sm::Cand*>(a.logits_buf); reject("overlap cand_out/logits_buf", a); }
        { auto a = base; a.counts_out = reinterpret_cast<uint32_t*>(a.cand_out); reject("overlap counts_out/cand_out", a); }
        uint16_t dup[4] = {200, 131, 200, 199};
        { auto a = base; a.extra_bands_host = dup; check(kq::df2_head_topk_ok(a) && !kq::try_df2_head_topk(q, a), "refuses duplicate extra_bands in try"); }
        uint16_t hi[4] = {200, 131, 256, 199};   // 256 == kSmallVocab / 16
        { auto a = base; a.extra_bands_host = hi; check(kq::df2_head_topk_ok(a) && !kq::try_df2_head_topk(q, a), "refuses OOB band >= vocab/16 in try"); }
        uint16_t low[4] = {200, 131, 100, 199};   // 100 < base_bands (128)
        { auto a = base; a.extra_bands_host = low; check(kq::df2_head_topk_ok(a) && !kq::try_df2_head_topk(q, a), "refuses extra band < base_bands in try"); }
        sycl::queue q_oo(sycl::gpu_selector_v, sycl::property_list{});
        check(!q_oo.is_in_order() && !kq::try_df2_head_topk(q_oo, base), "refuses out-of-order queue");
        q.wait();
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2.0;
}
double min_of(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

std::vector<uint16_t> make_extras(int base_bands, int total_bands, int n, bool include_12500, uint32_t seed) {
    std::vector<uint16_t> out;
    uint32_t st = seed;
    auto next = [&] { st = st * 1664525u + 1013904223u; return st; };
    if (include_12500) out.push_back(uint16_t(12500));
    while (int(out.size()) < n + (include_12500 ? 1 : 0)) {
        const uint16_t b = uint16_t(base_bands + next() % uint32_t(total_bands - base_bands));
        if (b < base_bands || b >= total_bands || (include_12500 && b == 12500)) continue;
        if (std::find(out.begin(), out.end(), b) != out.end()) continue;
        out.push_back(b);
    }
    // Shuffle (unsorted shortlist; 12500 lands at an arbitrary position too).
    for (size_t i = out.size(); i > 1; --i) std::swap(out[i - 1], out[next() % i]);
    return out;
}

void bench(sycl::queue& q, Bufs& b, const uint8_t* w_full, uint32_t type) {
    const int M = 15, total_bands = kVocab / 16;
    b.x.put(normal_x(M, 777).data(), size_t(M) * kK * sizeof(float));
    kq::Mats m{};
    m.type = type;
    m.add(w_full, b.full.p, kVocab);
    kq::Args ga = kq::args(m, kK, M);
    ga.x = reinterpret_cast<const int8_t*>(b.act.p);
    ga.scale = reinterpret_cast<const float*>(ga.x + size_t(M) * kK);
    ga.pad = kq::pad32(M);
    Buffer<uint8_t> flush(q, kFlushBytes);
    const double bytes_full = double(kq::weight_bytes(type, kVocab, kK));

    for (int vb : {32768, 49152, 65536, 202048}) {
        const int base_bands = vb / 16;
        const int n_extra = vb < kVocab ? 128 : 0;
        std::vector<uint16_t> ex = make_extras(base_bands, total_bands, n_extra, false, 9000u + uint32_t(vb));
        kq::Df2HeadTopKArgs fa = b.args(type, w_full, kVocab, M, base_bands, ex);
        auto run_a = [&] {
            kq::launch_quant(q, b.x.p, b.act.p, M, kK);
            kq::submit<kq::SplitKernel<kq::Q5, 1, 1, 4, false, kq::kPastL2>>(q, ga, kVocab);
        };
        auto run_b = [&] { (void)kq::try_df2_head_topk(q, fa); };
        run_a(); q.wait_and_throw();
        run_b(); q.wait_and_throw();
        std::vector<double> ta, tb;
        auto timed = [&](auto fn) {
            q.memset(flush.p, 0x5a ^ ta.size(), kFlushBytes).wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            q.wait_and_throw();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };
        for (int r = 0; r < 5; ++r) {   // cold-DRAM ABBA, 128 MiB flush before every sample
            ta.push_back(timed(run_a)); tb.push_back(timed(run_b));
            tb.push_back(timed(run_b)); ta.push_back(timed(run_a));
        }
        uint32_t cnt[15] = {};
        b.counts.get(cnt, sizeof(cnt));
        bool live_ok = true;
        for (int i = 0; i < M; ++i) live_ok = live_ok && cnt[i] == 16;
        check(live_ok, "bench fused counts == 16 at V_base=" + std::to_string(vb));
        const double amed = median(ta), amin = min_of(ta), bmed = median(tb), bmin = min_of(tb);
        const double agbs = bytes_full / (amed * 1e-6) / 1e9;
        const double bbytes = double(kq::weight_bytes(type, (base_bands + int(ex.size())) * 16, kK));
        const double bgbs = bbytes / (bmed * 1e-6) / 1e9;
        std::printf("BENCH Q5_K M=15 V_base=%d (+extra bands=%zu): SplitFull med/min=%.1f/%.1f us (%.1f GB/s) | fused med/min=%.1f/%.1f us (%.1f GB/s) | speedup=%.3fx (with df2_topk ~98 us: %.3fx)\n",
                    vb, ex.size(), amed, amin, agbs, bmed, bmin, bgbs, amed / bmed, (amed + 98.0) / bmed);
    }
}
}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                      sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        Bufs b(q);
        const size_t small_q5 = kq::weight_bytes(GGML_Q5_K, kSmallVocab, kK), small_q6 = kq::weight_bytes(GGML_Q6_K, kSmallVocab, kK);
        Buffer<uint8_t> w_small(q, std::max(small_q5, small_q6));

        for (uint32_t type : {GGML_Q5_K, GGML_Q6_K}) {
            const size_t wb = kq::weight_bytes(type, kSmallVocab, kK);
            std::vector<uint8_t> wh(wb);
            fill_tiles(type, wh.data(), wb, type == GGML_Q5_K ? 11u : 22u);
            const size_t band_bytes = kq::weight_bytes(type, 16, kK);
            for (int tb : {200, 201, 202, 203})   // identical bands 200..203 -> exact cross-band ties
                std::memcpy(wh.data() + size_t(tb) * band_bytes, wh.data(), band_bytes);
            w_small.put(wh.data(), wb);
            wh.clear(); wh.shrink_to_fit();

            for (int M : {2, 3, 7, 15}) {
                b.run_case(type, w_small.p, kSmallVocab, M, 128, {200, 131, 255, 199}, normal_x(M, 1000u + uint32_t(M)),
                           "small base=128 extras={200,131,255,199} M=" + std::to_string(M) + " type=" + std::to_string(type));
            }
            for (int M : {2, 3, 15}) {
                b.run_case(type, w_small.p, kSmallVocab, M, 0, {200, 7, 131}, normal_x(M, 2000u + uint32_t(M)),
                           "small base=0 num_extra=3 M=" + std::to_string(M));
            }
            b.run_case(type, w_small.p, kSmallVocab, 4, 0, {202, 200, 201, 7}, normal_x(4, 3333),
                       "cross-band tie M=4", true);
            b.run_case(type, w_small.p, kSmallVocab, 15, 128, {200, 131, 255, 199}, edge_x(15, 4444),
                       "NaN/Inf/zero rows");
            if (type == GGML_Q5_K) b.refusal_tests(type, w_small.p);
        }

        const size_t big_q5 = kq::weight_bytes(GGML_Q5_K, kVocab, kK);
        Buffer<uint8_t> w_full(q, big_q5);
        {
            std::vector<uint8_t> wh(big_q5);
            fill_tiles(GGML_Q5_K, wh.data(), big_q5, 555u);
            w_full.put(wh.data(), big_q5);
        }
        const int total_bands = kVocab / 16;
        for (int vb : {32768, 49152, 65536, 202048}) {
            const int base_bands = vb / 16;
            const bool has_extra = base_bands < total_bands;
            const std::vector<uint16_t> ex = has_extra ? make_extras(base_bands, total_bands, 128, true, 1234u + uint32_t(vb))
                                                       : std::vector<uint16_t>{};
            for (int M : {2, 15}) {
                b.run_case(GGML_Q5_K, w_full.p, kVocab, M, base_bands, ex, normal_x(M, 5000u + uint32_t(M) + uint32_t(vb)),
                           "real vocab V_base=" + std::to_string(vb) + " M=" + std::to_string(M));
            }
        }

        bench(q, b, w_full.p, GGML_Q5_K);
        q.wait_and_throw();
        std::printf("GPU_MUSE_2O_HEAD %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2O_HEAD FAIL exception: %s checks=%d failures=%d\n", e.what(), checks, ++failures);
        return 1;
    }
}
