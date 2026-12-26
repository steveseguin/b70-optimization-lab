// Wave-2O: fused Q5_K / Q6_K head top-16 over base bands + arbitrary shortlist bands
// (try_df2_head_topk / Df2HeadTopKArgs in muse_glimmer_kq_int8.hpp). Decoupled: only that
// header is included (it pulls in xe2_sampler.hpp). Compile with build.sh's flags:
//   -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// Synthetic data only. K = 6656, logits_cap = 15 * 202048 * 4.
// Wave-2U: the same over a permuted base (gather_rows / read_df2_base_tokens) with the lanes of the extra bands it already holds skipped.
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
#include <set>
#include <sstream>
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

int checks = 0, failures = 0, skips = 0;   // no test here is conditional, so skips stays 0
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

// ---- Wave-2U ----
void copy_lane(uint32_t type, const uint8_t* src, uint32_t from, uint8_t* dst, uint32_t to) {   // one row of a tiled matrix
    const size_t words = type == GGML_Q5_K ? kq::Q5::WORDS : kq::Q6::WORDS, nb = kK / 256, dw = type == GGML_Q5_K ? 44 : 52;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* const in = src + (size_t(from / 16) * nb + b) * words * 4;
        uint8_t* const out = dst + (size_t(to / 16) * nb + b) * words * 4;
        for (size_t w = 0; w < dw; ++w) std::memcpy(out + (w * 16 + to % 16) * 4, in + (w * 16 + from % 16) * 4, 4);
        if (type != GGML_Q5_K) std::memcpy(out + dw * 64 + (to % 16) * 2, in + dw * 64 + (from % 16) * 2, 2);
    }
}

struct PermBase {
    kq::Df2BaseTokens t;
    Buffer<uint8_t> w;
    Buffer<uint32_t> ids;
    int bands;
    PermBase(sycl::queue& q, uint32_t type, const uint8_t* full, int vocab, kq::Df2BaseTokens tokens)
        : t(std::move(tokens)), w(q, kq::weight_bytes(type, int(t.ids.size()), kK)), ids(q, t.ids.size()), bands(int(t.ids.size() / 16)) {
        ids.put(t.ids.data(), t.ids.size() * sizeof(uint32_t));
        check(kq::gather_rows(q, type, full, vocab, kK, ids.p, int(t.ids.size()), w.p), "gather_rows accepted");
        q.wait_and_throw();
    }
    std::vector<uint16_t> skips(const std::vector<uint16_t>& extra) const {
        std::vector<uint16_t> m;
        for (uint16_t b : extra) m.push_back(t.band_mask[b]);
        return m;
    }
};

kq::Df2BaseTokens tokens_of(const std::vector<uint32_t>& ranked, int vocab, int rows) {   // through the file format
    std::ostringstream text;
    for (size_t i = 0; i < ranked.size(); ++i) text << ranked[i] << ' ' << (1000000 - i) << '\n';
    std::istringstream in(text.str());
    kq::Df2BaseTokens t;
    if (!kq::read_df2_base_tokens(in, vocab, rows, t)) throw std::logic_error("tokens_of");
    return t;
}

void parser_tests() {
    kq::Df2BaseTokens t;
    std::istringstream a("# ranked\n\n  70 12\r\n5\n70 9\nabc 3\n-4 1\n12x 1\n128 5\n99999999999999999999999 1\n127\t7\n3 oops\n");
    check(kq::read_df2_base_tokens(a, 128, 8, t), "parser accepts");
    check(t.ids == std::vector<uint32_t>{70, 5, 127, 3, 0, 1, 2, 4} && t.from_file == 4, "parser order, dedupe, junk and padding");
    std::vector<uint8_t> in(128, 0);
    std::vector<uint16_t> mask(8, 0);
    for (uint32_t id : t.ids) in[id] = 1, mask[id / 16] = uint16_t(mask[id / 16] | (1u << (id % 16)));
    check(t.in_base == in && t.band_mask == mask, "parser in_base and band_mask");
    const auto before = t.ids;
    std::istringstream b("# nothing\nx\n128\n");
    check(!kq::read_df2_base_tokens(b, 128, 8, t) && t.ids == before, "parser refuses a file without ids, output untouched");
    std::istringstream c("9 1\n8 1\n7 1\n");
    check(kq::read_df2_base_tokens(c, 128, 2, t) && t.ids == std::vector<uint32_t>{9, 8} && t.from_file == 2, "parser stops at rows");
    std::istringstream d("1\n");
    check(!kq::read_df2_base_tokens(d, 128, 129, t), "parser refuses rows > vocab");
}

// Each token of the shortlist once: the base, and the lanes of the extra bands that it does not hold.
void cpu_top16_perm(const std::vector<float>& logits, int M, int vocab, const kq::Df2BaseTokens& base, const std::vector<uint16_t>& extra,
                    std::vector<sm::Cand>& want, std::vector<uint32_t>& counts) {
    std::set<uint32_t> set(base.ids.begin(), base.ids.end());
    for (uint16_t b : extra)
        for (uint32_t c = 0; c < 16; ++c) set.insert(uint32_t(b) * 16 + c);
    const std::vector<uint32_t> tokens(set.begin(), set.end());
    want.resize(size_t(M) * 16);
    std::memset(static_cast<void*>(want.data()), 0x5a, want.size() * sizeof(sm::Cand));
    counts.assign(size_t(M), 0);
    std::vector<uint64_t> keys;
    for (int m = 0; m < M; ++m) {
        keys.clear();
        for (uint32_t t : tokens) {
            const float v = sm::canon_logit(logits[size_t(m) * vocab + t]);
            if (sm::live_logit(v)) keys.push_back(sm::order_key(v, t));
        }
        const size_t take = std::min<size_t>(16, keys.size());
        std::partial_sort(keys.begin(), keys.begin() + take, keys.end());
        counts[size_t(m)] = uint32_t(take);
        for (size_t k = 0; k < take; ++k) want[size_t(m) * 16 + k] = {sm::key_logit(keys[k]), uint32_t(keys[k])};
    }
}
int duplicates(const std::vector<sm::Cand>& c, const std::vector<uint32_t>& counts) {
    int n = 0;
    for (size_t m = 0; m < counts.size(); ++m) {
        std::set<uint32_t> seen;
        for (size_t k = 0; k < std::min<size_t>(16, counts[m]); ++k) n += !seen.insert(c[m * 16 + k].id).second;
    }
    return n;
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

    std::vector<float> full_logits(uint32_t type, const uint8_t* w, int vocab, int M, const std::vector<float>& xv) {
        x.put(xv.data(), size_t(M) * kK * sizeof(float));
        if (type == GGML_Q5_K) split_full<kq::Q5, kq::kPastL2>(q, w, x.p, act.p, full.p, M, vocab);
        else split_full<kq::Q6, 0>(q, w, x.p, act.p, full.p, M, vocab);
        std::vector<float> fl(size_t(M) * vocab);
        full.get(fl.data(), fl.size() * sizeof(float));
        return fl;
    }
    // The launcher reads extra and skip until the queue has drained.
    kq::Df2HeadTopKArgs perm_args(uint32_t type, const uint8_t* w, int vocab, int M, const PermBase& b, const std::vector<uint16_t>& extra,
                                  const std::vector<uint16_t>& skip) {
        kq::Df2HeadTopKArgs a = args(type, w, vocab, M, b.bands, extra);
        a.base_w = b.w.p;
        a.base_tok_ids = b.ids.p;
        a.extra_skip_host = skip.empty() ? nullptr : skip.data();
        return a;
    }
    // Leaves the candidates in c and n.
    bool launch_perm(kq::Df2HeadTopKArgs a, std::vector<sm::Cand>& c, std::vector<uint32_t>& n, const std::string& tag) {
        c.resize(size_t(a.M) * 16);
        n.resize(size_t(a.M));
        q.memset(cand.p, 0x5a, c.size() * sizeof(sm::Cand));
        q.memset(counts.p, 0x5a, n.size() * sizeof(uint32_t));
        const bool ok = kq::try_df2_head_topk(q, a);
        check(ok, tag + " accepted");
        if (!ok) {
            c.clear();
            n.clear();
            return false;
        }
        q.wait_and_throw();
        cand.get(c.data(), c.size() * sizeof(sm::Cand));
        counts.get(n.data(), n.size() * sizeof(uint32_t));
        return true;
    }
    std::vector<sm::Cand> run_perm(uint32_t type, const uint8_t* w, int vocab, int M, const PermBase& b, const std::vector<uint16_t>& extra,
                                   const std::vector<float>& xv, const std::string& tag) {
        const std::vector<float> fl = full_logits(type, w, vocab, M, xv);
        const std::vector<uint16_t> skip = b.skips(extra);
        std::vector<sm::Cand> want, got;
        std::vector<uint32_t> want_n, got_n;
        cpu_top16_perm(fl, M, vocab, b.t, extra, want, want_n);
        for (int l2 = 0; l2 < (type == GGML_Q5_K ? 2 : 1); ++l2) {   // both cache hints of Q5_K
            kq::Df2HeadTopKArgs a = perm_args(type, w, vocab, M, b, extra, skip);
            a.force_past_l2 = l2;
            const std::string name = tag + (l2 ? " past L2" : "");
            if (!launch_perm(a, got, got_n, name)) return {};
            const bool cnt_ok = (got_n == want_n);
            bool ids_ok = cnt_ok;
            for (int r = 0; ids_ok && r < M; ++r) {
                if (got_n[size_t(r)] > 16) { ids_ok = false; break; }
                for (uint32_t j = 0; j < got_n[size_t(r)]; ++j)
                    if (got[size_t(r) * 16 + j].id >= uint32_t(vocab)) { ids_ok = false; break; }
            }
            check(std::memcmp(got.data(), want.data(), got.size() * sizeof(sm::Cand)) == 0, name + " Cand memcmp");
            check(cnt_ok, name + " counts");
            check(ids_ok, name + " ids in range");
            if (ids_ok) check(duplicates(got, got_n) == 0, name + " no token twice");
        }
        return got;
    }

    void perm_small(uint32_t type, const std::vector<uint8_t>& tiles) {
        const std::string t = " type=" + std::to_string(type);
        const int M = 7, rows = 2048;
        const auto xv = normal_x(M, 6001);
        std::vector<uint8_t> wh = tiles;
        Buffer<uint8_t> w(q, wh.size());
        w.put(wh.data(), wh.size());
        // top: the best token of row 0. rare: its neighbour in the band, with the same weights and so the same logits, and not in the base.
        const std::vector<float> fl = full_logits(type, w.p, kSmallVocab, M, xv);
        const uint32_t top = uint32_t(std::max_element(fl.begin(), fl.begin() + kSmallVocab) - fl.begin()), rare = top ^ 1u;
        copy_lane(type, tiles.data(), top, wh.data(), rare);
        w.put(wh.data(), wh.size());

        std::vector<uint32_t> ranked{top};
        for (uint32_t i = 0; i < 16; ++i) ranked.push_back((top / 16 == 5 ? 6 : 5) * 16 + i);   // one band whole
        const uint16_t whole = uint16_t(ranked[1] / 16);
        std::vector<uint32_t> rest(kSmallVocab);
        std::iota(rest.begin(), rest.end(), 0u);
        for (size_t i = rest.size(); i > 1; --i) std::swap(rest[i - 1], rest[mix(uint32_t(i) * 77u) % i]);
        for (uint32_t id : rest)
            if (id != rare) ranked.push_back(id);
        const PermBase b(q, type, w.p, kSmallVocab, tokens_of(ranked, kSmallVocab, rows));

        std::vector<uint8_t> got(b.w.n), want(b.w.n);
        b.w.get(got.data(), got.size());
        parallel(size_t(rows), [&](size_t i) { copy_lane(type, wh.data(), b.t.ids[i], want.data(), uint32_t(i)); });
        check(got == want, "gather_rows bytes" + t);

        // Unsorted, with bands below base_bands (128), the band of top and rare, and one that the base holds whole.
        std::vector<uint16_t> extra{251, uint16_t(top / 16), 3, whole, 130, 17};
        for (size_t i = extra.size(); i-- > 0;)
            if (std::count(extra.begin(), extra.end(), extra[i]) > 1) extra.erase(extra.begin() + std::ptrdiff_t(i));
        check(b.t.band_mask[whole] == 0xFFFFu && (b.t.band_mask[top / 16] >> (top % 16) & 1) && !(b.t.band_mask[rare / 16] >> (rare % 16) & 1), "masks as meant" + t);
        const auto c = run_perm(type, w.p, kSmallVocab, M, b, extra, xv, "perm small" + t);
        check(c[0].id == std::min(top, rare) && c[1].id == std::max(top, rare) && c[0].logit == c[1].logit, "base token and its rare neighbour both lead" + t);

        // The same launch without the masks does repeat tokens: the check above can fail.
        const std::vector<uint16_t> none(extra.size(), 0);
        std::vector<sm::Cand> dc;
        std::vector<uint32_t> dn;
        launch_perm(perm_args(type, w.p, kSmallVocab, M, b, extra, none), dc, dn, "perm without masks" + t);
        check(duplicates(dc, dn) > 0 && dc[0].id == dc[1].id - (top < rare ? 0 : 1), "control: tokens repeat without masks" + t);

        for (int m : {2, 3, 8, 9, 15}) run_perm(type, w.p, kSmallVocab, m, b, extra, normal_x(m, 6100u + uint32_t(m)), "perm small M=" + std::to_string(m) + t);
        run_perm(type, w.p, kSmallVocab, 15, b, extra, edge_x(15, 6200), "perm NaN/Inf/zero rows" + t);   // row 0: ties of all tokens
        run_perm(type, w.p, kSmallVocab, 7, b, {}, normal_x(7, 6300), "perm without extra bands" + t);
        run_perm(type, w.p, kSmallVocab, 7, b, {whole}, normal_x(7, 6301), "perm, only extra band all masked" + t);
        if (type == GGML_Q5_K) perm_refusals(type, w.p, b);
    }

    void perm_refusals(uint32_t type, const uint8_t* w, const PermBase& b) {
        const std::vector<uint16_t> ex{200, 3, 255, 199}, skip = b.skips(ex);   // band 3 < base_bands is fine here
        const kq::Df2HeadTopKArgs base = perm_args(type, w, kSmallVocab, 7, b, ex, skip);
        check(kq::try_df2_head_topk(q, base), "perm refusal baseline accepted");
        q.wait_and_throw();
        auto reject = [&](const char* name, kq::Df2HeadTopKArgs a) { check(!kq::try_df2_head_topk(q, a), std::string("perm refuses ") + name); };
        const uint16_t high[4] = {200, 3, 256, 199}, dup[4] = {200, 3, 200, 199};   // 256 == kSmallVocab / 16
        { auto a = base; a.extra_bands_host = high; reject("band >= vocab/16", a); }
        { auto a = base; a.extra_bands_host = dup; reject("band twice", a); }
        { auto a = base; a.extra_skip_host = nullptr; reject("no masks", a); }
        { auto a = base; a.base_tok_ids = nullptr; reject("no token ids", a); }
        { auto a = base; a.base_w = nullptr; reject("no base weights", a); }
        { auto a = base; a.base_w = b.w.p + 32; reject("misaligned base weights", a); }
        { auto a = base; a.base_tok_ids = b.ids.p + 1; reject("misaligned token ids", a); }
        { auto a = base; a.base_bands = 0; reject("no base bands", a); }
        { auto a = base; a.base_tok_ids = a.counts_out; reject("token ids overlap counts_out", a); }
        { auto a = base; a.base_w = reinterpret_cast<const uint8_t*>(a.logits_buf); reject("base weights overlap logits_buf", a); }
        { auto a = base; a.num_extra = 513; reject("num_extra>512", a); }
        const size_t part = kq::df2_head_topk_partials_bytes(base.base_bands + base.num_extra, base.M);
        { auto a = base; a.logits_cap = part + 2 * kq::kDf2HeadTopKExtraBytes - 64; reject("a tail without room for the masks", a); }
        { auto a = base; a.logits_cap = part + 2 * kq::kDf2HeadTopKExtraBytes; check(kq::try_df2_head_topk(q, a), "perm accepts the smallest logits_cap"); }
        q.wait_and_throw();
        { auto a = base; a.base_w = nullptr; a.base_tok_ids = nullptr; const std::vector<uint16_t> ex2{200, 131, 255, 199}; a.extra_bands_host = ex2.data(); reject("masks without a permuted base", a); }
        check(!kq::gather_rows(q, type, w, kSmallVocab, kK, b.ids.p, 24, b.w.p), "gather_rows refuses 24 rows");
        check(!kq::gather_rows(q, b70::GGML_Q8_0, w, kSmallVocab, kK, b.ids.p, 32, b.w.p), "gather_rows refuses Q8_0");
        check(!kq::gather_rows(q, type, w, kSmallVocab, kK, b.ids.p, 32, const_cast<uint8_t*>(w)), "gather_rows refuses overlap");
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
// 30720 rows like a real ranking: many ids above 100000, and about half of the low ones missing.
kq::Df2BaseTokens vocab_tokens(int rows) {
    std::vector<uint32_t> ranked;
    for (uint32_t i = 0; int(ranked.size()) < rows * 2; ++i) {
        const uint32_t v = mix(i * 2654435761u + 9u), k = i % 2;
        ranked.push_back(k ? v % 30720u : 100000u + v % (kVocab - 100000u));
    }
    return tokens_of(ranked, kVocab, rows);
}
// Bands of tokens outside the base, as record_df2_token() collects them: those of `first`, then half low ones and half anywhere.
std::vector<uint16_t> context_bands(const kq::Df2BaseTokens& t, int n, const std::vector<uint32_t>& first) {
    std::vector<uint16_t> out;
    std::vector<uint8_t> seen(kVocab / 16, 0);
    const auto add = [&](uint32_t tok) {
        if (t.in_base[tok] || seen[tok / 16] || int(out.size()) >= n) return;
        seen[tok / 16] = 1;
        out.push_back(uint16_t(tok / 16));
    };
    for (uint32_t tok : first) add(tok);
    for (uint32_t i = 0; int(out.size()) < n; ++i) add(mix(i * 31u + 5u) % (i % 2 ? 30720u : uint32_t(kVocab)));
    return out;
}

void perm_vocab(Bufs& b, const uint8_t* w, uint32_t type, const PermBase& base) {
    const std::string t = " type=" + std::to_string(type);
    const auto high = std::count_if(base.t.ids.begin(), base.t.ids.end(), [](uint32_t id) { return id > 100000; });
    const auto low_out = std::count(base.t.in_base.begin(), base.t.in_base.begin() + 30720, uint8_t(0));
    check(high > 10000 && low_out > 10000, "base has high ids and misses low ones" + t);
    int from_high = 0, from_low = 0;
    for (int M : {2, 7, 15}) {
        const auto xv = normal_x(M, 8000u + uint32_t(M) + type);
        const std::vector<float> fl = b.full_logits(type, w, kVocab, M, xv);
        std::vector<sm::Cand> best;
        std::vector<uint32_t> n, first;
        cpu_top16_perm(fl, M, kVocab, base.t, {}, best, n);
        // The bands of the best base tokens of every row, wherever one of their neighbours is missing from the base.
        for (const sm::Cand& c : best)
            for (uint32_t i = 0; i < 16; ++i) first.push_back(c.id / 16 * 16 + i);
        const auto got = b.run_perm(type, w, kVocab, M, base, context_bands(base.t, M == 7 ? 512 : 128, first), xv, "perm vocab M=" + std::to_string(M) + t);
        for (const sm::Cand& c : got) {
            if (c.id >= uint32_t(kVocab)) continue;
            from_high += base.t.in_base[c.id] && c.id > 100000;
            from_low += !base.t.in_base[c.id] && c.id < 30720;
        }
    }
    check(from_high > 0 && from_low > 0, "candidates from high base ids and from rare low ids" + t);
}

void bench_perm(sycl::queue& q, Bufs& b, const uint8_t* w, uint32_t type, const PermBase& base) {
    const int M = 15;
    b.x.put(normal_x(M, 778).data(), size_t(M) * kK * sizeof(float));
    kq::Mats m{};
    m.type = type;
    m.add(w, b.full.p, kVocab);
    kq::Args ga = kq::args(m, kK, M);
    ga.x = reinterpret_cast<const int8_t*>(b.act.p);
    ga.scale = reinterpret_cast<const float*>(ga.x + size_t(M) * kK);
    ga.pad = kq::pad32(M);
    Buffer<uint8_t> flush(q, kFlushBytes);
    const auto full = [&] {
        kq::launch_quant(q, b.x.p, b.act.p, M, kK);
        if (type == GGML_Q5_K) kq::submit<kq::SplitKernel<kq::Q5, 1, 1, 4, false, kq::kPastL2>>(q, ga, kVocab);
        else kq::submit<kq::SplitKernel<kq::Q6, 1, 1, 4, false, 0>>(q, ga, kVocab);
    };
    const std::vector<uint16_t> ex = context_bands(base.t, 128, {}), skip = base.skips(ex);
    const std::vector<uint16_t> front = make_extras(base.bands, kVocab / 16, 128, false, 9100u);
    const auto fused = [&](bool permuted, int l2, bool extras = true) {
        kq::Df2HeadTopKArgs a = permuted ? b.perm_args(type, w, kVocab, M, base, ex, skip) : b.args(type, w, kVocab, M, base.bands, front);
        a.force_past_l2 = l2;
        if (!extras) a.num_extra = 0, a.extra_bands_host = nullptr, a.extra_skip_host = nullptr;
        return [&q, a] { if (!kq::try_df2_head_topk(q, a)) throw std::runtime_error("bench launch refused"); };
    };
    // Cold DRAM: 128 MiB written before every sample.
    const auto abba = [&](const char* what, auto a, auto c) {
        std::vector<double> ta, tc;
        const auto timed = [&](auto& fn) {
            q.memset(flush.p, int(ta.size() & 0xff), kFlushBytes).wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };
        (void)timed(a), (void)timed(c);
        for (int r = 0; r < 20; ++r) {
            ta.push_back(timed(a)), tc.push_back(timed(c));
            tc.push_back(timed(c)), ta.push_back(timed(a));
        }
        std::printf("BENCH %s M=15 %s: med/min A=%.1f/%.1f us B=%.1f/%.1f us | A/B=%.3fx, A-B=%.1f us\n", type == GGML_Q5_K ? "Q5_K" : "Q6_K", what,
                    median(ta), min_of(ta), median(tc), min_of(tc), median(ta) / median(tc), median(ta) - median(tc));
    };
    abba("full head 202048 (A) vs permuted 30720+128 bands (B)", full, fused(true, -1));
    abba("contiguous 30720+128 bands (A) vs permuted 30720+128 bands (B)", fused(false, -1), fused(true, -1));
    abba("full head 202048 (A) vs permuted 30720 alone (B)", full, fused(true, -1, false));
    abba("contiguous 30720 alone (A) vs permuted 30720 alone (B)", fused(false, -1, false), fused(true, -1, false));
    if (type == GGML_Q5_K) abba("permuted 30720+128 bands, L2 cached (A) vs past L2 (B)", fused(true, 0), fused(true, 1));
}
}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                      sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        Bufs b(q);
        const size_t small_q5 = kq::weight_bytes(GGML_Q5_K, kSmallVocab, kK), small_q6 = kq::weight_bytes(GGML_Q6_K, kSmallVocab, kK);
        Buffer<uint8_t> w_small(q, std::max(small_q5, small_q6));
        parser_tests();

        for (uint32_t type : {GGML_Q5_K, GGML_Q6_K}) {
            const size_t wb = kq::weight_bytes(type, kSmallVocab, kK);
            std::vector<uint8_t> wh(wb);
            fill_tiles(type, wh.data(), wb, type == GGML_Q5_K ? 11u : 22u);
            const size_t band_bytes = kq::weight_bytes(type, 16, kK);
            for (int tb : {200, 201, 202, 203})   // identical bands 200..203 -> exact cross-band ties
                std::memcpy(wh.data() + size_t(tb) * band_bytes, wh.data(), band_bytes);
            w_small.put(wh.data(), wb);
            b.perm_small(type, wh);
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
        {
            const PermBase base(q, GGML_Q5_K, w_full.p, kVocab, vocab_tokens(30720));
            perm_vocab(b, w_full.p, GGML_Q5_K, base);
            bench_perm(q, b, w_full.p, GGML_Q5_K, base);
        }
        {
            const size_t bytes = kq::weight_bytes(GGML_Q6_K, kVocab, kK);
            Buffer<uint8_t> w6(q, bytes);
            {
                std::vector<uint8_t> wh(bytes);
                fill_tiles(GGML_Q6_K, wh.data(), bytes, 666u);
                w6.put(wh.data(), bytes);
            }
            const PermBase base(q, GGML_Q6_K, w6.p, kVocab, vocab_tokens(30720));
            perm_vocab(b, w6.p, GGML_Q6_K, base);
            bench_perm(q, b, w6.p, GGML_Q6_K, base);
        }
        q.wait_and_throw();
        std::printf("GPU_MUSE_2O_HEAD %s checks=%d failures=%d SKIPS=%d\n", failures ? "FAIL" : "PASS", checks, failures, skips);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2O_HEAD FAIL exception: %s checks=%d failures=%d\n", e.what(), checks, ++failures);
        return 1;
    }
}
