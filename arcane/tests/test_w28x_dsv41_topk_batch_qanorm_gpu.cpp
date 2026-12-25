// Wave-28X (Card 4). topk: select_lightning_topk with TopkDpasBatchScorer against TopkDpasScorer<true>, bit for bit.
// qa: the q_a norm that also writes the INT8 rows of wq_b against rms_norm_f32 + QuantKernel, and the rest of its outputs
// against the kernel without them. Modes: topk | qa | ref (wq_b + RoPE against FP64) | abba_topk | abba_qa.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() { return 0; }
#else
#include "xe2_dsv41_qkv_norm_rope_fuse.hpp"
#include "deepseek41_q6k5k_int8_fast.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
namespace i8 = b70::dsv41_q8p_int8;
namespace k6 = b70::dsv41_q6k5k_int8;
namespace bal = b70::dsv41_unsloth_bal;
using hf = sycl::half;
namespace {
constexpr int QD = 32768, QL = kQLora, KV = kHeadDim, MM = 512, GUARD = 64;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) {
    ++cases;
    if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); }
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(size_t i, uint32_t seed) {   // triangular in (-1, 1)
    const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
}
struct Dev {
    sycl::queue& q;
    std::vector<void*> v;
    template<class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    ~Dev() { q.wait(); for (void* p : v) sycl::free(p, q); }
};
template<class T> void fill(sycl::queue& q, T* p, size_t n, uint32_t seed, float s) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = T(uni(i, seed) * s); });
}
template<class T> std::vector<T> rd(sycl::queue& q, const T* p, size_t n) {
    q.wait();
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T)).wait();
    return h;
}
template<class T> bool same(sycl::queue& q, const T* a, const T* b, size_t n) {
    return !std::memcmp(rd(q, a, n).data(), rd(q, b, n).data(), n * sizeof(T));
}
struct Cold {   // read-only eviction: no write-back is billed to the timed calls
    sycl::queue& q;
    static constexpr size_t N = (96u << 20) / 4;
    uint32_t *ev, *sink;
    Cold(Dev& d) : q(d.q), ev(d.get<uint32_t>(N)), sink(d.get<uint32_t>(16)) { q.memset(ev, 0, N * 4); }
    double time(const std::function<void()>& f) {
        q.parallel_for(sycl::range<1>(4096), [ev = ev, s = sink](sycl::id<1> i) {
            uint32_t a = 0;
            for (size_t j = i[0]; j < N / 16; j += 4096) a += ev[j * 16];
            if (a == 0x12345678u) *s = a;
        }).wait();
        const auto t = std::chrono::steady_clock::now();
        f();
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    }
    static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
    void abba(const char* name, const std::function<void()>& f0, const std::function<void()>& f1, int rounds) {
        std::vector<double> x, y;
        time(f0); time(f1);
        for (int r = 0; r < rounds; ++r) {
            x.push_back(time(f0)); y.push_back(time(f1));
            y.push_back(time(f1)); x.push_back(time(f0));
        }
        printf("%-28s %8.1f -> %8.1f us  %.3fx\n", name, med(x), med(y), med(x) / med(y));
        fflush(stdout);
    }
};

// ---- top-k ----------------------------------------------------------------------------------------------------------
enum Kind { plain, pick, restricted };
const char* kind_name[] = {"plain", "pick", "restricted"};
constexpr int S = detail::kTile + kTopK + kCandTopKBlocks, B = kCandTopKBlocks, NC = 8192, IQ = kIdxHeads * kIdxDim;
struct Topk {
    sycl::queue& q;
    Dev d{q, {}};
    hf* comp = d.get<hf>(size_t(NC + 1) * kCompRowHalfs);
    float *iq = d.get<float>(MM * IQ), *iw = d.get<float>(MM * kIdxHeads);
    int32_t* cand = d.get<int32_t>(MM * B);
    struct Out { float* s; int32_t *id, *top, *cand; } o[2];
    Topk(sycl::queue& queue, bool special) : q(queue) {
        for (auto& x : o) x = {d.get<float>(256 * S + GUARD), d.get<int32_t>(256 * S + GUARD),
                               d.get<int32_t>(MM * kTopK + GUARD), d.get<int32_t>(MM * B + GUARD)};
        fill(q, comp, size_t(NC + 1) * kCompRowHalfs, 1, 1.7f);
        fill(q, iq, MM * IQ, 2, 1.7f);
        fill(q, iw, MM * kIdxHeads, 3, .02f);
        q.parallel_for(sycl::range<1>(MM * B), [c = cand](sycl::id<1> i) { c[i] = int(i % B * 37u % 1024u); });
        q.wait();
        if (!special) return;
        // Ties, a zero head, and non-finite query, weight and key values.
        for (int r = 8; r < 24; ++r) q.memcpy(comp + r * kCompRowHalfs, comp, kCompRowHalfs * 2);
        const float bad[3] = {NAN, INFINITY, -INFINITY};
        const hf hbad[3] = {hf(NAN), hf(INFINITY), hf(-INFINITY)};
        q.memset(iq + 2 * IQ, 0, kIdxDim * 4);
        q.memcpy(iq + 5 * IQ + 200, bad, 12);
        q.memcpy(iw + 19 * kIdxHeads + 3, bad, 12);
        q.memcpy(comp + 40 * kCompRowHalfs + kHeadDim + 7, hbad, 6);
        q.wait();
    }
    void run(int arm, int M, int pos0, int ratio, Kind k, int kb_in, int shift = 0) {
        int kb = 0, ks = 0;
        select_lightning_topk(q, comp + shift, iq, iw, pos0, M, ratio, k == pick, k == restricted ? cand : nullptr,
                              k == restricted ? kb_in : 0, k == pick ? o[arm].cand : nullptr, kb, o[arm].top, ks, o[arm].s,
                              256 * S, o[arm].id, 256 * S, kTopK, kCandBlockSize, B, true, true, 7u, arm == 1);
    }
    // Every output and all scratch, guards included.
    bool parity(int M, int pos0, int ratio, Kind k, int kb_in, int shift = 0) {
        for (int a = 0; a < 2; ++a) {
            q.memset(o[a].s, 0xff, (256 * S + GUARD) * 4);
            q.memset(o[a].id, 0xff, (256 * S + GUARD) * 4);
            q.memset(o[a].top, 0xff, (MM * kTopK + GUARD) * 4);
            q.memset(o[a].cand, 0xff, (MM * B + GUARD) * 4);
            if (a && std::getenv("W28X_BREAK")) q.memset(iq + 9 * IQ + 1, 0, 4);   // negative control
            run(a, M, pos0, ratio, k, kb_in, shift);
        }
        q.wait_and_throw();
        return same(q, o[0].s, o[1].s, 256 * S + GUARD) && same(q, o[0].id, o[1].id, 256 * S + GUARD) &&
               same(q, o[0].top, o[1].top, MM * kTopK + GUARD) && same(q, o[0].cand, o[1].cand, MM * B + GUARD);
    }
};
void topk_gate(sycl::queue& q) {
    for (const bool special : {false, true}) {
        Topk t(q, special);
        for (int M : {95, 96, 97, 130, 255, 256, 257, 300, 352, 512})
            for (int nc : {15, 128, 512, 2048, 2049, 4096, 8192})
                for (int ratio : {1, 2})
                    for (Kind k : {plain, pick}) {
                        if (special && (nc == 128 || nc == 4096 || M == 97 || M == 257)) continue;
                        const int pos0 = std::max(0, nc * ratio + (ratio == 2) - M);   // odd ends too
                        if ((pos0 + M) / ratio > NC) continue;
                        check(t.parity(M, pos0, ratio, k, 0), "topk M=" + std::to_string(M) + " nc=" + std::to_string(nc) +
                              " ratio=" + std::to_string(ratio) + " " + kind_name[k] + (special ? " special" : ""));
                    }
        for (int M : {96, 300}) {
            check(t.parity(M, 4096 - M, 1, restricted, 300), "restricted");
            check(t.parity(M, 0, 1, plain, 0) && t.parity(M, 0, 2, pick, 0), "pos0 = 0");
            check(t.parity(M, 2048 - M, 1, plain, 0, 8), "comp at 16 B: old scorer");
        }
        t.run(1, 512, 4096 - 512, 1, pick, 0);
        const auto a = rd(q, t.o[1].s, 256 * S);
        for (int r = 0; r < 4; ++r) {
            t.run(1, 512, 4096 - 512, 1, pick, 0);
            check(!std::memcmp(a.data(), rd(q, t.o[1].s, 256 * S).data(), a.size() * 4), "repeat");
        }
    }
}
void topk_abba(sycl::queue& q) {
    Topk t(q, false);
    Cold c(t.d);
    for (int M : {96, 128, 192, 256, 300, 512})
        for (int nc : {512, 2048, 4096, 8192})
            for (Kind k : {plain, pick}) {
                if (k == pick && nc != 4096) continue;
                char n[64];
                snprintf(n, sizeof n, "topk %s M=%d n=%d", kind_name[k], M, nc);
                const auto f = [&](int arm) { return [&, arm] { t.run(arm, M, nc - std::min(nc, M), 1, k, 0); }; };
                c.abba(n, f(0), f(1), 7);
            }
}

// ---- q_a norm -------------------------------------------------------------------------------------------------------
constexpr size_t kQ8Bytes = size_t(QD) * QL / 32 * 34, kQ6Tiles = size_t(QD / 16) * (QL / 256);
void fill_q8(sycl::queue& q, uint8_t* W) {
    q.parallel_for(sycl::range<1>(size_t(QD) * QL), [=](sycl::id<1> j) { W[j] = uint8_t(int8_t(sycl::rint(uni(j, 7) * 120.f))); });
    auto* s = reinterpret_cast<hf*>(W + size_t(QD) * QL);
    q.parallel_for(sycl::range<1>(size_t(QD) * QL / 32), [=](sycl::id<1> j) { s[j] = hf((1.5f + uni(j, 8)) * 2e-4f); });
}
// XMX Q6_K tiles of 840 dwords: low nibbles, high bit pairs, int8 scales, FP16 d.
void fill_q6(sycl::queue& q, uint8_t* W) {
    auto* w = reinterpret_cast<uint32_t*>(W);
    q.parallel_for(sycl::range<1>(kQ6Tiles * 840), [=](sycl::id<1> j) {
        const uint32_t o = uint32_t(j % 840), r = mix(uint32_t(j) * 31u ^ 9u);
        if (o < 768) { w[j] = r; return; }
        uint32_t v = 0;
        if (o < 832) {
            for (int b = 0; b < 4; ++b) {
                const int s = 40 + int((r >> (b * 8)) & 63);
                v |= uint32_t(uint8_t(int8_t((r >> (b * 8 + 7)) & 1 ? -s : s))) << (b * 8);
            }
        } else {
            for (int b = 0; b < 2; ++b)
                v |= uint32_t(sycl::bit_cast<uint16_t>(hf((0.5f + float((r >> (b * 10)) & 1023) / 1024.f) * 1e-5f))) << (b * 16);
        }
        w[j] = v;
    });
}
void decode(sycl::queue& q, bool q6, const uint8_t* W, float* out) {   // [32768, 1280]
    q.parallel_for(sycl::range<2>(QD, QL), [=](sycl::id<2> id) {
        const int c = int(id[0]), k = int(id[1]);
        if (!q6) {
            out[size_t(c) * QL + k] = float(int8_t(W[size_t(c) * QL + k])) *
                float(reinterpret_cast<const hf*>(W + size_t(QD) * QL)[size_t(c) * (QL / 32) + k / 32]);
            return;
        }
        const auto* t = reinterpret_cast<const uint32_t*>(W) + (size_t(c / 16) * (QL / 256) + k / 256) * 840;
        const int kk = k % 256, b = kk / 32, H = b >> 2, l = b & 3, i = kk % 32 / 4 * 16 + c % 16, by = kk % 4 * 8;
        const uint32_t code = (((t[H * 256 + (l & 1) * 128 + i] >> ((l >> 1) * 4)) >> by) & 15u) |
                              ((((t[512 + H * 128 + i] >> (l * 2)) >> by) & 3u) << 4);
        const int s = int8_t(uint8_t(t[768 + (2 * H + (l >> 1)) * 16 + c % 16] >> (((l & 1) * 2 + kk % 32 / 16) * 8)));
        const float d = float(sycl::bit_cast<hf>(uint16_t(t[832 + c % 16 / 2] >> (c % 2 * 16))));
        out[size_t(c) * QL + k] = float((int(code) - 32) * s) * d;
    });
}
struct Qa {
    sycl::queue& q;
    Dev d{q, {}};
    float *qa = d.get<float>(MM * QL), *kvr = d.get<float>(MM * KV), *nq = d.get<float>(QL), *nk = d.get<float>(KV);
    int32_t* pos = d.get<int32_t>(MM);
    struct Out { float *qr, *kv, *y; uint8_t* rows; } o[2];
    hf* qh = d.get<hf>(MM * QL);
    float* cs = d.get<float>(MM * 64);
    uint8_t* W[2] = {};
    static constexpr size_t kRows = size_t(MM) * QL + MM * 4 + GUARD * 4;
    Qa(sycl::queue& queue, bool weights) : q(queue) {
        for (auto& x : o) x = {d.get<float>(MM * QL + GUARD), d.get<float>(MM * KV + GUARD),
                               weights ? d.get<float>(size_t(MM) * QD) : nullptr, d.get<uint8_t>(kRows)};
        fill(q, qa, MM * QL, 11, 3.f);
        fill(q, kvr, MM * KV, 12, 3.f);
        q.parallel_for(sycl::range<1>(QL), [n = nq](sycl::id<1> i) { n[i] = 1.f + uni(i, 13) * .5f; });
        q.parallel_for(sycl::range<1>(KV), [n = nk](sycl::id<1> i) { n[i] = 1.f + uni(i, 14) * .5f; });
        q.parallel_for(sycl::range<1>(MM), [p = pos](sycl::id<1> i) { p[i] = int(mix(uint32_t(i)) % 500000u); });
        if (weights) {
            W[0] = d.get<uint8_t>(kQ8Bytes);
            W[1] = d.get<uint8_t>(kQ6Tiles * 3360);
            fill_q8(q, W[0]);
            fill_q6(q, W[1]);
        }
        q.wait();
    }
    // Rows whose normalized values reach zero, tiny, huge, Inf and NaN. The norm keeps rows near 1, so huge and tiny
    // rows come from the weights of set_scale.
    void special(int M) {
        const float bad[4] = {INFINITY, NAN, -INFINITY, 1e30f};
        q.memset(qa + size_t(1) * QL, 0, QL * 4);
        q.memcpy(qa + size_t(3) * QL + 70, bad + 1, 4);
        q.memcpy(qa + size_t(5) * QL + 1279, bad, 4);
        q.memcpy(qa + size_t(M - 1) * QL + 33, bad + 3, 4);
        q.wait();
    }
    i8::Rows rows(int arm, int M) { return i8::rows_at(o[arm].rows, M, QL); }
    void fused(int arm, int M, int pos0, int ratio, const int32_t* p, bool quant, hf* half = nullptr) {
        const auto r = rows(arm, M);
        launch_dsv41_qa_kv_norm_rope(q, qa, nq, o[arm].qr, kvr, nk, o[arm].kv, M, pos0, ratio, 1e-6f, half, nullptr, p,
                                     quant ? r.x : nullptr, quant ? r.scale : nullptr);
    }
    bool parity(int M, int pos0, int ratio, const int32_t* p) {
        for (int a = 0; a < 2; ++a) {
            q.memset(o[a].qr, 0x5a, (MM * QL + GUARD) * 4);
            q.memset(o[a].kv, 0x5a, (MM * KV + GUARD) * 4);
            q.memset(o[a].rows, 0x5a, kRows);
        }
        fused(0, M, pos0, ratio, p, false);
        i8::launch_quant(q, i8::FromRows<float>{o[0].qr}, rows(0, M), M, QL);
        fused(1, M, pos0, ratio, p, true);
        q.wait_and_throw();
        bool ok = same(q, o[0].qr, o[1].qr, MM * QL + GUARD) && same(q, o[0].kv, o[1].kv, MM * KV + GUARD) &&
                  same(q, o[0].rows, o[1].rows, kRows);
        rms_norm_f32(q, qa, nq, o[0].qr, M, QL, 1e-6f);   // and the plain norm
        i8::launch_quant(q, i8::FromRows<float>{o[0].qr}, rows(0, M), M, QL);
        return ok && same(q, o[0].qr, o[1].qr, MM * QL + GUARD) && same(q, o[0].rows, o[1].rows, kRows);
    }
    // The chain of Wave-28V (norm, RoPE table, quantization, GEMM) and the new one.
    void chain(int arm, bool q6, int M, bool half) {
        bool ok = bal::try_launch_rope_cs_table(q, cs, 1000, M, 1);
        if (arm) {
            fused(1, M, 1000, 1, nullptr, true);
            ok &= q6 ? k6::try_wqb_rope_prequant(q, W[1], rows(1, M), o[1].y, cs, M) : i8::try_wqb_rope_prequant(q, W[0], rows(1, M), o[1].y, cs, M);
        } else {
            fused(0, M, 1000, 1, nullptr, false, half ? qh : nullptr);
            ok &= !q6 ? i8::try_wqb_rope(q, W[0], qh, o[0].rows, o[0].y, cs, M)
                 : half ? k6::try_wqb_rope(q, W[1], qh, o[0].rows, o[0].y, cs, M) : k6::try_wqb_rope(q, W[1], o[0].qr, o[0].rows, o[0].y, cs, M);
        }
        if (!ok) throw std::runtime_error("wq_b declined");
    }
};
void qa_gate(sycl::queue& q) {
    Qa t(q, false);
    for (int pass = 0; pass < 4; ++pass) {   // plain, special rows, tiny and huge norm weights
        if (pass >= 2) q.parallel_for(sycl::range<1>(QL), [n = t.nq, s = pass == 2 ? 3e-31f : 3e4f](sycl::id<1> i) { n[i] = (1.f + uni(i, 13) * .5f) * s; }).wait();
        for (int M : {17, 18, 31, 32, 33, 64, 96, 127, 128, 256, 300, 512}) {
            if (pass == 1) t.special(M);
            for (int ratio : {0, 1, 2})
                for (const int32_t* p : {static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(t.pos)})
                    check(t.parity(M, ratio * 777, ratio, p), "qa pass " + std::to_string(pass) + " M=" + std::to_string(M) +
                          " ratio=" + std::to_string(ratio) + (p ? " pos_dev" : ""));
        }
    }
    // Refusals: one pointer without the other, together with FP16 rows or sums, misaligned, overlapping.
    const auto r = t.rows(1, 32);
    const auto valid = [&](const void* x, const void* s, const void* h = nullptr, const void* sx = nullptr) {
        return detail::valid_qkv_norm_rope_io(t.qa, t.nq, t.o[1].qr, t.kvr, t.nk, t.o[1].kv, 32, 0, 1, 1e-6f, h, sx, nullptr, x, s);
    };
    check(valid(r.x, r.scale) && valid(nullptr, nullptr), "accepts");
    check(!valid(r.x, nullptr) && !valid(nullptr, r.scale), "refuses one pointer");
    check(!valid(r.x, r.scale, t.qh) && !valid(r.x, r.scale, nullptr, t.cs), "refuses qr_hf / qr_sx");
    check(!valid(r.x + 16, r.scale) && !valid(r.x, r.scale + 1), "refuses misaligned");
    check(!valid(t.o[1].qr, r.scale) && !valid(r.x, t.qa) && !valid(r.x, r.x) && !valid(r.scale, r.scale), "refuses overlap");
    // 40 rows of INT8 reach into the scales that belong to 32.
    check(!detail::valid_qkv_norm_rope_io(t.qa, t.nq, t.o[1].qr, t.kvr, t.nk, t.o[1].kv, 40, 0, 1, 1e-6f, nullptr, nullptr, nullptr, r.x, r.scale), "refuses overlap by size");
    bool threw = false;
    try {
        launch_dsv41_qa_kv_norm_rope(q, t.qa, t.nq, t.o[1].qr, t.kvr, t.nk, t.o[1].kv, 32, 0, 1, 1e-6f, nullptr, nullptr, nullptr, r.x, nullptr);
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "launcher throws");
}
void qa_ref(sycl::queue& q) {
    Qa t(q, true);
    auto* W = t.d.get<float>(size_t(QD) * QL);
    for (bool q6 : {false, true}) {
        decode(q, q6, t.W[q6], W);
        for (int M : {17, 32, 64, 256}) {
            const int R = std::min(M, 32);   // rows compared: the last ones
            for (int a = 0; a < 2; ++a) t.chain(a, q6, M, !q6 || M > 32);
            auto* err = sycl::malloc_shared<double>(3 * QD / 512 * 512, q);
            const float *x = t.o[1].qr + size_t(M - R) * QL, *cs = t.cs + size_t(M - R) * 64;
            const float *y0 = t.o[0].y + size_t(M - R) * QD, *y1 = t.o[1].y + size_t(M - R) * QD;
            q.wait();
            q.parallel_for(sycl::range<1>(QD), [=](sycl::id<1> id) {
                const int c = int(id[0]), dim = c % 512, p = (dim - 448) / 2, partner = dim >= 448 ? c ^ 1 : c;
                double e0 = 0, e1 = 0, n = 0;
                for (int r = 0; r < R; ++r) {
                    double v = 0, u = 0;
                    for (int k = 0; k < QL; ++k) {
                        v += double(x[size_t(r) * QL + k]) * W[size_t(c) * QL + k];
                        if (partner != c) u += double(x[size_t(r) * QL + k]) * W[size_t(partner) * QL + k];
                    }
                    if (partner != c) {
                        const double co = cs[size_t(r) * 64 + p], si = cs[size_t(r) * 64 + 32 + p];
                        v = dim & 1 ? u * si + v * co : v * co - u * si;
                    }
                    const double d0 = y0[size_t(r) * QD + c] - v, d1 = y1[size_t(r) * QD + c] - v;
                    e0 += d0 * d0; e1 += d1 * d1; n += v * v;
                }
                err[c * 3] = e0; err[c * 3 + 1] = e1; err[c * 3 + 2] = n;
            }).wait();
            double s[3] = {};
            for (int i = 0; i < 3 * QD; ++i) s[i % 3] += err[i];
            sycl::free(err, q);
            printf("%s M=%d relL2 vs FP64: old %.4g%%  new %.4g%%\n", q6 ? "Q6_K  " : "Q8_0_P", M, 100 * std::sqrt(s[0] / s[2]), 100 * std::sqrt(s[1] / s[2]));
            check(s[1] <= s[0] * 1.02 && std::sqrt(s[1] / s[2]) < .03, "ref");
        }
    }
}
void qa_abba(sycl::queue& q) {
    Qa t(q, true);
    Cold c(t.d);
    // The norm and the quantization alone, from the FP16 qr that the old norm writes.
    for (int M : {17, 32, 64, 128, 256, 384, 512})
        c.abba(("norm + quantize M=" + std::to_string(M)).c_str(),
               [&] { t.fused(0, M, 1000, 1, nullptr, false, t.qh); i8::launch_quant(q, i8::FromRows<hf>{t.qh}, t.rows(0, M), M, QL); },
               [&] { t.fused(1, M, 1000, 1, nullptr, true); }, 15);
    for (bool q6 : {false, true})
        for (int M : {17, 24, 32, 33, 48, 64, 96, 128, 160, 192, 224, 256, 384, 512}) {
            char n[64];
            snprintf(n, sizeof n, "%s norm + wq_b M=%d", q6 ? "Q6_K" : "Q8_0_P", M);
            const bool half = !q6 || M > 32;   // what the graph leaves for wq_b today
            c.abba(n, [&] { t.chain(0, q6, M, half); }, [&] { t.chain(1, q6, M, half); }, 9);
        }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "topk";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "topk") topk_gate(q);
    else if (mode == "qa") qa_gate(q);
    else if (mode == "ref") qa_ref(q);
    else if (mode == "abba_topk") { topk_abba(q); return 0; }
    else if (mode == "abba_qa") { qa_abba(q); return 0; }
    else { printf("unknown mode %s\n", mode.c_str()); return 2; }
    printf("%s %s: %d cases, %d failed\n", fails ? "FAILED" : "OK", mode.c_str(), cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
