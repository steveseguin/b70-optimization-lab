// Wave-2AV Track B2: the drafter's shadow head on Q5_K, IQ4_XS and uniform Q4_K heads, 16 to 64 candidates per row (muse_glimmer_shadow_head.hpp).
//   host    sizes and refusals
//   build   both shadows of the three formats against a scalar reference, bit for bit, with guard bytes
//   head    N = 32768, M = 2, 8, 9, 15, 16, out_k = 16, 17, 31, 48, 63, 64: order, distinct ids, counts, guards, scores against the CPU, recall against FP32. Q5_K: also
//           the bits of the full launch on the chosen bands, and of try_df2_head_topk() at 16. Then N = 1024 of 8 bands repeated 8 times: ties that
//           17, 31 and 63 cut in two, and one band per row, so 16 candidates where more were asked for
//   bench   N = 202048: recall, then full head against shadow in the order A B B A, cold (128 MiB read through L2) and warm
// Options: --only SECTION, --rounds N (1 .. 99), --q5 FILE, --iq4 FILE, --q4 FILE: GGUF files whose output.weight takes the place of random weights in bench.
// Each option at most once. Exit code: 0 passed, 1 failed, 2 bad command line. Flags of build.sh.
#define B70_MUSE_KQ_NO_EXACT 1
#define B70_MUSE_KQ_DF2_ONLY 1
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"
// The launchers of these headers would bring hundreds of kernels. Nothing here calls them, so they submit a memset of nothing instead.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static char dummy_byte = 0;
#define parallel_for(...) memset(&dummy_byte, 0, 0)
#include "../src/models/muse_glimmer_int8_fast.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_sampler.hpp"
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#undef parallel_for
#pragma clang diagnostic pop
#include "../src/models/muse_glimmer_shadow_head.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
namespace sh = b70::muse::shadow;
namespace i8 = b70::muse::i8fast;
namespace iq = b70::muse::iqfast;
namespace sm = b70::sampler;
using namespace b70;
using kq::Shadow, kq::ShadowSrc;
using VTile = q4k_muse_vnni::PackedUniformQ4KTile16x256;

namespace {
constexpr int kK = 6656, kVocab = 202048;
constexpr size_t kLogitsCap = size_t(15) * kVocab * 4, kGuard = 4096;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr int kWidths[] = {16, 17, 31, 48, 63, 64}, kNumWidths = 6;
constexpr uint32_t kPoison32 = 0x7e7e7e7eu;
constexpr ShadowSrc kSrcs[] = {ShadowSrc::q5k_kq, ShadowSrc::iq4xs_perm, ShadowSrc::q4k_vnni};
int checks = 0, failures = 0;
double worst[3] = {};                  // |score - FP64| / (|w| |x|), by format
const uint8_t* host_tiles = nullptr;   // of the head on the device now
constexpr size_t align_down(size_t n, size_t a) { return n / a * a; }
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 40) std::printf("FAIL %s\n", what.c_str());
    return ok;
}
// Tiles on the host. VTile is alignas(64), and a plain vector of bytes lies on 16.
template <class T>
struct Lines64 {
    using value_type = T;
    Lines64() = default;
    template <class U> Lines64(const Lines64<U>&) noexcept {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
    void deallocate(T* p, size_t) noexcept { ::operator delete(p, std::align_val_t(64)); }
    template <class U> bool operator==(const Lines64<U>&) const noexcept { return true; }
};
using Tiles = std::vector<uint8_t, Lines64<uint8_t>>;
static_assert(alignof(VTile) == 64 && sizeof(VTile) == kq::shadow_weight_bytes(ShadowSrc::q4k_vnni, 16, 256));
const char* name(Shadow m) { return m == Shadow::q2 ? "q2" : "q1"; }

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i); });
    for (auto& t : ts) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float normal(uint32_t v) {
    const auto u = [](uint32_t s) { return (float(mix(s) >> 9) + 0.5f) * 0x1p-23f; };
    return std::sqrt(-2.0f * std::log(u(v * 2u + 1u))) * std::cos(6.2831853f * u(v * 2u + 0x40000000u));
}
struct Buf {   // with guard bytes behind it
    sycl::queue& q;
    uint8_t* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<uint8_t>(256, n_ + kGuard, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
        q.memset(p + n, 0x7e, kGuard);
    }
    Buf(const Buf&) = delete;
    ~Buf() { try { q.wait(); } catch (...) {} sycl::free(p, q); }
    template <class T> T* as() const { return reinterpret_cast<T*>(p); }
    template <class T>
    std::vector<T> get(size_t count, size_t at = 0) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p + at, count * sizeof(T)).wait_and_throw();
        return v;
    }
    void put(const void* s, size_t bytes) {
        for (size_t at = 0; at < bytes; at += size_t(64) << 20)
            q.memcpy(p + at, static_cast<const uint8_t*>(s) + at, std::min(bytes - at, size_t(64) << 20)).wait_and_throw();
    }
    bool clean(size_t at) const {   // 0x7e in the 4096 bytes from there
        const auto g = get<uint8_t>(kGuard, at);
        return std::all_of(g.begin(), g.end(), [](uint8_t v) { return v == 0x7e; });
    }
    bool clean() const { return clean(n); }
    void poison_from(size_t at) const { q.memset(p + at, 0x7e, n + kGuard - at); }
    bool clean_from(size_t at) const {   // 0x7e in all bytes from there, guard included
        const auto g = get<uint8_t>(n + kGuard - at, at);
        return std::all_of(g.begin(), g.end(), [](uint8_t v) { return v == 0x7e; });
    }
};
float f16(uint32_t v) { return float(sycl::bit_cast<sycl::half>(uint16_t(v))); }
uint32_t to16(float v) { return sycl::bit_cast<uint16_t>(sycl::half(v)); }

// The tiles of a head, from random weights or from the rows of a GGUF file.
Tiles make_tiles(ShadowSrc src, int N, int K, uint32_t seed) {
    Tiles out(kq::shadow_weight_bytes(src, N, K));
    const size_t nt = size_t(N / 16) * size_t(K / 256), tile = out.size() / nt, nb = size_t(K / 256);
    uint8_t* const p = out.data();
    parallel(nt, [=](size_t t) {
        auto* const w = reinterpret_cast<uint32_t*>(p + t * tile);
        for (size_t i = 0; i < tile / 4; ++i) w[i] = mix(seed * 0x9e3779b9u + uint32_t(t * (tile / 4) + i));
        for (size_t r = 0; r < 16; ++r) {
            const size_t row = t / nb * 16 + r;
            const uint32_t s = mix(seed ^ uint32_t(t * 16 + r));
            const float jitter = 1.0f + float(s & 255u) / 256.0f;
            const bool zero = row == 3 || row == 21;
            if (src == ShadowSrc::q5k_kq) {
                w[r] = zero ? 0u : to16(0.00002f * jitter) | to16(0.0003f * (1.0f + float(s >> 8 & 255u) / 256.0f)) << 16;
            } else if (src == ShadowSrc::iq4xs_perm) {   // scales of both signs
                reinterpret_cast<uint16_t*>(w + sh::kIq4D)[r] = uint16_t(zero ? 0u : to16(0.000002f * jitter * (s & 256u ? -1.0f : 1.0f)));
            } else {
                auto* const v = reinterpret_cast<VTile*>(w);
                v->d[r] = zero ? 0.0f : 0.001f * jitter, v->neg_min[r] = zero ? 0.0f : -v->d[r] * (6.0f + float(s >> 8 & 255u) / 85.0f);
            }
        }
    });
    return out;
}
Tiles load_tiles(ShadowSrc src, const std::string& path) {
    const GGUFFile file(path);
    const TensorInfo* const t = file.find("output.weight");
    const uint32_t type = src == ShadowSrc::q5k_kq ? uint32_t(GGML_Q5_K) : src == ShadowSrc::iq4xs_perm ? uint32_t(GGML_IQ4_XS) : uint32_t(GGML_Q4_K);
    if (!t || t->type != type || t->ne[0] != kK || t->ne[1] != kVocab) throw std::runtime_error(path + ": no such output.weight of 202048 x 6656");
    Tiles out(kq::shadow_weight_bytes(src, kVocab, kK));
    const auto* const raw = static_cast<const uint8_t*>(t->host_ptr);
    uint8_t* const p = out.data();
    const size_t nb = kK / 256, bb = ggml_block_bytes(type), tile = out.size() / (size_t(kVocab / 16) * nb);
    std::atomic<int> bad{0};
    auto* const bad_p = &bad;
    parallel(size_t(kVocab / 16), [=](size_t band) {
        const uint8_t* const in = raw + band * 16 * nb * bb;
        uint8_t* const to = p + band * nb * tile;
        if (src == ShadowSrc::iq4xs_perm) {
            std::memcpy(to, in, nb * tile);
            if (!iq::permute_matrix_cpu(GGML_IQ4_XS, to, 16, kK)) ++*bad_p;
            return;
        }
        for (size_t b = 0; b < nb; ++b)
            for (size_t r = 0; r < 16; ++r) {
                const uint8_t* const blk = in + (r * nb + b) * bb;
                if (src == ShadowSrc::q5k_kq) {
                    for (size_t w = 0; w < bb / 4; ++w) std::memcpy(to + b * tile + (w * 16 + r) * 4, blk + w * 4, 4);
                } else {   // as target_q4k_pack(): one scale code and one minimum code per block
                    auto* const v = reinterpret_cast<VTile*>(to + b * tile);
                    uint32_t h[4];
                    std::memcpy(h, blk, 16);
                    const uint32_t sc = h[1] & 63u, m = h[2] & 63u;
                    const auto six = [&](const uint8_t* c, int j, bool mins) {   // the 16 codes of ggml's 12 bytes
                        if (j < 4) return uint32_t(c[(mins ? 4 : 0) + j] & 63u);
                        return mins ? uint32_t(c[8 + j - 4] >> 4 | (c[4 + j - 4] >> 6) << 4) : uint32_t((c[8 + j - 4] & 15u) | (c[j - 4] >> 6) << 4);
                    };
                    for (int j = 0; j < 8; ++j) if (six(blk + 4, j, false) != sc || six(blk + 4, j, true) != m) ++*bad_p;
                    v->d[r] = f16(h[0]) * float(sc), v->neg_min[r] = -f16(h[0] >> 16) * float(m);
                    std::memcpy(v->q[r], blk + 16, 128);
                }
            }
    });
    if (bad) throw std::runtime_error(path + ": a block that the graph would not pack");
    return out;
}
// Row n in FP32, straight from the formats.
void row_of(ShadowSrc src, const uint8_t* tiles, int K, int n, float* out) {
    const size_t nb = size_t(K / 256), tile = kq::shadow_weight_bytes(src, 16, 256);
    const int r = n % 16;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* const t = tiles + (size_t(n / 16) * nb + b) * tile;
        const auto* const w = reinterpret_cast<const uint32_t*>(t);
        const auto byte = [&](int first, int at) { return (w[(first + at / 4) * 16 + r] >> (at % 4 * 8)) & 255u; };
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 32; ++i) {
                float& v = out[b * 256 + size_t(j * 32 + i)];
                if (src == ShadowSrc::q5k_kq) {
                    const uint32_t s = j < 4 ? byte(1, j) & 63u : (byte(1, j + 4) & 15u) | (byte(1, j - 4) >> 6) << 4;
                    const uint32_t m = j < 4 ? byte(1, j + 4) & 63u : (byte(1, j + 4) >> 4) | (byte(1, j) >> 6) << 4;
                    const uint32_t q = ((byte(12 + j / 2 * 8, i) >> (j % 2 * 4)) & 15u) | ((byte(4, i) >> j) & 1u) << 4;
                    v = std::fma(float(q), f16(w[r]) * float(s), -(f16(w[r] >> 16) * float(m)));
                } else if (src == ShadowSrc::iq4xs_perm) {
                    const auto* const hw = reinterpret_cast<const uint16_t*>(w + sh::kIq4D);
                    const int ls = int((byte(32, j / 2) >> (j % 2 * 4)) & 15u) | int((hw[16 + r] >> (2 * j)) & 3u) << 4;
                    const uint32_t q = (byte(j * 4, i % 16) >> (i / 16 * 4)) & 15u;
                    v = f16(hw[r]) * float(ls - 32) * float(iquant_detail::kvalues_iq4nl[q]);
                } else {
                    const auto* const p = reinterpret_cast<const VTile*>(t);
                    const uint32_t q = (reinterpret_cast<const uint8_t*>(p->q[r])[j / 2 * 32 + i] >> (j % 2 * 4)) & 15u;
                    v = std::fma(float(q), p->d[r], p->neg_min[r]);
                }
            }
    }
}
// All logits in FP32, x: [M, K].
std::vector<float> cpu_logits(ShadowSrc src, const uint8_t* tiles, int N, int K, const float* x, int M) {
    std::vector<float> y(size_t(M) * size_t(N));
    float* const out = y.data();
    parallel(size_t(N / 16), [=](size_t band) {
        std::vector<float> w(static_cast<size_t>(K));
        for (int n = int(band) * 16; n < int(band) * 16 + 16; ++n) {
            row_of(src, tiles, K, n, w.data());
            for (int m = 0; m < M; ++m) {
                float acc[16] = {};
                const float* const xm = x + size_t(m) * K;
                for (int k = 0; k < K; k += 16) for (int l = 0; l < 16; ++l) acc[l] += w[size_t(k + l)] * xm[k + l];
                float s = 0.0f;
                for (float v : acc) s += v;
                out[size_t(m) * N + n] = s;
            }
        }
    });
    return y;
}

// The shadow by the text of its format.
void reference(ShadowSrc src, Shadow mode, const uint8_t* tiles, int N, int K, std::vector<uint32_t>& raw, std::vector<uint32_t>& hdr) {
    const size_t nb = size_t(K / 256), bands = size_t(N / 16), RAW = kq::shadow_raw_dwords(mode), HDR = kq::shadow_hdr_dwords(mode);
    raw.assign(nb * bands * RAW, 0), hdr.assign(nb * bands * HDR, 0);
    std::vector<float> w(static_cast<size_t>(K));
    for (int n = 0; n < N; ++n) {
        row_of(src, tiles, K, n, w.data());
        const size_t r = size_t(n % 16);
        for (size_t b = 0; b < nb; ++b) {
            const size_t tile = b * bands + size_t(n / 16);
            const float* const v = &w[b * 256];
            const int len = mode == Shadow::q2 ? 128 : 256;
            for (int at = 0; at < 256; at += len) {
                float s = 0.0f;
                if (mode == Shadow::q2) {
                    for (int k = at; k < at + len; ++k) s = std::fma(v[k], v[k], s);
                    s = std::sqrt(s * (1.0f / 128.0f)) * 0.4528f;
                    for (int round = 0; round < 2; ++round) {
                        float num = 0.0f, den = 0.0f;
                        for (int k = at; k < at + len; ++k) {
                            const float a = std::fabs(v[k]), q = a > s * 2.0f ? 3.0f : 1.0f;
                            num = std::fma(a, q, num), den += q * q;
                        }
                        s = num / den;
                    }
                } else {
                    for (int k = at; k < at + len; ++k) s += std::fabs(v[k]);
                    s *= 1.0f / 256.0f;
                }
                const uint32_t bits = to16(s);
                const float cut = f16(bits) * 2.0f;
                if (mode == Shadow::q2) hdr[tile * HDR + r] |= bits << (at / 128 * 16);
                else hdr[tile * HDR + r / 2] |= bits << (r % 2 * 16);
                for (int k = at; k < at + len; ++k) {
                    const int block = k / 32, k4 = k % 32 / 4;
                    if (mode == Shadow::q2) {
                        const uint32_t q = v[k] < -cut ? 0u : v[k] < 0.0f ? 1u : v[k] < cut ? 2u : 3u;
                        raw[tile * RAW + size_t(block * 32 + k4 / 4 * 16) + r] |= (block % 2 ? 3u - q : q) << (k % 4 * 8 + k4 % 4 * 2);
                    } else {
                        const uint32_t q = v[k] >= 0.0f ? 1u : 0u;
                        raw[tile * RAW + size_t(block * 16) + r] |= (block % 2 ? 1u - q : q) << (k % 4 * 8 + k4);
                    }
                }
            }
        }
    }
}

struct Rig {
    sycl::queue& q;
    Buf act, logits, x, cand, counts;
    iq::MuseIquantLuts luts;
    explicit Rig(sycl::queue& q_) : q(q_), act(q_, i8::prefill_packed_bytes(kK)), logits(q_, kLogitsCap), x(q_, 16 * size_t(kK) * 4), cand(q_, 16 * 64 * 8), counts(q_, 64) {
        if (!iq::init_luts(q, luts)) throw std::runtime_error("no tables for IQ4_XS");
    }
    ~Rig() { iq::free_luts(q, luts); }
    kq::Df2ShadowArgs args(ShadowSrc src, Shadow mode, const uint8_t* w, const uint8_t* shadow, int N, int K, int M, int out_k) {
        kq::Df2ShadowArgs a;
        a.src = src, a.mode = mode, a.shadow = shadow, a.w = w, a.x = x.as<float>(), a.act_scratch = act.p, a.act_cap = act.n;
        a.logits_buf = logits.as<float>(), a.logits_cap = logits.n, a.cand_out = cand.as<sm::Cand>(), a.counts_out = counts.as<uint32_t>();
        a.vocab = N, a.K = K, a.M = M, a.out_k = out_k, a.keep = mode == Shadow::q2 ? 32 : 64;
        return a;
    }
    // The head as the graph launches it without a shadow, for 9 to 16 rows, in Balanced. No top-k. Its scratch is act, or `own`.
    void full(ShadowSrc src, const uint8_t* w, float* y, int N, int K, int M, uint8_t* own = nullptr) {
        const float* const X = x.as<float>();
        uint8_t* const to = own ? own : act.p;
        if (src == ShadowSrc::q5k_kq) {
            kq::launch_quant(q, X, to, M, K);
            kq::Mats m{};
            m.type = GGML_Q5_K;
            m.add(w, y, N);
            kq::Args a = kq::args(m, K, M);
            a.x = reinterpret_cast<const int8_t*>(to), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
            kq::submit<kq::SplitKernel<kq::Q5, 1, 1, 4, false, kq::kPastL2>>(q, a, N);
        } else if (src == ShadowSrc::iq4xs_perm) {
            using Kr = iq::dev::DpasKernel<GGML_IQ4_XS, 16, 1>;
            const iq::dev::Geometry a{reinterpret_cast<const uint32_t*>(w), luts.grid(GGML_IQ4_XS), X, y, M, N, K};
            q.parallel_for(sycl::nd_range<2>({(size_t(N / 16) + Kr::BANDS - 1) / Kr::BANDS, size_t(Kr::WG)}, {1, size_t(Kr::WG)}), Kr{a});
        } else {
            const int mt = i8::pad_rows(M) / 8;
            q.parallel_for(sycl::nd_range<2>({size_t(K / 256), size_t(mt)}, {1, 1}), i8::QuantKernel<i8::Mode::p32>{{}, X, to, M, K, mt});
            i8::Args a{};
            a.w0 = a.w1 = a.w2 = a.w3 = w, a.y0 = a.y1 = a.y2 = a.y3 = y, a.n0 = N, a.e1 = a.e2 = a.e3 = N / 16, a.rec = to, a.K = K, a.M = M, a.mtiles = mt;
            q.parallel_for(sycl::nd_range<1>(size_t(N / 16), 1), i8::SplitKernel<i8::Mode::p32, 2, 1, false>{{}, a});
        }
    }
    // The bytes of the scratch that full() writes.
    static constexpr size_t full_scratch(ShadowSrc src, int K, int M) {
        return src == ShadowSrc::q5k_kq ? kq::scratch_bytes(M, K) : src == ShadowSrc::iq4xs_perm ? 0 : i8::scratch_bytes(M, K, i8::Mode::p32);
    }
};

// x whose best tokens are `spikes` rows of the head with falling weights, in noise.
std::vector<float> spiky_x(ShadowSrc src, const uint8_t* tiles, int N, int K, int M, int spikes, float alpha, uint32_t seed) {
    std::vector<float> x(size_t(M) * size_t(K));
    float* const out = x.data();
    parallel(size_t(M), [=](size_t m) {
        std::vector<float> w(static_cast<size_t>(K));
        float* const xm = out + m * size_t(K);
        for (int s = 0; s < spikes; ++s) {
            row_of(src, tiles, K, 64 + int(mix(seed + uint32_t(m * 1000 + size_t(s))) % uint32_t(N - 64)), w.data());
            double ww = 0;
            for (float v : w) ww += double(v) * v;
            const float c = (1.0f - 0.7f * float(s) / float(spikes)) / float(std::sqrt(ww / K) + 1e-30);
            for (int k = 0; k < K; ++k) xm[k] += c * w[size_t(k)];
        }
        for (int k = 0; k < K; ++k) xm[k] += alpha * normal(mix(seed + 77u + uint32_t(m)) + uint32_t(k));
    });
    return x;
}
std::vector<uint64_t> best(const float* row, int N, size_t want, const std::vector<uint16_t>* only = nullptr) {
    std::vector<uint64_t> keys;
    const auto band = [&](int b) {
        for (int n = b * 16; n < b * 16 + 16; ++n)
            if (const float v = sm::canon_logit(row[n]); sm::live_logit(v)) keys.push_back(sm::order_key(v, uint32_t(n)));
    };
    if (only) for (uint16_t b : *only) band(b);
    else for (int b = 0; b < N / 16; ++b) band(b);
    const size_t take = std::min(want, keys.size());
    std::partial_sort(keys.begin(), keys.begin() + ptrdiff_t(take), keys.end());
    keys.resize(take);
    return keys;
}

struct Recall {
    int top1 = 0, of1 = 0, top16 = 0, of16 = 0, topk = 0, ofk = 0;
    void add(const Recall& o) { top1 += o.top1, of1 += o.of1, top16 += o.top16, of16 += o.of16, topk += o.topk, ofk += o.ofk; }
    std::string text() const {
        char s[160];
        std::snprintf(s, sizeof s, "top-1 %d/%d (%.1f%%), top-16 %d/%d (%.2f%%), top-out_k %.2f%%", top1, of1, 100.0 * top1 / std::max(of1, 1), top16, of16,
                      100.0 * top16 / std::max(of16, 1), 100.0 * topk / std::max(ofk, 1));
        return s;
    }
};
bool poisoned(const sm::Cand& c) {   // all of the record, not only its id
    static_assert(sizeof(sm::Cand) == 8);
    uint32_t v[2];
    std::memcpy(v, &c, 8);
    return v[0] == kPoison32 && v[1] == kPoison32;
}
// One launch. ref: the FP32 logits. exact_y: room for the logits of the full Q5_K launch, or null. Whatever the card wrote is checked before it is an
// index. A launch that fails there returns the rows up to it, which full_recall() then misses.
Recall launch_and_check(Rig& r, const kq::Df2ShadowArgs& a, const std::vector<float>& ref, float* exact_y, const std::string& tag,
                        std::vector<sm::Cand>* cand_out = nullptr, std::vector<uint32_t>* counts_out = nullptr) {
    Recall out;
    const size_t K = size_t(a.out_k), M = size_t(a.M), logits = M * size_t(a.vocab);
    if (!check(ref.size() == logits, tag + ": size of the reference")) return out;
    std::vector<float> full;
    if (exact_y) {
        r.full(a.src, a.w, exact_y, a.vocab, a.K, a.M);
        full.resize(logits);
        r.q.memcpy(full.data(), exact_y, full.size() * 4).wait_and_throw();
    }
    const auto l = kq::shadow_layout(a.bands(), a.K, a.M, a.most(), a.out_k);
    const size_t act = kq::scratch_bytes(a.M, a.K);
    r.q.memset(r.cand.p, 0x7e, r.cand.n), r.q.memset(r.counts.p, 0x7e, r.counts.n), r.q.memset(r.logits.p, 0x7e, l.bytes + kGuard), r.q.memset(r.act.p, 0x7e, act + kGuard);
    const bool accepted = check(sh::try_head_topk(r.q, a), tag + " accepted");
    r.q.wait_and_throw();
    if (!accepted) return out;
    check(r.logits.clean(l.bytes) && r.cand.clean() && r.counts.clean() && r.act.clean(act) && r.act.clean(), tag + ": guards");
    const auto cand = r.cand.get<sm::Cand>(16 * 64);
    const auto counts = r.counts.get<uint32_t>(16);
    const auto used = r.logits.get<uint32_t>(1, l.count)[0];
    const auto slots = r.logits.get<uint16_t>(size_t(l.slots), l.selected);
    if (!check(used >= 1 && used <= uint32_t(a.most()) && used <= slots.size(), tag + ": number of chosen bands " + std::to_string(used))) return out;
    const std::vector<uint16_t> bands(slots.begin(), slots.begin() + ptrdiff_t(used));
    bool listed = std::all_of(slots.begin() + ptrdiff_t(used), slots.end(), [](uint16_t b) { return b == kq::kNoBand; });
    for (size_t i = 0; i < bands.size(); ++i) listed = listed && int(bands[i]) < a.bands() && (!i || bands[i - 1] < bands[i]);
    if (!check(listed, tag + ": chosen bands ascend, below vocab / 16, kNoBand behind them")) return out;
    bool valid = true, count = true, tail = true;
    for (size_t m = 0; m < M; ++m) {
        valid = valid && counts[m] <= K;   // no kPoison32 either
        count = count && counts[m] == std::min(K, bands.size() * 16);
        for (size_t i = counts[m]; i < K; ++i) tail = tail && poisoned(cand[m * K + i]);
    }
    for (size_t i = M * K; i < cand.size(); ++i) tail = tail && poisoned(cand[i]);
    for (size_t i = M; i < 16; ++i) tail = tail && counts[i] == kPoison32;
    check(count, tag + ": counts"), check(tail, tag + ": nothing behind the counts, the candidates of a row, or M rows");
    if (!check(valid, tag + ": a count above out_k")) return out;
    if (cand_out) *cand_out = cand;
    if (counts_out) *counts_out = counts;
    // The rounded x, back to its signs: what the exact scores are made of.
    const auto xi = r.act.get<int8_t>(M * size_t(a.K));
    const auto scale = r.act.get<float>(size_t(a.K / 256) * size_t(kq::pad32(a.M)), M * size_t(a.K));
    bool order = true, ids = true, scores = true, none_better = true, bits = true;
    std::vector<float> w(static_cast<size_t>(a.K)), xq(static_cast<size_t>(a.K));
    for (size_t m = 0; m < M; ++m) {
        const uint32_t n = counts[m];
        std::set<uint32_t> seen;
        const sm::Cand* const c = &cand[m * K];
        double xx = 0;
        for (size_t k = 0; k < size_t(a.K); ++k) {
            xq[k] = float(k / 32 % 2 ? -int(xi[m * size_t(a.K) + k]) : int(xi[m * size_t(a.K) + k])) * scale[k / 256 * size_t(kq::pad32(a.M)) + m];
            xx += double(xq[k]) * xq[k];
        }
        for (size_t i = 0; i < n; ++i) {
            if (c[i].id >= uint32_t(a.vocab) || !seen.insert(c[i].id).second) { ids = false; continue; }
            ids = ids && std::binary_search(bands.begin(), bands.end(), uint16_t(c[i].id / 16));
            if (i) order = order && sm::order_key(c[i - 1].logit, c[i - 1].id) < sm::order_key(c[i].logit, c[i].id);
            row_of(a.src, host_tiles, a.K, int(c[i].id), w.data());
            double y = 0, ww = 0;
            for (size_t k = 0; k < size_t(a.K); ++k) y += double(w[k]) * xq[k], ww += double(w[k]) * w[k];
            // Q5_K folds its weights to 8 bits, the others are exact up to FP32.
            const double off = std::fabs(y - c[i].logit) / (std::sqrt(xx * ww) + 1e-30);
            worst[int(a.src)] = std::max(worst[int(a.src)], off);
            scores = scores && off <= (a.src == ShadowSrc::q5k_kq ? 2e-3 : 3e-6);
        }
        if (!full.empty()) {
            const auto want = best(&full[m * size_t(a.vocab)], a.vocab, K, &bands);
            bits = bits && want.size() == n;
            for (size_t i = 0; i < n && bits; ++i) bits = sm::order_key(c[i].logit, c[i].id) == want[i];
        }
        // No token of the chosen bands that FP32 puts clearly above the last candidate is missing.
        const auto inside = best(&ref[m * size_t(a.vocab)], a.vocab, K, &bands);
        size_t missed = 0;
        for (uint64_t k : inside) missed += !seen.count(uint32_t(k));
        none_better = none_better && missed <= std::max<size_t>(2, K / 8);
        const auto all = best(&ref[m * size_t(a.vocab)], a.vocab, K);
        if (!check(all.size() == K && inside.size() == n, tag + ": length of the reference lists")) return out;
        out.of1++, out.top1 += n && c[0].id == uint32_t(all[0]);
        for (size_t i = 0; i < all.size(); ++i) {
            const bool hit = seen.count(uint32_t(all[i])) != 0;
            out.ofk++, out.topk += hit;
            if (i < 16) out.of16++, out.top16 += hit;
        }
    }
    check(ids, tag + ": ids distinct, below vocab, of the chosen bands"), check(order, tag + ": order_key ascends");
    check(scores, tag + ": scores of the CPU on the rounded x"), check(none_better, tag + ": the best of the chosen bands");
    if (!full.empty()) check(bits, tag + ": the bits of the full launch");
    return out;
}

// Every row of every launch counted, so no 0 / 0 passes.
void full_recall(const Recall& s, int rows, int out_k, const std::string& tag) {
    check(rows > 0 && s.of1 == rows && s.of16 == rows * 16 && s.ofk == rows * out_k, tag + ": recall over " + std::to_string(s.of1) + " of " + std::to_string(rows) + " rows");
}

void host_tests(Rig& r) {
    static_assert(kq::kDf2HeadMaxOutK == 64 && kq::shadow_layout(12628, kK, 15, 512).bytes < kq::shadow_layout(12628, kK, 15, 512, 64).bytes);
    check(kq::shadow_weight_bytes(ShadowSrc::q5k_kq, 1024, 512) == kq::weight_bytes(GGML_Q5_K, 1024, 512) && !kq::shadow_weight_bytes(ShadowSrc(7), 1024, 512) &&
          kq::shadow_weight_bytes(ShadowSrc::q4k_vnni, 1024, 512) == q4k_muse_vnni::packed_bytes(1024, 512) &&
          kq::shadow_weight_bytes(ShadowSrc::iq4xs_perm, 1024, 512) == ggml_row_bytes(GGML_IQ4_XS, 512) * 1024, "weight bytes of the three formats");
    for (ShadowSrc src : kSrcs)
        for (const auto& [N, K] : {std::pair{-16, 256}, {16, -256}, {-16, -256}, {0, 256}, {16, 0}, {8, 256}, {24, 256}, {16, 128}, {16, 300}, {INT32_MIN, INT32_MIN}})
            check(!kq::shadow_weight_bytes(src, N, K), "weight bytes of " + std::to_string(N) + " x " + std::to_string(K));
    Buf w(r.q, kq::weight_bytes(GGML_Q5_K, 1024, 256)), s(r.q, kq::shadow_bytes(Shadow::q2, 1024, 256));
    for (ShadowSrc src : kSrcs) {
        const std::string tag = sh::src_name(src);
        const auto good = r.args(src, Shadow::q2, w.p, s.p, 1024, 256, 15, 64);
        check(kq::df2_shadow_ok(good), tag + ": good arguments");
        const auto refused = [&](const char* what, auto&& change) {
            auto a = good;
            change(a);
            check(!kq::df2_shadow_ok(a) && !sh::try_head_topk(r.q, a), tag + " refuses " + what);
        };
        refused("out_k = 15", [](auto& a) { a.out_k = 15; });
        refused("out_k = 0", [](auto& a) { a.out_k = 0; });
        refused("out_k = 65", [](auto& a) { a.out_k = 65; });
        refused("M = 1", [](auto& a) { a.M = 1; });
        refused("M = 17", [](auto& a) { a.M = 17; });
        refused("an unknown format", [](auto& a) { a.src = ShadowSrc(3); });
        refused("candidates inside logits", [](auto& a) { a.cand_out = reinterpret_cast<sm::Cand*>(a.logits_buf); });
        refused("candidates off a line", [](auto& a) { a.cand_out += 1; });
        refused("x off a line", [](auto& a) { a.x += 1; });
        refused("w off a line", [](auto& a) { a.w += 32; });
        refused("a shadow off its line", [](auto& a) { a.shadow += 64; });
        refused("logits in act", [](auto& a) { a.logits_buf = static_cast<float*>(a.act_scratch); });
        refused("room for 16 only", [](auto& a) { a.logits_cap = kq::shadow_layout(64, 256, 15, 64).bytes; });
        refused("a byte too little room", [](auto& a) { a.logits_cap = kq::shadow_layout(64, 256, 15, 64, 64).bytes - 1; });
        // The 64 candidates of the last row reach into x, 16 would not.
        refused("out_k = 64 candidates that reach into x", [&](auto& a) { a.cand_out = reinterpret_cast<sm::Cand*>(r.logits.p + r.logits.n / 128 * 64); a.x = reinterpret_cast<const float*>(a.cand_out) + 15 * 32 + 16 * 2; });
        for (ShadowSrc other : kSrcs) {
            auto a = good;
            a.src = other;
            const bool q5 = other != ShadowSrc::q5k_kq && !kq::try_df2_shadow_head_topk(r.q, a), i4 = other != ShadowSrc::iq4xs_perm && !sh::try_df2_shadow_iq4xs_head_topk(r.q, a),
                       q4 = other != ShadowSrc::q4k_vnni && !sh::try_df2_shadow_vnni_q4k_head_topk(r.q, a);
            check(int(q5) + int(i4) + int(q4) == 2, tag + ": the launchers refuse weights of another format");
        }
        // The last byte of the weights of this very format must stay clear of the logits.
        auto a = good;
        const size_t bytes = kq::shadow_weight_bytes(src, 1024, 256), room = align_down(r.logits.n - kGuard, 256);
        a.w = r.logits.p + room - bytes;
        a.logits_buf = reinterpret_cast<float*>(r.logits.p), a.logits_cap = room - bytes;
        check(kq::df2_shadow_ok(a), tag + ": weights right behind");
        a.logits_buf = reinterpret_cast<float*>(r.logits.p + room - 64);
        check(!kq::df2_shadow_ok(a), tag + ": refuses logits in the last line of the weights");
        check(!sh::build_shadow(r.q, src, Shadow::q2, w.p, 1024, 256, s.p + 64) && !sh::build_shadow(r.q, src, Shadow::off, w.p, 1024, 256, s.p) &&
              !sh::build_shadow(r.q, src, Shadow::q1, w.p, 1000, 256, s.p) && !sh::build_shadow(r.q, src, Shadow::q1, s.p, 1024, 256, s.p) &&
              !sh::build_shadow(r.q, ShadowSrc(3), Shadow::q1, w.p, 1024, 256, s.p), tag + ": the build refuses");
    }
}

// A refused build submitted nothing, so its shadow holds no codes and whatever reads it is left out.
bool built(bool ok, const std::string& tag) {
    if (!check(ok, tag + ": build refused")) std::printf("SKIPPED %s: no shadow\n", tag.c_str());
    return ok;
}
void build_tests(Rig& r) {
    for (ShadowSrc src : kSrcs)
        for (const auto& [N, K] : {std::pair{16, 256}, {48, 768}, {512, kK}}) {
            const auto tiles = make_tiles(src, N, K, 77u + uint32_t(K));
            Buf w(r.q, tiles.size());
            w.put(tiles.data(), tiles.size());
            for (Shadow mode : {Shadow::q2, Shadow::q1}) {
                const std::string tag = std::string("build ") + sh::src_name(src) + " " + name(mode) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
                Buf s(r.q, kq::shadow_bytes(mode, N, K));
                if (!built(sh::build_shadow(r.q, src, mode, w.p, N, K, s.p), tag)) continue;
                std::vector<uint32_t> raw, hdr;
                reference(src, mode, tiles.data(), N, K, raw, hdr);
                const auto got = s.get<uint32_t>(raw.size()), got_h = s.get<uint32_t>(hdr.size(), kq::shadow_hdr_offset(mode, N, K));
                size_t dr = 0, dh = 0;
                for (size_t i = 0; i < raw.size(); ++i) dr += raw[i] != got[i];
                for (size_t i = 0; i < hdr.size(); ++i) dh += hdr[i] != got_h[i];
                check(!dr && !dh, tag + ": " + std::to_string(dr) + " code and " + std::to_string(dh) + " scale dwords differ");
                check(s.clean() && w.clean(), tag + ": guards");
            }
        }
}

// 1024 rows, of which row n and row n + 128 are the same.
void tie_tests(Rig& r) {
    constexpr int N = 1024, K = 512, M = 2, kPeriod = 128, kCopies = N / kPeriod;
    Buf y(r.q, size_t(M) * N * 4);
    for (ShadowSrc src : kSrcs) {
        auto tiles = make_tiles(src, N, K, 1717u);
        const size_t period = kq::shadow_weight_bytes(src, kPeriod, K);
        for (int c = 1; c < kCopies; ++c) std::memcpy(tiles.data() + size_t(c) * period, tiles.data(), period);
        host_tiles = tiles.data();
        Buf w(r.q, tiles.size());
        w.put(tiles.data(), tiles.size());
        auto x = spiky_x(src, tiles.data(), N, K, M, 4, 1.0f, 31u);
        for (Shadow mode : {Shadow::q2, Shadow::q1}) {
            const Buf s(r.q, kq::shadow_bytes(mode, N, K));
            if (!built(sh::build_shadow(r.q, src, mode, w.p, N, K, s.p), std::string("ties ") + sh::src_name(src) + " " + name(mode))) continue;
            for (const bool partial : {false, true}) {
                if (partial) std::copy_n(x.begin(), K, x.begin() + K);   // both rows of x want the same band, and may keep one
                auto xs = x;
                if (!partial) for (int k = 0; k < K; ++k) xs[size_t(K + k)] = -x[size_t(k)];
                // Whole numbers with a largest one of 127 per 256 K, which launch_quant() keeps. Else its rounding could swap two rows with close scores, and
                // all eight copies of a row would be missing from the best of the FP32 reference.
                for (size_t b = 0; b < xs.size(); b += 256) {
                    float top = 0.0f;
                    for (size_t k = b; k < b + 256; ++k) top = std::max(top, std::fabs(xs[k]));
                    for (size_t k = b; k < b + 256; ++k) xs[k] = std::round(xs[k] / top * 127.0f);
                }
                r.x.put(xs.data(), xs.size() * 4);
                const auto ref = cpu_logits(src, tiles.data(), N, K, xs.data(), M);
                for (int out_k : kWidths) {
                    auto a = r.args(src, mode, w.p, s.p, N, K, M, out_k);
                    a.keep = partial ? 1 : kq::kShadowMaxKeep;
                    const std::string tag = std::string(partial ? "one band " : "ties ") + sh::src_name(src) + " " + name(mode) + " out_k=" + std::to_string(out_k);
                    std::vector<sm::Cand> c;
                    std::vector<uint32_t> n;
                    full_recall(launch_and_check(r, a, ref, src == ShadowSrc::q5k_kq ? y.as<float>() : nullptr, tag, &c, &n), M, out_k, tag);
                    if (c.empty() || n.empty()) continue;   // failed above
                    const auto xi = r.act.get<int8_t>(size_t(M) * K);
                    bool exact = true;
                    for (size_t k = 0; k < xi.size(); ++k) exact = exact && float(k % size_t(K) / 32 % 2 ? -int(xi[k]) : int(xi[k])) == xs[k];
                    check(exact, tag + ": x came through the rounding as it was");
                    const uint32_t want = partial ? 16u : uint32_t(out_k);
                    bool ok = true;
                    for (int m = 0; m < M; ++m) {
                        ok = ok && n[size_t(m)] == want;
                        const sm::Cand* const row = &c[size_t(m) * size_t(out_k)];
                        for (uint32_t i = 0; i < want && ok; ++i) {
                            if (partial) { ok = row[i].id < uint32_t(kPeriod) && row[i].id / 16 == row[0].id / 16; continue; }   // of the copies, the first band
                            const uint32_t copy = i % uint32_t(kCopies);
                            const sm::Cand& first = row[i - copy];
                            ok = first.id < uint32_t(kPeriod) && row[i].id == first.id + copy * uint32_t(kPeriod) &&
                                 sycl::bit_cast<uint32_t>(row[i].logit) == sycl::bit_cast<uint32_t>(first.logit);
                        }
                    }
                    check(ok, tag + (partial ? ": 16 candidates, all of the first best band" : ": equal scores in the order of the ids"));
                }
            }
            check(s.clean(), "ties: guards of the shadow");
        }
        check(w.clean() && y.clean() && r.x.clean(), "ties: guards");
    }
}

void head_tests(Rig& r) {
    constexpr int N = 32768;
    Buf y(r.q, size_t(16) * N * 4);
    for (ShadowSrc src : kSrcs) {
        const auto tiles = make_tiles(src, N, kK, 4242u);
        host_tiles = tiles.data();
        Buf w(r.q, tiles.size());
        w.put(tiles.data(), tiles.size());
        const Buf q2(r.q, kq::shadow_bytes(Shadow::q2, N, kK)), q1(r.q, kq::shadow_bytes(Shadow::q1, N, kK));
        const std::string head = std::string("head ") + sh::src_name(src);
        const bool have[2] = {built(sh::build_shadow(r.q, src, Shadow::q2, w.p, N, kK, q2.p), head + " q2"),   // each on its own
                              built(sh::build_shadow(r.q, src, Shadow::q1, w.p, N, kK, q1.p), head + " q1")};
        Recall sum[2][kNumWidths];
        int rows = 0;
        for (int M : {2, 8, 9, 15, 16}) {
            rows += M;
            const auto x = spiky_x(src, tiles.data(), N, kK, M, 24, 1.0f, uint32_t(M));
            const auto ref = cpu_logits(src, tiles.data(), N, kK, x.data(), M);
            r.x.put(x.data(), x.size() * 4);
            for (int j = 0; j < 2; ++j)
                for (int k = 0; k < kNumWidths && have[j]; ++k) {
                    const int out_k = kWidths[k];
                    const Shadow mode = j ? Shadow::q1 : Shadow::q2;
                    const auto a = r.args(src, mode, w.p, j ? q1.p : q2.p, N, kK, M, out_k);
                    const std::string tag = std::string("head ") + sh::src_name(src) + " " + name(mode) + " M=" + std::to_string(M) + " out_k=" + std::to_string(out_k);
                    sum[j][k].add(launch_and_check(r, a, ref, src == ShadowSrc::q5k_kq ? y.as<float>() : nullptr, tag));
                }
            if (src == ShadowSrc::q5k_kq && M <= 15) {   // the shortlist path as it was, over all bands
                kq::Df2HeadTopKArgs e;
                e.type = GGML_Q5_K, e.w = w.p, e.x = r.x.as<float>(), e.act_scratch = r.act.p, e.act_cap = r.act.n, e.logits_buf = r.logits.as<float>(), e.logits_cap = r.logits.n;
                e.cand_out = r.cand.as<sm::Cand>(), e.counts_out = r.counts.as<uint32_t>(), e.vocab = N, e.K = kK, e.M = M, e.base_bands = N / 16;
                r.full(src, w.p, y.as<float>(), N, kK, M);
                const auto full = y.get<float>(size_t(M) * N);
                const size_t act = kq::scratch_bytes(M, kK), partials = kq::df2_head_topk_partials_bytes(N / 16, M);
                r.q.memset(r.cand.p, 0x7e, r.cand.n), r.q.memset(r.counts.p, 0x7e, r.counts.n), r.q.memset(r.act.p, 0x7e, act + kGuard), r.q.memset(r.logits.p, 0x7e, partials + kGuard);
                const bool accepted = check(kq::try_df2_head_topk(r.q, e), "shortlist accepted");
                r.q.wait_and_throw();
                if (!accepted) continue;
                const auto c = r.cand.get<sm::Cand>(16 * 64);
                const auto n = r.counts.get<uint32_t>(16);
                check(r.cand.clean() && r.counts.clean() && r.act.clean(act) && r.act.clean() && r.logits.clean(partials), "shortlist: guards, M=" + std::to_string(M));
                bool ok = std::all_of(c.begin() + ptrdiff_t(M) * 16, c.end(), poisoned) && std::all_of(n.begin() + M, n.end(), [](uint32_t v) { return v == kPoison32; });
                check(ok, "shortlist: nothing behind M rows of 16, M=" + std::to_string(M));
                for (int m = 0; m < M; ++m) {
                    const auto want = best(&full[size_t(m) * N], N, 16);
                    ok = ok && n[size_t(m)] == 16 && want.size() == 16;
                    for (size_t i = 0; i < 16 && ok; ++i) ok = sm::order_key(c[size_t(m) * 16 + i].logit, c[size_t(m) * 16 + i].id) == want[i];
                }
                check(ok, "try_df2_head_topk() at 16: the top 16 of the full launch, M=" + std::to_string(M));
            }
        }
        check(y.clean() && w.clean() && q1.clean() && q2.clean() && r.x.clean(), "head: guards");
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < kNumWidths && have[j]; ++k) {
                const Recall& s = sum[j][k];
                std::printf("RECALL head %s %s out_k=%d synthetic: %s\n", sh::src_name(src), j ? "q1" : "q2", kWidths[k], s.text().c_str());
                const std::string tag = std::string("head: recall ") + sh::src_name(src) + (j ? " q1" : " q2") + " out_k=" + std::to_string(kWidths[k]);
                full_recall(s, 2 + 8 + 9 + 15 + 16, kWidths[k], tag);
                check(rows == s.of1 && s.top1 >= 0.98 * s.of1 && s.top16 >= 0.90 * s.of16, tag);
            }
    }
    tie_tests(r);
}

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + ptrdiff_t(v.size() / 2), v.end());
    return v[v.size() / 2];
}
void bench(Rig& r, const std::string (&files)[3], int rounds) {
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    Buf flush(r.q, size_t(128) << 20), y(r.q, size_t(15) * kVocab * 4);
    r.q.parallel_for(sycl::nd_range<1>(flush.n / 4, 256), [p = flush.as<uint32_t>()](sycl::nd_item<1> it) {
        const uint32_t i = uint32_t(it.get_global_id(0));
        p[i] = (i ^ (i >> 7)) * 2246822519u;
    }).wait_and_throw();
    const auto cold = [&] {   // reads only: dirty lines would be written back during the next kernel
        r.q.parallel_for(sycl::nd_range<1>(flush.n / 64, 256), [p = flush.as<uint32_t>()](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0) * 16;
            if (sycl::reduce_over_group(it.get_group(), p[i] ^ p[i + 8], sycl::bit_xor<uint32_t>()) == 1u && it.get_local_id(0) == 0) p[i] ^= 2u;
        }).wait_and_throw();
    };
    constexpr int M = 15;
    static_assert(kq::scratch_bytes(M, kK) == 103168 && Rig::full_scratch(ShadowSrc::q4k_vnni, kK, M) == 123136);
    // The full head of Q4_K writes more scratch than the shadow head. In one buffer it would cover the bytes behind that of the shadow head, so it has its
    // own. Then poison laid before a timed configuration stands until its last launch, and nothing is added between the launches.
    const Buf full_act(r.q, r.act.n);
    const auto poison = [&](const kq::Df2ShadowArgs& a) {
        r.cand.poison_from(0), r.counts.poison_from(0), r.act.poison_from(kq::scratch_bytes(M, kK));
        r.logits.poison_from(kq::shadow_layout(a.bands(), kK, M, a.most(), a.out_k).bytes);
        full_act.poison_from(Rig::full_scratch(a.src, kK, M)), y.poison_from(y.n);
        r.q.wait_and_throw();
    };
    const auto bounded = [&](const kq::Df2ShadowArgs& a, const std::string& tag) {
        check(r.cand.clean_from(size_t(M) * size_t(a.out_k) * sizeof(sm::Cand)), tag + ": candidates behind M rows");
        check(r.counts.clean_from(size_t(M) * 4), tag + ": counts behind M rows");
        check(r.act.clean_from(kq::scratch_bytes(M, kK)), tag + ": act behind the scratch of the shadow head");
        check(r.logits.clean_from(kq::shadow_layout(a.bands(), kK, M, a.most(), a.out_k).bytes), tag + ": logits behind the layout of the shadow head");
        check(full_act.clean_from(Rig::full_scratch(a.src, kK, M)) && y.clean(), tag + ": scratch or logits of the full head");
        const auto n = r.counts.get<uint32_t>(M);
        check(std::all_of(n.begin(), n.end(), [&](uint32_t v) { return v >= 1 && v <= uint32_t(a.out_k); }), tag + ": the counts of M rows");
    };
    for (int f = 0; f < 3; ++f) {
        const ShadowSrc src = kSrcs[f];
        const bool real = !files[f].empty();
        const auto tiles = real ? load_tiles(src, files[f]) : make_tiles(src, kVocab, kK, 99u);
        host_tiles = tiles.data();
        Buf w(r.q, tiles.size());
        w.put(tiles.data(), tiles.size());
        for (Shadow mode : {Shadow::q2, Shadow::q1}) {
            const Buf s(r.q, kq::shadow_bytes(mode, kVocab, kK));
            const auto b0 = now();
            if (!built(sh::build_shadow(r.q, src, mode, w.p, kVocab, kK, s.p), std::string("bench ") + sh::src_name(src) + " " + name(mode))) continue;
            r.q.wait_and_throw();
            std::printf("BUILD %s %s: %.1f MiB in %.2f ms\n", sh::src_name(src), name(mode), double(s.n) / 1048576.0, us(b0, now()) / 1000.0);
            Recall sum[2];
            for (uint32_t rep = 0; rep < 2; ++rep) {
                const auto x = spiky_x(src, tiles.data(), kVocab, kK, M, 4, 1.0f, 500u + rep);
                const auto ref = cpu_logits(src, tiles.data(), kVocab, kK, x.data(), M);
                r.x.put(x.data(), x.size() * 4);
                for (int k = 0; k < 2; ++k)
                    sum[k].add(launch_and_check(r, r.args(src, mode, w.p, s.p, kVocab, kK, M, k ? 64 : 16), ref, nullptr, std::string("bench ") + sh::src_name(src) + " " + name(mode)));
            }
            for (int k = 0; k < 2; ++k) {
                std::printf("RECALL %s %s out_k=%d %s: %s\n", sh::src_name(src), name(mode), k ? 64 : 16, real ? "output.weight" : "synthetic", sum[k].text().c_str());
                full_recall(sum[k], 2 * M, k ? 64 : 16, std::string("bench: ") + sh::src_name(src) + " " + name(mode) + (k ? " out_k=64" : " out_k=16"));
                if (real) check(sum[k].top1 >= 0.98 * sum[k].of1 && sum[k].top16 >= 0.90 * sum[k].of16, std::string("bench: recall ") + sh::src_name(src) + " " + name(mode));
            }
            for (int out_k : {16, 64}) {
                const auto a = r.args(src, mode, w.p, s.p, kVocab, kK, M, out_k);
                const std::string tag = std::string("bench ") + sh::src_name(src) + " " + name(mode) + " out_k=" + std::to_string(out_k);
                double t[2][2];
                for (int warm = 0; warm < 2; ++warm) {
                    std::vector<double> v[2];
                    poison(a);   // the round behind it is not counted
                    for (int i = 0; i < rounds + 1; ++i)
                        for (int arm : {0, 1, 1, 0}) {
                            if (!warm) cold();
                            const auto t0 = now();
                            if (arm == 0) r.full(src, w.p, y.as<float>(), kVocab, kK, M, full_act.p);
                            else if (!sh::try_head_topk(r.q, a)) throw std::runtime_error("bench: refused");
                            r.q.wait_and_throw();
                            if (i) v[arm].push_back(us(t0, now()));
                        }
                    t[warm][0] = median(v[0]), t[warm][1] = median(v[1]);
                    bounded(a, tag + (warm ? " warm" : " cold"));
                }
                std::printf("BENCH %s %s out_k=%d M=%d us: cold full head %.1f, shadow head + top-k %.1f, %.3fx | warm %.1f, %.1f, %.3fx\n", sh::src_name(src), name(mode), out_k, M,
                            t[0][0], t[0][1], t[0][0] / t[0][1], t[1][0], t[1][1], t[1][0] / t[1][1]);
                std::fflush(stdout);
            }
            for (int out_k : {16, 64}) {   // where the time goes
                const auto a = r.args(src, mode, w.p, s.p, kVocab, kK, M, out_k);
                const auto k = kq::shadow_work(a.logits_buf, a.bands(), kK, M, a.most(), out_k);
                std::vector<double> v[4];
                poison(a);
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j < 4; ++j) {
                        const auto t0 = now();
                        if (j == 0) kq::launch_quant(r.q, a.x, a.act_scratch, M, kK), kq::launch_shadow_scan(r.q, a, k);
                        else if (j == 1) kq::launch_shadow_select(r.q, k, a.keep);
                        else if (j == 2 && src == ShadowSrc::q5k_kq) kq::launch_shadow_rescore<kq::Q5>(r.q, a, k);
                        else if (j == 2 && src == ShadowSrc::iq4xs_perm) kq::launch_shadow_rescore<sh::Iq4xsHead>(r.q, a, k);
                        else if (j == 2) kq::launch_shadow_rescore<sh::VnniQ4kHead>(r.q, a, k);
                        else kq::launch_shadow_merge(r.q, a, k);
                        r.q.wait_and_throw();
                        v[j].push_back(us(t0, now()));
                    }
                bounded(a, std::string("stages ") + sh::src_name(src) + " " + name(mode) + " out_k=" + std::to_string(out_k));
                std::printf("STAGES %s %s out_k=%d us with waits: quant + scan %.1f, select %.1f, rescore + merge %.1f, merge alone %.1f\n", sh::src_name(src), name(mode), out_k,
                            median(v[0]), median(v[1]), median(v[2]), median(v[3]));
            }
            check(s.clean(), std::string("bench ") + sh::src_name(src) + " " + name(mode) + ": guard of the shadow");
        }
        check(w.clean() && y.clean() && r.x.clean() && r.cand.clean() && r.counts.clean() && r.act.clean() && r.logits.clean(), "bench: guards");
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::string only, files[3];
    int rounds = 7;
    std::set<std::string> given;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        bool ok = !v.empty() && given.insert(arg).second;   // each option once
        if (arg == "--only") only = v, ok = ok && (v == "host" || v == "build" || v == "head" || v == "bench");
        else if (arg == "--rounds") ok = ok && v.size() <= 2 && v.find_first_not_of("0123456789") == std::string::npos && (rounds = std::stoi(v)) >= 1;
        else if (arg == "--q5") files[0] = v;
        else if (arg == "--iq4") files[1] = v;
        else if (arg == "--q4") files[2] = v;
        else ok = false;
        if (!ok) {
            std::fprintf(stderr, "bad option %s %s\nusage: [--only host|build|head|bench] [--rounds 1..99] [--q5 FILE] [--iq4 FILE] [--q4 FILE]\n", arg.c_str(), v.c_str());
            return 2;
        }
        ++i;
    }
    try {
        sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
        Rig r(q);
        const auto part = [&](const char* what, auto&& f) {
            if (!only.empty() && only != what) return;
            const int c = checks, bad = failures;
            const auto t0 = std::chrono::steady_clock::now();
            f();
            q.wait_and_throw();
            std::printf("%-6s %s checks=%d failures=%d %.1f s\n", what, failures == bad ? "ok" : "FAIL", checks - c, failures - bad,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
        };
        part("host", [&] { host_tests(r); });
        part("build", [&] { build_tests(r); });
        part("head", [&] { head_tests(r); });
        part("bench", [&] { bench(r, files, rounds); });
        std::printf("SCORES against FP64, relative to |w| |x|: Q5_K %.2e (folded to 8 bits), IQ4_XS %.2e, Q4_K-VNNI %.2e\n", worst[0], worst[1], worst[2]);
        std::printf("GPU_MUSE_2AV_SHADOW %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2AV_SHADOW FAIL exception: %s checks=%d failures=%d\n", e.what(), checks, ++failures);
        return 1;
    }
}
