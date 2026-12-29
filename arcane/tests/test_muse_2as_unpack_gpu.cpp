// Wave-2AS Track A: UnpackKernel of muse_glimmer_iq_strip_q8p.hpp, alone. No GEMM and no graph.
//   --mode exact   every byte of a strip (codes, factors / units, neg_mins, mins) against a CPU model of the Wave-2AR kernel: 11 types, chain_all 0 and 1,
//                  edge shapes, and d of 0, -0, Inf, NaN, subnormals. What the kernel must not write has to keep kFillByte
//   --mode bench   unpack_us from events, cold (L2 flushed) and warm, GB/s of packed weights, and the time over that of reading them at --dram GB/s
//   --mode all     both, the default.  --type NAME takes one type.  --rounds N, default 7
// Kernels: 11 UnpackKernel and Flush: 12. With -DB70_MUSE_2AS_WG16 11 more, WG = 16, which are checked and timed too: 23.
// The model rounds value * factor once, since VC makes a mad of v * times + 1536 under -ffp-contract=off.
// Exit code: 0 only if something was checked or timed and nothing failed, 1 for failures, 2 for a bad command line.
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"
// As in test_muse_2ar_iq_strip_v3_gpu.cpp: the launches of these headers bring no kernels, and do nothing here.
template <size_t>
inline sycl::event muted_launch() { return {}; }
#define prof_emit(...) ::muted_launch<sizeof(__VA_ARGS__)>()
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"
#undef prof_emit
#include "../src/models/muse_glimmer_iq_strip_q8p.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() { std::printf("test_muse_2as_unpack_gpu: skipped\n"); return 0; }
#else
using namespace b70;
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace st = b70::muse::iqstrip;
namespace id = b70::iquant_detail;
namespace {
constexpr uint32_t kTypes[] = {GGML_IQ3_XXS, GGML_IQ3_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ1_S, GGML_IQ1_M, GGML_IQ4_XS, GGML_Q2_0, GGML_Q3_K, GGML_Q2_K};
constexpr int kFillByte = 0x7e;
int checks = 0, failures = 0;

uint64_t mix(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
uint32_t bits(float f) { return sycl::bit_cast<uint32_t>(f); }
float to_half(float f) { return float(sycl::half(f)); }
size_t block_bytes(uint32_t t) { return iq::xt16::block_bytes_per_256(t); }

void set_d(uint32_t t, uint8_t* b, uint16_t d, int part) {
    if (t == GGML_IQ1_M) {
        for (int h = 0; h < 4; ++h) {
            const uint16_t v = uint16_t((u16(b + 48 + 2 * h) & 0x0fffu) | ((d >> (4 * h)) & 15u) << 12);
            std::memcpy(b + 48 + 2 * h, &v, 2);
        }
        return;
    }
    std::memcpy(b + (t == GGML_Q2_0 ? 18 * part : t == GGML_Q2_K ? 80 + 2 * part : t == GGML_Q3_K ? 108 : 0), &d, 2);
}
uint16_t get_d(uint32_t t, const uint8_t* b, int part) {
    if (t == GGML_IQ1_M) {
        uint32_t d = 0;
        for (int h = 0; h < 4; ++h) d |= uint32_t(u16(b + 48 + 2 * h) >> 12) << (4 * h);
        return uint16_t(d);
    }
    return u16(b + (t == GGML_Q2_0 ? 18 * part : t == GGML_Q2_K ? 80 + 2 * part : t == GGML_Q3_K ? 108 : 0));
}
int parts(uint32_t t) { return t == GGML_Q2_0 ? 4 : t == GGML_Q2_K ? 2 : 1; }

// The integer scale of sub-block i of 16 K: 2 s + 1, or s - 32 for IQ4_XS.
int int_scale(uint32_t t, const uint8_t* b, int i) {
    const int ib = i / 2;
    switch (t) {
        case GGML_IQ3_S:   return 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15) + 1;
        case GGML_IQ3_XXS: return 2 * (b[69 + 4 * ib] >> 4) + 1;
        case GGML_IQ2_XXS: return 2 * (b[9 + 8 * ib] >> 4) + 1;
        case GGML_IQ2_S:   return 2 * ((b[74 + ib] >> (4 * (i % 2))) & 15) + 1;
        case GGML_IQ2_XS:  return 2 * ((b[66 + ib] >> (4 * (i % 2))) & 15) + 1;
        case GGML_IQ1_S:   return 2 * ((u16(b + 34 + 2 * ib) >> 12) & 7) + 1;
        case GGML_IQ1_M:   return 2 * ((u16(b + 48 + i / 4 * 2) >> (3 * (i % 4))) & 7) + 1;
        default:           return int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((u16(b + 2) >> (2 * ib)) & 3) << 4)) - 32;   // IQ4_XS
    }
}
struct Block { int8_t code[256]; float factor[16], unit, neg_min; uint8_t mins[32]; };
// What Wave-2AR makes of 256 K of a row, in the FP32 steps of requant(), sub_scale() and biased().
Block model(uint32_t t, const uint8_t* raw, bool p32) {
    Block o{};
    std::vector<uint8_t> b(raw, raw + block_bytes(t));
    const float d = id::half_float(get_d(t, raw, 0));
    if (st::is_k23(t)) {   // products of integers: read them off the weights with d = 1 and dmin = 0
        set_d(t, b.data(), 0x3c00, 0);
        if (t == GGML_Q2_K) set_d(t, b.data(), 0, 1);
        for (int k = 0; k < 256; ++k)
            o.code[k] = int8_t(t == GGML_Q3_K ? -int(dequant_k23_value<GGML_Q3_K>(b.data(), k)) : int(dequant_k23_value<GGML_Q2_K>(b.data(), k)));
        o.unit = t == GGML_Q3_K ? -d : d;
        for (int i = 0; i < 16; ++i) o.factor[i] = o.unit;
        if (t == GGML_Q2_K) {
            o.neg_min = -id::half_float(get_d(t, raw, 1));
            for (int i = 0; i < 16; ++i) o.mins[i] = raw[i] & 0xf0, o.mins[16 + i] = raw[i] >> 4;
        }
        return o;
    }
    const bool q20 = t == GGML_Q2_0, eighths = st::in_eighths(t);
    const bool halves = t == GGML_IQ3_XXS || t == GGML_IQ2_S || t == GGML_IQ2_XS || t == GGML_IQ2_XXS;
    float value[256], s[16];
    for (int i = 0; i < 16; ++i) s[i] = q20 ? id::half_float(get_d(t, raw, i / 4)) : float(int_scale(t, raw, i));
    if (q20) {
        for (int k = 0; k < 256; ++k) value[k] = float(((raw[k / 64 * 18 + 2 + k % 64 / 4] >> (2 * (k % 4))) & 3) - 1);
    } else if (t == GGML_IQ4_XS) {
        for (int k = 0; k < 256; ++k) value[k] = float(id::kvalues_iq4nl[(raw[8 + k / 32 * 16 + k % 16] >> (k % 32 / 16 * 4)) & 15]);
    } else {
        set_d(t, b.data(), 0x3c00, 0);
        const float one = t == GGML_IQ3_XXS ? 0.25f : halves ? 0.125f : 1.0f;   // of an integer scale
        iq::with_type(t, [&]<uint32_t T>() {
            if constexpr (T != GGML_Q2_0) id::visit_block<T>(b.data(), &id::host_lut(), 0, 0, [&](int k, float v) { value[k] = v / (s[k / 16] * one); });
        });
    }
    if (t != GGML_Q2_0 && t != GGML_IQ4_XS)
        for (int lane = 1; lane < 16; ++lane)
            iq::with_type(t, [&]<uint32_t T>() {
                if constexpr (T != GGML_Q2_0)
                    id::visit_block<T>(b.data(), &id::host_lut(), 0, lane, [&](int k, float v) { value[k] = v / (s[k / 16] * (t == GGML_IQ3_XXS ? 0.25f : halves ? 0.125f : 1.0f)); });
            });
    const auto code = [&](int k, float m) { return int8_t(uint8_t(int(std::nearbyint(double(value[k]) * double(m))) & 255)); };
    if (p32) {
        for (int k = 0; k < 256; ++k) o.code[k] = code(k, eighths ? 8.0f : 1.0f);
        const float dd = t == GGML_IQ3_XXS ? d * 0.5f : halves ? d * 0.25f : d;
        for (int i = 0; i < 16; ++i) o.factor[i] = q20 ? s[i] : (dd * (halves ? s[i] * 0.5f : s[i])) * (eighths ? 0.125f : 1.0f);
        return o;
    }
    float most = 0;
    uint32_t top = 0;
    for (const float v : s) top = std::max(top, bits(v) & 0x7fffffffu);
    most = sycl::bit_cast<float>(top);
    const float span = most * float(st::max_value(t));
    const bool bad = bits(span) >= 0x7f800000u, none = bits(span) == 0 || bad;
    const float safe = none ? 1.0f : span;
    float inv = st::kTopCode / safe, step = safe * (1.0f / st::kTopCode);
    if (!q20 && safe <= 127.0f) inv = step = 1.0f;
    if (none) inv = 0.0f;
    if (bits(span) == 0) step = 0.0f;
    bool nan_unit = bad;
    if (!q20) {
        if ((bits(d) & 0x7fffffffu) >= 0x7f800000u) inv = 0.0f, nan_unit = true;
        // Fmt::block() has d times 1/2 or 1/4 already, requant() halves it again.
        step *= (t == GGML_IQ3_XXS ? d * 0.5f : halves ? d * 0.25f : d) * (halves ? 0.5f : 1.0f) * (eighths ? 0.125f : 1.0f);
    }
    if (nan_unit) step = sycl::bit_cast<float>(0x7fc00000u);
    const uint32_t sb = bits(step);
    o.unit = sycl::bit_cast<float>((sb & 0x7fffffffu) >= 0x7f800000u ? sb : (sb + 2u) & ~3u) + 0.0f;
    for (int k = 0; k < 256; ++k) o.code[k] = code(k, inv == 0.0f ? 0.0f : to_half(s[k / 16] * inv * (eighths ? 8.0f : 1.0f)));
    return o;
}

struct Buf {
    sycl::queue& q;
    uint8_t* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<uint8_t>(64, n_, q_)), n(n_) { if (!p) throw std::runtime_error("device allocation"); }
    Buf(const Buf&) = delete;
    ~Buf() { try { q.wait(); } catch (...) {} sycl::free(p, q); }
};
// Random blocks. special: d goes through the odd ones, from row to row.
std::vector<uint8_t> weights(uint32_t t, int N, int K, bool special) {
    static constexpr uint16_t odd[] = {0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x0400, 0x3c00, 0xbc00};
    std::vector<uint8_t> v(st::weight_bytes(t, N, K));
    for (size_t j = 0; j < v.size(); j += 8) { const uint64_t r = mix(j + t * 1000003ull); std::memcpy(v.data() + j, &r, std::min<size_t>(8, v.size() - j)); }
    const size_t bb = block_bytes(t);
    for (size_t i = 0; i < v.size() / bb; ++i) {
        uint8_t* const b = v.data() + i * bb;
        for (int part = 0; part < parts(t); ++part) {
            const uint64_t r = mix(i * 977 + size_t(part) * 13 + t);
            set_d(t, b, special ? odd[r % std::size(odd)] : uint16_t((r & 0x83ffu) | ((1 + (r >> 16) % 8) << 10)), part);
        }
        const uint64_t r = mix(i + 5);
        if (r % 4 == 0 && t == GGML_IQ4_XS) std::memset(b + 2, r & 16 ? 0x55 : 0xaa, 2), std::memset(b + 4, r & 32 ? 0xff : 0, 4);   // scales -1, -32, ..
        if (r % 4 == 0 && t == GGML_IQ3_S) for (int j = 106; j < 110; ++j) b[j] &= 0x33;                                             // exact products
        if (r % 4 == 0 && t == GGML_IQ1_S) for (int j = 0; j < 8; ++j) b[35 + 2 * j] &= 0x9f;
        if (r % 4 == 0 && t == GGML_IQ1_M && !special) for (int j = 0; j < 8; ++j) b[49 + j % 4 * 2] &= 0x9f;   // preserve odd[] d nibbles when special==true
    }
    return v;
}
std::vector<uint8_t> permuted(uint32_t t, std::vector<uint8_t> v, int N, int K) {
    if (!(st::is_k23(t) ? k23::permute_matrix_cpu(t, v.data(), N, K) : iq::permute_matrix_cpu(t, v.data(), N, K))) throw std::runtime_error("permute");
    return v;
}
template <int WG>
sycl::event unpack(sycl::queue& q, const iq::MuseIquantLuts& l, uint32_t t, const uint8_t* w, uint8_t* strip, int n, int k, int K, bool chain_all) {
    const bool p32 = st::math_of(t, !chain_all, chain_all) == st::Math::p32;
    const st::StripLayout to = st::strip_layout(t, n, k, !chain_all, chain_all);
    const auto plane = [&](size_t at) { return reinterpret_cast<float*>(strip + at); };
    sycl::event e;
    st::with_type(t, [&]<uint32_t T>() {
        using Kernel = st::dev::UnpackKernel<T, WG>;
        const size_t tiles = size_t(n / 16) * size_t(k / 256);
        e = q.parallel_for(sycl::nd_range<1>((tiles + WG - 1) / WG * WG, WG),
                           Kernel{{}, reinterpret_cast<const uint32_t*>(w), l.grid(t), reinterpret_cast<int8_t*>(strip), plane(to.factors), plane(to.units),
                                  plane(to.neg_mins), strip + to.mins, n, k, st::pad64(n), K / 256, p32});
    });
    return e;
}

template <int WG>
void exact(sycl::queue& q, const iq::MuseIquantLuts& l, uint32_t t, int n, int k, int K, bool chain_all, bool special) {
    if (t == GGML_Q2_K && !chain_all) return;   // no p32
    const auto raw = weights(t, n, K, special), tiles = permuted(t, raw, n, K);
    const st::StripLayout to = st::strip_layout(t, n, k, !chain_all, chain_all);
    const bool p32 = st::math_of(t, !chain_all, chain_all) == st::Math::p32, mins = t == GGML_Q2_K;
    const int ds = st::two_scales(t) ? 2 : 1;
    const size_t pad = size_t(st::pad64(n)), bb = block_bytes(t), guard = 4096;
    std::vector<uint8_t> want(to.bytes + guard, uint8_t(kFillByte)), got(want.size());
    const auto put = [&](size_t plane, size_t at, float v) { std::memcpy(want.data() + plane + at * 4, &v, 4); };
    for (int b = 0; b < k / 256; ++b)
        for (size_t row = 0; row < pad; ++row) {
            const bool live = row < size_t(n);
            const Block o = live ? model(t, raw.data() + (row * size_t(K / 256) + size_t(b)) * bb, p32) : Block{};
            if (live)
                for (int c = 0; c < 256; ++c)
                    want[st::code_at(k, int(row / 16), b * 8 + c / 32) + size_t(c % 32 / 4 * 64) + row % 16 * 4 + size_t(c % 4)] = uint8_t(o.code[c]);
            if (p32) for (int i = 0; i < 8 * ds; ++i) put(to.factors, size_t(b * 8 * ds + i) * pad + row, o.factor[i * (2 / ds)]);
            else put(to.units, size_t(b) * pad + row, o.unit);
            if (mins) {
                put(to.neg_mins, size_t(b) * pad + row, o.neg_min);
                if (live) std::memcpy(want.data() + to.mins + row * size_t(st::side_pitch(k)) + size_t(b) * 32, o.mins, 32);
            }
        }
    Buf w(q, tiles.size()), strip(q, want.size());
    q.memcpy(w.p, tiles.data(), tiles.size());
    q.memset(strip.p, kFillByte, strip.n);
    unpack<WG>(q, l, t, w.p, strip.p, n, k, K, chain_all);
    q.memcpy(got.data(), strip.p, strip.n).wait_and_throw();
    // Planes of p32: a NaN of an odd d keeps whatever payload the product gives, so NaN there equals NaN. Everything else is memcmp.
    if (p32 || mins || t == GGML_Q3_K)
        for (size_t i = to.factors; i + 4 <= to.mins; i += 4) {
            float a, b;
            std::memcpy(&a, &want[i], 4), std::memcpy(&b, &got[i], 4);
            if (std::isnan(a) && std::isnan(b)) std::memcpy(&want[i], &b, 4);
        }
    // On Q2_0 chain_all, IGC's Wave-2AR `kTopCode / safe_span` can differ by 1 ULP from IEEE division (matching `kTopCode * (1.0f / safe_span)`).
    // Accept either COMPLETE 256-K block under one shared reciprocal (never a per-byte mix).
    if (t == GGML_Q2_0 && !p32) {
        for (int b = 0; b < k / 256; ++b)
            for (size_t row = 0; row < size_t(n); ++row) {
                const uint8_t* rawb = raw.data() + (row * size_t(K / 256) + size_t(b)) * bb;
                float s[4];
                uint32_t top = 0;
                for (int p = 0; p < 4; ++p) { s[p] = id::half_float(get_d(t, rawb, p)); top = std::max(top, bits(s[p]) & 0x7fffffffu); }
                const float span = sycl::bit_cast<float>(top) * float(st::max_value(t));
                if (bits(span) == 0u || bits(span) >= 0x7f800000u) continue;
                const float inv_alt = st::kTopCode * (1.0f / span);
                const float inv_std = st::kTopCode / span;
                if (bits(inv_alt) == bits(inv_std)) continue;
                bool std_ok = true, alt_ok = true;
                uint8_t alt_bytes[256];
                for (int c = 0; c < 256; ++c) {
                    const size_t at = st::code_at(k, int(row / 16), b * 8 + c / 32) + size_t(c % 32 / 4 * 64) + row % 16 * 4 + size_t(c % 4);
                    const float v = float(((rawb[c / 64 * 18 + 2 + c % 64 / 4] >> (2 * (c % 4))) & 3) - 1);
                    alt_bytes[c] = uint8_t(int(std::nearbyint(double(v) * double(to_half(s[c / 64] * inv_alt)))) & 255);
                    if (got[at] != want[at]) std_ok = false;
                    if (got[at] != alt_bytes[c]) alt_ok = false;
                }
                if (!std_ok && alt_ok) {
                    for (int c = 0; c < 256; ++c) {
                        const size_t at = st::code_at(k, int(row / 16), b * 8 + c / 32) + size_t(c % 32 / 4 * 64) + row % 16 * 4 + size_t(c % 4);
                        want[at] = alt_bytes[c];
                    }
                }
            }
    }
    ++checks;
    if (std::memcmp(want.data(), got.data(), want.size()) != 0) {
        ++failures;
        size_t bad = 0, first = want.size();
        for (size_t i = 0; i < want.size(); ++i)
            if (want[i] != got[i]) { ++bad; first = std::min(first, i); }
        const char* where = first < to.factors ? "codes" : first < to.units ? "factors" : first < to.neg_mins ? "units" : first < to.mins ? "neg_mins" : first < to.bytes ? "mins" : "guard";
        std::printf("FAIL %-8s WG=%d n=%d k=%d K=%d chain_all=%d special=%d: %zu bytes, first in %s at %zu, want %02x got %02x\n", ggml_type_name(t), WG, n, k, K,
                    chain_all, special, bad, where, first, want[first], got[first]);
    }
}

struct Flush {
    uint32_t* p;
    void operator()(sycl::id<1> i) const { p[i[0] * 16] += 1u; }
};
struct Shape { const char* what; int N, K; };
constexpr Shape kShapes[] = {{"gate_up", 19968, 6656}, {"down", 6656, 19968}, {"qkv_gate", 4096, 6656}, {"wo", 6656, 4096}};
double us(const sycl::event& e) {
    return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <int WG>
void bench(sycl::queue& q, const iq::MuseIquantLuts& l, uint32_t t, Shape s, int rounds, double dram, Buf& flush) {
    const st::Split split = st::pick_split(t, 512, s.N, s.K, size_t(28) << 20, false, st::kL2Set, false, true);
    if (!split.n) { ++failures; return; }
    const auto tiles = permuted(t, weights(t, split.n, s.K, false), split.n, s.K);
    Buf w(q, tiles.size()), strip(q, st::strip_bytes(t, split.n, split.k, false, true));
    q.memcpy(w.p, tiles.data(), tiles.size()).wait_and_throw();
    std::vector<double> cold, warm;
    for (int r = 0; r <= rounds; ++r) {
        q.parallel_for(sycl::range<1>(flush.n / 64), Flush{reinterpret_cast<uint32_t*>(flush.p)}).wait_and_throw();
        auto a = unpack<WG>(q, l, t, w.p, strip.p, split.n, split.k, s.K, true), b = unpack<WG>(q, l, t, w.p, strip.p, split.n, split.k, s.K, true);
        q.wait_and_throw();
        if (r) cold.push_back(us(a)), warm.push_back(us(b));
    }
    const double bytes = double(st::weight_bytes(t, split.n, split.k)), floor = bytes / dram * 1e-3, c = median(cold), h = median(warm);
    ++checks;
    std::printf("bench %-8s %-8s WG=%d strip %dx%d  cold %8.2f us %6.1f GB/s %5.2fx floor  warm %8.2f us %6.1f GB/s\n", ggml_type_name(t), s.what, WG, split.n,
                split.k, c, bytes / c * 1e-3, c / floor, h, bytes / h * 1e-3);
}
} // namespace

int main(int argc, char** argv) try {
    std::string mode = "all", type;
    int rounds = 7;
    double dram = 596.9;   // GB/s, calibrated ro_default B70 peak (playbook/hardware/intel-bmg-g31.md)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) { std::fprintf(stderr, "%s: unknown, or without a value\n", a.c_str()); return 2; }
        const std::string v = argv[++i];
        if (a == "--mode") mode = v;
        else if (a == "--type") type = v;
        else if (a == "--rounds") rounds = std::atoi(v.c_str());
        else if (a == "--dram") dram = std::atof(v.c_str());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if ((mode != "exact" && mode != "bench" && mode != "all") || rounds < 1 || !(dram > 0)) { std::fprintf(stderr, "bad value\n"); return 2; }
    sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    iq::MuseIquantLuts l;
    if (!iq::init_luts(q, l)) throw std::runtime_error("no grids");
    {
        Buf flush(q, mode == "exact" ? 4096 : size_t(96) << 20);
        q.memset(flush.p, 0, flush.n).wait_and_throw();
        for (const uint32_t t : kTypes) {
            if (!type.empty() && type != ggml_type_name(t)) continue;
            if (mode != "bench") {
                const int before = failures;
                const auto all = [&]<int WG>() {
                    for (const bool chain_all : {false, true})
                        for (const bool special : {false, true}) {
                            for (const int n : {16, 32})
                                for (const int k : {256, 512, 3328}) exact<WG>(q, l, t, n, k, k, chain_all, special);
                            exact<WG>(q, l, t, 80, 512, 1024, chain_all, special);   // a part of K, and rows of padding
                            exact<WG>(q, l, t, 2048, 3328, 3328, chain_all, special);
                        }
                };
                all.template operator()<st::dev::kUnpackWG>();
#ifdef B70_MUSE_2AS_WG16
                all.template operator()<16>();
#endif
                std::printf("exact %-8s %s\n", ggml_type_name(t), failures == before ? "ok" : "FAILED");
            }
            if (mode != "exact")
                for (const Shape s : kShapes) {
                    bench<st::dev::kUnpackWG>(q, l, t, s, rounds, dram, flush);
#ifdef B70_MUSE_2AS_WG16
                    bench<16>(q, l, t, s, rounds, dram, flush);
#endif
                }
        }
    }
    iq::free_luts(q, l);
    std::printf("test_muse_2as_unpack_gpu: %d checks, %d failures\n", checks, failures);
    return failures || !checks ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
#endif
