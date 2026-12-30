#pragma once
// nemochonk_q8_fast.hpp — NemoChonk Wave-NC5 / NC6 / NC7 Track A: planar Q8_0 projections and the drafter's shadow head.
//
// 1. Planar Q8_0. The same bytes as the file layout, N x (K / 32) x 34, in another order:
//      codes   [N rows][K / 128][16 lanes][4 pairs]  a pair is two int8; pair j of lane l holds K = 128 c + 32 j + 2 l, + 1
//      scales  [N rows][K / 32] FP16, behind the codes of all rows
//    so a sub-group takes four blocks of a row in one 128-byte load, where the file layout needs four 34-byte strides.
//    launch_planar_gemm() has the bits of GemvMRKernel<GGML_Q8_0> (xe2_gemv.hpp): lane l adds the products of its pair of
//    every block in ascending order, acc = mac(acc, d, w0 * x0 + w1 * x1), then reduce_over_group, then + 0.0f (the null
//    bias there, which turns -0.0 into +0.0). A row's bits depend neither on M nor on the rows computed next to it.
//
//    Only for N > 512: launch_gemm() sends smaller Q8_0 matrices to launch_gemv_kpar(), whose lanes hold K = l and l + 16 and
//    which adds the blocks in 8 or 16 strides. That is another order of additions and so other bits. planar_shape_ok() says no.
//
//    v2 (Wave-NC7) is the same layout and the same arithmetic from a leaner loop. From M = 4 on V1 waits for its own instructions, not
//    for memory: 16 of the 18 loads of 128 K are scattered reads of X with an address per lane, and the codes are cut out of 64-bit words.
//    v2 reads X in sub-group blocks and cuts the codes out of 32-bit words. For M <= 4 it also has the next 128 K on their way while it
//    computes, which the few threads of a matrix of 3072 long rows need. M = 5 and 6 now have two matrix rows a sub-group too.
//
//    V1 and v2 load 8 bytes at a time from X and W and need both on an 8-byte border, where every buffer of the graph is. Anything else
//    goes through one byte-safe kernel with the same bits, a row of X a launch (planar_v2_input_ok()).
//
// 2. Shadow head, for drafts only. A 1-bit or 2-bit copy of output.weight ranks all bands of 16 rows, the best bands are computed
//    again from the real Q8_0 rows, and the argmax of those is the draft. The logits compared are therefore exact; only a band the
//    shadow ranks too low can be missed. The target never reads the shadow, so a miss costs a draft and never changes a token.
//      codes   [bands][K / 256][8 blocks of 32 K][dwords]
//        q1 (Q1_SYM256)  levels {-1, 1} d.         16 dwords a block: dword r, bit 8 k + s, is K = 4 s + k of row r
//        q2 (Q2_SYM128)  levels {-3, -1, 1, 3} d.  32 dwords a block: dword 16 p + r, bits 8 k + 2 s, is K = 4 (4 p + s) + k
//      scales  [bands][K / 256][1 (q1) or 2 (q2) halves][16 rows] FP16 d
//    A level is 2 c - 1 or 2 c - 3 for code c, so a block sum is 2 * dpas(c, x) - sum(x) or 2 * dpas(c, x) - 3 * sum(x).
//
// Pure like nemochonk_ops.hpp: no xe2_gemv.hpp, no gguf.hpp, no environment reads and no host USM. GRF 128, no sub-group shuffle
// or broadcast. Kernels: 2 repack / unpack, 7 GEMV, 7 GEMV + relu2, 7 GDP inputs, 7 for all of those in v2, 1 for X or W off its
// border, 7 alpha + beta, 2 shadow build, 2 scan, 1 select, 2 rescore, 1 argmax = 46.
// Build with -fp-model=precise -ffp-contract=off (scripts/build.sh does).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace b70::nemochonk::q8fast {

inline constexpr int kSg = 16;
inline constexpr size_t kBlockBytes = 34;   // Q8_0: FP16 scale, 32 int8

struct KernelProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<kSg>};
    }
};

// f(0) .. f(N - 1) with compile-time indices, so that small arrays stay in registers.
template <int N, class F> [[clang::always_inline]] inline void repeat(F&& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
        (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

[[clang::always_inline]] inline float half_bits(uint32_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(h)));
}
[[clang::always_inline]] inline float code_lo(uint32_t pair) { return static_cast<float>(static_cast<int8_t>(pair & 0xFFu)); }
[[clang::always_inline]] inline float code_hi(uint32_t pair) { return static_cast<float>(static_cast<int8_t>((pair >> 8) & 0xFFu)); }

// Reads and writes of T in memory that holds objects of another type. Only bytes are copied, so no T is accessed there. The cast tells the
// compiler the alignment of the address, which it needs for one wide load a sub-group: p must be aligned for T, memcpy or not.
template <class T> [[clang::always_inline]] inline T load_as(const void* p) {
    T v;
    std::memcpy(&v, reinterpret_cast<const T*>(p), sizeof(T));
    return v;
}
// load_as() from any address when ALIGNED is false: without the cast the compiler assumes nothing about p.
template <class T, bool ALIGNED> [[clang::always_inline]] inline T load_from(const void* p) {
    if constexpr (ALIGNED) return load_as<T>(p);
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}
template <class T> [[clang::always_inline]] inline void store_as(void* p, const T& v) {
    std::memcpy(reinterpret_cast<T*>(p), &v, sizeof(T));
}
[[clang::always_inline]] inline uint16_t load_u16(const void* p) { return load_as<uint16_t>(p); }
[[clang::always_inline]] inline sycl::uint2 load_u2(const void* p) { return load_as<sycl::uint2>(p); }
[[clang::always_inline]] inline sycl::float2 load_f2(const void* p) { return load_as<sycl::float2>(p); }
[[clang::always_inline]] inline void store_u16(void* p, uint16_t v) { store_as(p, v); }
[[clang::always_inline]] inline void store_u2(void* p, const sycl::uint2& v) { store_as(p, v); }

// mac() of gguf.hpp: acc + a * b, with the same build switches.
[[clang::always_inline]] inline float mac(float acc, float a, float b) {
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return sycl::fma(a, b, acc);
#endif
}

struct NoEmit { void operator()(const sycl::event&) const {} };

// clamped_relu2() of nemochonk_ops.hpp, operation for operation, so that this header stays on its own.
// tests/test_nemochonk_q8_fast_gpu.cpp compares the two.
inline float relu2_pow2(int n) { return sycl::bit_cast<float>(uint32_t(n + 127) << 23); }
inline float relu2_exp(float x) {
    if (!(x < 88.72283f)) return x != x ? x : sycl::bit_cast<float>(0x7F800000u);
    if (x < -103.97208f) return 0.0f;
    const float t = x * 1.44269504088896341f;
    const int n = static_cast<int>(t < 0.0f ? t - 0.5f : t + 0.5f);
    const float fn = static_cast<float>(n);
    const float r = (x - fn * 0.693359375f) - fn * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3333457e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const float y = (p * (r * r) + r) + 1.0f;
    const int a = n / 2;
    return (y * relu2_pow2(a)) * relu2_pow2(n - a);
}
inline float relu2_tanh(float x) {
    const float a = x < 0.0f ? -x : x;
    if (a < 0.625f) {
        const float z = x * x;
        float p = -5.70498872745e-3f;
        p = p * z + 2.06390887954e-2f;
        p = p * z + -5.37397155531e-2f;
        p = p * z + 1.33314422036e-1f;
        p = p * z + -3.33332819422e-1f;
        return (p * z) * x + x;
    }
    const float y = a > 9.1f ? 1.0f : 1.0f - 2.0f / (relu2_exp(a + a) + 1.0f);
    return x < 0.0f ? -y : y;
}
inline float relu2(float x) {
    const float t = x > 0.0f ? 16.0f * relu2_tanh(x * (1.0f / 16.0f)) : 0.0f;
    return t * t;
}

// ---- Planar Q8_0 ---------------------------------------------------------------------------------------------------

inline constexpr size_t q8_bytes(int N, int K) noexcept { return size_t(N) * size_t(K / 32) * kBlockBytes; }

// Whether [a, a + na) and [b, b + nb) share a byte. Only the distance is compared, so no end of a range can wrap around.
inline bool overlap(const void* a, size_t na, const void* b, size_t nb) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < na : x - y < nb;
}
inline bool overlap(const void* a, const void* b, size_t bytes) noexcept { return overlap(a, bytes, b, bytes); }

// Bytes from the first to the last float of `rows` rows of `cols` floats, `stride` >= cols apart: the gaps count, the one behind the last
// row does not. rows >= 1. Neither this nor q8_bytes() overflows for any arguments that are ints.
static_assert(sizeof(size_t) == 8);
inline constexpr size_t rows_bytes(int rows, int stride, int cols) noexcept {
    return (size_t(rows - 1) * size_t(stride) + size_t(cols)) * sizeof(float);
}

// Whether a planar N x K matrix gets the bits launch_gemm() gives the file layout in VerifyScope. See the header.
inline constexpr bool planar_shape_ok(int N, int K) noexcept {
#ifdef B70_XE_LPG
    return (void)N, (void)K, false;   // launch_gemm() runs another lane order there
#else
    return N > 512 && K >= 128 && K % 128 == 0;
#endif
}

struct RepackKernel : KernelProps {
    const uint8_t* src;
    uint8_t* dst;
    int N, K;
    RepackKernel(const uint8_t* s, uint8_t* d, int n, int k) : src(s), dst(d), N(n), K(k) {}
    void operator()(sycl::nd_item<2> it) const {   // one sub-group: four blocks of a row
        const size_t row = it.get_group(0), c = it.get_group(1), lane = it.get_sub_group().get_local_linear_id();
        const size_t nb = size_t(K / 32), first = row * nb + c * 4;
        uint32_t pair[4];
        repeat<4>([&](auto j) {
            pair[j] = load_u16(src + (first + size_t(j)) * kBlockBytes + 2 + lane * 2);
        });
        store_u2(dst + row * size_t(K) + c * 128 + lane * 8, sycl::uint2(pair[0] | (pair[1] << 16), pair[2] | (pair[3] << 16)));
        if (lane < 4) store_u16(dst + size_t(N) * size_t(K) + (first + lane) * 2, load_u16(src + (first + lane) * kBlockBytes));
    }
};

// src: N x K in the file layout. dst: q8_bytes(N, K), not overlapping src.
inline sycl::event launch_planar_repack(sycl::queue& q, const uint8_t* src, uint8_t* dst, int N, int K) {
    if (N < 1 || K < 128 || K % 128 != 0 || !src || !dst || overlap(src, dst, q8_bytes(N, K)))
        throw std::invalid_argument("launch_planar_repack: needs K % 128 == 0 and two buffers that do not overlap (got N=" + std::to_string(N) +
                                    " K=" + std::to_string(K) + ")");
    return q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / 128) * kSg}, {1, size_t(kSg)}), RepackKernel(src, dst, N, K));
}

// The inverse of RepackKernel: every byte of the file layout back in its place.
struct UnpackKernel : KernelProps {
    const uint8_t* src;
    uint8_t* dst;
    int N, K;
    UnpackKernel(const uint8_t* s, uint8_t* d, int n, int k) : src(s), dst(d), N(n), K(k) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t row = it.get_group(0), c = it.get_group(1), lane = it.get_sub_group().get_local_linear_id();
        const size_t nb = size_t(K / 32), first = row * nb + c * 4;
        const sycl::uint2 pairs = load_u2(src + row * size_t(K) + c * 128 + lane * 8);
        repeat<4>([&](auto j) {
            const uint32_t two = int(j) < 2 ? pairs.x() : pairs.y();
            store_u16(dst + (first + size_t(j)) * kBlockBytes + 2 + lane * 2, uint16_t(two >> ((int(j) & 1) * 16)));
        });
        if (lane < 4) store_u16(dst + (first + lane) * kBlockBytes, load_u16(src + size_t(N) * size_t(K) + (first + lane) * 2));
    }
};

// src: a planar N x K matrix. dst: q8_bytes(N, K) in the file layout, not overlapping src.
inline sycl::event launch_planar_unpack(sycl::queue& q, const uint8_t* src, uint8_t* dst, int N, int K) {
    if (N < 1 || K < 128 || K % 128 != 0 || !src || !dst || overlap(src, dst, q8_bytes(N, K)))
        throw std::invalid_argument("launch_planar_unpack: needs K % 128 == 0 and two buffers that do not overlap (got N=" + std::to_string(N) +
                                    " K=" + std::to_string(K) + ")");
    return q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / 128) * kSg}, {1, size_t(kSg)}), UnpackKernel(src, dst, N, K));
}

// sum[r][m] = row[r] . X[m], for a planar matrix. Weights are unpacked once for all rows of X. ALIGNED: X and W are on an 8-byte border.
template <int R, int M, bool ALIGNED = true>
[[clang::always_inline]] inline void planar_dots(const sycl::sub_group& sg, const uint8_t* W, const float* X, int N, int K,
                                                 const size_t (&row)[R], float (&sum)[R][M]) {
    const size_t nb = size_t(K / 32), lane = sg.get_local_linear_id();
    const uint8_t* codes[R];
    const uint8_t* scales[R];
    float acc[R][M];
    repeat<R>([&](auto r) {
        codes[r] = W + row[r] * size_t(K) + lane * 8;
        scales[r] = W + size_t(N) * size_t(K) + row[r] * nb * 2;
        repeat<M>([&](auto m) { acc[r][m] = 0.0f; });
    });
    const int chunks = K / 128;
    for (int c = 0; c < chunks; ++c) {
        sycl::uint2 q[R], s[R];   // every load of the chunk is on its way before the first is used
        repeat<R>([&](auto r) { q[r] = load_from<sycl::uint2, ALIGNED>(codes[r] + size_t(c) * 128); });
        repeat<R>([&](auto r) { s[r] = load_from<sycl::uint2, ALIGNED>(scales[r] + size_t(c) * 8); });
        repeat<4>([&](auto j) {
            constexpr int shift = (int(j) & 1) * 16;
            float x0[M], x1[M];
            repeat<M>([&](auto m) {
                const sycl::float2 xv =
                    load_from<sycl::float2, ALIGNED>(X + size_t(m) * size_t(K) + size_t(c) * 128 + size_t(int(j)) * 32 + lane * 2);
                x0[m] = xv.x();
                x1[m] = xv.y();
            });
            repeat<R>([&](auto r) {
                const uint32_t pair = (int(j) < 2 ? q[r].x() : q[r].y()) >> shift;
                const float d = half_bits((int(j) < 2 ? s[r].x() : s[r].y()) >> shift);
                const float w0 = code_lo(pair);
                const float w1 = code_hi(pair);
                repeat<M>([&](auto m) {
                    acc[r][m] = mac(acc[r][m], d, w0 * x0[m] + w1 * x1[m]);
                });
            });
        });
    }
    repeat<R>([&](auto r) {
        repeat<M>([&](auto m) { sum[r][m] = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()); });
    });
}

// 32 floats x 4 of a row of X in one block read: element j of lane l holds K = 32 j + 2 l (low half) and + 1. p is the same in every lane
// and aligned to 8 bytes, which planar_v2_input_ok() checks before the launch. The uint64_t pointer is only the operand of the block read:
// group_load() hands it to the intrinsic and has no other path for these properties, so no float is accessed as a uint64_t.
[[clang::always_inline]] inline sycl::vec<uint64_t, 4> load_x_block(const sycl::sub_group& sg, const float* p) {
    namespace sx = sycl::ext::oneapi::experimental;
    constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group};
    sycl::vec<uint64_t, 4> v;
    sx::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                           reinterpret_cast<const uint64_t*>(p)), v, striped);
    return v;
}

// Two 32-bit words that stay two: read as one 64-bit integer, the compiler shifts 64-bit registers to get the codes out.
struct Words { uint32_t w[2]; };
[[clang::always_inline]] inline Words load_words(const void* p) {
    const sycl::float2 v = load_f2(p);
    return {{sycl::bit_cast<uint32_t>(v.x()), sycl::bit_cast<uint32_t>(v.y())}};
}
// Byte i of w as a signed code. Two shifts and a conversion; a cast to int8_t compiles to a chain of byte moves.
template <int I> [[clang::always_inline]] inline float code_at(uint32_t w) {
    return static_cast<float>(static_cast<int32_t>(w << (24 - 8 * I)) >> 24);
}

// planar_dots() from the v2 loop, bit for bit: every lane adds the same products in the same order.
template <int R, int M>
[[clang::always_inline]] inline void planar_dots_v2(const sycl::sub_group& sg, const uint8_t* W, const float* X, int N, int K,
                                                    const size_t (&row)[R], float (&sum)[R][M]) {
    struct Weights { Words code[R], scale[R]; };   // 128 K of the matrix rows
    struct Inputs { sycl::vec<uint64_t, 4> x[M]; };
    const size_t nb = size_t(K / 32), lane = sg.get_local_linear_id();
    const uint8_t* codes[R];
    const uint8_t* scales[R];
    float acc[R][M];
    repeat<R>([&](auto r) {
        codes[r] = W + row[r] * size_t(K) + lane * 8;
        scales[r] = W + size_t(N) * size_t(K) + row[r] * nb * 2;
        repeat<M>([&](auto m) { acc[r][m] = 0.0f; });
    });
    const auto fetch = [&](int c, Weights& w, Inputs& in) __attribute__((always_inline)) {
        repeat<R>([&](auto r) { w.code[r] = load_words(codes[r] + size_t(c) * 128); });
        repeat<R>([&](auto r) { w.scale[r] = load_words(scales[r] + size_t(c) * 8); });
        repeat<M>([&](auto m) { in.x[m] = load_x_block(sg, X + size_t(m) * size_t(K) + size_t(c) * 128); });
    };
    const auto add = [&](const Weights& w, const Inputs& in) __attribute__((always_inline)) {
        repeat<4>([&](auto j) {
            constexpr int word = int(j) / 2, half = int(j) & 1;
            float x0[M], x1[M];
            repeat<M>([&](auto m) {
                const auto xv = sycl::bit_cast<sycl::vec<float, 2>>(uint64_t(in.x[m][int(j)]));
                x0[m] = xv[0];
                x1[m] = xv[1];
            });
            repeat<R>([&](auto r) {
                const float d = half_bits(w.scale[r].w[word] >> (half * 16));
                const float w0 = code_at<half * 2>(w.code[r].w[word]);
                const float w1 = code_at<half * 2 + 1>(w.code[r].w[word]);
                repeat<M>([&](auto m) { acc[r][m] = mac(acc[r][m], d, w0 * x0[m] + w1 * x1[m]); });
            });
        });
    };
    const int chunks = K / 128;
    if constexpr (M <= 4) {
        // a and b take turns, so nothing is copied out of a register that a load still has to fill.
        Weights wa, wb;
        Inputs xa, xb;
        fetch(0, wa, xa);
        int c = 0;
        for (; c + 1 < chunks; c += 2) {
            fetch(c + 1, wb, xb);
            add(wa, xa);
            fetch(c + 2 < chunks ? c + 2 : c + 1, wa, xa);   // behind the last chunk: one that is mapped, and is not used
            add(wb, xb);
        }
        if (c < chunks) add(wa, xa);
    } else {   // two chunks of X do not fit the registers
        for (int c = 0; c < chunks; ++c) {
            Weights w;
            Inputs in;
            fetch(c, w, in);
            add(w, in);
        }
    }
    repeat<R>([&](auto r) {
        repeat<M>([&](auto m) { sum[r][m] = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()); });
    });
}

// The same sums from the file layout: the loop of GemvMRKernel<GGML_Q8_0>.
template <int R>
[[clang::always_inline]] inline void raw_dots(const sycl::sub_group& sg, const uint8_t* W, const float* X, int K,
                                              const size_t (&row)[R], float (&sum)[R][1]) {
    const int nb = K / 32;
    const size_t lane = sg.get_local_linear_id();
    float acc[R];
    repeat<R>([&](auto r) { acc[r] = 0.0f; });
    for (int b = 0; b < nb; ++b) {
        const sycl::float2 xv = load_f2(X + size_t(b) * 32 + lane * 2);
        repeat<R>([&](auto r) {
            const uint8_t* blk = W + (row[r] * size_t(nb) + size_t(b)) * kBlockBytes;
            const float d = half_bits(load_u16(blk));
            const uint32_t pair = load_u16(blk + 2 + lane * 2);
            acc[r] = mac(acc[r], d, code_lo(pair) * xv.x() + code_hi(pair) * xv.y());
        });
    }
    repeat<R>([&](auto r) { sum[r][0] = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>()); });
}

// One sub-group: rows [row0, row0 + R) of a planar matrix times M rows of X.
template <int R, int M, bool RELU2>
[[clang::always_inline]] inline void planar_rows(const sycl::sub_group& sg, const uint8_t* W, const float* X, float* Y, size_t ldY, int N,
                                                 int K, size_t row0) {
    const size_t rows = size_t(N);
    if (row0 >= rows) return;
    size_t row[R];
    repeat<R>([&](auto r) { row[r] = row0 + size_t(r) < rows ? row0 + size_t(r) : row0; });
    float sum[R][M];
    planar_dots<R, M>(sg, W, X, N, K, row, sum);
    if (sg.get_local_linear_id() != 0) return;
    repeat<R>([&](auto r) {
        if (row0 + size_t(r) < rows)
            repeat<M>([&](auto m) {
                const float y = sum[r][m] + 0.0f;
                Y[size_t(m) * ldY + row0 + size_t(r)] = RELU2 ? relu2(y) : y;
            });
    });
}

// RELU2: Y holds relu2() of the products, the bits of a launch_relu2() afterwards.
template <int R, int M, bool RELU2 = false> struct PlanarGemvKernel : KernelProps {
    static constexpr int kGroupSgs = 8, kGroupRows = kGroupSgs * R;
    const uint8_t* W;
    const float* X;
    float* Y;
    size_t ldY;
    int N, K;
    PlanarGemvKernel(const uint8_t* w, const float* x, float* y, size_t ld, int n, int k) : W(w), X(x), Y(y), ldY(ld), N(n), K(k) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        planar_rows<R, M, RELU2>(sg, W, X, Y, ldY, N, K, it.get_group(0) * size_t(kGroupRows) + sg.get_group_linear_id() * size_t(R));
    }
};

struct PlanarPart { const uint8_t* W; int N; };   // planar, N x K

// v2 of PlanarGemvKernel and PlanarQkvgKernel in one: up to four matrices over the same X, each with its own output and pitch, and relu2()
// or not. A work-group belongs to one matrix; one without rows has no groups. ALIGNED = false: the loop of V1 with byte-safe loads, for X or
// W off an 8-byte border.
template <int R, int M, bool ALIGNED = true> struct PlanarV2Kernel : KernelProps {
    static constexpr int kGroupSgs = 8, kGroupRows = kGroupSgs * R;
    struct Out { float* Y; size_t ldY; };
    PlanarPart a, b, c, d;
    Out ya, yb, yc, yd;
    const float* X;
    int K;
    bool squared;   // relu2()
    static constexpr size_t groups(int N) { return (size_t(N) + kGroupRows - 1) / kGroupRows; }
    PlanarV2Kernel(const PlanarPart& p0, const Out& y0, const PlanarPart& p1, const Out& y1, const PlanarPart& p2, const Out& y2,
                   const PlanarPart& p3, const Out& y3, const float* x, int k, bool relu)
        : a(p0), b(p1), c(p2), d(p3), ya(y0), yb(y1), yc(y2), yd(y3), X(x), K(k), squared(relu) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t g0 = groups(a.N), g1 = g0 + groups(b.N), g2 = g1 + groups(c.N), g = it.get_group(0);
        const int part = g < g0 ? 0 : g < g1 ? 1 : g < g2 ? 2 : 3;
        const uint8_t* W = part == 0 ? a.W : part == 1 ? b.W : part == 2 ? c.W : d.W;
        const size_t rows = size_t(part == 0 ? a.N : part == 1 ? b.N : part == 2 ? c.N : d.N);
        const size_t first = part == 0 ? 0 : part == 1 ? g0 : part == 2 ? g1 : g2;
        const size_t row0 = (g - first) * size_t(kGroupRows) + sg.get_group_linear_id() * size_t(R);
        if (row0 >= rows) return;
        size_t row[R];
        repeat<R>([&](auto r) { row[r] = row0 + size_t(r) < rows ? row0 + size_t(r) : row0; });
        float sum[R][M];
        if constexpr (ALIGNED) planar_dots_v2<R, M>(sg, W, X, int(rows), K, row, sum);
        else                   planar_dots<R, M, false>(sg, W, X, int(rows), K, row, sum);
        if (sg.get_local_linear_id() != 0) return;
        float* Y = part == 0 ? ya.Y : part == 1 ? yb.Y : part == 2 ? yc.Y : yd.Y;
        const size_t ldY = part == 0 ? ya.ldY : part == 1 ? yb.ldY : part == 2 ? yc.ldY : yd.ldY;
        repeat<R>([&](auto r) {
            if (row0 + size_t(r) < rows)
                repeat<M>([&](auto m) {
                    const float y = sum[r][m] + 0.0f;
                    Y[size_t(m) * ldY + row0 + size_t(r)] = squared ? relu2(y) : y;
                });
        });
    }
};

inline bool on_8_bytes(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0; }

// Whether v2, and V1 as well, can read this X and this planar W. K % 128 == 0 puts every row, chunk and scale on a border with the first.
// Every buffer of the graph is; from another address the launches below take PlanarV2Kernel<1, 1, false>, which has the same bits.
inline bool planar_v2_input_ok(const float* X, const uint8_t* W) noexcept { return on_8_bytes(X) && on_8_bytes(W); }

// Rows of X in one pass over the weights, at most `cap` (1..8): 8, 4, or what is left. The chunks of launch_gemm() in VerifyScope are 8
// wide too.
inline constexpr int planar_chunk(int rows, int cap = 8) noexcept {
    const int n = rows < cap ? rows : cap < 1 ? 1 : cap;
    return n >= 8 ? 8 : n == 7 ? 4 : n;
}

// go<R, M>() for a pass of M rows, M in {1 .. 6, 8}. Two matrix rows a sub-group while the registers hold them.
template <class Go> inline sycl::event planar_dispatch(int M, Go&& go) {
    switch (M) {
        case 1: return go.template operator()<2, 1>();
        case 2: return go.template operator()<2, 2>();
        case 3: return go.template operator()<2, 3>();
        case 4: return go.template operator()<2, 4>();
        case 5: return go.template operator()<1, 5>();
        case 6: return go.template operator()<1, 6>();
        case 8: return go.template operator()<1, 8>();
        default: throw std::invalid_argument("planar pass: M must be 1..6 or 8 (got " + std::to_string(M) + ")");
    }
}

// The same for v2: two matrix rows a sub-group up to M = 6.
template <class Go> inline sycl::event planar_dispatch_v2(int M, Go&& go) {
    switch (M) {
        case 1: return go.template operator()<2, 1>();
        case 2: return go.template operator()<2, 2>();
        case 3: return go.template operator()<2, 3>();
        case 4: return go.template operator()<2, 4>();
        case 5: return go.template operator()<2, 5>();
        case 6: return go.template operator()<2, 6>();
        case 8: return go.template operator()<1, 8>();
        default: throw std::invalid_argument("planar v2 pass: M must be 1..6 or 8 (got " + std::to_string(M) + ")");
    }
}

template <bool RELU2 = false>
inline sycl::event launch_planar_pass(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M, size_t ldY,
                                      bool v2 = false) {
    const auto go_v2 = [&]<int R, int MB, bool ALIGNED = true>() {
        using Kernel = PlanarV2Kernel<R, MB, ALIGNED>;
        constexpr size_t wg = size_t(Kernel::kGroupSgs) * kSg;
        const PlanarPart none{nullptr, 0};
        return q.parallel_for(sycl::nd_range<1>(Kernel::groups(N) * wg, wg),
                              Kernel({W, N}, {Y, ldY}, none, {}, none, {}, none, {}, X, K, RELU2));
    };
    if (!planar_v2_input_ok(X, W)) {
        if (M != 1) throw std::invalid_argument("planar pass: X or W is off its 8-byte border, which takes one row a pass");
        return go_v2.template operator()<1, 1, false>();
    }
    if (v2) return planar_dispatch_v2(M, go_v2);
    return planar_dispatch(M, [&]<int R, int MB>() {
        using Kernel = PlanarGemvKernel<R, MB, RELU2>;
        constexpr size_t wg = size_t(Kernel::kGroupSgs) * kSg;
        const size_t groups = (size_t(N) + Kernel::kGroupRows - 1) / Kernel::kGroupRows;
        return q.parallel_for(sycl::nd_range<1>(groups * wg, wg), Kernel(W, X, Y, ldY, N, K));
    });
}

// Y[m * ldY + n] = W[n] . X[m] for any M >= 1, or relu2() of it. W is planar, X is [M][K]. ldY = 0 stands for N; a larger one leaves the
// floats between the rows alone. chunk_cap: most rows of X in a launch (B70_VERIFY_CHUNK). emit(event) is called for every launch.
// v2: the kernels of Wave-NC7, with the same bits. Without it, those of NC6. X or W off an 8-byte border: a launch per row of X.
// Neither X nor W may share a byte with Y, nor lie between its rows: work-groups read them while others write.
template <bool RELU2 = false, class Emit = NoEmit>
inline void launch_planar_gemm(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M, int ldY = 0,
                               int chunk_cap = 8, const Emit& emit = {}, bool v2 = false) {
    if (N < 1 || K < 128 || K % 128 != 0 || M < 1 || (ldY != 0 && ldY < N) || chunk_cap < 1 || !W || !X || !Y)
        throw std::invalid_argument("launch_planar_gemm: null pointer or unsupported N=" + std::to_string(N) + " K=" + std::to_string(K) + " M=" +
                                    std::to_string(M) + " ldY=" + std::to_string(ldY) + " chunk_cap=" + std::to_string(chunk_cap));
    const size_t stride = size_t(ldY > 0 ? ldY : N), y_bytes = rows_bytes(M, ldY > 0 ? ldY : N, N);
    if (overlap(X, rows_bytes(M, K, K), Y, y_bytes)) throw std::invalid_argument("launch_planar_gemm: X and Y overlap");
    if (overlap(W, q8_bytes(N, K), Y, y_bytes)) throw std::invalid_argument("launch_planar_gemm: W and Y overlap");
    if (!planar_v2_input_ok(X, W)) chunk_cap = 1;
    for (int m = 0, rows; m < M; m += rows) {
        rows = planar_chunk(M - m, chunk_cap);
        emit(launch_planar_pass<RELU2>(q, W, X + size_t(m) * size_t(K), Y + size_t(m) * stride, N, K, rows, stride, v2));
    }
}

// ---- GDP inputs in one launch --------------------------------------------------------------------------------------

// Four matrices over the same X. A work-group belongs to one of them, so a row takes the arithmetic of PlanarGemvKernel.
template <int R, int M> struct PlanarQkvgKernel : KernelProps {
    static constexpr int kGroupSgs = 8, kGroupRows = kGroupSgs * R;
    PlanarPart a, b, c, d;
    const float* X;
    float *Y, *G;
    size_t ldY;
    int K;
    static constexpr size_t groups(int N) { return (size_t(N) + kGroupRows - 1) / kGroupRows; }
    PlanarQkvgKernel(const PlanarPart& q, const PlanarPart& k, const PlanarPart& v, const PlanarPart& g, const float* x, float* y, size_t ld,
                     float* gate, int K_) : a(q), b(k), c(v), d(g), X(x), Y(y), G(gate), ldY(ld), K(K_) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t g0 = groups(a.N), g1 = g0 + groups(b.N), g2 = g1 + groups(c.N), g = it.get_group(0);
        const int part = g < g0 ? 0 : g < g1 ? 1 : g < g2 ? 2 : 3;
        const uint8_t* W = part == 0 ? a.W : part == 1 ? b.W : part == 2 ? c.W : d.W;
        const int N = part == 0 ? a.N : part == 1 ? b.N : part == 2 ? c.N : d.N;
        const size_t first = part == 0 ? 0 : part == 1 ? g0 : part == 2 ? g1 : g2;
        float* out = part == 0 ? Y : part == 1 ? Y + a.N : part == 2 ? Y + a.N + b.N : G;
        planar_rows<R, M, false>(sg, W, X, out, part == 3 ? size_t(d.N) : ldY, N, K,
                                 (g - first) * size_t(kGroupRows) + sg.get_group_linear_id() * size_t(R));
    }
};

// Y [M][ldY] = [q . X | k . X | v . X] and G [M][g.N] = g . X: the bits of four launch_planar_gemm() with one launch a pass.
// Y and G may share no byte with each other, with X or with a matrix, nor may any of those lie between the rows of Y.
template <class Emit = NoEmit>
inline void launch_planar_qkvg(sycl::queue& q, const PlanarPart& wq, const PlanarPart& wk, const PlanarPart& wv, const PlanarPart& wg,
                               const float* X, float* Y, int ldY, float* G, int K, int M, int chunk_cap = 8, const Emit& emit = {},
                               bool v2 = false) {
    if (wq.N < 1 || wk.N < 1 || wv.N < 1 || wg.N < 1 || K < 128 || K % 128 != 0 || M < 1 || chunk_cap < 1 ||
        int64_t(ldY) < int64_t(wq.N) + wk.N + wv.N || !wq.W || !wk.W || !wv.W || !wg.W || !X || !Y || !G)
        throw std::invalid_argument("launch_planar_qkvg: null pointer or unsupported K=" + std::to_string(K) + " M=" + std::to_string(M) + " ldY=" +
                                    std::to_string(ldY));
    const size_t x_bytes = rows_bytes(M, K, K), y_bytes = rows_bytes(M, ldY, wq.N + wk.N + wv.N), g_bytes = rows_bytes(M, wg.N, wg.N);
    if (overlap(Y, y_bytes, G, g_bytes)) throw std::invalid_argument("launch_planar_qkvg: Y and G overlap");
    if (overlap(X, x_bytes, Y, y_bytes) || overlap(X, x_bytes, G, g_bytes))
        throw std::invalid_argument("launch_planar_qkvg: X and an output overlap");
    bool aligned = true;
    for (const PlanarPart* w : {&wq, &wk, &wv, &wg}) {
        if (overlap(w->W, q8_bytes(w->N, K), Y, y_bytes) || overlap(w->W, q8_bytes(w->N, K), G, g_bytes))
            throw std::invalid_argument("launch_planar_qkvg: a matrix and an output overlap");
        aligned = aligned && planar_v2_input_ok(X, w->W);
    }
    if (!aligned) chunk_cap = 1;
    for (int m = 0, rows; m < M; m += rows) {
        rows = planar_chunk(M - m, chunk_cap);
        const auto go_v2 = [&]<int R, int MB, bool ALIGNED = true>() {
            using Kernel = PlanarV2Kernel<R, MB, ALIGNED>;
            constexpr size_t local = size_t(Kernel::kGroupSgs) * kSg;
            const size_t n = Kernel::groups(wq.N) + Kernel::groups(wk.N) + Kernel::groups(wv.N) + Kernel::groups(wg.N);
            float* y = Y + size_t(m) * size_t(ldY);
            const size_t pitch = size_t(ldY);
            return q.parallel_for(sycl::nd_range<1>(n * local, local),
                                  Kernel(wq, {y, pitch}, wk, {y + wq.N, pitch}, wv, {y + wq.N + wk.N, pitch}, wg,
                                         {G + size_t(m) * size_t(wg.N), size_t(wg.N)}, X + size_t(m) * size_t(K), K, false));
        };
        if (!aligned || v2) {
            emit(aligned ? planar_dispatch_v2(rows, go_v2) : go_v2.template operator()<1, 1, false>());
            continue;
        }
        emit(planar_dispatch(rows, [&]<int R, int MB>() {
            using Kernel = PlanarQkvgKernel<R, MB>;
            constexpr size_t local = size_t(Kernel::kGroupSgs) * kSg;
            const size_t n = Kernel::groups(wq.N) + Kernel::groups(wk.N) + Kernel::groups(wv.N) + Kernel::groups(wg.N);
            return q.parallel_for(sycl::nd_range<1>(n * local, local),
                                  Kernel(wq, wk, wv, wg, X + size_t(m) * size_t(K), Y + size_t(m) * size_t(ldY), size_t(ldY),
                                         G + size_t(m) * size_t(wg.N), K));
        }));
    }
}

// ---- Two small matrices in the file layout, one launch -------------------------------------------------------------

// The bits of launch_gemv_kpar<GGML_Q8_0>() for N <= 128 (xe2_gemv.hpp): a work-group of 16 sub-groups per row, sub-group s adds blocks
// s, s + 16, ..., lane l holds K = l and l + 16; the sub-group sums meet in SLM and one sub-group reduces them.
template <int M> struct Q8KparPairKernel : KernelProps {
    static constexpr int kSgs = 16;
    const uint8_t *A, *B;
    const float* X;
    float *Ya, *Yb;
    int Na, Nb, K;
    sycl::local_accessor<float, 1> slm;
    Q8KparPairKernel(const uint8_t* a, const uint8_t* b, const float* x, float* ya, float* yb, int na, int nb, int k,
                     const sycl::local_accessor<float, 1>& l) : A(a), B(b), X(x), Ya(ya), Yb(yb), Na(na), Nb(nb), K(k), slm(l) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0)), s = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id()), nb = K / 32;
        const bool first = g < Na;
        const int row = first ? g : g - Na, N = first ? Na : Nb;
        const uint8_t* W = (first ? A : B) + size_t(row) * size_t(nb) * kBlockBytes;
        float acc[M];
        repeat<M>([&](auto m) { acc[m] = 0.0f; });
        for (int b = s; b < nb; b += kSgs) {
            const uint8_t* blk = W + size_t(b) * kBlockBytes;
            const float d = half_bits(load_u16(blk));
            const float w0 = static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            const float w1 = static_cast<float>(static_cast<int8_t>(blk[18 + lane]));
            repeat<M>([&](auto m) {
                const float* x = X + size_t(m) * size_t(K) + size_t(b) * 32 + size_t(lane);
                acc[m] = mac(acc[m], d, w0 * x[0] + w1 * x[16]);
            });
        }
        repeat<M>([&](auto m) {
            const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) slm[int(m) * kSgs + s] = sum;
        });
        sycl::group_barrier(it.get_group());
        if (s != 0) return;
        float* Y = first ? Ya : Yb;
        repeat<M>([&](auto m) {
            const float v = slm[int(m) * kSgs + lane];
            const float sum = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = sum + 0.0f;
        });
    }
};
inline constexpr bool kpar_pair_shape_ok(int Na, int Nb, int K) noexcept {   // where launch_gemm() takes the 16-sub-group kernel
#ifdef B70_XE_LPG
    return (void)Na, (void)Nb, (void)K, false;
#else
    return Na >= 1 && Na <= 128 && Nb >= 1 && Nb <= 128 && K >= 512 && K % 32 == 0;
#endif
}

// Ya [M][Na] = A . X and Yb [M][Nb] = B . X. A and B in the file layout.
template <class Emit = NoEmit>
inline void launch_q8_kpar_pair(sycl::queue& q, const uint8_t* A, int Na, const uint8_t* B, int Nb, const float* X, float* Ya, float* Yb,
                                int K, int M, int chunk_cap = 8, const Emit& emit = {}) {
    if (!kpar_pair_shape_ok(Na, Nb, K) || M < 1 || chunk_cap < 1 || !A || !B || !X || !Ya || !Yb)
        throw std::invalid_argument("launch_q8_kpar_pair: null pointer or unsupported N=" + std::to_string(Na) + "+" + std::to_string(Nb) + " K=" +
                                    std::to_string(K) + " M=" + std::to_string(M));
    for (int m = 0, rows; m < M; m += rows) {
        rows = planar_chunk(M - m, chunk_cap);
        emit(planar_dispatch(rows, [&]<int, int MB>() {
            using Kernel = Q8KparPairKernel<MB>;
            constexpr size_t local = size_t(Kernel::kSgs) * kSg;
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> slm(size_t(MB) * Kernel::kSgs, h);
                h.parallel_for(sycl::nd_range<1>(size_t(Na + Nb) * local, local),
                               Kernel(A, B, X + size_t(m) * size_t(K), Ya + size_t(m) * size_t(Na), Yb + size_t(m) * size_t(Nb), Na, Nb, K, slm));
            });
        }));
    }
}

// ---- Shadow head ---------------------------------------------------------------------------------------------------

enum class Shadow : int { off = 0, q2 = 1, q1 = 2 };
inline constexpr int kBandRows = 16, kMaxKeep = 64;

inline constexpr int shadow_keep(Shadow m) noexcept { return m == Shadow::q1 ? 64 : 48; }   // bands computed exactly
inline constexpr size_t shadow_tile_dwords(Shadow m) noexcept { return m == Shadow::q1 ? 128 : 256; }   // 16 rows x 256 K
inline constexpr size_t shadow_tile_scales(Shadow m) noexcept { return m == Shadow::q1 ? 16 : 32; }
inline constexpr bool shadow_shape_ok(Shadow m, int N, int K) noexcept {
#ifdef B70_XE_LPG
    return (void)m, (void)N, (void)K, false;   // no DPAS
#else
    return (m == Shadow::q1 || m == Shadow::q2) && K >= 256 && K % 256 == 0 && N % kBandRows == 0 &&
           N / kBandRows >= shadow_keep(m) && N / kBandRows <= 65536;
#endif
}
inline constexpr size_t shadow_scales_at(Shadow m, int N, int K) noexcept {
    return (size_t(N / kBandRows) * size_t(K / 256) * shadow_tile_dwords(m) * 4 + 255) / 256 * 256;
}
inline constexpr size_t shadow_bytes(Shadow m, int N, int K) noexcept {
    return shadow_scales_at(m, N, K) + size_t(N / kBandRows) * size_t(K / 256) * shadow_tile_scales(m) * 2;
}
static_assert(shadow_bytes(Shadow::q1, 262144, 3072) == size_t(102) << 20 && shadow_bytes(Shadow::q2, 262144, 3072) == size_t(204) << 20);

// The float scratch of one draft: the best score of every band at 0, the exact logits of the bands kept at `logits`; `floats` in all.
// The numbers of the bands kept are uint32_t and have a buffer of their own.
struct ShadowScratch { size_t logits, floats; };
inline constexpr ShadowScratch shadow_scratch(int N) noexcept {
    const size_t logits = (size_t(N / kBandRows) + 15) / 16 * 16;
    return {logits, logits + size_t(kMaxKeep) * kBandRows};
}

// What the scan makes of an activation that is not a number or huge: NaN counts as 0, and everything else is cut to +-kScanMax. That is
// small enough for a finite score (at most 3 * 65504 * K * kScanMax), and 1 / kScanMax is a normal float.
inline constexpr float kScanMax = 1e28f;

// 256 K of one row per work-item. d is the least-squares scale of the levels: for q1 mean |w|, for q2 from Lloyd-Max of a Gaussian and two
// rounds of assigning levels and solving for d.
template <bool IS_Q2> struct ShadowBuildKernel : KernelProps {
    static constexpr Shadow kMode = IS_Q2 ? Shadow::q2 : Shadow::q1;
    const uint8_t* W;   // file layout
    uint32_t* codes;
    uint16_t* scales;
    int K;
    ShadowBuildKernel(const uint8_t* w, uint32_t* c, uint16_t* s, int k) : W(w), codes(c), scales(s), K(k) {}

    // f(k, weight) for the 32 K of a block.
    template <class F> [[clang::always_inline]] static void weights(const uint8_t* blk, F&& f) {
        const float d = half_bits(load_u16(blk));
        for (int k = 0; k < 32; ++k) f(k, d * static_cast<float>(static_cast<int8_t>(blk[2 + k])));
    }
    static uint16_t to_half(float d) {
        return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(d >= 0.0f ? sycl::fmin(d, 65504.0f) : 0.0f));   // NaN becomes 0
    }
    void operator()(sycl::nd_item<2> it) const {
        const size_t row = it.get_global_id(0), g = it.get_global_id(1), groups = size_t(K / 256);
        const size_t tile = (row / kBandRows) * groups + g, r = row % kBandRows;
        const uint8_t* blk = W + (row * groups + g) * 8 * kBlockBytes;
        uint32_t* out = codes + tile * shadow_tile_dwords(kMode);
        uint16_t* scale = scales + tile * shadow_tile_scales(kMode);
        if constexpr (IS_Q2) {
            for (int half = 0; half < 2; ++half) {
                const uint8_t* first = blk + size_t(half) * 4 * kBlockBytes;
                float sq = 0.0f;
                for (int b = 0; b < 4; ++b) weights(first + size_t(b) * kBlockBytes, [&](int, float w) { sq += w * w; });
                float d = sycl::sqrt(sq * (1.0f / 128.0f)) * 0.4528f;
                for (int round = 0; round < 2; ++round) {
                    const float cut = 2.0f * d;
                    float num = 0.0f, den = 0.0f;
                    for (int b = 0; b < 4; ++b)
                        weights(first + size_t(b) * kBlockBytes, [&](int, float w) {
                            const float a = sycl::fabs(w);
                            num += a > cut ? 3.0f * a : a;
                            den += a > cut ? 9.0f : 1.0f;
                        });
                    d = num / den;
                }
                const uint16_t bits = to_half(d);
                const float cut = 2.0f * half_bits(bits);
                scale[size_t(half) * 16 + r] = bits;
                for (int b = 0; b < 4; ++b) {
                    uint32_t word0 = 0, word1 = 0;
                    weights(first + size_t(b) * kBlockBytes, [&](int k, float w) {
                        const uint32_t c = w >= cut ? 3u : w >= 0.0f ? 2u : w >= -cut ? 1u : 0u;
                        const uint32_t at = c << (8 * (k & 3) + 2 * ((k >> 2) & 3));
                        if (k < 16) word0 |= at;
                        else        word1 |= at;
                    });
                    uint32_t* block = out + size_t(half * 4 + b) * 32;
                    block[r] = word0;
                    block[16 + r] = word1;
                }
            }
        } else {
            float sum = 0.0f;
            for (int b = 0; b < 8; ++b) {
                uint32_t word = 0;
                weights(blk + size_t(b) * kBlockBytes, [&](int k, float w) {
                    sum += sycl::fabs(w);
                    word |= (w >= 0.0f ? 1u : 0u) << (8 * (k & 3) + (k >> 2));
                });
                out[size_t(b) * 16 + r] = word;
            }
            scale[r] = to_half(sum * (1.0f / 256.0f));
        }
    }
};

// W: the head in the FILE layout, so build the shadow before launch_planar_repack() replaces it. shadow: shadow_bytes(), 64-byte aligned.
inline sycl::event launch_shadow_build(sycl::queue& q, Shadow mode, const uint8_t* W, uint8_t* shadow, int N, int K) {
    if (!shadow_shape_ok(mode, N, K) || !W || !shadow || (reinterpret_cast<uintptr_t>(shadow) & 63u))
        throw std::invalid_argument("launch_shadow_build: unsupported N=" + std::to_string(N) + " K=" + std::to_string(K));
    const auto go = [&]<bool IS_Q2>() {
        return q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / 256)}, {size_t(kBandRows), 1}),
                              ShadowBuildKernel<IS_Q2>(W, reinterpret_cast<uint32_t*>(shadow),
                                                       reinterpret_cast<uint16_t*>(shadow + shadow_scales_at(mode, N, K)), K));
    };
    return mode == Shadow::q2 ? go.template operator()<true>() : go.template operator()<false>();
}

#ifndef B70_XE_LPG
// best[band] = the largest shadow score of its 16 rows. One thread a band; its codes are one run of memory. Every thread rounds x to int8
// for itself (one scale per 256 K): 12 KiB out of L1 cost less than another launch.
template <bool IS_Q2> struct ShadowScanKernel {
    static constexpr Shadow kMode = IS_Q2 ? Shadow::q2 : Shadow::q1;
    static constexpr int kGroup = 8;
    const uint32_t* codes;
    const uint16_t* scales;
    const float* x;
    float* best;
    int bands, groups;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al64 = es::properties{es::alignment<64>};
        constexpr auto al32 = es::properties{es::alignment<32>};
        constexpr int kHalves = IS_Q2 ? 2 : 1, kBlocks = 8 / kHalves, kWords = IS_Q2 ? 32 : 16;   // per half; dwords per block of 32 K
        const size_t band = it.get_global_id(0);
        if (band >= size_t(bands)) return;
        es::simd<float, 16> acc = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < groups; ++g) {
            const size_t tile = band * size_t(groups) + size_t(g);
            es::simd<uint32_t, kBlocks * kWords> c[kHalves];
            #pragma unroll
            for (int h = 0; h < kHalves; ++h)
                #pragma unroll
                for (int i = 0; i < kBlocks * kWords; i += 64)
                    c[h].template select<64, 1>(i) =
                        es::block_load<uint32_t, 64>(codes + tile * shadow_tile_dwords(kMode) + h * kBlocks * kWords + i, al64);

            es::simd<float, 256> v;
            #pragma unroll
            for (int i = 0; i < 256; i += 64) {
                es::simd<float, 64> part = es::block_load<float, 64>(x + size_t(g) * 256 + i, al64);
                const es::simd<uint32_t, 64> size = es::simd<uint32_t, 64>(part.template bit_cast_view<uint32_t>()) & 0x7FFFFFFFu;
                part.merge(es::simd<float, 64>(0.0f), size > 0x7F800000u);   // NaN, before anything compares or converts it
                part.merge(es::simd<float, 64>(kScanMax), part > kScanMax);
                part.merge(es::simd<float, 64>(-kScanMax), part < -kScanMax);
                v.template select<64, 1>(i) = part;
            }
            const float top = es::hmax<float>(es::simd<float, 256>(es::abs(v)));
            const es::simd<float, 1> inverse = es::inv(es::simd<float, 1>(top));
            const float up = top > 1e-30f ? 127.0f * float(inverse[0]) : 0.0f, down = top * (1.0f / 127.0f);
            es::simd<int16_t, 256> q = es::rnde<float>(es::simd<float, 256>(v * up));
            es::simd<int8_t, 256> x8 = q;

            #pragma unroll
            for (int h = 0; h < kHalves; ++h) {
                es::simd<int32_t, 16> s = 0;
                #pragma unroll
                for (int b = 0; b < kBlocks; ++b) {
                    es::simd<uint32_t, 128> u;   // the codes of 16 rows x 32 K as bytes: dword 16 s + row holds K = 4 s .. 4 s + 3
                    #pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4) {
                        if constexpr (IS_Q2)
                            u.template select<16, 1>(k4 * 16) =
                                (c[h].template select<16, 1>(b * 32 + k4 / 4 * 16) >> uint32_t(k4 % 4 * 2)) & 0x03030303u;
                        else
                            u.template select<16, 1>(k4 * 16) = (c[h].template select<16, 1>(b * 16) >> uint32_t(k4)) & 0x01010101u;
                    }
                    s = es::xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(
                        s, es::simd<int8_t, 512>(u.template bit_cast_view<int8_t>()),
                        es::simd<int8_t, 32>(x8.template select<32, 1>((h * kBlocks + b) * 32)));
                }
                es::simd<int16_t, kBlocks * 32> part = q.template select<kBlocks * 32, 1>(h * kBlocks * 32);
                const int32_t offset = es::reduce<int32_t>(part, std::plus<>()) * (IS_Q2 ? 3 : 1);
                es::simd<uint16_t, 16> bits = es::block_load<uint16_t, 16>(scales + tile * shadow_tile_scales(kMode) + h * 16, al32);
                const es::simd<float, 16> d = es::simd<sycl::half, 16>(bits.template bit_cast_view<sycl::half>());
                const es::simd<float, 16> level = es::simd<int32_t, 16>(s * 2 - offset);
                acc += level * d * down;
            }
        }
        es::block_store<float, 1>(best + band, es::simd<float, 1>(es::hmax<float>(acc)), es::properties{es::alignment<4>});
    }
};
#endif

// Unsigned order of floats; NaN comes last, and -0 equals +0.
inline uint32_t score_order(float v) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
// 48 bits, all different: by score, and the lower band first where scores are equal.
inline uint64_t band_key(float score, uint32_t band) { return (uint64_t(score_order(score)) << 16) | (0xFFFFu - band); }

// kept[0, keep) = the `keep` bands with the largest keys, in any order. A radix search for the smallest key kept, 8 bits a round from the top;
// it ends when a bin border is the border. One work-group.
struct ShadowSelectKernel : KernelProps {
    static constexpr int kGroup = 256, kSlm = 256 + 16 + 4;   // histogram, sums of 16 bins, {bin, wanted, inside, kept so far}
    const float* best;
    uint32_t* kept;
    int bands, keep;
    sycl::local_accessor<uint32_t, 1> slm;
    ShadowSelectKernel(const float* b, uint32_t* k, int n, int want, const sycl::local_accessor<uint32_t, 1>& l)
        : best(b), kept(k), bands(n), keep(want), slm(l) {}
    [[clang::always_inline]] uint32_t count(int at) const {
        return sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                sycl::access::address_space::local_space>(slm[at]).fetch_add(1u);
    }
    void operator()(sycl::nd_item<1> it) const {
        constexpr int kSums = 256, kState = 272;
        const auto group = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        uint64_t prefix = 0;
        uint32_t want = static_cast<uint32_t>(keep);
        int shift = 48;
        for (bool found = false; !found && shift > 0;) {   // at least `want` >= 1 keys begin with `prefix`
            shift -= 8;
            slm[tid] = 0;
            sycl::group_barrier(group);
            for (int b = tid; b < bands; b += kGroup) {
                const uint64_t key = band_key(best[b], static_cast<uint32_t>(b));
                if ((key >> (shift + 8)) == prefix) count(static_cast<int>((key >> shift) & 0xFFu));
            }
            sycl::group_barrier(group);
            if (tid < 16) {
                uint32_t sum = 0;
                for (int i = 0; i < 16; ++i) sum += slm[tid * 16 + i];
                slm[kSums + tid] = sum;
            }
            sycl::group_barrier(group);
            if (tid == 0) {
                uint32_t left = want;
                int part = 15;
                for (; part > 0 && slm[kSums + part] < left; --part) left -= slm[kSums + part];
                int bin = part * 16 + 15;
                for (; bin > part * 16 && slm[bin] < left; --bin) left -= slm[bin];
                slm[kState] = static_cast<uint32_t>(bin);
                slm[kState + 1] = left;
                slm[kState + 2] = slm[bin];
                slm[kState + 3] = 0;
            }
            sycl::group_barrier(group);
            prefix = (prefix << 8) | slm[kState];
            want = slm[kState + 1];
            found = slm[kState + 2] == want;
        }
        for (int b = tid; b < bands; b += kGroup)
            if ((band_key(best[b], static_cast<uint32_t>(b)) >> shift) >= prefix)
                if (const uint32_t at = count(kState + 3); at < static_cast<uint32_t>(keep)) kept[at] = static_cast<uint32_t>(b);
    }
};

// logits[i][r] = row 16 kept[i] + r of the head . x, with the bits of the full launch.
template <bool PLANAR> struct ShadowRescoreKernel : KernelProps {
    static constexpr int kGroup = 8 * kSg;   // one band, two rows a sub-group
    const uint8_t* W;
    const float* x;
    const uint32_t* kept;
    float* logits;
    int N, K;
    ShadowRescoreKernel(const uint8_t* w, const float* x_, const uint32_t* k, float* l, int n, int k_)
        : W(w), x(x_), kept(k), logits(l), N(n), K(k_) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t slot = it.get_group(0), first = sg.get_group_linear_id() * 2, row0 = size_t(kept[slot]) * kBandRows + first;
        const size_t row[2] = {row0, row0 + 1};
        float sum[2][1];
        if constexpr (PLANAR) planar_dots<2, 1>(sg, W, x, N, K, row, sum);
        else                  raw_dots<2>(sg, W, x, K, row, sum);
        if (sg.get_local_linear_id() != 0) return;
        repeat<2>([&](auto r) { logits[slot * kBandRows + first + size_t(r)] = sum[r][0] + 0.0f; });
    }
};

// The token of the largest logit, the smallest token among equals: what launch_argmax() gives over the same rows. Like there, only a
// logit above -1e38f counts, and without one (all NaN, say) the token is 0.
// WANT_MARGIN=false keeps the exact 512 B SLM / single-reduction path when out_margin is null.
// WANT_MARGIN=true also writes how far that logit is above the second largest (0 for a tie or when fewer than two count).
template <bool WANT_MARGIN = false>
struct BandArgmaxKernel : KernelProps {
    static constexpr int kGroup = 64;
    const uint32_t* kept;
    const float* logits;
    int32_t* out;
    int keep;
    sycl::local_accessor<float, 1> value;
    sycl::local_accessor<int32_t, 1> token;
    sycl::local_accessor<float, 1> second;
    float* margin;
    BandArgmaxKernel(const uint32_t* k, const float* l, int32_t* o, int n, const sycl::local_accessor<float, 1>& v,
                     const sycl::local_accessor<int32_t, 1>& t, const sycl::local_accessor<float, 1>& v2 = {}, float* out_margin = nullptr)
        : kept(k), logits(l), out(o), keep(n), value(v), token(t), second(v2), margin(out_margin) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto group = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        float v = -1e38f, v2 = -1e38f;   // the largest and the second largest; equal when the largest occurs twice
        int32_t t = 0;   // no token is smaller, so a logit equal to -1e38f does not replace it
        const auto better = [&](float ov, int32_t ot) { return ov > v || (ov == v && ot < t); };
        for (int i = tid; i < keep * kBandRows; i += kGroup) {
            const float ov = logits[i];
            const int32_t ot = static_cast<int32_t>(kept[i / kBandRows]) * kBandRows + i % kBandRows;
            if (better(ov, ot)) {
                if constexpr (WANT_MARGIN) v2 = v;
                v = ov;
                t = ot;
            } else if constexpr (WANT_MARGIN) {
                if (ov > v2) v2 = ov;
            }
        }
        value[tid] = v;
        token[tid] = t;
        if constexpr (WANT_MARGIN) second[tid] = v2;
        sycl::group_barrier(group);
        for (int stride = kGroup / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                const float ov = value[tid + stride];
                const int32_t ot = token[tid + stride];
                if constexpr (WANT_MARGIN) {
                    const float ov2 = second[tid + stride];
                    if (better(ov, ot)) {
                        v2 = ov2 > v ? ov2 : v;
                        v = ov;
                        t = ot;
                    } else if (ov > v2) {   // ov2 is no larger than ov
                        v2 = ov;
                    }
                    value[tid] = v;
                    token[tid] = t;
                    second[tid] = v2;
                } else {
                    if (better(ov, ot)) {
                        v = ov;
                        t = ot;
                        value[tid] = v;
                        token[tid] = t;
                    }
                }
            }
            sycl::group_barrier(group);
        }
        if (tid != 0) return;
        *out = t;
        if constexpr (WANT_MARGIN)
            if (margin) *margin = v2 <= -1e38f || v <= -1e38f || v == v2 ? 0.0f : v - v2;   // v == v2: also two infinities
    }
};
// out_margin: null, or one float on the card (BandArgmaxKernel).
inline sycl::event launch_band_argmax(sycl::queue& q, const uint32_t* kept, const float* logits, int keep, int32_t* out,
                                      float* out_margin = nullptr) {
    if (!out_margin) {
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> value(BandArgmaxKernel<false>::kGroup, h);
            sycl::local_accessor<int32_t, 1> token(BandArgmaxKernel<false>::kGroup, h);
            h.parallel_for(sycl::nd_range<1>(BandArgmaxKernel<false>::kGroup, BandArgmaxKernel<false>::kGroup),
                           BandArgmaxKernel<false>(kept, logits, out, keep, value, token));
        });
    }
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> value(BandArgmaxKernel<true>::kGroup, h), second(BandArgmaxKernel<true>::kGroup, h);
        sycl::local_accessor<int32_t, 1> token(BandArgmaxKernel<true>::kGroup, h);
        h.parallel_for(sycl::nd_range<1>(BandArgmaxKernel<true>::kGroup, BandArgmaxKernel<true>::kGroup),
                       BandArgmaxKernel<true>(kept, logits, out, keep, value, token, second, out_margin));
    });
}

struct ShadowHead {
    Shadow mode = Shadow::off;
    const uint8_t* shadow = nullptr;   // launch_shadow_build() of W, 64-byte aligned
    const uint8_t* W = nullptr;        // the N x K head, planar (8-byte aligned) or in the file layout
    bool planar = false;
    int N = 0, K = 0;
};

// *out = the draft token for the one activation row x [K], 64-byte aligned. On the card: scratch [shadow_scratch(N).floats], 64-byte aligned,
// and kept [kMaxKeep]. Afterwards scratch holds the band scores and, from shadow_scratch(N).logits on, the exact logits of the
// shadow_keep(mode) bands listed in kept: 16 for kept[0], then 16 for kept[1], ... Four launches, nothing waits for the host. In-order queue.
// out_margin (optional, one float on the card): the lead of the draft's logit over the second largest of the bands kept.
template <class Emit = NoEmit>
inline void launch_shadow_argmax(sycl::queue& q, const ShadowHead& a, const float* x, float* scratch, uint32_t* kept, int32_t* out,
                                 [[maybe_unused]] const Emit& emit = {}, [[maybe_unused]] float* out_margin = nullptr) {
    if (!q.is_in_order() || !shadow_shape_ok(a.mode, a.N, a.K) || !a.shadow || !a.W || !x || !scratch || !kept || !out ||
        (a.planar && !on_8_bytes(a.W)) ||
        (out_margin && (reinterpret_cast<uintptr_t>(out_margin) & 3u)) ||
        ((reinterpret_cast<uintptr_t>(a.shadow) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 63u))
        throw std::invalid_argument("launch_shadow_argmax: unsupported head or buffers");
#ifndef B70_XE_LPG
    const int bands = a.N / kBandRows, keep = shadow_keep(a.mode);
    float* logits = scratch + shadow_scratch(a.N).logits;
    const auto scan = [&]<bool IS_Q2>() {
        using Kernel = ShadowScanKernel<IS_Q2>;
        const size_t threads = (size_t(bands) + Kernel::kGroup - 1) / Kernel::kGroup * Kernel::kGroup;
        return q.parallel_for(sycl::nd_range<1>(threads, Kernel::kGroup),
                              Kernel{reinterpret_cast<const uint32_t*>(a.shadow),
                                     reinterpret_cast<const uint16_t*>(a.shadow + shadow_scales_at(a.mode, a.N, a.K)), x, scratch, bands,
                                     a.K / 256});
    };
    emit(a.mode == Shadow::q2 ? scan.template operator()<true>() : scan.template operator()<false>());
    emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(ShadowSelectKernel::kSlm, h);
        h.parallel_for(sycl::nd_range<1>(ShadowSelectKernel::kGroup, ShadowSelectKernel::kGroup),
                       ShadowSelectKernel(scratch, kept, bands, keep, slm));
    }));
    const auto rescore = [&]<bool PLANAR>() {
        using Kernel = ShadowRescoreKernel<PLANAR>;
        return q.parallel_for(sycl::nd_range<1>(size_t(keep) * Kernel::kGroup, Kernel::kGroup), Kernel(a.W, x, kept, logits, a.N, a.K));
    };
    emit(a.planar ? rescore.template operator()<true>() : rescore.template operator()<false>());
    emit(launch_band_argmax(q, kept, logits, keep, out, out_margin));
#endif
}

}  // namespace b70::nemochonk::q8fast
