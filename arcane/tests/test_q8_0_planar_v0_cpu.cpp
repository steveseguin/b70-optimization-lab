// SPDX-License-Identifier: MIT-0
// Pure-CPU test of arcane/include/kernels/registry/q8_0_planar_v0.hpp (layout_id q8_0_planar_v0).
//
//   mkdir -p /tmp/ikc2d1/bin
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY=1
//       arcane/tests/test_q8_0_planar_v0_cpu.cpp -o /tmp/ikc2d1/bin/test_q8_0_planar_v0_cpu
//   ASAN_OPTIONS=detect_leaks=1 /tmp/ikc2d1/bin/test_q8_0_planar_v0_cpu [path/to/q8_0_planar_v0_sha256.json]
//
// Computes the hash entries, compares them with the constants below and with q8_0_planar_v0_sha256.json, and prints them
// before the check count. Without an argument the JSON file is found relative to __FILE__, so a binary that was compiled
// with a relative source path has to run in the directory it was compiled in.
#include "../include/kernels/registry/q8_0_planar_v0.hpp"
#include "../include/loaders/ggml_types.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace qp = b70::kernels::registry::q8_0_planar_v0;

static_assert(qp::kGgmlQ80 == b70::GGML_Q8_0 && qp::kGgmlQ80Planar == b70::GGML_Q8_0_P);
static_assert(qp::kBlockBytes == 34);

static int g_checks = 0;
static int g_fails = 0;

static void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++g_fails;
    }
}

using Bytes = std::vector<uint8_t>;

static size_t total_of(int N, int K) { return size_t(N) * size_t(K / 32) * 34; }

// Reference input: byte i is the low byte of the i-th splitmix64 output, state starting at seed. Every byte is random,
// so the scales include NaN, infinity and subnormals.
static void fill_reference_q8_0(uint8_t* dst, int N, int K, uint32_t seed) {
    uint64_t state = seed;
    for (size_t i = 0, n = total_of(N, K); i < n; ++i) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        dst[i] = static_cast<uint8_t>(z ^ (z >> 31));
    }
}
static uint32_t reference_seed(int N, int K) { return 0x20261229u ^ static_cast<uint32_t>(N * 1000 + K); }

// Written from the kernel, not from the header under test: xe2_gemv.hpp:108-124, one block index at a time, sixteen
// 2-byte lanes per block and the scale from lane 0.
static Bytes naive_kernel_pack(const Bytes& src, int N, int K) {
    Bytes dst(src.size(), 0);
    const size_t n_blocks = size_t(K) / 32;
    const size_t total_blocks = size_t(N) * n_blocks;
    for (size_t blk_idx = 0; blk_idx < total_blocks; ++blk_idx) {
        const size_t row = blk_idx / n_blocks;
        const size_t b = blk_idx % n_blocks;
        for (size_t lane = 0; lane < 16; ++lane) {
            for (size_t byte = 0; byte < 2; ++byte)
                dst[row * size_t(K) + b * 32 + lane * 2 + byte] = src[blk_idx * 34 + 2 + lane * 2 + byte];
            if (lane == 0)
                for (size_t byte = 0; byte < 2; ++byte)
                    dst[size_t(N) * size_t(K) + blk_idx * 2 + byte] = src[blk_idx * 34 + byte];
        }
    }
    return dst;
}

// FIPS 180-4 SHA-256.
static std::string sha256_hex(const Bytes& data) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const size_t len = data.size();
    Bytes msg(((len + 9 + 63) / 64) * 64, 0);
    for (size_t i = 0; i < len; ++i) msg[i] = data[i];
    msg[len] = 0x80u;
    const uint64_t bits = uint64_t(len) * 8;
    for (size_t i = 0; i < 8; ++i) msg[msg.size() - 1 - i] = static_cast<uint8_t>(bits >> (i * 8));
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64]{};
        for (size_t i = 0; i < 16; ++i)
            w[i] = (uint32_t(msg[off + i * 4]) << 24) | (uint32_t(msg[off + i * 4 + 1]) << 16) |
                   (uint32_t(msg[off + i * 4 + 2]) << 8) | uint32_t(msg[off + i * 4 + 3]);
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65]{};
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
    return out;
}

// Pack and unpack, out of place and in place, against the naive loop. The buffers have their exact size and odd
// addresses, so AddressSanitizer sees any access past the end and UBSan any misaligned typed access.
static void check_all_paths(const Bytes& raw, int N, int K) {
    const Bytes want = naive_kernel_pack(raw, N, K);
    const size_t n = raw.size();
    size_t need = 0;
    check(qp::inplace_scratch_bytes(N, K, need) && need == n / 17, "scratch is the scale plane");

    const std::unique_ptr<uint8_t[]> src(new uint8_t[n + 1]), dst(new uint8_t[n + 1]), scratch(new uint8_t[need + 1]);
    uint8_t* s = src.get() + 1;
    uint8_t* d = dst.get() + 1;
    std::memcpy(s, raw.data(), n);
    check(qp::pack_q8_0_to_planar(s, d, N, K), "pack");
    check(std::memcmp(d, want.data(), n) == 0, "pack == naive kernel loop");
    check(std::memcmp(s, raw.data(), n) == 0, "pack leaves the source");
    std::memset(s, 0xA5, n);
    check(qp::unpack_planar_to_q8_0(d, s, N, K), "unpack");
    check(std::memcmp(s, raw.data(), n) == 0, "unpack(pack(x)) == x");
    check(std::memcmp(d, want.data(), n) == 0, "unpack leaves the source");

    check(qp::pack_q8_0_to_planar_inplace(s, scratch.get() + 1, need, N, K), "in-place pack");
    check(std::memcmp(s, want.data(), n) == 0, "in-place pack == naive kernel loop");
    check(qp::unpack_planar_to_q8_0_inplace(s, scratch.get() + 1, need, N, K), "in-place unpack");
    check(std::memcmp(s, raw.data(), n) == 0, "in-place unpack(pack(x)) == x");
}

static void test_roundtrip() {
    const int shapes[][2] = {{1, 64}, {1, 128}, {3, 64}, {7, 192}, {16, 64}, {17, 320}, {32, 128}, {64, 256}, {5, 2112}};
    for (const auto& s : shapes) {
        Bytes raw(total_of(s[0], s[1]));
        fill_reference_q8_0(raw.data(), s[0], s[1], reference_seed(s[0], s[1]));
        check_all_paths(raw, s[0], s[1]);
    }

    // Named scales: 1.0, NaN, NaN, -0.0, subnormal, +inf, -inf, largest finite, +0.0, largest subnormal. Codes: all 256
    // values, in both byte positions of a lane.
    const uint16_t scales[] = {0x3c00, 0x7e01, 0xffff, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x7bff, 0x0000, 0x03ff};
    const int N = 5, K = 512;  // 80 blocks
    Bytes raw(total_of(N, K));
    for (size_t b = 0; b < raw.size() / 34; ++b) {
        const uint16_t d = scales[b % std::size(scales)];
        raw[b * 34] = static_cast<uint8_t>(d);
        raw[b * 34 + 1] = static_cast<uint8_t>(d >> 8);
        for (size_t i = 0; i < 32; ++i) raw[b * 34 + 2 + i] = static_cast<uint8_t>(b * 32 + i + b / 8);
    }
    check_all_paths(raw, N, K);
    Bytes planar(raw.size());
    check(qp::pack_q8_0_to_planar(raw.data(), planar.data(), N, K), "special pack");
    bool scales_ok = true;
    for (size_t b = 0; b < raw.size() / 34; ++b) {
        const size_t at = size_t(N) * size_t(K) + b * 2;
        scales_ok &= uint16_t(planar[at] | planar[at + 1] << 8) == scales[b % std::size(scales)];
    }
    check(scales_ok, "NaN, -0.0, subnormal and infinite scales keep their bits");

    // Every FP16 bit pattern as a scale.
    const int N2 = 1024, K2 = 2048;  // 65,536 blocks
    Bytes every(total_of(N2, K2));
    for (size_t b = 0; b < every.size() / 34; ++b) {
        every[b * 34] = static_cast<uint8_t>(b);
        every[b * 34 + 1] = static_cast<uint8_t>(b >> 8);
        for (size_t i = 0; i < 32; ++i) every[b * 34 + 2 + i] = static_cast<uint8_t>(b * 7 + i * 13);
    }
    check_all_paths(every, N2, K2);
}

static void test_sizes() {
    size_t v = 1;
    check(qp::packed_bytes(16, 64, v) && v == 1088, "packed_bytes 16x64");
    check(qp::qs_plane_bytes(16, 64, v) && v == 1024, "qs_plane_bytes 16x64");
    check(qp::scale_plane_bytes(16, 64, v) && v == 64, "scale_plane_bytes 16x64");

    const int bad[][2] = {{0, 64}, {-1, 64}, {INT_MIN, 64}, {16, 0}, {16, -64}, {16, INT_MIN},
                          {16, 1}, {16, 32}, {16, 63}, {16, 65}, {16, 96}, {16, INT_MAX}};
    for (const auto& s : bad) {
        check(!qp::shape_valid(s[0], s[1]), "bad shape");
        v = 1; check(!qp::packed_bytes(s[0], s[1], v) && v == 0, "packed_bytes refuses");
        v = 1; check(!qp::qs_plane_bytes(s[0], s[1], v) && v == 0, "qs_plane_bytes refuses");
        v = 1; check(!qp::scale_plane_bytes(s[0], s[1], v) && v == 0, "scale_plane_bytes refuses");
        v = 1; check(!qp::inplace_scratch_bytes(s[0], s[1], v) && v == 0, "inplace_scratch_bytes refuses");
    }

    // The largest int shape fits a 64-bit size_t, so there the overflow branch is only reachable through checked_mul.
    const int K = INT_MAX - 63;
    if constexpr (sizeof(size_t) == 8) {
        check(qp::packed_bytes(INT_MAX, K, v) && v == size_t(INT_MAX) * size_t(K / 32) * 34, "largest shape is exact");
    } else {
        v = 1; check(!qp::packed_bytes(INT_MAX, K, v) && v == 0, "largest shape overflows");
    }
    v = 5;
    check(!qp::detail::checked_mul(SIZE_MAX, 2, v) && v == 5, "checked_mul overflow");
    check(!qp::detail::checked_mul(SIZE_MAX / 34 + 1, 34, v) && v == 5, "checked_mul overflow by one");
    check(qp::detail::checked_mul(SIZE_MAX / 34, 34, v) && v == SIZE_MAX / 34 * 34, "checked_mul largest");
    check(qp::detail::checked_mul(SIZE_MAX, 0, v) && v == 0, "checked_mul zero");

    // An empty range shares no byte, wherever it lies.
    const uint8_t range[4] = {};
    check(qp::detail::overlap_or_wrap(range, 4, range + 1, 1), "contained range overlaps");
    check(!qp::detail::overlap_or_wrap(range, 4, range + 1, 0), "empty b does not overlap");
    check(!qp::detail::overlap_or_wrap(range + 1, 0, range, 4), "empty a does not overlap");
}

// All four functions on offsets into one arena. Out of place: a = source, b = destination. In place: a = data,
// b = scratch of b_bytes. Every single refusal must leave the whole arena as it was.
static void refuse_all(int N, int K, size_t a, size_t b, size_t b_bytes, bool out_of_place, bool in_place, const char* why) {
    Bytes arena(8192);
    fill_reference_q8_0(arena.data(), 1, 4096, 7);  // 4,352 random bytes, the rest zero
    const Bytes before = arena;
    uint8_t* pa = arena.data() + a;
    uint8_t* pb = arena.data() + b;
    const auto refused = [&](bool accepted, const char* fn) {
        const std::string label = std::string(fn) + ": " + why;
        check(!accepted, label.c_str());
        check(arena == before, (label + ": writes nothing").c_str());
        std::memcpy(arena.data(), before.data(), arena.size());  // so that a failure is reported for its own call only
    };
    if (out_of_place) {
        refused(qp::pack_q8_0_to_planar(pa, pb, N, K), "pack");
        refused(qp::unpack_planar_to_q8_0(pa, pb, N, K), "unpack");
    }
    if (in_place) {
        refused(qp::pack_q8_0_to_planar_inplace(pa, pb, b_bytes, N, K), "in-place pack");
        refused(qp::unpack_planar_to_q8_0_inplace(pa, pb, b_bytes, N, K), "in-place unpack");
    }
}

static void test_fail_closed() {
    const int N = 16, K = 64;
    const size_t n = 1088, need = 64;

    // Shapes, with buffers that would be fine for 16x64.
    const int bad[][2] = {{0, K}, {-16, K}, {INT_MIN, K}, {N, 0}, {N, -64}, {N, INT_MIN}, {N, 32}, {N, 96}, {N, 63}, {N, 65}};
    for (const auto& s : bad) refuse_all(s[0], s[1], 0, 4096, n, true, true, "bad shape refused");
    // Sizes far beyond the buffers: the claimed ranges overlap, or the scratch is too small.
    refuse_all(INT_MAX, INT_MAX - 63, 0, 4096, n, true, true, "huge shape refused");

    // Null pointers.
    Bytes data(n), other(n);
    fill_reference_q8_0(data.data(), N, K, 1);
    fill_reference_q8_0(other.data(), N, K, 2);
    const Bytes data0 = data, other0 = other;
    const auto refused = [&](bool accepted, const char* label) {
        check(!accepted, label);
        check(data == data0 && other == other0, (std::string(label) + ": writes nothing").c_str());
        std::memcpy(data.data(), data0.data(), n);
        std::memcpy(other.data(), other0.data(), n);
    };
    refused(qp::pack_q8_0_to_planar(nullptr, other.data(), N, K), "pack null source");
    refused(qp::pack_q8_0_to_planar(data.data(), nullptr, N, K), "pack null destination");
    refused(qp::unpack_planar_to_q8_0(nullptr, other.data(), N, K), "unpack null source");
    refused(qp::unpack_planar_to_q8_0(data.data(), nullptr, N, K), "unpack null destination");
    refused(qp::pack_q8_0_to_planar_inplace(nullptr, other.data(), n, N, K), "in-place pack null data");
    refused(qp::pack_q8_0_to_planar_inplace(data.data(), nullptr, n, N, K), "in-place pack null scratch");
    refused(qp::unpack_planar_to_q8_0_inplace(nullptr, other.data(), n, N, K), "in-place unpack null data");
    refused(qp::unpack_planar_to_q8_0_inplace(data.data(), nullptr, n, N, K), "in-place unpack null scratch");

    // Scratch size.
    refuse_all(N, K, 0, 4096, need - 1, false, true, "undersized scratch refused");
    refuse_all(N, K, 0, 4096, 0, false, true, "empty scratch refused");

    // Overlap: same address, by one byte on each side, and one range inside the other.
    refuse_all(N, K, 2048, 2048, need, true, true, "same address refused");
    refuse_all(N, K, 2048, 2048 + n - 1, need, true, true, "b starts on the last byte of a");
    refuse_all(N, K, 2048, 2048 - n + 1, 0, true, false, "b ends on the first byte of a");
    refuse_all(N, K, 2048, 2048 - need + 1, need, false, true, "scratch ends on the first byte of data");
    refuse_all(N, K, 2048, 2048 + 512, need, false, true, "scratch inside data");
    refuse_all(N, K, 2048, 1024, 4096, false, true, "data inside scratch");
    // The whole scratch range counts, not only the part that is used.
    refuse_all(N, K, 2048, 2048 - need, need + 1, false, true, "unused end of the scratch overlaps");

    // Touching ranges are allowed, in both orders.
    for (const bool b_first : {false, true}) {
        Bytes arena(2 * n);
        uint8_t* a = arena.data() + (b_first ? n : 0);
        uint8_t* b = arena.data() + (b_first ? 0 : n);
        std::memcpy(a, data0.data(), n);
        check(qp::pack_q8_0_to_planar(a, b, N, K), "touching buffers pack");
        check(std::memcmp(b, naive_kernel_pack(data0, N, K).data(), n) == 0, "touching buffers pack result");
        uint8_t* scratch = b_first ? a - need : a + n;
        check(qp::pack_q8_0_to_planar_inplace(a, scratch, need, N, K), "touching scratch pack");
        check(qp::unpack_planar_to_q8_0_inplace(a, scratch, need, N, K), "touching scratch unpack");
        check(std::memcmp(a, data0.data(), n) == 0, "touching scratch round trip");
    }

    // A range that would wrap the address space. The pointer is never dereferenced.
    uint8_t* top = reinterpret_cast<uint8_t*>(UINTPTR_MAX - 15);
    refused(qp::pack_q8_0_to_planar(data.data(), top, N, K), "wrapping destination refused");
    refused(qp::unpack_planar_to_q8_0(top, other.data(), N, K), "wrapping source refused");
    refused(qp::pack_q8_0_to_planar_inplace(data.data(), top, need, N, K), "wrapping scratch refused");
    refused(qp::unpack_planar_to_q8_0_inplace(data.data(), other.data(), SIZE_MAX, N, K), "wrapping scratch size refused");
}

struct Golden {
    int N, K;
    size_t bytes;
    const char* raw;
    const char* packed;
};
// The same values as in arcane/include/kernels/registry/q8_0_planar_v0_sha256.json. test_golden_hashes compares both.
static constexpr Golden kGolden[] = {
    {16, 64, 1088,
     "0dcc868333daa8795ca96dd1b10a2ee65acd08afdc6952750b4bb87a2c95e103",
     "4bed58c97b5e45ed7e3157eb8ee42e103503bf4cc6b41fd84051579ab4e36200"},
    {32, 128, 4352,
     "695c041b8020dc81c9fe16c4b0b1ee9849429981e224a3c17ce29ba991a7dfdd",
     "a2d1ea108c4c02f2cb7b8c42c585ff56438305ab7f2058dd8ddd9de05088db65"},
    {64, 256, 17408,
     "4fe8811248aac18323492d3a9703eb42031d96115f3d7436a680b1d0311292bd",
     "d78b35ed74eacdce3869d060b87e19da237612fbc260dc56f5995a7e1498f414"},
};

using Flat = std::map<std::string, std::string>;  // "object/member" -> number, or string with its opening quote

// The subset of JSON the hash file uses: objects, strings without escapes, unsigned integers. Anything else, a repeated
// key and text after the end are errors, so a file this cannot read fails the test.
struct FlatJson {
    const std::string& text;
    Flat out{};
    size_t at = 0;

    char peek() {
        while (at < text.size() && std::strchr(" \t\r\n", text[at]) && text[at] != '\0') ++at;
        return at < text.size() ? text[at] : '\0';
    }
    bool take(char c) { return peek() == c && c != '\0' && ++at; }
    bool string(std::string& s) {
        if (!take('"')) return false;
        const size_t end = text.find_first_of("\"\\\n", at);
        if (end == std::string::npos || text[end] != '"') return false;
        s = text.substr(at, end - at);
        at = end + 1;
        return true;
    }
    bool value(const std::string& path) {
        std::string v;
        if (peek() == '{') return object(path.empty() ? path : path + "/");
        if (peek() == '"') {
            if (!string(v)) return false;
            v.insert(0, 1, '"');
        } else {
            while (at < text.size() && text[at] >= '0' && text[at] <= '9') v += text[at++];
            if (v.empty() || (v.size() > 1 && v[0] == '0')) return false;
        }
        return out.emplace(path, v).second;
    }
    bool object(const std::string& prefix) {
        if (!take('{')) return false;
        if (take('}')) return true;
        std::set<std::string> keys{};
        do {
            std::string key;
            if (!string(key) || !keys.insert(key).second || !take(':') || !value(prefix + key)) return false;
        } while (take(','));
        return take('}');
    }
    bool parse() { return value("") && peek() == '\0' && at == text.size(); }
};

static bool is_hash_member(const std::string& path) { return path.ends_with("/bytes") || path.ends_with("/sha256"); }

// Every "bytes" and "sha256" in the file is a freshly computed value, and every computed value is in the file.
static void check_hash_file(const std::filesystem::path& path, const Flat& fresh) {
    std::ifstream file(path, std::ios::binary);
    check(file.is_open(), ("open " + path.string()).c_str());
    if (!file.is_open()) return;
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    FlatJson json{text};
    const bool parsed = json.parse();
    check(parsed, ("parse " + path.string() + ", stopped at byte " + std::to_string(json.at)).c_str());
    if (!parsed) return;
    for (const auto& [key, want] : fresh) {
        const auto have = json.out.find(key);
        check(have != json.out.end() && have->second == want, ("JSON " + key + " == computed").c_str());
    }
    for (const auto& [key, have] : json.out)
        if (is_hash_member(key)) check(fresh.contains(key), ("JSON " + key + " is recomputed by this test").c_str());
}

static void test_golden_hashes(const std::filesystem::path& hash_file) {
    Flat fresh;
    check(sha256_hex({'a', 'b', 'c'}) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of abc");
    for (const Golden& g : kGolden) {
        size_t bytes = 0;
        check(qp::packed_bytes(g.N, g.K, bytes) && bytes == g.bytes, "golden size");
        Bytes raw(g.bytes), packed(g.bytes);
        fill_reference_q8_0(raw.data(), g.N, g.K, reference_seed(g.N, g.K));
        check(qp::pack_q8_0_to_planar(raw.data(), packed.data(), g.N, g.K), "golden pack");
        const std::string raw_hex = sha256_hex(raw), packed_hex = sha256_hex(packed);
        check(raw_hex == g.raw, "raw SHA-256");
        check(packed_hex == g.packed, "packed SHA-256");
        const std::string shape = std::to_string(g.N) + "x" + std::to_string(g.K);
        for (const auto& [name, hex] : {std::pair{"q8_0_raw_" + shape, raw_hex}, {"q8_0_planar_" + shape, packed_hex}}) {
            fresh[name + "/bytes"] = std::to_string(bytes);
            fresh[name + "/sha256"] = '"' + hex;
        }
        std::printf("  \"q8_0_raw_%dx%d\": { \"bytes\": %zu, \"sha256\": \"%s\" },\n", g.N, g.K, bytes, raw_hex.c_str());
        std::printf("  \"q8_0_planar_%dx%d\": { \"bytes\": %zu, \"sha256\": \"%s\" },\n", g.N, g.K, bytes, packed_hex.c_str());
    }
    check_hash_file(hash_file, fresh);
    for (const char* bad : {"{\"a\":{},\"a\":{}}", "{\"a\":{},\"a\":1}", "{\"a\":1,\"a\":{}}"}) {
        const std::string s(bad);
        FlatJson j{s};
        check(!j.parse(), "FlatJson rejects duplicate object key");
    }
}

int main(int argc, char** argv) {
    if (argc > 2) {
        std::fprintf(stderr, "usage: %s [q8_0_planar_v0_sha256.json]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path hash_file =
        argc == 2 ? std::filesystem::path(argv[1])
                  : std::filesystem::path(__FILE__).parent_path() / "../include/kernels/registry/q8_0_planar_v0_sha256.json";
    test_sizes();
    test_roundtrip();
    test_fail_closed();
    test_golden_hashes(hash_file);
    std::printf("q8_0_planar_v0_cpu: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
