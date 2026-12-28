// Pilot #2 host test: xetile16_v0 against the tile maps of the Qwen4 grouped IQ3 / IQ1 / IQ2 MoE kernels.
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime
//       -Iarcane/include/loaders -Iarcane/include/kernels/moe -Iarcane/include/kernels/dpas <this file>
// xe2_iq{3,12}_moe_dpas_m8.hpp include SYCL and ESIMD headers unconditionally, so g++ checks verbatim copies of their
// maps from before the refactor (commit 49f15f03df). With SYCL (icpx -fsycl -fsyntax-only, no B70_SHARED_HOST_ONLY, plus
// -Iarcane/include/kernels/{quant,attention,ssm,norm_hc,sampling}) the live headers are compared with those copies at
// compile time.
// The goldens are read from packed_bytes_v0_sha256.json; pass its path as argv[1] if __FILE__ does not lead to it.
#include "kernels/registry/xetile16_v0.hpp"
#include "gguf.hpp"
#ifdef SYCL_LANGUAGE_VERSION
#include "xe2_iq12_moe_dpas_m8.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace xt = b70::kernels::registry::xetile16_v0;

// Verbatim from xe2_iq3_moe_dpas_m8.hpp and xe2_iq12_moe_dpas_m8.hpp at 49f15f03df. Do not edit.
namespace legacy {
using namespace b70;
namespace iq3 {
inline constexpr size_t block_bytes(uint32_t wtype) {
    if (wtype == GGML_IQ3_S)   return 110u;
    if (wtype == GGML_IQ3_XXS) return 98u;
    return 0u;
}

template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed_hw, size_t nb) {
    constexpr size_t kBlockHw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t kTileHw  = 16u * kBlockHw;
    const size_t b = packed_hw / kTileHw;
    const size_t t = packed_hw % kTileHw;
    size_t row = 0;
    size_t field = 0;
    if constexpr (WType == GGML_IQ3_S) {
        if (t < 512u) {
            const size_t sub_word = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + sub_word * 2u + (rem & 1u);
        } else if (t < 768u) {
            const size_t u = t - 512u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 37u + ib * 2u + (rem & 1u);
        } else if (t < 832u) {
            const size_t u = t - 768u, dw = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + dw * 2u + (rem & 1u);
        } else if (t < 864u) {
            const size_t u = t - 832u;
            row = u / 2u;
            field = 53u + (u & 1u);
        } else {
            row = t - 864u;
            field = 0u;
        }
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        if (t < 512u) {
            const size_t sub_word = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + sub_word * 2u + (rem & 1u);
        } else if (t < 768u) {
            const size_t u = t - 512u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + ib * 2u + (rem & 1u);
        } else {
            row = t - 768u;
            field = 0u;
        }
    }
    return (row * nb + b) * kBlockHw + field;
}
}  // namespace iq3
namespace iq12 {
inline constexpr size_t block_bytes(uint32_t wtype) {
    if (wtype == GGML_IQ1_S)   return 50u;
    if (wtype == GGML_IQ1_M)   return 56u;
    if (wtype == GGML_IQ2_XXS) return 66u;
    if (wtype == GGML_IQ2_XS)  return 74u;
    if (wtype == GGML_IQ2_S)   return 82u;
    return 0u;
}

template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed_hw, size_t nb) {
    constexpr size_t kBlockHw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t kTileHw  = 16u * kBlockHw;
    const size_t b = packed_hw / kTileHw;
    const size_t t = packed_hw % kTileHw;
    size_t row = 0;
    size_t field = 0;
    if constexpr (WType == GGML_IQ2_S) {
        if (t < 256u) {
            const size_t ib = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + ib * 2u + (rem & 1u);
        } else if (t < 512u) {
            const size_t u = t - 256u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 17u + ib * 2u + (rem & 1u);
        } else if (t < 576u) {
            const size_t u = t - 512u, half = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + half * 2u + (rem & 1u);
        } else if (t < 640u) {
            const size_t u = t - 576u, half = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 37u + half * 2u + (rem & 1u);
        } else {
            row = t - 640u;
            field = 0u;
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        if (t < 512u) {
            const size_t dw = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + dw * 2u + (rem & 1u);
        } else if (t < 576u) {
            const size_t u = t - 512u, half = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + half * 2u + (rem & 1u);
        } else {
            row = t - 576u;
            field = 0u;
        }
    } else if constexpr (WType == GGML_IQ2_XXS) {
        if (t < 256u) {
            const size_t ib = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + ib * 4u + (rem & 1u);
        } else if (t < 512u) {
            const size_t u = t - 256u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 3u + ib * 4u + (rem & 1u);
        } else {
            row = t - 512u;
            field = 0u;
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        return ::b70::raw_halfword_for_iq1s_xmx(packed_hw, nb);
    } else {
        static_assert(WType == GGML_IQ1_M);
        if (t < 256u) {
            const size_t ib = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = ib * 2u + (rem & 1u);
        } else if (t < 384u) {
            const size_t u = t - 256u, qh_dw = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 16u + qh_dw * 2u + (rem & 1u);
        } else {
            const size_t u = t - 384u, sc_dw = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 24u + sc_dw * 2u + (rem & 1u);
        }
    }
    return (row * nb + b) * kBlockHw + field;
}
}  // namespace iq12
}  // namespace legacy

#ifdef SYCL_LANGUAGE_VERSION
template <auto Live, auto Old>
consteval bool same_map(size_t block_hw, size_t nb) {
    for (size_t i = 0; i < 16 * nb * block_hw; ++i)
        if (Live(i, nb) != Old(i, nb)) return false;
    return true;
}
template <uint32_t T>
consteval bool live_iq3_matches() {
    return b70::iq3_moe_dpas::block_bytes(T) == legacy::iq3::block_bytes(T) &&
           same_map<b70::iq3_moe_dpas::raw_halfword_for_xmx<T>, legacy::iq3::raw_halfword_for_xmx<T>>(xt::block_hw(T), 1) &&
           same_map<b70::iq3_moe_dpas::raw_halfword_for_xmx<T>, legacy::iq3::raw_halfword_for_xmx<T>>(xt::block_hw(T), 2) &&
           same_map<b70::iq3_moe_dpas::raw_halfword_for_xmx<T>, legacy::iq3::raw_halfword_for_xmx<T>>(xt::block_hw(T), 3);
}
template <uint32_t T>
consteval bool live_iq12_matches() {
    return b70::iq12_moe_dpas::block_bytes(T) == legacy::iq12::block_bytes(T) &&
           b70::iq12_moe_dpas::tile_dw<T>() == legacy::iq12::block_bytes(T) * 4 &&
           same_map<b70::iq12_moe_dpas::raw_halfword_for_xmx<T>, legacy::iq12::raw_halfword_for_xmx<T>>(xt::block_hw(T), 1) &&
           same_map<b70::iq12_moe_dpas::raw_halfword_for_xmx<T>, legacy::iq12::raw_halfword_for_xmx<T>>(xt::block_hw(T), 2) &&
           same_map<b70::iq12_moe_dpas::raw_halfword_for_xmx<T>, legacy::iq12::raw_halfword_for_xmx<T>>(xt::block_hw(T), 3);
}
consteval bool live_sentinels_match() {
    for (uint32_t t = 0; t < 256; ++t)
        if (b70::iq3_moe_dpas::block_bytes(t) != legacy::iq3::block_bytes(t) ||
            b70::iq12_moe_dpas::block_bytes(t) != legacy::iq12::block_bytes(t)) return false;
    for (uint32_t t : {256u, 0xFFFFFFFFu})
        if (b70::iq3_moe_dpas::block_bytes(t) != 0 || b70::iq12_moe_dpas::block_bytes(t) != 0) return false;
    return true;
}
static_assert(live_iq3_matches<b70::GGML_IQ3_S>() && live_iq3_matches<b70::GGML_IQ3_XXS>());
static_assert(live_iq12_matches<b70::GGML_IQ2_S>() && live_iq12_matches<b70::GGML_IQ2_XS>());
static_assert(live_iq12_matches<b70::GGML_IQ2_XXS>() && live_iq12_matches<b70::GGML_IQ1_M>());
static_assert(live_iq12_matches<b70::GGML_IQ1_S>() && live_sentinels_match());
#endif

static int g_checks = 0;
static int g_fails = 0;

static void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++g_fails;
    }
}

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_det(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>(splitmix64(st) & 0xffu);
    }
}

// Compact FIPS 180-4 SHA-256 (self-contained, zero external deps).
static void sha256_hex(const uint8_t* data, size_t len, char out[65]) {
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
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const size_t pad_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> msg(pad_len, 0);
    if (len) std::memcpy(msg.data(), data, len);
    msg[len] = 0x80u;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) msg[pad_len - 1 - i] = static_cast<uint8_t>(bits >> (i * 8));
    for (size_t off = 0; off < pad_len; off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(msg[off + i * 4]) << 24) | (uint32_t(msg[off + i * 4 + 1]) << 16) |
                   (uint32_t(msg[off + i * 4 + 2]) << 8) | uint32_t(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
    out[64] = '\0';
}

using MapFn = size_t (*)(size_t, size_t);
struct Case {
    const char* name;
    uint32_t t, registry_id;
    size_t bytes;
    bool iq3;
    MapFn map;
};

static const Case kCases[] = {
    {"IQ3_S",   b70::GGML_IQ3_S,   xt::kGgmlIq3S,   110, true,  legacy::iq3::raw_halfword_for_xmx<b70::GGML_IQ3_S>},
    {"IQ3_XXS", b70::GGML_IQ3_XXS, xt::kGgmlIq3Xxs,  98, true,  legacy::iq3::raw_halfword_for_xmx<b70::GGML_IQ3_XXS>},
    {"IQ2_S",   b70::GGML_IQ2_S,   xt::kGgmlIq2S,    82, false, legacy::iq12::raw_halfword_for_xmx<b70::GGML_IQ2_S>},
    {"IQ2_XS",  b70::GGML_IQ2_XS,  xt::kGgmlIq2Xs,   74, false, legacy::iq12::raw_halfword_for_xmx<b70::GGML_IQ2_XS>},
    {"IQ2_XXS", b70::GGML_IQ2_XXS, xt::kGgmlIq2Xxs,  66, false, legacy::iq12::raw_halfword_for_xmx<b70::GGML_IQ2_XXS>},
    {"IQ1_M",   b70::GGML_IQ1_M,   xt::kGgmlIq1M,    56, false, legacy::iq12::raw_halfword_for_xmx<b70::GGML_IQ1_M>},
    {"IQ1_S",   b70::GGML_IQ1_S,   xt::kGgmlIq1S,    50, false, legacy::iq12::raw_halfword_for_xmx<b70::GGML_IQ1_S>},
};

// The registry map in the form the Convert*BandKernels use: packed halfword of a 16-row band -> raw halfword.
static size_t registry_map(uint32_t t, size_t i, size_t nb) {
    const size_t tile = static_cast<size_t>(xt::kTileRows) * xt::block_hw(t);
    const auto p = xt::raw_pos(t, i % tile);
    if (!xt::valid_raw_pos(p)) return xt::kInvalidField;
    return (p.row * nb + i / tile) * xt::block_hw(t) + p.field;
}

static std::string golden_sha(const std::string& json, const std::string& key) {
    const size_t at = json.find('"' + key + '"');
    if (at == std::string::npos) return {};
    const std::string field = "\"sha256\": \"";
    const size_t v = json.find(field, at);
    if (v == std::string::npos || v > json.find('}', at)) return {};
    return json.substr(v + field.size(), 64);
}

int main(int argc, char** argv) {
    // Sentinels: 0 for every type outside the family, as before the refactor.
    for (uint32_t t = 0; t < 256; ++t) {
        const bool iq3 = t == b70::GGML_IQ3_S || t == b70::GGML_IQ3_XXS;
        const bool iq12 = t == b70::GGML_IQ2_S || t == b70::GGML_IQ2_XS || t == b70::GGML_IQ2_XXS ||
                          t == b70::GGML_IQ1_M || t == b70::GGML_IQ1_S;
        check(legacy::iq3::block_bytes(t) == (iq3 ? xt::block_bytes_per_256(t) : 0), "iq3 block_bytes / sentinel");
        check(legacy::iq12::block_bytes(t) == (iq12 ? xt::block_bytes_per_256(t) : 0), "iq12 block_bytes / sentinel");
    }
    check(xt::block_bytes_per_256(0) == 0 && xt::tile_dw(0) == 0, "registry sentinel for type 0");

    // Every halfword of a band. 8 blocks is the K limit of IQ3 (2048), 9 that of IQ1 / IQ2 (2304).
    size_t halfwords = 0;
    for (const Case& c : kCases) {
        check(c.t == c.registry_id, "GGML id equals registry id");
        check(xt::block_bytes_per_256(c.t) == c.bytes && xt::tile_dw(c.t) == c.bytes * 4, "block bytes / tile dwords");
        for (size_t nb : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
            const size_t n = 16 * nb * xt::block_hw(c.t);
            std::vector<bool> seen(n);
            bool same = true, bijective = true, iq1s = true;
            for (size_t i = 0; i < n; ++i) {
                const size_t raw = c.map(i, nb);
                same = same && raw == registry_map(c.t, i, nb);
                bijective = bijective && raw < n && !seen[raw];
                if (raw < n) seen[raw] = true;
                if (c.t == b70::GGML_IQ1_S)
                    iq1s = iq1s && ::b70::raw_halfword_for_iq1s_xmx(i, nb) == registry_map(c.t, i, nb);
            }
            halfwords += n;
            check(same, (std::string(c.name) + " map parity").c_str());
            check(bijective, (std::string(c.name) + " map bijective").c_str());
            check(iq1s, "gguf.hpp raw_halfword_for_iq1s_xmx parity");
        }
    }

    // Bands packed with the pre-refactor map: registry bytes, frozen SHA-256, and round trip.
    const std::filesystem::path golden_path = argc > 1 ? std::filesystem::path(argv[1])
        : std::filesystem::path(__FILE__).parent_path() / "../include/kernels/registry/packed_bytes_v0_sha256.json";
    std::ifstream in(golden_path, std::ios::binary);
    const std::string json{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    check(!json.empty(), "packed_bytes_v0_sha256.json readable");
    int goldens = 0;
    for (const Case& c : kCases) {
        for (int scale : {1, 2}) {
            const int n_rows = 16 * scale, k = 256 * scale;
            const size_t nb = static_cast<size_t>(k / 256);
            const size_t band = 16 * nb * xt::block_hw(c.t);
            std::vector<uint8_t> raw(static_cast<size_t>(scale) * band * 2), packed(raw.size()), reg, back(raw.size());
            fill_det(raw, 0x20261227ULL ^ (static_cast<uint64_t>(c.t) << 16) ^ static_cast<uint64_t>(n_rows * 1000 + k));
            for (size_t g = 0; g < static_cast<size_t>(scale); ++g)
                for (size_t i = 0; i < band; ++i)
                    std::memcpy(&packed[2 * (g * band + i)], &raw[2 * (g * band + c.map(i, nb))], 2);
            for (size_t g = 0; g < static_cast<size_t>(scale); ++g)
                for (size_t i = 0; i < band; ++i)
                    std::memcpy(&back[2 * (g * band + c.map(i, nb))], &packed[2 * (g * band + i)], 2);
            check(back == raw, "pre-refactor map round trip");
            reg = raw;
            check(xt::pack_cpu(c.t, reg.data(), n_rows, k) && reg == packed, "registry pack equals pre-refactor pack");
            check(xt::unpack_cpu(c.t, reg.data(), n_rows, k) && reg == raw, "registry unpack restores raw");
            char hex[65]{};
            sha256_hex(packed.data(), packed.size(), hex);
            const std::string key = "iqfast_" + std::string(c.name) + "_" + std::to_string(n_rows) + "x" + std::to_string(k);
            const std::string want = golden_sha(json, key);
            check(want.size() == 64 && want == hex, (key + " SHA-256").c_str());
            goldens += want == hex;
        }
    }
    check(goldens == 14, "14 goldens matched");

    std::printf("xetile16_v0_pilot2_cpu: checks=%d fails=%d halfwords=%zu goldens=%d\n", g_checks, g_fails, halfwords, goldens);
    return g_fails == 0 ? 0 : 1;
}
