// Pure-CPU test for arcane/include/kernels/registry/xetile16_v0.hpp (G1 isolation).
// Compile with ONLY -Iarcane/include (zero model/SYCL/runtime headers).
#include "kernels/registry/xetile16_v0.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace xt = b70::kernels::registry::xetile16_v0;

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

struct Golden {
    uint32_t t;
    int N, K;
    size_t bytes;
    const char* sha256;
};

// Frozen golden hashes matching arcane/include/kernels/registry/packed_bytes_v0_sha256.json:
// 24 Pilot #1 (12 types x 2 shapes) + 2 NemoChonk MXFP4 / Pilot #2 consumer vectors (26 total).
static constexpr Golden kGolden[26] = {
    {xt::kGgmlIq1M,   16, 256,  896, "5117fd54e477111ccf70e4af0421dcaab05bb214c3f697d2fb48157707d31013"},
    {xt::kGgmlIq1M,   32, 512, 3584, "63430e00fd17fa4a703f9c444d79ec66ce97d0d6bf62461844634ee999c069da"},
    {xt::kGgmlIq1S,   16, 256,  800, "07ce0f75944b0596a9d471d133f9c52d8cb1c373441a3ed6be669ca0ba71c973"},
    {xt::kGgmlIq1S,   32, 512, 3200, "43e989727fbf710e0a81c369ac57d72128995a770444d1aa1830c6427744d1d3"},
    {xt::kGgmlIq2S,   16, 256, 1312, "45e93918bc4b2c87e2740a097c614dcb9df231a4ad541c31969ded09f56c2a15"},
    {xt::kGgmlIq2S,   32, 512, 5248, "84f7f8599f3ceedad4055b7bfd9680516a2ef612e676bf5fe0ec2f51b20e9438"},
    {xt::kGgmlIq2Xs,  16, 256, 1184, "9abe727659d726cbb1caf07f50e32c6754873220f071e29e9bd08e2b820cee3f"},
    {xt::kGgmlIq2Xs,  32, 512, 4736, "4e65f6fdb290eeaba2d6f2aa0810a0793d6aa9bbf33b506f56704838c23d8eb2"},
    {xt::kGgmlIq2Xxs, 16, 256, 1056, "61e3d578c49a95a40b114e92d87b3ba7f1b957cb7c73e93a9eec1bb18dfc443f"},
    {xt::kGgmlIq2Xxs, 32, 512, 4224, "25ec251b3d4e30bdcc81934503c720e0a3858bf55d3b8ab0bfa4039505785986"},
    {xt::kGgmlIq3S,   16, 256, 1760, "efa30fc067f29f66f09d0a7c94c76b3a98e5b2fafbb79a046dac332303fac330"},
    {xt::kGgmlIq3S,   32, 512, 7040, "81dbe46db342313466d9aa29cbeeaac2fe9e9e82029ada2d38749b810b9c01ff"},
    {xt::kGgmlIq3Xxs, 16, 256, 1568, "8f01b19a590a991abc0ccffd120f8ec6645bba7096f9140090e7399b8af5afe3"},
    {xt::kGgmlIq3Xxs, 32, 512, 6272, "f1bf6c80baeb8c1022917bf6a2b62470f900330ebbe6c95dece288d82a640f79"},
    {xt::kGgmlIq4Xs,  16, 256, 2176, "1dbb4bc1d672e8b6d84043644ead5dedddae64de2560789f7491ac01a346d64e"},
    {xt::kGgmlIq4Xs,  32, 512, 8704, "7d4e86f8228f43c130fb0834483dd2ecd00b8a5e35a16e1a745b343cfd0931c7"},
    {xt::kGgmlQ20,    16, 256, 1152, "06231ab66732bd92912bed7eaadfa3cd224257d7304a739d5cca2f6066501b6f"},
    {xt::kGgmlQ20,    32, 512, 4608, "af1ec4ac875b0d0831a44f7b46426819217cea7fa8a31d8534a3ffd11e199ed0"},
    {xt::kGgmlQ2K,    16, 256, 1344, "eda3d9152d4cf44d473e6bbf059cee06914a77919d9700b0010c61544e4ef1e9"},
    {xt::kGgmlQ2K,    32, 512, 5376, "08ee185a66cacd9cc7c94909bc290543289b10833b6a6104dd9378d35501f3ca"},
    {xt::kGgmlQ3K,    16, 256, 1760, "47cc1644513996dad13f6732faeb2d3195fe043474cdf45726fc25a425c2277b"},
    {xt::kGgmlQ3K,    32, 512, 7040, "a69de94d774d735c337b99d74ce02026facab8f735a922750a1b2528b9cb516b"},
    {xt::kGgmlQ4K,    16, 256, 2304, "dc98751062db6e143ee172cdaf2b9357867790c008dfb985ab18f5101869d681"},
    {xt::kGgmlQ4K,    32, 512, 9216, "65d5f3ebd68589ce59196ced5fd7776636c97426e82a527b115273d91f14a69f"},
    {xt::kGgmlMxfp4,  16, 256, 2176, "08a6e441f1b5289442b028adfa656484b1d24c84ab4b14efdb84572cecd6b669"},
    {xt::kGgmlMxfp4,  32, 512, 8704, "0e266c0cadf7e957d6d0b446ea62006bd3e33e2672a2e90ae6f5d36b88b44f8c"},
};

int main() {
    const uint32_t all_types[] = {
        xt::kGgmlIq3S, xt::kGgmlIq3Xxs, xt::kGgmlIq2S, xt::kGgmlIq4Xs,
        xt::kGgmlIq2Xs, xt::kGgmlIq2Xxs, xt::kGgmlQ20, xt::kGgmlIq1M,
        xt::kGgmlIq1S, xt::kGgmlQ3K, xt::kGgmlQ2K, xt::kGgmlQ4K,
        xt::kGgmlMxfp4,
    };

    // Unknown types fail closed (no silent fallback to IQ4_XS or anything else).
    for (uint32_t bad : {0u, 1u, 9u, 13u, 99u, 0xffffffffu}) {
        check(!xt::supported_type(bad), "unsupported type");
        check(xt::block_bytes_per_256(bad) == 0, "bad block_bytes_per_256 == 0");
        check(xt::block_hw(bad) == 0, "bad block_hw == 0");
        check(xt::tile_dw(bad) == 0, "bad tile_dw == 0");
        check(xt::dword_fields(bad) == 0, "bad dword_fields == 0");
        check(xt::raw_field(bad, 0) == xt::kInvalidField, "bad raw_field == kInvalidField");
        check(!xt::valid_raw_pos(xt::raw_pos(bad, 0)), "bad raw_pos invalid");
        check(!xt::bijective(bad), "bad !bijective");
        check(!xt::valid_shape(bad, 16, 256), "bad !valid_shape");
        check(xt::required_scratch_hw(bad, 256) == 0, "bad required_scratch_hw == 0");
        check(xt::band_map(bad, 256).empty(), "bad band_map empty");
        std::vector<uint8_t> dummy(256, 0xA5u), orig = dummy;
        check(!xt::pack_cpu(bad, dummy.data(), 16, 256), "bad pack rejected");
        check(!xt::unpack_cpu(bad, dummy.data(), 16, 256), "bad unpack rejected");
        check(dummy == orig, "bad pack/unpack leaves buffer untouched");
    }

    // Critical tail-field distinctions across all 13 supported types (12 Pilot #1 + MXFP4) + OOB sentinels.
    {
        const auto iq3s_tail = xt::raw_pos(xt::kGgmlIq3S, 27 * 32);
        const auto q3k_tail  = xt::raw_pos(xt::kGgmlQ3K, 27 * 32);
        check(iq3s_tail.row == 0 && iq3s_tail.field == 0, "IQ3_S tail d at field=0");
        check(q3k_tail.row == 0 && q3k_tail.field == 54, "Q3_K tail d at field=54");
        for (uint32_t t : {xt::kGgmlIq3Xxs, xt::kGgmlIq2S, xt::kGgmlIq2Xs, xt::kGgmlIq2Xxs, xt::kGgmlIq1S}) {
            const auto tail = xt::raw_pos(t, xt::dword_fields(t) * 32);
            check(tail.row == 0 && tail.field == 0, "single-tail IQ type d at field=0");
        }
        const auto iq4xs_t0 = xt::raw_pos(xt::kGgmlIq4Xs, 33 * 32);
        const auto iq4xs_t1 = xt::raw_pos(xt::kGgmlIq4Xs, 33 * 32 + 16);
        check(iq4xs_t0.row == 0 && iq4xs_t0.field == 0, "IQ4_XS tail 0 at field=0");
        check(iq4xs_t1.row == 0 && iq4xs_t1.field == 1, "IQ4_XS tail 1 at field=1");
        for (uint32_t t : {xt::kGgmlIq1M, xt::kGgmlQ2K, xt::kGgmlQ4K, xt::kGgmlMxfp4}) {
            check(xt::dword_fields(t) * 2 == xt::block_hw(t), "no-tail type fills exact block_hw");
        }
        for (size_t k = 0; k < 4; ++k) {
            const auto q20_tail = xt::raw_pos(xt::kGgmlQ20, 16 * 32 + k * 16);
            check(q20_tail.row == 0 && q20_tail.field == k * 9, "Q2_0 tail stride 9");
        }
        check(xt::raw_field(xt::kGgmlQ4K, 0) == 8 && xt::raw_field(xt::kGgmlQ4K, 35) == 0, "Q4_K raw_field spots");
        check(xt::raw_field(xt::kGgmlIq3S, 26) == 53, "IQ3_S last raw_field");
        check(xt::raw_field(xt::kGgmlQ3K, 26) == 52, "Q3_K last raw_field");
        check(xt::raw_field(xt::kGgmlQ20, 4) == 10, "Q2_0 raw_field stride 9");
        for (uint32_t t : all_types) {
            check(xt::raw_field(t, xt::dword_fields(t)) == xt::kInvalidField, "raw_field OOB invalid");
            check(!xt::valid_raw_pos(xt::raw_pos(t, 16 * xt::block_hw(t))), "raw_pos OOB invalid");
            check(!xt::valid_raw_pos(xt::raw_pos(t, ~size_t{0})), "raw_pos MAX invalid");
        }
    }

    // Bijection, tail/shape/negative/workspace rejection, misalignment, and round-trip across all 13 types.
    for (uint32_t t : all_types) {
        check(xt::supported_type(t), "supported_type");
        check(xt::bijective(t), "bijective");
        check(xt::block_bytes_per_256(t) == xt::block_hw(t) * 2, "bytes == hw*2");
        check(xt::tile_dw(t) == xt::block_hw(t) * 8, "tile_dw == hw*8");
        check(!xt::valid_shape(t, 0, 256), "N=0 rejected");
        check(!xt::valid_shape(t, -16, 256), "N=-16 rejected");
        check(!xt::valid_shape(t, 15, 256), "N=15 rejected");
        check(!xt::valid_shape(t, 16, 0), "K=0 rejected");
        check(!xt::valid_shape(t, 16, -256), "K=-256 rejected");
        check(!xt::valid_shape(t, 16, 255), "K=255 rejected");
        check(!xt::valid_shape(t, 16, xt::kMaxK + 256), "K>kMaxK rejected");
        check(xt::band_map(t, 0).empty(), "band_map K=0 empty");
        check(xt::band_map(t, -256).empty(), "band_map K=-256 empty");
        check(xt::band_map(t, 255).empty(), "band_map K=255 empty");
        check(xt::band_map(t, xt::kMaxK + 256).empty(), "band_map K>kMaxK empty");
        check(!xt::pack_cpu(t, nullptr, 16, 256), "pack nullptr rejected");
        check(!xt::unpack_cpu(t, nullptr, 16, 256), "unpack nullptr rejected");

        // Rejection without mutation + caller-workspace overload (valid + undersized + misaligned buffer).
        const size_t band_hw = xt::required_scratch_hw(t, 256);
        const size_t bytes16 = band_hw * 2;
        std::vector<uint8_t> raw_pad(bytes16 + 1, 0), orig_pad;
        std::vector<uint8_t> tmp_seed(bytes16);
        fill_det(tmp_seed, 0xCAFEBABEULL ^ t);
        std::memcpy(raw_pad.data() + 1, tmp_seed.data(), bytes16);
        orig_pad = raw_pad;
        std::vector<uint16_t> scratch(band_hw);
        check(!xt::convert_cpu<false>(t, raw_pad.data() + 1, 16, 256, nullptr, band_hw), "null scratch rejected");
        check(!xt::convert_cpu<false>(t, raw_pad.data() + 1, 16, 256, scratch.data(), band_hw - 1), "undersized scratch rejected");
        check(!xt::convert_cpu<false>(t, raw_pad.data() + 1, 15, 256, scratch.data(), band_hw), "bad N rejected");
        check(raw_pad == orig_pad, "rejected convert_cpu leaves buffer untouched");
        check(xt::convert_cpu<false>(t, raw_pad.data() + 1, 16, 256, scratch.data(), band_hw), "misaligned +1 pack ok");
        check(raw_pad != orig_pad, "packed bytes differ from raw");
        check(xt::convert_cpu<true>(t, raw_pad.data() + 1, 16, 256, scratch.data(), band_hw), "misaligned +1 unpack ok");
        check(raw_pad == orig_pad, "misaligned +1 round-trip exact");
    }

    // Verify all 26 frozen golden SHA-256 vectors (24 Pilot #1 + 2 NemoChonk MXFP4 / Pilot #2) + round-trip.
    for (const auto& g : kGolden) {
        const size_t bytes = static_cast<size_t>(g.N) * static_cast<size_t>(g.K / 256) * xt::block_hw(g.t) * 2;
        check(bytes == g.bytes, "golden byte size matches");
        std::vector<uint8_t> raw(bytes), buf(bytes);
        fill_det(raw, 0x20261227ULL ^ (static_cast<uint64_t>(g.t) << 16) ^ static_cast<uint64_t>(g.N * 1000 + g.K));
        buf = raw;
        check(xt::pack_cpu(g.t, buf.data(), g.N, g.K), "pack_cpu ok");
        check(buf != raw, "packed output != raw input");
        char hex[65]{};
        sha256_hex(buf.data(), buf.size(), hex);
        check(std::strcmp(hex, g.sha256) == 0, "packed SHA-256 matches frozen golden");
        check(xt::unpack_cpu(g.t, buf.data(), g.N, g.K), "unpack_cpu ok");
        check(buf == raw, "unpack(pack(raw)) == raw bit-exact");
        const auto map = xt::band_map(g.t, g.K);
        check(map.size() == 16 * xt::block_hw(g.t), "band_map size exact");
    }

    // Verify large K (kMaxK) does not overflow uint32_t band_map offsets and matches exact max offset.
    {
        const auto m = xt::band_map(xt::kGgmlQ4K, xt::kMaxK);
        check(!m.empty(), "Q4_K band_map at kMaxK non-empty");
        const uint64_t max_expected = 15ULL * static_cast<uint64_t>(xt::kMaxK / 256) * xt::block_hw(xt::kGgmlQ4K) + (xt::block_hw(xt::kGgmlQ4K) - 1);
        const uint64_t max_observed = *std::max_element(m.begin(), m.end());
        check(max_expected == 4423751ULL, "Q4_K expected max offset == 4,423,751");
        check(max_observed == max_expected, "Q4_K observed max offset == expected");
        check(max_observed < (1ULL << 32), "Q4_K max offset fits uint32_t");
    }

    std::printf("xetile16_v0_registry_cpu: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
