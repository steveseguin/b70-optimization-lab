// Pure-CPU test for Wave-LFM1 b70::lfm3::q8p_moe::* CPU helpers and Q8_0_P layout.
//
// Build & run (no SYCL / GPU required; -DB70_SHARED_HOST_ONLY; INCS = "-Iarcane/include -Iarcane/include/runtime
// -Iarcane/include/loaders -Iarcane/include/kernels/quant -Iarcane/src -Iarcane/src/models"):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY $INCS arcane/tests/test_lfm3_q8p_moe_cpu.cpp -o /tmp/test_lfm3_q8p_moe_cpu
//   /tmp/test_lfm3_q8p_moe_cpu
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -fsanitize=address,undefined -fno-omit-frame-pointer $INCS arcane/tests/test_lfm3_q8p_moe_cpu.cpp -o /tmp/test_lfm3_q8p_moe_cpu_asan
//   /tmp/test_lfm3_q8p_moe_cpu_asan
//
// Q8_0_P binary layout contract (0 extra VRAM, exact GGML_Q8_0 size):
//   - Source GGML_Q8_0: N rows x nb=(K/32) blocks of 34 bytes: uint16 fp16 scale d at [0,2), int8 qs[32] at [2,34).
//   - Destination GGML_Q8_0_P:
//       qs plane     at dst + 0     : [N, K] contiguous int8 bytes (row-major, row stride K)
//       scales plane at dst + N*K   : [N, nb] contiguous uint16 fp16 raw scale bits (row stride nb*2 bytes)
//       total bytes                 = N*K + N*nb*2 = N*nb*34 = N * ggml_row_bytes(GGML_Q8_0_P, K).
//   References: arcane/include/loaders/gguf.hpp (GGML_Q8_0_P = 1008 comment),
//               arcane/include/kernels/dpas/xe2_gemv.hpp (RepackQ8ToPlanarKernel, lines ~57-98),
//               arcane/include/runtime/device.hpp (Q8_0_P uploaders: d_qs at offset 0, d_sc at offset n_rows*K).
//   Note: xe2_gemv.hpp's RepackQ8ToPlanarKernel writes dst_d[blk_idx] where blk_idx = row*nb + b, which is
//   row-major [N, K/32] at byte offset N*K + (row*nb + b)*2.

#include "gguf.hpp"   // b70::GGML_Q8_0, b70::GGML_Q8_0_P, b70::ggml_row_bytes (host-safe under B70_SHARED_HOST_ONLY)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if __has_include("../include/kernels/quant/q8_0_p_repack.hpp")
#include "../include/kernels/quant/q8_0_p_repack.hpp"
#define B70_TEST_HAS_Q80_P_REPACK 1
#else
#define B70_TEST_HAS_Q80_P_REPACK 0
#endif

#if !__has_include("../src/models/lfm3_q8p_moe.hpp")
#error "Required header ../src/models/lfm3_q8p_moe.hpp is missing; refusing HEADER_PENDING exit 0"
#endif
#include "../src/models/lfm3_q8p_moe.hpp"

namespace {

constexpr size_t kQ80BlockBytes = 34u;   // 2B fp16 scale + 32 int8 quants
constexpr int kQ80BlockElems = 32;

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

// Deterministic PRNG (splitmix64) so failures reproduce identically across -O2 and ASan/UBSan runs.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next_u64() & 0xFFu); }
};

size_t ref_q8_0_bytes(int N, int K) {
    return static_cast<size_t>(N) * (static_cast<size_t>(K) / kQ80BlockElems) * kQ80BlockBytes;
}

size_t ref_q8p_bytes(int N, int K) {
    const size_t nb = static_cast<size_t>(K) / kQ80BlockElems;
    return static_cast<size_t>(N) * static_cast<size_t>(K) + static_cast<size_t>(N) * nb * 2u;
}

// Independent reference packer matching RepackQ8ToPlanarKernel / GGML_Q8_0_P layout bit-for-bit.
void ref_pack_q8_0_to_q8_0_p(const uint8_t* src, uint8_t* dst, int N, int K) {
    const size_t nb = static_cast<size_t>(K) / kQ80BlockElems;
    const size_t qs_plane_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    uint8_t* sc_base = dst + qs_plane_bytes;
    for (int r = 0; r < N; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const size_t blk = static_cast<size_t>(r) * nb + b;
            const uint8_t* sblk = src + blk * kQ80BlockBytes;
            uint8_t* d_qs = dst + static_cast<size_t>(r) * static_cast<size_t>(K) + b * kQ80BlockElems;
            std::memcpy(d_qs, sblk + 2, kQ80BlockElems);
            uint8_t* d_sc = sc_base + blk * 2u;
            d_sc[0] = sblk[0];
            d_sc[1] = sblk[1];
        }
    }
}

void ref_unpack_q8_0_p_to_q8_0(const uint8_t* src_p, uint8_t* dst, int N, int K) {
    const size_t nb = static_cast<size_t>(K) / kQ80BlockElems;
    const size_t qs_plane_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    const uint8_t* sc_base = src_p + qs_plane_bytes;
    for (int r = 0; r < N; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const size_t blk = static_cast<size_t>(r) * nb + b;
            uint8_t* dblk = dst + blk * kQ80BlockBytes;
            const uint8_t* d_sc = sc_base + blk * 2u;
            dblk[0] = d_sc[0];
            dblk[1] = d_sc[1];
            const uint8_t* s_qs = src_p + static_cast<size_t>(r) * static_cast<size_t>(K) + b * kQ80BlockElems;
            std::memcpy(dblk + 2, s_qs, kQ80BlockElems);
        }
    }
}

// Raw FP16 bit patterns exercising +/-0.0, subnormals, +/-Inf, quiet/signaling NaNs with payloads, normals.
constexpr uint16_t kSpecialFp16Scales[] = {
    0x0000u,  // +0.0
    0x8000u,  // -0.0f (sign bit MUST survive bitwise!)
    0x7C00u,  // +Inf
    0xFC00u,  // -Inf
    0x7E00u,  // qNaN
    0x7C01u,  // sNaN (payload 0x0001)
    0xFE00u,  // negative qNaN
    0xFC05u,  // negative NaN with payload
    0x0001u,  // smallest positive subnormal (2^-24)
    0x8001u,  // smallest negative subnormal
    0x03FFu,  // largest positive subnormal
    0x83FFu,  // largest negative subnormal
    0x3C00u,  // +1.0
    0xBC00u,  // -1.0
    0x7BFFu,  // largest normal fp16 (65504)
    0xFBFFu,  // smallest magnitude negative max normal (-65504)
};
constexpr size_t kNumSpecialScales = sizeof(kSpecialFp16Scales) / sizeof(kSpecialFp16Scales[0]);

std::vector<uint8_t> make_q8_0_tensor(int N, int K, int qs_mode, uint64_t seed, uint16_t fixed_scale) {
    const size_t total = ref_q8_0_bytes(N, K);
    std::vector<uint8_t> buf(total, 0u);
    Rng rng(seed);
    const int nb = K / kQ80BlockElems;
    size_t blk = 0;
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b, ++blk) {
            uint8_t* blk_p = buf.data() + blk * kQ80BlockBytes;
            uint16_t sc = fixed_scale;
            if (fixed_scale == 0xFFFFu) {
                // Random mix of special edge scales and arbitrary raw 16-bit patterns.
                sc = (rng.next_u8() & 1u) ? kSpecialFp16Scales[rng.next_u64() % kNumSpecialScales]
                                          : static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
            }
            blk_p[0] = static_cast<uint8_t>(sc & 0xFFu);
            blk_p[1] = static_cast<uint8_t>((sc >> 8) & 0xFFu);

            uint8_t* qs = blk_p + 2;
            for (int i = 0; i < kQ80BlockElems; ++i) {
                const size_t col = static_cast<size_t>(b) * kQ80BlockElems + static_cast<size_t>(i);
                switch (qs_mode) {
                    case 0:  // full int8_t sweep -128..127
                        qs[i] = static_cast<uint8_t>(static_cast<int>(col % 256u) - 128);
                        break;
                    case 1:  // all -128 (0x80)
                        qs[i] = 0x80u;
                        break;
                    case 2:  // all +127 (0x7F)
                        qs[i] = 0x7Fu;
                        break;
                    case 3:  // alternate -128 / +127 / -1 / 0
                        qs[i] = (i % 4 == 0) ? 0x80u : (i % 4 == 1) ? 0x7Fu : (i % 4 == 2) ? 0xFFu : 0x00u;
                        break;
                    default:  // random bytes
                        qs[i] = rng.next_u8();
                        break;
                }
            }
        }
    }
    return buf;
}

size_t first_diff(const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return i;
    }
    return n;
}

void test_layout_reference_contract() {
    // Layout invariants must hold independently of lfm3_q8p_moe.hpp.
    for (int K : {64, 128, 1536, 2048}) {
        check(b70::ggml_row_bytes(b70::GGML_Q8_0, static_cast<uint64_t>(K)) == kQ80BlockBytes * (K / 32),
              "GGML_Q8_0 row bytes = (K/32)*34");
        check(b70::ggml_row_bytes(b70::GGML_Q8_0_P, static_cast<uint64_t>(K)) ==
                  b70::ggml_row_bytes(b70::GGML_Q8_0, static_cast<uint64_t>(K)),
              "GGML_Q8_0_P row bytes match GGML_Q8_0 (0 extra VRAM)");

        for (int N : {1, 15, 16, 17, 1536}) {
            auto src = make_q8_0_tensor(N, K, 0, 0x1234u + static_cast<uint64_t>(N + K), 0xFFFFu);
            const size_t nbytes = ref_q8_0_bytes(N, K);
            check(nbytes == ref_q8p_bytes(N, K), "ref Q8_0 bytes == ref Q8_0_P bytes");
            check(nbytes == static_cast<size_t>(N) * b70::ggml_row_bytes(b70::GGML_Q8_0_P, static_cast<uint64_t>(K)),
                  "ref bytes == N * ggml_row_bytes(GGML_Q8_0_P, K)");

            std::vector<uint8_t> packed(nbytes, 0xCDu);
            std::vector<uint8_t> unpacked(nbytes, 0xCDu);
            ref_pack_q8_0_to_q8_0_p(src.data(), packed.data(), N, K);
            ref_unpack_q8_0_p_to_q8_0(packed.data(), unpacked.data(), N, K);
            check(first_diff(src.data(), unpacked.data(), nbytes) == nbytes,
                  "reference pack->unpack is exact byte bijection");

            // Spot-check exact plane placement: row r, block b scale lands at N*K + (r*nb + b)*2.
            const size_t nb = static_cast<size_t>(K / 32);
            bool offsets_ok = true;
            for (int r = 0; r < N && offsets_ok; ++r) {
                for (size_t b = 0; b < nb && offsets_ok; ++b) {
                    const size_t blk = static_cast<size_t>(r) * nb + b;
                    const uint8_t* sblk = src.data() + blk * kQ80BlockBytes;
                    offsets_ok = packed[N * static_cast<size_t>(K) + blk * 2u] == sblk[0] &&
                                 packed[N * static_cast<size_t>(K) + blk * 2u + 1u] == sblk[1] &&
                                 first_diff(packed.data() + static_cast<size_t>(r) * K + b * 32u,
                                            sblk + 2, 32) == 32;
                }
            }
            check(offsets_ok, "Q8_0_P planar offsets: qs at row*K, scales at N*K + (row*nb+b)*2");
        }
    }
}

void test_support_predicates() {
    namespace m = b70::lfm3::q8p_moe;
    constexpr uint32_t Q8 = b70::GGML_Q8_0;

    check(m::q8p_moe_supported(Q8, 64, 1536, 2048), "q8p_moe_supported valid 64x1536x2048 Q8_0");
    check(m::q8p_moe_supported(Q8, 1, 15, 64), "q8p_moe_supported valid n_experts=1 K=64");
    check(!m::q8p_moe_supported(b70::GGML_Q4_0, 64, 1536, 2048), "q8p_moe_supported rejects GGML_Q4_0");
    check(!m::q8p_moe_supported(b70::GGML_Q8_0_P, 64, 1536, 2048), "q8p_moe_supported rejects already-Q8_0_P wtype");
    check(!m::q8p_moe_supported(Q8, 0, 1536, 2048), "q8p_moe_supported rejects n_experts=0");
    check(!m::q8p_moe_supported(Q8, -1, 1536, 2048), "q8p_moe_supported rejects n_experts=-1");
    check(!m::q8p_moe_supported(Q8, 64, 0, 2048), "q8p_moe_supported rejects N=0");
    check(!m::q8p_moe_supported(Q8, 64, -16, 2048), "q8p_moe_supported rejects N<0");
    check(!m::q8p_moe_supported(Q8, 64, 1536, 0), "q8p_moe_supported rejects K=0");
    check(!m::q8p_moe_supported(Q8, 64, 1536, -64), "q8p_moe_supported rejects K<0");
    check(!m::q8p_moe_supported(Q8, 64, 1536, 32), "q8p_moe_supported rejects K%64 != 0 (K=32)");
    check(!m::q8p_moe_supported(Q8, 64, 1536, 96), "q8p_moe_supported rejects K%64 != 0 (K=96)");

    // True 64-bit overflow of n_experts * N * K: (INT_MAX-63) = 2147483584 is a multiple of 64.
    constexpr int kBigK64 = std::numeric_limits<int>::max() - 63;
    static_assert(kBigK64 > 0 && (kBigK64 % 64) == 0);
    check(!m::q8p_moe_supported(Q8, 64, kBigK64, kBigK64),
          "q8p_moe_supported overflow rejection (n_experts*N*K wraps uint64_t)");
    check(!m::q8p_moe_supported(Q8, std::numeric_limits<int>::max(), kBigK64, kBigK64),
          "q8p_moe_supported overflow rejection with INT_MAX n_experts");
    check(!m::q8p_moe_supported(Q8, std::numeric_limits<int>::min(), 1536, 2048),
          "q8p_moe_supported rejects INT_MIN n_experts");

    check(m::q8p_embed_supported(Q8, 128000, 2048), "q8p_embed_supported valid vocab=128000 K=2048");
    check(!m::q8p_embed_supported(b70::GGML_Q4_0, 128000, 2048), "q8p_embed_supported rejects non-Q8_0 wtype");
    check(!m::q8p_embed_supported(Q8, 0, 2048), "q8p_embed_supported rejects vocab=0");
    check(!m::q8p_embed_supported(Q8, -5, 2048), "q8p_embed_supported rejects vocab<0");
    check(!m::q8p_embed_supported(Q8, 128000, 0), "q8p_embed_supported rejects K=0");
    check(!m::q8p_embed_supported(Q8, 128000, 32), "q8p_embed_supported rejects K%64 != 0 (K=32)");
    // Huge dims must execute without UB (UBSan traps unguarded signed overflow here) and obey the exact domain contract:
    // K % 64 == 0 and q8p_expert_bytes(vocab, K) <= INT64_MAX. With int32 vocab and K, max bytes = ~4.90e18 < INT64_MAX,
    // so positive int32 dims with K % 64 == 0 MUST be accepted, and a non-multiple-of-64 K MUST be rejected.
    const int max_i32 = std::numeric_limits<int>::max();
    const size_t expected_huge_emb = static_cast<size_t>(max_i32) * static_cast<size_t>(kBigK64 / 32) * kQ80BlockBytes;
    static_assert(sizeof(size_t) == 8);
    check(static_cast<unsigned long long>(expected_huge_emb) <=
              static_cast<unsigned long long>(std::numeric_limits<int64_t>::max()),
          "test premise: max int32 vocab*K/32*34 fits int64_t");
    check(m::q8p_expert_bytes(max_i32, kBigK64) == expected_huge_emb,
          "q8p_expert_bytes exact unwrapped size at max int32 dims");
    check(m::q8p_embed_supported(Q8, max_i32, kBigK64),
          "q8p_embed_supported accepts huge valid dims (K%64==0, bytes <= INT64_MAX)");
    check(!m::q8p_embed_supported(Q8, kBigK64, kBigK64 - 32),
          "q8p_embed_supported rejects huge vocab when K%64 != 0");
    check(!m::q8p_embed_supported(Q8, max_i32, -64),
          "q8p_embed_supported rejects negative K alongside huge vocab");
}

void test_expert_bytes() {
    namespace m = b70::lfm3::q8p_moe;
    for (int K : {64, 128, 1536, 2048}) {
        for (int N : {1, 15, 16, 17, 1536}) {
            const size_t expected = ref_q8p_bytes(N, K);
            check(m::q8p_expert_bytes(N, K) == expected, "q8p_expert_bytes exact size N=" + std::to_string(N) +
                  " K=" + std::to_string(K));
            check(m::q8p_expert_bytes(N, K) ==
                      static_cast<size_t>(N) * b70::ggml_row_bytes(b70::GGML_Q8_0_P, static_cast<uint64_t>(K)),
                  "q8p_expert_bytes matches ggml_row_bytes(GGML_Q8_0_P, K)*N");
        }
    }

    // Non-positive extents must be rejected (0 or exception), never wrap to a huge positive size.
    for (int bad_n : {0, -1, std::numeric_limits<int>::min()}) {
        bool rejected = false;
        try {
            rejected = (m::q8p_expert_bytes(bad_n, 64) == 0);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "q8p_expert_bytes rejects N<=0 without wrap");
    }
    for (int bad_k : {0, -64, std::numeric_limits<int>::min()}) {
        bool rejected = false;
        try {
            rejected = (m::q8p_expert_bytes(16, bad_k) == 0);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "q8p_expert_bytes rejects K<=0 without wrap");
    }

    // Huge positive extents: q8p_expert_bytes is exact and never wraps (two positive int32 dims fit size_t).
    const int big_n = std::numeric_limits<int>::max() - 63;
    const int big_k = std::numeric_limits<int>::max() - 63;
    const size_t expected_big =
        static_cast<size_t>(big_n) * (static_cast<size_t>(big_k) / 32u) * kQ80BlockBytes;
    check(m::q8p_expert_bytes(big_n, big_k) == expected_big,
          "q8p_expert_bytes huge dims returns exact unwrapped size_t");
}

void run_one_pack_case(int N, int K, const std::vector<uint8_t>& src, const std::string& label) {
    namespace m = b70::lfm3::q8p_moe;
    const size_t nbytes = ref_q8p_bytes(N, K);
    const size_t canary_len = 256u;
    std::vector<uint8_t> src_copy = src;

    std::vector<uint8_t> packed(nbytes + canary_len, 0xCDu);
    std::vector<uint8_t> expected(nbytes, 0u);
    ref_pack_q8_0_to_q8_0_p(src.data(), expected.data(), N, K);

    const bool ok_pack = m::pack_q8_0_to_q8_0_p_cpu(src.data(), packed.data(), N, K);
    check(ok_pack, label + ": pack returns true");
    const size_t diff_at = first_diff(packed.data(), expected.data(), nbytes);
    check(diff_at == nbytes,
          label + ": packed bytes match Q8_0_P reference layout (first diff at " + std::to_string(diff_at) + ")");
    bool canary_ok = true;
    for (size_t i = nbytes; i < nbytes + canary_len; ++i) {
        if (packed[i] != 0xCDu) { canary_ok = false; break; }
    }
    check(canary_ok, label + ": pack respects exact byte extent (canary intact)");
    check(first_diff(src.data(), src_copy.data(), nbytes) == nbytes, label + ": pack does not modify src");

    std::vector<uint8_t> unpacked(nbytes + canary_len, 0xABu);
    const bool ok_unpack = m::unpack_q8_0_p_to_q8_0_cpu(packed.data(), unpacked.data(), N, K);
    check(ok_unpack, label + ": unpack returns true");
    check(first_diff(unpacked.data(), src.data(), nbytes) == nbytes,
          label + ": unpack(pack(x)) == x bitwise (bijection)");
    bool u_canary_ok = true;
    for (size_t i = nbytes; i < nbytes + canary_len; ++i) {
        if (unpacked[i] != 0xABu) { u_canary_ok = false; break; }
    }
    check(u_canary_ok, label + ": unpack respects exact byte extent (canary intact)");

    // Independent reference unpack on packed output must also recover src.
    std::vector<uint8_t> ref_unpacked(nbytes, 0u);
    ref_unpack_q8_0_p_to_q8_0(packed.data(), ref_unpacked.data(), N, K);
    check(first_diff(ref_unpacked.data(), src.data(), nbytes) == nbytes,
          label + ": reference unpack of moe-packed buffer recovers src");
}

void test_pack_unpack_bijection_grid() {
    for (int K : {64, 128, 1536, 2048}) {
        for (int N : {1, 15, 16, 17, 1536}) {
            const std::string tag = "N=" + std::to_string(N) + " K=" + std::to_string(K);
            run_one_pack_case(N, K, make_q8_0_tensor(N, K, 0, 0xA5A5u + static_cast<uint64_t>(N * 131 + K), 0xFFFFu), tag + " mixed-special");
            run_one_pack_case(N, K, make_q8_0_tensor(N, K, 4, 0x5A5Au + static_cast<uint64_t>(N + K * 7), 0xFFFFu), tag + " random");
            run_one_pack_case(N, K, make_q8_0_tensor(N, K, 1, 11u, 0x8000u), tag + " qs=-128 sc=-0.0");
            run_one_pack_case(N, K, make_q8_0_tensor(N, K, 2, 12u, 0x7C00u), tag + " qs=+127 sc=+Inf");
            run_one_pack_case(N, K, make_q8_0_tensor(N, K, 3, 13u, 0x0001u), tag + " qs=alt sc=subnormal");
        }
    }
    // Every special FP16 scale pattern tested exhaustively as a uniform tensor scale at two shapes.
    for (size_t s = 0; s < kNumSpecialScales; ++s) {
        const uint16_t sc = kSpecialFp16Scales[s];
        run_one_pack_case(17, 64, make_q8_0_tensor(17, 64, 0, s + 100u, sc),
                          "uniform special fp16 scale");
        run_one_pack_case(15, 128, make_q8_0_tensor(15, 128, 4, s + 500u, sc),
                          "uniform special fp16 scale K=128");
    }
}

void test_geometry_and_scratch_helpers() {
    namespace m = b70::lfm3::q8p_moe;
    const int imax = std::numeric_limits<int>::max();

    // q8p_moe_launchable(top_k, ff_exp, n_embd, n_experts) domain boundaries.
    check(m::q8p_moe_launchable(1, 64, 64, 1), "q8p_moe_launchable minimal valid shape");
    check(m::q8p_moe_launchable(16, 16384, 16384, 256), "q8p_moe_launchable maximum valid shape");
    check(m::q8p_moe_launchable(4, 1536, 2048, 64), "q8p_moe_launchable LFM2.5-24B-A2B shape");
    check(!m::q8p_moe_launchable(0, 1536, 2048, 64) && !m::q8p_moe_launchable(-1, 1536, 2048, 64) &&
              !m::q8p_moe_launchable(17, 1536, 2048, 64) && !m::q8p_moe_launchable(imax, 1536, 2048, 64),
          "q8p_moe_launchable rejects top_k outside 1..16");
    check(!m::q8p_moe_launchable(4, 1536, 2048, 0) && !m::q8p_moe_launchable(4, 1536, 2048, -1) &&
              !m::q8p_moe_launchable(4, 1536, 2048, 257) && !m::q8p_moe_launchable(4, 1536, 2048, imax),
          "q8p_moe_launchable rejects n_experts outside 1..256");
    check(!m::q8p_moe_launchable(4, 0, 2048, 64) && !m::q8p_moe_launchable(4, -64, 2048, 64) &&
              !m::q8p_moe_launchable(4, 32, 2048, 64) && !m::q8p_moe_launchable(4, 96, 2048, 64) &&
              !m::q8p_moe_launchable(4, 16448, 2048, 64),
          "q8p_moe_launchable rejects bad ff_exp (0/negative/K%64!=0/>16384)");
    check(!m::q8p_moe_launchable(4, 1536, 0, 64) && !m::q8p_moe_launchable(4, 1536, -64, 64) &&
              !m::q8p_moe_launchable(4, 1536, 32, 64) && !m::q8p_moe_launchable(4, 1536, 96, 64) &&
              !m::q8p_moe_launchable(4, 1536, 16448, 64),
          "q8p_moe_launchable rejects bad n_embd (0/negative/K%64!=0/>16384)");

    // q8p_moe_dpas_shape(ff_exp, n_embd): >=1024 and multiple of 256 on both sides.
    check(m::q8p_moe_dpas_shape(1024, 1024) && m::q8p_moe_dpas_shape(1536, 2048) &&
              m::q8p_moe_dpas_shape(16384, 16384),
          "q8p_moe_dpas_shape accepts valid DPAS shapes");
    check(!m::q8p_moe_dpas_shape(768, 2048) && !m::q8p_moe_dpas_shape(2048, 768) &&
              !m::q8p_moe_dpas_shape(1280, 2048 - 32) && !m::q8p_moe_dpas_shape(1025, 1024) &&
              !m::q8p_moe_dpas_shape(0, 1024) && !m::q8p_moe_dpas_shape(1024, -1024) &&
              !m::q8p_moe_dpas_shape(imax, imax),
          "q8p_moe_dpas_shape rejects below-minimum and non-multiple-of-256 dims");

    // chunk_rows(M, top_k) = min(M, kMaxPairs / top_k).
    for (int top_k = 1; top_k <= m::kMaxTopK; ++top_k) {
        for (int M : {1, 2, 7, 8, 64, 128, 255, 256, 512, 1024, 4096}) {
            const int exp_rows = std::min(M, m::kMaxPairs / top_k);
            check(m::chunk_rows(M, top_k) == exp_rows,
                  "chunk_rows(M=" + std::to_string(M) + ", top_k=" + std::to_string(top_k) + ")");
        }
    }
    check(m::chunk_rows(256, 4) == 256 && m::chunk_rows(256, 16) == 64 && m::chunk_rows(4096, 4) == 256,
          "chunk_rows concrete boundary values");

    // max_tiles(pairs, n_experts) = min(pairs, pairs / kTileHits + n_experts + 1).
    for (int pairs : {1, 2, 7, 8, 9, 16, 64, 255, 256, 1024}) {
        for (int ne : {1, 2, 4, 64, 256}) {
            const int exp_tiles = std::min(pairs, pairs / m::kTileHits + ne + 1);
            check(m::max_tiles(pairs, ne) == exp_tiles,
                  "max_tiles(pairs=" + std::to_string(pairs) + ", ne=" + std::to_string(ne) + ")");
        }
    }

    // DPAS tiles hold 16 hits in 128-byte records: max_dpas_tiles(pairs, n_experts) = min(pairs, pairs / 16 + n_experts + 1).
    check(m::kTileHits == 8 && m::kDpasTileHits == 16 && m::kTileDwords<m::kTileHits> == 16 &&
              m::kTileDwords<m::kDpasTileHits> == 32 && m::kDpasTileHits + 2 <= m::kTileDwords<m::kDpasTileHits>,
          "tile records: 8 hits in 64 bytes (exact), 16 hits in 128 bytes (DPAS)");
    for (int pairs : {1, 2, 7, 8, 9, 15, 16, 17, 32, 64, 255, 256, 1024}) {
        for (int ne : {1, 2, 4, 64, 256}) {
            check(m::max_dpas_tiles(pairs, ne) == std::min(pairs, pairs / 16 + ne + 1) &&
                      m::max_dpas_tiles(pairs, ne) == m::max_tiles_for<16>(pairs, ne) &&
                      m::max_tiles(pairs, ne) == m::max_tiles_for<8>(pairs, ne) &&
                      m::max_dpas_tiles(pairs, ne) <= m::max_tiles(pairs, ne),
                  "max_dpas_tiles(pairs=" + std::to_string(pairs) + ", ne=" + std::to_string(ne) + ")");
        }
    }
    // Edge row counts, LFM2.5 shape (top_k=4, 64 experts): pairs = 4 M.
    struct DpasEdge { int M, exact_tiles, dpas_tiles; };
    for (const DpasEdge& e : {DpasEdge{1, 4, 4}, DpasEdge{7, 28, 28}, DpasEdge{8, 32, 32}, DpasEdge{9, 36, 36},
                              DpasEdge{16, 64, 64}, DpasEdge{17, 68, 68}, DpasEdge{256, 193, 129}}) {
        const std::string tag = " M=" + std::to_string(e.M);
        const int pairs = e.M * 4;
        check(m::max_tiles(pairs, 64) == e.exact_tiles && m::max_dpas_tiles(pairs, 64) == e.dpas_tiles, "edge tile counts" + tag);
        const size_t exact_sb = m::q8p_moe_scratch_bytes(e.M, 4, 64, 1536, 2048, true);
        const size_t dpas_sb = m::q8p_moe_scratch_bytes(e.M, 4, 64, 1536, 2048, false);
        check(exact_sb == 64u + size_t(e.exact_tiles) * 64u, "edge exact scratch: 64-byte records" + tag);
        // Below kDpasMinRows there is no DPAS: the exact plan, byte for byte. From there on x records of 4352 bytes, 8192 per slot.
        check(dpas_sb == (e.M < 8 ? exact_sb
                                  : 64u + size_t(e.dpas_tiles) * 128u + size_t(e.M) * 4352u + size_t(pairs) * 8192u),
              "edge DPAS scratch: 128-byte records" + tag);
        // try_launch_moe_q8p carves the plan, x records and slots in this order, each on a cache line; verify rows take the exact plan
        // from the same allocation.
        const size_t x_at = m::plan_bytes<m::kDpasTileHits>(pairs, 64), slots_at = x_at + size_t(e.M) * m::record_bytes(2048);
        check(x_at % 64u == 0 && slots_at % 64u == 0 && (e.M < 8 || slots_at + size_t(pairs) * 8192u == dpas_sb) && dpas_sb >= exact_sb,
              "edge DPAS scratch layout" + tag);
    }
    // No routing needs more tiles than the plan has room for: sum over the experts and the invalid bucket of ceil(hits / TILE_HITS).
    for (int M : {1, 7, 8, 9, 16, 17, 256}) {
        for (int top_k : {1, 4, 16}) {
            const int pairs = m::chunk_rows(M, top_k) * top_k;
            for (int ne : {1, 8, 64, 256}) {
                for (int hits : {1, 7, 8, 9, 15, 16, 17}) {   // `hits` pairs per bucket while they last, the rest in the last bucket
                    int left = pairs, tiles8 = 0, tiles16 = 0;
                    for (int b = 0; b <= ne; ++b) {
                        const int n = b == ne ? left : std::min(left, hits);
                        tiles8 += (n + 7) / 8, tiles16 += (n + 15) / 16, left -= n;
                    }
                    check(tiles8 <= m::max_tiles(pairs, ne) && tiles16 <= m::max_dpas_tiles(pairs, ne),
                          "tiles fit the plan M=" + std::to_string(M) + " top_k=" + std::to_string(top_k) + " ne=" + std::to_string(ne) +
                              " hits=" + std::to_string(hits));
                }
            }
        }
    }

    // record_bytes(K): rounded-x record (2B/elem hi+lo codes + 4B/block step), padded up to 64B.
    for (int K : {32, 64, 96, 128, 1024, 1536, 2048, 16384}) {
        const size_t expected_rec = (static_cast<size_t>(K) * 2u + static_cast<size_t>(K / 32) * 4u + 63u) & ~size_t(63);
        check(m::record_bytes(K) == expected_rec && m::record_bytes(K) % 64u == 0,
              "record_bytes(K=" + std::to_string(K) + ") exact and 64B aligned");
    }

    // q8p_code_offset / q8p_scale_offset partition the exact Q8_0_P byte extent with no overlap or gap.
    for (int N : {1, 15, 16, 17}) {
        for (int K : {64, 128, 1536}) {
            const size_t nb = static_cast<size_t>(K / 32);
            const size_t total = m::q8p_expert_bytes(N, K);
            std::vector<int> cover(total, 0);
            bool offsets_ok = true;
            for (size_t r = 0; r < static_cast<size_t>(N); ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    const size_t co = m::q8p_code_offset(K, r, b);
                    const size_t so = m::q8p_scale_offset(N, K, r, b);
                    offsets_ok = offsets_ok && co == r * static_cast<size_t>(K) + b * 32u &&
                                 so == static_cast<size_t>(N) * static_cast<size_t>(K) +
                                           (r * nb + b) * 2u &&
                                 co + 32u <= static_cast<size_t>(N) * static_cast<size_t>(K) && so + 2u <= total;
                    for (size_t i = 0; i < 32u && co + i < total; ++i) cover[co + i] += 1;
                    for (size_t i = 0; i < 2u && so + i < total; ++i) cover[so + i] += 1;
                }
            }
            bool exact_partition = true;
            for (int c : cover)
                if (c != 1) exact_partition = false;
            check(offsets_ok && exact_partition,
                  "q8p_code_offset/q8p_scale_offset exact non-overlapping N=" + std::to_string(N) +
                      " K=" + std::to_string(K));
        }
    }

    // q8p_moe_scratch_bytes: 0 for refused shapes; plan-only for exact/small-M/non-DPAS-shape, plus DPAS areas otherwise.
    for (int max_m : {1, 2, 7, 8, 16, 256, 1024}) {
        for (int top_k : {1, 4, 16}) {
            for (int dims : {0, 1, 2}) {
                const int ff = dims == 1 ? 1024 : 1536;   // dims 0 and 2 differ in n_embd below
                const int emb = dims == 0 ? 768 : 2048;   // dims==0 -> non-DPAS emb (768 % 256 != 0)
                for (bool exact_only : {false, true}) {
                    const size_t rows = static_cast<size_t>(m::chunk_rows(max_m, top_k));
                    const size_t pairs = rows * static_cast<size_t>(top_k);
                    const size_t plan = 64u + static_cast<size_t>(m::max_tiles(static_cast<int>(pairs), 64)) * 64u;
                    const size_t dpas_plan = 64u + static_cast<size_t>(m::max_dpas_tiles(static_cast<int>(pairs), 64)) * 128u;
                    const bool use_dpas = !exact_only && max_m >= m::kDpasMinRows && m::q8p_moe_dpas_shape(ff, emb);
                    const size_t expected_sb = use_dpas
                        ? dpas_plan + rows * m::record_bytes(emb) + pairs * static_cast<size_t>(emb) * 4u
                        : plan;
                    check(m::q8p_moe_scratch_bytes(max_m, top_k, 64, ff, emb, exact_only) == expected_sb,
                          "q8p_moe_scratch_bytes exact formula max_m=" + std::to_string(max_m) +
                              " top_k=" + std::to_string(top_k) + " exact_only=" + (exact_only ? "1" : "0") +
                              " dims=" + std::to_string(dims));
                }
            }
        }
    }
    check(m::q8p_moe_scratch_bytes(256, 4, 64, 1536, 2048, true) == 12416u &&
              m::q8p_moe_scratch_bytes(256, 4, 64, 1536, 2048, false) == 9519296u,
          "q8p_moe_scratch_bytes LFM reference values match static_asserts");
    check(m::q8p_moe_scratch_bytes(0, 4, 64, 1536, 2048, true) == 0u &&
              m::q8p_moe_scratch_bytes(-1, 4, 64, 1536, 2048, false) == 0u &&
              m::q8p_moe_scratch_bytes(16, 0, 64, 1536, 2048, true) == 0u &&
              m::q8p_moe_scratch_bytes(16, 17, 64, 1536, 2048, true) == 0u &&
              m::q8p_moe_scratch_bytes(16, 4, 300, 1536, 2048, true) == 0u &&
              m::q8p_moe_scratch_bytes(16, 4, 64, 32, 2048, true) == 0u,
          "q8p_moe_scratch_bytes returns 0 for invalid max_m or launch shape");

    // PlanKernel reciprocal constant: (65536 + top_k - 1) / top_k gives exact slot / top_k for every slot < 1024.
    for (int top_k = 1; top_k <= 16; ++top_k) {
        const uint32_t tk = static_cast<uint32_t>(top_k);
        const uint32_t recip = (65536u + tk - 1u) / tk;
        bool recip_ok = true;
        for (uint32_t slot = 0; slot < static_cast<uint32_t>(m::kMaxPairs); ++slot) {
            if (((slot * recip) >> 16) != slot / tk) {
                recip_ok = false;
                break;
            }
        }
        check(recip_ok, "recip (65536+top_k-1)/top_k exact division for slot<1024 at top_k=" + std::to_string(top_k));
    }
}

void test_pack_unpack_null_and_alias_rejection() {
    namespace m = b70::lfm3::q8p_moe;
    const int N = 16, K = 64;
    const size_t nbytes = ref_q8p_bytes(N, K);
    const std::vector<uint8_t> src = make_q8_0_tensor(N, K, 0, 0xC0FFEE11ull, 0xFFFFu);
    std::vector<uint8_t> planar(nbytes, 0u);
    check(m::pack_q8_0_to_q8_0_p_cpu(src.data(), planar.data(), N, K), "null/alias test setup pack succeeds");

    std::vector<uint8_t> dst(nbytes, 0xA5u);
    const std::vector<uint8_t> dst_before = dst;
    check(!m::pack_q8_0_to_q8_0_p_cpu(nullptr, dst.data(), N, K), "pack rejects src==nullptr");
    check(first_diff(dst.data(), dst_before.data(), nbytes) == nbytes, "pack src==nullptr leaves dst untouched");
    check(!m::pack_q8_0_to_q8_0_p_cpu(src.data(), nullptr, N, K), "pack rejects dst==nullptr");
    check(!m::pack_q8_0_to_q8_0_p_cpu(nullptr, nullptr, N, K), "pack rejects src==dst==nullptr");

    check(!m::unpack_q8_0_p_to_q8_0_cpu(nullptr, dst.data(), N, K), "unpack rejects src==nullptr");
    check(first_diff(dst.data(), dst_before.data(), nbytes) == nbytes, "unpack src==nullptr leaves dst untouched");
    check(!m::unpack_q8_0_p_to_q8_0_cpu(planar.data(), nullptr, N, K), "unpack rejects dst==nullptr");
    check(!m::unpack_q8_0_p_to_q8_0_cpu(nullptr, nullptr, N, K), "unpack rejects src==dst==nullptr");

    std::vector<uint8_t> alias_pack = src;
    const std::vector<uint8_t> alias_pack_before = alias_pack;
    check(!m::pack_q8_0_to_q8_0_p_cpu(alias_pack.data(), alias_pack.data(), N, K), "pack rejects src==dst alias");
    check(first_diff(alias_pack.data(), alias_pack_before.data(), nbytes) == nbytes,
          "pack src==dst alias leaves buffer untouched");

    std::vector<uint8_t> alias_unpack = planar;
    const std::vector<uint8_t> alias_unpack_before = alias_unpack;
    check(!m::unpack_q8_0_p_to_q8_0_cpu(alias_unpack.data(), alias_unpack.data(), N, K), "unpack rejects src==dst alias");
    check(first_diff(alias_unpack.data(), alias_unpack_before.data(), nbytes) == nbytes,
          "unpack src==dst alias leaves buffer untouched");
}

void test_pack_unpack_invalid_rejection() {
    namespace m = b70::lfm3::q8p_moe;
    struct BadShape { int N; int K; };
    // Domain-invalid shapes guaranteed rejected without buffer access (never pass huge valid-looking dims
    // with a small buffer, which would violate the caller buffer-size contract).
    const BadShape bad_shapes[] = {
        {0, 64}, {-1, 64}, {std::numeric_limits<int>::min(), 64},
        {16, 0}, {16, -64}, {16, std::numeric_limits<int>::min()},
        {16, 33}, {16, 17}, {16, -33}, {16, 31},
    };
    const size_t cap = 4096u;
    for (const auto& bs : bad_shapes) {
        std::vector<uint8_t> src(cap, 0x3Cu);
        std::vector<uint8_t> dst(cap, 0xA7u);
        std::vector<uint8_t> dst_before = dst;
        const bool ok_p = m::pack_q8_0_to_q8_0_p_cpu(src.data(), dst.data(), bs.N, bs.K);
        check(!ok_p, "pack rejects invalid shape N=" + std::to_string(bs.N) + " K=" + std::to_string(bs.K));
        check(first_diff(dst.data(), dst_before.data(), cap) == cap,
              "pack leaves dst untouched on rejected invalid shape");

        std::fill(dst.begin(), dst.end(), 0xA7u);
        const bool ok_u = m::unpack_q8_0_p_to_q8_0_cpu(src.data(), dst.data(), bs.N, bs.K);
        check(!ok_u, "unpack rejects invalid shape N=" + std::to_string(bs.N) + " K=" + std::to_string(bs.K));
        check(first_diff(dst.data(), dst_before.data(), cap) == cap,
              "unpack leaves dst untouched on rejected invalid shape");
    }
}
}  // namespace

int main() {
#if defined(B70_SHARED_HOST_ONLY)
    std::cout << "B70_SHARED_HOST_ONLY=1\n";
#else
    std::cout << "B70_SHARED_HOST_ONLY=0\n";
#endif
#if B70_TEST_HAS_Q80_P_REPACK
    std::cout << "Q8_0_P_REPACK_HEADER_PRESENT=1\n";
#else
    std::cout << "Q8_0_P_REPACK_HEADER_PRESENT=0\n";
#endif

    // 1. Always validate the exact Q8_0_P binary layout reference (from xe2_gemv.hpp / gguf.hpp contract).
    test_layout_reference_contract();
    std::cout << "LAYOUT_REFERENCE_CHECKS_DONE failures_so_far=" << g_failures << "\n";

    test_support_predicates();
    test_expert_bytes();
    test_geometry_and_scratch_helpers();
    test_pack_unpack_bijection_grid();
    test_pack_unpack_invalid_rejection();
    test_pack_unpack_null_and_alias_rejection();
    std::cout << "LFM3_Q8P_MOE_HEADER_PRESENT=1\n";

    std::cout << "CHECKS=" << g_checks << " FAILURES=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
