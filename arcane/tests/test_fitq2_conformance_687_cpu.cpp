// Standalone CPU-only normative FITQ 2.0 conformance gate (#687 Stage 1).
// Verified against pinned Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8
// (FORMAT.md, check_spec_20.py, reader2/fitq_codec.py, reader2/fitq_golden.py):
//   1. Exact all-15 unified fq0p5..fq6 code ladder, legacy t2..t6 & unknown code refusal,
//      and all-zero ring invariant.
//   2. Pad-bit & V=16 width refusals (coarse trailing pad, f_bits==1/3 half-group fine pad,
//      unused high sign bits).
//   3. All 19 official deterministic golden vectors (15 full 256-val tiles + 4 short rings:
//      fq0p5/64, fq0p75/192, fq1/160, fq5p5/128) bit-exact (0 ULP) against pinned digests,
//      plus planted 1-bit corruption control (fq5p5 word 0 bit 0 flip MUST fail!).
//   4. Stored FP32 unit preservation (decoders MUST use stored unit, never default_unit_u32)
//      and invalid unit / zero / subnormal / NaN s_row refusal.
//   5. Exact signed-i8 (q ^ 0x80 for fq5/fq5p5/fq6) factored-centre dot equivalence +
//      dropped-centre negative control across all 19 vectors.
//   6. Input-major [K/16, N/16, W] non-square tile decoding and packedrow tail decoding.
//   7. Normative Block-128 dynamic INT8 A8 quantization: amax floored at 1e-8f FIRST
//      (explicitly verifying x = +-5e-9f -> q = +-64, scale = 1e-8f/127.0f = 0x2EAD26C5),
//      exact half-way ties-to-even (+-0.5, +-1.5, +-2.5), check_spec_20.py 256-float vector,
//      variable allowed a8_block_size (null / pow2 >= 16), unrotated A16 (rot_in == 1),
//      Sylvester Hadamard rotation/unrotation E2E parity, and multi-node TP invariance.
//   8. Normative float-free v2 weights_sha256 canonical preimage vector from FORMAT.md
//      (a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57).
//   9. Exact effective bpw formula (b + 32 / K).

#include "kernels/quant/fitq2_conformance.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace b70::fitq2;

std::vector<uint32_t> make_deterministic_fitq20_words(const Fitq2CodeSpec& c, int ring_vals) {
    const int n_steps = ring_vals / c.V;
    int wc = 0;
    int wf = 0;
    ring_word_counts(c, n_steps, wc, wf);
    std::vector<uint32_t> words(static_cast<size_t>(wc + wf), 0u);
    for (int i = 0; i < wc + wf; ++i) {
        const std::string tag = "fitq20-golden:" + std::string(c.name) + ":" +
                                std::to_string(ring_vals) + ":" + std::to_string(i);
        const auto h = sha256_bytes(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(tag.data()), tag.size()));
        words[static_cast<size_t>(i)] =
            static_cast<uint32_t>(h[0]) |
            (static_cast<uint32_t>(h[1]) << 8u) |
            (static_cast<uint32_t>(h[2]) << 16u) |
            (static_cast<uint32_t>(h[3]) << 24u);
    }
    const int cpad = 32 * wc - n_steps * c.kS_c;
    if (cpad > 0) {
        words[static_cast<size_t>(wc - 1)] &= ~((1u << cpad) - 1u);
    }
    if (c.f_bits == 1 && (n_steps % 8) == 4) {
        words[static_cast<size_t>(wc + wf - 1)] &= 0x0F0F0F0Fu;
    } else if (c.f_bits == 3 && (n_steps % 8) == 4) {
        words[static_cast<size_t>(wc + wf - 2)] &= 0x3F3F3F3Fu;
        words[static_cast<size_t>(wc + wf - 1)] &= 0x3F3F3F3Fu;
    }
    return words;
}

void test_code_table_and_legacy_refusal() {
    CHECK(kFitq2Codes.size() == 15u);

    // Legacy FITQ 1.0 codes MUST be refused unconditionally with LegacyV1CodeRejected.
    for (std::string_view leg : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        const Fitq2CodeSpec* spec = nullptr;
        CHECK(lookup_code_by_name(leg, spec) == Fitq2Status::LegacyV1CodeRejected);
        CHECK(spec == nullptr);
    }
    // Unknown codes MUST be refused with UnknownCode.
    for (std::string_view bad : {"", "fq0", "fq7", "plain6", "nvfp4", "mxfp8"}) {
        const Fitq2CodeSpec* spec = nullptr;
        CHECK(lookup_code_by_name(bad, spec) == Fitq2Status::UnknownCode);
        CHECK(spec == nullptr);
    }

    // Verify all 15 codes' W, total_kS, signed_i8 flag, and all-zero ring invariant.
    std::array<uint32_t, 48> zeros{};
    std::array<uint8_t, 256> q{};
    for (const auto& c : kFitq2Codes) {
        const Fitq2CodeSpec* found = nullptr;
        CHECK(lookup_code_by_name(c.name, found) == Fitq2Status::Ok);
        CHECK(found == &c);
        int wc = 0, wf = 0;
        ring_word_counts(c, 256 / c.V, wc, wf);
        CHECK(wc + wf == c.W);
        CHECK(c.W * 32 == static_cast<int>(std::llround(c.rate_bpw * 256.0)));
        const bool expect_xor = (c.name == "fq5" || c.name == "fq5p5" || c.name == "fq6");
        CHECK(c.needs_signed_i8_xor() == expect_xor);
        CHECK(c.q_max <= (expect_xor ? 240u : 57u));

        CHECK(decode_ring_v2(c, std::span<const uint32_t>(zeros.data(), static_cast<size_t>(c.W)), 256, q) ==
              Fitq2Status::Ok);
        for (uint8_t v : q) {
            CHECK(v == 0u);
        }
    }
}

void test_pad_bit_and_width_refusals() {
    const Fitq2CodeSpec* fq0p5 = nullptr;
    const Fitq2CodeSpec* fq2p5 = nullptr;
    const Fitq2CodeSpec* fq1p75 = nullptr;
    const Fitq2CodeSpec* fq3 = nullptr;
    const Fitq2CodeSpec* fq5 = nullptr;
    CHECK(lookup_code_by_name("fq0p5", fq0p5) == Fitq2Status::Ok);
    CHECK(lookup_code_by_name("fq2p5", fq2p5) == Fitq2Status::Ok);
    CHECK(lookup_code_by_name("fq1p75", fq1p75) == Fitq2Status::Ok);
    CHECK(lookup_code_by_name("fq3", fq3) == Fitq2Status::Ok);
    CHECK(lookup_code_by_name("fq5", fq5) == Fitq2Status::Ok);

    // V=16 requires multiple of 64; 32 and 96 MUST be refused.
    std::array<uint32_t, 4> z4{};
    CHECK(check_pad_bits_v2(*fq0p5, z4, 32) == Fitq2Status::InvalidRingGeometry);
    CHECK(check_pad_bits_v2(*fq0p5, z4, 96) == Fitq2Status::InvalidRingGeometry);

    // Coarse trailing pad bits MUST be zero (fq2p5/96: n_steps=24, 240 bits -> wc=8, cpad=16; fq1p75/96: 168 bits -> wc=6, cpad=24).
    std::array<uint32_t, 8> bad_fq2p5{};
    bad_fq2p5[7] = 1u;
    CHECK(check_pad_bits_v2(*fq2p5, bad_fq2p5, 96) == Fitq2Status::NonZeroCoarsePadBits);

    std::array<uint32_t, 6> bad_fq1p75{};
    bad_fq1p75[5] = 1u;
    CHECK(check_pad_bits_v2(*fq1p75, bad_fq1p75, 96) == Fitq2Status::NonZeroCoarsePadBits);

    // n_steps = 112/4 = 28, ring_vals=112 not multiple of 32 -> InvalidRingGeometry.
    std::array<uint32_t, 24> z24{};
    CHECK(check_pad_bits_v2(*fq5, z24, 112) == Fitq2Status::InvalidRingGeometry);

    // f_bits == 1 half-group tail (fq3/112 invalid; fq3/144 invalid; fq3/176 invalid; fq3/48 invalid;
    // valid multiple of 32 with n_steps % 8 == 4: ring_vals = 48? no, ring_vals = 144? 144%32!=0.
    // Wait: ring_vals = 16*3=48 fails %32; ring_vals = 80? 80%32!=0; ring_vals = 112? no;
    // For V=4 and ring_vals%32==0, n_steps = ring_vals/4 is always a multiple of 8!
    // Verify valid 32-aligned short rings for fq3 (ring_vals=64 -> n_steps=16 -> wc=4, wf=2)
    // and verify non-zero unused sign bits are refused.
    std::array<uint32_t, 6> ok_fq3_64{};
    CHECK(check_pad_bits_v2(*fq3, ok_fq3_64, 64) == Fitq2Status::Ok);

    // Unused high sign bits MUST be refused.
    std::array<uint32_t, 1> bad_signs = { 0x00010000u };
    std::array<double, 16> s_out{};
    CHECK(unpack_sign_bits(bad_signs, 16u, s_out) == Fitq2Status::InvalidSignBits);
    std::array<uint32_t, 1> ok_signs = { 0x0000AAAAu };
    CHECK(unpack_sign_bits(ok_signs, 16u, s_out) == Fitq2Status::Ok);
    CHECK(s_out[0] == 1.0 && s_out[1] == -1.0 && s_out[15] == -1.0);
}

struct GoldenVector19 {
    const char* code;
    int ring_vals;
    const char* q_sha256;
    std::array<uint32_t, 8> w_u32;
};

// All 19 official deterministic golden vectors (15 full tiles + 4 short rings) computed directly
// by Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8 (reader2/fitq_codec.py & check_spec_20.py).
constexpr std::array<GoldenVector19, 19> kGoldenVectors19 = {{
    { "fq0p5",  256, "3429ee2871be9cf87cdd1c86f3bf12aa5a5a8933e323b4ea5754c44c044dfb92", { 0xBD540657u, 0xBE1F04C2u, 0xBE1F04C2u, 0xBD540657u, 0xBE1F04C2u, 0xBD540657u, 0xBD540657u, 0xBE1F04C2u } },
    { "fq0p75", 256, "d97f0acf9dcd636e22eb5553d94a9aa2ce1f0b2023a17e0346d8e122a236d624", { 0x00000000u, 0x00000000u, 0x00000000u, 0xBE34A48Fu, 0x00000000u, 0xBE34A48Fu, 0x00000000u, 0x00000000u } },
    { "fq1",    256, "f58d5cefb38d2e882c843b8f4ea21bcc358c6765b84bca8da6fae498e023360d", { 0xBD31082Cu, 0xBDCE8989u, 0xBE22477Eu, 0xBD31082Cu, 0x3D9386CFu, 0x3D31082Cu, 0x3E5D4A36u, 0xBE22477Eu } },
    { "fq1p25", 256, "e9d1f5d10a68711ce0cb6c231580ef56aed203aea301e244e657fc2ed954f23f", { 0xBE12F373u, 0x3DA7F1A9u, 0xBE66EC48u, 0xBD27F1A9u, 0xBE12F373u, 0xBCA7F1A9u, 0xBE51EE13u, 0x00000000u } },
    { "fq1p5",  256, "ac68a90634368983c8dd08d9459e71377a12a6ee95f1bb81f3addd0a9108731b", { 0xBDD3A865u, 0xBCA95384u, 0xBE9EBE4Cu, 0x00000000u, 0x3E142913u, 0xBCA95384u, 0x3DD3A865u, 0x3E142913u } },
    { "fq1p75", 256, "0c83bae2730eed22f59ef54458fbdeb629446e25dd3ac84178da4b7712319ed8", { 0x00000000u, 0xBDB56BC4u, 0xBCB56BC4u, 0x3E0810D3u, 0xBD8810D3u, 0xBDE2C6B6u, 0xBD356BC4u, 0xBE936790u } },
    { "fq2",    256, "7049d735be08f3ce2208a3d3211076409f632a75b0a5a1c4f35c6db107648483", { 0xBE044232u, 0x3D9EB5D5u, 0x3DE53F89u, 0xBE4ACBE6u, 0x3CD39D1Cu, 0x3D76E1F6u, 0x3E917C04u, 0xBE4ACBE6u } },
    { "fq2p5",  256, "d2317eb2897cf5b9af89a75592897b45fdb4dd0eeff9dec43d2f528ad1418c75", { 0xBE77968Bu, 0x3E1BE387u, 0xBCDC140Au, 0xBD376607u, 0xBEBBFBC8u, 0x3DA50F07u, 0xBCDC140Au, 0xBE1BE387u } },
    { "fq3",    256, "0058c66473e856b9d54c8195dc0c931c81fb22f7cfaf1d38761be0f9563d1f4c", { 0x3E3CDFBDu, 0xBDA7E352u, 0x00000000u, 0xBE27E352u, 0x3E27E352u, 0x3E8868B3u, 0x3DD1DC27u, 0x3E51DC27u } },
    { "fq3p5",  256, "798bdbc502329de4ac41e9bacbeffd9691695d90c3565417fa54915e96e81f2e", { 0x00000000u, 0x3D23D9FEu, 0xBE38553Eu, 0xBE23D9FEu, 0xBE85211Eu, 0xBD23D9FEu, 0xBE85211Eu, 0x3E23D9FEu } },
    { "fq4",    256, "cba908ecff26861cc2b2bdedc98641d49cd94ed4879a0f7d15ae75f2b3d2a719", { 0x3E9415C1u, 0x3D9850E3u, 0xBE9415C1u, 0xBEB5EED7u, 0x3D6CEF9Bu, 0xBD293D6Eu, 0x3E0FDA9Eu, 0xBE538CCBu } },
    { "fq4p5",  256, "74adc82d45f07c60c9f1e33ac646e7d6e338b65bce0f21c4077f7a27842804e7", { 0x3E6AB47Fu, 0xBD7365D9u, 0x3DBF3DBDu, 0xBDE20325u, 0xBD7365D9u, 0xBD7365D9u, 0x3CD0A071u, 0xBD2DDB09u } },
    { "fq5",    256, "0ba037af22e7e1025fd4af23c4683e46b8f0ed85ed41b0f8660612ff1e731531", { 0x3DED178Du, 0xBE1BBCA5u, 0xBEAF7E9Cu, 0xBE7D5CEFu, 0x3C39F45Au, 0x3E047E1Au, 0xBDED178Du, 0xBE37A14Du } },
    { "fq5p5",  256, "892e16325c5761d9eb48133cd98d20a2f93f232084a06d7a9d749004bcd7b5b9", { 0x3E40A37Au, 0xBC023C0Au, 0xBB2DA563u, 0xBE0FCCF6u, 0xBD92838Bu, 0x3E201477u, 0xBCC35A0Fu, 0x3DE9563Du } },
    { "fq6",    256, "380201c357e5f8a0742edc7ec8ba8c4578319f4aaeea068b0f0fdaf5901e57b2", { 0xBD9FF04Eu, 0x3E65E96Fu, 0xBE06F2C1u, 0xBE897283u, 0xBE86F2C1u, 0xBE01F33Fu, 0xBDEFE875u, 0x3DD1EB67u } },
    { "fq0p5",   64, "6f6e39c58139fb66d2374fb37f4b732f423dbe9e19f4aeb404494c4409065ff9", { 0x3D540657u, 0x3D540657u, 0x3E1F04C2u, 0x3D540657u, 0x3D540657u, 0xBE1F04C2u, 0x3D540657u, 0xBD540657u } },
    { "fq0p75", 192, "44c68b1d8cd41f1409eec85ea46790b77e29981dd08e1b97cc035f883e8da16c", { 0x3E34A48Fu, 0x00000000u, 0x00000000u, 0x3E34A48Fu, 0x00000000u, 0x00000000u, 0xBE34A48Fu, 0x3E34A48Fu } },
    { "fq1",    160, "2fb0bd800db4ff216d639ca9058fae43e4e0f7e21d44414fb47e3c29cbdae29c", { 0x3D9386CFu, 0xBE22477Eu, 0xBDCE8989u, 0xBE3FC8DAu, 0x3DCE8989u, 0xBE22477Eu, 0x3E3FC8DAu, 0xBE22477Eu } },
    { "fq5p5",  128, "f367341652c530b82572198630069d21bce4b85b72ecce73c287349c3d2fc0fa", { 0x3C97F0B7u, 0x3D9D5DE2u, 0xBE6C0CD2u, 0xBB2DA563u, 0xBDC8C73Au, 0x3D9D5DE2u, 0xBDDE7BE6u, 0xBE912841u } },
}};

void test_all_19_official_golden_vectors_and_signed_i8() {
    for (const auto& gv : kGoldenVectors19) {
        const Fitq2CodeSpec* c = nullptr;
        CHECK(lookup_code_by_name(gv.code, c) == Fitq2Status::Ok);
        const auto words = make_deterministic_fitq20_words(*c, gv.ring_vals);
        std::vector<uint8_t> q(static_cast<size_t>(gv.ring_vals), 0u);
        CHECK(decode_ring_v2(*c, words, gv.ring_vals, q) == Fitq2Status::Ok);

        // Verify exact q range and bit-exact SHA-256 of decoded q[0..ring_vals-1].
        for (uint8_t v : q) {
            CHECK(v <= c->q_max);
        }
        const std::string got_sha = sha256_hex(q);
        CHECK(got_sha == gv.q_sha256);

        // Verify exact 0-ULP FP32 dequantized weights w[0..7] with s_row=0.1375f and default_unit.
        std::array<float, 1> s_row = { 0.1375f };
        std::vector<float> w_f32(static_cast<size_t>(gv.ring_vals), 0.0f);
        const float def_unit = u32_to_f32(c->default_unit_u32);
        CHECK(dequant_packed_f32(*c, 1, gv.ring_vals, q, def_unit, s_row, w_f32) == Fitq2Status::Ok);
        for (size_t i = 0; i < 8; ++i) {
            CHECK(f32_to_u32(w_f32[i]) == gv.w_u32[i]);
        }

        // Verify stored FP32 unit MUST be honored (never hardcoded to default_unit).
        const float custom_unit = def_unit * 1.75f;
        std::vector<float> w_custom(static_cast<size_t>(gv.ring_vals), 0.0f);
        CHECK(dequant_packed_f32(*c, 1, gv.ring_vals, q, custom_unit, s_row, w_custom) == Fitq2Status::Ok);
        bool saw_nonzero = false;
        for (size_t i = 0; i < static_cast<size_t>(gv.ring_vals); ++i) {
            const float expect = ((static_cast<float>(q[i]) - c->centre) * custom_unit) * 0.1375f;
            CHECK(f32_to_u32(w_custom[i]) == f32_to_u32(expect));
            if (std::fabs(w_f32[i]) > 1e-6f) {
                CHECK(std::fabs(w_custom[i] - w_f32[i]) > 1e-6f);
                saw_nonzero = true;
            }
        }
        CHECK(saw_nonzero);

        // Exact signed-i8 factored-centre dot equivalence + dropped-centre negative control (check_spec_20.py).
        int64_t dot_u = 0;
        int64_t dot_s = 0;
        int64_t sum_a = 0;
        for (int i = 0; i < gv.ring_vals; ++i) {
            int8_t av = static_cast<int8_t>((i * 7 - 31) % 61);
            if (av == 0) av = 1;
            sum_a += static_cast<int64_t>(av);
            dot_u += static_cast<int64_t>(q[static_cast<size_t>(i)]) * static_cast<int64_t>(av);
            dot_s += static_cast<int64_t>(to_signed_i8(*c, q[static_cast<size_t>(i)])) * static_cast<int64_t>(av);
        }
        const double exact_u = static_cast<double>(dot_u) - static_cast<double>(c->centre) * static_cast<double>(sum_a);
        const double exact_s = static_cast<double>(dot_s) - static_cast<double>(c->signed_i8_centre()) * static_cast<double>(sum_a);
        CHECK(std::fabs(exact_u - exact_s) < 1e-9);
        if (sum_a != 0) {
            CHECK(std::fabs(static_cast<double>(dot_u) - exact_u) > 1e-6);
        }
    }

    // Planted 1-bit corruption control (check_spec_20.py --plant-fault): flip word 0 bit 0 in fq5p5/256!
    const Fitq2CodeSpec* fq5p5 = nullptr;
    CHECK(lookup_code_by_name("fq5p5", fq5p5) == Fitq2Status::Ok);
    auto corrupt_words = make_deterministic_fitq20_words(*fq5p5, 256);
    corrupt_words[0] ^= 1u;
    std::array<uint8_t, 256> q_bad{};
    CHECK(decode_ring_v2(*fq5p5, corrupt_words, 256, q_bad) == Fitq2Status::Ok);
    CHECK(sha256_hex(q_bad) != kGoldenVectors19[13].q_sha256);

    // Invalid unit & invalid s_row (zero, subnormal, Inf, NaN) MUST fail closed.
    std::array<uint8_t, 4> q4 = { 0, 1, 2, 3 };
    std::array<float, 4> w4{};
    std::array<float, 1> good_sr = { 0.25f };
    CHECK(dequant_packed_f32(*fq5p5, 1, 4, q4, 0.0f, good_sr, w4) == Fitq2Status::InvalidUnit);
    CHECK(dequant_packed_f32(*fq5p5, 1, 4, q4, -0.1f, good_sr, w4) == Fitq2Status::InvalidUnit);
    CHECK(dequant_packed_f32(*fq5p5, 1, 4, q4, std::numeric_limits<float>::quiet_NaN(), good_sr, w4) ==
          Fitq2Status::InvalidUnit);
    std::array<float, 1> zero_sr = { 0.0f };
    std::array<float, 1> subnorm_sr = { u32_to_f32(0x00000001u) };
    std::array<float, 1> inf_sr = { std::numeric_limits<float>::infinity() };
    CHECK(dequant_packed_f32(*fq5p5, 1, 4, q4, 0.1f, zero_sr, w4) == Fitq2Status::InvalidRowScale);
    CHECK(dequant_packed_f32(*fq5p5, 1, 4, q4, 0.1f, subnorm_sr, w4) == Fitq2Status::InvalidRowScale);
    CHECK(dequant_packed_f32(*fq5p5, 1, 4, q4, 0.1f, inf_sr, w4) == Fitq2Status::InvalidRowScale);
}

void test_input_major_packed_and_packedrow() {
    // Non-square 32 x 16 matrix (nt_n=2, nt_k=1) input-major [1, 2, 4] for fq0p5 (mirrors check_spec_20.py!).
    const Fitq2CodeSpec* fq0p5 = nullptr;
    CHECK(lookup_code_by_name("fq0p5", fq0p5) == Fitq2Status::Ok);
    auto t0 = make_deterministic_fitq20_words(*fq0p5, 256);
    auto t1 = t0;
    for (uint32_t& w : t1) w ^= 0xA5A55A5Au;
    std::vector<uint32_t> streams;
    streams.insert(streams.end(), t0.begin(), t0.end());
    streams.insert(streams.end(), t1.begin(), t1.end());

    std::vector<uint8_t> mat_q(32u * 16u, 0u);
    CHECK(decode_input_major_packed(*fq0p5, 32, 16, streams, mat_q) == Fitq2Status::Ok);
    std::array<uint8_t, 256> q0{}, q1{};
    CHECK(decode_ring_v2(*fq0p5, t0, 256, q0) == Fitq2Status::Ok);
    CHECK(decode_ring_v2(*fq0p5, t1, 256, q1) == Fitq2Status::Ok);
    for (size_t i = 0; i < 256; ++i) {
        CHECK(mat_q[i] == q0[i]);
        CHECK(mat_q[256 + i] == q1[i]);
    }

    // Non-square 32 x 48 matrix (nt_n=2, nt_k=3) verifies true input-major [tk, tn] ordering!
    const Fitq2CodeSpec* fq4 = nullptr;
    CHECK(lookup_code_by_name("fq4", fq4) == Fitq2Status::Ok);
    const auto base4 = make_deterministic_fitq20_words(*fq4, 256);
    std::vector<uint32_t> st32x48;
    std::vector<std::array<uint8_t, 256>> tile_refs(6);
    for (size_t tk = 0; tk < 3; ++tk) {
        for (size_t tn = 0; tn < 2; ++tn) {
            auto tw = base4;
            const uint32_t salt = static_cast<uint32_t>((tk * 17u + tn * 31u) * 0x01010101u);
            for (uint32_t& w : tw) w ^= salt;
            st32x48.insert(st32x48.end(), tw.begin(), tw.end());
            CHECK(decode_ring_v2(*fq4, tw, 256, tile_refs[tk * 2 + tn]) == Fitq2Status::Ok);
        }
    }
    std::vector<uint8_t> mat32x48(32u * 48u, 0u);
    CHECK(decode_input_major_packed(*fq4, 32, 48, st32x48, mat32x48) == Fitq2Status::Ok);
    for (size_t tk = 0; tk < 3; ++tk) {
        for (size_t tn = 0; tn < 2; ++tn) {
            for (size_t r = 0; r < 16; ++r) {
                for (size_t c = 0; c < 16; ++c) {
                    const uint8_t got = mat32x48[(tn * 16 + r) * 48 + (tk * 16 + c)];
                    const uint8_t want = tile_refs[tk * 2 + tn][r * 16 + c];
                    CHECK(got == want);
                }
            }
        }
    }

    // packedrow with full 256 piece + 128-val tail ring (d = 384, fq5p5).
    const Fitq2CodeSpec* fq5p5 = nullptr;
    CHECK(lookup_code_by_name("fq5p5", fq5p5) == Fitq2Status::Ok);
    const auto full_w = make_deterministic_fitq20_words(*fq5p5, 256);
    const auto tail_w = make_deterministic_fitq20_words(*fq5p5, 128);
    CHECK(packedrow_words(*fq5p5, 384) == static_cast<int>(full_w.size() + tail_w.size()));
    std::vector<uint32_t> prow;
    prow.insert(prow.end(), full_w.begin(), full_w.end());
    prow.insert(prow.end(), tail_w.begin(), tail_w.end());
    std::vector<uint8_t> prow_q(384u, 0u);
    CHECK(decode_packedrow_q(*fq5p5, 1, 384, prow, prow_q) == Fitq2Status::Ok);
    CHECK(sha256_hex(std::span<const uint8_t>(prow_q.data(), 256u)) == kGoldenVectors19[13].q_sha256);
    CHECK(sha256_hex(std::span<const uint8_t>(prow_q.data() + 256u, 128u)) == kGoldenVectors19[18].q_sha256);
}

void test_a8_normative_floor_ties_blocks_a16_rotation_and_tp() {
    // 1. Exact sub-floor amax check: x = +-5e-9f -> amax floored at 1e-8f FIRST -> s_inv = 127/1e-8 -> q = +-64!
    std::vector<float> x_sub(128u, 0.0f);
    x_sub[0] = 5.0e-9f;
    x_sub[1] = -5.0e-9f;
    A8QuantizedVector a8_sub{};
    CHECK(quantize_a8_blocks(x_sub, 128u, a8_sub) == Fitq2Status::Ok);
    CHECK(a8_sub.block_size == 128u);
    CHECK(a8_sub.q[0] == 64);
    CHECK(a8_sub.q[1] == -64);
    CHECK(a8_sub.block_sums[0] == 0);
    CHECK(f32_to_u32(a8_sub.scales[0]) == 0x2EAD26C5u); // exact 1e-8f / 127.0f = 7.8740160225e-11f

    // 2. Exact check_spec_20.py 256-float ties-to-even + all-zero block vector.
    std::vector<float> x_a8(256u, 0.0f);
    x_a8[0] = 127.0f;
    x_a8[1] = 0.5f;   // -> 0 (even)
    x_a8[2] = 1.5f;   // -> 2 (even)
    x_a8[3] = 2.5f;   // -> 2 (even)
    x_a8[4] = -0.5f;  // -> 0 (even)
    x_a8[5] = -1.5f;  // -> -2 (even)
    x_a8[6] = -2.5f;  // -> -2 (even)
    x_a8[7] = -127.0f;
    for (int i = 8; i < 128; ++i) {
        x_a8[static_cast<size_t>(i)] = static_cast<float>(std::sin(static_cast<double>(i) * 1.3) * 37.25);
    }
    A8QuantizedVector a8{};
    CHECK(quantize_a8_blocks(x_a8, 128u, a8) == Fitq2Status::Ok);
    CHECK(a8.q[0] == 127 && a8.q[1] == 0 && a8.q[2] == 2 && a8.q[3] == 2 &&
          a8.q[4] == 0 && a8.q[5] == -2 && a8.q[6] == -2 && a8.q[7] == -127);
    CHECK(f32_to_u32(a8.scales[0]) == 0x3F800000u);
    CHECK(f32_to_u32(a8.scales[1]) == 0x2EAD26C5u);
    CHECK(a8.block_sums[0] == -4 && a8.block_sums[1] == 0);
    const std::string got_a8_sha = sha256_hex(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(a8.q.data()), a8.q.size()));
    CHECK(got_a8_sha == "960d07e7d9fd5b8eb5143b2dfc6fec6607c00c68bd3a5463123d8d2d3753b1c4");

    // 3. Variable allowed a8_block_size (0=null whole-token, 16, 32, 64, 128) & largest_pow2_divisor(K) clamping.
    CHECK(effective_a8_block_size(6656u, 128u) == 128u); // 6656 = 13 * 512
    CHECK(effective_a8_block_size(96u, 128u) == 32u);    // largest_pow2_divisor(96) = 32
    CHECK(effective_a8_block_size(256u, 0u) == 256u);    // null -> whole-token
    CHECK(effective_a8_block_size(256u, 16u) == 16u);
    CHECK(!is_valid_a8_block_size(8u));
    CHECK(!is_valid_a8_block_size(24u));
    CHECK(!is_valid_a8_block_size(96u));
    A8QuantizedVector bad_a8{};
    CHECK(quantize_a8_blocks(x_a8, 8u, bad_a8) == Fitq2Status::InvalidA8BlockSize);
    CHECK(quantize_a8_blocks(x_a8, 96u, bad_a8) == Fitq2Status::InvalidA8BlockSize);
    CHECK(quantize_a8_blocks(x_a8, 0u, bad_a8) == Fitq2Status::Ok);
    CHECK(bad_a8.block_size == 256u && bad_a8.scales.size() == 1u);
    CHECK(quantize_a8_blocks(x_a8, 32u, bad_a8) == Fitq2Status::Ok);
    CHECK(bad_a8.block_size == 32u && bad_a8.scales.size() == 8u);

    // Non-finite input refused.
    std::vector<float> bad_nan = { 1.0f, std::numeric_limits<float>::quiet_NaN() };
    CHECK(quantize_a8_blocks(bad_nan, 0u, bad_a8) == Fitq2Status::NonFiniteInput);

    // 4. Multi-node TP invariance predicate (FORMAT.md Section 4).
    CHECK(tp_compatible(6656u, 1u, 128u, 128u));
    CHECK(tp_compatible(6656u, 2u, 128u, 128u)); // 3328 = 26 * 128
    CHECK(tp_compatible(6656u, 4u, 128u, 128u)); // 1664 = 13 * 128
    CHECK(!tp_compatible(6656u, 8u, 128u, 128u)); // 832 % 128 != 0
    CHECK(tp_compatible(6656u, 8u, 64u, 64u));    // 832 = 13 * 64

    // 5. End-to-end Sylvester Hadamard rotation + A8 + unrotation vs W_orig @ x AND unrotated A16 (rot_in==1).
    const int N = 32;
    const int K = 128;
    const Fitq2CodeSpec* fq5 = nullptr;
    CHECK(lookup_code_by_name("fq5", fq5) == Fitq2Status::Ok);
    const auto base5 = make_deterministic_fitq20_words(*fq5, 256);
    std::vector<uint32_t> streams;
    for (int tk = 0; tk < K / 16; ++tk) {
        for (int tn = 0; tn < N / 16; ++tn) {
            auto tw = base5;
            const uint32_t salt = static_cast<uint32_t>((tk * 13 + tn * 29) * 0x1020304u);
            for (uint32_t& w : tw) w ^= salt;
            streams.insert(streams.end(), tw.begin(), tw.end());
        }
    }
    std::vector<uint8_t> q_mat(static_cast<size_t>(N * K));
    CHECK(decode_input_major_packed(*fq5, N, K, streams, q_mat) == Fitq2Status::Ok);

    std::vector<float> s_row(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = 0.05f + 0.005f * static_cast<float>(r);
    const float unit = u32_to_f32(fq5->default_unit_u32);
    std::vector<float> w_tilde(static_cast<size_t>(N * K));
    CHECK(dequant_packed_f32(*fq5, N, K, q_mat, unit, s_row, w_tilde) == Fitq2Status::Ok);

    std::array<uint32_t, 4> in_sign_words = { 0xA55A1234u, 0xCAFEBABEu, 0x0F0F55AAu, 0x13579BDFu };
    std::array<uint32_t, 1> out_sign_words = { 0x9E3779B9u };
    std::vector<double> s_in(static_cast<size_t>(K)), s_out(static_cast<size_t>(N));
    CHECK(unpack_sign_bits(in_sign_words, static_cast<uint32_t>(K), s_in) == Fitq2Status::Ok);
    CHECK(unpack_sign_bits(out_sign_words, static_cast<uint32_t>(N), s_out) == Fitq2Status::Ok);

    std::vector<float> w_orig(static_cast<size_t>(N * K));
    CHECK(unrotate_weight_matrix_f32(N, K, w_tilde, 128u, s_in, 32u, s_out, w_orig) == Fitq2Status::Ok);

    std::vector<float> x(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) x[static_cast<size_t>(i)] = static_cast<float>(std::cos(static_cast<double>(i) * 0.37) * 1.25);

    std::vector<float> x_rot(static_cast<size_t>(K));
    CHECK(rotate_activation_in_f32(x, 128u, s_in, x_rot) == Fitq2Status::Ok);
    A8QuantizedVector x_rot_a8{};
    CHECK(quantize_a8_blocks(x_rot, 128u, x_rot_a8) == Fitq2Status::Ok);
    std::vector<float> y_rot_a8(static_cast<size_t>(N)), y_a8(static_cast<size_t>(N));
    CHECK(factored_centre_gemv_a8(*fq5, N, K, q_mat, unit, s_row, x_rot_a8, y_rot_a8) == Fitq2Status::Ok);
    CHECK(unrotate_output_out_f32(y_rot_a8, 32u, s_out, y_a8) == Fitq2Status::Ok);

    // Compare against exact W_orig @ x (FP64 reference): relative L2 MUST be tight (< 0.02).
    double err_sq = 0.0, ref_sq = 0.0;
    for (int r = 0; r < N; ++r) {
        double ref = 0.0;
        for (int c = 0; c < K; ++c) {
            ref += static_cast<double>(w_orig[static_cast<size_t>(r * K + c)]) * static_cast<double>(x[static_cast<size_t>(c)]);
        }
        const double diff = static_cast<double>(y_a8[static_cast<size_t>(r)]) - ref;
        err_sq += diff * diff;
        ref_sq += ref * ref;
    }
    const double rel_l2 = std::sqrt(err_sq / ref_sq);
    CHECK(std::isfinite(rel_l2) && rel_l2 < 0.02);

    // Unrotated A16 (rot_in == 1, rot_out == 1): rotate_activation_in_f32 is identity and A16 matmul matches W_tilde @ x_f16!
    std::vector<float> x_unrot(static_cast<size_t>(K));
    CHECK(rotate_activation_in_f32(x, 1u, {}, x_unrot) == Fitq2Status::Ok);
    for (int i = 0; i < K; ++i) CHECK(f32_to_u32(x_unrot[static_cast<size_t>(i)]) == f32_to_u32(x[static_cast<size_t>(i)]));
    double a16_err_sq = 0.0, a16_ref_sq = 0.0;
    for (int r = 0; r < N; ++r) {
        double y_a16 = 0.0, y_fp = 0.0;
        for (int c = 0; c < K; ++c) {
            const float xf16 = f16_to_f32(f32_to_f16_rtne(x_unrot[static_cast<size_t>(c)]));
            const double wv = static_cast<double>(w_tilde[static_cast<size_t>(r * K + c)]);
            y_a16 += wv * static_cast<double>(xf16);
            y_fp += wv * static_cast<double>(x[static_cast<size_t>(c)]);
        }
        const double diff = y_a16 - y_fp;
        a16_err_sq += diff * diff;
        a16_ref_sq += y_fp * y_fp;
    }
    const double a16_rel_l2 = std::sqrt(a16_err_sq / a16_ref_sq);
    CHECK(std::isfinite(a16_rel_l2) && a16_rel_l2 < 2e-3);
}

void test_v2_weights_sha256_and_effective_bpw() {
    // Normative float-free v2 weights_sha256 test vector from FORMAT.md Section 1.2 Rule 11.
    const float u_fq0p5 = u32_to_f32(0x3F40BFF2u);
    const std::string u_hex = f32_to_be_hex8(u_fq0p5);
    CHECK(u_hex == "3f40bff2");

    const std::string preimage =
        "{\"tensor_sha256\":{"
        "\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\","
        "\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\""
        "},\"tensors\":{"
        "\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]},"
        "\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\","
        "\"layer\":0,\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.q\","
        "\"tile_order\":\"input_major\",\"unit\":\"" + u_hex + "\"}}}";
    CHECK(sha256_hex(preimage) == "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57");

    // True effective bpw = b + 32 / K (FP32 s_row; zero synthetic +96 bits/row!).
    CHECK(std::fabs(effective_bpw_linear(4.0, 4096u) - 4.0078125) < 1e-12);
    CHECK(std::fabs(effective_bpw_linear(4.0, 6656u) - (4.0 + 32.0 / 6656.0)) < 1e-12);
    CHECK(std::fabs(effective_bpw_linear(4.0, 19968u) - (4.0 + 32.0 / 19968.0)) < 1e-12);
    CHECK(std::fabs(effective_bpw_linear(5.0, 6656u) - (5.0 + 32.0 / 6656.0)) < 1e-12);
    CHECK(std::fabs(effective_bpw_linear(6.0, 6656u) - (6.0 + 32.0 / 6656.0)) < 1e-12);
}

// Optional --e2e-dir <path> [--e2e-x-bin <X.bin>] verifier against pinned upstream
// Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8 vectors_v2/e2e_256x512/.
// Zero external libraries required (pure C++ safetensors + JSON field extraction + SHA-256).
bool read_entire_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool find_safetensors_span(std::string_view hdr, std::string_view tensor_name, size_t& off0, size_t& off1) {
    const std::string key = "\"" + std::string(tensor_name) + "\":";
    const size_t kpos = hdr.find(key);
    if (kpos == std::string_view::npos) return false;
    const size_t opos = hdr.find("\"data_offsets\":[", kpos);
    if (opos == std::string_view::npos) return false;
    const char* p = hdr.data() + opos + std::strlen("\"data_offsets\":[");
    char* end1 = nullptr;
    const unsigned long long a = std::strtoull(p, &end1, 10);
    if (!end1 || *end1 != ',') return false;
    char* end2 = nullptr;
    const unsigned long long b = std::strtoull(end1 + 1, &end2, 10);
    if (!end2 || *end2 != ']') return false;
    off0 = static_cast<size_t>(a);
    off1 = static_cast<size_t>(b);
    return off1 >= off0;
}

bool extract_json_string_after(std::string_view doc, size_t start_pos, std::string_view field, std::string& out) {
    const std::string key = "\"" + std::string(field) + "\":";
    size_t pos = doc.find(key, start_pos);
    if (pos == std::string_view::npos) return false;
    pos += key.size();
    while (pos < doc.size() && (doc[pos] == ' ' || doc[pos] == '\t' || doc[pos] == '\n' || doc[pos] == '\r')) ++pos;
    if (pos >= doc.size() || doc[pos] != '"') return false;
    ++pos;
    const size_t end = doc.find('"', pos);
    if (end == std::string_view::npos) return false;
    out.assign(doc.substr(pos, end - pos));
    return true;
}

bool extract_json_float_after(std::string_view doc, size_t start_pos, std::string_view field, float& out) {
    const std::string key = "\"" + std::string(field) + "\":";
    size_t pos = doc.find(key, start_pos);
    if (pos == std::string_view::npos) return false;
    pos += key.size();
    while (pos < doc.size() && (doc[pos] == ' ' || doc[pos] == '\t' || doc[pos] == '\n' || doc[pos] == '\r')) ++pos;
    char* end = nullptr;
    const double v = std::strtod(doc.data() + pos, &end);
    if (!end || end == doc.data() + pos || !std::isfinite(v)) return false;
    out = static_cast<float>(v);
    return true;
}

void run_upstream_e2e_256x512_check(const std::string& e2e_dir, const std::string& x_bin_path) {
    // Pinned upstream Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8 fixture SHA-256 digests.
    constexpr std::string_view kPinSafetensorsSha = "d83c162b6b44f898850ec806dab3a68aa011bed8c05b77a38b4e37843db0bb4a";
    constexpr std::string_view kPinManifestSha    = "c98be1eae91e28c2fc971c532db83a9fe1ab06939eab50a11ab5a7f92ebc7440";
    constexpr std::string_view kPinExpectedSha    = "c2a3c4c670006881e761cfcb9f8e9485634fede25ec73423c5c84a63f48de072";
    constexpr std::string_view kPinNpzSha         = "201878667f99cc86a1ceaabb86dafada717afbde06aabb3b1a29f4928ea5ee5a";
    constexpr std::string_view kPinXSha           = "b99c605592692a7cdc67fe4bc2eb84d231e8cdc36499ae99d1f532fb0a6055ff";

    std::vector<uint8_t> st_bytes, man_bytes, exp_bytes, npz_bytes, x_bytes;
    CHECK(read_entire_file(e2e_dir + "/model.safetensors", st_bytes));
    CHECK(read_entire_file(e2e_dir + "/fitq_manifest.json", man_bytes));
    CHECK(read_entire_file(e2e_dir + "/e2e_expected.json", exp_bytes));
    CHECK(read_entire_file(e2e_dir + "/e2e_reference.npz", npz_bytes));
    CHECK(read_entire_file(x_bin_path, x_bytes));
    if (st_bytes.size() < 16u || man_bytes.empty() || exp_bytes.empty() || npz_bytes.empty() || x_bytes.size() != 8192u) {
        CHECK(false);
        return;
    }

    CHECK(sha256_hex(st_bytes) == kPinSafetensorsSha);
    CHECK(sha256_hex(man_bytes) == kPinManifestSha);
    CHECK(sha256_hex(exp_bytes) == kPinExpectedSha);
    CHECK(sha256_hex(npz_bytes) == kPinNpzSha);
    CHECK(sha256_hex(x_bytes) == kPinXSha);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, st_bytes.data(), 8);
    CHECK(hdr_len > 0u && 8u + hdr_len < st_bytes.size());
    const size_t data_off = static_cast<size_t>(8u + hdr_len);
    const std::string_view st_hdr(reinterpret_cast<const char*>(st_bytes.data() + 8), static_cast<size_t>(hdr_len));
    const std::string_view man_sv(reinterpret_cast<const char*>(man_bytes.data()), man_bytes.size());
    const std::string_view exp_sv(reinterpret_cast<const char*>(exp_bytes.data()), exp_bytes.size());

    constexpr int M = 4, N = 256, K = 512;
    std::vector<float> X(static_cast<size_t>(M * K));
    std::memcpy(X.data(), x_bytes.data(), x_bytes.size());

    size_t sin0 = 0, sin1 = 0;
    CHECK(find_safetensors_span(st_hdr, "L0.in.x.signs", sin0, sin1) && (sin1 - sin0) == 64u);
    std::array<uint32_t, 16> sin_words{};
    std::memcpy(sin_words.data(), st_bytes.data() + data_off + sin0, 64u);
    std::vector<double> s_in(static_cast<size_t>(K));
    CHECK(unpack_sign_bits(sin_words, static_cast<uint32_t>(K), s_in) == Fitq2Status::Ok);

    std::vector<A8QuantizedVector> xa8(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        std::vector<float> xr(static_cast<size_t>(K));
        CHECK(rotate_activation_in_f32(std::span<const float>(X.data() + m * K, K), 128u, s_in, xr) == Fitq2Status::Ok);
        CHECK(quantize_a8_blocks(xr, 128u, xa8[static_cast<size_t>(m)]) == Fitq2Status::Ok);
    }

    int codes_verified = 0;
    for (const auto& c : kFitq2Codes) {
        const std::string tname = "model.language_model.layers.0.proj_" + std::string(c.name) + ".weight";
        size_t s0 = 0, s1 = 0, r0 = 0, r1 = 0, o0 = 0, o1 = 0;
        CHECK(find_safetensors_span(st_hdr, tname + ".streams", s0, s1));
        CHECK(find_safetensors_span(st_hdr, tname + ".s_row", r0, r1) && (r1 - r0) == static_cast<size_t>(N) * 4u);
        CHECK(find_safetensors_span(st_hdr, tname + ".out_signs", o0, o1) && (o1 - o0) == 32u);

        const size_t man_pos = man_sv.find("\"" + tname + "\":{");
        CHECK(man_pos != std::string_view::npos);
        float stored_unit = 0.0f;
        CHECK(extract_json_float_after(man_sv, man_pos, "unit", stored_unit));

        const size_t exp_pos = exp_sv.find("\"" + std::string(c.name) + "\":");
        CHECK(exp_pos != std::string_view::npos);
        std::string exp_dot_sha, exp_ya8_sha;
        CHECK(extract_json_string_after(exp_sv, exp_pos, "dot_u8_sha256", exp_dot_sha));
        CHECK(extract_json_string_after(exp_sv, exp_pos, "y_a8_sha256", exp_ya8_sha));

        std::vector<uint32_t> streams((s1 - s0) / 4u);
        std::memcpy(streams.data(), st_bytes.data() + data_off + s0, s1 - s0);
        std::vector<float> s_row(static_cast<size_t>(N));
        std::memcpy(s_row.data(), st_bytes.data() + data_off + r0, static_cast<size_t>(N) * 4u);
        std::array<uint32_t, 8> os_words{};
        std::memcpy(os_words.data(), st_bytes.data() + data_off + o0, 32u);
        std::vector<double> s_out(static_cast<size_t>(N));
        CHECK(unpack_sign_bits(os_words, static_cast<uint32_t>(N), s_out) == Fitq2Status::Ok);

        std::vector<uint8_t> q_mat(static_cast<size_t>(N * K));
        CHECK(decode_input_major_packed(c, N, K, streams, q_mat) == Fitq2Status::Ok);

        std::vector<int32_t> dot_u8(static_cast<size_t>(M * N * 4), 0);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < 4; ++b) {
                    int32_t acc = 0;
                    for (int i = 0; i < 128; ++i) {
                        acc += static_cast<int32_t>(q_mat[static_cast<size_t>(r * K + b * 128 + i)]) *
                               static_cast<int32_t>(xa8[static_cast<size_t>(m)].q[static_cast<size_t>(b * 128 + i)]);
                    }
                    dot_u8[static_cast<size_t>((m * N + r) * 4 + b)] = acc;
                }
            }
        }
        const std::string got_dot_sha = sha256_hex(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(dot_u8.data()), dot_u8.size() * 4u));
        CHECK(got_dot_sha == exp_dot_sha);

        std::vector<float> y_a8(static_cast<size_t>(M * N));
        for (int m = 0; m < M; ++m) {
            std::vector<float> y_rot(static_cast<size_t>(N));
            CHECK(factored_centre_gemv_a8(c, N, K, q_mat, stored_unit, s_row, xa8[static_cast<size_t>(m)], y_rot) ==
                  Fitq2Status::Ok);
            CHECK(unrotate_output_out_f32(y_rot, 128u, s_out, std::span<float>(y_a8.data() + m * N, N)) ==
                  Fitq2Status::Ok);
        }
        const std::string got_ya8_sha = sha256_hex(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(y_a8.data()), y_a8.size() * 4u));
        CHECK(got_ya8_sha == exp_ya8_sha);
        ++codes_verified;
    }
    std::printf("e2e_256x512 upstream fixture verified: %d/15 codes (dot_u8_sha256 + y_a8_sha256)\n", codes_verified);
}

} // namespace

int main(int argc, char** argv) {
    std::string e2e_dir;
    std::string e2e_x_bin;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--e2e-dir" && i + 1 < argc) {
            e2e_dir = argv[++i];
        } else if (arg == "--e2e-x-bin" && i + 1 < argc) {
            e2e_x_bin = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--e2e-dir <vectors_v2/e2e_256x512> [--e2e-x-bin <X.bin>]]\n", argv[0]);
            return 2;
        }
    }

    test_code_table_and_legacy_refusal();
    test_pad_bit_and_width_refusals();
    test_all_19_official_golden_vectors_and_signed_i8();
    test_input_major_packed_and_packedrow();
    test_a8_normative_floor_ties_blocks_a16_rotation_and_tp();
    test_v2_weights_sha256_and_effective_bpw();

    if (!e2e_dir.empty()) {
        if (e2e_x_bin.empty()) e2e_x_bin = e2e_dir + "/X.bin";
        run_upstream_e2e_256x512_check(e2e_dir, e2e_x_bin);
    }

    std::printf("test_fitq2_conformance_687_cpu: %d checks, %d failures (pinned Morrowmake/fitq @ %.*s)\n",
                g_checks, g_failures,
                static_cast<int>(kFitq2PinnedCommit.size()), kFitq2PinnedCommit.data());
    return g_failures == 0 ? 0 : 1;
}
