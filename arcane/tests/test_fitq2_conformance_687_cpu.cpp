// Standalone CPU-only conformance gate for FITQ 2.0 Integer-Output Trellis (#687 Stage 1).
// Covers:
//   1. Exhaustive fq4 (4-bit), fq5 (5-bit), and fq6 (6-bit) packed 32-bit trellis decode +
//      shorter legal rings (1, 7, 16, 31, 32, 63, 64, 96, 127, 128).
//   2. Factored signed-centre dot parity vs unfactored FP64 reference across fq4, fq5, fq6
//      (both symmetric half-integer centres AND asymmetric calibrated centres on signed INT8 XMX).
//   3. Stored per-row FP32 unit/scale preservation vs canonical default divergence test.
//   4. Block-128 A8 deterministic ties-to-even rounding (exact .5 tie cases!) & scale-floor
//      boundary (all-zero and sub-floor tiny activation blocks).
//   5. Exact FP32 Hadamard rotation orthogonality + rotated vs unrotated A16 dot parity.
//   6. Fail-closed refusal of legacy FITQ v1 codes in v2, bad magic/schema, truncated/oversized
//      payloads, non-zero trailing pad bits, invalid scale/centre, and 1-bit planted corruption!

#include "kernels/quant/fitq2_conformance.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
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

void test_exhaustive_ring_decode_and_shorter_legal_rings() {
    const FitqFormatCode formats[3] = {FitqFormatCode::V2Fq4, FitqFormatCode::V2Fq5, FitqFormatCode::V2Fq6};
    const uint32_t ring_lens[] = {1, 7, 16, 31, 32, 63, 64, 96, 127, 128};

    std::mt19937 rng(0x687202u);
    for (auto fmt : formats) {
        const uint32_t bits = format_bits(fmt);
        const uint8_t max_u = static_cast<uint8_t>((1u << bits) - 1u);
        const int32_t z_off = format_signed_offset(fmt);

        for (uint32_t rlen : ring_lens) {
            std::vector<uint8_t> levels(rlen);
            for (uint32_t i = 0; i < rlen; ++i) {
                // Guarantee every boundary symbol (0, max_u, midpoints) is covered!
                levels[i] = (i <= max_u) ? static_cast<uint8_t>(i) : static_cast<uint8_t>(rng() & max_u);
            }
            const uint8_t init_state = static_cast<uint8_t>((rlen * 13u + bits) & max_u);
            std::vector<uint32_t> words;
            CHECK(pack_trellis_ring_u32(fmt, levels, init_state, words) == FitqStatus::Ok);
            CHECK(words.size() == packed_ring_words(rlen, bits));

            std::vector<int8_t> got_q(rlen, 0);
            std::vector<uint8_t> got_u(rlen, 0);
            CHECK(decode_trellis_ring_u32(fmt, words, rlen, init_state, got_q, got_u) == FitqStatus::Ok);
            for (uint32_t i = 0; i < rlen; ++i) {
                CHECK(got_u[i] == levels[i]);
                CHECK(static_cast<int32_t>(got_q[i]) == static_cast<int32_t>(levels[i]) - z_off);
            }

            // Plant non-zero trailing pad bit in the final 32-bit word whenever total_bits % 32 != 0!
            const uint32_t rem_bits = (rlen * bits) % 32u;
            if (rem_bits != 0u) {
                std::vector<uint32_t> bad_words = words;
                bad_words.back() |= (1u << rem_bits);
                CHECK(decode_trellis_ring_u32(fmt, bad_words, rlen, init_state, got_q) ==
                      FitqStatus::CorruptPaddingBits);
            }
        }
    }
}

void test_factored_signed_centre_dot_and_stored_unit_divergence() {
    const FitqFormatCode formats[3] = {FitqFormatCode::V2Fq4, FitqFormatCode::V2Fq5, FitqFormatCode::V2Fq6};
    std::mt19937 rng(0xfeed687u);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);

    for (auto fmt : formats) {
        const uint32_t bits = format_bits(fmt);
        const uint8_t max_u = static_cast<uint8_t>((1u << bits) - 1u);
        const uint32_t cols = 300u; // 128 + 128 + 44 (exercises 2 full rings + shorter legal tail ring!)

        Fitq2Manifest m{};
        m.raw_format_code = static_cast<uint8_t>(fmt);
        m.rows = 2;
        m.cols = cols;
        m.ring_len = 128;

        // Deliberately pick a stored_row_unit VERY different from canonical_default_unit (e.g. 3.7x)
        // AND test both canonical symmetric centre and an asymmetric signed centre!
        const float stored_unit = canonical_default_unit(fmt) * 3.7f;
        const float centres[2] = {canonical_symmetric_centre(fmt), canonical_symmetric_centre(fmt) + 0.375f};

        for (float stored_centre : centres) {
            std::vector<uint8_t> levels(cols);
            for (uint32_t i = 0; i < cols; ++i) levels[i] = static_cast<uint8_t>(rng() & max_u);

            Fitq2RowBlob blob{};
            CHECK(encode_row_blob(m, 0, levels, 7u, stored_unit, stored_centre, blob) == FitqStatus::Ok);

            std::vector<int8_t> dec_q(cols);
            CHECK(validate_and_decode_row(m, blob, dec_q) == FitqStatus::Ok);

            std::vector<float> x(cols);
            for (uint32_t i = 0; i < cols; ++i) x[i] = xdist(rng);

            // 1. Direct unfactored FP64 reference using stored_unit and stored_centre:
            double ref_fp = 0.0;
            double wrong_canonical_unit_dot = 0.0;
            for (uint32_t i = 0; i < cols; ++i) {
                const double w_exact = static_cast<double>(stored_unit) *
                                       (static_cast<double>(levels[i]) - static_cast<double>(stored_centre));
                const double w_canon = static_cast<double>(canonical_default_unit(fmt)) *
                                       (static_cast<double>(levels[i]) - static_cast<double>(stored_centre));
                ref_fp += w_exact * static_cast<double>(x[i]);
                wrong_canonical_unit_dot += w_canon * static_cast<double>(x[i]);
            }

            const double got_fp = factored_signed_centre_dot_fp(
                fmt, dec_q, blob.stored_row_unit, blob.stored_row_centre, x);
            CHECK(std::fabs(got_fp - ref_fp) < 1e-11);
            // Explicitly prove stored_unit != canonical_default_unit produces a large divergence if ignored!
            CHECK(std::fabs(got_fp - wrong_canonical_unit_dot) > 1e-3);

            // 2. Block-128 A8 factored signed-centre dot vs exact unfactored dequantized A8 FP64 reference!
            std::vector<A8Block128> a8_blocks;
            double ref_a8 = 0.0;
            for (uint32_t off = 0; off < cols; off += kFitq2A8BlockLen) {
                const uint32_t blen = std::min(kFitq2A8BlockLen, cols - off);
                A8Block128 blk{};
                CHECK(quantize_a8_block128(std::span<const float>(x.data() + off, blen), blk) == FitqStatus::Ok);
                for (uint32_t i = 0; i < blen; ++i) {
                    const double w = static_cast<double>(blob.stored_row_unit) *
                                     (static_cast<double>(levels[off + i]) - static_cast<double>(blob.stored_row_centre));
                    const double x_dq = static_cast<double>(blk.scale) * static_cast<double>(blk.qx[i]);
                    ref_a8 += w * x_dq;
                }
                a8_blocks.push_back(blk);
            }
            const double got_a8 = factored_signed_centre_dot_a8(
                fmt, dec_q, blob.stored_row_unit, blob.stored_row_centre, a8_blocks);
            // Factored INT32 + centre-offset correction MUST match unfactored dequantized A8 to < 1e-11!
            CHECK(std::fabs(got_a8 - ref_a8) < 1e-11);
        }
    }
}

void test_a8_ties_to_even_and_scale_floor() {
    // Direct ties-to-even midpoint checks (independent of fesetround!).
    CHECK(round_ties_to_even_f32(0.5f) == 0);
    CHECK(round_ties_to_even_f32(1.5f) == 2);
    CHECK(round_ties_to_even_f32(2.5f) == 2);
    CHECK(round_ties_to_even_f32(3.5f) == 4);
    CHECK(round_ties_to_even_f32(-0.5f) == 0);
    CHECK(round_ties_to_even_f32(-1.5f) == -2);
    CHECK(round_ties_to_even_f32(-2.5f) == -2);
    CHECK(round_ties_to_even_f32(-3.5f) == -4);

    // Block-128 exact half-step inputs with amax = 127.0 -> scale = 1.0 exactly!
    std::vector<float> ties(128, 0.0f);
    ties[0] = 127.0f;
    ties[1] = 0.5f;   // -> 0 (even)
    ties[2] = 1.5f;   // -> 2 (even)
    ties[3] = 2.5f;   // -> 2 (even)
    ties[4] = -1.5f;  // -> -2 (even)
    ties[5] = -2.5f;  // -> -2 (even)
    A8Block128 blk{};
    CHECK(quantize_a8_block128(ties, blk) == FitqStatus::Ok);
    CHECK(blk.scale == 1.0f);
    CHECK(blk.qx[0] == 127 && blk.qx[1] == 0 && blk.qx[2] == 2 && blk.qx[3] == 2 &&
          blk.qx[4] == -2 && blk.qx[5] == -2);
    CHECK(blk.qx_sum == 127);

    // All-zero block and sub-floor tiny block MUST clamp scale to scale_floor (never divide by 0!).
    std::vector<float> zeros(128, 0.0f);
    CHECK(quantize_a8_block128(zeros, blk, 1e-6f) == FitqStatus::Ok);
    CHECK(blk.scale == 1e-6f && blk.qx_sum == 0);

    std::vector<float> tiny(64, 1e-12f);
    CHECK(quantize_a8_block128(tiny, blk, 1e-6f) == FitqStatus::Ok);
    CHECK(blk.scale == 1e-6f && blk.qx_sum == 0);

    // Non-finite input refused fail-closed!
    std::vector<float> bad_nan = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    CHECK(quantize_a8_block128(bad_nan, blk) == FitqStatus::NonFiniteInput);
}

void test_hadamard_rotation_and_unrotated_a16_parity() {
    std::mt19937 rng(0x1234687u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const size_t N = 128;
    std::vector<float> w(N), x(N);
    for (size_t i = 0; i < N; ++i) {
        w[i] = dist(rng);
        x[i] = dist(rng);
    }

    // 1. Involution check: H(H(x)) == x and orthogonality <H w, H x> == <w, x>!
    std::vector<float> hw = w, hx = x;
    CHECK(hadamard_transform_f32(hw) == FitqStatus::Ok);
    CHECK(hadamard_transform_f32(hx) == FitqStatus::Ok);

    double dot_orig = 0.0, dot_rot = 0.0;
    for (size_t i = 0; i < N; ++i) {
        dot_orig += static_cast<double>(w[i]) * static_cast<double>(x[i]);
        dot_rot += static_cast<double>(hw[i]) * static_cast<double>(hx[i]);
    }
    CHECK(std::fabs(dot_orig - dot_rot) < 1e-4);

    std::vector<float> hhx = hx;
    CHECK(hadamard_transform_f32(hhx) == FitqStatus::Ok);
    double max_inv_err = 0.0;
    for (size_t i = 0; i < N; ++i) {
        max_inv_err = std::max(max_inv_err, std::fabs(static_cast<double>(hhx[i] - x[i])));
    }
    CHECK(max_inv_err < 1e-5);

    // Non-power-of-two Hadamard length refused fail-closed!
    std::vector<float> non_pow2(96, 1.0f);
    CHECK(hadamard_transform_f32(non_pow2) == FitqStatus::InvalidHadamardLen);

    // 2. Unrotated A16 (FP16-rounded activation) vs rotated FP32 Hadamard parity on decoded fq6 row:
    Fitq2Manifest m{};
    m.raw_format_code = static_cast<uint8_t>(FitqFormatCode::V2Fq6);
    m.rows = 1;
    m.cols = static_cast<uint32_t>(N);
    m.ring_len = 128;
    std::vector<uint8_t> levels(N);
    for (size_t i = 0; i < N; ++i) levels[i] = static_cast<uint8_t>(rng() & 63u);
    Fitq2RowBlob blob{};
    CHECK(encode_row_blob(m, 0, levels, 3u, 0.05f, 31.5f, blob) == FitqStatus::Ok);
    std::vector<int8_t> dec_q(N);
    CHECK(validate_and_decode_row(m, blob, dec_q) == FitqStatus::Ok);

    // Reconstruct real weight vector in rotated domain, apply H^-1 = H to get unrotated weight vector,
    // and compare unrotated A16 dot vs rotated dot!
    std::vector<float> w_rot(N);
    for (size_t i = 0; i < N; ++i) {
        w_rot[i] = blob.stored_row_unit * (static_cast<float>(levels[i]) - blob.stored_row_centre);
    }
    std::vector<float> w_unrot = w_rot;
    CHECK(hadamard_transform_f32(w_unrot) == FitqStatus::Ok);

    std::vector<float> x_a16(N);
    for (size_t i = 0; i < N; ++i) x_a16[i] = round_to_fp16_f32(x[i]);
    std::vector<float> hx_a16 = x_a16;
    CHECK(hadamard_transform_f32(hx_a16) == FitqStatus::Ok);

    const double dot_rot_path = factored_signed_centre_dot_fp(
        FitqFormatCode::V2Fq6, dec_q, blob.stored_row_unit, blob.stored_row_centre, hx_a16);
    double dot_unrot_a16 = 0.0;
    for (size_t i = 0; i < N; ++i) dot_unrot_a16 += static_cast<double>(w_unrot[i]) * static_cast<double>(x_a16[i]);
    CHECK(std::fabs(dot_rot_path - dot_unrot_a16) < 1e-4);
}

void test_v1_rejection_and_planted_corruption_refusals() {
    Fitq2Manifest m{};
    m.raw_format_code = static_cast<uint8_t>(FitqFormatCode::V2Fq5);
    m.rows = 1;
    m.cols = 128;
    m.ring_len = 128;
    std::vector<uint8_t> levels(128, 17u);
    Fitq2RowBlob blob{};
    CHECK(encode_row_blob(m, 0, levels, 1u, 0.075f, 15.5f, blob) == FitqStatus::Ok);
    std::vector<int8_t> out_q(128);
    CHECK(validate_and_decode_row(m, blob, out_q) == FitqStatus::Ok);

    // 1. Legacy FITQ v1 format codes & format_major=1 MUST fail closed with LegacyV1Rejected!
    for (auto v1_fmt : {FitqFormatCode::LegacyV1Fq4, FitqFormatCode::LegacyV1Fq5, FitqFormatCode::LegacyV1Fq6}) {
        Fitq2Manifest m_v1 = m;
        m_v1.raw_format_code = static_cast<uint8_t>(v1_fmt);
        CHECK(validate_manifest(m_v1) == FitqStatus::LegacyV1Rejected);
        CHECK(validate_and_decode_row(m_v1, blob, out_q) == FitqStatus::LegacyV1Rejected);
        CHECK(decode_trellis_ring_u32(v1_fmt, blob.packed_words, 128, 1u, out_q) == FitqStatus::LegacyV1Rejected);
    }
    {
        Fitq2Manifest m_major1 = m;
        m_major1.format_major = 1u;
        CHECK(validate_manifest(m_major1) == FitqStatus::LegacyV1Rejected);
    }

    // 2. Bad magic & bad schema version fail closed!
    {
        Fitq2Manifest bad_magic = m;
        bad_magic.magic_lo ^= 1u;
        CHECK(validate_and_decode_row(bad_magic, blob, out_q) == FitqStatus::InvalidMagic);

        Fitq2Manifest bad_schema = m;
        bad_schema.schema_version = 999u;
        CHECK(validate_and_decode_row(bad_schema, blob, out_q) == FitqStatus::InvalidSchema);
    }

    // 3. Invalid stored_row_unit (<=0 or NaN) or NaN centre fails closed!
    {
        Fitq2RowBlob bad_unit = blob;
        bad_unit.stored_row_unit = 0.0f;
        CHECK(validate_and_decode_row(m, bad_unit, out_q) == FitqStatus::InvalidScaleOrCentre);
        bad_unit.stored_row_unit = -0.1f;
        CHECK(validate_and_decode_row(m, bad_unit, out_q) == FitqStatus::InvalidScaleOrCentre);
        bad_unit.stored_row_unit = std::numeric_limits<float>::quiet_NaN();
        CHECK(validate_and_decode_row(m, bad_unit, out_q) == FitqStatus::InvalidScaleOrCentre);
    }

    // 4. Truncated payload, oversized payload, and 1-bit planted corruption ALL fail closed!
    {
        Fitq2RowBlob trunc = blob;
        trunc.packed_words.pop_back();
        CHECK(validate_and_decode_row(m, trunc, out_q) == FitqStatus::TruncatedPayload);

        Fitq2RowBlob extra = blob;
        extra.packed_words.push_back(0u);
        CHECK(validate_and_decode_row(m, extra, out_q) == FitqStatus::SizeMismatch);

        // Plant a single bit flip in payload word 3 -> caught by CRC-32!
        Fitq2RowBlob corrupt = blob;
        corrupt.packed_words[3] ^= 0x00010000u;
        CHECK(validate_and_decode_row(m, corrupt, out_q) == FitqStatus::ChecksumMismatch);
    }

    // 5. Effective bpw sanity checks match screen math!
    const double bpw4 = effective_bpw_row_metadata(FitqFormatCode::V2Fq4, 6656, true);
    const double bpw5 = effective_bpw_row_metadata(FitqFormatCode::V2Fq5, 6656, true);
    const double bpw6 = effective_bpw_row_metadata(FitqFormatCode::V2Fq6, 6656, true);
    CHECK(bpw4 > 4.0 && bpw4 < 4.05);
    CHECK(bpw5 > 5.0 && bpw5 < 5.05);
    CHECK(bpw6 > 6.0 && bpw6 < 6.05);
}

} // namespace

int main() {
    test_exhaustive_ring_decode_and_shorter_legal_rings();
    test_factored_signed_centre_dot_and_stored_unit_divergence();
    test_a8_ties_to_even_and_scale_floor();
    test_hadamard_rotation_and_unrotated_a16_parity();
    test_v1_rejection_and_planted_corruption_refusals();

    std::printf("test_fitq2_conformance_687_cpu: %d/%d checks passed\n",
                g_checks - g_failures, g_checks);
    return (g_failures == 0) ? 0 : 1;
}
