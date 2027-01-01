// SPDX-License-Identifier: MIT-0
//
// Portable SYCL 2020 reference GEMV consumer for xetile16_v0 (Q4_K).
//
// Layout contract (spec/ikc/layouts/xetile16_v0.md):
//   - Matrix W[N, K] is tiled into 16-row x 256-col tiles (N % 16 == 0, K % 256 == 0).
//   - Each Q4_K tile holds 36 coalesced 32-bit dword fields across the 16 lanes:
//       field d =  0..31 : qs[4*d .. 4*d + 3]     (128 nibble bytes)
//       field d = 32..34 : scales[4*(d-32) .. +3] (12 scale/min bytes)
//       field d = 35     : low16 = FP16 d, high16 = FP16 dmin
//   - Within tile (band, t), lane r in [0, 15] reads dword field d at:
//       tile_dw[((band * tiles_per_row + t) * 36 + d) * 16 + r]
//     giving 100% unit-stride coalesced 64-byte loads across a 16-wide sub-group.
//
// Zero Arcane framework dependencies — requires only standard <sycl/sycl.hpp>.

#include <sycl/sycl.hpp>
#include <cstdint>

namespace ikc_example {

inline float fp16_bits_to_f32(std::uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

inline void decode_q4_k_scales(const std::uint32_t sc_dw[3],
                               std::uint8_t sc[8],
                               std::uint8_t mn[8]) {
    std::uint8_t raw[12];
    for (int j = 0; j < 3; ++j) {
        raw[4 * j + 0] = static_cast<std::uint8_t>(sc_dw[j] & 0xFFu);
        raw[4 * j + 1] = static_cast<std::uint8_t>((sc_dw[j] >> 8) & 0xFFu);
        raw[4 * j + 2] = static_cast<std::uint8_t>((sc_dw[j] >> 16) & 0xFFu);
        raw[4 * j + 3] = static_cast<std::uint8_t>((sc_dw[j] >> 24) & 0xFFu);
    }
    for (int j = 0; j < 4; ++j) {
        sc[j] = static_cast<std::uint8_t>(raw[j] & 63u);
        mn[j] = static_cast<std::uint8_t>(raw[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = static_cast<std::uint8_t>((raw[j + 4] & 0x0Fu) | ((raw[j - 4] >> 6) << 4));
        mn[j] = static_cast<std::uint8_t>((raw[j + 4] >> 4) | ((raw[j] >> 6) << 4));
    }
}

// Launch one 16-lane work-group per 16-row band (total global size = N).
inline sycl::event launch_xetile16_q4_k_gemv(
    sycl::queue &q,
    const std::uint32_t *w_tiled_dw,
    const float *x,
    float *y,
    std::int32_t N,
    std::int32_t K) {
    const std::size_t n_rows = static_cast<std::size_t>(N);
    const std::size_t tiles_per_row = static_cast<std::size_t>(K) / 256u;

    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_rows), sycl::range<1>(16)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t band = item.get_group(0);
                const std::size_t lane = item.get_local_id(0);
                const std::size_t row = band * 16u + lane;

                float acc = 0.0f;
                for (std::size_t t = 0; t < tiles_per_row; ++t) {
                    const std::uint32_t *tile =
                        w_tiled_dw + (band * tiles_per_row + t) * (36u * 16u);
                    const float *xt = x + t * 256u;

                    const std::uint32_t d_dmin = tile[35u * 16u + lane];
                    const float d = fp16_bits_to_f32(static_cast<std::uint16_t>(d_dmin & 0xFFFFu));
                    const float dmin = fp16_bits_to_f32(static_cast<std::uint16_t>(d_dmin >> 16));

                    std::uint32_t sc_dw[3];
                    sc_dw[0] = tile[32u * 16u + lane];
                    sc_dw[1] = tile[33u * 16u + lane];
                    sc_dw[2] = tile[34u * 16u + lane];

                    std::uint8_t sc[8], mn[8];
                    decode_q4_k_scales(sc_dw, sc, mn);

                    for (int g = 0; g < 4; ++g) {
                        const float d1 = d * static_cast<float>(sc[2 * g]);
                        const float m1 = dmin * static_cast<float>(mn[2 * g]);
                        const float d2 = d * static_cast<float>(sc[2 * g + 1]);
                        const float m2 = dmin * static_cast<float>(mn[2 * g + 1]);
                        const float *xg = xt + static_cast<std::size_t>(g) * 64u;

                        for (int w = 0; w < 8; ++w) {
                            const std::uint32_t qword =
                                tile[(static_cast<std::size_t>(g * 8 + w)) * 16u + lane];
                            for (int b = 0; b < 4; ++b) {
                                const std::uint32_t byte_val = (qword >> (8 * b)) & 0xFFu;
                                const float q_lo = static_cast<float>(byte_val & 0x0Fu);
                                const float q_hi = static_cast<float>(byte_val >> 4);
                                const int idx = w * 4 + b;
                                acc = sycl::fma(d1 * q_lo - m1, xg[idx], acc);
                                acc = sycl::fma(d2 * q_hi - m2, xg[idx + 32], acc);
                            }
                        }
                    }
                }
                y[row] = acc;
            });
    });
}

} // namespace ikc_example
