// tests/test_ltx25_dit_cpu.cpp — host-only gates for xe2_video_ops.hpp and the LTX 2.5 audio-video block.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include
//       -Iarcane/include/loaders -Iarcane/src/models arcane/tests/test_ltx25_dit_cpu.cpp -o test_ltx25_dit_cpu
//
// The kernels are checked against double-precision formulas written out here, the block against the real reference (see
// "Golden values"). The GPU kernels are not compiled by this test.
#include "ltx25_dit.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>

using namespace b70::ltx25;
using Bits = std::vector<uint16_t>;

static int g_failures = 0, g_checks = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                       \
    } while (0)

// The expression must throw E (or a type derived from it) with `text` in its message.
#define CHECK_THROWS(E, text, ...)                                                                          \
    do {                                                                                                    \
        ++g_checks;                                                                                         \
        bool right_type = false;                                                                            \
        std::string got = "no exception";                                                                   \
        try {                                                                                               \
            (void)(__VA_ARGS__);                                                                            \
        } catch (const E& e) {                                                                              \
            right_type = true;                                                                              \
            got = e.what();                                                                                 \
        } catch (const std::exception& e) {                                                                 \
            got = e.what();                                                                                 \
        }                                                                                                   \
        if (!right_type || got.find(text) == std::string::npos) {                                           \
            ++g_failures;                                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: wanted %s \"%s\", got%s: %s\n", __FILE__, __LINE__, #E, text, \
                         right_type ? "" : " another type", got.c_str());                                   \
        }                                                                                                   \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Block 0 of the published checkpoint: name, stored dtype and shape, from data/native-block-header-census.json. Sorted.
// ---------------------------------------------------------------------------------------------------------------------
static const std::vector<std::string> kPublishedBlock = {
    "attn1.k_norm.weight BF16 4096",
    "attn1.q_norm.weight BF16 4096",
    "attn1.to_gate_logits.bias BF16 32",
    "attn1.to_gate_logits.weight BF16 32x4096",
    "attn1.to_k.bias BF16 4096",
    "attn1.to_k.weight BF16 4096x4096",
    "attn1.to_out.0.bias BF16 4096",
    "attn1.to_out.0.weight BF16 4096x4096",
    "attn1.to_q.bias BF16 4096",
    "attn1.to_q.weight BF16 4096x4096",
    "attn1.to_v.bias BF16 4096",
    "attn1.to_v.weight BF16 4096x4096",
    "attn2.k_norm.weight BF16 4096",
    "attn2.q_norm.weight BF16 4096",
    "attn2.to_gate_logits.bias BF16 32",
    "attn2.to_gate_logits.weight BF16 32x4096",
    "attn2.to_k.bias BF16 4096",
    "attn2.to_k.weight BF16 4096x4096",
    "attn2.to_out.0.bias BF16 4096",
    "attn2.to_out.0.weight BF16 4096x4096",
    "attn2.to_q.bias BF16 4096",
    "attn2.to_q.weight BF16 4096x4096",
    "attn2.to_v.bias BF16 4096",
    "attn2.to_v.weight BF16 4096x4096",
    "audio_attn1.k_norm.weight BF16 2048",
    "audio_attn1.q_norm.weight BF16 2048",
    "audio_attn1.to_gate_logits.bias BF16 32",
    "audio_attn1.to_gate_logits.weight BF16 32x2048",
    "audio_attn1.to_k.bias BF16 2048",
    "audio_attn1.to_k.weight BF16 2048x2048",
    "audio_attn1.to_out.0.bias BF16 2048",
    "audio_attn1.to_out.0.weight BF16 2048x2048",
    "audio_attn1.to_q.bias BF16 2048",
    "audio_attn1.to_q.weight BF16 2048x2048",
    "audio_attn1.to_v.bias BF16 2048",
    "audio_attn1.to_v.weight BF16 2048x2048",
    "audio_attn2.k_norm.weight BF16 2048",
    "audio_attn2.q_norm.weight BF16 2048",
    "audio_attn2.to_gate_logits.bias BF16 32",
    "audio_attn2.to_gate_logits.weight BF16 32x2048",
    "audio_attn2.to_k.bias BF16 2048",
    "audio_attn2.to_k.weight BF16 2048x2048",
    "audio_attn2.to_out.0.bias BF16 2048",
    "audio_attn2.to_out.0.weight BF16 2048x2048",
    "audio_attn2.to_q.bias BF16 2048",
    "audio_attn2.to_q.weight BF16 2048x2048",
    "audio_attn2.to_v.bias BF16 2048",
    "audio_attn2.to_v.weight BF16 2048x2048",
    "audio_ff.net.0.proj.bias BF16 8192",
    "audio_ff.net.0.proj.weight BF16 8192x2048",
    "audio_ff.net.2.bias BF16 2048",
    "audio_ff.net.2.weight BF16 2048x8192",
    "audio_prompt_scale_shift_table F32 2x2048",
    "audio_scale_shift_table F32 9x2048",
    "audio_to_video_attn.k_norm.weight BF16 2048",
    "audio_to_video_attn.q_norm.weight BF16 2048",
    "audio_to_video_attn.to_gate_logits.bias BF16 32",
    "audio_to_video_attn.to_gate_logits.weight BF16 32x4096",
    "audio_to_video_attn.to_k.bias BF16 2048",
    "audio_to_video_attn.to_k.weight BF16 2048x2048",
    "audio_to_video_attn.to_out.0.bias BF16 4096",
    "audio_to_video_attn.to_out.0.weight BF16 4096x2048",
    "audio_to_video_attn.to_q.bias BF16 2048",
    "audio_to_video_attn.to_q.weight BF16 2048x4096",
    "audio_to_video_attn.to_v.bias BF16 2048",
    "audio_to_video_attn.to_v.weight BF16 2048x2048",
    "ff.net.0.proj.weight BF16 16384x4096",
    "ff.net.2.weight BF16 4096x16384",
    "prompt_scale_shift_table F32 2x4096",
    "scale_shift_table F32 9x4096",
    "scale_shift_table_a2v_ca_audio F32 5x2048",
    "scale_shift_table_a2v_ca_video F32 5x4096",
    "video_to_audio_attn.k_norm.weight BF16 2048",
    "video_to_audio_attn.q_norm.weight BF16 2048",
    "video_to_audio_attn.to_gate_logits.bias BF16 32",
    "video_to_audio_attn.to_gate_logits.weight BF16 32x2048",
    "video_to_audio_attn.to_k.bias BF16 2048",
    "video_to_audio_attn.to_k.weight BF16 2048x4096",
    "video_to_audio_attn.to_out.0.bias BF16 2048",
    "video_to_audio_attn.to_out.0.weight BF16 2048x2048",
    "video_to_audio_attn.to_q.bias BF16 2048",
    "video_to_audio_attn.to_q.weight BF16 2048x2048",
    "video_to_audio_attn.to_v.bias BF16 2048",
    "video_to_audio_attn.to_v.weight BF16 2048x4096",
};
constexpr uint64_t kPublishedBlockBytes = 773546368;    // state_bytes of the same census

// ---------------------------------------------------------------------------------------------------------------------
// Golden values: ComfyUI's BasicAVTransformerBlock and LTXAVModel._prepare_positional_embeddings at 19e1058f, executed in
// BF16 on the CPU with torch 2.11 for the fixture built by TinyBlock below. The attention, RMSNorm, AdaLN and RoPE backends
// were the eager PyTorch forms. kGoldenRopeMetadata: middle positions, causal first frame, FP64 grid; the block ran with
// these. kGoldenRopeDefault: all three off.
// ---------------------------------------------------------------------------------------------------------------------
// video tokens 0, 5, .., 20; channels 1, 5, .., 125
const std::vector<uint16_t> kGoldenVideo = {
    0xBE96, 0xBE95, 0x3E5A, 0xBF84, 0xBEAC, 0x3F66, 0xBF9B, 0x3EA3, 0x3FA3, 0x3EC4, 0x3F29, 0xBE39, 0xBF3B, 0x3C97,
    0xBF02, 0x3FA3, 0xBF07, 0xBF89, 0x3EBF, 0xBEA4, 0xBE57, 0xBFA6, 0x3E79, 0x3E9E, 0xBEC8, 0xBDF1, 0xBEAB, 0xBF3F,
    0xBE90, 0xBF9B, 0x3F38, 0xBF48, 0xBE76, 0xBDD6, 0x3E13, 0x3EEC, 0x3E16, 0x3EFE, 0x3BEB, 0xBF61, 0x3E4C, 0xBDCC,
    0xBF54, 0x3FB4, 0xBF03, 0xBE9A, 0xBF90, 0x3F26, 0xBF4C, 0x3F83, 0xBE30, 0xBE0E, 0xBEF7, 0xBFE1, 0xBF87, 0xBF3C,
    0xBE09, 0xBF48, 0xBEF5, 0xBE81, 0xBEBA, 0xBDB7, 0x3ECD, 0xBEA5, 0x3F19, 0x3F9E, 0x3E38, 0x3F20, 0x3E1D, 0x3ED8,
    0xBF94, 0x3FAB, 0x3E0F, 0xBF11, 0xBFAD, 0x3F1C, 0x3EA6, 0xBE16, 0x3CD1, 0x3E35, 0x3E05, 0xBF86, 0xBF33, 0x3E0A,
    0xBF09, 0xBF53, 0xBFF1, 0xBF56, 0x3D4B, 0xBF46, 0x3EC5, 0x3F83, 0xBD72, 0xBE08, 0x3F85, 0x3F16, 0x3E48, 0xBF26,
    0x3E58, 0x3F08, 0x3F78, 0x3F8C, 0x3E20, 0x3F90, 0x3F98, 0x3F25, 0xBF85, 0x3E40, 0xBF85, 0x3E4F, 0xBEDF, 0xBD88,
    0xBF9C, 0xBE98, 0xBF17, 0xBE7B, 0x3F15, 0xBF68, 0xBFB1, 0x3E2D, 0x3F92, 0xBEB9, 0x3E51, 0xBEFC, 0xBFCA, 0xBF9A,
    0x3F4E, 0xBDB2, 0xBF91, 0x3E26, 0x3F2E, 0x3F0E, 0x3F45, 0xBEC4, 0x3E52, 0x3B50, 0x3EA0, 0x3DDF, 0x3F16, 0xBF07,
    0xBEED, 0x3F21, 0xBDE8, 0xBFA7, 0xBE89, 0xBE21, 0x3D8E, 0xBFCE, 0x4003, 0xC006, 0x3EB2, 0x3E8D, 0x3FBB, 0x3F38,
    0xBF05, 0x3E91, 0xBFDA, 0x3E3D, 0x3E3D, 0x3EA3,
};
// every audio token; channels 0, 2, .., 62
const std::vector<uint16_t> kGoldenAudio = {
    0x3F8E, 0xBF5E, 0xBE92, 0xBC88, 0xBF4D, 0x3F5D, 0xBDAB, 0xBFA5, 0x3EEB, 0xBF86, 0x3F2C, 0xBEEC, 0xBFEC, 0xBD45,
    0xBDDF, 0xBF86, 0xC01C, 0x3F5E, 0xBF7F, 0x3F79, 0xBEDB, 0xBFE9, 0xBEDC, 0xBE90, 0x3F74, 0x3E0A, 0xBF0C, 0x3F31,
    0x3F4F, 0x3F9C, 0xBFBF, 0xBE8D, 0x3F4C, 0x3EC0, 0x3EB6, 0x3F4D, 0xBD3A, 0x3F16, 0xBF93, 0xBDBD, 0x3F1B, 0xBF6E,
    0x3DFD, 0x3EC2, 0xBECE, 0xBF3E, 0xBE31, 0x3E9B, 0xBFF6, 0xBF21, 0xBEE5, 0xBEB4, 0xBE59, 0x3F89, 0xBED2, 0x3F54,
    0x3EA8, 0x3F7B, 0x3F62, 0xBF67, 0xBF8A, 0xBF1B, 0xBF1B, 0x3DD6, 0x3F5F, 0xBED9, 0xBF3C, 0xBE5E, 0x3F1E, 0x3E86,
    0x3F5E, 0xBEC5, 0xBFC9, 0x3EF6, 0xBED5, 0xBF9C, 0xBFBC, 0xBF1B, 0xBEF8, 0xBF43, 0xBFCB, 0xBE8B, 0xBF2E, 0x3FA0,
    0x3D82, 0x3EF9, 0x3ECE, 0x3F7F, 0xBF20, 0x3E19, 0x3EB4, 0xBF38, 0x3F32, 0x3E84, 0xBF83, 0x3E7D, 0xBE0B, 0x3EEE,
    0xBFD6, 0x3F98, 0x3F26, 0x3FAB, 0xBE34, 0xBFB2, 0x3FB8, 0xBF94, 0x3E65, 0xBFED, 0x3FEB, 0xBF8C, 0xBF9E, 0x3F1C,
    0xBF75, 0x3D3A, 0xBEA0, 0x3FBC, 0xBEB3, 0xBF6E, 0x3EF1, 0xBE67, 0xBF26, 0xBE37, 0x3DE4, 0xBF13, 0xBD06, 0x3F46,
    0xC001, 0x3E9D, 0x3F1C, 0xBF82, 0xBFDB, 0xBF5A, 0xBF40, 0xBF85, 0x3F33, 0xBEA1, 0xBF5E, 0xBF62, 0xBEC5, 0xBF0F,
    0xBF83, 0x3F76, 0xBF5D, 0xBFAC, 0xBF58, 0x3E48, 0x3ECA, 0x3F9E, 0x3FDA, 0xBEF8, 0x3D16, 0x3FA4, 0x3FA4, 0x3F63,
    0x3DC9, 0x3E76, 0x3BB2, 0xBE41, 0x3E5E, 0x3FC7, 0xBF95, 0xBF8C, 0xBF47, 0xBEEF, 0x3EC1, 0x3F0A, 0xBF8B, 0x3EE5,
    0xBF73, 0xBF8F, 0x3ECA, 0xBF01, 0xC001, 0xBECB, 0xBF81, 0x3EE2, 0xBE21, 0xBE90, 0x3EB7, 0xBE5F, 0x3E15, 0xBFB3,
    0xBF5C, 0x3F5A, 0x3F07, 0xBE2F, 0x3FBF, 0xBF12, 0xBF3D, 0x3EEC, 0xBF89, 0x3FF7, 0xBEC6, 0xBF2D, 0xBD54, 0xBE0B,
    0x3EDF, 0xBF92, 0x3F12, 0xBED3, 0xBB74, 0x3DD9, 0xBF07, 0x3F26, 0xBF30, 0xBC72, 0x3E03, 0xBF1B, 0x3EE8, 0x3FA4,
    0x3F80, 0x3D85, 0x3EF2, 0xBF4B, 0xBE25, 0x3ED4, 0xBED6, 0x3D18, 0xBDC7, 0xBD71, 0xBF23, 0xBFA9, 0xBF15, 0xBE6F,
};
// cos, sin of v_self, a_self, v_cross, a_cross; tokens 0, 1, T/2, T-1; pairs 0, 1, 2, half/2, half-1
const std::vector<uint16_t> kGoldenRopeMetadata = {
    0x3F80, 0x0000, 0x3B56, 0xBF80, 0x3CC9, 0xBF80, 0xBF46, 0x3F22, 0x3F6D, 0x3EC4, 0x3F80, 0x0000, 0x3B56, 0xBF80,
    0x3CC9, 0xBF80, 0xBF46, 0x3F22, 0x3EC4, 0x3F6D, 0x3F80, 0x0000, 0x3D06, 0xBF80, 0x3D97, 0xBF7F, 0x3EF1, 0x3F62,
    0x3F6D, 0x3EC4, 0x3F80, 0x0000, 0x3DAE, 0xBF7F, 0x3D97, 0xBF7F, 0x3EF1, 0x3F62, 0xBF6D, 0x3EC4, 0x3A4E, 0xBF80,
    0xBF04, 0xBF5B, 0xBF75, 0xBE96, 0x3F7F, 0x3D89, 0xBA69, 0x3F80, 0x3B9A, 0xBF80, 0xBF03, 0xBF5C, 0xBF74, 0xBE99,
    0x3F5E, 0x3EFF, 0xBF80, 0xBA06, 0x3C8E, 0xBF80, 0xBEFE, 0xBF5E, 0xBF72, 0xBEA5, 0xBECC, 0x3F6B, 0xBF80, 0x38E5,
    0x3D14, 0xBF80, 0xBEF3, 0xBF61, 0xBF6F, 0xBEB5, 0xBF05, 0xBF5B, 0xBF80, 0xB9DF, 0x3B56, 0xBF80, 0xBF03, 0xBF5C,
    0xBF74, 0xBE98, 0x3F70, 0x3EB2, 0x3E84, 0x3F77, 0x3B56, 0xBF80, 0xBF03, 0xBF5C, 0xBF74, 0xBE98, 0x3F70, 0x3EB2,
    0x3E84, 0x3F77, 0x3D06, 0xBF80, 0xBEF5, 0xBF61, 0xBF70, 0xBEB2, 0xBF4F, 0xBF17, 0x3F5E, 0x3F00, 0x3DAE, 0xBF7F,
    0xBED5, 0xBF69, 0xBF67, 0xBEDF, 0xBF6A, 0xBED2, 0xBF5E, 0x3F00, 0x3A4E, 0xBF80, 0xBF04, 0xBF5B, 0xBF75, 0xBE96,
    0x3F7F, 0x3D89, 0xBA69, 0x3F80, 0x3B9A, 0xBF80, 0xBF03, 0xBF5C, 0xBF74, 0xBE99, 0x3F5E, 0x3EFF, 0xBF80, 0xBA06,
    0x3C8E, 0xBF80, 0xBEFE, 0xBF5E, 0xBF72, 0xBEA5, 0xBECC, 0x3F6B, 0xBF80, 0x38E5, 0x3D14, 0xBF80, 0xBEF3, 0xBF61,
    0xBF6F, 0xBEB5, 0xBF05, 0xBF5B, 0xBF80, 0xB9DF,
};
// cos, sin of v_self, a_self, v_cross, a_cross; tokens 0, 1, T/2, T-1; pairs 0, 1, 2, half/2, half-1
const std::vector<uint16_t> kGoldenRopeDefault = {
    0x3F80, 0x0000, 0xB33C, 0xBF80, 0xB33C, 0xBF80, 0x3F80, 0xB645, 0x3F80, 0xBA1D, 0x3F80, 0x0000, 0xB33C, 0xBF80,
    0xB33C, 0xBF80, 0x3F80, 0xB645, 0x3F35, 0x3F35, 0x3F80, 0x0000, 0x3D56, 0xBF80, 0x3D49, 0xBF80, 0x3E48, 0xBF7B,
    0x3F80, 0xBA1D, 0x3F80, 0x0000, 0x3DD6, 0xBF7F, 0x3D49, 0xBF80, 0x3E48, 0xBF7B, 0xBF35, 0x3F35, 0xB33C, 0xBF80,
    0xBF04, 0xBF5B, 0xBF75, 0xBE95, 0x3F80, 0xBCC8, 0x3F80, 0xBA1D, 0x3ACE, 0xBF80, 0xBF04, 0xBF5B, 0xBF75, 0xBE97,
    0x3F7D, 0x3E21, 0xBF80, 0x3A11, 0x3C68, 0xBF80, 0xBF00, 0xBF5E, 0xBF73, 0xBEA2, 0xBD38, 0x3F80, 0xBF80, 0x3950,
    0x3D07, 0xBF80, 0xBEF5, 0xBF61, 0xBF70, 0xBEB2, 0xBF4A, 0xBF1D, 0xBF80, 0x3A28, 0x3CD6, 0xBF80, 0xBEF9, 0xBF60,
    0xBF71, 0xBEAC, 0xBF7E, 0x3E03, 0xBF00, 0xBF5E, 0x3CD6, 0xBF80, 0xBEF9, 0xBF60, 0xBF71, 0xBEAC, 0xBF7E, 0x3E03,
    0xBF00, 0xBF5E, 0x3DA1, 0xBF7F, 0xBED9, 0xBF68, 0xBF68, 0xBED9, 0xBF72, 0x3EA9, 0x3F80, 0xB9AA, 0x3E06, 0xBF7E,
    0xBEB8, 0xBF6F, 0xBF5C, 0xBF02, 0xBF5B, 0x3F05, 0xBF00, 0x3F5E, 0x3A4E, 0xBF80, 0xBF04, 0xBF5B, 0xBF75, 0xBE96,
    0x3F7F, 0x3D89, 0x38BA, 0x3F80, 0x3B9A, 0xBF80, 0xBF03, 0xBF5C, 0xBF74, 0xBE99, 0x3F5E, 0x3EFF, 0xBF80, 0x39F4,
    0x3C8E, 0xBF80, 0xBEFE, 0xBF5E, 0xBF72, 0xBEA5, 0xBECC, 0x3F6B, 0xBF80, 0x3A8E, 0x3D14, 0xBF80, 0xBEF3, 0xBF61,
    0xBF6F, 0xBEB5, 0xBF05, 0xBF5B, 0xBF80, 0x3A11,
};

// ---------------------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------------------
// off + uniform[-amp, amp), rounded to BF16. The fixture script of the golden values uses the same generator.
static Bits rnd(uint64_t seed, size_t n, double amp, double off = 0.0) {
    Bits out(n);
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (seed << 32) + i + 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const double u = static_cast<double>(z >> 40) / 16777216.0;
        out[i] = f32_to_bf16(static_cast<float>(off + (2.0 * u - 1.0) * amp));
    }
    return out;
}
static double val(uint16_t v) { return bf16_to_f32(v); }
static double val(float v) { return v; }
static double val(double v) { return v; }

struct Error {
    double rel_l2 = 0.0, max = 0.0;
};
// Not finite counts as infinitely wrong.
template <class A, class B>
static Error diff(const std::vector<A>& got, const std::vector<B>& want) {
    if (got.size() != want.size() || got.empty()) return {INFINITY, INFINITY};
    double err = 0.0, ref = 0.0, worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = val(got[i]), w = val(want[i]);
        if (!std::isfinite(g) || !std::isfinite(w)) return {INFINITY, INFINITY};
        err += (g - w) * (g - w);
        ref += w * w;
        worst = std::max(worst, std::abs(g - w));
    }
    return {std::sqrt(err / std::max(ref, 1e-300)), worst};
}
template <class A, class B>
static bool near(const std::vector<A>& got, const std::vector<B>& want, double rel_l2, double max) {
    const Error e = diff(got, want);
    if (e.rel_l2 <= rel_l2 && e.max <= max) return true;
    std::fprintf(stderr, "  relL2 %.3g (limit %.3g), max %.3g (limit %.3g)\n", e.rel_l2, rel_l2, e.max, max);
    return false;
}

static double gelu(double x) { return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / std::numbers::pi) * (x + 0.044715 * x * x * x))); }

struct TempFile {
    std::string path;
    explicit TempFile(const std::string& content) {
        std::string name = (std::filesystem::temp_directory_path() / "ltx25_dit_XXXXXX").string();
        const int fd = ::mkstemp(name.data());
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        ::close(fd);
        path = name;
        std::ofstream out(path, std::ios::binary);
        out << content;
        out.close();
        if (!out) {
            std::remove(path.c_str());
            throw std::runtime_error("cannot write " + path);
        }
    }
    ~TempFile() { std::remove(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

struct Writer {
    std::string entries, data;
    void separate() { entries += entries.empty() ? "" : ","; }
    void metadata(const std::string& key, const std::string& value) {
        separate();
        std::string escaped;
        for (const char c : value) {
            if (c == '\\') escaped += "\\\\";
            else if (c == '"') escaped += "\\\"";
            else escaped += c;
        }
        entries += "\"__metadata__\":{\"" + key + "\":\"" + escaped + "\"}";
    }
    void add(const std::string& name, const char* dtype, const std::vector<int64_t>& shape, const void* bytes, size_t n) {
        separate();
        std::string dims;
        for (const int64_t d : shape) dims += (dims.empty() ? "" : ",") + std::to_string(d);
        entries += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + dims + "],\"data_offsets\":[" +
                   std::to_string(data.size()) + "," + std::to_string(data.size() + n) + "]}";
        data.append(static_cast<const char*>(bytes), n);
    }
    std::string finish() const {
        const std::string header = "{" + entries + "}";
        std::string out;
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(uint64_t{header.size()} >> (8 * i)));
        return out + header + data;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Video ops
// ---------------------------------------------------------------------------------------------------------------------
static void test_rounding() {
    size_t wrong = 0;
    for (uint32_t v = 0; v < 65536; ++v)
        if ((v & 0x7FFF) <= 0x7F80) wrong += vid::f32_to_bf16(vid::bf16_to_f32(static_cast<uint16_t>(v))) != v;
    // The loader has its own copy of the conversion; they must agree, ties and NaN included.
    for (uint64_t i = 0; i < 200000; ++i) {
        const uint32_t bits = static_cast<uint32_t>(i * 0x9E3779B1u) & (i % 3 ? 0xFFFFFFFFu : 0xFFFF8000u);
        wrong += vid::f32_to_bf16(std::bit_cast<float>(bits)) != b70::ltx25::f32_to_bf16(std::bit_cast<float>(bits));
    }
    CHECK(wrong == 0);
    CHECK(vid::round_as<uint16_t>(1.00390625f) == 1.0f && vid::round_as<float>(1.00390625f) == 1.00390625f);
}

static void test_weight_layout() {
    using vid::WeightLayout;
    for (const auto& [N, K] : {std::pair{35, 21}, {16, 16}, {1, 1}, {48, 64}, {17, 33}}) {
        const Bits src = rnd(1, static_cast<size_t>(N * K), 1.0, 3.0);      // no zeros
        const size_t elems = vid::weight_elements(WeightLayout::Vnni16, N, K);
        CHECK(elems == static_cast<size_t>((N + 15) / 16 * 16) * static_cast<size_t>((K + 15) / 16 * 16));
        Bits packed(elems, 0xFFFF);
        vid::cpu_pack_bf16_vnni(src.data(), packed.data(), N, K);
        std::set<size_t> used;
        bool same = true;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const size_t i = vid::weight_index(WeightLayout::Vnni16, n, k, K);
                same &= i < elems && packed[i] == src[static_cast<size_t>(n * K + k)];
                used.insert(i);
            }
        CHECK(same && used.size() == src.size());
        CHECK(std::count(packed.begin(), packed.end(), uint16_t{0}) == static_cast<std::ptrdiff_t>(elems - src.size()));
    }
    // Output 18, input 37 of a 40-input matrix: tile row 1 of 3 tiles, tile column 2, pair 2, output 2, second of the pair.
    CHECK(vid::weight_index(WeightLayout::Vnni16, 18, 37, 40) == (3 + 2) * 256 + 2 * 32 + 2 * 2 + 1);
}

static void test_gemm() {
    using vid::Activation, vid::WeightLayout;
    for (const auto& [M, N, K] : {std::array{1, 1, 1}, {3, 16, 32}, {9, 35, 21}, {33, 48, 100}}) {
        const size_t m_ = static_cast<size_t>(M), n_ = static_cast<size_t>(N), k_ = static_cast<size_t>(K);
        const Bits a = rnd(1, m_ * k_, 1.0), w = rnd(2, n_ * k_, 1.0), b = rnd(3, n_, 1.0);
        Bits packed(vid::weight_elements(WeightLayout::Vnni16, N, K));
        vid::cpu_pack_bf16_vnni(w.data(), packed.data(), N, K);
        for (const bool bias : {false, true})
            for (const Activation act : {Activation::None, Activation::GeluTanh}) {
                std::vector<double> want(m_ * n_), want_narrow(m_ * n_);
                for (size_t m = 0; m < m_; ++m)
                    for (size_t n = 0; n < n_; ++n) {
                        double s = bias ? val(b[n]) : 0.0;
                        for (size_t k = 0; k < k_; ++k) s += val(a[m * k_ + k]) * val(w[n * k_ + k]);
                        want[m * n_ + n] = act == Activation::None ? s : gelu(s);
                    }
                const uint16_t* bp = bias ? b.data() : nullptr;
                std::vector<float> f(m_ * n_), f2(m_ * n_);
                Bits h(m_ * n_), h2(m_ * n_);
                vid::cpu_bf16_gemm(a.data(), {w.data()}, bp, f.data(), M, N, K, act);
                vid::cpu_bf16_gemm(a.data(), {packed.data(), WeightLayout::Vnni16}, bp, f2.data(), M, N, K, act);
                vid::cpu_bf16_gemm(a.data(), {w.data()}, bp, h.data(), M, N, K, act);
                vid::cpu_bf16_gemm(a.data(), {packed.data(), WeightLayout::Vnni16}, bp, h2.data(), M, N, K, act);
                CHECK(near(f, want, 2e-6, 1e-5));
                CHECK(f == f2 && h == h2);
                CHECK(near(h, want, 6e-3, 6e-2));
                // The BF16 path rounds the sum before the activation and the result after it.
                std::vector<float> sum(m_ * n_);
                vid::cpu_bf16_gemm(a.data(), {w.data()}, bp, sum.data(), M, N, K);
                Bits stepwise(m_ * n_);
                for (size_t i = 0; i < sum.size(); ++i) stepwise[i] = f32_to_bf16(sum[i]);
                if (act == Activation::GeluTanh) vid::cpu_gelu_tanh(stepwise.data(), stepwise.data(), nullptr, M, N);
                CHECK(h == stepwise);
            }
    }
    Bits x(4), out(4);
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", vid::cpu_bf16_gemm(x.data(), {x.data()}, nullptr, out.data(), 0, 1, 1), 0);
    CHECK_THROWS(std::invalid_argument, "null matrix", vid::cpu_bf16_gemm(x.data(), {}, nullptr, out.data(), 1, 1, 1), 0);
}

static void test_gemm_route() {
    using vid::GemmRoute, vid::WeightLayout;
    const auto route = [](int M, int N, int K, uintptr_t a = 64, uintptr_t w = 128, uintptr_t b = 0, uintptr_t o = 16,
                          WeightLayout l = WeightLayout::Vnni16) { return vid::choose_gemm_route(a, w, b, o, l, M, N, K); };
    // Every projection of the block at any token count.
    for (const auto& [N, K] : {std::pair{4096, 4096}, {16384, 4096}, {4096, 16384}, {32, 4096}, {2048, 4096}, {4096, 2048},
                               {2048, 2048}, {8192, 2048}, {2048, 8192}, {32, 2048}})
        for (const int M : {1, 7, 304, 1216}) {
            CHECK(route(M, N, K) == GemmRoute::Xmx);
            CHECK(route(M, N, K, 64, 128, 0, 16, WeightLayout::RowMajor) == GemmRoute::Xmx);
        }
    CHECK(route(5, 64, 40) == GemmRoute::Xmx);
    for (const auto r : {route(5, 48, 64), route(5, 64, 36), route(5, 64, 34), route(5, 64, 16), route(5, 64, 64, 32), route(5, 64, 64, 64, 96),
                         route(5, 64, 64, 64, 128, 2), route(5, 64, 64, 64, 128, 0, 4), route(5, 64, 64, 64, 128, 0, 6)})
        CHECK(r == GemmRoute::Fallback);
    CHECK(vid::local_size(1216, 8) == 8 && vid::local_size(12, 8) == 4 && vid::local_size(7, 8) == 1);
}

static void test_attention() {
    for (const int hd : {16, 64, 128})
        for (const auto& [mq, mk] : {std::pair{9, 9}, {5, 23}, {17, 3}, {1, 1}})
            for (const float gate_scale : {0.0f, 1.0f, 2.0f}) {      // 0: no gate
                const int heads = 3;
                const size_t H = 3, D = static_cast<size_t>(hd), Q = static_cast<size_t>(mq), K = static_cast<size_t>(mk);
                const Bits q = rnd(1, Q * H * D, 2.0), k = rnd(2, K * H * D, 2.0), v = rnd(3, K * H * D, 1.0), g = rnd(4, Q * H, 3.0);
                const bool gated = gate_scale != 0.0f;
                std::vector<double> want(Q * H * D);
                for (size_t m = 0; m < Q; ++m)
                    for (size_t h = 0; h < H; ++h) {
                        std::vector<double> p(K);
                        double sum = 0.0;
                        for (size_t j = 0; j < K; ++j) {
                            double s = 0.0;
                            for (size_t d = 0; d < D; ++d) s += val(q[(m * H + h) * D + d]) * val(k[(j * H + h) * D + d]);
                            sum += p[j] = std::exp(s / std::sqrt(static_cast<double>(hd)));
                        }
                        const double f = gated ? gate_scale / (1.0 + std::exp(-val(g[m * H + h]))) : 1.0;
                        for (size_t j = 0; j < K; ++j)
                            for (size_t d = 0; d < D; ++d) want[(m * H + h) * D + d] += f * p[j] / sum * val(v[(j * H + h) * D + d]);
                    }
                std::vector<float> f(want.size());
                Bits b(want.size());
                const uint16_t* gp = gated ? g.data() : nullptr;
                vid::cpu_bidir_attn(q.data(), k.data(), v.data(), gp, f.data(), mq, mk, heads, hd, gated ? gate_scale : 1.0f);
                vid::cpu_bidir_attn(q.data(), k.data(), v.data(), gp, b.data(), mq, mk, heads, hd, gated ? gate_scale : 1.0f);
                CHECK(near(f, want, 5e-6, 1e-5));
                CHECK(near(b, want, 8e-3, 2e-2));
            }
    // Scores far outside the range of exp: the best key wins and nothing overflows.
    Bits q(64, f32_to_bf16(100.0f)), k(3 * 64), v(3 * 64);
    for (size_t j = 0; j < 3; ++j)
        for (size_t d = 0; d < 64; ++d) {
            k[j * 64 + d] = f32_to_bf16(j == 1 ? 100.0f : -100.0f);
            v[j * 64 + d] = f32_to_bf16(static_cast<float>(j) + 0.5f);
        }
    Bits out(64);
    vid::cpu_bidir_attn(q.data(), k.data(), v.data(), nullptr, out.data(), 1, 3, 1, 64);
    CHECK(out == Bits(64, f32_to_bf16(1.5f)));
    // Overflowed Q*K score must fail closed rather than emitting NaN.
    Bits q_big(64, f32_to_bf16(1.0e20f)), k_big(64, f32_to_bf16(1.0e20f)), v_one(64, f32_to_bf16(1.0f));
    CHECK_THROWS(std::invalid_argument, "overflow", vid::cpu_bidir_attn(q_big.data(), k_big.data(), v_one.data(), nullptr, out.data(), 1, 1, 1, 64), 0);
    // Overflowed weighted V sum must fail closed.
    Bits q_z(64, f32_to_bf16(0.0f)), k_z(2 * 64, f32_to_bf16(0.0f)), v_big(2 * 64, f32_to_bf16(1.7e38f));
    CHECK_THROWS(std::invalid_argument, "overflow", vid::cpu_bidir_attn(q_z.data(), k_z.data(), v_big.data(), nullptr, out.data(), 1, 2, 1, 64), 0);
    CHECK_THROWS(std::invalid_argument, "must be even", vid::cpu_bidir_attn(q.data(), k.data(), v.data(), nullptr, out.data(), 1, 1, 1, 33), 0);
    CHECK_THROWS(std::invalid_argument, "null attention", vid::cpu_bidir_attn(q.data(), k.data(), static_cast<const uint16_t*>(nullptr), nullptr, out.data(), 1, 1, 1, 64), 0);
}

static void test_rope() {
    {   // Coordinates: width fastest, then height, then time.
        vid::VideoGrid g{3, 2, 2, {8, 32, 32}, 24.0, false, false};
        std::vector<float> c = vid::cpu_video_coords(g);
        CHECK(c.size() == 36 && g.patches_per_frame() == 4);
        const auto token = [&](size_t t) { return std::array{c[t * 3], c[t * 3 + 1], c[t * 3 + 2]}; };
        const float s = 1.0f / 24.0f;
        CHECK((token(1) == std::array{0.0f, 0.0f, 32.0f}) && (token(2) == std::array{0.0f, 32.0f, 0.0f}));
        CHECK((token(11) == std::array{16.0f * s, 32.0f, 32.0f}));
        g.causal_first_frame = g.middle = true;         // frames start at 0, 1, 9 and end at 1, 9, 17
        c = vid::cpu_video_coords(g);
        CHECK((token(0) == std::array{0.5f * s, 16.0f, 16.0f}));
        CHECK(std::abs(token(11)[0] - 13.0f * s) < 1e-7f && token(11)[1] == 48.0f);
        g.frames = 0;
        CHECK_THROWS(std::invalid_argument, "grid is empty", vid::cpu_video_coords(g));
        g.frames = 1, g.fps = 0.0;
        CHECK_THROWS(std::invalid_argument, "fps", vid::cpu_video_coords(g));
    }
    CHECK(ltx25_audio_token_time(0) == 0.0f && std::abs(ltx25_audio_token_time(1) - 0.01f) < 1e-9f &&
          std::abs(ltx25_audio_token_time(26) - 1.01f) < 1e-6f);

    for (const auto grid : {vid::RopeGridPrecision::Fp32, vid::RopeGridPrecision::Fp64}) {
        // 3 axes over 2 heads x 32: 32 pairs, 10 frequencies, 2 leading pairs that do not rotate.
        const vid::RopeSpec spec{2, 32, 10000.0, grid};
        const std::vector<float> coords = {1.0f, 64.0f, 96.0f, 3.0f, 0.0f, 2048.0f};
        const std::array<double, 3> max_pos = {20.0, 2048.0, 2048.0};
        const vid::RopeTable<float> t = vid::cpu_build_rope<float>(coords, max_pos, spec);
        CHECK(t.tokens == 2 && t.half == 32 && t.cos.size() == 64 && t.sin.size() == 64);
        bool ok = true;
        for (size_t i = 0; i < 2; ++i) {
            for (size_t p = 0; p < 2; ++p) ok &= t.cos[i * 32 + p] == 1.0f && t.sin[i * 32 + p] == 0.0f;
            for (size_t f = 0; f < 10; ++f)
                for (size_t a = 0; a < 3; ++a) {
                    const double angle = std::pow(10000.0, static_cast<double>(f) / 9.0) * std::numbers::pi / 2.0 *
                                         (2.0 * coords[i * 3 + a] / max_pos[a] - 1.0);
                    const double tolerance = 1e-6 + std::abs(angle) * 1e-6;
                    ok &= std::abs(t.cos[i * 32 + 2 + f * 3 + a] - std::cos(angle)) < tolerance;
                    ok &= std::abs(t.sin[i * 32 + 2 + f * 3 + a] - std::sin(angle)) < tolerance;
                }
        }
        CHECK(ok);
        const std::vector<float> times = {0.5f};
        const vid::RopeTable<float> line = vid::cpu_build_rope_1d<float>(times, 20.0, spec);
        CHECK(line.half == 32 && std::abs(line.cos[0] - std::cos(std::numbers::pi / 2.0 * 0.95)) < 1e-6);
    }
    {   // Rotation: pairs are (i, i + hd/2) inside a head, and each head has its own angles.
        const int tokens = 2, heads = 3, hd = 8;
        std::vector<float> x(48), cs(24), sn(24);
        for (size_t i = 0; i < 48; ++i) x[i] = static_cast<float>(i) - 20.0f;
        for (size_t i = 0; i < 24; ++i) {
            cs[i] = std::cos(0.3f * static_cast<float>(i));
            sn[i] = std::sin(0.3f * static_cast<float>(i));
        }
        std::vector<double> want(48);
        for (size_t v = 0; v < 6; ++v)
            for (size_t i = 0; i < 4; ++i) {
                const double a = x[v * 8 + i], b = x[v * 8 + 4 + i], c = cs[v * 4 + i], s = sn[v * 4 + i];
                want[v * 8 + i] = c * a - s * b;
                want[v * 8 + 4 + i] = s * a + c * b;
            }
        std::vector<float> f = x;
        vid::cpu_apply_rope_split_half(f.data(), cs.data(), sn.data(), tokens, heads, hd);
        CHECK(near(f, want, 1e-6, 1e-5));
        Bits b;
        for (const float e : x) b.push_back(f32_to_bf16(e));
        vid::cpu_apply_rope_split_half(b.data(), cs.data(), sn.data(), tokens, heads, hd);
        CHECK(near(b, want, 6e-3, 0.25));
        // Mixed-precision cancellation: intermediates stay in Table (FP32) precision before final BF16 cast.
        Bits bc = {f32_to_bf16(1.0f), f32_to_bf16(1.0f)};
        const float cf = 1.0001f, sf = 1.0f;
        vid::cpu_apply_rope_split_half(bc.data(), &cf, &sf, 1, 1, 2);
        CHECK(bc[0] == f32_to_bf16(cf * 1.0f - sf * 1.0f));
        CHECK_THROWS(std::invalid_argument, "null RoPE", vid::cpu_apply_rope_split_half(b.data(), cs.data(), static_cast<const float*>(nullptr), 1, 1, 8), 0);
        // Stride overflow and null/overlap validation.
        Bits tmp(16, f32_to_bf16(1.0f));
        vid::FrameParam bad_stride{tmp.data(), nullptr, std::numeric_limits<size_t>::max(), 2, 1};
        CHECK_THROWS(std::invalid_argument, "overflow", vid::cpu_adaln_rms_modulate(tmp.data(), tmp.data(), bad_stride, bad_stride, 2, 8), 0);
        CHECK_THROWS(std::invalid_argument, "null GELU", vid::cpu_gelu_tanh(static_cast<const uint16_t*>(nullptr), tmp.data(), nullptr, 1, 8), 0);
        CHECK_THROWS(std::invalid_argument, "null RMSNorm", vid::cpu_rms_norm(tmp.data(), nullptr, static_cast<uint16_t*>(nullptr), 1, 8, 1e-6f), 0);
        CHECK_THROWS(std::invalid_argument, "overlap", vid::cpu_gated_residual_add(tmp.data(), tmp.data(), vid::FrameParam{tmp.data(), nullptr, 8, 1, 1}, 1, 8), 0);
    }
    const std::vector<float> coords = {1.0f, 2.0f};
    const std::array<double, 3> three = {20.0, 20.0, 20.0};
    CHECK_THROWS(std::invalid_argument, "do not match the axes", vid::cpu_build_rope<float>(coords, three, {1, 64}));
    CHECK_THROWS(std::invalid_argument, "max_pos must be finite and positive", vid::cpu_build_rope_1d<float>(coords, 0.0, {1, 64}));
}

static void test_modulation() {
    const int frames = 3, per_frame = 4, tokens = 12, dim = 40;
    const size_t D = 40, T = 12;
    const Bits x = rnd(1, T * D, 3.0), params = rnd(2, 3 * 2 * D, 0.5), table = rnd(3, 2 * D, 0.5);
    // Two parameters per frame row, as the timestep embedding stores them.
    const vid::FrameParam scale{params.data() + D, table.data() + D, 2 * D, frames, per_frame};
    const vid::FrameParam shift{params.data(), table.data(), 2 * D, frames, per_frame};
    for (const bool normalize : {true, false}) {
        std::vector<double> want(T * D);
        for (size_t t = 0; t < T; ++t) {
            double sq = 0.0;
            for (size_t d = 0; d < D; ++d) sq += val(x[t * D + d]) * val(x[t * D + d]);
            const double inv = normalize ? 1.0 / std::sqrt(sq / 40.0 + 1e-6) : 1.0;
            const size_t row = t / 4 * 2 * D;
            for (size_t d = 0; d < D; ++d) {
                // The parameters themselves are BF16 sums.
                const double sc = val(f32_to_bf16(static_cast<float>(val(params[row + D + d]) + val(table[D + d]))));
                const double sh = val(f32_to_bf16(static_cast<float>(val(params[row + d]) + val(table[d]))));
                want[t * D + d] = val(x[t * D + d]) * inv * (1.0 + sc) + sh;
            }
        }
        std::vector<float> xf(T * D), f(T * D);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf16_to_f32(x[i]);
        Bits b(T * D), expanded(T * D), in_place = x;
        vid::cpu_adaln_rms_modulate(xf.data(), f.data(), scale, shift, tokens, dim, 1e-6f, normalize);
        vid::cpu_adaln_rms_modulate(x.data(), b.data(), scale, shift, tokens, dim, 1e-6f, normalize);
        CHECK(near(f, want, 1e-6, 1e-5));
        CHECK(near(b, want, 8e-3, 5e-2));
        vid::cpu_adaln_rms_modulate(in_place.data(), in_place.data(), scale, shift, tokens, dim, 1e-6f, normalize);
        CHECK(in_place == b);
        // A row per token gives the same bits as a row per frame.
        Bits wide;
        for (size_t t = 0; t < T; ++t)
            wide.insert(wide.end(), params.begin() + static_cast<std::ptrdiff_t>(t / 4 * 2 * D),
                        params.begin() + static_cast<std::ptrdiff_t>((t / 4 + 1) * 2 * D));
        vid::cpu_adaln_rms_modulate(x.data(), expanded.data(), vid::FrameParam{wide.data() + D, table.data() + D, 2 * D, tokens, 1},
                                    vid::FrameParam{wide.data(), table.data(), 2 * D, tokens, 1}, tokens, dim, 1e-6f, normalize);
        CHECK(expanded == b);
    }
    {   // Residual: one rounding, or the product rounded first.
        const Bits y = rnd(4, T * D, 2.0);
        const vid::FrameParam gate{params.data(), nullptr, 2 * D, frames, per_frame};
        Bits one = x, two = x, want_one(T * D), want_two(T * D);
        std::vector<double> want(T * D);
        for (size_t i = 0; i < T * D; ++i) {
            const float p = bf16_to_f32(y[i]) * bf16_to_f32(params[i / D / 4 * 2 * D + i % D]);
            want[i] = val(x[i]) + static_cast<double>(p);
            want_one[i] = f32_to_bf16(bf16_to_f32(x[i]) + p);
            want_two[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(f32_to_bf16(p)));
        }
        vid::cpu_gated_residual_add(one.data(), y.data(), gate, tokens, dim);
        vid::cpu_gated_residual_add(two.data(), y.data(), gate, tokens, dim, true);
        CHECK(one == want_one && two == want_two && one != two);
        std::vector<float> xf, yf;
        for (size_t i = 0; i < T * D; ++i) xf.push_back(bf16_to_f32(x[i])), yf.push_back(bf16_to_f32(y[i]));
        vid::cpu_gated_residual_add(xf.data(), yf.data(), gate, tokens, dim);
        CHECK(near(xf, want, 1e-6, 1e-6));
    }
    {   // Weighted norm: unit RMS times the weight.
        const Bits weight = rnd(5, D, 0.25, 1.0);
        Bits plain = x, weighted = x;
        vid::cpu_rms_norm(plain.data(), nullptr, plain.data(), tokens, dim, 1e-5f);
        vid::cpu_rms_norm(weighted.data(), weight.data(), weighted.data(), tokens, dim, 1e-5f);
        std::vector<double> want(T * D);
        for (size_t t = 0; t < T; ++t) {
            double sq = 0.0, unit = 0.0;
            for (size_t d = 0; d < D; ++d) sq += val(x[t * D + d]) * val(x[t * D + d]), unit += val(plain[t * D + d]) * val(plain[t * D + d]);
            CHECK(std::abs(unit / 40.0 - 1.0) < 5e-3);
            for (size_t d = 0; d < D; ++d) want[t * D + d] = val(x[t * D + d]) / std::sqrt(sq / 40.0 + 1e-5) * val(weight[d]);
        }
        CHECK(near(weighted, want, 4e-3, 2e-2));
        std::vector<float> zero(D);
        vid::cpu_rms_norm(zero.data(), nullptr, zero.data(), 1, dim, 1e-5f);
        CHECK(zero == std::vector<float>(D));
    }
    Bits out = x;
    const auto add = [&](const vid::FrameParam& p) { vid::cpu_gated_residual_add(out.data(), x.data(), p, tokens, dim); return 0; };
    CHECK_THROWS(std::invalid_argument, "do not cover", add({params.data(), nullptr, D, 3, 3}));
    CHECK_THROWS(std::invalid_argument, "overlap", add({params.data(), nullptr, D - 1, 3, 4}));
    CHECK_THROWS(std::invalid_argument, "empty modulation", add({nullptr, nullptr, D, 3, 4}));
    CHECK(out == x);
}

static void test_gelu() {
    std::vector<float> x;
    for (int i = -400; i < 400; ++i) x.push_back(static_cast<float>(i) * 0.03125f);
    const Bits bias = rnd(1, 80, 1.0);
    std::vector<double> want(800), shifted(800);
    for (size_t i = 0; i < 800; ++i) want[i] = gelu(x[i]), shifted[i] = gelu(x[i] + val(bias[i % 80]));
    std::vector<float> f(800);
    vid::cpu_gelu_tanh(x.data(), f.data(), nullptr, 10, 80);
    CHECK(near(f, want, 1e-6, 5e-6));
    vid::cpu_gelu_tanh(x.data(), f.data(), bias.data(), 10, 80);
    CHECK(near(f, shifted, 1e-6, 5e-6));
    Bits b;
    for (const float v : x) b.push_back(f32_to_bf16(v));
    vid::cpu_gelu_tanh(b.data(), b.data(), nullptr, 10, 80);     // these inputs are exact in BF16
    CHECK(near(b, want, 4e-3, 4e-2));
    std::vector<float> far = {-1e6f, 1e6f, 0.0f};
    vid::cpu_gelu_tanh(far.data(), far.data(), nullptr, 1, 3);
    CHECK(far[0] == 0.0f && far[1] == 1e6f && far[2] == 0.0f);
}

// ---------------------------------------------------------------------------------------------------------------------
// Block
// ---------------------------------------------------------------------------------------------------------------------
static void test_tensor_names() {
    const Ltx25AvBlockConfig c;
    Ltx25AvBlockWeights w;
    std::vector<std::string> got;
    uint64_t bytes = 0;
    for (const Ltx25BlockTensor& t : ltx25_av_block_tensors(c, w)) {
        const bool table = t.kind == Ltx25TensorKind::Table;
        std::string line = t.name + (table ? " F32 " : " BF16 ");
        for (size_t i = 0; i < t.shape().size(); ++i) line += (i ? "x" : "") + std::to_string(t.shape()[i]);
        got.push_back(line);
        bytes += static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols) * (table ? 4 : 2);
        CHECK(*t.slot == nullptr);
    }
    std::sort(got.begin(), got.end());
    std::vector<std::string> want = kPublishedBlock;
    std::sort(want.begin(), want.end());
    CHECK(got.size() == 84 && got == want);
    CHECK(bytes == kPublishedBlockBytes);
    // In BF16 the block takes the same room in both layouts: 4 bytes less per table element, vectors padded to 64 bytes.
    CHECK(ltx25_av_block_elems(c, vid::WeightLayout::RowMajor) == 386674880);
    CHECK(ltx25_av_block_elems(c, vid::WeightLayout::Vnni16) == 386674880);
}

struct TinyBlock {
    Ltx25AvBlockConfig cfg;
    Bits vx, ax, v_context, a_context, v_time, a_time, v_cross, a_cross, v_gate, a_gate, v_prompt, a_prompt;
    Ltx25RopeHost rope;

    TinyBlock() {
        cfg.n_blocks = 2;
        cfg.v_heads = cfg.a_heads = 4;
        cfg.v_head_dim = 32, cfg.a_head_dim = 16;
        cfg.v_context_dim = 128, cfg.a_context_dim = 64;
        cfg.causal_first_frame = cfg.middle_positions = true;
        cfg.rope_grid = vid::RopeGridPrecision::Fp64;
        vx = rnd(1, 24 * 128, 1.0), ax = rnd(2, 7 * 64, 1.0);
        v_context = rnd(3, 5 * 128, 1.0), a_context = rnd(4, 6 * 64, 1.0);
        v_time = rnd(5, 3 * 9 * 128, 0.5), a_time = rnd(6, 7 * 9 * 64, 0.5);
        v_cross = rnd(7, 3 * 4 * 128, 0.5), a_cross = rnd(8, 7 * 4 * 64, 0.5);
        v_gate = rnd(9, 3 * 128, 0.5), a_gate = rnd(10, 7 * 64, 0.5);
        v_prompt = rnd(11, 2 * 128, 0.5), a_prompt = rnd(12, 2 * 64, 0.5);
        rope = build_ltx25_rope(cfg, 3, 2, 4, 7, 24.0);
    }

    // 3 frames of 2 x 4 video tokens and 7 audio tokens. Video embeddings have a row per frame, audio ones a row per token.
    Ltx25AvBlockInputs inputs(Bits& v, Bits& a) const {
        Ltx25AvBlockInputs in;
        in.v_tokens = 24, in.a_tokens = 7, in.v_context_tokens = 5, in.a_context_tokens = 6;
        in.vx = v.data(), in.ax = a.data(), in.v_context = v_context.data(), in.a_context = a_context.data();
        in.v_time = {v_time.data(), 3, 8}, in.a_time = {a_time.data(), 7, 1};
        in.v_prompt = {v_prompt.data(), 1, 5}, in.a_prompt = {a_prompt.data(), 1, 6};
        in.v_cross = {v_cross.data(), 3, 8}, in.a_cross = {a_cross.data(), 7, 1};
        in.v_cross_gate = {v_gate.data(), 3, 8}, in.a_cross_gate = {a_gate.data(), 7, 1};
        return in;
    }
};

struct Edits {
    std::string prefix = "model.diffusion_model.";
    std::string drop = {}, retype = {}, reshape = {}, widen = {}, extra = {};
};

// The fixture's checkpoint. Tensor i in name order uses seed 100 + i. The tables are F32 and not exact in BF16; rounding
// them to nearest gives the values the reference used. Block 1 holds other values, so a mix-up cannot go unnoticed.
static std::string tiny_checkpoint(const Ltx25AvBlockConfig& c, const Edits& e = {}) {
    Ltx25AvBlockWeights unused;
    std::vector<Ltx25BlockTensor> tensors = ltx25_av_block_tensors(c, unused);
    std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    Writer w;
    w.metadata("format", "pt");
    for (int block = 0; block < c.n_blocks; ++block) {
        const std::string p = e.prefix + "transformer_blocks." + std::to_string(block) + ".";
        for (size_t i = 0; i < tensors.size(); ++i) {
            const Ltx25BlockTensor& t = tensors[i];
            if (block == 0 && t.name == e.drop) continue;
            const bool table = t.kind == Ltx25TensorKind::Table;
            double amp = 0.25, off = 0.0;
            if (table) amp = 0.5;
            else if (t.name.ends_with("_norm.weight")) off = 1.0;
            else if (!t.name.ends_with(".bias")) amp = std::sqrt(3.0 / t.cols);
            const Bits v = rnd(100 + i + static_cast<size_t>(block) * 1000, static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols), amp, off);
            std::vector<int64_t> shape = t.shape();
            if (block == 0 && t.name == e.reshape) shape.insert(shape.begin(), 1);
            if (table || (block == 0 && t.name == e.widen)) {
                std::vector<float> f;
                for (const uint16_t b : v) f.push_back(bf16_to_f32(b) * 1.0009765625f);
                w.add(p + t.name, "F32", shape, f.data(), f.size() * 4);
            } else {
                w.add(p + t.name, block == 0 && t.name == e.retype ? "F16" : "BF16", shape, v.data(), v.size() * 2);
            }
        }
    }
    if (!e.extra.empty()) w.add(e.prefix + "transformer_blocks.0." + e.extra, "BF16", {1}, "xx", 2);
    return w.finish();
}

static void test_loading() {
    const TinyBlock tiny;
    const TempFile tmp(tiny_checkpoint(tiny.cfg));
    const SingleSafetensorsFile file(tmp.path);
    CHECK(file.tensors().size() == 168 && ltx25_dit_prefix(file) == "model.diffusion_model.");

    const Ltx25AvBlockHost row = load_ltx25_av_block_host(file, tiny.cfg, 0);
    // Tables: 9, 2 and 5 rows of 128 and of 64. The odd zero does not round.
    CHECK(row.rounded_table_values > 3000 && row.rounded_table_values <= 16 * 192);
    Ltx25AvBlockWeights w = row.weights;
    std::vector<Ltx25BlockTensor> tensors = ltx25_av_block_tensors(tiny.cfg, w);
    std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    // Chunks of one VNNI tile row of the widest matrix, and an uneven size: the same bits as one big chunk.
    for (const size_t chunk : {size_t{16384}, size_t{40000}, kLtx25UploadChunk}) {
        const Ltx25AvBlockHost again = load_ltx25_av_block_host(file, tiny.cfg, 0, vid::WeightLayout::RowMajor, chunk);
        const Ltx25AvBlockHost packed = load_ltx25_av_block_host(file, tiny.cfg, 0, vid::WeightLayout::Vnni16, chunk);
        CHECK(again.storage == row.storage && again.rounded_table_values == row.rounded_table_values);
        Ltx25AvBlockWeights pw = packed.weights;
        std::vector<Ltx25BlockTensor> pt = ltx25_av_block_tensors(tiny.cfg, pw);
        std::sort(pt.begin(), pt.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
        size_t wrong = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const Ltx25BlockTensor& t = tensors[i];
            const Bits want = rnd(100 + i, static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols),
                                  t.kind == Ltx25TensorKind::Table ? 0.5 : t.kind == Ltx25TensorKind::Vector ? 0.25 : std::sqrt(3.0 / t.cols),
                                  t.name.ends_with("_norm.weight") ? 1.0 : 0.0);
            const auto layout = t.kind == Ltx25TensorKind::Matrix ? vid::WeightLayout::Vnni16 : vid::WeightLayout::RowMajor;
            wrong += !std::equal(want.begin(), want.end(), *t.slot);
            for (int n = 0; n < t.rows; ++n)
                for (int k = 0; k < t.cols; ++k)
                    wrong += (*pt[i].slot)[vid::weight_index(layout, n, k, t.cols)] !=
                             want[vid::weight_index(vid::WeightLayout::RowMajor, n, k, t.cols)];
            wrong += (*t.slot - row.storage.data()) % 32 != 0;
        }
        CHECK(wrong == 0);
    }
    CHECK(load_ltx25_av_block_host(file, tiny.cfg, 1).storage != row.storage);

    const auto load = [&](size_t chunk) { return load_ltx25_av_block_host(file, tiny.cfg, 0, vid::WeightLayout::Vnni16, chunk).storage.size(); };
    CHECK_THROWS(std::invalid_argument, "smaller than one group", load(1024));
    CHECK_THROWS(std::invalid_argument, "at most 16 MiB", load(kLtx25UploadChunk + 1));
    CHECK_THROWS(std::runtime_error, "missing tensor", load_ltx25_av_block_host(file, tiny.cfg, 2));
    CHECK_THROWS(std::runtime_error, "unexpected shape", load_ltx25_av_block_host(file, Ltx25AvBlockConfig{}, 0));

    const auto edited = [&](const Edits& e) {
        const TempFile t(tiny_checkpoint(tiny.cfg, e));
        const SingleSafetensorsFile f(t.path);
        return load_ltx25_av_block_host(f, tiny.cfg, 0).storage == row.storage;
    };
    CHECK(edited({.prefix = ""}) && edited({.prefix = "diffusion_model."}));
    CHECK_THROWS(std::runtime_error, "exactly one LTX 2.5 transformer", edited({.prefix = "other."}));
    CHECK_THROWS(std::runtime_error, "missing tensor model.diffusion_model.transformer_blocks.0.attn2.to_gate_logits.bias",
                 edited({.drop = "attn2.to_gate_logits.bias"}));
    CHECK_THROWS(std::runtime_error, "has 85 tensors, expected 84", edited({.extra = "ff.net.2.bias"}));
    CHECK_THROWS(std::runtime_error, "not BF16 or F32", edited({.retype = "attn1.to_q.weight"}));
    CHECK_THROWS(std::runtime_error, "unexpected shape", edited({.reshape = "audio_ff.net.2.bias"}));
    CHECK_THROWS(std::runtime_error, "values BF16 cannot hold", edited({.widen = "attn1.to_q.weight"}));
}

static void test_block_rope() {
    const TinyBlock tiny;
    const auto check = [](const Ltx25RopeHost& r, const Bits& golden, const char* what) {
        Bits got;
        for (const vid::RopeTable<uint16_t>* t : {&r.v_self, &r.a_self, &r.v_cross, &r.a_cross}) {
            const size_t T = static_cast<size_t>(t->tokens), half = static_cast<size_t>(t->half);
            for (const size_t token : {size_t{0}, size_t{1}, T / 2, T - 1})
                for (const size_t i : {size_t{0}, size_t{1}, size_t{2}, half / 2, half - 1}) {
                    got.push_back(t->cos[token * half + i]);
                    got.push_back(t->sin[token * half + i]);
                }
        }
        // The largest angles are about 1.6e4, where one FP32 step is 1e-3.
        const bool ok = near(got, golden, 1e-2, 6e-3);
        if (!ok) std::fprintf(stderr, "  RoPE golden: %s\n", what);
        return ok;
    };
    CHECK(tiny.rope.v_self.tokens == 24 && tiny.rope.v_self.half == 64 && tiny.rope.v_cross.half == 32 && tiny.rope.a_cross.tokens == 7);
    CHECK(check(tiny.rope, kGoldenRopeMetadata, "metadata flags"));
    Ltx25AvBlockConfig c = tiny.cfg;
    c.causal_first_frame = c.middle_positions = false;
    c.rope_grid = vid::RopeGridPrecision::Fp32;
    CHECK(check(build_ltx25_rope(c, 3, 2, 4, 7, 24.0), kGoldenRopeDefault, "default flags"));
    CHECK_THROWS(std::invalid_argument, "bad audio token count", build_ltx25_rope(c, 3, 2, 4, 0, 24.0));
}

static void test_block() {
    const TinyBlock tiny;
    const TempFile tmp(tiny_checkpoint(tiny.cfg));
    const SingleSafetensorsFile file(tmp.path);
    const Ltx25AvBlockHost row = load_ltx25_av_block_host(file, tiny.cfg, 0);
    const Ltx25AvBlockHost packed = load_ltx25_av_block_host(file, tiny.cfg, 0, vid::WeightLayout::Vnni16, 16384);
    const auto run = [&](const Ltx25AvBlockHost& h, int ff_rows, auto&& edit) {
        std::pair<Bits, Bits> x{tiny.vx, tiny.ax};
        Ltx25AvBlockInputs in = tiny.inputs(x.first, x.second);
        edit(in);
        run_av_block_cpu_ref(tiny.cfg, h.weights, in, tiny.rope, ff_rows);
        return x;
    };
    const auto keep = [](Ltx25AvBlockInputs&) {};
    const auto base = run(row, 4096, keep);

    Bits v, a;
    for (size_t t = 0; t < 24; t += 5)
        for (size_t d = 1; d < 128; d += 4) v.push_back(base.first[t * 128 + d]);
    for (size_t t = 0; t < 7; ++t)
        for (size_t d = 0; d < 64; d += 2) a.push_back(base.second[t * 64 + d]);
    const Error ev = diff(v, kGoldenVideo), ea = diff(a, kGoldenAudio);
    std::printf("block vs reference: video relL2 %.4f max %.4f, audio relL2 %.4f max %.4f\n", ev.rel_l2, ev.max, ea.rel_l2, ea.max);
    // Bit-identical with g++ -O2 on x86-64; the tolerance leaves room for a compiler that contracts to FMA.
    CHECK(near(v, kGoldenVideo, 2.5e-3, 1e-2));
    CHECK(near(a, kGoldenAudio, 2.5e-3, 1e-2));

    CHECK(run(packed, 4096, keep) == base);
    for (const int rows : {1, 5, 8, 24}) CHECK(run(row, rows, keep) == base);

    // One video row per token instead of one per frame.
    const auto expand = [](const Bits& b, size_t width) {
        Bits out;
        for (size_t t = 0; t < 24; ++t)
            out.insert(out.end(), b.begin() + static_cast<std::ptrdiff_t>(t / 8 * width), b.begin() + static_cast<std::ptrdiff_t>((t / 8 + 1) * width));
        return out;
    };
    const Bits time = expand(tiny.v_time, 9 * 128), cross = expand(tiny.v_cross, 4 * 128), gate = expand(tiny.v_gate, 128);
    CHECK(run(row, 4096, [&](Ltx25AvBlockInputs& in) {
              in.v_time = {time.data(), 24, 1};
              in.v_cross = {cross.data(), 24, 1};
              in.v_cross_gate = {gate.data(), 24, 1};
          }) == base);

    // Without audio the video stream equals the one with the audio-to-video step off, and the audio is untouched.
    const auto alone = run(row, 4096, [](Ltx25AvBlockInputs& in) { in.a_tokens = 0; });
    const auto no_a2v = run(row, 4096, [](Ltx25AvBlockInputs& in) { in.audio_to_video = false; });
    const auto no_v2a = run(row, 4096, [](Ltx25AvBlockInputs& in) { in.video_to_audio = false; });
    CHECK(alone.first == no_a2v.first && alone.second == tiny.ax && alone.first != base.first);
    CHECK(no_a2v.second != base.second);        // video-to-audio reads the video that audio-to-video updated
    CHECK(no_v2a.first == base.first && no_v2a.second != base.second);

    const auto broken = [&](auto&& edit) { return run(row, 4096, edit).first.size(); };
    CHECK_THROWS(std::invalid_argument, "v_time does not cover", broken([](Ltx25AvBlockInputs& in) { in.v_time.rows = 2; }));
    CHECK_THROWS(std::invalid_argument, "a_cross_gate does not cover", broken([](Ltx25AvBlockInputs& in) { in.a_cross_gate.data = nullptr; }));
    CHECK_THROWS(std::invalid_argument, "missing audio inputs", broken([](Ltx25AvBlockInputs& in) { in.a_context = nullptr; }));
    CHECK_THROWS(std::invalid_argument, "RoPE table does not match", broken([](Ltx25AvBlockInputs& in) {
                     in.v_tokens = 16;
                     in.v_time.rows = in.v_cross.rows = in.v_cross_gate.rows = 2;
                 }));
    CHECK_THROWS(std::invalid_argument, "limits are out of range", run(row, 0, keep));
}

// In a packed model only the video ff_in stays row-major, and only above 4096 outputs.
static void test_ff_in_layout() {
    using vid::WeightLayout;
    Ltx25AvBlockWeights unused;
    std::vector<std::string> row_major;
    for (const Ltx25BlockTensor& t : ltx25_av_block_tensors(Ltx25AvBlockConfig{}, unused))
        if (t.kind == Ltx25TensorKind::Matrix && ltx25_stored_layout(t, WeightLayout::Vnni16) == WeightLayout::RowMajor) row_major.push_back(t.name);
    CHECK(row_major == std::vector<std::string>{"ff.net.0.proj.weight"});

    TinyBlock tiny;
    CHECK(ltx25_ff_in_layout(tiny.cfg, WeightLayout::Vnni16) == WeightLayout::Vnni16);
    tiny.cfg.n_blocks = 1;
    tiny.cfg.ff_mult = 33;          // 4224 outputs
    for (const bool bias : {false, true}) {
        tiny.cfg.ff_bias = bias;
        const TempFile tmp(tiny_checkpoint(tiny.cfg));
        const SingleSafetensorsFile file(tmp.path);
        const Ltx25AvBlockHost row = load_ltx25_av_block_host(file, tiny.cfg, 0);
        const Ltx25AvBlockHost packed = load_ltx25_av_block_host(file, tiny.cfg, 0, WeightLayout::Vnni16);
        const size_t elems = 4224 * 128;
        CHECK(std::equal(row.weights.ff_in.w, row.weights.ff_in.w + elems, packed.weights.ff_in.w));
        CHECK(!std::equal(row.weights.ff_out.w, row.weights.ff_out.w + elems, packed.weights.ff_out.w));
        const auto run = [&](const Ltx25AvBlockHost& h) {
            std::pair<Bits, Bits> x{tiny.vx, tiny.ax};
            run_av_block_cpu_ref(tiny.cfg, h.weights, tiny.inputs(x.first, x.second), tiny.rope);
            return x;
        };
        CHECK(run(packed) == run(row));
    }
}

static void test_config() {
    const auto parse = [](const std::string& transformer) {
        Writer w;
        w.metadata("config", "{\"transformer\":{" + transformer + "}}");
        const TempFile tmp(w.finish());
        return ltx25_av_config_from_metadata(SingleSafetensorsFile(tmp.path));
    };
    const std::string need = R"("rope_type":"split","apply_gated_attention":true,"cross_attention_adaln":true)";
    const Ltx25AvBlockConfig plain = parse(need);
    CHECK(plain.n_blocks == 48 && plain.v_dim() == 4096 && plain.a_dim() == 2048 && plain.ff_bias && !plain.causal_first_frame);
    const Ltx25AvBlockConfig full = parse(need + R"(,"num_layers":3,"ff_bias":false,"causal_temporal_positioning":true,)"
        R"("use_middle_indices_grid":true,"frequencies_precision":"float64","positional_embedding_max_pos":[30,1024,512],)"
        R"("audio_positional_embedding_max_pos":[25],"vae_scale_factors":[4,16,16])");
    CHECK(full.n_blocks == 3 && !full.ff_bias && full.causal_first_frame && full.middle_positions);
    CHECK(full.rope_grid == vid::RopeGridPrecision::Fp64 && full.audio_max_pos == 25.0);
    CHECK((full.video_max_pos == std::array{30.0, 1024.0, 512.0}) && (full.video_cell == std::array{4, 16, 16}));
    CHECK_THROWS(std::runtime_error, "only split RoPE", parse(R"("apply_gated_attention":true)"));
    CHECK_THROWS(std::runtime_error, "needs gated attention", parse(R"("rope_type":"split")"));
    CHECK_THROWS(std::runtime_error, "num_layers is out of range", parse(need + R"(,"num_layers":0)"));
    CHECK_THROWS(std::runtime_error, "ff_bias is not a boolean", parse(need + R"(,"ff_bias":1)"));
    CHECK_THROWS(std::runtime_error, "wrong shape", parse(need + R"(,"vae_scale_factors":[8,32])"));
    CHECK_THROWS(std::runtime_error, "unknown frequencies_precision", parse(need + R"(,"frequencies_precision":"float16")"));
    CHECK_THROWS(std::invalid_argument, "as wide as its stream", parse(need + R"(,"cross_attention_dim":2048)"));
    const TinyBlock tiny;
    const TempFile tmp(tiny_checkpoint(tiny.cfg));
    CHECK_THROWS(std::runtime_error, "no config metadata", ltx25_av_config_from_metadata(SingleSafetensorsFile(tmp.path)));

    Ltx25AvBlockConfig bad;
    bad.a_head_dim = 63;
    CHECK_THROWS(std::invalid_argument, "must be even", bad.validate(), 0);
    bad.a_head_dim = 0;
    CHECK_THROWS(std::invalid_argument, "must be positive", bad.validate(), 0);
}

static void test_scratch_plan() {
    // The 22B block at Stage B size. Buffers must be disjoint, 64-byte aligned and inside the planned allocation.
    const Ltx25AvBlockConfig c;
    const Ltx25AvLimits m{1216, 151, 1024, 1024, 256};
    Ltx25AvScratch s;
    const uint64_t elems = plan_ltx25_scratch(c, m, nullptr, s);
    CHECK(s.v_norm == nullptr);
    void* raw_mem = nullptr;
    CHECK(posix_memalign(&raw_mem, 64, static_cast<size_t>(elems) * sizeof(uint16_t)) == 0 && raw_mem != nullptr);
    std::unique_ptr<void, decltype(&std::free)> guard(raw_mem, &std::free);
    uint16_t* const base = static_cast<uint16_t*>(raw_mem);
    CHECK(plan_ltx25_scratch(c, m, base, s) == elems);
    const std::vector<std::pair<const uint16_t*, uint64_t>> parts = {
        {s.v_norm, 1216 * 4096}, {s.a_norm, 151 * 2048}, {s.context, 1024 * 4096}, {s.q, 1216 * 4096}, {s.k, 1216 * 4096},
        {s.v, 1216 * 4096},      {s.attn, 1216 * 4096},  {s.gate, 1216 * 32},      {s.ff, 256 * 16384}};
    const uint16_t* end = base;
    for (const auto& [p, n] : parts) {
        CHECK(p >= end && (reinterpret_cast<uintptr_t>(p) % 64 == 0));
        end = p + n;
    }
    CHECK(end <= base + static_cast<size_t>(elems));
    Ltx25AvLimits bad = m;
    bad.a_context_tokens = 0;
    CHECK_THROWS(std::invalid_argument, "audio needs a text context", plan_ltx25_scratch(c, bad, nullptr, s));
}

int main() {
    test_rounding();
    test_weight_layout();
    test_gemm();
    test_gemm_route();
    test_attention();
    test_rope();
    test_modulation();
    test_gelu();
    test_tensor_names();
    test_config();
    test_scratch_plan();
    test_loading();
    test_block_rope();
    test_block();
    test_ff_in_layout();
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
