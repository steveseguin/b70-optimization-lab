// tests/test_ltx25_model_cpu.cpp — host-only gates for ltx25_model.hpp and the ops Wave-55 added to xe2_video_ops.hpp.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include
//       -Iarcane/include/loaders -Iarcane/src/models arcane/tests/test_ltx25_model_cpu.cpp -o test_ltx25_model_cpu
//
// With a path as its argument it also checks the header of a real checkpoint; that reads no weights.
//
// The model is checked against ComfyUI itself (see "Golden values"). The GPU pipeline is not compiled by this test.
#include "ltx25_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>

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
// The published checkpoint outside its blocks: name, stored dtype and shape, copied from the file's header. The connectors
// have eight blocks each, all with the listed tensors.
// ---------------------------------------------------------------------------------------------------------------------
static const std::vector<std::string> kPublishedOther = {
    "adaln_single.emb.timestep_embedder.linear_1.bias BF16 4096",
    "adaln_single.emb.timestep_embedder.linear_1.weight BF16 4096x256",
    "adaln_single.emb.timestep_embedder.linear_2.bias BF16 4096",
    "adaln_single.emb.timestep_embedder.linear_2.weight BF16 4096x4096",
    "adaln_single.linear.bias BF16 36864",
    "adaln_single.linear.weight BF16 36864x4096",
    "audio_adaln_single.emb.timestep_embedder.linear_1.bias BF16 2048",
    "audio_adaln_single.emb.timestep_embedder.linear_1.weight BF16 2048x256",
    "audio_adaln_single.emb.timestep_embedder.linear_2.bias BF16 2048",
    "audio_adaln_single.emb.timestep_embedder.linear_2.weight BF16 2048x2048",
    "audio_adaln_single.linear.bias BF16 18432",
    "audio_adaln_single.linear.weight BF16 18432x2048",
    "audio_embeddings_connector.learnable_registers BF16 128x2048",
    "audio_patchify_proj.bias BF16 2048",
    "audio_patchify_proj.weight BF16 2048x128",
    "audio_proj_out.bias BF16 128",
    "audio_proj_out.weight BF16 128x2048",
    "audio_prompt_adaln_single.emb.timestep_embedder.linear_1.bias BF16 2048",
    "audio_prompt_adaln_single.emb.timestep_embedder.linear_1.weight BF16 2048x256",
    "audio_prompt_adaln_single.emb.timestep_embedder.linear_2.bias BF16 2048",
    "audio_prompt_adaln_single.emb.timestep_embedder.linear_2.weight BF16 2048x2048",
    "audio_prompt_adaln_single.linear.bias BF16 4096",
    "audio_prompt_adaln_single.linear.weight BF16 4096x2048",
    "audio_scale_shift_table F32 2x2048",
    "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1.bias BF16 4096",
    "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1.weight BF16 4096x256",
    "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2.bias BF16 4096",
    "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2.weight BF16 4096x4096",
    "av_ca_a2v_gate_adaln_single.linear.bias BF16 4096",
    "av_ca_a2v_gate_adaln_single.linear.weight BF16 4096x4096",
    "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1.bias BF16 2048",
    "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1.weight BF16 2048x256",
    "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2.bias BF16 2048",
    "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2.weight BF16 2048x2048",
    "av_ca_audio_scale_shift_adaln_single.linear.bias BF16 8192",
    "av_ca_audio_scale_shift_adaln_single.linear.weight BF16 8192x2048",
    "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1.bias BF16 2048",
    "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1.weight BF16 2048x256",
    "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2.bias BF16 2048",
    "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2.weight BF16 2048x2048",
    "av_ca_v2a_gate_adaln_single.linear.bias BF16 2048",
    "av_ca_v2a_gate_adaln_single.linear.weight BF16 2048x2048",
    "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1.bias BF16 4096",
    "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1.weight BF16 4096x256",
    "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2.bias BF16 4096",
    "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2.weight BF16 4096x4096",
    "av_ca_video_scale_shift_adaln_single.linear.bias BF16 16384",
    "av_ca_video_scale_shift_adaln_single.linear.weight BF16 16384x4096",
    "keyframes_abs_pos_embedding BF16 1x4096",
    "patchify_proj.bias BF16 4096",
    "patchify_proj.weight BF16 4096x128",
    "proj_out.bias BF16 128",
    "proj_out.weight BF16 128x4096",
    "prompt_adaln_single.emb.timestep_embedder.linear_1.bias BF16 4096",
    "prompt_adaln_single.emb.timestep_embedder.linear_1.weight BF16 4096x256",
    "prompt_adaln_single.emb.timestep_embedder.linear_2.bias BF16 4096",
    "prompt_adaln_single.emb.timestep_embedder.linear_2.weight BF16 4096x4096",
    "prompt_adaln_single.linear.bias BF16 8192",
    "prompt_adaln_single.linear.weight BF16 8192x4096",
    "scale_shift_table F32 2x4096",
    "video_embeddings_connector.learnable_registers BF16 128x4096",
};
static const std::vector<std::string> kPublishedVideoConnectorBlock = {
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
    "ff.net.0.proj.bias BF16 16384",
    "ff.net.0.proj.weight BF16 16384x4096",
    "ff.net.2.bias BF16 4096",
    "ff.net.2.weight BF16 4096x16384",
};
static const std::vector<std::string> kPublishedAudioConnectorBlock = {
    "attn1.k_norm.weight BF16 2048",
    "attn1.q_norm.weight BF16 2048",
    "attn1.to_gate_logits.bias BF16 32",
    "attn1.to_gate_logits.weight BF16 32x2048",
    "attn1.to_k.bias BF16 2048",
    "attn1.to_k.weight BF16 2048x2048",
    "attn1.to_out.0.bias BF16 2048",
    "attn1.to_out.0.weight BF16 2048x2048",
    "attn1.to_q.bias BF16 2048",
    "attn1.to_q.weight BF16 2048x2048",
    "attn1.to_v.bias BF16 2048",
    "attn1.to_v.weight BF16 2048x2048",
    "ff.net.0.proj.bias BF16 8192",
    "ff.net.0.proj.weight BF16 8192x2048",
    "ff.net.2.bias BF16 2048",
    "ff.net.2.weight BF16 2048x8192",
};
constexpr uint64_t kPublishedDataBytes = 42017512960;       // of all 4,349 tensors: the file size less its header

// ---------------------------------------------------------------------------------------------------------------------
// Golden values: ComfyUI's LTXAVModel at 19e1058f (preprocess_text_embeds, then forward), executed in BF16 on the CPU with
// torch 2.11 for the fixture built by Tiny below, with the transformer section of the published checkpoint's config apart
// from the sizes. The attention, RMSNorm, AdaLN and RoPE backends were the eager PyTorch forms. "One" uses sigma 0.725
// everywhere, "Rows" has one sigma per video frame and one per audio token. patchify_proj got a contiguous copy of its input:
// ComfyUI passes a transposed view, for which PyTorch's CPU backend rounds the product and the sum with the bias separately.
// ---------------------------------------------------------------------------------------------------------------------
// timestep 725, 256 wide; every 5th value
const std::vector<uint16_t> kGoldenTimeEmbedding = {
    0xBF42, 0xBF7E, 0x3EBD, 0x3E78, 0xBF26, 0x3F54, 0xBEE8, 0xBE99, 0xBF7F, 0xBF7C, 0x3F09, 0x3E8F, 0xBF78, 0x3F65,
    0xBB8F, 0xBF7D, 0xBF29, 0xBCEE, 0x3EE1, 0x3F36, 0x3F5B, 0x3F6E, 0x3F77, 0x3F7C, 0x3F7E, 0x3F7F, 0xBEF3, 0xBF7E,
    0xBF57, 0xBE8E, 0xBF71, 0xBE60, 0xBE77, 0x3EA5, 0xBF2E, 0xBEF4, 0xBF7F, 0xBF0A, 0x3F5E, 0xBEDA, 0xBF4E, 0x3E96,
    0x3F6A, 0x3F7C, 0x3F53, 0x3F20, 0x3EE8, 0x3EA5, 0x3E69, 0x3E23, 0x3DE4, 0x3D9F,
};
// token 0, 4, 5, 132, 133, 1023; every 5th channel
const std::vector<uint16_t> kGoldenContextVideo = {
    0xBD5E, 0xBFE7, 0xBF54, 0x3FA4, 0xBE1F, 0xBE5E, 0x3FBE, 0xBF56, 0xBF83, 0xBF89, 0x3FB0, 0x3F67, 0x3FE7, 0xBEE6,
    0xBF87, 0xBDC7, 0x3E8A, 0x3EE4, 0x3FD6, 0x4026, 0xBFD3, 0x3E12, 0xBF79, 0xBE84, 0x3F84, 0x3FE7, 0xBFCC, 0xBF04,
    0x3EF6, 0x3F80, 0x3E20, 0x3F9B, 0x4023, 0xC017, 0x3E49, 0x3EBC, 0xBDA0, 0x3FD3, 0xBF30, 0x3CA6, 0xBF78, 0xBF9D,
    0x401D, 0x3DEE, 0x3F17, 0x4026, 0xBEB8, 0x3EAC, 0xBF9A, 0x3F03, 0x3FA3, 0x3DFD, 0xBFD0, 0xBF0D, 0x3EEB, 0x3F86,
    0x3DFB, 0x3F99, 0x4025, 0xC018, 0x3E5C, 0x3EA8, 0xBD78, 0x3FCF, 0xBF2B, 0xBF4E, 0x3F9C, 0xBCE1, 0x3DD6, 0x3F04,
    0x4016, 0x4025, 0xBEF0, 0x3CF4, 0x3D99, 0x3F78, 0x3F9D, 0x3EF4,
};
// the same tokens; every 3rd channel
const std::vector<uint16_t> kGoldenContextAudio = {
    0x3FA1, 0x3FA0, 0x0000, 0x3F1C, 0xBF84, 0xBFB2, 0xBFFB, 0x3DE0, 0xBF5F, 0xBEBB, 0xBE44, 0xBEB9, 0x3E8E, 0x3F46,
    0x3F82, 0xBDE8, 0x3E25, 0xBFBD, 0xBF3F, 0xBF6D, 0xBFB1, 0xBB6F, 0x3E17, 0x3F15, 0xBDEC, 0x3E9E, 0xBF81, 0x3F53,
    0xBF80, 0x3F96, 0x3F66, 0x3FE5, 0xBF2C, 0xBE37, 0x3F6F, 0x3F9A, 0x3F69, 0xBF1A, 0x3FAC, 0xC010, 0xBD0B, 0xBDB7,
    0x3EBC, 0x3ED6, 0x3E2B, 0x3F14, 0xBE08, 0x3EA8, 0xBF82, 0x3F5A, 0xBF83, 0x3F91, 0x3F6D, 0x3FE1, 0xBF2D, 0xBF9C,
    0x3F6E, 0x3FB4, 0x3F44, 0xBE90, 0x3F5B, 0xBF61, 0x3FA8, 0xBE85, 0x3F25, 0xBE6F,
};
// every 11th value of [128][3][2][2]
const std::vector<uint16_t> kGoldenVideoOne = {
    0x3FCE, 0x3F7A, 0xBFC4, 0x4003, 0xBF9D, 0xBE93, 0xBF16, 0xBF91, 0xBF08, 0x3E1C, 0x3F33, 0xBFB3, 0xBF8F, 0x3F86,
    0xBD64, 0x3F39, 0xBD95, 0xBF90, 0xBCC6, 0xBF8C, 0xBFF5, 0x4026, 0xBF0E, 0x400D, 0xBEEE, 0xBF88, 0x3E00, 0x3FF4,
    0xBF9D, 0xBFD1, 0xBE17, 0xBE0E, 0x3F7C, 0xBF7C, 0xBF91, 0xC01F, 0xBFD8, 0xBFC8, 0xBF90, 0x3FA9, 0x3E0F, 0x3F3E,
    0xC01A, 0xBFBB, 0xBFCC, 0xBF42, 0x4002, 0xC00A, 0xBF82, 0xBF9B, 0x3F1D, 0x3FCF, 0xBF8F, 0x3F33, 0xBF47, 0x3EBB,
    0xBE77, 0x3D7C, 0xBE83, 0x3F4F, 0x3F60, 0x3F3C, 0x3F68, 0xBF45, 0xBF6F, 0xBFF4, 0x3F99, 0xBE8E, 0xBF05, 0xBE06,
    0xBF2D, 0xBEE8, 0x3EB5, 0x3F29, 0x3F97, 0xBF2E, 0x3F5F, 0x3F09, 0x3FAF, 0xBEEB, 0xBEBE, 0xBFB4, 0x3F4E, 0xBD3E,
    0x3F40, 0x3EF6, 0x4004, 0xBB4A, 0x4028, 0x3FCA, 0xBF31, 0x3E89, 0x3C9D, 0x3FB3, 0x3E88, 0xBEF1, 0x3E99, 0xBF1D,
    0x3F6C, 0xBFBA, 0x401E, 0xBF27, 0x3F3A, 0xBF02, 0xBFF2, 0x3DF8, 0xBF5A, 0xBF29, 0xBF5D, 0xBFFF, 0xC008, 0x3F1A,
    0xBFFF, 0x3F7C, 0xBE0C, 0xBF45, 0xBEBA, 0x4007, 0xBF35, 0x3F18, 0x3F2F, 0xBF06, 0x3F9E, 0xBF44, 0x3FCF, 0x3E86,
    0x3F60, 0x4006, 0xBF20, 0xBEFA, 0xBF50, 0x3E76, 0xBFBA, 0xBF32, 0xBE10, 0xBEA8, 0xBE4A, 0x3FBA, 0x3F55, 0xBF11,
};
// every 7th value of [8][7][16]
const std::vector<uint16_t> kGoldenAudioOne = {
    0x3EEA, 0x3E27, 0x3FB8, 0x3E73, 0x3FE4, 0xBFC9, 0x3F4C, 0xBD05, 0x401F, 0xBED2, 0x3F85, 0xBFB8, 0x3D85, 0xBE99,
    0x3FBA, 0xBF66, 0xC005, 0xC02C, 0x4015, 0x3FAD, 0x3F2E, 0x3F9B, 0xBFCE, 0x3D03, 0x3F1D, 0xBE98, 0x400F, 0xBF72,
    0xBF43, 0x3FAF, 0xBED2, 0xBF54, 0xBFF4, 0xBF24, 0x4026, 0xBF5A, 0xC00A, 0x401D, 0x4005, 0x3F3F, 0xBF6F, 0x3EA2,
    0xBF8E, 0xBF0B, 0xBE12, 0x4034, 0xBE0C, 0xBE63, 0xBFAC, 0xBFB5, 0xBEB3, 0xBEA5, 0x3EA1, 0x4012, 0xBFE5, 0xC047,
    0x3F9E, 0xBFAD, 0xBF1B, 0xBF82, 0xBF87, 0x3FB3, 0xC021, 0x3FE6, 0x3F84, 0xBF87, 0x3F22, 0x4015, 0x3D8B, 0xBF19,
    0xBF83, 0x3FB0, 0x3DC6, 0xBF5A, 0x3CF1, 0x3F84, 0x3FAA, 0x3FAE, 0xBFD6, 0xBFB5, 0x4015, 0x3F31, 0x3FD5, 0x3FB9,
    0x3EEC, 0x3E81, 0x3F70, 0x3FC9, 0x3F62, 0xBF0E, 0x3E40, 0xC025, 0xBE50, 0x3FE5, 0xC010, 0xBE03, 0x3F4A, 0xBFA9,
    0x3F47, 0xC039, 0x4001, 0xBFCE, 0xBE94, 0x4046, 0x3FBB, 0x3F97, 0x3EC6, 0xBE7E, 0xBF0A, 0xBF7B, 0x3F14, 0xBF5B,
    0xC072, 0x3F42, 0x3FFE, 0x3EC3, 0xBF86, 0xBF6B, 0xBD61, 0xC02C, 0xC038, 0xBF69, 0x3F87, 0x3EB2, 0xBE5F, 0x3F7B,
    0xBEB2, 0x3D5F,
};
// every 11th value of [128][3][2][2]
const std::vector<uint16_t> kGoldenVideoRows = {
    0x3F69, 0x3D1F, 0xBF8A, 0x3F91, 0xBF9C, 0xBF7C, 0xBF1E, 0xBF90, 0xBE53, 0x3E57, 0x3FFF, 0xBE99, 0xBFFB, 0x3F61,
    0x3E71, 0x3FAB, 0x3D9C, 0xBF59, 0x3E2B, 0xBEB5, 0xBFDC, 0x4011, 0xBE28, 0x3FD4, 0xBF20, 0xBF54, 0xBCD4, 0x3F1B,
    0xC039, 0xC00D, 0x3ED6, 0xBE5C, 0x3F7D, 0xBFB4, 0xBF9A, 0xBFE9, 0xBF0A, 0xBDED, 0xBF5C, 0x3FD4, 0x3EB9, 0x3F83,
    0xC037, 0xBFB9, 0xBFE8, 0xBE90, 0x3F40, 0xC05B, 0xBF62, 0xBFA7, 0x3FCB, 0x3EFF, 0xBFC9, 0x3F38, 0xBF5E, 0x3F0F,
    0xBF10, 0xBF47, 0x3E8C, 0x3F98, 0x3F70, 0x3E83, 0x3F88, 0xBD4F, 0xBF1C, 0xBFBF, 0x3FCE, 0xBE41, 0xBEC3, 0x3E88,
    0xBEF8, 0xBF06, 0xBE1D, 0x3D9D, 0x4003, 0xBE00, 0x3EC7, 0x3F8C, 0x3F90, 0xBE19, 0xBD5D, 0xBFEE, 0x3F32, 0xBD48,
    0x3DE6, 0xBF50, 0x4021, 0xBFA1, 0x4031, 0x3F99, 0xBF88, 0xBE9A, 0x3D84, 0x3DA3, 0x3EF9, 0xBE54, 0xBF53, 0xBCB9,
    0x400D, 0xBFEC, 0x3EC9, 0xBF2C, 0x3F34, 0xBF3D, 0xBFCC, 0x3F18, 0xBE97, 0xBFFD, 0xBF40, 0xBFA6, 0xBF8C, 0x3F7E,
    0xC017, 0x3F94, 0xBF73, 0xBF83, 0xBF10, 0x3FB7, 0xBF81, 0x3F0A, 0x3F9B, 0xBF79, 0x3F87, 0xBD28, 0x3FC3, 0x3E27,
    0x3FC2, 0x4016, 0xBECB, 0x3F8A, 0xBF5B, 0x3FC1, 0xBF62, 0x3E8D, 0x3F20, 0xC00C, 0xBDD3, 0x3FF5, 0x3F66, 0xBF28,
};
// every 7th value of [8][7][16]
const std::vector<uint16_t> kGoldenAudioRows = {
    0xBD60, 0x3EF8, 0x3F8E, 0x3F87, 0xBE37, 0xBEC5, 0xBC1D, 0x3F9B, 0xBE99, 0xBDDF, 0xB986, 0xBFA9, 0x3F11, 0x3FBA,
    0x3FD4, 0xBF4F, 0xBEFA, 0xBFDB, 0x3FC2, 0x3FAC, 0x4011, 0x3F41, 0xBF82, 0xBF89, 0x3F35, 0xBEB9, 0x3F9C, 0x3F29,
    0xBD5E, 0x3F4E, 0xBE7C, 0xBF31, 0xBF4F, 0x3F0D, 0x3FF5, 0xBFA8, 0xBDE6, 0x3F78, 0x3FED, 0xBF96, 0xBF11, 0xBF68,
    0xBF97, 0xBF49, 0x3E96, 0xBC46, 0xBF26, 0xBEEE, 0xBEAC, 0xBC94, 0xBFD6, 0x3EC7, 0xC055, 0x4012, 0x3DE1, 0xC060,
    0x3EED, 0xBFE8, 0x3F5F, 0x3ED0, 0xBFED, 0x3FBE, 0xBE93, 0x3F87, 0x3DFC, 0xBE75, 0x3F20, 0x3FE2, 0x3EF3, 0xBFA1,
    0xBF71, 0x3F06, 0x3E05, 0xBF3F, 0xBE73, 0x3ED9, 0x3E66, 0x3E2A, 0xBF58, 0xBDB8, 0x3EB1, 0xBFE6, 0x3E14, 0x3F8C,
    0x3EED, 0xBF7D, 0xBFCE, 0x3FDD, 0x3FBF, 0x3F94, 0xBFBA, 0xC013, 0x3F97, 0x4016, 0xC005, 0x3DAA, 0x3F1C, 0xBE91,
    0x3F1D, 0xBF92, 0x3E6C, 0xC02F, 0x3F6F, 0x3FDE, 0x3FDE, 0xBF36, 0x3E2B, 0x3E31, 0xBFDC, 0xC00E, 0x3E0C, 0x3D6F,
    0xBF92, 0x400E, 0x3FC4, 0xBFAE, 0x3E76, 0xBD10, 0xBF75, 0xBF91, 0xBFE5, 0xBF3B, 0x4004, 0xBFCA, 0xBEAF, 0xBD43,
    0xBF98, 0xBEBC,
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
static std::vector<float> rnd_f32(uint64_t seed, size_t n, double amp) {
    std::vector<float> out;
    for (const uint16_t v : rnd(seed, n, amp)) out.push_back(bf16_to_f32(v));
    return out;
}
static double val(uint16_t v) { return bf16_to_f32(v); }
static double val(float v) { return v; }
static double val(double v) { return v; }

// Not finite counts as infinitely wrong.
template <class A, class B>
static bool near(const std::vector<A>& got, const std::vector<B>& want, double rel_l2, double max) {
    double err = 0.0, ref = 0.0, worst = got.size() == want.size() && !got.empty() ? 0.0 : INFINITY;
    for (size_t i = 0; i < got.size() && std::isfinite(worst); ++i) {
        const double g = val(got[i]), w = val(want[i]);
        if (!std::isfinite(g) || !std::isfinite(w)) worst = INFINITY;
        err += (g - w) * (g - w);
        ref += w * w;
        worst = std::max(worst, std::abs(g - w));
    }
    const double rel = std::sqrt(err / std::max(ref, 1e-300));
    if (rel <= rel_l2 && worst <= max) return true;
    std::fprintf(stderr, "  relL2 %.3g (limit %.3g), max %.3g (limit %.3g)\n", rel, rel_l2, worst, max);
    return false;
}
template <class T>
static std::vector<T> every(const std::vector<T>& v, size_t step) {
    std::vector<T> out;
    for (size_t i = 0; i < v.size(); i += step) out.push_back(v[i]);
    return out;
}

struct TempFile {
    std::string path;
    // Sparse up to `size` bytes when that is larger than the content.
    explicit TempFile(const std::string& content, uint64_t size = 0) {
        std::string name = (std::filesystem::temp_directory_path() / "ltx25_model_XXXXXX").string();
        const int fd = ::mkstemp(name.data());
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        ::close(fd);
        path = name;
        std::ofstream out(path, std::ios::binary);
        out << content;
        out.close();
        std::error_code failed;
        if (out && size > content.size()) std::filesystem::resize_file(path, size, failed);
        if (!out || failed) {
            std::remove(path.c_str());
            throw std::runtime_error("cannot write " + path);
        }
    }
    ~TempFile() { std::remove(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

// A checkpoint under construction. Tensors may have no data: the file is then sparse.
struct Writer {
    std::string entries, data;
    uint64_t size = 0;
    void metadata(const std::string& value) {
        std::string escaped;
        for (const char c : value) escaped += c == '"' ? "\\\"" : std::string(1, c);
        entries += "\"__metadata__\":{\"config\":\"" + escaped + "\"},";
    }
    void add(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape, uint64_t bytes) {
        std::string dims;
        for (const int64_t d : shape) dims += (dims.empty() ? "" : ",") + std::to_string(d);
        entries += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + dims + "],\"data_offsets\":[" + std::to_string(size) +
                   "," + std::to_string(size + bytes) + "]},";
        size += bytes;
    }
    std::unique_ptr<TempFile> finish() const {
        const std::string header = "{" + entries.substr(0, entries.empty() ? 0 : entries.size() - 1) + "}";
        std::string out;
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(uint64_t{header.size()} >> (8 * i)));
        return std::make_unique<TempFile>(out + header + data, 8 + header.size() + size);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Video ops
// ---------------------------------------------------------------------------------------------------------------------
static void test_silu() {
    std::vector<float> x;
    std::vector<double> want;
    for (int i = -40; i < 40; ++i) {
        x.push_back(0.3125f * static_cast<float>(i));
        want.push_back(x.back() / (1.0 + std::exp(-double{x.back()})));
    }
    std::vector<float> f(80), in_place = x;
    vid::cpu_silu(x.data(), f.data(), 4, 20);
    CHECK(near(f, want, 1e-6, 1e-5));
    vid::cpu_silu(in_place.data(), in_place.data(), 1, 80);
    CHECK(in_place == f);
    Bits h, rounded;
    for (size_t i = 0; i < x.size(); ++i) {
        h.push_back(f32_to_bf16(x[i]));         // exact
        rounded.push_back(f32_to_bf16(f[i]));
    }
    vid::cpu_silu(h.data(), h.data(), 8, 10);
    CHECK(h == rounded);
    std::vector<float> far = {-1e30f, 1e30f, 0.0f, -100.0f};
    vid::cpu_silu(far.data(), far.data(), 1, 4);
    CHECK(far[0] == 0.0f && far[1] == 1e30f && far[2] == 0.0f && std::abs(far[3]) < 1e-40f);

    const uint16_t* none = nullptr;
    CHECK_THROWS(std::invalid_argument, "null SiLU buffer", vid::cpu_silu(none, h.data(), 1, 8), 0);
    CHECK_THROWS(std::invalid_argument, "null SiLU buffer", vid::cpu_silu(h.data(), static_cast<uint16_t*>(nullptr), 1, 8), 0);
    CHECK_THROWS(std::invalid_argument, "partially overlap", vid::cpu_silu(h.data(), h.data() + 1, 1, 8), 0);
    CHECK_THROWS(std::invalid_argument, "partially overlap", vid::cpu_silu(h.data() + 7, h.data(), 1, 8), 0);
    vid::cpu_silu(h.data(), h.data() + 8, 1, 8);        // adjacent
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", vid::cpu_silu(h.data(), h.data(), 0, 8), 0);
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", vid::cpu_silu(h.data(), h.data(), 1, std::numeric_limits<int>::max()), 0);
}

static void test_layer_norm() {
    constexpr size_t T = 5, D = 96;
    const Bits x = rnd(1, T * D, 3.0, 2.0);     // a mean far from zero, which an RMS norm would keep
    std::vector<float> f;
    std::vector<double> want;
    for (size_t t = 0; t < T; ++t) {
        double mean = 0.0, var = 0.0;
        for (size_t d = 0; d < D; ++d) mean += val(x[t * D + d]) / D;
        for (size_t d = 0; d < D; ++d) var += (val(x[t * D + d]) - mean) * (val(x[t * D + d]) - mean) / D;
        for (size_t d = 0; d < D; ++d) {
            f.push_back(bf16_to_f32(x[t * D + d]));
            want.push_back((val(x[t * D + d]) - mean) / std::sqrt(var + 1e-6));
        }
    }
    std::vector<float> out(T * D);
    vid::cpu_layer_norm(f.data(), out.data(), T, D, 1e-6f);
    CHECK(near(out, want, 1e-6, 1e-5));
    vid::cpu_layer_norm(f.data(), f.data(), T, D, 1e-6f);
    CHECK(f == out);
    Bits h = x;
    vid::cpu_layer_norm(h.data(), h.data(), T, D, 1e-6f);
    CHECK(near(h, want, 3e-3, 8e-3));
    Bits flat(D, f32_to_bf16(3.0f));
    vid::cpu_layer_norm(flat.data(), flat.data(), 1, D, 1e-6f);
    CHECK(std::all_of(flat.begin(), flat.end(), [](uint16_t v) { return std::abs(val(v)) < 1e-2; }));
    CHECK_THROWS(std::invalid_argument, "null LayerNorm buffer", vid::cpu_layer_norm<uint16_t>(nullptr, h.data(), 1, 8, 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "null LayerNorm buffer", vid::cpu_layer_norm<uint16_t>(h.data(), nullptr, 1, 8, 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "partially overlap", vid::cpu_layer_norm(h.data(), h.data() + 8, 1, 16, 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "partially overlap", vid::cpu_layer_norm(h.data() + 8, h.data(), 1, 16, 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", vid::cpu_layer_norm(h.data(), h.data(), 0, 8, 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", vid::cpu_layer_norm(h.data(), h.data(), 1, 0, 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", vid::cpu_layer_norm(h.data(), h.data(), 1, std::numeric_limits<int>::max(), 1e-6f), 0);
    CHECK_THROWS(std::invalid_argument, "positive", vid::cpu_layer_norm(h.data(), h.data(), 1, 8, 0.0f), 0);
    CHECK_THROWS(std::invalid_argument, "positive", vid::cpu_layer_norm(h.data(), h.data(), 1, 8, -1.0f), 0);
}

// Walks the thread grid in hardware order: last dimension fastest, one work-group after another.
static void test_gemm_grid() {
    for (const int M : {1, 31, 32, 33, 151, 304, 320, 600, 608, 1024, 1216, 5000})
        for (const int N : {32, 64, 96, 1120, 2048, 4096, 4128, 16384, 36864}) {
            const size_t rows = static_cast<size_t>((M + 31) / 32), cols = static_cast<size_t>(N / 32);
            const vid::GemmGrid g = vid::gemm_grid(rows, cols);
            CHECK(g.col_outer == (cols > 128));
            bool ok = g.local[0] * g.local[1] <= 64;
            for (int d = 0; d < 2; ++d) ok &= g.local[static_cast<size_t>(d)] > 0 && g.global[static_cast<size_t>(d)] % g.local[static_cast<size_t>(d)] == 0;
            std::vector<int> seen(rows * cols);
            size_t band = 0;
            bool in_order = true;
            if (g.col_outer) {
                ok &= g.global[0] >= cols && g.global[1] >= rows;
                ok &= (g.global[0] - cols) * 8 <= cols && (g.global[1] - rows) * 8 <= rows;
                for (size_t gn = 0; gn < g.global[0] / g.local[0]; ++gn)
                    for (size_t gm = 0; gm < g.global[1] / g.local[1]; ++gm)
                        for (size_t l = 0; l < g.local[0] * g.local[1]; ++l) {
                            const size_t n = gn * g.local[0] + l / g.local[1], m = gm * g.local[1] + l % g.local[1];
                            if (m * 32 >= static_cast<size_t>(M) || n * 32 >= static_cast<size_t>(N)) continue;
                            in_order &= n / g.local[0] >= band;
                            band = n / g.local[0];
                            ++seen[m * cols + n];
                        }
            } else {
                ok &= (g.global == std::array<size_t, 2>{rows, cols});
                for (size_t gm = 0; gm < g.global[0] / g.local[0]; ++gm)
                    for (size_t gn = 0; gn < g.global[1] / g.local[1]; ++gn)
                        for (size_t l = 0; l < g.local[0] * g.local[1]; ++l) {
                            const size_t m = gm * g.local[0] + l / g.local[1], n = gn * g.local[1] + l % g.local[1];
                            in_order &= m / g.local[0] >= band;
                            band = m / g.local[0];
                            ++seen[m * cols + n];
                        }
            }
            CHECK(ok);
            CHECK(in_order && std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
        }
    const vid::GemmGrid b = vid::gemm_grid(38, 512);        // M = 1216, N = 16384
    CHECK(b.col_outer && (b.global == std::array<size_t, 2>{512, 40}) && (b.local == std::array<size_t, 2>{8, 8}));
    CHECK(vid::gemm_grid(10, 512).local[1] == 2 && vid::gemm_grid(1, 1).global[0] == 1);
    const vid::GemmGrid s = vid::gemm_grid(10, 128);        // N = 4096 stays row-outer
    CHECK(!s.col_outer && (s.global == std::array<size_t, 2>{10, 128}) && (s.local == std::array<size_t, 2>{2, 8}));
}

// ---------------------------------------------------------------------------------------------------------------------
// Schema: the real names and shapes on a sparse file
// ---------------------------------------------------------------------------------------------------------------------
struct Edits {
    std::string drop = {}, extra = {}, reshape = {}, retype = {};       // names below the prefix
};

// 4,032 block tensors come from the block schema that test_ltx25_dit_cpu.cpp checks against the published header.
static std::unique_ptr<TempFile> published_checkpoint(const Edits& e = {}, const std::string& config = {}) {
    std::vector<std::string> lines = kPublishedOther;
    for (int b = 0; b < 8; ++b) {
        for (const std::string& t : kPublishedVideoConnectorBlock) lines.push_back("video_embeddings_connector.transformer_1d_blocks." + std::to_string(b) + "." + t);
        for (const std::string& t : kPublishedAudioConnectorBlock) lines.push_back("audio_embeddings_connector.transformer_1d_blocks." + std::to_string(b) + "." + t);
    }
    const Ltx25AvBlockConfig block;
    Ltx25AvBlockWeights unused;
    const std::vector<Ltx25BlockTensor> tensors = ltx25_av_block_tensors(block, unused);
    for (int b = 0; b < 48; ++b)
        for (const Ltx25BlockTensor& t : tensors) {
            std::string shape;
            for (const int64_t d : t.shape()) shape += (shape.empty() ? "" : "x") + std::to_string(d);
            lines.push_back("transformer_blocks." + std::to_string(b) + "." + t.name + (t.kind == Ltx25TensorKind::Table ? " F32 " : " BF16 ") + shape);
        }
    if (!e.extra.empty()) lines.push_back(e.extra + " BF16 4");
    Writer w;
    if (!config.empty()) w.metadata(config);
    for (const std::string& line : lines) {
        const size_t a = line.find(' '), b = line.rfind(' ');
        const std::string name = line.substr(0, a);
        std::string dtype = line.substr(a + 1, b - a - 1);
        if (name == e.drop) continue;
        std::vector<int64_t> shape;
        for (size_t at = b + 1; at < line.size();) {
            const size_t end = std::min(line.find('x', at), line.size());
            shape.push_back(std::stoll(line.substr(at, end - at)));
            at = end + 1;
        }
        if (name == e.reshape) std::swap(shape.front(), shape.back());
        if (name == e.retype) dtype = dtype == "F32" ? "BF16" : "F32";
        uint64_t bytes = dtype == "F32" ? 4 : 2;
        for (const int64_t d : shape) bytes *= static_cast<uint64_t>(d);
        w.add("model.diffusion_model." + name, dtype, shape, bytes);
    }
    return w.finish();
}

static const std::string kPublishedConfig =
    R"({"transformer":{"attention_head_dim":128,"cross_attention_dim":4096,"in_channels":128,"num_attention_heads":32,)"
    R"("num_layers":48,"out_channels":128,"positional_embedding_theta":10000.0,"positional_embedding_max_pos":[20,2048,2048],)"
    R"("timestep_scale_multiplier":1000,"av_ca_timestep_scale_multiplier":1000.0,"causal_temporal_positioning":true,)"
    R"("audio_num_attention_heads":32,"audio_attention_head_dim":64,"ff_bias":false,"audio_out_channels":128,)"
    R"("audio_cross_attention_dim":2048,"audio_positional_embedding_max_pos":[20],"connector_attention_head_dim":128,)"
    R"("connector_num_attention_heads":32,"connector_num_layers":8,"connector_positional_embedding_max_pos":[4096],)"
    R"("connector_num_learnable_registers":128,"connector_norm_output":true,"use_middle_indices_grid":true,)"
    R"("apply_gated_attention":true,"connector_apply_gated_attention":true,"caption_projection_first_linear":false,)"
    R"("caption_proj_before_connector":true,"audio_connector_attention_head_dim":64,"audio_connector_num_attention_heads":32,)"
    R"("cross_attention_adaln":true,"rope_type":"split","frequencies_precision":"float64","use_keyframes_abs_pos_embedding":true}})";

static bool is_published_config(const Ltx25ModelConfig& c) {
    const Ltx25ModelConfig d;
    return c.block.n_blocks == 48 && c.block.v_dim() == 4096 && c.block.a_dim() == 2048 && !c.block.ff_bias && c.block.audio_ff_bias &&
           c.block.causal_first_frame && c.block.middle_positions && c.block.rope_grid == vid::RopeGridPrecision::Fp64 &&
           c.block.video_max_pos == d.block.video_max_pos && c.block.audio_max_pos == d.block.audio_max_pos &&
           c.video_channels == 128 && c.audio_dim() == 128 && c.time_scale == 1000.0f && c.cross_gate_time_scale == 1000.0f &&
           c.connector_layers == 8 && c.registers == 128;
}

static bool is_published_report(const Ltx25SchemaReport& r) {
    return r.prefix == "model.diffusion_model." && r.non_block_tensors == 317 && r.block_tensors == 4032 && r.bytes == kPublishedDataBytes;
}

static void test_schema() {
    const Ltx25ModelConfig c;
    const auto file = published_checkpoint({}, kPublishedConfig);
    const SingleSafetensorsFile f(file->path);
    CHECK(f.tensors().size() == 4349);
    CHECK(is_published_report(check_ltx25_schema(f, c)));
    CHECK(is_published_config(ltx25_model_config_from_metadata(f)) && is_published_config(c));

    const Ltx25Schema schema = ltx25_model_schema(c);
    const auto count = [&](const std::string& part) {
        return std::count_if(schema.non_block.begin(), schema.non_block.end(), [&](const auto& e) { return e.name.find(part) != std::string::npos; });
    };
    CHECK(count("_embeddings_connector.") == 258 && count("adaln_single.") == 48);
    // Resident size: 4 bytes less per table element, vectors padded to 64 bytes. The placement planner assumes the same.
    CHECK(ltx25_non_block_elems(c, vid::WeightLayout::Vnni16) == ltx25_non_block_elems(c, vid::WeightLayout::RowMajor));
    CHECK(2 * ltx25_non_block_elems(c, vid::WeightLayout::Vnni16) == Ltx25DitConfig{}.non_block_bytes);

    const auto with = [&](const Edits& e) {
        const auto t = published_checkpoint(e);
        return check_ltx25_schema(SingleSafetensorsFile(t->path), c).bytes;
    };
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  missing tensor model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.ff.net.2.bias",
                 with({.drop = "audio_embeddings_connector.transformer_1d_blocks.7.ff.net.2.bias"}));
    CHECK_THROWS(std::runtime_error, "missing tensor model.diffusion_model.transformer_blocks.47.attn1.to_q.weight",
                 with({.drop = "transformer_blocks.47.attn1.to_q.weight"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  unexpected tensor model.diffusion_model.transformer_blocks.48.attn1.to_q.bias",
                 with({.extra = "transformer_blocks.48.attn1.to_q.bias"}));
    CHECK_THROWS(std::runtime_error, "patchify_proj.weight has shape [128, 4096], expected [4096, 128]", with({.reshape = "patchify_proj.weight"}));
    CHECK_THROWS(std::runtime_error, "keyframes_abs_pos_embedding has dtype F32, expected BF16", with({.retype = "keyframes_abs_pos_embedding"}));
    CHECK_THROWS(std::runtime_error, "audio_scale_shift_table has dtype BF16, expected F32", with({.retype = "audio_scale_shift_table"}));
    Ltx25ModelConfig shallow;
    shallow.block.n_blocks = 47;
    CHECK_THROWS(std::runtime_error, "84 problem(s)", check_ltx25_schema(f, shallow));
}

static void test_config() {
    const auto parse = [](std::string from, const std::string& to) {
        std::string config = kPublishedConfig;
        const size_t at = config.find(from);
        if (at == std::string::npos) throw std::logic_error("bad test edit " + from);
        config.replace(at, from.size(), to);
        Writer w;
        w.metadata(config);
        w.add("x", "BF16", {1}, 2);
        const auto t = w.finish();
        return ltx25_model_config_from_metadata(SingleSafetensorsFile(t->path));
    };
    CHECK(is_published_config(parse("48", "48")));
    CHECK(parse(R"("connector_num_layers":8)", R"("connector_num_layers":3)").connector_layers == 3);
    CHECK_THROWS(std::runtime_error, "out_channels must be 128", parse(R"("out_channels":128)", R"("out_channels":64)"));
    CHECK_THROWS(std::runtime_error, "connector_norm_output must be true", parse(R"("connector_norm_output":true)", R"("connector_norm_output":false)"));
    CHECK_THROWS(std::runtime_error, "use_keyframes_abs_pos_embedding is missing", parse(R"(,"use_keyframes_abs_pos_embedding":true)", ""));
    CHECK_THROWS(std::runtime_error, "must be [4096]", parse("[4096]", "[1024]"));
    CHECK_THROWS(std::runtime_error, "connector_attention_head_dim must be 128", parse(R"("connector_attention_head_dim":128)", R"("connector_attention_head_dim":64)"));
    Ltx25ModelConfig bad;
    bad.time_dim = 255;
    CHECK_THROWS(std::invalid_argument, "time_dim must be even", bad.validate(), 0);
    bad.time_dim = 256, bad.registers = 0;
    CHECK_THROWS(std::invalid_argument, "sizes must be in", bad.validate(), 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// Latents, timesteps, sampler, placement
// ---------------------------------------------------------------------------------------------------------------------
static void test_patchify() {
    // Value = its own index, exact in BF16 below 256.
    std::vector<float> video(3 * 2 * 2 * 4), audio(2 * 5 * 3);
    std::iota(video.begin(), video.end(), 0.0f);
    std::iota(audio.begin(), audio.end(), 0.0f);
    Bits v(video.size()), a(audio.size());
    ltx25_patchify_video(video, 3, v.data());           // [3][2][2][4]
    ltx25_patchify_audio(audio, 2, 3, a.data());        // [2][5][3]
    CHECK(bf16_to_f32(v[(1 * 8 + 1 * 4 + 2) * 3 + 2]) == video[2 * 16 + 1 * 8 + 1 * 4 + 2]);
    CHECK(bf16_to_f32(a[4 * 6 + 1 * 3 + 2]) == audio[1 * 15 + 4 * 3 + 2]);
    std::vector<float> v2(video.size()), a2(audio.size());
    ltx25_unpatchify_video(v.data(), 3, v2);
    ltx25_unpatchify_audio(a.data(), 2, 3, a2);
    CHECK(v2 == video && a2 == audio);
}

static void test_timesteps() {
    Bits e(256);
    ltx25_timestep_embedding(725.0f, 256, e.data());
    CHECK(near(every(e, 5), kGoldenTimeEmbedding, 1e-3, 4e-3));
    std::vector<double> want(256);
    for (size_t i = 0; i < 128; ++i) {
        const double angle = 725.0 * std::pow(10000.0, -static_cast<double>(i) / 128.0);
        want[i] = std::cos(angle), want[128 + i] = std::sin(angle);     // cosine first
    }
    CHECK(near(e, want, 3e-3, 4e-3));
    ltx25_timestep_embedding(0.0f, 256, e.data());
    CHECK(e[0] == 0x3F80 && e[127] == 0x3F80 && e[128] == 0 && e[255] == 0);

    // Rows: video, audio, the two prompts, then the gates, each driven by the other stream.
    Ltx25ModelConfig c;
    c.cross_gate_time_scale = 500.0f;
    const std::vector<float> vs = {0.0f, 0.5f, 0.25f}, as = {0.875f, 0.125f};
    const std::vector<float> t = {0.0f, 500.0f, 250.0f, 875.0f, 125.0f, 500.0f, 875.0f, 437.5f, 250.0f};
    Bits got(t.size() * 256), expected(t.size() * 256);
    ltx25_time_inputs(c, {vs, as}, got.data());
    for (size_t i = 0; i < t.size(); ++i) ltx25_timestep_embedding(t[i], 256, expected.data() + i * 256);
    CHECK(got == expected);

    const Ltx25ClipShape clip{3, 1, 2, 2};
    check_ltx25_sigmas({vs, as}, clip);
    CHECK_THROWS(std::invalid_argument, "one per video latent frame", check_ltx25_sigmas({as, as}, clip), 0);
    const std::vector<float> high = {1.5f};
    CHECK_THROWS(std::invalid_argument, "sigmas must be in [0, 1]", check_ltx25_sigmas({high, as}, clip), 0);
    CHECK(ltx25_context_tokens(c, 1) == 1024 && ltx25_context_tokens(c, 1024) == 1024 && ltx25_context_tokens(c, 1025) == 1152);
    CHECK_THROWS(std::invalid_argument, "bad text token count", ltx25_context_tokens(c, 0));
}

// linear_2(silu(linear_1(e))) and linear(silu(.)) in double precision, for each embedder.
static void test_embedders() {
    constexpr int kTime = 16, kRows = 3;
    int shape = 0;
    for (const auto& [dim, params] : {std::pair{64, 9}, {32, 9}, {64, 2}, {32, 2}, {64, 4}, {32, 4}, {64, 1}, {32, 1}}) {
        const uint64_t seed = 100 + 10 * static_cast<uint64_t>(shape++);
        const size_t d = static_cast<size_t>(dim), n = d * static_cast<size_t>(params), r = kRows;
        const Bits emb = rnd(seed, r * kTime, 1.0);
        const std::array<Bits, 3> w = {rnd(seed + 1, d * kTime, 0.4), rnd(seed + 2, d * d, 0.2), rnd(seed + 3, n * d, 0.2)};
        const std::array<Bits, 3> b = {rnd(seed + 4, d, 0.25), rnd(seed + 5, d, 0.25), rnd(seed + 6, n, 0.25)};
        const auto linear = [&](const std::vector<double>& x, size_t i, size_t in, size_t out) {
            std::vector<double> y(r * out);
            for (size_t m = 0; m < r; ++m)
                for (size_t o = 0; o < out; ++o) {
                    y[m * out + o] = val(b[i][o]);
                    for (size_t k = 0; k < in; ++k) y[m * out + o] += x[m * in + k] * val(w[i][o * in + k]);
                }
            return y;
        };
        const auto silu = [](std::vector<double> x) {
            for (double& v : x) v /= 1.0 + std::exp(-v);
            return x;
        };

        std::vector<double> input;
        for (const uint16_t v : emb) input.push_back(val(v));
        const std::vector<double> embedded = linear(silu(linear(input, 0, kTime, d)), 1, d, d), out = linear(silu(embedded), 2, d, n);
        const Ltx25TimeEmbedderWeights e{{w[0].data(), b[0].data()}, {w[1].data(), b[1].data()}, {w[2].data(), b[2].data()}};
        Bits hidden(r * d), got_embedded(r * d), got(r * n);
        Ltx25ModelCpuOps ops;
        run_ltx25_time_embedder(ops, e, vid::WeightLayout::RowMajor, emb.data(), kRows, kTime, dim, params, hidden.data(), got_embedded.data(), got.data());
        CHECK(near(got_embedded, embedded, 6e-3, 2e-2));
        CHECK(near(got, out, 8e-3, 4e-2));
    }
}

static void test_sampler() {
    CHECK((SIGMAS_A == std::array<float, 9>{1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f}));
    CHECK((SIGMAS_B == std::array<float, 4>{0.85f, 0.725f, 0.4219f, 0.0f}));

    std::vector<float> x = {1.0f, -2.0f}, noise = {0.5f, 4.0f};
    flow_euler_step(x, std::vector<float>{2.0f, -4.0f}, 0.75f, 0.25f);
    CHECK((x == std::vector<float>{0.0f, 0.0f}));
    x = {1.0f, -2.0f};
    flow_add_noise(x, noise, 0.25f);
    CHECK((x == std::vector<float>{0.875f, -0.5f}));
    flow_add_noise(x, noise, 1.0f);
    CHECK(x == noise);
    CHECK_THROWS(std::invalid_argument, "sigma_next < sigma", flow_euler_step(x, noise, 0.25f, 0.75f), 0);
    CHECK_THROWS(std::invalid_argument, "sizes differ", flow_euler_step(x, std::vector<float>(3), 0.75f, 0.25f), 0);

    // On the straight path x = sigma n + (1 - sigma) x0 the velocity is n - x0, and any schedule ends at x0.
    const std::vector<float> v0 = rnd_f32(1, 40, 2.0), a0 = rnd_f32(2, 24, 2.0), vn = rnd_f32(3, 40, 1.0), an = rnd_f32(4, 24, 1.0);
    std::vector<float> seen;
    const auto forward = [&](int step, std::span<const float> v, std::span<const float> a, float sigma, std::span<float> v_out, std::span<float> a_out) {
        CHECK(static_cast<size_t>(step) == seen.size());
        seen.push_back(sigma);
        for (size_t i = 0; i < v.size(); ++i) v_out[i] = (v[i] - v0[i]) / sigma;
        for (size_t i = 0; i < a.size(); ++i) a_out[i] = (a[i] - a0[i]) / sigma;
    };
    Ltx25DenoiseWork work;
    for (const std::span<const float> sigmas : {std::span<const float>(SIGMAS_A), std::span<const float>(SIGMAS_B)})
        for (const auto sampler : {Ltx25Sampler::Euler, Ltx25Sampler::EulerAncestral}) {
            std::vector<float> v = v0, a = a0;
            flow_add_noise(v, vn, sigmas[0]);
            flow_add_noise(a, an, sigmas[0]);
            seen.clear();
            int noise_calls = 0;
            const Ltx25DenoiseOptions options{sampler, 1.0f, 1.0f, [&](int step, std::span<float> nv, std::span<float> na) {
                                                  ++noise_calls;
                                                  const Bits bits = rnd(50 + static_cast<uint64_t>(step), nv.size() + na.size(), 1.0);
                                                  for (size_t i = 0; i < nv.size(); ++i) nv[i] = bf16_to_f32(bits[i]);
                                                  for (size_t i = 0; i < na.size(); ++i) na[i] = bf16_to_f32(bits[nv.size() + i]);
                                              }};
            ltx25_denoise(forward, v, a, sigmas, options, work);
            CHECK(near(v, v0, 1e-5, 2e-5) && near(a, a0, 1e-5, 2e-5));
            CHECK((seen == std::vector<float>(sigmas.begin(), sigmas.end() - 1)));
            // No noise in the last step: it returns the denoised latent.
            CHECK(noise_calls == (sampler == Ltx25Sampler::Euler ? 0 : static_cast<int>(sigmas.size()) - 2));
        }
    // Euler's update is the denoised-latent form of types.hpp, up to rounding.
    std::vector<float> e1 = v0, e2 = v0, denoised = v0;
    flow_euler_step(e1, vn, 0.909375f, 0.725f);
    for (size_t i = 0; i < denoised.size(); ++i) denoised[i] = v0[i] - 0.909375f * vn[i];
    euler_step(e2, denoised, 0.909375f, 0.725f);
    CHECK(near(e1, e2, 1e-6, 1e-6));

    std::vector<float> v(40), a(24);
    CHECK_THROWS(std::invalid_argument, "needs a noise source", ltx25_denoise(forward, v, a, SIGMAS_A, {Ltx25Sampler::EulerAncestral, 1.0f, 1.0f, {}}, work), 0);
    CHECK_THROWS(std::invalid_argument, "eta must be in [0, 1]", ltx25_denoise(forward, v, a, SIGMAS_A, {Ltx25Sampler::EulerAncestral, -0.1f, 1.0f, {}}, work), 0);
    CHECK_THROWS(std::invalid_argument, "eta must be in [0, 1]", ltx25_denoise(forward, v, a, SIGMAS_A, {Ltx25Sampler::EulerAncestral, std::numeric_limits<float>::quiet_NaN(), 1.0f, {}}, work), 0);
    CHECK_THROWS(std::invalid_argument, "s_noise", ltx25_denoise(forward, v, a, SIGMAS_A, {Ltx25Sampler::EulerAncestral, 0.0f, -1.0f, {}}, work), 0);
    CHECK_THROWS(std::invalid_argument, "needs two sigmas", ltx25_denoise(forward, v, a, std::span<const float>(SIGMAS_A).first(1), {}, work), 0);
    const std::vector<float> rising = {0.5f, 0.75f, 0.0f};
    CHECK_THROWS(std::invalid_argument, "sigma_next < sigma", ltx25_denoise(forward, v, a, rising, {}, work), 0);
    std::vector<uint16_t> tmp(8);
    CHECK_THROWS(std::invalid_argument, "video patchify", ltx25_patchify_video(v, 0, tmp.data()), 0);
    CHECK_THROWS(std::invalid_argument, "audio patchify", ltx25_patchify_audio(a, 2, 0, tmp.data()), 0);
    CHECK_THROWS(std::invalid_argument, "timestep embedding", ltx25_timestep_embedding(1.0f, 256, nullptr), 0);
    Ltx25ModelConfig mc;
    CHECK_THROWS(std::invalid_argument, "empty sigma", ltx25_time_inputs(mc, {{}, {}}, tmp.data()), 0);
}

static void test_split() {
    CHECK((ltx25_default_split(4) == std::vector<int>{10, 13, 13, 12}));
    CHECK((ltx25_default_split(1) == std::vector<int>{48}));
    CHECK((ltx25_default_split(6) == std::vector<int>{3, 9, 9, 9, 9, 9}));
    for (int cards = 1; cards <= kLtx25MaxCards; ++cards)
        for (const int blocks : {cards, 7, 48}) {
            const std::vector<int> s = ltx25_default_split(cards, blocks);
            check_ltx25_split(s, cards, blocks);
            CHECK(std::accumulate(s.begin(), s.end(), 0) == blocks && *std::min_element(s.begin(), s.end()) >= 1);
        }
    CHECK_THROWS(std::invalid_argument, "1 to 6 cards", ltx25_default_split(7));
    CHECK_THROWS(std::invalid_argument, "1 to 6 cards", ltx25_default_split(0));
    CHECK_THROWS(std::invalid_argument, "covers 47 of 48", check_ltx25_split({10, 13, 12, 12}, 4, 48), 0);
    CHECK_THROWS(std::invalid_argument, "every card needs a block", check_ltx25_split({0, 48}, 2, 48), 0);
    CHECK_THROWS(std::invalid_argument, "one block count per card", check_ltx25_split({24, 24}, 4, 48), 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// The model: 2 blocks and 2 connector layers, 64 and 32 wide
// ---------------------------------------------------------------------------------------------------------------------
struct Tiny {
    Ltx25ModelConfig cfg;
    Ltx25ClipShape clip{3, 2, 2, 7, 24.0};
    static constexpr int kText = 5;
    std::vector<float> text_v, text_a, video, audio;
    std::vector<float> v_rows = {0.0f, 0.725f, 0.6f}, a_rows = {0.9f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    std::vector<float> one = {0.725f};

    explicit Tiny(int heads = 2, int v_head_dim = 32, int a_head_dim = 16) {
        cfg.block.n_blocks = cfg.connector_layers = 2;
        cfg.block.v_heads = cfg.block.a_heads = heads;
        cfg.block.v_head_dim = v_head_dim, cfg.block.a_head_dim = a_head_dim;
        cfg.block.v_context_dim = heads * v_head_dim, cfg.block.a_context_dim = heads * a_head_dim;
        text_v = rnd_f32(1, static_cast<size_t>(kText * cfg.block.v_dim()), 1.0);
        text_a = rnd_f32(2, static_cast<size_t>(kText * cfg.block.a_dim()), 1.0);
        video = rnd_f32(3, clip.video_elems(cfg), 1.0), audio = rnd_f32(4, clip.audio_elems(cfg), 1.0);
    }
    Ltx25TextStates text() const { return {text_v, text_a, kText}; }
};

// Tensor i in name order uses seed 5000 + i outside the blocks and 100 + i + 1000 b in block b. The tables are F32 and not
// exact in BF16; rounding them to nearest gives the values the reference used.
static std::unique_ptr<TempFile> tiny_checkpoint(const Ltx25ModelConfig& c) {
    const Ltx25Schema schema = ltx25_model_schema(c);
    Writer w;
    const auto by_name = [](const Ltx25SchemaEntry& a, const Ltx25SchemaEntry& b) { return a.name < b.name; };
    const auto add = [&](std::vector<Ltx25SchemaEntry> part, uint64_t seed) {
        std::sort(part.begin(), part.end(), by_name);
        for (const Ltx25SchemaEntry& e : part) {
            size_t n = 1;
            for (const int64_t d : e.shape) n *= static_cast<size_t>(d);
            double amp = 0.25, off = 0.0;
            if (e.dtype == StDtype::F32) amp = 0.5;
            else if (e.name.ends_with("_norm.weight")) off = 1.0;
            else if (e.name.ends_with("learnable_registers") || e.name.ends_with("keyframes_abs_pos_embedding")) amp = 1.0;
            else if (!e.name.ends_with(".bias")) amp = std::sqrt(3.0 / static_cast<double>(e.shape[1]));
            const Bits v = rnd(seed++, n, amp, off);
            if (e.dtype == StDtype::F32) {
                std::vector<float> f;
                for (const uint16_t b : v) f.push_back(bf16_to_f32(b) * 1.0009765625f);
                w.data.append(reinterpret_cast<const char*>(f.data()), n * 4);
            } else {
                w.data.append(reinterpret_cast<const char*>(v.data()), n * 2);
            }
            w.add("model.diffusion_model." + e.name, dtype_name(e.dtype), e.shape, n * dtype_bytes(e.dtype));
        }
    };
    add(schema.non_block, 5000);
    const auto per_block = static_cast<std::ptrdiff_t>(schema.block.size() / static_cast<size_t>(c.block.n_blocks));
    for (int b = 0; b < c.block.n_blocks; ++b)
        add({schema.block.begin() + b * per_block, schema.block.begin() + (b + 1) * per_block}, 100 + 1000 * static_cast<uint64_t>(b));
    return w.finish();
}

static Bits pick_context(const Bits& x, size_t dim, size_t step) {
    Bits out;
    if (x.size() < 1024 * dim || step == 0) return out;
    for (const size_t t : {0, 4, 5, 132, 133, 1023})
        for (size_t d = 0; d < dim; d += step) out.push_back(x[t * dim + d]);
    return out;
}

static void test_model() {
    const Tiny tiny;
    const auto file = tiny_checkpoint(tiny.cfg);
    const SingleSafetensorsFile f(file->path);
    CHECK(f.tensors().size() == 125 + 2 * 84);
    const Ltx25ModelHost m = load_ltx25_model_host(f, tiny.cfg);

    const Ltx25ContextHost context = run_ltx25_connectors_cpu_ref(m, tiny.text());
    CHECK(context.tokens == 1024);
    // Not bit-identical: the order of the FP32 sums over 1024 tokens differs. Both are 5e-3 from the FP32 model.
    CHECK(near(pick_context(context.video, 64, 5), kGoldenContextVideo, 3e-3, 2e-2));
    CHECK(near(pick_context(context.audio, 32, 3), kGoldenContextAudio, 3e-3, 2e-2));

    // The velocities use a given 16-token context. They are bit-identical with g++ -O2 on x86-64; the tolerances leave room
    // for a compiler that contracts to FMA.
    const Ltx25ContextHost given{16, rnd(6, 16 * 64, 1.0), rnd(7, 16 * 32, 1.0)};
    const Ltx25Sigmas one{tiny.one, tiny.one}, rows{tiny.v_rows, tiny.a_rows};
    const Ltx25Velocity a = run_ltx25_full_cpu_ref(m, tiny.clip, given, tiny.video, tiny.audio, one);
    const Ltx25Velocity b = run_ltx25_full_cpu_ref(m, tiny.clip, given, tiny.video, tiny.audio, rows);
    CHECK(near(every(a.video, 11), kGoldenVideoOne, 1e-3, 8e-3));
    CHECK(near(every(a.audio, 7), kGoldenAudioOne, 1e-3, 8e-3));
    CHECK(near(every(b.video, 11), kGoldenVideoRows, 1e-3, 8e-3));
    CHECK(near(every(b.audio, 7), kGoldenAudioRows, 1e-3, 8e-3));

    // Text in, velocities out is the two steps above in a row.
    const Ltx25Velocity text = run_ltx25_full_cpu_ref(m, tiny.clip, tiny.text(), tiny.video, tiny.audio, one);
    const Ltx25Velocity steps = run_ltx25_full_cpu_ref(m, tiny.clip, context, tiny.video, tiny.audio, one);
    CHECK(text.video == steps.video && text.audio == steps.audio && text.video != a.video);

    // Packed weights in small chunks, and one sigma repeated for every row, change nothing.
    const Ltx25ModelHost packed = load_ltx25_model_host(f, tiny.cfg, vid::WeightLayout::Vnni16, 16384);
    const std::vector<float> v_same(3, 0.725f), a_same(7, 0.725f);
    const Ltx25Velocity c = run_ltx25_full_cpu_ref(packed, tiny.clip, given, tiny.video, tiny.audio, {v_same, a_same});
    CHECK(c.video == a.video && c.audio == a.audio);

    // The keyframe embedding belongs to the first latent frame only.
    Ltx25ModelHost edited = load_ltx25_model_host(f, tiny.cfg);
    const Bits zero(64);
    edited.non_block.keyframes = zero.data();
    const detail::Ltx25HeadHost head(tiny.cfg, 1, 1, 1);
    Bits with(12 * 64), without(12 * 64), ax(7 * 32), v_tokens(tiny.video.size()), a_tokens(tiny.audio.size());
    ltx25_patchify_video(tiny.video, 128, v_tokens.data());
    ltx25_patchify_audio(tiny.audio, 8, 16, a_tokens.data());
    Ltx25ModelCpuOps ops;
    run_ltx25_input(ops, tiny.cfg, m.non_block, v_tokens.data(), a_tokens.data(), 12, 7, 4, head.s, with.data(), ax.data());
    run_ltx25_input(ops, tiny.cfg, edited.non_block, v_tokens.data(), a_tokens.data(), 12, 7, 4, head.s, without.data(), ax.data());
    size_t wrong = 0;
    for (size_t i = 0; i < with.size(); ++i)
        wrong += with[i] != (i < 4 * 64 ? f32_to_bf16(bf16_to_f32(without[i]) + bf16_to_f32(m.non_block.keyframes[i % 64])) : without[i]);
    CHECK(wrong == 0);

    // Refusals.
    CHECK_THROWS(std::invalid_argument, "text states do not match", run_ltx25_connectors_cpu_ref(m, {tiny.text_v, tiny.text_a, 4}));
    CHECK_THROWS(std::invalid_argument, "latents do not match", run_ltx25_full_cpu_ref(m, {2, 2, 2, 7}, context, tiny.video, tiny.audio, one));
    CHECK_THROWS(std::invalid_argument, "sizes must be positive", run_ltx25_full_cpu_ref(m, {3, 2, 2, 0}, context, tiny.video, tiny.audio, one));
    CHECK_THROWS(std::invalid_argument, "context does not match", run_ltx25_full_cpu_ref(m, tiny.clip, Ltx25ContextHost{}, tiny.video, tiny.audio, one));
    CHECK_THROWS(std::runtime_error, "not the expected LTX 2.5 transformer", load_ltx25_model_host(f, Ltx25ModelConfig{}));
}

static void test_real_header(const char* path) {
    const SingleSafetensorsFile f(path);
    CHECK(f.tensors().size() == 4349);
    CHECK(is_published_config(ltx25_model_config_from_metadata(f)));
    CHECK(is_published_report(check_ltx25_schema(f, ltx25_model_config_from_metadata(f))));
}

int main(int argc, char** argv) {
    test_silu();
    test_layer_norm();
    test_gemm_grid();
    test_schema();
    test_config();
    test_patchify();
    test_timesteps();
    test_embedders();
    test_sampler();
    test_split();
    test_model();
    if (argc > 1) test_real_header(argv[1]);
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
