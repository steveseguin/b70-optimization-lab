// Wave CN (W75M5G-B1): Host C++ zero-kernel vision quick wins & exact 22-bit preproc memcmp oracle tests.
// Pure host C++20 (no SYCL, no GPU, no getenv() in headers).
//
// Compile & run (Linux GCC/Clang ASan+UBSan -Werror):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DB70_MINICPMO_CPU_ONLY -DB70_QWEN35_VISION_CPU_ONLY
//       -Iarcane/include -Iarcane/include/runtime -Iarcane/src/models
//       arcane/tests/test_minicpmo_vision_host_w75m5g_cpu.cpp -o /tmp/test_minicpmo_vision_host_w75m5g_cpu
//   ASAN_OPTIONS=detect_leaks=0 /tmp/test_minicpmo_vision_host_w75m5g_cpu

#ifndef B70_MINICPMO_CPU_ONLY
#define B70_MINICPMO_CPU_ONLY 1
#endif
#ifndef B70_QWEN35_VISION_CPU_ONLY
#define B70_QWEN35_VISION_CPU_ONLY 1
#endif

#include "minicpmo_vision.hpp"
#include "qwen35_tap.hpp"
#include "qwen35_vision.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failures;                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
        }                                                                                        \
    } while (0)

template <class Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
}

// Deterministic high-contrast + ringing synthetic RGB pattern exercising bicubic overshoot/clamp.
std::vector<uint8_t> make_pattern_rgb(int w, int h, uint32_t seed) {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (size_t(y) * size_t(w) + size_t(x)) * 3;
            // Alternate sharp step edges (triggers bicubic <0 and >255 ringing clamp) and smooth ramps.
            if (((x / 7 + y / 7) & 1) == 0 && (x & 3) == 0) {
                rgb[idx + 0] = 255;
                rgb[idx + 1] = 0;
                rgb[idx + 2] = 255;
            } else if (((x / 7 + y / 7) & 1) == 1 && (y & 3) == 0) {
                rgb[idx + 0] = 0;
                rgb[idx + 1] = 255;
                rgb[idx + 2] = 0;
            } else {
                const uint32_t v = uint32_t(x * 131 + y * 977) ^ seed;
                rgb[idx + 0] = uint8_t((v ^ (v >> 8)) & 0xFFu);
                rgb[idx + 1] = uint8_t(((v * 3u) ^ (v >> 5)) & 0xFFu);
                rgb[idx + 2] = uint8_t(((v * 7u + 19u) ^ (v >> 11)) & 0xFFu);
            }
        }
    }
    return rgb;
}

void test_sha256_shani_vs_scalar_and_read_rgb() {
    namespace qv = b70::q35_vision;

    // 1) FIPS 180-4 known test vectors (both fast/SHA-NI and forced scalar).
    const std::string empty_fast = qv::sha256_rgb_hex("", 0, false);
    const std::string empty_scal = qv::sha256_rgb_hex("", 0, true);
    CHECK(empty_fast == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(empty_fast == empty_scal);

    const std::string abc_fast = qv::sha256_rgb_hex("abc", 3, false);
    const std::string abc_scal = qv::sha256_rgb_hex("abc", 3, true);
    CHECK(abc_fast == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(abc_fast == abc_scal);

    // 2) Block-boundary & full RGB frame sizes (0, 1, 55, 56, 63, 64, 65, 127, 128, 129, 448^2, 896^2, 1080p).
    const std::array<size_t, 13> sizes = {
        0u, 1u, 55u, 56u, 63u, 64u, 65u, 127u, 128u, 129u,
        size_t(448) * 448 * 3,
        size_t(896) * 896 * 3,
        size_t(1920) * 1080 * 3,
    };
    for (size_t sz : sizes) {
        std::vector<uint8_t> buf(sz);
        for (size_t i = 0; i < sz; ++i) buf[i] = uint8_t((i * 37u + 11u) & 0xFFu);
        const std::string d_fast = qv::sha256_rgb_hex(buf.data(), buf.size(), false);
        const std::string d_scal = qv::sha256_rgb_hex(buf.data(), buf.size(), true);
        CHECK(d_fast.size() == 64u);
        CHECK(d_fast == d_scal);
    }

    // 3) Full-content collision preservation & read_rgb() round-trip on temp file.
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "arcane_test_w75m5g_rgb_16x12.rgb";
    const int w = 16, h = 12;
    const auto orig = make_pattern_rgb(w, h, 0x12345678u);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(orig.data()), std::streamsize(orig.size()));
    }
    std::string digest1, digest2, digest_meta_proj, digest_meta_frames, digest_meta_dims;
    double sha_ms = -1.0;
    const auto read1 = qv::read_rgb(tmp_path.string(), orig.size(), 101u, 1, w, h, digest1, &sha_ms);
    CHECK(read1.size() == orig.size());
    CHECK(std::memcmp(read1.data(), orig.data(), orig.size()) == 0);
    CHECK(digest1.size() == 64u);
    CHECK(std::isfinite(sha_ms) && sha_ms >= 0.0);

    // Exact match with manually constructed rgb || footer hashed via scalar reference.
    std::vector<uint8_t> manual(orig.size() + 4 * sizeof(uint64_t));
    std::memcpy(manual.data(), orig.data(), orig.size());
    const std::array<uint64_t, 4> footer{101u, 1u, uint64_t(w), uint64_t(h)};
    std::memcpy(manual.data() + orig.size(), footer.data(), sizeof(footer));
    CHECK(digest1 == qv::sha256_rgb_hex(manual.data(), manual.size(), true));

    // Metadata footer differences produce distinct digests.
    (void)qv::read_rgb(tmp_path.string(), orig.size(), 102u, 1, w, h, digest_meta_proj);
    (void)qv::read_rgb(tmp_path.string(), orig.size(), 101u, 2, w, h, digest_meta_frames);
    (void)qv::read_rgb(tmp_path.string(), orig.size(), 101u, 1, h, w, digest_meta_dims);
    CHECK(digest1 != digest_meta_proj);
    CHECK(digest1 != digest_meta_frames);
    CHECK(digest1 != digest_meta_dims);

    // Wrong byte size rejected fail-closed.
    CHECK(throws_invalid_arg([&] {
        std::string d;
        (void)qv::read_rgb(tmp_path.string(), orig.size() + 3, 101u, 1, w, h, d);
    }));

    // Single-bit pixel flip changes digest (full-content collision detection).
    auto flipped = orig;
    flipped[orig.size() / 2] ^= 0x01u;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(flipped.data()), std::streamsize(flipped.size()));
    }
    const auto read2 = qv::read_rgb(tmp_path.string(), flipped.size(), 101u, 1, w, h, digest2);
    CHECK(read2 == flipped);
    CHECK(digest2 != digest1);

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    // 4) Standalone 6.22 MB (1920x1080 RGB) SHA-NI vs scalar benchmark receipt.
    const auto rgb1080 = make_pattern_rgb(1920, 1080, 0xCAFEBABEu);
    CHECK(rgb1080.size() == 6220800u);
    // Warmup
    const std::string warm_fast = qv::sha256_rgb_hex(rgb1080.data(), rgb1080.size(), false);
    const std::string warm_scal = qv::sha256_rgb_hex(rgb1080.data(), rgb1080.size(), true);
    CHECK(warm_fast == warm_scal);

    constexpr int kIters = 5;
    std::array<double, kIters> fast_ms{}, scal_ms{};
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string df = qv::sha256_rgb_hex(rgb1080.data(), rgb1080.size(), false);
        fast_ms[size_t(i)] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(df == warm_fast);

        const auto t1 = std::chrono::steady_clock::now();
        const std::string ds = qv::sha256_rgb_hex(rgb1080.data(), rgb1080.size(), true);
        scal_ms[size_t(i)] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        CHECK(ds == warm_scal);
    }
    std::sort(fast_ms.begin(), fast_ms.end());
    std::sort(scal_ms.begin(), scal_ms.end());
    const double med_fast = fast_ms[kIters / 2];
    const double med_scal = scal_ms[kIters / 2];
    const double speedup = med_fast > 0.0 ? (med_scal / med_fast) : 1.0;
    std::printf("[SHA256_1080P_BENCH] bytes=%zu sha_ni=%d scalar_p50_ms=%.3f fast_p50_ms=%.3f speedup=%.2fx digest=%.16s\n",
                rgb1080.size(), qv::sha256_uses_sha_ni() ? 1 : 0, med_scal, med_fast, speedup, warm_fast.c_str());
}

void test_plan_slices_i_parser_and_scoped_stage_timers() {
    namespace mv = b70::minicpmo_vision;

    // 1) validate_max_slice_nums strict 1..9 contract.
    for (int ms = 1; ms <= 9; ++ms) CHECK(mv::validate_max_slice_nums(ms) == ms);
    for (int bad : {-10, -1, 0, 10, 16, 100}) {
        CHECK(throws_invalid_arg([&] { (void)mv::validate_max_slice_nums(bad); }));
    }

    // 2) plan_slices(1..9) across all 5 canonical MiniCPM-o 5.5 resolutions.
    struct Res { int w, h; const char* name; };
    const std::array<Res, 5> res_list = {{
        {448, 448, "448x448"},
        {896, 672, "896x672_vis896"},
        {896, 896, "896x896"},
        {1280, 720, "1280x720"},
        {1920, 1080, "1920x1080"},
    }};
    for (const Res& r : res_list) {
        // ms=1 MUST produce overview-only (0 slices).
        const mv::SlicePlan p1 = mv::plan_slices(r.w, r.h, mv::IMAGE_SIZE, mv::PATCH, 1);
        CHECK(p1.slices.empty());
        CHECK(p1.grid_x == 0 && p1.grid_y == 0);
        CHECK(p1.overview_w > 0 && p1.overview_w % mv::ALIGN == 0);
        CHECK(p1.overview_h > 0 && p1.overview_h % mv::ALIGN == 0);

        for (int ms = 1; ms <= 9; ++ms) {
            const mv::SlicePlan p = mv::plan_slices(r.w, r.h, mv::IMAGE_SIZE, mv::PATCH, ms);
            CHECK(int(p.slices.size()) <= ms);
            CHECK(p.overview_w % mv::ALIGN == 0 && p.overview_h % mv::ALIGN == 0);
            for (const mv::SliceBox& s : p.slices) {
                CHECK(s.w % mv::ALIGN == 0 && s.h % mv::ALIGN == 0);
                CHECK(s.x >= 0 && s.y >= 0 && s.x + s.w <= p.refined_w && s.y + s.h <= p.refined_h);
            }
        }
    }
    // Stage 4A vis_896 parity anchor: 896x672 @ default ms=9 -> overview 504x392 (63 tok) + 2x2 slices of 504x392 (63 tok each).
    const mv::SlicePlan vis896 = mv::plan_slices(896, 672, mv::IMAGE_SIZE, mv::PATCH, 9);
    CHECK(vis896.grid_x == 2 && vis896.grid_y == 2 && vis896.slices.size() == 4u);
    CHECK((vis896.overview_w / mv::ALIGN) * (vis896.overview_h / mv::ALIGN) == 63);
    for (const mv::SliceBox& s : vis896.slices) {
        CHECK((s.w / mv::ALIGN) * (s.h / mv::ALIGN) == 63);
    }

    // 3) I-protocol parser validation (legacy 5-field -> 9; 6-field 1..9 accepted; invalid rejected fail-closed).
    mv::ParsedICommand parsed{};
    std::string err;
    CHECK(mv::parse_i_command_fields({"I", "7", "896", "672", "/tmp/x.rgb"}, parsed, err));
    CHECK(parsed.key == 7 && parsed.w == 896 && parsed.h == 672 && parsed.path == "/tmp/x.rgb");
    CHECK(parsed.max_slice_nums == 9 && !parsed.has_explicit_max_slices);

    for (int ms = 1; ms <= 9; ++ms) {
        const std::string opt = "max_slices=" + std::to_string(ms);
        CHECK(mv::parse_i_command_fields({"I", "12", "1920", "1080", "/tmp/y.rgb", opt}, parsed, err));
        CHECK(parsed.max_slice_nums == ms && parsed.has_explicit_max_slices);
        int tap_ms = 0;
        CHECK(b70::parse_vision_i_command_max_slices(opt, tap_ms) && tap_ms == ms);
    }

    const std::array<std::string_view, 12> bad_opts = {
        "max_slices=0", "max_slices=10", "max_slices=-1", "max_slices=+1",
        "max_slices=", "max_slices=1a", "max_slices=abc", "max_slices=99",
        "slices=4", "max_slice_nums=4", "max_slices= 4", "max_slices=4 ",
    };
    for (std::string_view bad : bad_opts) {
        CHECK(!mv::parse_i_command_fields({"I", "12", "896", "672", "/tmp/y.rgb", bad}, parsed, err));
        int tap_ms = 99;
        CHECK(!b70::parse_vision_i_command_max_slices(bad, tap_ms));
    }
    // Wrong arity / bad key / bad dims rejected fail-closed.
    CHECK(!mv::parse_i_command_fields({"I", "12", "896", "672"}, parsed, err));
    CHECK(!mv::parse_i_command_fields({"I", "12", "896", "672", "/tmp/y.rgb", "max_slices=4", "extra"}, parsed, err));
    CHECK(!mv::parse_i_command_fields({"I", "-1", "896", "672", "/tmp/y.rgb"}, parsed, err));
    CHECK(!mv::parse_i_command_fields({"I", "1", "0", "672", "/tmp/y.rgb"}, parsed, err));
    CHECK(!mv::parse_i_command_fields({"I", "1", "896", "0", "/tmp/y.rgb"}, parsed, err));

    // 4) ScopedMiniCpmOVisionRequest nesting + exception safety + [B70_PROF:minicpmo_vision] formatting.
    CHECK(b70::minicpmo_vision_active_max_slices() == 9);
    CHECK(b70::minicpmo_vision_active_stage_timers() == nullptr);
    b70::MiniCpmOVisionStageTimers t_host{};
    {
        b70::ScopedMiniCpmOVisionRequest outer(4, &t_host);
        CHECK(b70::minicpmo_vision_active_max_slices() == 4);
        CHECK(b70::minicpmo_vision_active_stage_timers() == &t_host);
        try {
            b70::ScopedMiniCpmOVisionRequest inner(1, nullptr);
            CHECK(b70::minicpmo_vision_active_max_slices() == 1);
            CHECK(b70::minicpmo_vision_active_stage_timers() == nullptr);
            throw std::runtime_error("simulated encode abort");
        } catch (const std::runtime_error&) {
        }
        CHECK(b70::minicpmo_vision_active_max_slices() == 4);
        CHECK(b70::minicpmo_vision_active_stage_timers() == &t_host);
    }
    CHECK(b70::minicpmo_vision_active_max_slices() == 9);
    CHECK(b70::minicpmo_vision_active_stage_timers() == nullptr);

    t_host.sha256_rgb_ms = 1.25;
    t_host.pil_bicubic_resize_slice_norm_ms = 8.50;
    t_host.patchify_hwc_ms = 0.90;
    t_host.index_upload_ms = 0.45;
    t_host.vit_gpu_ms = 21.10;
    t_host.d2h_h2d_handoff_ms = 1.80;
    t_host.chunks = 5;
    t_host.max_slice_nums = 9;
    const std::string prof = b70::format_minicpmo_vision_prof_line(t_host);
    CHECK(prof.find("[B70_PROF:minicpmo_vision]") == 0);
    CHECK(prof.find("sha256_rgb_ms=1.250") != std::string::npos);
    CHECK(prof.find("pil_bicubic_resize_slice_norm_ms=8.500") != std::string::npos);
    CHECK(prof.find("patchify_hwc_ms=0.900") != std::string::npos);
    CHECK(prof.find("index_upload_ms=0.450") != std::string::npos);
    CHECK(prof.find("vit_gpu_ms=21.100") != std::string::npos);
    CHECK(prof.find("d2h_h2d_handoff_ms=1.800") != std::string::npos);
    CHECK(prof.find("chunks=5") != std::string::npos);
    CHECK(prof.find("max_slice_nums=9") != std::string::npos);
}

void test_22bit_resize_axis_and_patchify_memcmp_oracle() {
    namespace mv = b70::minicpmo_vision;
    namespace qv = b70::q35_vision;

    // 1) Verify exact 22-bit fixed-point ResizeAxis table properties & identity bypass.
    static_assert(mv::detail::ResizeAxis::BITS == 22, "ResizeAxis must use Pillow 22-bit fixed point");
    const mv::ResizeAxisTable id_tab = mv::extract_resize_axis_table(448, 448);
    CHECK(id_tab.identity);
    CHECK(id_tab.stride == 1 && id_tab.spans.size() == 448u && id_tab.weights.size() == 448u);
    CHECK(id_tab.weights[0] == (1 << 22) && id_tab.spans[447].first == 447 && id_tab.spans[447].count == 1);

    const mv::ResizeAxisTable shrink_tab = mv::extract_resize_axis_table(1920, 560);
    CHECK(!shrink_tab.identity);
    CHECK(shrink_tab.spans.size() == 560u && shrink_tab.weights.size() == size_t(560) * size_t(shrink_tab.stride));
    for (int i = 0; i < 560; ++i) {
        const auto sp = shrink_tab.spans[size_t(i)];
        CHECK(sp.first >= 0 && sp.count > 0 && sp.first + sp.count <= 1920);
        int64_t wsum = 0;
        for (int k = 0; k < sp.count; ++k) wsum += shrink_tab.weights[size_t(i) * size_t(shrink_tab.stride) + size_t(k)];
        // Sum of 22-bit rounded normalized weights is within +-count of (1<<22).
        CHECK(std::abs(wsum - (int64_t(1) << 22)) <= sp.count);
    }

    // 2) Verify identity-axis bypass & uint8 intermediate clamp between H & V passes (bit-exact memcmp vs pil_bicubic_resize).
    {
        const auto sharp = make_pattern_rgb(64, 48, 0xDEADBEEFu);
        // Identity both axes
        const auto t_x_id = mv::extract_resize_axis_table(64, 64);
        const auto t_y_id = mv::extract_resize_axis_table(48, 48);
        const auto out_id = mv::resize_rgb_from_tables(sharp.data(), 64, 48, t_x_id, t_y_id);
        CHECK(out_id.size() == sharp.size() && std::memcmp(out_id.data(), sharp.data(), sharp.size()) == 0);

        // Horizontal-only (y identity)
        const auto t_x_40 = mv::extract_resize_axis_table(64, 40);
        const auto out_h_tab = mv::resize_rgb_from_tables(sharp.data(), 64, 48, t_x_40, t_y_id);
        const auto out_h_ref = mv::detail::pil_bicubic_resize(sharp.data(), 64, 48, 40, 48);
        CHECK(out_h_tab.size() == out_h_ref.size() && std::memcmp(out_h_tab.data(), out_h_ref.data(), out_h_ref.size()) == 0);

        // Vertical-only (x identity)
        const auto t_y_32 = mv::extract_resize_axis_table(48, 32);
        const auto out_v_tab = mv::resize_rgb_from_tables(sharp.data(), 64, 48, t_x_id, t_y_32);
        const auto out_v_ref = mv::detail::pil_bicubic_resize(sharp.data(), 64, 48, 64, 32);
        CHECK(out_v_tab.size() == out_v_ref.size() && std::memcmp(out_v_tab.data(), out_v_ref.data(), out_v_ref.size()) == 0);

        // Both axes (exercises H uint8 clamp + V uint8 clamp + 1<<21 rounding)
        const auto out_hv_tab = mv::resize_rgb_from_tables(sharp.data(), 64, 48, t_x_40, t_y_32);
        const auto out_hv_ref = mv::detail::pil_bicubic_resize(sharp.data(), 64, 48, 40, 32);
        CHECK(out_hv_tab.size() == out_hv_ref.size() && std::memcmp(out_hv_tab.data(), out_hv_ref.data(), out_hv_ref.size()) == 0);
    }

    // 3) Verify 3x256 normalization LUT exact bit-for-bit values.
    const float mean_siglip[3] = {0.5f, 0.5f, 0.5f};
    const float std_siglip[3] = {0.5f, 0.5f, 0.5f};
    const float mean_inet[3] = {0.485f, 0.456f, 0.406f};
    const float std_inet[3] = {0.229f, 0.224f, 0.225f};
    for (int m = 0; m < 2; ++m) {
        const float* mn = m == 0 ? mean_siglip : mean_inet;
        const float* sd = m == 0 ? std_siglip : std_inet;
        const auto lut = mv::build_norm_lut(mn, sd);
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                const float want = (float(v) / 255.0f - mn[c]) / sd[c];
                CHECK(std::memcmp(&lut[size_t(c)][size_t(v)], &want, sizeof(float)) == 0);
            }
        }
    }

    // 4) Verify raster merge=1 channel-major 14x14 patchify (588->592 +0.0f pad).
    {
        const int nx = 56, ny = 56;
        std::vector<float> hwc(size_t(nx) * size_t(ny) * 3);
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                for (int c = 0; c < 3; ++c)
                    hwc[(size_t(y) * size_t(nx) + size_t(x)) * 3 + size_t(c)] =
                        float(c * 10000 + y * 100 + x) * 0.001f;
        const auto patches = mv::detail::patchify_hwc(hwc.data(), nx, ny, mv::KP_PAD);
        const int gw = nx / mv::PATCH, gh = ny / mv::PATCH;
        CHECK(patches.size() == size_t(gw * gh) * size_t(mv::KP_PAD));
        const uint32_t pos_zero_bits = 0x00000000u;
        for (int py = 0; py < gh; ++py) {
            for (int px = 0; px < gw; ++px) {
                const size_t p_idx = size_t(py) * size_t(gw) + size_t(px);
                const float* row = patches.data() + p_idx * size_t(mv::KP_PAD);
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < mv::PATCH; ++ky) {
                        for (int kx = 0; kx < mv::PATCH; ++kx) {
                            const int y = py * mv::PATCH + ky;
                            const int x = px * mv::PATCH + kx;
                            const float expect = hwc[(size_t(y) * size_t(nx) + size_t(x)) * 3 + size_t(c)];
                            const float got = row[size_t(c) * 196u + size_t(ky) * 14u + size_t(kx)];
                            CHECK(std::memcmp(&got, &expect, sizeof(float)) == 0);
                        }
                    }
                }
                // Columns 588..591 MUST be exact +0.0f (0x00000000).
                for (int pad = mv::KP; pad < mv::KP_PAD; ++pad) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &row[size_t(pad)], sizeof(uint32_t));
                    CHECK(bits == pos_zero_bits);
                }
            }
        }
    }

    // 5) Full end-to-end deterministic memcmp oracle across ALL 5 resolutions (ms=9 and ms=1).
    struct Case { int w, h; const char* tag; };
    const std::array<Case, 5> cases = {{
        {448, 448, "448x448"},
        {896, 672, "896x672"},
        {896, 896, "896x896"},
        {1280, 720, "1280x720"},
        {1920, 1080, "1920x1080"},
    }};

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& cs = cases[ci];
        const auto rgb = make_pattern_rgb(cs.w, cs.h, 0xA5000000u + uint32_t(ci));
        for (int ms : {9, 1}) {
            const mv::PreprocOracleResult oracle1 =
                mv::run_preproc_patchify_oracle(rgb.data(), cs.w, cs.h, mean_siglip, std_siglip, ms);
            const mv::PreprocOracleResult oracle2 =
                mv::run_preproc_patchify_oracle(rgb.data(), cs.w, cs.h, mean_siglip, std_siglip, ms);
            const mv::SlicePlan ref_plan = mv::plan_slices(cs.w, cs.h, mv::IMAGE_SIZE, mv::PATCH, ms);
            const auto ref_chunks = mv::slice_and_preprocess_rgb(rgb.data(), cs.w, cs.h, ref_plan, mean_siglip, std_siglip);

            CHECK(oracle1.chunks.size() == ref_chunks.size());
            CHECK(oracle1.chunks.size() == oracle2.chunks.size());
            if (ms == 1) CHECK(oracle1.chunks.size() == 1u);
            if (cs.w == 448 && cs.h == 448) {
                CHECK(oracle1.overview_x.identity && oracle1.overview_y.identity);
                CHECK(oracle1.chunks.size() == 1u);
            }

            ::b70::pckpt::Sha256 patch_hasher;
            const uint32_t pos_zero_bits = 0x00000000u;
            for (size_t k = 0; k < oracle1.chunks.size(); ++k) {
                const auto& c1 = oracle1.chunks[k];
                const auto& c2 = oracle2.chunks[k];
                const auto& rc = ref_chunks[k];
                CHECK(c1.nx == rc.nx && c1.ny == rc.ny && c1.is_slice == rc.is_slice);
                CHECK(c1.rgb_hwc.size() == rc.rgb_hwc.size());
                CHECK(std::memcmp(c1.rgb_hwc.data(), rc.rgb_hwc.data(), rc.rgb_hwc.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(c1.patches_padded.data(), c2.patches_padded.data(),
                                  c1.patches_padded.size() * sizeof(float)) == 0);

                const auto ref_patches = mv::detail::patchify_hwc(rc.rgb_hwc.data(), rc.nx, rc.ny, mv::KP_PAD);
                CHECK(c1.patches_padded.size() == ref_patches.size());
                CHECK(std::memcmp(c1.patches_padded.data(), ref_patches.data(),
                                  ref_patches.size() * sizeof(float)) == 0);

                // Verify +0.0f padding in columns 588..591 of every patch row.
                for (int p = 0; p < c1.patches; ++p) {
                    const float* row = c1.patches_padded.data() + size_t(p) * size_t(mv::KP_PAD);
                    for (int pad = mv::KP; pad < mv::KP_PAD; ++pad) {
                        uint32_t bits = 0;
                        std::memcpy(&bits, &row[size_t(pad)], sizeof(uint32_t));
                        CHECK(bits == pos_zero_bits);
                    }
                }
                patch_hasher.update(c1.patches_padded.data(), c1.patches_padded.size() * sizeof(float));
            }
            const auto d = patch_hasher.finish();
            const std::string hex_d = ::b70::pckpt::hex(d.data(), d.size());
            CHECK(hex_d.size() == 64u);
            if (ms == 9) {
                std::printf("[ORACLE_22BIT] res=%s chunks=%zu grid=%dx%d overview=%dx%d patches_sha256=%.16s\n",
                            cs.tag, oracle1.chunks.size(), oracle1.plan.grid_x, oracle1.plan.grid_y,
                            oracle1.plan.overview_w, oracle1.plan.overview_h, hex_d.c_str());
            }
        }
    }
}

}  // namespace

int main() {
    test_sha256_shani_vs_scalar_and_read_rgb();
    test_plan_slices_i_parser_and_scoped_stage_timers();
    test_22bit_resize_axis_and_patchify_memcmp_oracle();
    std::printf("MINICPMO_VISION_HOST_W75M5G_CPU %s checks=%d failures=%d\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
