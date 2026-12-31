// Decoupled Card-0 standalone GPU preprocessing parity, edge-case, and latency test for MiniCPM-o 5.5 (Wave 3 / W75M5I).
// Includes ONLY arcane/src/models/minicpmo_vision.hpp + std/SYCL headers (zero umbrella headers).
//
// Build:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off \
//        -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//        -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention \
//        -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant \
//        -Iarcane/include/kernels/sampling -Iarcane/src \
//        arcane/tests/test_minicpmo_gpu_preproc_w75m5i_gpu.cpp \
//        -o /tmp/w75m5i/test_minicpmo_gpu_preproc_w75m5i_gpu
//
// Run (Card 0):
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 /tmp/w75m5i/test_minicpmo_gpu_preproc_w75m5i_gpu /path/to/MiniCPM-o-5_5-vision-F16.gguf

#include "models/minicpmo_vision.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace mv = b70::minicpmo_vision;

namespace {

constexpr int kResW[] = {448, 896, 896, 1280, 1920};
constexpr int kResH[] = {448, 672, 896, 720, 1080};
constexpr size_t kNumRes = sizeof(kResW) / sizeof(kResW[0]);

struct CaseLabel {
    const char* name;
    int w;
    int h;
};

const CaseLabel kNamedRes[] = {
    {"448x448",   448,  448},
    {"896x672",   896,  672},
    {"896x896",   896,  896},
    {"1280x720", 1280,  720},
    {"1920x1080", 1920, 1080},
};
static_assert(sizeof(kNamedRes) / sizeof(kNamedRes[0]) == kNumRes);

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

std::vector<uint8_t> make_synthetic_rgb(int w, int h, uint32_t seed) {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    uint32_t s = seed ? seed : 0x9e3779b9u;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            const size_t i = (size_t(y) * size_t(w) + size_t(x)) * 3;
            const uint8_t stripe = uint8_t(((x * 3 + y * 5) ^ (x >> 4)) & 0xFF);
            rgb[i + 0] = uint8_t((stripe + (s & 0x3F)) & 0xFF);
            rgb[i + 1] = uint8_t(((x * 7 + y * 2) ^ ((s >> 8) & 0x7F)) & 0xFF);
            rgb[i + 2] = uint8_t(((y * 11 + (x >> 2)) ^ ((s >> 16) & 0x7F)) & 0xFF);
        }
    }
    return rgb;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

double median(std::vector<double> xs) {
    std::sort(xs.begin(), xs.end());
    const size_t n = xs.size();
    return (n % 2) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

double elapsed_ms(const std::chrono::steady_clock::time_point& t0,
                  const std::chrono::steady_clock::time_point& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Bit-exact comparison of one preproc_rgb_gpu result against the host oracle. Increments checks/fails per field group.
void check_preproc_against_oracle(const mv::MiniCpmOVisionEncoder::GpuPreprocResult& gpu,
                                  const mv::PreprocOracleResult& oracle,
                                  const char* tag, int w, int h, int ms,
                                  int& checks, int& fails) {
    auto check_int = [&](int got, int expected, const char* field) {
        ++checks;
        if (got != expected) {
            ++fails;
            std::fprintf(stderr, "FAIL [%s] (%dx%d ms=%d) plan/chunk field %s: got=%d expected=%d\n",
                         tag, w, h, ms, field, got, expected);
        }
    };
    auto check_bool = [&](bool got, bool expected, const char* field) {
        ++checks;
        if (got != expected) {
            ++fails;
            std::fprintf(stderr, "FAIL [%s] (%dx%d ms=%d) %s: got=%d expected=%d\n",
                         tag, w, h, ms, field, int(got), int(expected));
        }
    };

    check_int(gpu.plan.overview_w, oracle.plan.overview_w, "plan.overview_w");
    check_int(gpu.plan.overview_h, oracle.plan.overview_h, "plan.overview_h");
    check_int(gpu.plan.refined_w, oracle.plan.refined_w, "plan.refined_w");
    check_int(gpu.plan.refined_h, oracle.plan.refined_h, "plan.refined_h");
    check_int(gpu.plan.grid_x, oracle.plan.grid_x, "plan.grid_x");
    check_int(gpu.plan.grid_y, oracle.plan.grid_y, "plan.grid_y");
    check_int(int(gpu.plan.slices.size()), int(oracle.plan.slices.size()), "plan.slices.size()");

    ++checks;
    if (gpu.plan.slices.size() == oracle.plan.slices.size()) {
        for (size_t s = 0; s < gpu.plan.slices.size(); ++s) {
            const auto& gs = gpu.plan.slices[s];
            const auto& os = oracle.plan.slices[s];
            if (gs.x != os.x || gs.y != os.y || gs.w != os.w || gs.h != os.h) {
                ++fails;
                std::fprintf(stderr,
                             "FAIL [%s] (%dx%d ms=%d) slice[%zu] box: got=(%d,%d,%d,%d) expected=(%d,%d,%d,%d)\n",
                             tag, w, h, ms, s, gs.x, gs.y, gs.w, gs.h, os.x, os.y, os.w, os.h);
                break;
            }
        }
    } else {
        ++fails;
    }

    check_int(int(gpu.chunks.size()), int(oracle.chunks.size()), "chunks.size()");
    const size_t n_chunks = std::min(gpu.chunks.size(), oracle.chunks.size());
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const auto& g = gpu.chunks[ci];
        const auto& o = oracle.chunks[ci];
        char label[128];
        std::snprintf(label, sizeof(label), "chunk[%zu] (%dx%d)", ci, o.nx, o.ny);

        check_int(g.nx, o.nx, "chunk.nx");
        check_int(g.ny, o.ny, "chunk.ny");
        check_int(g.gw, o.gw, "chunk.gw");
        check_int(g.gh, o.gh, "chunk.gh");
        check_int(g.patches, o.patches, "chunk.patches");
        check_bool(g.is_slice, o.is_slice, "chunk.is_slice");

        ++checks;
        const bool size_ok = (g.patches_padded.size() == o.patches_padded.size()) &&
                             (o.patches_padded.size() == size_t(o.patches) * size_t(mv::KP_PAD));
        if (!size_ok) {
            ++fails;
            std::fprintf(stderr, "FAIL [%s] %s patches_padded size: got=%zu expected=%zu (patches=%d)\n",
                         tag, label, g.patches_padded.size(), o.patches_padded.size(), o.patches);
        } else if (std::memcmp(g.patches_padded.data(), o.patches_padded.data(),
                               o.patches_padded.size() * sizeof(float)) != 0) {
            ++fails;
            size_t diff = 0;
            while (diff < o.patches_padded.size() &&
                   std::memcmp(&g.patches_padded[diff], &o.patches_padded[diff], sizeof(float)) == 0) {
                ++diff;
            }
            const size_t patch = diff / size_t(mv::KP_PAD);
            const size_t col = diff % size_t(mv::KP_PAD);
            const int gw = g.gw > 0 ? g.gw : 1;
            const int px = int(patch) % gw;
            const int py = int(patch) / gw;
            const int ch = col < size_t(mv::KP) ? int(col) / (mv::PATCH * mv::PATCH) : -1;
            const int rem = col < size_t(mv::KP) ? int(col) % (mv::PATCH * mv::PATCH) : -1;
            const int ky = rem >= 0 ? rem / mv::PATCH : -1;
            const int kx = rem >= 0 ? rem % mv::PATCH : -1;
            const int cx = px * mv::PATCH + (kx >= 0 ? kx : 0);
            const int cy = py * mv::PATCH + (ky >= 0 ? ky : 0);
            int src_x = 0, src_y = 0;
            if (ci == 0) {
                src_x = (g.nx > 0) ? (cx * w / g.nx) : 0;
                src_y = (g.ny > 0) ? (cy * h / g.ny) : 0;
            } else if (ci - 1 < oracle.plan.slices.size()) {
                const auto& box = oracle.plan.slices[ci - 1];
                const int rw = oracle.plan.refined_w > 0 ? oracle.plan.refined_w : 1;
                const int rh = oracle.plan.refined_h > 0 ? oracle.plan.refined_h : 1;
                src_x = (box.x + cx) * w / rw;
                src_y = (box.y + cy) * h / rh;
            }
            std::fprintf(stderr,
                         "FAIL [%s] %s memcmp mismatch at flat=%zu patch=%zu col=%zu (ch=%d ky=%d kx=%d) "
                         "chunk_xy=(%d,%d) approx_src_rgb_xy=(%d,%d) expected_bits=0x%08x got_bits=0x%08x "
                         "expected=%.9g got=%.9g\n",
                         tag, label, diff, patch, col, ch, ky, kx, cx, cy, src_x, src_y,
                         float_bits(o.patches_padded[diff]), float_bits(g.patches_padded[diff]),
                         o.patches_padded[diff], g.patches_padded[diff]);
        }

        // Padding columns KP..KP_PAD-1 (588..591) must be strictly +0.0f (bits 0x00000000, never -0.0f 0x80000000).
        ++checks;
        bool pad_ok = true;
        for (int p = 0; p < o.patches && pad_ok; ++p) {
            for (int col = mv::KP; col < mv::KP_PAD; ++col) {
                const size_t idx = size_t(p) * size_t(mv::KP_PAD) + size_t(col);
                if (idx >= g.patches_padded.size()) { pad_ok = false; break; }
                const uint32_t bits = float_bits(g.patches_padded[idx]);
                if (bits != 0x00000000u) {
                    pad_ok = false;
                    const int gw = g.gw > 0 ? g.gw : 1;
                    const int px = p % gw;
                    const int py = p / gw;
                    std::fprintf(stderr,
                                 "FAIL [%s] %s pad col %d not +0.0f: patch=%d patch_xy=(%d,%d) bits=0x%08x (expected 0x00000000)\n",
                                 tag, label, col, p, px, py, bits);
                    break;
                }
            }
        }
        if (!pad_ok) ++fails;
    }
}

void run_gpu_preproc_case(mv::MiniCpmOVisionEncoder& enc, const uint8_t* rgb, int w, int h, int ms,
                          const char* tag, int& checks, int& fails) {
    const auto mean = enc.image_mean();
    const auto stdv = enc.image_std();
    const auto oracle = mv::run_preproc_patchify_oracle(rgb, w, h, mean.data(), stdv.data(), ms);
    const auto gpu = enc.preproc_rgb_gpu(rgb, w, h, ms);
    check_preproc_against_oracle(gpu, oracle, tag, w, h, ms, checks, fails);
}

int run_preproc_matrix(mv::MiniCpmOVisionEncoder& enc,
                       const std::array<std::vector<uint8_t>, kNumRes>& rgbs,
                       int& checks, int& fails) {
    const int start = fails;
    for (size_t i = 0; i < kNumRes; ++i) {
        for (int ms : {9, 1}) {
            run_gpu_preproc_case(enc, rgbs[i].data(), kResW[i], kResH[i], ms,
                                 kNamedRes[i].name, checks, fails);
        }
    }
    std::printf("SUITE preproc_matrix_5res_ms9_ms1: %s\n", fails == start ? "PASS" : "FAIL");
    return fails - start;
}

int run_edge_cases(mv::MiniCpmOVisionEncoder& enc,
                   const std::array<std::vector<uint8_t>, kNumRes>& rgbs,
                   int& checks, int& fails) {
    const int start = fails;
    struct EdgeCase { const char* name; int w; int h; int ms; uint32_t seed; };
    const EdgeCase edges[] = {
        {"identity_448x448_ms1",      448, 448, 1, 7001},
        {"refined_exact_896x896_ms4", 896, 896, 4, 7002},
        {"refined_exact_896x896_ms9", 896, 896, 9, 7003},
        {"axis_448x449_ms1",          448, 449, 1, 7004},
        {"axis_449x448_ms1",          449, 448, 1, 7005},
    };
    for (const auto& e : edges) {
        const auto rgb = make_synthetic_rgb(e.w, e.h, e.seed);
        const auto mean = enc.image_mean();
        const auto stdv = enc.image_std();
        const auto oracle = mv::run_preproc_patchify_oracle(rgb.data(), e.w, e.h, mean.data(), stdv.data(), e.ms);
        if (std::strcmp(e.name, "identity_448x448_ms1") == 0) {
            ++checks;
            if (oracle.plan.overview_w != e.w || oracle.plan.overview_h != e.h || !oracle.plan.slices.empty()) {
                ++fails;
                std::fprintf(stderr, "FAIL identity case did not produce identity overview: ov=%dx%d slices=%zu\n",
                             oracle.plan.overview_w, oracle.plan.overview_h, oracle.plan.slices.size());
            }
        }
        if (std::strncmp(e.name, "refined_exact_", 14) == 0) {
            ++checks;
            if (oracle.plan.refined_w != e.w || oracle.plan.refined_h != e.h || oracle.plan.slices.empty()) {
                ++fails;
                std::fprintf(stderr, "FAIL refined-exact case did not bypass refined resize: refined=%dx%d w=%d h=%d\n",
                             oracle.plan.refined_w, oracle.plan.refined_h, e.w, e.h);
            }
        }
        if (std::strncmp(e.name, "axis_", 5) == 0) {
            ++checks;
            const bool eq_w = (oracle.plan.overview_w == e.w);
            const bool eq_h = (oracle.plan.overview_h == e.h);
            if ((eq_w == eq_h) || !oracle.plan.slices.empty()) {
                ++fails;
                std::fprintf(stderr, "FAIL single-axis case did not resize exactly one axis: in=%dx%d ov=%dx%d slices=%zu\n",
                             e.w, e.h, oracle.plan.overview_w, oracle.plan.overview_h, oracle.plan.slices.size());
            }
        }
        const auto gpu = enc.preproc_rgb_gpu(rgb.data(), e.w, e.h, e.ms);
        check_preproc_against_oracle(gpu, oracle, e.name, e.w, e.h, e.ms, checks, fails);
    }

    // Repeat-call caching & geometry switching: 1080p -> 1080p (hit) -> 720p (miss) -> 448x448 -> 1080p -> 896x896.
    const int seq_ms = 9;
    struct SeqStep { const char* name; size_t idx; };
    const SeqStep seq[] = {
        {"1080p_first", 4}, {"1080p_repeat_cache_hit", 4}, {"720p_miss", 3},
        {"448x448", 0}, {"1080p_again", 4}, {"896x896", 2},
    };
    for (const auto& s : seq) {
        const auto& img = rgbs[s.idx];
        run_gpu_preproc_case(enc, img.data(), kNamedRes[s.idx].w, kNamedRes[s.idx].h, seq_ms,
                             s.name, checks, fails);
    }

    // VRAM stability across repeated 1080p and 720p calls (after warming both geometries once).
    (void)enc.preproc_rgb_gpu(rgbs[4].data(), kResW[4], kResH[4], 9);
    (void)enc.preproc_rgb_gpu(rgbs[3].data(), kResW[3], kResH[3], 9);
    const size_t vram_base = enc.vram_bytes();
    size_t vram_max = vram_base;
    for (int round = 0; round < 6; ++round) {
        (void)enc.preproc_rgb_gpu(rgbs[4].data(), kResW[4], kResH[4], 9);
        (void)enc.preproc_rgb_gpu(rgbs[3].data(), kResW[3], kResH[3], 9);
        vram_max = std::max(vram_max, enc.vram_bytes());
    }
    ++checks;
    if (vram_max != vram_base || enc.vram_bytes() != vram_base) {
        ++fails;
        std::fprintf(stderr, "FAIL vram_bytes() grew after warmup: base=%zu max=%zu final=%zu\n",
                     vram_base, vram_max, enc.vram_bytes());
    }
    std::printf("VRAM_STABILITY base_bytes=%zu max_bytes=%zu final_bytes=%zu\n",
                vram_base, vram_max, enc.vram_bytes());

    std::printf("SUITE edge_cases_and_cache: %s\n", fails == start ? "PASS" : "FAIL");
    return fails - start;
}

int run_encode_end_to_end_parity(mv::MiniCpmOVisionEncoder& enc,
                                 const std::array<std::vector<uint8_t>, kNumRes>& rgbs,
                                 int& checks, int& fails) {
    const int start = fails;
    for (bool fast : {false, true}) {
        const char* mode = fast ? "balanced" : "lossless";
        for (int ms : {9, 1}) {
            for (size_t r = 0; r < kNumRes; ++r) {
                const auto img = enc.encode_rgb(rgbs[r].data(), kResW[r], kResH[r], fast,
                                               /*keep_preproc=*/true, /*max_slice_nums=*/ms);
                for (size_t ci = 0; ci < img.chunks.size(); ++ci) {
                    const auto& ch = img.chunks[ci];
                    const auto unbatched = enc.encode_preproc_chunk(ch.preproc_rgb.data(), ch.nx, ch.ny, fast);
                    ++checks;
                    const bool fin = all_finite(ch.embd) && all_finite(unbatched);
                    const bool eq = fin && (ch.embd.size() == unbatched.size()) &&
                                    std::memcmp(ch.embd.data(), unbatched.data(),
                                                ch.embd.size() * sizeof(float)) == 0;
                    if (!eq) {
                        ++fails;
                        size_t diff = 0;
                        const size_t n = std::min(ch.embd.size(), unbatched.size());
                        while (diff < n && std::memcmp(&ch.embd[diff], &unbatched[diff], sizeof(float)) == 0) ++diff;
                        std::fprintf(stderr,
                                     "FAIL encode_rgb vs encode_preproc_chunk mode=%s res=%dx%d ms=%d chunk=%zu/%zu (%dx%d) "
                                     "fin=%d size=%zu/%zu first_diff=%zu\n",
                                     mode, kResW[r], kResH[r], ms, ci, img.chunks.size(), ch.nx, ch.ny,
                                     int(fin), ch.embd.size(), unbatched.size(), diff);
                    }
                }
            }
        }
    }
    std::printf("SUITE encode_end_to_end_parity: %s\n", fails == start ? "PASS" : "FAIL");
    return fails - start;
}

void run_latency_bench(mv::MiniCpmOVisionEncoder& enc, const std::vector<uint8_t>& rgb_1080p) {
    constexpr int W = 1920, H = 1080, MS = 9;

    // GPU preproc end-to-end (includes H2D upload + GPU preproc + D2H readback of patchified chunks).
    for (int i = 0; i < 3; ++i) {
        const auto warm = enc.preproc_rgb_gpu(rgb_1080p.data(), W, H, MS);
        (void)warm;
    }
    std::vector<double> gpu_samples;
    gpu_samples.reserve(15);
    for (int i = 0; i < 15; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto out = enc.preproc_rgb_gpu(rgb_1080p.data(), W, H, MS);
        const auto t1 = std::chrono::steady_clock::now();
        (void)out;
        gpu_samples.push_back(elapsed_ms(t0, t1));
    }
    const double gpu_med_ms = median(gpu_samples);

    // CPU golden oracle preproc + patchify latency (median of 5).
    const auto mean = enc.image_mean();
    const auto stdv = enc.image_std();
    std::vector<double> cpu_samples;
    cpu_samples.reserve(5);
    for (int i = 0; i < 5; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto out = mv::run_preproc_patchify_oracle(rgb_1080p.data(), W, H, mean.data(), stdv.data(), MS);
        const auto t1 = std::chrono::steady_clock::now();
        (void)out;
        cpu_samples.push_back(elapsed_ms(t0, t1));
    }
    const double cpu_med_ms = median(cpu_samples);

    // StageTimers from encode_rgb (shows preproc/patchify/index/vit stages as seen inside the encoder pipeline,
    // without a standalone D2H readback of the patchified buffer).
    constexpr int ENC_REPS = 15;
    int last_chunks = 0;
    std::vector<double> st_preproc, st_patchify, st_index, st_vit, st_io;
    st_preproc.reserve(ENC_REPS);
    st_patchify.reserve(ENC_REPS);
    st_index.reserve(ENC_REPS);
    st_vit.reserve(ENC_REPS);
    st_io.reserve(ENC_REPS);
    for (int i = 0; i < 3 + ENC_REPS; ++i) {
        mv::StageTimers timers{};
        const auto enc_img = enc.encode_rgb(rgb_1080p.data(), W, H, /*fast_fp16=*/false,
                                           /*keep_preproc=*/false, /*max_slice_nums=*/MS, &timers);
        (void)enc_img;
        if (i >= 3) {
            last_chunks = timers.chunks;
            st_preproc.push_back(timers.pil_bicubic_resize_slice_norm_ms);
            st_patchify.push_back(timers.patchify_hwc_ms);
            st_index.push_back(timers.index_upload_ms);
            st_vit.push_back(timers.vit_gpu_ms);
            st_io.push_back(timers.d2h_h2d_handoff_ms);
        }
    }

    std::printf("PREPROC_BENCH shape=1920x1080 ms=9 gpu_preproc_rgb_gpu_med_ms=%.3f (H2D+GPU_preproc+D2H_patchify, median of 15, warmup 3)\n",
                gpu_med_ms);
    std::printf("PREPROC_BENCH shape=1920x1080 ms=9 cpu_oracle_preproc_patchify_med_ms=%.3f (median of 5) speedup_vs_cpu=%.2fx\n",
                cpu_med_ms, cpu_med_ms / gpu_med_ms);
    std::printf("PREPROC_BENCH encode_rgb_StageTimers_med_ms lossless: preproc_resize_norm=%.3f patchify_hwc=%.3f index_upload=%.3f vit_gpu=%.3f io_handoff=%.3f (median of %d, warmup 3)\n",
                median(st_preproc), median(st_patchify), median(st_index),
                median(st_vit), median(st_io), ENC_REPS);
    std::printf("%s", mv::format_b70_prof_line([&]() {
                    mv::StageTimers t{};
                    t.pil_bicubic_resize_slice_norm_ms = median(st_preproc);
                    t.patchify_hwc_ms = median(st_patchify);
                    t.index_upload_ms = median(st_index);
                    t.vit_gpu_ms = median(st_vit);
                    t.d2h_h2d_handoff_ms = median(st_io);
                    t.chunks = last_chunks;
                    t.max_slice_nums = MS;
                    return t;
                }()).c_str());
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <MiniCPM-o-5_5-vision-F16.gguf>\n", argv[0]);
        return 2;
    }
    const std::string gguf_path = argv[1];
    sycl::device dev{sycl::gpu_selector_v};
    std::printf("DEVICE: %s | global_mem=%.1f GiB\n",
                dev.get_info<sycl::info::device::name>().c_str(),
                double(dev.get_info<sycl::info::device::global_mem_size>()) / (1024.0 * 1024.0 * 1024.0));

    b70::DeviceContext dc(dev, 0);
    mv::MiniCpmOVisionEncoder enc(dc, gguf_path);
    std::printf("LOADED: %s | proj=%d vram=%.1f MiB\n",
                gguf_path.c_str(), enc.proj_dim(), double(enc.vram_bytes()) / (1024.0 * 1024.0));

    std::array<std::vector<uint8_t>, kNumRes> rgbs;
    for (size_t i = 0; i < kNumRes; ++i) {
        rgbs[i] = make_synthetic_rgb(kResW[i], kResH[i], uint32_t(101 + 101 * i));
    }

    int checks = 0, fails = 0;
    try {
        run_preproc_matrix(enc, rgbs, checks, fails);
        run_edge_cases(enc, rgbs, checks, fails);
        run_encode_end_to_end_parity(enc, rgbs, checks, fails);
        run_latency_bench(enc, rgbs[4]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL exception: %s\n", e.what());
        ++checks;
        ++fails;
    }

    std::printf("PREPROC_GPU_PARITY_SUMMARY checks=%d fails=%d\n", checks, fails);
    std::fflush(stdout);
    return fails > 0 ? 1 : 0;
}
