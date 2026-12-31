// Decoupled Card-0 standalone parity & B=1/2/4/5/6 (capped at MAX_BATCH_CHUNKS=6; B=8 screened pre-cap) L2-thrash screen for MiniCPM-o 5.5 ViT batching (Wave 2A / W75M5H).
// Includes ONLY arcane/src/models/minicpmo_vision.hpp + std/SYCL headers (zero umbrella headers).
//
// Build:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -fno-fast-math -ffp-contract=off \
//        -Iarcane/include -Iarcane/src arcane/tests/test_minicpmo_vision_batch_gpu.cpp \
//        -o /tmp/w75m5gh/test_minicpmo_vision_batch_gpu
//
// Run (Card 0):
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 /tmp/w75m5gh/test_minicpmo_vision_batch_gpu /path/to/MiniCPM-o-5_5-vision-F16.gguf

#include "models/minicpmo_vision.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace mv = b70::minicpmo_vision;

static std::vector<uint8_t> make_synthetic_rgb(int w, int h, uint32_t seed) {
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

static bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b, size_t* first_diff = nullptr) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (first_diff) *first_diff = i;
            return false;
        }
    }
    return true;
}

static bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

static double median(std::vector<double> xs) {
    std::sort(xs.begin(), xs.end());
    const size_t n = xs.size();
    return (n % 2) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

static int run_parity_suite(mv::MiniCpmOVisionEncoder& enc) {
    struct Case { const char* name; int w; int h; uint32_t seed; };
    const Case cases[] = {
        {"1080p",   1920, 1080, 101},
        {"720p",    1280,  720, 202},
        {"896x896",  896,  896, 303},
        {"896x672",  896,  672, 404},
        {"448x448",  448,  448, 505},
    };
    int checks = 0, fails = 0;
    for (bool fast : {false, true}) {
        const char* mode = fast ? "balanced" : "lossless";
        for (const Case& c : cases) {
            const int case_fails_start = fails;
            const auto rgb = make_synthetic_rgb(c.w, c.h, c.seed);
            const auto batched = enc.encode_rgb(rgb.data(), c.w, c.h, fast, /*keep_preproc=*/true, /*max_slice_nums=*/9);
            for (size_t i = 0; i < batched.chunks.size(); ++i) {
                const auto& ch = batched.chunks[i];
                const auto unbatched = enc.encode_preproc_chunk(ch.preproc_rgb.data(), ch.nx, ch.ny, fast);
                ++checks;
                size_t diff_idx = 0;
                const bool fin = all_finite(ch.embd) && all_finite(unbatched);
                const bool eq = fin && vec_bit_equal(ch.embd, unbatched, &diff_idx);
                if (!eq) {
                    ++fails;
                    std::fprintf(stderr, "FAIL encode_rgb parity mode=%s case=%s chunk=%zu/%zu (%dx%d) fin=%d diff_idx=%zu\n",
                                 mode, c.name, i, batched.chunks.size(), ch.nx, ch.ny, int(fin), diff_idx);
                }
            }
            // Explicit B=2, 4 (and 8 if MAX_BATCH_CHUNKS >= 8) sub-batch parity on 1080p slices (all 448x448).
            if (std::strcmp(c.name, "1080p") == 0) {
                std::vector<const float*> slice_ptrs;
                std::vector<std::vector<float>> ref_slices;
                for (const auto& ch : batched.chunks) {
                    if (ch.is_slice) {
                        slice_ptrs.push_back(ch.preproc_rgb.data());
                        ref_slices.push_back(ch.embd);
                    }
                }
                for (int B : {2, 4, 8}) {
                    if (B > mv::MAX_BATCH_CHUNKS) continue;
                    if (int(slice_ptrs.size()) < B) continue;
                    std::vector<const float*> sub(slice_ptrs.begin(), slice_ptrs.begin() + B);
                    const auto outs = enc.encode_preproc_batch(sub, 448, 448, fast);
                    for (int b = 0; b < B; ++b) {
                        ++checks;
                        size_t diff_idx = 0;
                        if (!all_finite(outs[b]) || !vec_bit_equal(outs[b], ref_slices[b], &diff_idx)) {
                            ++fails;
                            std::fprintf(stderr, "FAIL explicit B=%d parity mode=%s b=%d diff_idx=%zu\n",
                                         B, mode, b, diff_idx);
                        }
                    }
                    // Attention isolation check: massively perturb chunk 1 pixels and assert chunk 0 is 0-ULP unchanged.
                    std::vector<float> perturbed(sub[1], sub[1] + size_t(448) * 448 * 3);
                    for (size_t k = 0; k < perturbed.size(); ++k) perturbed[k] = -perturbed[k] * 3.0f + 7.5f;
                    sub[1] = perturbed.data();
                    const auto outs_iso = enc.encode_preproc_batch(sub, 448, 448, fast);
                    ++checks;
                    size_t diff_idx = 0;
                    if (!vec_bit_equal(outs_iso[0], ref_slices[0], &diff_idx)) {
                        ++fails;
                        std::fprintf(stderr, "FAIL cross-chunk BLEED mode=%s B=%d diff_idx=%zu\n", mode, B, diff_idx);
                    }
                    ++checks;
                    if (vec_bit_equal(outs_iso[1], ref_slices[1])) {
                        ++fails;
                        std::fprintf(stderr, "FAIL perturbation had zero effect mode=%s B=%d\n", mode, B);
                    }
                }
            }
            std::printf("PARITY mode=%-8s case=%-8s chunks=%zu %s\n", mode, c.name, batched.chunks.size(),
                        fails == case_fails_start ? "ok" : "FAIL");
        }
    }
    std::printf("PARITY_SUMMARY checks=%d fails=%d\n", checks, fails);
    return fails;
}

static void run_batch_screen(mv::MiniCpmOVisionEncoder& enc) {
    struct BenchShape { const char* name; int nx; int ny; int total_chunks; };
    const BenchShape shapes[] = {
        {"1080p_slices_448x448", 448, 448, 8},
        {"720p_slices_504x392",  504, 392, 6},
        {"896x896_all_448x448",  448, 448, 5},
        {"896x672_all_504x392",  504, 392, 5},
        {"448x448_single",       448, 448, 1},
    };
    std::printf("\n=== CARD-0 B=1/2/4/5/6 L2-THRASH SCREEN (MAX_BATCH_CHUNKS=%d) ===\n", mv::MAX_BATCH_CHUNKS);
    for (bool fast : {true, false}) {
        const char* mode = fast ? "balanced" : "lossless";
        for (const BenchShape& sh : shapes) {
            const size_t n_floats = size_t(sh.nx) * size_t(sh.ny) * 3;
            std::vector<std::vector<float>> bufs(size_t(sh.total_chunks), std::vector<float>(n_floats));
            std::vector<const float*> ptrs(size_t(sh.total_chunks));
            for (int c = 0; c < sh.total_chunks; ++c) {
                for (size_t i = 0; i < n_floats; ++i)
                    bufs[c][i] = float((int((i * 13 + c * 97) % 251) - 125)) * 0.01f;
                ptrs[c] = bufs[c].data();
            }
            const int b_list[] = {1, 2, 4, 8};
            std::vector<int> bs;
            for (int B : b_list) {
                if (B <= mv::MAX_BATCH_CHUNKS && (B == 1 || B <= sh.total_chunks)) bs.push_back(B);
            }
            if (sh.total_chunks == 5 && 5 <= mv::MAX_BATCH_CHUNKS) bs.push_back(5);
            if (sh.total_chunks == 6 && 6 <= mv::MAX_BATCH_CHUNKS) bs.push_back(6);

            auto run_all = [&](int B, mv::StageTimers* t) {
                for (int off = 0; off < sh.total_chunks; off += B) {
                    const int cur = std::min(B, sh.total_chunks - off);
                    std::vector<const float*> sub(ptrs.begin() + off, ptrs.begin() + off + cur);
                    (void)enc.encode_preproc_batch(sub, sh.nx, sh.ny, fast, t);
                }
            };
            double b1_ms = 0.0;
            for (int B : bs) {
                // Warmup
                run_all(B, nullptr);
                std::vector<double> samples;
                mv::StageTimers tsum{};
                constexpr int REPS = 5;
                for (int r = 0; r < REPS; ++r) {
                    mv::StageTimers t{};
                    const auto t0 = std::chrono::steady_clock::now();
                    run_all(B, &t);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    samples.push_back(ms);
                    tsum.patchify_hwc_ms += t.patchify_hwc_ms;
                    tsum.index_upload_ms += t.index_upload_ms;
                    tsum.vit_gpu_ms += t.vit_gpu_ms;
                    tsum.d2h_h2d_handoff_ms += t.d2h_h2d_handoff_ms;
                }
                const double med = median(samples);
                if (B == 1) b1_ms = med;
                std::printf("BENCH mode=%-8s shape=%-20s chunks=%d B=%d total_ms=%7.3f ms_per_chunk=%6.3f vs_B1=%.3fx | patch=%.2f idx=%.2f vit_gpu=%.2f io=%.2f\n",
                            mode, sh.name, sh.total_chunks, B, med, med / sh.total_chunks, b1_ms / med,
                            tsum.patchify_hwc_ms / REPS, tsum.index_upload_ms / REPS,
                            tsum.vit_gpu_ms / REPS, tsum.d2h_h2d_handoff_ms / REPS);
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <MiniCPM-o-5_5-vision-F16.gguf> [--parity-only]\n", argv[0]);
        return 2;
    }
    const std::string gguf_path = argv[1];
    const bool parity_only = (argc >= 3 && std::strcmp(argv[2], "--parity-only") == 0);
    sycl::device dev{sycl::gpu_selector_v};
    std::printf("DEVICE: %s | global_mem=%.1f GiB\n",
                dev.get_info<sycl::info::device::name>().c_str(),
                double(dev.get_info<sycl::info::device::global_mem_size>()) / (1024.0 * 1024.0 * 1024.0));
    b70::DeviceContext dc(dev, 0);
    mv::MiniCpmOVisionEncoder enc(dc, gguf_path);
    std::printf("LOADED: %s | proj=%d vram=%.1f MiB\n",
                gguf_path.c_str(), enc.proj_dim(), double(enc.vram_bytes()) / (1024.0 * 1024.0));
    const int fails = run_parity_suite(enc);
    if (!parity_only && fails == 0) run_batch_screen(enc);
    return fails == 0 ? 0 : 1;
}
