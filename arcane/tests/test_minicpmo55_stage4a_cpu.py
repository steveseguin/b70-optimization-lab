#!/usr/bin/env python3
"""Wave-75M4A1 Track B: host-only CPU unit tests for MiniCPM-o 5.5 vision & audio encoder helpers.

Zero GPU, zero SYCL, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
  1. Static hygiene on minicpmo_vision.hpp and minicpmo_audio.hpp: exist, ZERO getenv(/env_* calls,
     request grf_size<128>, zero grf_size<256>.
  2. plan_slices: 448x448, 896x672, portrait 672x896, plus small and extreme aspect ratios.
  3. build_pos_indices: 32x32 and non-square 36x28 (all indices in [0, 4900)).
  4. build_window_and_ds_indices: window_idx/inv_window_idx exact inverse permutations on 32x32 & 36x28;
     vit_ds_idx and final_ds_idx cover their grid exactly once.
  5. pad_pcm_100ms (unconditional), load_wav_16k_mono_f32 and compute_log_mel_spectrogram vs aud_mel.f32
     using filters read directly from MiniCPM-o-5_5-audio-F16.gguf KV (skips cleanly if absent).
  6. slice_and_preprocess_rgb structural checks (unconditional) and parity vs vis_448_preproc_0.f32 /
     vis_896_preproc_0..4.f32 when /tmp/img_*.rgb and fixtures exist (max_abs < 1e-4).
"""
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
VISION_HPP = ARCANE / "src/models/minicpmo_vision.hpp"
AUDIO_HPP = ARCANE / "src/models/minicpmo_audio.hpp"
CXX = os.environ.get("CXX_HOST", "g++")

FIX_DIR = Path("/mnt/fast-ai/ext/mco55-oracle-0f7114f0/mm_fixtures")
WAV_PATH = Path("/mnt/fast-ai/ext/mco55-oracle-0f7114f0/mm_inputs/audio_speech.wav")
AUDIO_GGUF = Path("/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/audio/MiniCPM-o-5_5-audio-F16.gguf")
IMG448 = Path("/tmp/img_448.rgb")
IMG896 = Path("/tmp/img_896.rgb")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


GGUF_SIMPLE_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}


def read_audio_gguf_filters_and_mel_cfg(gguf_path: Path):
    """Read the `filters` F32 array KV and n_mel/n_fft scalar KVs from a GGUF file (pure stdlib)."""
    filters_bytes = None
    n_mel = None
    n_fft = None
    with open(gguf_path, "rb") as f:
        header = f.read(24)
        if len(header) != 24:
            raise AssertionError("truncated GGUF header")
        magic, _ver, _n_tensors, n_kv = struct.unpack("<4sIQQ", header)
        if magic != b"GGUF":
            raise AssertionError(f"bad GGUF magic in {gguf_path}: {magic!r}")
        for _ in range(n_kv):
            kl_raw = f.read(8)
            if len(kl_raw) != 8:
                raise AssertionError("truncated GGUF KV key length")
            kl = struct.unpack("<Q", kl_raw)[0]
            key = f.read(kl).decode("utf-8")
            vtype = struct.unpack("<I", f.read(4))[0]
            if vtype == 8:  # string
                sl = struct.unpack("<Q", f.read(8))[0]
                f.seek(sl, 1)
            elif vtype == 9:  # array
                et, cnt = struct.unpack("<IQ", f.read(12))
                if key == "filters" and et == 6:
                    filters_bytes = f.read(cnt * 4)
                    if len(filters_bytes) != cnt * 4:
                        raise AssertionError("short read on GGUF filters array")
                elif et in GGUF_SIMPLE_FMT:
                    f.seek(struct.calcsize(GGUF_SIMPLE_FMT[et]) * cnt, 1)
                elif et == 8:
                    for _ in range(cnt):
                        sl = struct.unpack("<Q", f.read(8))[0]
                        f.seek(sl, 1)
                else:
                    raise AssertionError(f"unsupported GGUF array elem type {et} on key {key}")
            elif vtype in GGUF_SIMPLE_FMT:
                fmt = GGUF_SIMPLE_FMT[vtype]
                val = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if key == "n_mel":
                    n_mel = int(val)
                elif key == "n_fft":
                    n_fft = int(val)
            else:
                raise AssertionError(f"unsupported GGUF KV type {vtype} on key {key}")
    if filters_bytes is None:
        raise AssertionError(f"GGUF {gguf_path} has no F32 'filters' KV")
    if n_mel is None or n_fft is None:
        raise AssertionError(f"GGUF {gguf_path} missing n_mel/n_fft KV")
    return filters_bytes, n_mel, n_fft


PROBE_SRC = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minicpmo_vision.hpp"
#include "minicpmo_audio.hpp"

namespace vm = b70::minicpmo_vision;
namespace am = b70::minicpmo_audio;

#define CHECK(cond, msg) do { if (!(cond)) { throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " + (msg)); } } while (0)

static std::vector<float> read_f32(const std::string& path, size_t expected_count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((bool)f, "cannot open f32 file " + path);
    const std::streamsize sz = f.tellg();
    CHECK(sz == (std::streamsize)(expected_count * sizeof(float)), "unexpected f32 byte size for " + path);
    f.seekg(0);
    std::vector<float> out(expected_count);
    CHECK((bool)f.read(reinterpret_cast<char*>(out.data()), sz), "short read on " + path);
    return out;
}

static std::vector<uint8_t> read_rgb(const std::string& path, size_t expected_bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((bool)f, "cannot open rgb file " + path);
    const std::streamsize sz = f.tellg();
    CHECK(sz == (std::streamsize)expected_bytes, "unexpected rgb byte size for " + path);
    f.seekg(0);
    std::vector<uint8_t> out(expected_bytes);
    CHECK((bool)f.read(reinterpret_cast<char*>(out.data()), sz), "short read on " + path);
    return out;
}

static void check_cover_once(const std::array<std::vector<int32_t>, 4>& arrs, int n_expected, const char* name) {
    std::vector<int> cnt(n_expected, 0);
    long total = 0;
    for (int q = 0; q < 4; ++q) {
        for (int32_t v : arrs[q]) {
            CHECK(v >= 0 && v < n_expected, std::string(name) + " index out of range");
            ++cnt[v];
            ++total;
        }
    }
    CHECK(total == n_expected, std::string(name) + " total element count mismatch");
    for (int i = 0; i < n_expected; ++i) {
        if (cnt[i] != 1) {
            throw std::runtime_error(std::string(name) + " does not cover index " + std::to_string(i) +
                                     " exactly once (count=" + std::to_string(cnt[i]) + ")");
        }
    }
}

static void check_no_overlap_and_positive(const vm::SlicePlan& p, const char* label) {
    CHECK(p.overview_w > 0 && p.overview_h > 0, std::string(label) + ": non-positive overview dims");
    CHECK(p.overview_w % 14 == 0 && p.overview_h % 14 == 0, std::string(label) + ": overview not patch-aligned");
    CHECK(p.grid_x >= 0 && p.grid_y >= 0, std::string(label) + ": negative grid");
    CHECK(p.slices.size() == (size_t)(p.grid_x * p.grid_y), std::string(label) + ": slices.size() != grid_x*grid_y");
    CHECK(p.slices.size() <= 9, std::string(label) + ": slices exceed default max_slice_nums=9");
    for (size_t i = 0; i < p.slices.size(); ++i) {
        const auto& a = p.slices[i];
        CHECK(a.w > 0 && a.h > 0 && a.x >= 0 && a.y >= 0, std::string(label) + ": invalid slice box");
        for (size_t j = i + 1; j < p.slices.size(); ++j) {
            const auto& b = p.slices[j];
            const bool overlap = (a.x < b.x + b.w) && (b.x < a.x + a.w) && (a.y < b.y + b.h) && (b.y < a.y + a.h);
            CHECK(!overlap, std::string(label) + ": overlapping slice boxes");
        }
    }
}

static void run_plan() {
    {
        auto p = vm::plan_slices(448, 448);
        CHECK(p.grid_x == 0 && p.grid_y == 0, "448x448 grid must be 0x0");
        CHECK(p.overview_w == 448 && p.overview_h == 448, "448x448 overview must be 448x448");
        CHECK(p.slices.empty(), "448x448 must have 0 slices");
    }
    {
        auto p = vm::plan_slices(896, 672);
        CHECK(p.grid_x == 2 && p.grid_y == 2, "896x672 grid must be 2x2");
        CHECK(p.slices.size() == 4, "896x672 must have 4 slices");
        CHECK(p.overview_w == 504 && p.overview_h == 392, "896x672 overview must be 504x392");
        check_no_overlap_and_positive(p, "896x672");
        for (const auto& s : p.slices) {
            CHECK(s.w == 504 && s.h == 392, "896x672 slice box must be 504x392");
        }
    }
    {
        auto p = vm::plan_slices(672, 896);
        CHECK(p.grid_x == 2 && p.grid_y == 2, "portrait 672x896 grid must be 2x2");
        CHECK(p.slices.size() == 4, "portrait 672x896 must have 4 slices");
        CHECK(p.overview_w == 392 && p.overview_h == 504, "portrait 672x896 overview must be 392x504");
        check_no_overlap_and_positive(p, "672x896");
        for (const auto& s : p.slices) {
            CHECK(s.w == 392 && s.h == 504, "672x896 slice box must be 392x504");
        }
    }

    // Small images (area <= 448*448): no slices, positive patch-aligned overview.
    const std::pair<int, int> smalls[] = {{224, 224}, {100, 100}, {56, 448}, {448, 56}, {14, 14}};
    for (const auto& wh : smalls) {
        auto p = vm::plan_slices(wh.first, wh.second);
        CHECK(p.grid_x == 0 && p.grid_y == 0 && p.slices.empty(), "small image must not slice");
        check_no_overlap_and_positive(p, "small");
    }

    // Extreme aspect ratios: general invariants only.
    const std::pair<int, int> extremes[] = {
        {896, 100}, {100, 896}, {2000, 200}, {200, 2000}, {3200, 320}, {320, 3200},
        {256, 1600}, {1600, 256}, {14, 3000}, {3000, 14}, {1500, 1500}, {63, 700},
    };
    for (const auto& wh : extremes) {
        auto p = vm::plan_slices(wh.first, wh.second);
        check_no_overlap_and_positive(p, "extreme");
        auto p4 = vm::plan_slices(wh.first, wh.second, 448, 14, 4);
        CHECK(p4.slices.size() <= 4, "max_slice_nums=4 cap violated");
    }
    std::printf("PASS plan_slices\n");
}

static void run_pos() {
    for (const auto& gh_gw : std::vector<std::pair<int, int>>{{32, 32}, {36, 28}}) {
        const int grid_w = gh_gw.first, grid_h = gh_gw.second;
        auto pos = vm::build_pos_indices(grid_w, grid_h);
        CHECK(pos.size() == (size_t)(grid_w * grid_h), "build_pos_indices size mismatch");
        for (int id = 0; id < grid_w * grid_h; ++id) {
            const int r = id / grid_w, c = id % grid_w;
            const int exp_h = (int)std::floor(70.0 * r / grid_h);
            const int exp_w = (int)std::floor(70.0 * c / grid_w);
            CHECK(pos[id] >= 0 && pos[id] < 4900, "pos index out of [0, 4900)");
            CHECK(pos[id] == exp_h * 70 + exp_w, "pos index formula mismatch");
        }
    }
    auto def_arg = vm::build_pos_indices(36, 28);
    auto exp_arg = vm::build_pos_indices(36, 28, 70);
    CHECK(def_arg == exp_arg, "pos_grid default must be 70");
    std::printf("PASS build_pos_indices\n");
}

static void run_window_ds() {
    for (const auto& wh : std::vector<std::pair<int, int>>{{32, 32}, {36, 28}}) {
        const int pos_w = wh.first, pos_h = wh.second;
        const int n = pos_w * pos_h;
        const int half_w = pos_w / 2, half_h = pos_h / 2;
        auto m = vm::build_window_and_ds_indices(pos_w, pos_h);

        CHECK(m.window_idx.size() == (size_t)n, "window_idx size != n_pos");
        CHECK(m.inv_window_idx.size() == (size_t)n, "inv_window_idx size != n_pos");

        std::vector<int> seen(n, 0);
        for (int i = 0; i < n; ++i) {
            const int v = m.window_idx[i];
            CHECK(v >= 0 && v < n, "window_idx entry out of range");
            ++seen[v];
        }
        for (int i = 0; i < n; ++i) {
            CHECK(seen[i] == 1, "window_idx not a permutation");
            CHECK(m.inv_window_idx[m.window_idx[i]] == i, "inv_window_idx[window_idx[i]] != i");
            CHECK(m.window_idx[m.inv_window_idx[i]] == i, "window_idx[inv_window_idx[i]] != i");
        }

        // Exact 2x2 window-major order (reference clip.cpp formula).
        int k = 0;
        for (int wi = 0; wi < half_h; ++wi) {
            for (int wj = 0; wj < half_w; ++wj) {
                CHECK(m.window_idx[k++] == (2 * wi) * pos_w + (2 * wj), "window_idx order (0,0)");
                CHECK(m.window_idx[k++] == (2 * wi) * pos_w + (2 * wj + 1), "window_idx order (0,1)");
                CHECK(m.window_idx[k++] == (2 * wi + 1) * pos_w + (2 * wj), "window_idx order (1,0)");
                CHECK(m.window_idx[k++] == (2 * wi + 1) * pos_w + (2 * wj + 1), "window_idx order (1,1)");
            }
        }

        // ViT merger 2x2 downsample indices: 4 quadrants covering [0, n) exactly once.
        const int offs_r[4] = {0, 0, 1, 1};
        const int offs_c[4] = {0, 1, 0, 1};
        check_cover_once(m.vit_ds_idx, n, "vit_ds_idx");
        for (int q = 0; q < 4; ++q) {
            CHECK(m.vit_ds_idx[q].size() == (size_t)(half_h * half_w), "vit_ds_idx[q] wrong size");
            for (int i = 0; i < half_h; ++i) {
                for (int j = 0; j < half_w; ++j) {
                    const int exp_v = (2 * i + offs_r[q]) * pos_w + (2 * j + offs_c[q]);
                    CHECK(m.vit_ds_idx[q][i * half_w + j] == exp_v, "vit_ds_idx formula mismatch");
                }
            }
        }

        // Final merger 2x2 downsample indices: 4 quadrants covering [0, half_h*half_w) once.
        const int mh = half_h, mw = half_w;
        check_cover_once(m.final_ds_idx, mh * mw, "final_ds_idx");
        for (int q = 0; q < 4; ++q) {
            CHECK(m.final_ds_idx[q].size() == (size_t)((mh / 2) * (mw / 2)), "final_ds_idx[q] wrong size");
            for (int i = 0; i < mh / 2; ++i) {
                for (int j = 0; j < mw / 2; ++j) {
                    const int exp_v = (2 * i + offs_r[q]) * mw + (2 * j + offs_c[q]);
                    CHECK(m.final_ds_idx[q][i * (mw / 2) + j] == exp_v, "final_ds_idx formula mismatch");
                }
            }
        }
    }
    std::printf("PASS build_window_and_ds_indices\n");
}

static void check_pad_case(size_t n, size_t expected_n) {
    std::vector<float> buf(n + 1, 0.375f);
    for (size_t i = 0; i < n; ++i) buf[i] = 0.1f + 0.001f * (float)(i % 500);
    auto out = am::pad_pcm_100ms(buf.data(), n);
    CHECK(out.size() == expected_n, "pad_pcm_100ms wrong padded size for n=" + std::to_string(n));
    for (size_t i = 0; i < n; ++i) CHECK(out[i] == buf[i], "pad_pcm_100ms modified prefix sample");
    for (size_t i = n; i < out.size(); ++i) CHECK(out[i] == 0.0f, "pad_pcm_100ms non-zero tail padding");
}

static void run_audio_pad() {
    check_pad_case(0, 1600);
    check_pad_case(1, 1600);
    check_pad_case(799, 1600);
    check_pad_case(1599, 1600);
    check_pad_case(1600, 1600);
    check_pad_case(1601, 3200);
    check_pad_case(3199, 3200);
    check_pad_case(3200, 3200);
    check_pad_case(64000, 64000);
    check_pad_case(64001, 65600);
    std::printf("PASS pad_pcm_100ms\n");
}

static void run_wav_check(const std::string& wav_path) {
    auto pcm = am::load_wav_16k_mono_f32(wav_path);
    CHECK(pcm.size() >= 16000, "decoded WAV shorter than 1s at 16kHz");
    float peak = 0.0f;
    for (float v : pcm) {
        CHECK(std::isfinite(v), "non-finite WAV sample");
        CHECK(std::fabs(v) <= 1.05f, "WAV sample outside [-1, 1]");
        peak = std::max(peak, std::fabs(v));
    }
    CHECK(peak > 0.01f, "decoded WAV appears silent");
    std::printf("PASS load_wav_16k_mono_f32 samples=%zu peak=%.4f\n", pcm.size(), peak);
}

static void run_audio_fixture(const std::string& wav_path, const std::string& filters_path,
                              const std::string& mel_ref_path) {
    run_wav_check(wav_path);
    auto pcm = am::load_wav_16k_mono_f32(wav_path);
    auto padded = am::pad_pcm_100ms(pcm.data(), pcm.size());
    CHECK(!padded.empty() && padded.size() % 1600 == 0, "padded PCM not a multiple of 1600 samples");

    const auto filters_vec = read_f32(filters_path, 80u * 201u);
    const auto ref_mel = read_f32(mel_ref_path, 80u * 400u);

    auto mel = am::compute_log_mel_spectrogram(padded.data(), padded.size(), filters_vec.data(), 80, 201, false);
    CHECK(mel.n_mel == 80, "mel.n_mel != 80");
    CHECK(mel.n_frames == 400, "mel.n_frames != 400 (expected 400 from oracle)");
    CHECK(mel.n_frames_org > 0 && mel.n_frames_org <= mel.n_frames, "mel.n_frames_org out of range");
    CHECK(mel.data.size() == (size_t)(mel.n_mel * mel.n_frames), "mel.data size mismatch");

    double max_abs = 0.0;
    for (size_t i = 0; i < mel.data.size(); ++i) {
        CHECK(std::isfinite(mel.data[i]), "non-finite value in computed log-mel");
        CHECK(std::isfinite(ref_mel[i]), "non-finite value in reference log-mel");
        max_abs = std::max(max_abs, std::fabs((double)mel.data[i] - (double)ref_mel[i]));
    }
    std::printf("AUDIO_MEL_MAX_ABS=%.9g\n", max_abs);
    std::fflush(stdout);
    CHECK(max_abs < 1e-4, "log-mel max_abs >= 1e-4 vs aud_mel.f32");
    std::printf("PASS compute_log_mel_spectrogram\n");
}

static void check_chunk_values(const vm::PreprocChunk& c) {
    CHECK(c.nx > 0 && c.ny > 0, "non-positive preproc chunk dims");
    CHECK(c.rgb_hwc.size() == (size_t)(c.nx * c.ny * 3), "preproc rgb_hwc wrong size");
    for (float v : c.rgb_hwc) {
        CHECK(std::isfinite(v), "non-finite preproc value");
        CHECK(v >= -1.0001f && v <= 1.0001f, "preproc value outside [-1, 1] for mean=std=0.5");
    }
}

static void run_preproc_struct() {
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float std_v[3] = {0.5f, 0.5f, 0.5f};
    {
        const int w = 448, h = 448;
        std::vector<uint8_t> rgb((size_t)w * h * 3);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < 3; ++c) rgb[((size_t)y * w + x) * 3 + c] = (uint8_t)((x * 2 + y * 5 + c * 37) & 255);
        auto chunks = vm::slice_and_preprocess_rgb(rgb.data(), w, h, vm::plan_slices(w, h), mean, std_v);
        CHECK(chunks.size() == 1, "448x448 preproc chunk count != 1");
        CHECK(chunks[0].nx == 448 && chunks[0].ny == 448 && !chunks[0].is_slice, "448 chunk flags/dims wrong");
        check_chunk_values(chunks[0]);
    }
    {
        const int w = 896, h = 672;
        std::vector<uint8_t> rgb((size_t)w * h * 3);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < 3; ++c) rgb[((size_t)y * w + x) * 3 + c] = (uint8_t)((x * 2 + y * 5 + c * 37) & 255);
        auto chunks = vm::slice_and_preprocess_rgb(rgb.data(), w, h, vm::plan_slices(w, h), mean, std_v);
        CHECK(chunks.size() == 5, "896x672 preproc chunk count != 5");
        CHECK(!chunks[0].is_slice, "preproc chunk 0 must be overview (is_slice=false)");
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i > 0) CHECK(chunks[i].is_slice, "preproc chunks 1..4 must have is_slice=true");
            CHECK(chunks[i].nx == 504 && chunks[i].ny == 392, "896x672 preproc chunk dims must be 504x392");
            check_chunk_values(chunks[i]);
        }
        CHECK(chunks[0].rgb_hwc != chunks[1].rgb_hwc, "overview and slice 0 preproc identical on non-uniform image");
        CHECK(chunks[1].rgb_hwc != chunks[2].rgb_hwc, "adjacent slices preproc identical on non-uniform image");
    }
    std::printf("PASS slice_and_preprocess_rgb structure\n");
}

static void run_preproc_fixture(const std::string& rgb_path, int w, int h, const std::string& fix_dir,
                                const std::string& tag, int n_chunks) {
    const auto rgb = read_rgb(rgb_path, (size_t)w * h * 3u);
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float std_v[3] = {0.5f, 0.5f, 0.5f};
    auto chunks = vm::slice_and_preprocess_rgb(rgb.data(), w, h, vm::plan_slices(w, h), mean, std_v);
    CHECK((int)chunks.size() == n_chunks, "preproc fixture chunk count mismatch for " + tag);
    for (int i = 0; i < n_chunks; ++i) {
        const auto ref = read_f32(fix_dir + "/" + tag + "_preproc_" + std::to_string(i) + ".f32",
                                  chunks[i].rgb_hwc.size());
        double max_abs = 0.0;
        for (size_t k = 0; k < ref.size(); ++k) {
            CHECK(std::isfinite(chunks[i].rgb_hwc[k]), "non-finite preproc fixture value");
            CHECK(std::isfinite(ref[k]), "non-finite reference preproc value");
            max_abs = std::max(max_abs, std::fabs((double)chunks[i].rgb_hwc[k] - (double)ref[k]));
        }
        std::printf("PREPROC_MAX_ABS_%d=%.9g\n", i, max_abs);
        CHECK(max_abs < 1e-4, "preproc max_abs >= 1e-4 on " + tag + " chunk " + std::to_string(i));
    }
    std::printf("PASS preproc_fixture %s\n", tag.c_str());
}

static void write_wav_bytes(const std::string& path, const std::vector<uint8_t>& fmt_payload,
                            const std::vector<uint8_t>& data_payload) {
    auto push32 = [](std::vector<uint8_t>& v, uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(uint8_t((x >> (8 * i)) & 0xffu));
    };
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'R','I','F','F'});
    push32(buf, 0);
    buf.insert(buf.end(), {'W','A','V','E','f','m','t',' '});
    push32(buf, uint32_t(fmt_payload.size()));
    buf.insert(buf.end(), fmt_payload.begin(), fmt_payload.end());
    if (fmt_payload.size() & 1u) buf.push_back(0);
    buf.insert(buf.end(), {'d','a','t','a'});
    push32(buf, uint32_t(data_payload.size()));
    buf.insert(buf.end(), data_payload.begin(), data_payload.end());
    if (data_payload.size() & 1u) buf.push_back(0);
    const uint32_t riff_sz = uint32_t(buf.size() - 8);
    for (int i = 0; i < 4; ++i) buf[4 + i] = uint8_t((riff_sz >> (8 * i)) & 0xffu);
    std::ofstream f(path, std::ios::binary);
    CHECK(bool(f), "failed to write synthetic WAV");
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
}

static bool throws_invalid(const std::function<void()>& fn) {
    try { fn(); return false; } catch (const std::invalid_argument&) { return true; }
}

static void run_edge_rejections(const std::string& tmp_dir) {
    // 1. Short mel n_samples < 160 yields n_frames == 0 and n_frames_org == 0
    std::vector<float> filters(80u * 201u, 0.0f);
    std::vector<float> short_pcm(100u, 0.0f);
    auto m0 = am::compute_log_mel_spectrogram(short_pcm.data(), short_pcm.size(), filters.data(), 80, 201, false);
    CHECK(m0.n_frames == 0 && m0.n_frames_org == 0 && m0.data.empty(), "short mel must have 0 frames & n_frames_org");

    // 2. Non-positive normalization std rejected
    std::vector<uint8_t> rgb(16u * 16u * 3u, 128);
    auto plan = vm::plan_slices(16, 16);
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float neg_std[3] = {0.5f, -0.5f, 0.5f};
    CHECK(throws_invalid([&] { (void)vm::slice_and_preprocess_rgb(rgb.data(), 16, 16, plan, mean, neg_std); }),
          "negative std_v must throw");

    // 3. 48 kHz WAV rejected (no silent unfiltered aliasing)
    auto make_fmt = [](uint16_t tag, uint16_t ch, uint32_t sr, uint16_t ba, uint16_t bps) {
        std::vector<uint8_t> f(16, 0);
        auto w16 = [&](size_t o, uint16_t x) { f[o] = x & 0xffu; f[o+1] = (x >> 8) & 0xffu; };
        auto w32 = [&](size_t o, uint32_t x) { for (int i = 0; i < 4; ++i) f[o+i] = (x >> (8*i)) & 0xffu; };
        w16(0, tag); w16(2, ch); w32(4, sr); w32(8, sr * ba); w16(12, ba); w16(14, bps);
        return f;
    };
    const std::string p48 = tmp_dir + "/sr48.wav";
    write_wav_bytes(p48, make_fmt(1, 1, 48000, 2, 16), std::vector<uint8_t>(32, 0));
    CHECK(throws_invalid([&] { (void)am::load_wav_16k_mono_f32(p48); }), "48 kHz WAV must throw");

    // 4. Malformed extensible GUID rejected
    auto fext = make_fmt(0xfffeu, 1, 16000, 2, 16);
    fext.resize(40, 0);
    fext[16] = 22; fext[24] = 1; // wrong GUID tail (all zeros)
    const std::string pext = tmp_dir + "/bad_ext.wav";
    write_wav_bytes(pext, fext, std::vector<uint8_t>(32, 0));
    CHECK(throws_invalid([&] { (void)am::load_wav_16k_mono_f32(pext); }), "bad extensible GUID must throw");

    // 5. Non-finite float32 WAV rejected
    const std::string pnan = tmp_dir + "/nan_f32.wav";
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> dnan(4, 0);
    std::memcpy(dnan.data(), &nan_v, 4);
    write_wav_bytes(pnan, make_fmt(3, 1, 16000, 4, 32), dnan);
    CHECK(throws_invalid([&] { (void)am::load_wav_16k_mono_f32(pnan); }), "NaN float32 WAV must throw");

    // 6. Sample-count limit enforced before allocation
    const std::string pbig = tmp_dir + "/cap.wav";
    write_wav_bytes(pbig, make_fmt(1, 1, 16000, 2, 16), std::vector<uint8_t>(200, 0));
    CHECK(throws_invalid([&] { (void)am::load_wav_16k_mono_f32(pbig, 50); }), "WAV exceeding max_samples must throw");

    std::printf("PASS edge_rejections\n");
}

int main(int argc, char** argv) {
    try {
        CHECK(argc >= 2, "missing probe mode");
        const std::string mode = argv[1];
        if (mode == "plan") run_plan();
        else if (mode == "pos") run_pos();
        else if (mode == "window_ds") run_window_ds();
        else if (mode == "audio_pad") run_audio_pad();
        else if (mode == "edge_rejections") { CHECK(argc == 3, "edge_rejections needs <tmp_dir>"); run_edge_rejections(argv[2]); }
        else if (mode == "wav_check") { CHECK(argc == 3, "wav_check needs <wav>"); run_wav_check(argv[2]); }
        else if (mode == "audio_fixture") {
            CHECK(argc == 5, "audio_fixture needs <wav> <filters_bin> <aud_mel>");
            run_audio_fixture(argv[2], argv[3], argv[4]);
        } else if (mode == "preproc_struct") run_preproc_struct();
        else if (mode == "preproc_fixture") {
            CHECK(argc == 8, "preproc_fixture needs <rgb> <w> <h> <fix_dir> <tag> <n_chunks>");
            run_preproc_fixture(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), argv[5], argv[6], std::stoi(argv[7]));
        } else {
            throw std::runtime_error("unknown probe mode: " + mode);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PROBE FAIL: %s\n", e.what());
        return 1;
    }
}
"""


class Stage4ACPUHostTests(unittest.TestCase):
    _tmp = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage4a_cpu_")
        cls._tmpdir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    @classmethod
    def ensure_probe(cls) -> Path:
        if cls._probe_exe is not None:
            return cls._probe_exe
        src = cls._tmpdir / "stage4a_probe.cpp"
        exe = cls._tmpdir / "stage4a_probe"
        src.write_text(PROBE_SRC, encoding="utf-8")
        cmd = [
            CXX, "-std=c++20", "-O2", "-pthread",
            "-DB70_MINICPMO_CPU_ONLY",
            f"-I{ARCANE / 'src/models'}",
            f"-I{ARCANE / 'include'}",
            str(src), "-o", str(exe),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise AssertionError(
                "host g++ CPU-only probe compile failed:\ncmd: " + " ".join(cmd) +
                "\nstderr:\n" + proc.stderr[-8000:]
            )
        cls._probe_exe = exe
        return exe

    def run_probe(self, *args):
        exe = self.ensure_probe()
        proc = subprocess.run([str(exe), *[str(a) for a in args]],
                              capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0,
                         msg=f"probe {args} failed (rc={proc.returncode}):\n"
                             f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        return proc.stdout

    # ---- Static hygiene (pure Python, no compiler needed) --------------------------------------
    def test_headers_static_hygiene(self):
        for hdr in (VISION_HPP, AUDIO_HPP):
            with self.subTest(header=hdr.name):
                self.assertTrue(hdr.is_file(), f"missing header: {hdr}")
                raw = hdr.read_text(encoding="utf-8")
                clean = strip_comments(raw)
                self.assertIsNone(re.search(r"\b(?:std::)?getenv\s*\(", clean),
                                  f"{hdr.name} calls getenv(")
                self.assertIsNone(re.search(r"\benv_[A-Za-z0-9_]*\s*\(", clean),
                                  f"{hdr.name} calls an env_*() helper")
                self.assertRegex(clean, r"\bgrf_size\s*<\s*128\s*>",
                                 f"{hdr.name} must request grf_size<128>")
                self.assertIsNone(re.search(r"\bgrf_size\s*<\s*256\s*>", clean),
                                  f"{hdr.name} must not request grf_size<256>")
                self.assertIn("B70_MINICPMO_CPU_ONLY", raw,
                              f"{hdr.name} must guard CPU-only helpers with B70_MINICPMO_CPU_ONLY")

    # ---- Unconditional pure-math checks ---------------------------------------------------------
    def test_plan_slices(self):
        self.run_probe("plan")

    def test_build_pos_indices(self):
        self.run_probe("pos")

    def test_build_window_and_ds_indices(self):
        self.run_probe("window_ds")

    def test_pad_pcm_100ms(self):
        self.run_probe("audio_pad")

    def test_slice_and_preprocess_structure(self):
        self.run_probe("preproc_struct")

    # ---- Fixture-dependent checks (skip cleanly when absent) ------------------------------------
    def test_load_wav_16k_mono_f32(self):
        if not WAV_PATH.is_file():
            self.skipTest(f"audio WAV fixture absent: {WAV_PATH}")
        out = self.run_probe("wav_check", WAV_PATH)
        self.assertIn("PASS load_wav_16k_mono_f32", out)

    def test_log_mel_spectrogram_vs_fixture(self):
        missing = [str(p) for p in (WAV_PATH, AUDIO_GGUF, FIX_DIR / "aud_mel.f32") if not p.is_file()]
        if missing:
            self.skipTest("missing audio fixture/model files: " + ", ".join(missing))
        filters_bytes, n_mel, n_fft = read_audio_gguf_filters_and_mel_cfg(AUDIO_GGUF)
        self.assertEqual(len(filters_bytes), 80 * 201 * 4,
                         "GGUF filters KV must be 80*201 float32 elements")
        if n_mel is not None:
            self.assertEqual(n_mel, 80)
        if n_fft is not None:
            self.assertEqual(n_fft, 201)
        filters_bin = self._tmpdir / "filters_80x201.f32"
        filters_bin.write_bytes(filters_bytes)
        out = self.run_probe("audio_fixture", WAV_PATH, filters_bin, FIX_DIR / "aud_mel.f32")
        m = re.search(r"AUDIO_MEL_MAX_ABS=([0-9.eE+-]+)", out)
        self.assertIsNotNone(m, f"probe did not print AUDIO_MEL_MAX_ABS:\n{out}")
        self.assertLess(float(m.group(1)), 1e-4)

    def test_slice_and_preprocess_448_vs_fixture(self):
        paths = [IMG448, FIX_DIR / "vis_448_preproc_0.f32"]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            self.skipTest("missing 448 fixture files: " + ", ".join(missing))
        out = self.run_probe("preproc_fixture", IMG448, 448, 448, FIX_DIR, "vis_448", 1)
        m = re.search(r"PREPROC_MAX_ABS_0=([0-9.eE+-]+)", out)
        self.assertIsNotNone(m, f"probe missing PREPROC_MAX_ABS_0:\n{out}")
        self.assertLess(float(m.group(1)), 1e-4)

    def test_slice_and_preprocess_896_vs_fixture(self):
        paths = [IMG896] + [FIX_DIR / f"vis_896_preproc_{i}.f32" for i in range(5)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            self.skipTest("missing 896 fixture files: " + ", ".join(missing))
        out = self.run_probe("preproc_fixture", IMG896, 896, 672, FIX_DIR, "vis_896", 5)
        for i in range(5):
            m = re.search(rf"PREPROC_MAX_ABS_{i}=([0-9.eE+-]+)", out)
            self.assertIsNotNone(m, f"probe missing PREPROC_MAX_ABS_{i}:\n{out}")
            self.assertLess(float(m.group(1)), 1e-4)

    def test_edge_rejections_and_boundaries(self):
        with tempfile.TemporaryDirectory(prefix="mco55_edge_") as d:
            out = self.run_probe("edge_rejections", d)
        self.assertIn("PASS edge_rejections", out)


if __name__ == "__main__":
    unittest.main()
