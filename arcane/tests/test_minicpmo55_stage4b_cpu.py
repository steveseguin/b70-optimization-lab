#!/usr/bin/env python3
"""Wave-75M4B1 Track B: host-only CPU unit tests for MiniCPM-o 5.5 Stage 4B headers.

Zero GPU, zero SYCL, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
Headers covered:
  - arcane/src/models/minicpmo_canvas.hpp    (pure host Canvas M-RoPE planner)
  - arcane/src/models/minicpmo_tts.hpp       (CPU helpers guarded by B70_MINICPMO_CPU_ONLY)
  - arcane/src/models/minicpmo_token2mel.hpp (CPU helpers guarded by B70_MINICPMO_CPU_ONLY)
  - arcane/src/models/minicpmo_vocoder.hpp   (CPU sizing/RIFF helpers guarded by B70_MINICPMO_CPU_ONLY)

Run:
  python3 -B arcane/tests/test_minicpmo55_stage4b_cpu.py
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
MODELS_DIR = ARCANE / "src/models"
CANVAS_HPP = MODELS_DIR / "minicpmo_canvas.hpp"
TTS_HPP = MODELS_DIR / "minicpmo_tts.hpp"
T2M_HPP = MODELS_DIR / "minicpmo_token2mel.hpp"
VOC_HPP = MODELS_DIR / "minicpmo_vocoder.hpp"
GPU_HEADERS = (TTS_HPP, T2M_HPP, VOC_HPP)
ALL_HEADERS = (CANVAS_HPP, TTS_HPP, T2M_HPP, VOC_HPP)
CXX = os.environ.get("CXX_HOST", "g++")

FIX_DIR = Path("/mnt/fast-ai/ext/mco55-oracle-0f7114f0/tts_fixtures")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


PROBE_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minicpmo_canvas.hpp"
#include "minicpmo_tts.hpp"
#include "minicpmo_token2mel.hpp"
#include "minicpmo_vocoder.hpp"

namespace cm = b70::minicpmo_canvas;
namespace tt = b70::minicpmo_tts;
namespace t2m = b70::minicpmo_token2mel;
namespace vc = b70::minicpmo_vocoder;

#define CHECK(cond, msg) do { if (!(cond)) { throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " + (msg)); } } while (0)

static std::vector<float> read_f32(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((bool)f, "cannot open " + path);
    CHECK(f.tellg() == (std::streamsize)(n * sizeof(float)), "bad size for " + path);
    f.seekg(0);
    std::vector<float> out(n);
    CHECK((bool)f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(n * sizeof(float))), "short read " + path);
    return out;
}

static std::vector<int32_t> read_i32(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((bool)f, "cannot open " + path);
    CHECK(f.tellg() == (std::streamsize)(n * sizeof(int32_t)), "bad size for " + path);
    f.seekg(0);
    std::vector<int32_t> out(n);
    CHECK((bool)f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(n * sizeof(int32_t))), "short read " + path);
    return out;
}

static std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((bool)f, "cannot open " + path);
    const std::streamsize sz = f.tellg();
    CHECK(sz > 0, "empty file " + path);
    f.seekg(0);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    CHECK((bool)f.read(reinterpret_cast<char*>(out.data()), sz), "short read " + path);
    return out;
}

static int argmax_lowest(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
    }
    return best;
}

static void run_canvas_grid() {
    const auto g = cm::omni_llm_grid(63, 392, 504);
    CHECK(g.first == 7 && g.second == 9, "omni_llm_grid(63, 392, 504) must be (7, 9)");

    cm::CanvasMropePlanner planner(5);
    CHECK(planner.stream_pos() == 5, "initial stream_pos mismatch");
    auto a = planner.emit_linear(4);
    CHECK(a.size() == 16, "emit_linear(4) must emit [4,4]");
    for (int i = 0; i < 4; ++i) {
        const int32_t p = 5 + i;
        CHECK(a[i] == p && a[4 + i] == p && a[8 + i] == p, "t=h=w must advance linearly");
        CHECK(a[12 + i] == 0, "4th M-RoPE section must be pad0=0");
    }
    CHECK(planner.stream_pos() == 9, "stream_pos after emit_linear(4) must be 9");

    // Appending into an existing [4, N] buffer must preserve old rows and stay monotonic.
    planner.emit_linear(3, a);
    CHECK(a.size() == 28, "append emit_linear(3) size mismatch");
    CHECK(planner.stream_pos() == 12, "stream_pos after second emit_linear must be 12");
    for (int i = 0; i < 7; ++i) {
        const int32_t p = 5 + i;
        CHECK(a[i] == p && a[7 + i] == p && a[14 + i] == p, "appended t=h=w linearity");
        CHECK(a[21 + i] == 0, "appended pad0=0");
    }
    CHECK(planner.emit_linear(0).empty(), "emit_linear(0) must be empty");
    bool threw = false;
    try { planner.emit_linear(-1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "negative emit_linear must throw");
    std::printf("PASS canvas_grid\n");
}

static void run_tts_penalty() {
    constexpr int vocab = 128;
    const std::vector<int32_t> hist = {10, 10, 20, -1, 9999};  // 10 appears twice in last 5, 20 once
    std::vector<float> logits(vocab, 0.0f);
    logits[10] = 20.0f;
    logits[20] = -20.0f;
    logits[30] = 8.0f;    // not in history: untouched
    logits[40] = -8.0f;   // not in history: untouched
    tt::apply_repetition_penalty_tts(logits.data(), vocab, hist, /*window=*/16, /*penalty=*/1.05f);
    const float alpha2 = std::pow(1.05f, 2.0f);
    CHECK(std::fabs(logits[10] - 20.0f / alpha2) < 1e-5f, "positive logit must divide by pow(penalty, freq)");
    CHECK(std::fabs(logits[20] - (-20.0f * 1.05f)) < 1e-5f, "negative logit must multiply by pow(penalty, freq)");
    CHECK(logits[30] == 8.0f && logits[40] == -8.0f, "tokens outside history must not change");

    // Window truncation: only the last `window` entries count. Last 2 of {10,20,20} are {20,20}.
    std::vector<float> wlog(vocab, 0.0f);
    wlog[10] = 10.0f;
    wlog[20] = 10.0f;
    tt::apply_repetition_penalty_tts(wlog.data(), vocab, std::vector<int32_t>{10, 20, 20}, /*window=*/2, /*penalty=*/1.05f);
    CHECK(wlog[10] == 10.0f, "token outside last window must be unpenalized");
    CHECK(std::fabs(wlog[20] - 10.0f / alpha2) < 1e-5f, "token inside last window must be penalized with freq=2");

    // Window truncation boundary: last 3 of hist are {20,-1,9999} (10 falls outside window).
    std::vector<float> wlog2(vocab, 0.0f);
    wlog2[10] = 10.0f;
    tt::apply_repetition_penalty_tts(wlog2.data(), vocab, hist, /*window=*/3, /*penalty=*/1.05f);
    CHECK(wlog2[10] == 10.0f, "token 10 outside last window=3 must not be penalized");
    std::vector<float> wlog2b(vocab, 0.0f);
    wlog2b[10] = 10.0f;
    tt::apply_repetition_penalty_tts(wlog2b.data(), vocab, std::vector<int32_t>{10, 10, 20}, /*window=*/3, /*penalty=*/1.05f);
    CHECK(std::fabs(wlog2b[10] - 10.0f / std::pow(1.05f, 2.0f)) < 1e-5f, "window=3 of {10,10,20} has freq(10)=2");
    std::vector<float> wlog3(vocab, 0.0f);
    wlog3[10] = 10.0f;
    tt::apply_repetition_penalty_tts(wlog3.data(), vocab, std::vector<int32_t>{10, 10, 10}, 16, 1.05f);
    CHECK(std::fabs(wlog3[10] - 10.0f / std::pow(1.05f, 3.0f)) < 1e-5f, "freq=3 scaling");

    std::printf("PASS tts_penalty\n");
}

static void run_tts_min_new_tie() {
    const int vocab = tt::kCodeVocab;
    tt::TtsGenParams params;
    params.temperature = 0.0f;
    params.repetition_penalty = 1.05f;
    params.repetition_window = 16;
    params.min_new = 5;
    std::mt19937 rng(42);

    // EOS is highest raw logit; min_new masks it for step_t < 5.
    for (int step = 0; step < 5; ++step) {
        std::vector<float> logits(vocab, 0.0f);
        logits[tt::kEosCode] = 30.0f;
        logits[1234] = 12.0f;
        const int32_t sel = tt::sample_tts_token(logits.data(), vocab, step, params, {}, rng);
        CHECK(sel == 1234, "EOS must be masked to -inf for step_t < min_new");
    }
    // At step_t == min_new EOS is allowed again (no history penalty at step 0.. or empty history).
    {
        std::vector<float> logits(vocab, 0.0f);
        logits[tt::kEosCode] = 30.0f;
        logits[1234] = 12.0f;
        const int32_t sel = tt::sample_tts_token(logits.data(), vocab, 5, params, {}, rng);
        CHECK(sel == tt::kEosCode, "EOS must be unmasked at step_t == min_new");
    }

    // Greedy tie-break: strictly `>` in argmax keeps lowest token ID.
    {
        std::vector<float> logits(vocab, 0.0f);
        logits[77] = 15.0f;
        logits[42] = 15.0f;
        logits[300] = 15.0f;
        const int32_t sel = tt::sample_tts_token(logits.data(), vocab, 0, params, {}, rng);
        CHECK(sel == 42, "greedy tie-break must select lowest token ID");
    }
    // Non-finite handling: {NaN, 1.0f} greedy selects ID 1; NaN temp/penalty throw; all-(-inf) throws.
    {
        std::vector<float> two = { std::numeric_limits<float>::quiet_NaN(), 1.0f };
        CHECK(tt::sample_tts_token(two.data(), 2, 0, params, {}, rng) == 1,
              "greedy must skip NaN and select finite candidate");
        int throws = 0;
        tt::TtsGenParams bad_temp = params;
        bad_temp.temperature = std::numeric_limits<float>::quiet_NaN();
        try { (void)tt::sample_tts_token(two.data(), 2, 0, bad_temp, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
        std::vector<float> neg_inf(2, -std::numeric_limits<float>::infinity());
        try { (void)tt::sample_tts_token(neg_inf.data(), 2, 0, params, {}, rng); } catch (const std::runtime_error&) { ++throws; }
        std::vector<float> pen_test = { 1.0f, 2.0f };
        try { tt::apply_repetition_penalty_tts(pen_test.data(), 2, {0}, 16, 0.0f); } catch (const std::invalid_argument&) { ++throws; }
        try { tt::apply_repetition_penalty_tts(pen_test.data(), 2, {0}, 16, std::numeric_limits<float>::quiet_NaN()); } catch (const std::invalid_argument&) { ++throws; }
        CHECK(throws == 4, "invalid temperature/penalty/all-neg-inf logits must throw");
        // Stochastic sampling normalization check.
        tt::TtsGenParams stoc = params;
        stoc.temperature = 1.0f;
        stoc.min_new = 0;
        std::vector<float> s_logits = { 0.0f, 0.0f, -1000.0f };
        std::mt19937 s_rng(42);
        const int32_t sid = tt::sample_tts_token(s_logits.data(), 3, 0, stoc, {}, s_rng);
        CHECK(sid == 0 || sid == 1, "stochastic draw must pick finite probability support");
    }
    // Canvas negative/overflow/alias guards.
    {
        int cthrows = 0;
        cm::CanvasImageSpec neg;
        neg.valid = true; neg.thumb_tokens = 4; neg.thumb_h = -2; neg.thumb_w = 2;
        cm::CanvasMropePlanner cp(0);
        try { (void)cp.emit_image(neg); } catch (const std::invalid_argument&) { ++cthrows; }
        cm::CanvasImageSpec ov;
        ov.valid = true; ov.rows = 100000; ov.cols = 100000; ov.slice_tokens = 1;
        CHECK(ov.calculated_num_slices() == -1 && ov.calculated_num_tokens_rows() == -1,
              "overflowing CanvasImageSpec helpers must return -1");
        try { (void)cp.emit_image(ov); } catch (const std::overflow_error&) { ++cthrows; }
        try { cm::CanvasMropePlanner bad_p(-1); (void)bad_p; } catch (const std::invalid_argument&) { ++cthrows; }
        cm::CanvasMropePlanner near_max(std::numeric_limits<int>::max());
        try { (void)near_max.emit_linear(1); } catch (const std::overflow_error&) { ++cthrows; }
        CHECK(near_max.stream_pos() == std::numeric_limits<int>::max(), "failed emit_linear must not advance stream_pos");
        std::vector<int32_t> same;
        try { cp.emit_linear(1, same, same, same, same); } catch (const std::invalid_argument&) { ++cthrows; }
        std::vector<int32_t> bad_packed = { 0, 1 };
        try { cp.emit_linear(1, bad_packed); } catch (const std::invalid_argument&) { ++cthrows; }
        CHECK(cp.stream_pos() == 0, "failed append_packed must not advance stream_pos");
        CHECK(cm::omni_llm_grid(2000000000, 50000, 50000) == std::make_pair(0, 0),
              "omni_llm_grid must handle large dims without overflow");
        CHECK(cthrows == 6, "canvas negative/overflow/alias/bad-packed checks must throw");
    }
    std::printf("PASS tts_min_new_tie\n");
}

static void run_t2m_math() {
    const auto span = t2m::cosine_t_span(5);
    CHECK(span.size() == 6, "cosine_t_span(5) must have 6 entries");
    CHECK(span[0] == 0.0f, "cosine_t_span t[0] must be exactly 0");
    CHECK(span[5] == 1.0f, "cosine_t_span t[5] must be exactly 1");
    constexpr float pi = 3.14159265358979323846f;
    for (int i = 0; i <= 5; ++i) {
        const float expected = 1.0f - std::cos((float(i) / 5.0f) * (pi / 2.0f));
        CHECK(span[i] == expected, "cosine_t_span exact formula mismatch");
        if (i > 0) CHECK(span[i] >= span[i - 1], "cosine_t_span must be monotonic non-decreasing");
    }

    CHECK(t2m::infer_prompt_cache_steps(80) == 5, "infer_prompt_cache_steps(80) must be 5");
    t2m::validate_prompt_cache_att_planes(5, 640);
    int throws = 0;
    try { (void)t2m::infer_prompt_cache_steps(81); } catch (const std::invalid_argument&) { ++throws; }
    try { (void)t2m::infer_prompt_cache_steps(0); } catch (const std::invalid_argument&) { ++throws; }
    try { (void)t2m::infer_prompt_cache_steps(-16); } catch (const std::invalid_argument&) { ++throws; }
    try { t2m::validate_prompt_cache_att_planes(5, 639); } catch (const std::invalid_argument&) { ++throws; }
    try { t2m::validate_prompt_cache_att_planes(4, 640); } catch (const std::invalid_argument&) { ++throws; }
    try { t2m::validate_prompt_cache_att_planes(0, 0); } catch (const std::invalid_argument&) { ++throws; }
    CHECK(throws == 6, "all mismatched prompt-cache plane counts must throw");

    CHECK(t2m::cfg_combine(1.0f, 1.0f, 0.7f) == 1.0f, "cfg_combine(1,1,0.7) must be 1");
    CHECK(t2m::cfg_combine(2.0f, 1.0f, 0.7f) == 2.0f * 1.7f - 0.7f, "cfg_combine formula (2,1)");
    for (float m : {0.0f, -1.5f, 3.25f, 100.0f}) {
        for (float c : {0.5f, -2.0f, 7.0f}) {
            CHECK(t2m::cfg_combine(m, c, 0.7f) == 1.7f * m - 0.7f * c, "cfg_combine == 1.7*d_main - 0.7*d_cfg");
        }
    }

    CHECK(t2m::noise_canvas_frames(302) == 458, "noise_canvas_frames(302) must be 458");
    int othrows = 0;
    try { (void)t2m::noise_canvas_frames(std::numeric_limits<int>::max()); } catch (const std::invalid_argument&) { ++othrows; }
    try { (void)t2m::cosine_t_span(std::numeric_limits<int>::max()); } catch (const std::invalid_argument&) { ++othrows; }
    CHECK(othrows == 2, "overflowing token2mel helper args must throw");
    const auto n1 = t2m::make_noise_canvas(42, 458);
    const auto n2 = t2m::make_noise_canvas(42, 458);
    const auto n3 = t2m::make_noise_canvas(43, 458);
    CHECK(n1.size() == static_cast<size_t>(80 * 458), "noise canvas shape must be [80, 458]");
    CHECK(n1 == n2, "make_noise_canvas must be deterministic for identical seed");
    CHECK(n1 != n3, "different seed should produce a different noise canvas");
    for (float v : n1) CHECK(std::isfinite(v), "noise canvas values must be finite");
    // Verify exact time-major [T][80] slicing from channel-major [80][458] at offsets 302, 352, 402.
    for (auto [off, T] : {std::pair<int,int>{302, 50}, std::pair<int,int>{352, 50}, std::pair<int,int>{402, 56}}) {
        const auto w = t2m::noise_window(n1, 458, off, T);
        CHECK(w.size() == static_cast<size_t>(T * 80), "noise_window size mismatch");
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < 80; ++c)
                CHECK(w[size_t(t) * 80 + size_t(c)] == n1[size_t(c) * 458 + size_t(off + t)],
                      "noise_window layout/offset mismatch");
    }
    int wthrows = 0;
    try { (void)t2m::noise_window(n1, 458, 403, 56); } catch (const std::invalid_argument&) { ++wthrows; }
    CHECK(wthrows == 1, "overflowing noise_window must throw");

    std::printf("PASS t2m_math\n");
}

static void run_vocoder_schedule() {
    CHECK(vc::expected_pcm_samples(0, false) == 0, "zero non-final mel must emit 0 samples");
    CHECK(vc::expected_pcm_samples(1, false) == vc::kHop, "1-frame non-final mel must emit 480 samples");
    CHECK(vc::expected_pcm_samples(50, false) == 24000, "win0 PCM samples must be 24000");
    CHECK(vc::expected_pcm_samples(56, false) == 56 * vc::kHop, "max-frame non-final mel must emit 56*480 samples");
    CHECK(vc::expected_pcm_samples(0, true) == vc::kDelay * vc::kHop, "zero final flush must emit delay*480 samples");
    CHECK(vc::expected_pcm_samples(50, true) == 27840, "final PCM samples must be 27840");
    const int total = vc::expected_pcm_samples(50, false) + vc::expected_pcm_samples(50, false) +
                      vc::expected_pcm_samples(50, true);
    CHECK(total == 75840, "total PCM samples must be 75840");
    CHECK(vc::expected_pcm_samples(50, false) == 50 * vc::kHop, "non-final expected_pcm_samples == T*hop");
    CHECK(vc::expected_pcm_samples(50, true) == (50 + vc::kDelay) * vc::kHop, "final expected_pcm_samples == (T+delay)*hop");
    int throws = 0;
    try { (void)vc::expected_pcm_samples(-1, false); } catch (const std::invalid_argument&) { ++throws; }
    CHECK(throws == 1, "negative mel_frames must throw");
    // Atomic WAV writer symlink refusal.
#if !defined(_WIN32)
    const char* target = "/tmp/mco55_wav_sym_target.tmp";
    const char* linkp = "/tmp/mco55_wav_sym_link.tmp";
    std::remove(linkp); std::remove(target);
    std::FILE* tf = std::fopen(target, "wb");
    if (tf) { std::fclose(tf); }
    if (::symlink(target, linkp) == 0) {
        const float z[4] = {0.0f, 0.1f, -0.1f, 0.0f};
        CHECK(!vc::write_wav_24k_pcm16(linkp, z, 4), "write_wav_24k_pcm16 must refuse symlinks");
        ::unlink(linkp);
    }
    std::remove(target);
#endif
    std::printf("PASS vocoder_schedule (win0=24000 win1=24000 final=27840 total=75840)\n");
}

static void run_canvas_fixture(const std::string& dir) {
    const auto ref448 = read_i32(dir + "/canvas_pos_448.i32", 4 * 66);
    cm::CanvasMropePlanner p448(0);
    cm::CanvasImageSpec s448;
    s448.valid = true;
    s448.thumb_tokens = 64; s448.thumb_h = 8; s448.thumb_w = 8;
    s448.rows = 0; s448.cols = 0; s448.num_slices = 0;
    s448.slice_tokens = 0; s448.slice_h = 0; s448.slice_w = 0;
    s448.row_sep_len = 1; s448.num_tokens_rows = 66;
    const auto out448 = p448.emit_image(s448);
    CHECK(out448.size() == ref448.size(), "canvas_pos_448 shape mismatch");
    int mism448 = 0;
    for (size_t i = 0; i < out448.size(); ++i) if (out448[i] != ref448[i]) ++mism448;
    CHECK(p448.stream_pos() == 9, "stream_pos_final for 448 must be 9");
    CHECK(mism448 == 0, "canvas_pos_448 must be 100% bit-exact");

    const auto ref896 = read_i32(dir + "/canvas_pos_896.i32", 4 * 326);
    cm::CanvasMropePlanner p896(0);
    cm::CanvasImageSpec s896;
    s896.valid = true;
    s896.thumb_tokens = 63; s896.thumb_h = 7; s896.thumb_w = 9;
    s896.rows = 2; s896.cols = 2; s896.num_slices = 4;
    s896.slice_tokens = 63; s896.slice_h = 7; s896.slice_w = 9;
    s896.row_sep_len = 1; s896.num_tokens_rows = 326;
    const auto out896 = p896.emit_image(s896);
    CHECK(out896.size() == ref896.size(), "canvas_pos_896 shape mismatch");
    int mism896 = 0;
    for (size_t i = 0; i < out896.size(); ++i) if (out896[i] != ref896[i]) ++mism896;
    CHECK(p896.stream_pos() == 19, "stream_pos_final for 896 must be 19");
    CHECK(mism896 == 0, "canvas_pos_896 must be 100% bit-exact");

    std::printf("CANVAS_448_MISMATCHES=%d CANVAS_448_STREAM_POS=%d\n", mism448, p448.stream_pos());
    std::printf("CANVAS_896_MISMATCHES=%d CANVAS_896_STREAM_POS=%d\n", mism896, p896.stream_pos());
    std::printf("PASS canvas_fixture\n");
}

static void run_tts_fixture(const std::string& dir) {
    auto logits = read_f32(dir + "/tts_logits_step2.f32", tt::kCodeVocab);
    CHECK(argmax_lowest(logits) == 4299, "raw argmax of tts_logits_step2 must be 4299");

    tt::TtsGenParams params;
    params.min_new = 5;
    params.max_new = 26;
    params.temperature = 0.0f;
    params.repetition_penalty = 1.05f;
    params.repetition_window = 16;
    std::mt19937 rng(42);
    std::vector<float> work = logits;
    const std::vector<int32_t> recent = {3704, 4299};
    const int32_t sel = tt::sample_tts_token(work.data(), tt::kCodeVocab, /*step_t=*/2, params, recent, rng);

    // Also check direct penalty helper without sampling side effects.
    auto pen = logits;
    tt::apply_repetition_penalty_tts(pen.data(), tt::kCodeVocab, recent, 16, 1.05f);
    CHECK(argmax_lowest(pen) == 4218, "apply_repetition_penalty_tts alone must flip argmax to 4218");
    CHECK(sel == 4218, "sample_tts_token must select 4218 after repetition penalty");

    std::printf("TTS_STEP2_RAW_ARGMAX=4299 TTS_STEP2_SELECTED=%d\n", sel);
    std::printf("PASS tts_fixture\n");
}

static void run_wav_fixture(const std::string& dir) {
    const auto pcm = read_f32(dir + "/t2w_pcm_24k.f32", 75840);
    const auto ref_wav = read_bytes(dir + "/t2w_out_24k.wav");
    const auto wav = vc::encode_wav_24k_pcm16(pcm.data(), pcm.size());

    CHECK(ref_wav.size() == 151724, "oracle WAV byte size must be 151724");
    CHECK(wav.size() == ref_wav.size(), "encoded WAV size must equal oracle WAV size");
    CHECK(wav.size() == 44 + 2 * 75840, "encoded WAV must be 44-byte header + 2*N payload");
    // Independent header field verification.
    CHECK(std::memcmp(wav.data(), "RIFF", 4) == 0, "RIFF tag");
    CHECK(std::memcmp(wav.data() + 8, "WAVEfmt ", 8) == 0, "WAVEfmt tag");
    CHECK(std::memcmp(wav.data() + 36, "data", 4) == 0, "data tag");
    auto rd16 = [&](size_t off) { return uint16_t(wav[off] | (uint16_t(wav[off + 1]) << 8)); };
    auto rd32 = [&](size_t off) { return uint32_t(rd16(off)) | (uint32_t(rd16(off + 2)) << 16); };
    CHECK(rd32(4) == 36u + 2u * 75840u, "RIFF chunk size");
    CHECK(rd32(16) == 16 && rd16(20) == 1 && rd16(22) == 1, "PCM fmt fields");
    CHECK(rd32(24) == 24000 && rd32(28) == 48000 && rd16(32) == 2 && rd16(34) == 16, "WAV rate/align/bits");

    size_t mism_total = 0, mism_header = 0, mism_payload = 0;
    for (size_t i = 0; i < wav.size(); ++i) {
        if (wav[i] != ref_wav[i]) {
            ++mism_total;
            if (i < 44) ++mism_header; else ++mism_payload;
        }
    }
    std::printf("WAV_SIZE=%zu WAV_MISMATCHES=%zu WAV_HEADER_MISMATCHES=%zu WAV_PAYLOAD_MISMATCHES=%zu\n",
                wav.size(), mism_total, mism_header, mism_payload);
    CHECK(mism_total == 0, "encoded WAV must match t2w_out_24k.wav byte-for-byte");
    std::printf("PASS wav_fixture\n");
}

int main(int argc, char** argv) {
    try {
        CHECK(argc >= 2, "usage: probe <mode> [fix_dir]");
        const std::string mode = argv[1];
        if (mode == "canvas_grid") run_canvas_grid();
        else if (mode == "tts_penalty") run_tts_penalty();
        else if (mode == "tts_min_new_tie") run_tts_min_new_tie();
        else if (mode == "t2m_math") run_t2m_math();
        else if (mode == "vocoder_schedule") run_vocoder_schedule();
        else if (mode == "canvas_fixture") {
            CHECK(argc == 3, "canvas_fixture needs <fix_dir>");
            run_canvas_fixture(argv[2]);
        } else if (mode == "tts_fixture") {
            CHECK(argc == 3, "tts_fixture needs <fix_dir>");
            run_tts_fixture(argv[2]);
        } else if (mode == "wav_fixture") {
            CHECK(argc == 3, "wav_fixture needs <fix_dir>");
            run_wav_fixture(argv[2]);
        } else {
            throw std::runtime_error("unknown mode: " + mode);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PROBE FAIL: %s\n", e.what());
        return 1;
    }
}
"""


class Stage4BCPUHostTests(unittest.TestCase):
    _tmp = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage4b_cpu_")
        cls._tmpdir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._probe_exe = None
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    @classmethod
    def ensure_probe(cls) -> Path:
        if cls._probe_exe is not None:
            return cls._probe_exe
        src = cls._tmpdir / "stage4b_probe.cpp"
        exe = cls._tmpdir / "stage4b_probe"
        src.write_text(PROBE_SRC, encoding="utf-8")
        cmd = [
            CXX, "-std=c++17", "-O2",
            "-DB70_MINICPMO_CPU_ONLY",
            f"-I{ARCANE / 'include'}",
            f"-I{ARCANE / 'src/models'}",
            str(src), "-o", str(exe),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                raise AssertionError(
                    "host g++ CPU-only probe compile failed:\ncmd: " + " ".join(cmd) +
                    "\nstderr:\n" + proc.stderr[-8000:]
                )
        finally:
            # Remove probe source immediately; binary stays until tearDownClass.
            if src.exists():
                src.unlink()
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
        for hdr in ALL_HEADERS:
            with self.subTest(header=hdr.name):
                self.assertTrue(hdr.is_file(), f"missing header: {hdr}")
                raw = hdr.read_text(encoding="utf-8")
                clean = strip_comments(raw)
                self.assertEqual(len(re.findall(r"^[ \t]*#pragma[ \t]+once\b", raw, flags=re.M)), 1,
                                 f"{hdr.name} must have exactly one #pragma once directive")
                first_directive = next(
                    ln.strip() for ln in clean.splitlines() if ln.strip().startswith("#")
                )
                self.assertEqual(first_directive, "#pragma once",
                                 f"{hdr.name} #pragma once must be the first directive")
                self.assertIsNone(re.search(r"\bgetenv\s*\(", clean),
                                  f"{hdr.name} must not call getenv(")
                self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean),
                                  f"{hdr.name} must not call env_* helpers")
                self.assertIsNone(re.search(r"\bgrf_size\s*<\s*256\s*>", clean),
                                  f"{hdr.name} must not request grf_size<256>")
                if hdr in GPU_HEADERS:
                    self.assertIn("#ifndef B70_MINICPMO_CPU_ONLY", clean,
                                  f"{hdr.name} must guard its GPU section with #ifndef B70_MINICPMO_CPU_ONLY")
                    self.assertIn("#endif  // B70_MINICPMO_CPU_ONLY", raw,
                                  f"{hdr.name} must close the B70_MINICPMO_CPU_ONLY guard")
        # Token2Mel explicitly requests 128 GRFs; none of the 4 may request another grf_size value.
        clean_t2m = strip_comments(T2M_HPP.read_text(encoding="utf-8"))
        self.assertIn("grf_size<128>", clean_t2m.replace(" ", ""))
        for hdr in ALL_HEADERS:
            clean = strip_comments(hdr.read_text(encoding="utf-8"))
            for m in re.finditer(r"\bgrf_size\s*<\s*(\d+)\s*>", clean):
                self.assertEqual(m.group(1), "128", f"{hdr.name} uses non-128 grf_size<{m.group(1)}>")

    # ---- Unconditional pure-math / CPU helper checks --------------------------------------------
    def test_canvas_grid_and_linear(self):
        self.assertIn("PASS canvas_grid", self.run_probe("canvas_grid"))

    def test_tts_repetition_penalty_scaling(self):
        self.assertIn("PASS tts_penalty", self.run_probe("tts_penalty"))

    def test_tts_min_new_eos_mask_and_tiebreak(self):
        self.assertIn("PASS tts_min_new_tie", self.run_probe("tts_min_new_tie"))

    def test_token2mel_cpu_helpers(self):
        self.assertIn("PASS t2m_math", self.run_probe("t2m_math"))

    def test_vocoder_expected_pcm_schedule(self):
        self.assertIn("PASS vocoder_schedule", self.run_probe("vocoder_schedule"))

    # ---- Fixture-dependent checks (skip cleanly when oracle dir absent) -------------------------
    def test_canvas_mrope_448_and_896_bit_exact(self):
        files = [FIX_DIR / "canvas_pos_448.i32", FIX_DIR / "canvas_pos_896.i32"]
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            self.skipTest("missing oracle canvas fixtures: " + ", ".join(missing))
        out = self.run_probe("canvas_fixture", FIX_DIR)
        self.assertIn("CANVAS_448_MISMATCHES=0 CANVAS_448_STREAM_POS=9", out)
        self.assertIn("CANVAS_896_MISMATCHES=0 CANVAS_896_STREAM_POS=19", out)
        self.assertIn("PASS canvas_fixture", out)

    def test_tts_step2_logits_penalty_flip(self):
        f = FIX_DIR / "tts_logits_step2.f32"
        if not f.is_file():
            self.skipTest(f"missing oracle TTS logits fixture: {f}")
        out = self.run_probe("tts_fixture", FIX_DIR)
        self.assertIn("TTS_STEP2_RAW_ARGMAX=4299 TTS_STEP2_SELECTED=4218", out)
        self.assertIn("PASS tts_fixture", out)

    def test_wav_encode_matches_oracle_byte_for_byte(self):
        files = [FIX_DIR / "t2w_pcm_24k.f32", FIX_DIR / "t2w_out_24k.wav"]
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            self.skipTest("missing oracle WAV/PCM fixtures: " + ", ".join(missing))
        out = self.run_probe("wav_fixture", FIX_DIR)
        m = re.search(r"WAV_SIZE=(\d+) WAV_MISMATCHES=(\d+) WAV_HEADER_MISMATCHES=(\d+) WAV_PAYLOAD_MISMATCHES=(\d+)", out)
        self.assertIsNotNone(m, f"probe did not print WAV mismatch counts:\n{out}")
        self.assertEqual(int(m.group(1)), 151724)
        self.assertEqual(int(m.group(2)), 0, f"WAV byte mismatches found:\n{out}")
        self.assertIn("PASS wav_fixture", out)

    # ---- Wave-75M4B2 integration contract (static, host-only) ---------------------------------
    def test_w75m4b2_tap_header_interfaces(self):
        tap_hpp = MODELS_DIR / "qwen35_tap.hpp"
        self.assertTrue(tap_hpp.is_file())
        raw = tap_hpp.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        self.assertIsNone(re.search(r"\bsycl\b|sycl::", clean, flags=re.I), "qwen35_tap.hpp must stay SYCL-free")
        includes = re.findall(r"#\s*include\s*(\S+)", clean)
        self.assertEqual(includes, ["<cstddef>", "<cstdint>", "<stdexcept>", "<string>", "<vector>"])
        self.assertFalse(any("model_graph" in inc or "graph.hpp" in inc for inc in includes),
                         f"qwen35_tap.hpp must not include graph headers: {includes}")
        self.assertIsNone(re.search(r":\s*public\s+ModelGraph\b", clean))
        for err in ("NoTtsError", "NoToken2WavError", "NoDuplexError"):
            self.assertRegex(clean, rf"struct\s+{err}\s*:\s*std::runtime_error\b")
        for iface in ("Qwen35TtsInterface", "Qwen35DuplexInterface"):
            self.assertRegex(clean, rf"struct\s+{iface}\s*\{{")
        for method in ("tts_reset", "tts_synthesize_unit", "token2wav_feed_codes", "tts_write_wav_24k"):
            self.assertIn(method, clean)
        for method in ("snapshot_recurrent", "restore_recurrent_and_rewind", "set_canvas_mrope", "canvas_stream_pos"):
            self.assertIn(method, clean)

    def test_w75m4b2_tu_env_read_and_clear(self):
        tu = strip_comments((MODELS_DIR / "qwen35_tu.cpp").read_text(encoding="utf-8"))
        for var in ("B70_QWEN35_TTS_PATH", "B70_QWEN35_TOKEN2WAV_DIR"):
            with self.subTest(env=var):
                reads = [m.start() for m in re.finditer(rf"std::getenv\(\s*\"{var}\"\s*\)", tu)]
                clears = [m.start() for m in re.finditer(rf"clear_env_var\(\s*\"{var}\"\s*\)", tu)]
                self.assertTrue(reads, f"{var} not read via getenv in qwen35_tu.cpp")
                self.assertTrue(clears, f"{var} not cleared via clear_env_var in qwen35_tu.cpp")
                self.assertLess(reads[0], clears[0], f"{var} must be read before it is cleared")
        self.assertIn("attach_tts(", tu)
        self.assertIn("attach_token2wav(", tu)

    def test_w75m4b2_engine_flags_cap_and_serve_commands(self):
        eng = strip_comments((ARCANE / "tools/b70_engine.cpp").read_text(encoding="utf-8"))
        for flag in ('"--tts"', '"--token2wav"'):
            self.assertIn(flag, eng)
        for var in ("B70_QWEN35_TTS_PATH", "B70_QWEN35_TOKEN2WAV_DIR"):
            self.assertIn(var, eng)
        i = eng.index("@@CAP ")
        cap_block = eng[i:eng.index("@@READY", i)]
        for field in ("tts=%d", "token2wav=%d", "duplex=%d"):
            self.assertIn(field, cap_block)
        for cmd in ("SNAP", "REWIND", "CANVAS", "TTS_RESET", "TTS_UNIT", "TTS_CODES", "TTS_WAV"):
            self.assertIn(f'"{cmd}"', eng)
            self.assertIn(f"@@{cmd}", eng)

    def test_w75m4b2_graph_member_order_and_clean_untouched_files(self):
        graph = strip_comments((MODELS_DIR / "qwen35_graph.hpp").read_text(encoding="utf-8"))
        devs_m = re.search(r"\bdevs\s*;", graph)
        self.assertIsNotNone(devs_m, "devs member not found in qwen35_graph.hpp")
        positions = []
        for member in ("tts_", "token2mel_", "vocoder_"):
            matches = list(re.finditer(rf"std::unique_ptr<[^;=]+?>\s+{member}\s*;", graph))
            decls = [m.start() for m in matches if m.start() > devs_m.start()]
            self.assertEqual(len(decls), 1, f"expected one unique_ptr member declaration for {member}, got {decls}")
            positions.append(decls[0])
        self.assertEqual(positions, sorted(positions), "tts_, token2mel_, vocoder_ must be declared in order after devs")
        self.assertRegex(graph, r"\bbool\s+canvas_mrope_on_\s*=\s*false\s*;")

        repo = ARCANE.parent
        proc = subprocess.run(["git", "diff", "--name-only"], cwd=str(repo),
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        staged = subprocess.run(["git", "diff", "--name-only", "--cached"], cwd=str(repo),
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(staged.returncode, 0, staged.stderr)
        changed = set(proc.stdout.splitlines()) | set(staged.stdout.splitlines())
        self.assertNotIn("arcane/src/models/model_graph.hpp", changed)
        self.assertFalse(any(p.startswith("arcane/include/kernels/") for p in changed),
                         f"arcane/include/kernels/ must stay untouched: {sorted(changed)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
