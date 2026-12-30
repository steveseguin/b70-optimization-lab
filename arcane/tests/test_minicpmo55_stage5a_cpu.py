#!/usr/bin/env python3
"""Wave-75M5A Stage 5A Track B: host-only CPU hygiene/unit tests for MiniCPM-o 5.5 TTS Talker.

Zero GPU, zero SYCL runtime, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
Covers arcane/src/models/minicpmo_tts.hpp:
  - Post-Wave-75M5A static kernel-hygiene contract (no env reads, dead scratch offsets removed,
    reqd_sub_group_size(16), no grf_size<256>, kCodeVocab=6562, decoupled GPU public API intact).
  - build_condition_cpu_ref (end_of_turn true/false, n_text=0, special-row placement, invalid IDs).
  - sample_tts_token & apply_repetition_penalty_tts (greedy tie-break, min_new EOS mask, window
    frequency scaling on positive/negative logits, seeded stochastic determinism, NaN/Inf rejection).
  - Oracle fixture shape/byte checks and step-2 repetition-penalty flip when fixtures are present.

Does not depend on /tmp/test_w75m5a_tts_gpu.cpp and never touches GPUs or writes build files into the repo.

Run:
  python3 -B arcane/tests/test_minicpmo55_stage5a_cpu.py
"""
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
REPO = ARCANE.parent
TTS_HPP = ARCANE / "src/models/minicpmo_tts.hpp"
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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "minicpmo_tts.hpp"

namespace tt = b70::minicpmo_tts;

#define CHECK(cond, msg) do { if (!(cond)) { throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " + (msg)); } } while (0)

static uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = int((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static float half_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x03ffu;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mantissa & 0x0400u) == 0) { mantissa <<= 1; --e; }
            mantissa &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static void fill_emb_row(std::vector<uint16_t>& emb, int id) {
    for (int j = 0; j < tt::kHidden; ++j) {
        const float v = float((id * 13 + j * 7) % 29 - 14) * 0.0625f;
        emb[static_cast<size_t>(id) * tt::kHidden + j] = f32_to_f16(v);
    }
}

static std::vector<float> ref_condition(
        const std::vector<int32_t>& ids, const std::vector<float>& hidden, int n_text, bool eot,
        const std::vector<uint16_t>& emb, size_t emb_vocab,
        const std::vector<uint16_t>& w1, const std::vector<float>& b1,
        const std::vector<uint16_t>& w2, const std::vector<float>& b2) {
    std::vector<float> out;
    for (int t = 0; t < n_text; ++t) {
        std::vector<float> l1(tt::kHidden);
        for (int j = 0; j < tt::kHidden; ++j) {
            double acc = b1[j];
            for (int i = 0; i < tt::kLlmHidden; ++i)
                acc += double(hidden[static_cast<size_t>(t) * tt::kLlmHidden + i]) *
                       double(half_to_f32(w1[static_cast<size_t>(j) * tt::kLlmHidden + i]));
            l1[j] = acc > 0.0 ? float(acc) : 0.0f;
        }
        std::vector<float> proj(tt::kHidden);
        double norm_sq = 0.0;
        for (int j = 0; j < tt::kHidden; ++j) {
            double acc = b2[j];
            for (int i = 0; i < tt::kHidden; ++i)
                acc += double(l1[i]) * double(half_to_f32(w2[static_cast<size_t>(j) * tt::kHidden + i]));
            proj[j] = float(acc);
            norm_sq += double(proj[j]) * double(proj[j]);
        }
        const double norm = std::sqrt(norm_sq + double(tt::kProjL2Eps));
        const int32_t id = ids[static_cast<size_t>(t)];
        for (int j = 0; j < tt::kHidden; ++j) {
            const float e = half_to_f32(emb[static_cast<size_t>(id) * tt::kHidden + j]);
            out.push_back((norm > 0.0 ? float(double(proj[j]) / norm) : 1.0f / std::sqrt(float(tt::kHidden))) + e);
        }
    }
    auto push_emb = [&](int32_t id) {
        for (int j = 0; j < tt::kHidden; ++j)
            out.push_back(half_to_f32(emb[static_cast<size_t>(id) * tt::kHidden + j]));
    };
    if (eot) push_emb(tt::kTtsEosId);
    push_emb(tt::kTtsBosId);
    (void)emb_vocab;
    return out;
}

static void run_condition_ref() {
    const size_t vocab = static_cast<size_t>(tt::kTextVocab);
    std::vector<uint16_t> emb(vocab * tt::kHidden, 0);
    const std::vector<int> used_ids = {3, 7, 55, 512, 10001, tt::kTtsEosId, tt::kTtsBosId};
    for (int id : used_ids) fill_emb_row(emb, id);

    std::vector<uint16_t> w1(static_cast<size_t>(tt::kHidden) * tt::kLlmHidden);
    std::vector<uint16_t> w2(static_cast<size_t>(tt::kHidden) * tt::kHidden);
    for (size_t i = 0; i < w1.size(); ++i)
        w1[i] = f32_to_f16(float(int((i * 17u + 3u) % 13u) - 6) * 0.015625f);  // multiples of 1/64, exact fp16
    for (size_t i = 0; i < w2.size(); ++i)
        w2[i] = f32_to_f16(float(int((i * 11u + 5u) % 11u) - 5) * 0.03125f);   // multiples of 1/32, exact fp16
    std::vector<float> b1(tt::kHidden), b2(tt::kHidden);
    for (int j = 0; j < tt::kHidden; ++j) {
        b1[j] = float((j * 5) % 7 - 3) * 0.125f;
        b2[j] = float((j * 3) % 5 - 2) * 0.0625f;
    }

    const int max_n = 4;
    std::vector<float> hidden(static_cast<size_t>(max_n) * tt::kLlmHidden);
    for (int t = 0; t < max_n; ++t)
        for (int i = 0; i < tt::kLlmHidden; ++i)
            hidden[static_cast<size_t>(t) * tt::kLlmHidden + i] = float(((t * 37 + i * 11) % 29) - 14) * 0.25f;

    // 1) end_of_turn = true, n_text = 4
    {
        std::vector<int32_t> ids = {3, 55, 10001, 512};
        std::vector<float> out;
        tt::build_condition_cpu_ref(ids.data(), hidden.data(), 4, true,
                                    emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out);
        const auto ref = ref_condition(ids, hidden, 4, true, emb, vocab, w1, b1, w2, b2);
        CHECK(out.size() == 6u * tt::kHidden, "eot=true n_text=4 must produce 6 rows");
        double max_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(std::isfinite(out[i]), "non-finite condition output");
            const double d = std::fabs(double(out[i]) - double(ref[i]));
            if (d > max_abs) max_abs = d;
            dot += double(out[i]) * double(ref[i]);
            ng += double(out[i]) * double(out[i]);
            nr += double(ref[i]) * double(ref[i]);
        }
        const double cosine = dot / (std::sqrt(ng) * std::sqrt(nr));
        CHECK(max_abs < 1e-3 && cosine >= 0.999999, "build_condition_cpu_ref mismatch vs independent reference");
        // Text rows equal L2-normalized projection plus token embedding.
        for (int t = 0; t < 4; ++t) {
            double ns = 0.0;
            for (int j = 0; j < tt::kHidden; ++j) {
                const double diff = double(out[static_cast<size_t>(t) * tt::kHidden + j]) -
                                    double(half_to_f32(emb[static_cast<size_t>(ids[t]) * tt::kHidden + j]));
                ns += diff * diff;
            }
            CHECK(std::fabs(ns - 1.0) < 1e-4, "text row must be unit L2 norm added to embedding");
        }
        // Last two rows are exactly eos (248101) then bos (248100) embeddings.
        for (int j = 0; j < tt::kHidden; ++j) {
            CHECK(out[static_cast<size_t>(4) * tt::kHidden + j] ==
                  half_to_f32(emb[static_cast<size_t>(tt::kTtsEosId) * tt::kHidden + j]), "row 4 must be tts_eos");
            CHECK(out[static_cast<size_t>(5) * tt::kHidden + j] ==
                  half_to_f32(emb[static_cast<size_t>(tt::kTtsBosId) * tt::kHidden + j]), "row 5 must be tts_bos");
        }
    }

    // 2) end_of_turn = false, n_text = 3 -> 4 rows, only bos appended
    {
        std::vector<int32_t> ids = {7, 3, 10001};
        std::vector<float> out;
        tt::build_condition_cpu_ref(ids.data(), hidden.data(), 3, false,
                                    emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out);
        CHECK(out.size() == 4u * tt::kHidden, "eot=false n_text=3 must produce 4 rows");
        for (int j = 0; j < tt::kHidden; ++j)
            CHECK(out[static_cast<size_t>(3) * tt::kHidden + j] ==
                  half_to_f32(emb[static_cast<size_t>(tt::kTtsBosId) * tt::kHidden + j]), "row 3 must be tts_bos");
        // Last bos row is exact; bos must not duplicate an eos row at the end.
        bool row3_is_eos = true;
        for (int j = 0; j < tt::kHidden; ++j)
            if (out[static_cast<size_t>(3) * tt::kHidden + j] !=
                half_to_f32(emb[static_cast<size_t>(tt::kTtsEosId) * tt::kHidden + j])) row3_is_eos = false;
        CHECK(!row3_is_eos, "eot=false must omit <|tts_eos|>");
    }

    // 3) n_text = 0 with nullptr inputs (both end_of_turn values)
    {
        std::vector<float> out_t, out_f;
        tt::build_condition_cpu_ref(nullptr, nullptr, 0, true,
                                    emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out_t);
        tt::build_condition_cpu_ref(nullptr, nullptr, 0, false,
                                    emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out_f);
        CHECK(out_t.size() == 2u * tt::kHidden, "n_text=0 eot=true must be 2 rows");
        CHECK(out_f.size() == 1u * tt::kHidden, "n_text=0 eot=false must be 1 row");
        for (int j = 0; j < tt::kHidden; ++j) {
            CHECK(out_t[j] == half_to_f32(emb[static_cast<size_t>(tt::kTtsEosId) * tt::kHidden + j]), "n_text=0 eot=true row0 eos");
            CHECK(out_t[tt::kHidden + j] == half_to_f32(emb[static_cast<size_t>(tt::kTtsBosId) * tt::kHidden + j]), "n_text=0 eot=true row1 bos");
            CHECK(out_f[j] == half_to_f32(emb[static_cast<size_t>(tt::kTtsBosId) * tt::kHidden + j]), "n_text=0 eot=false row0 bos");
        }
    }

    // 4) Invalid token IDs / sizes / vocab bounds must throw
    {
        std::vector<float> out;
        int throws = 0;
        std::vector<int32_t> bad_neg = {-1};
        try { tt::build_condition_cpu_ref(bad_neg.data(), hidden.data(), 1, true, emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::out_of_range&) { ++throws; }
        std::vector<int32_t> bad_hi = {static_cast<int32_t>(vocab)};
        try { tt::build_condition_cpu_ref(bad_hi.data(), hidden.data(), 1, false, emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::out_of_range&) { ++throws; }
        std::vector<int32_t> ok_ids = {3};
        try { tt::build_condition_cpu_ref(ok_ids.data(), hidden.data(), -1, true, emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::invalid_argument&) { ++throws; }
        try { tt::build_condition_cpu_ref(nullptr, hidden.data(), 1, true, emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::invalid_argument&) { ++throws; }
        try { tt::build_condition_cpu_ref(nullptr, nullptr, 1, false, emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::invalid_argument&) { ++throws; }
        // Special token IDs outside emb_text_vocab throw std::out_of_range.
        try { tt::build_condition_cpu_ref(nullptr, nullptr, 0, true, emb.data(), 100, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::out_of_range&) { ++throws; }
        try { tt::build_condition_cpu_ref(nullptr, nullptr, 0, false, emb.data(), 100, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::out_of_range&) { ++throws; }
        CHECK(throws == 7, "invalid condition inputs must throw 7 times, got " + std::to_string(throws));
    }

    std::printf("PASS condition_ref\n");
}

static void run_sampling() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    // --- Repetition penalty scaling & window frequency ----------------------
    {
        const int vocab = 256;
        std::vector<float> logits(vocab, 0.0f);
        logits[10] = 20.0f;
        logits[11] = 12.0f;
        logits[20] = -20.0f;
        logits[21] = -8.0f;
        logits[30] = 8.0f;
        logits[40] = -8.0f;
        // History: 10 twice, 11 once, 20 three times, plus invalid IDs ignored; 21 outside window=5?
        // Last 5 of {10, 10, 11, -1, 20, 20, 300, 20, 21} with window=5 -> {20, 300, 20, 21, ...} carefully chosen below.
        const std::vector<int32_t> hist = {10, 10, 11, -1, 20, 20, -999, 20};
        // window=6 covers {11, -1, 20, 20, -999, 20}: freq(10)=0, freq(11)=1, freq(20)=3.
        tt::apply_repetition_penalty_tts(logits.data(), vocab, hist, 6, 1.05f);
        const float a1 = std::pow(1.05f, 1.0f);
        const float a3 = std::pow(1.05f, 3.0f);
        CHECK(logits[10] == 20.0f, "token 10 outside window=6 must not be penalized");
        CHECK(std::fabs(logits[11] - 12.0f / a1) < 1e-5f, "positive logit freq=1 divides by alpha");
        CHECK(std::fabs(logits[20] - (-20.0f * a3)) < 1e-4f, "negative logit freq=3 multiplies by alpha^3");
        CHECK(logits[21] == -8.0f && logits[30] == 8.0f && logits[40] == -8.0f, "untouched logits unchanged");

        // Both signs with repeated frequency: positive / alpha^2, negative * alpha^2.
        std::vector<float> l2(64, 0.0f);
        l2[5] = 9.0f; l2[6] = -9.0f;
        tt::apply_repetition_penalty_tts(l2.data(), 64, {5, 6, 5, 6}, 16, 1.2f);
        const float alpha2 = std::pow(1.2f, 2.0f);
        CHECK(std::fabs(l2[5] - 9.0f / alpha2) < 1e-5f, "freq=2 positive scaling");
        CHECK(std::fabs(l2[6] - (-9.0f * alpha2)) < 1e-5f, "freq=2 negative scaling");

        // No-op cases: penalty=1.0, window<=0, empty history, null logits.
        std::vector<float> noop = l2;
        tt::apply_repetition_penalty_tts(noop.data(), 64, {5, 6}, 16, 1.0f);
        CHECK(noop == l2, "penalty=1.0 must be exact identity");
        tt::apply_repetition_penalty_tts(noop.data(), 64, {5, 6}, 0, 1.5f);
        tt::apply_repetition_penalty_tts(noop.data(), 64, {5, 6}, -3, 1.5f);
        tt::apply_repetition_penalty_tts(noop.data(), 64, {}, 16, 1.5f);
        tt::apply_repetition_penalty_tts(nullptr, 64, {5}, 16, 1.5f);
        tt::apply_repetition_penalty_tts(noop.data(), 0, {5}, 16, 1.5f);
        CHECK(noop == l2, "window<=0 / empty history must leave logits unchanged");

        // Invalid penalties and overflow throw.
        int pthrows = 0;
        for (float bad : {0.0f, -1.0f, nan_v, inf_v, -inf_v}) {
            std::vector<float> tmp = {1.0f, 2.0f};
            try { tt::apply_repetition_penalty_tts(tmp.data(), 2, {0}, 16, bad); } catch (const std::invalid_argument&) { ++pthrows; }
        }
        {
            std::vector<float> tmp(64, 1.0f);
            try { tt::apply_repetition_penalty_tts(tmp.data(), 64, {5, 5}, 16, 1e30f); } catch (const std::range_error&) { ++pthrows; }
        }
        CHECK(pthrows == 6, "bad penalties (5) + factor overflow (1) must throw 6, got " + std::to_string(pthrows));
    }

    // --- Greedy tie-break, min_new EOS mask, step_t>0 penalty ----------------
    {
        tt::TtsGenParams params;
        params.max_new = 26;
        params.min_new = 5;
        params.temperature = 0.0f;
        params.repetition_penalty = 1.05f;
        params.repetition_window = 16;
        params.seed = 42;
        std::mt19937 rng(42);

        // Tie-break retains lowest ID.
        {
            std::vector<float> logits(tt::kCodeVocab, 0.0f);
            logits[300] = 9.0f; logits[42] = 9.0f; logits[77] = 9.0f;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 0, params, {}, rng) == 42,
                  "greedy tie must select lowest token ID");
        }
        // min_new masks EOS to -inf for t < min_new and allows at t == min_new and min_new=0.
        for (int t = 0; t < 5; ++t) {
            std::vector<float> logits(tt::kCodeVocab, 0.0f);
            logits[tt::kEosCode] = 50.0f;
            logits[1234] = 12.0f;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, t, params, {}, rng) == 1234,
                  "EOS must be masked for step_t < min_new");
        }
        {
            std::vector<float> logits(tt::kCodeVocab, 0.0f);
            logits[tt::kEosCode] = 50.0f; logits[1234] = 12.0f;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 5, params, {}, rng) == tt::kEosCode,
                  "EOS must be selectable at step_t == min_new");
            tt::TtsGenParams p0 = params; p0.min_new = 0;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 0, p0, {}, rng) == tt::kEosCode,
                  "min_new=0 must not mask EOS at t=0");
        }
        // Penalty is skipped at step_t == 0 even with non-empty unit_codes, applied at step_t > 0.
        {
            std::vector<float> logits(tt::kCodeVocab, 0.0f);
            logits[4218] = 14.0f;  // history code -> penalized at t>0, untouched at t==0
            logits[4299] = 13.7f;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 0, params, {4218}, rng) == 4218,
                  "t=0 must skip repetition penalty");
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 1, params, {4218, 4218}, rng) == 4299,
                  "t>0 repetition penalty must flip argmax to 4299");
        }
    }

    // --- NaN / Inf rejection & handling -------------------------------------
    {
        tt::TtsGenParams params;
        params.temperature = 0.0f;
        params.min_new = 0;
        params.repetition_penalty = 1.05f;
        params.repetition_window = 16;
        std::mt19937 rng(7);
        int throws = 0;

        // Greedy skips NaN when a finite candidate exists; throws when none finite.
        {
            std::vector<float> l = {nan_v, 1.0f};
            CHECK(tt::sample_tts_token(l.data(), 2, 0, params, {}, rng) == 1, "greedy skips NaN");
        }
        {
            std::vector<float> all_nan(4, nan_v);
            try { (void)tt::sample_tts_token(all_nan.data(), 4, 0, params, {}, rng); } catch (const std::runtime_error&) { ++throws; }
            std::vector<float> all_ninf(4, -inf_v);
            try { (void)tt::sample_tts_token(all_ninf.data(), 4, 0, params, {}, rng); } catch (const std::runtime_error&) { ++throws; }
        }
        // Non-finite temperature always throws std::invalid_argument.
        for (float bt : {nan_v, inf_v, -inf_v}) {
            tt::TtsGenParams bad = params; bad.temperature = bt;
            std::vector<float> l = {1.0f, 2.0f};
            try { (void)tt::sample_tts_token(l.data(), 2, 0, bad, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
        }
        // Stochastic rejects NaN and +Inf logits (including overflowed scaled logits), throws when all masked.
        {
            tt::TtsGenParams stoc = params; stoc.temperature = 0.8f;
            for (float bad_logit : {nan_v, inf_v}) {
                std::vector<float> l = {1.0f, bad_logit, 0.5f};
                try { (void)tt::sample_tts_token(l.data(), 3, 0, stoc, {}, rng); } catch (const std::runtime_error&) { ++throws; }
            }
            std::vector<float> huge = {3.0e38f, 1.0f};
            tt::TtsGenParams tiny = stoc; tiny.temperature = 1e-20f;
            try { (void)tt::sample_tts_token(huge.data(), 2, 0, tiny, {}, rng); } catch (const std::runtime_error&) { ++throws; }
            std::vector<float> masked = {-inf_v, -inf_v};
            try { (void)tt::sample_tts_token(masked.data(), 2, 0, stoc, {}, rng); } catch (const std::runtime_error&) { ++throws; }
            // Stochastic never picks -inf masked EOS over 64 draws.
            std::vector<float> with_neg_inf = {1.0f, -inf_v, 0.5f, -inf_v};
            for (int i = 0; i < 64; ++i) {
                auto copy = with_neg_inf;
                const int32_t s = tt::sample_tts_token(copy.data(), 4, 0, stoc, {}, rng);
                CHECK(s == 0 || s == 2, "stochastic sampling must never select -inf logit");
            }
        }
        // Bad repetition penalty at step_t > 0 and null/zero-vocab logits throw invalid_argument.
        {
            tt::TtsGenParams bad_pen = params; bad_pen.repetition_penalty = nan_v;
            std::vector<float> l = {1.0f, 2.0f};
            try { (void)tt::sample_tts_token(l.data(), 2, 1, bad_pen, {0}, rng); } catch (const std::invalid_argument&) { ++throws; }
            bad_pen.repetition_penalty = -2.0f;
            try { (void)tt::sample_tts_token(l.data(), 2, 1, bad_pen, {0}, rng); } catch (const std::invalid_argument&) { ++throws; }
            try { (void)tt::sample_tts_token(nullptr, 2, 0, params, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
            try { (void)tt::sample_tts_token(l.data(), 0, 0, params, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
        }
        CHECK(throws == 13, "expected 13 NaN/Inf/arg exception checks, got " + std::to_string(throws));
    }

    // --- Seeded stochastic determinism --------------------------------------
    {
        tt::TtsGenParams stoc;
        stoc.temperature = 0.9f;
        stoc.min_new = 0;
        stoc.repetition_penalty = 1.05f;
        stoc.repetition_window = 16;
        stoc.seed = 42;
        std::mt19937 r1(42), r2(42), r3(987654321u);
        const float base[4] = {1.0f, 1.15f, 0.85f, 0.7f};
        std::vector<int32_t> seq1, seq2, seq3;
        bool all_finite = true;
        for (int i = 0; i < 128; ++i) {
            std::vector<float> a(4, 0.0f), b(4, 0.0f), c(4, 0.0f);
            std::copy(base, base + 4, a.data());
            std::copy(base, base + 4, b.data());
            std::copy(base, base + 4, c.data());
            seq1.push_back(tt::sample_tts_token(a.data(), 4, 0, stoc, {}, r1));
            seq2.push_back(tt::sample_tts_token(b.data(), 4, 0, stoc, {}, r2));
            seq3.push_back(tt::sample_tts_token(c.data(), 4, 0, stoc, {}, r3));
            for (float v : a) if (!std::isfinite(v)) all_finite = false;
        }
        CHECK(all_finite, "stochastic temperature scaling must keep finite logits finite");
        CHECK(seq1 == seq2, "same mt19937 seed must give identical sampled token sequence");
        CHECK(seq1 != seq3, "different mt19937 seed should give a different sampled sequence here");
        bool multi_support = false;
        for (int32_t s : seq1) if (s != seq1[0]) multi_support = true;
        CHECK(multi_support, "stochastic draws must exercise more than one token");
    }

    std::printf("PASS sampling\n");
}

static std::vector<uint8_t> read_exact_bytes(const std::string& path, size_t expected) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((bool)f, "cannot open " + path);
    CHECK(f.tellg() == static_cast<std::streamsize>(expected), "bad byte size for " + path);
    f.seekg(0);
    std::vector<uint8_t> buf(expected);
    CHECK((bool)f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected)), "short read " + path);
    return buf;
}

static void run_fixture(const std::string& dir) {
    // Exact byte sizes from tts_oracle_summary.json / fixture layout.
    read_exact_bytes(dir + "/tts_text_ids.i32", 11 * 4);
    read_exact_bytes(dir + "/tts_thinker_emb.f32", 11 * 2048 * 4);
    read_exact_bytes(dir + "/tts_cond.f32", 13 * 768 * 4);
    read_exact_bytes(dir + "/tts_codes.i32", 75 * 4);
    for (int s = 0; s < 5; ++s)
        read_exact_bytes(dir + "/tts_logits_step" + std::to_string(s) + ".f32", 6562 * 4);

    std::vector<uint8_t> raw = read_exact_bytes(dir + "/tts_logits_step2.f32", 6562 * 4);
    std::vector<float> logits(6562);
    std::memcpy(logits.data(), raw.data(), 6562 * sizeof(float));
    int raw_top = 0;
    for (int i = 1; i < 6562; ++i) if (logits[i] > logits[raw_top]) raw_top = i;
    CHECK(raw_top == 4299, "tts_logits_step2 raw argmax must be 4299");

    tt::TtsGenParams params;
    params.min_new = 5;
    params.max_new = 26;
    params.temperature = 0.0f;
    params.repetition_penalty = 1.05f;
    params.repetition_window = 16;
    std::mt19937 rng(42);
    std::vector<float> work = logits;
    const int32_t sel = tt::sample_tts_token(work.data(), 6562, 2, params, {3704, 4299}, rng);
    CHECK(sel == 4218, "step2 selected token after repetition penalty must be 4218");

    std::printf("TTS_FIXTURE_BYTES_OK=1 STEP2_RAW_ARGMAX=%d STEP2_SELECTED=%d\n", raw_top, sel);
    std::printf("PASS fixture\n");
}

int main(int argc, char** argv) {
    try {
        CHECK(argc >= 2, "usage: probe <condition_ref|sampling|fixture> [fix_dir]");
        const std::string mode = argv[1];
        if (mode == "condition_ref") run_condition_ref();
        else if (mode == "sampling") run_sampling();
        else if (mode == "fixture") {
            CHECK(argc == 3, "fixture mode needs <fix_dir>");
            run_fixture(argv[2]);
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


class Stage5ACPUTests(unittest.TestCase):
    _tmp = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage5a_cpu_")
        cls._tmpdir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._probe_exe = None
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    @classmethod
    def ensure_probe(cls) -> Path:
        if cls._probe_exe is not None and cls._probe_exe.is_file():
            return cls._probe_exe
        src = cls._tmpdir / "stage5a_probe.cpp"
        exe = cls._tmpdir / "stage5a_probe"
        src.write_text(PROBE_SRC, encoding="utf-8")
        cmd = [
            CXX, "-std=c++20", "-O2",
            "-DB70_MINICPMO_CPU_ONLY",
            f"-I{ARCANE / 'include'}",
            f"-I{ARCANE / 'src/models'}",
            str(src), "-o", str(exe),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                raise AssertionError(
                    "host g++ C++20 CPU-only probe compile failed:\ncmd: " + " ".join(cmd) +
                    "\nstderr:\n" + proc.stderr[-8000:]
                )
        finally:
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

    # ---- 1. Static hygiene on arcane/src/models/minicpmo_tts.hpp --------------
    def test_tts_static_hygiene(self):
        self.assertTrue(TTS_HPP.is_file(), f"missing header: {TTS_HPP}")
        raw = TTS_HPP.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        nospace = re.sub(r"\s+", "", clean)

        self.assertEqual(len(re.findall(r"^[ \t]*#pragma[ \t]+once\b", raw, flags=re.M)), 1,
                         "minicpmo_tts.hpp must have exactly one #pragma once directive")
        first_directive = next(ln.strip() for ln in clean.splitlines() if ln.strip().startswith("#"))
        self.assertEqual(first_directive, "#pragma once", "#pragma once must be the first directive")
        self.assertIn("#ifndef B70_MINICPMO_CPU_ONLY", clean,
                      "GPU section must remain guarded by #ifndef B70_MINICPMO_CPU_ONLY")
        self.assertIn("#endif  // B70_MINICPMO_CPU_ONLY", raw,
                      "B70_MINICPMO_CPU_ONLY guard must be closed")

        # No environment reads or env_* helper calls anywhere.
        self.assertIsNone(re.search(r"\bgetenv\s*\(", clean),
                          "minicpmo_tts.hpp must not call getenv(")
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean),
                          "minicpmo_tts.hpp must not call env_* helpers")

        # Dead scratch arena offsets removed (members and all references).
        for member in ("scores_offset_", "up_offset_", "k_offset_", "v_offset_"):
            self.assertIsNone(re.search(rf"\b{member}\b", clean),
                              f"dead scratch member {member} must be removed from minicpmo_tts.hpp")

        # Subgroup-size attribute requested for SIMD16 kernels, without oversized GRF requests.
        self.assertTrue(
            "reqd_sub_group_size(16)" in nospace or "sub_group_size<16>" in nospace,
            "reqd_sub_group_size(16) or sub_group_size<16> kernel specification must be present",
        )
        self.assertIsNone(re.search(r"\bgrf_size\s*<\s*256\s*>", nospace),
                          "grf_size<256> must not be requested in minicpmo_tts.hpp")

        # Code vocabulary size and public TtsTalker surface used by the decoupled GPU harness stay intact.
        self.assertIsNotNone(re.search(r"\bkCodeVocab\s*=\s*6562\b", clean),
                             "kCodeVocab = 6562 must remain intact")
        self.assertRegex(clean, r"\bclass\s+TtsTalker\b")
        for method in ("build_condition", "reset_kv", "prefill_embeddings",
                       "step_code", "generate_unit", "vram_bytes"):
            self.assertRegex(clean, rf"\b{method}\s*\(", f"TtsTalker::{method} must remain present")

    # ---- 2. Host CPU reference and sampling helpers (g++ C++20 CPU-only) -----
    def test_build_condition_cpu_ref(self):
        self.assertIn("PASS condition_ref", self.run_probe("condition_ref"))

    def test_sampling_and_repetition_penalty_helpers(self):
        self.assertIn("PASS sampling", self.run_probe("sampling"))

    def test_oracle_tts_fixture_layout_and_step2_penalty(self):
        needed = ["tts_text_ids.i32", "tts_thinker_emb.f32", "tts_cond.f32",
                  "tts_codes.i32", "tts_logits_step2.f32"]
        missing = [str(FIX_DIR / f) for f in needed if not (FIX_DIR / f).is_file()]
        if missing:
            self.skipTest("missing oracle TTS fixtures: " + ", ".join(missing))
        out = self.run_probe("fixture", FIX_DIR)
        self.assertIn("TTS_FIXTURE_BYTES_OK=1 STEP2_RAW_ARGMAX=4299 STEP2_SELECTED=4218", out)
        self.assertIn("PASS fixture", out)

    # ---- 3. Repo cleanliness: no probe leftovers or repo-local build files ----
    def test_repo_cleanliness_no_leftover_artifacts(self):
        # Compile all probe artifacts outside the repository.
        self.assertTrue(self.ensure_probe().is_file())
        self.assertFalse(REPO in self._tmpdir.parents or self._tmpdir == REPO,
                         f"probe temp dir must live outside repo, got {self._tmpdir}")

        # No Python bytecode cache or stage5a build leftovers inside arcane/tests.
        pycache = ARCANE / "tests" / "__pycache__"
        if pycache.exists():
            leftovers = list(pycache.glob("test_minicpmo55_stage5a*"))
            self.assertEqual(leftovers, [], f"unexpected __pycache__ artifacts: {leftovers}")
        for suffix in ("*.o", "*.so", "stage5a_probe*"):
            found = [p for p in (ARCANE / "tests").glob(suffix)
                     if p.name != "test_minicpmo55_stage5a_cpu.py"]
            self.assertEqual(found, [], f"unexpected build artifacts in arcane/tests: {found}")

        # Ensure no unexpected untracked stage5a scratch/binary artifacts exist.
        proc = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                              cwd=str(REPO), capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        allowed = {
            "arcane/tests/test_minicpmo55_stage5a_cpu.py",
            "results/minicpmo55-stage5a-tts-talker.json",
            "results/minicpmo55-stage5a-tts-talker.md",
        }
        stage5a_extra = sorted(
            p for p in proc.stdout.splitlines() if "stage5a" in Path(p).name and p not in allowed
        )
        self.assertEqual(stage5a_extra, [], f"unexpected stage5a untracked files: {stage5a_extra}")


    # ---- 4. Receipt arithmetic & scope distinction check (#790) ---------------
    def test_stage5a_receipt_arithmetic_and_distinctions(self):
        receipt_path = REPO / "results/minicpmo55-stage5a-tts-talker.json"
        self.assertTrue(receipt_path.is_file(), f"missing receipt: {receipt_path}")
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))

        # Compute conventional statistics.median directly from retained runs (never a hardcoded constant).
        live = doc["live_card4_full_omni_e2e"]
        runs = live["tts_unit_live_ms_runs"]
        self.assertGreaterEqual(len(runs), 2)
        expected_median = statistics.median(runs)
        self.assertAlmostEqual(live["tts_unit_live_ms_median"], expected_median, places=6)

        # Verify equal-arm means computed directly from retained ABBA arm summaries.
        abba = doc["standalone_card4_abba"]
        arms = abba["arms"]
        arm_means = abba["arm_pair_means"]
        self.assertAlmostEqual(
            arm_means["base_ms_per_unit"],
            statistics.fmean([arms["base1"]["ms_per_unit"], arms["base2"]["ms_per_unit"]]),
            places=6,
        )
        self.assertAlmostEqual(
            arm_means["opt_ms_per_unit"],
            statistics.fmean([arms["opt1"]["ms_per_unit"], arms["opt2"]["ms_per_unit"]]),
            places=6,
        )

        # Verify explicit parity, resource, and latency scope distinctions exist.
        self.assertEqual(doc["parity_card4"]["unit0_exact_codes"], "25/25")
        self.assertEqual(live["tts_unit_live_matched_codes"], "24/25")
        self.assertEqual(live["tts_unit_live_parity_scope"], "scoped_pass_not_exact_full_path_match")
        self.assertEqual(doc["zeinfo_standalone"]["spills"], 0)
        self.assertEqual(doc["zeinfo_full_binary"]["spills"], 6)
        self.assertIn("scope_distinctions", doc)
        for key in ("parity", "resources", "latency"):
            self.assertTrue(doc["scope_distinctions"].get(key))


if __name__ == "__main__":
    unittest.main(verbosity=2)
