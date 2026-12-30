#!/usr/bin/env python3
"""Wave-75M5D v2 Track B: host-only CPU unit/static-hygiene/index-proof tests for MiniCPM-o 5.5 TtsTalker pass 2.

Zero GPU, zero SYCL runtime, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
Self-contained: no /tmp file dependencies and never touches GPUs or invokes git.

Covers:
  - Static hygiene on arcane/src/models/minicpmo_tts.hpp (CPU_ONLY guard with raw-text
    #endif check, no getenv/env_*, no native::/approx/rsqrt/atomic/fast_math/reinterpret_cast,
    grf_size<128> + sub_group_size<16> present, no grf_size<256>, score == neg_inf guard,
    public TtsTalker/free-function API intact, Wave-75M5D v2 decode kernel names present
    and removed pass-1 decode norm/GEMV names absent).
  - Host CPU exactness via -DB70_MINICPMO_CPU_ONLY: build_condition_cpu_ref vs independent
    double reference, sampling/tiebreak/EOS-mask/NaN-Inf contracts, and an exhaustive
    bit-for-bit exactness sweep of last-16-window duplicate-skipping apply_repetition_penalty_tts
    against a full-vocab vector<int> frequency reference.
  - Wave-75M5D v2 single-pass SG-RMS fusion math proofs:
      * scale * dot(W, x * rms_w) vs dot(W, (x * rms_w) * scale) and exact float64 reference,
        across extreme x magnitudes (1e-30 .. 1e17), tiny/huge/zero rms_w, and small eps
        (down to 1e-30), zero input, sparse spikes, and mixed per-lane scales.
      * GemvF16RmsDecodeKernel<4, true> code_head (6562 cols, 206 WGs, OutTile=4 partial tail
        col0=6560 valid=2, 7 idle SGs skipping before any collective).
      * FusedGateUpSwigluDecodeKernel kGateUpDecodeTile=2 (3072 cols, 192 WGs / 1536 SGs).
  - GemvF16SplitKDecodeKernel<4, 2> in-WG Split-K proofs:
      * Interleaved strided K partitioning (kLaneStride=128, stride=256, 2-in-flight unroll
        + single-block tail) covers 0..k-1 with zero gaps/overlaps/OOB for k=768, 2048, 3072.
      * Per-lane collective uniformity, SLM [ColsPerWg][SplitK] indexing, group_barrier before
        merge with no pre-barrier return, deterministic ascending-sk merge + bias/residual
        preserved independent of sub-group completion schedule.
  - Split Q/K/V decode indexing (FusedQkvRopeStoreKvDecodeKernel):
      * 144 WGs / 1,152 SGs, kColumnGroups=48, which = gid / 48, col = 2*((gid%48)*8 + sg_id)
        exact column-pair bijection over Q, K and V (pairs 0,2,...,766), one matrix per WG.
      * V written unrotated to v_cache, Q/K rotated by RoPE (Q to q, K to k_cache FP16), cache bounds.
  - Split-KV 8-split online-softmax attention (kKvSplits=8 unchanged: empty/all-masked splits
    return m=-inf, l=0; leading/all -inf masked keys never produce NaN; merge matches exact softmax).
  - Receipt consistency check that skips cleanly until results/minicpmo55-stage5d-tts-talker.json exists.

Run:
  python3 -B arcane/tests/test_minicpmo55_stage5d_cpu.py
"""
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import struct
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
REPO = ARCANE.parent
TTS_HPP = ARCANE / "src/models/minicpmo_tts.hpp"
CXX = os.environ.get("CXX_HOST", "g++")
FIX_DIR = Path("/mnt/fast-ai/ext/mco55-oracle-0f7114f0/tts_fixtures")
RECEIPT_JSON = REPO / "results/minicpmo55-stage5d-tts-talker.json"

STAGE5D_ALLOWLIST = {
    "arcane/tests/test_minicpmo55_stage5d_cpu.py",
    "results/minicpmo55-stage5d-tts-talker.json",
    "results/minicpmo55-stage5d-tts-talker.md",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


PROBE_SRC = r"""
#include <algorithm>
#include <bit>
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
        const std::vector<uint16_t>& emb,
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
        w1[i] = f32_to_f16(float(int((i * 17u + 3u) % 13u) - 6) * 0.015625f);
    for (size_t i = 0; i < w2.size(); ++i)
        w2[i] = f32_to_f16(float(int((i * 11u + 5u) % 11u) - 5) * 0.03125f);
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

    {
        std::vector<int32_t> ids = {3, 55, 10001, 512};
        std::vector<float> out;
        tt::build_condition_cpu_ref(ids.data(), hidden.data(), 4, true,
                                    emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out);
        const auto ref = ref_condition(ids, hidden, 4, true, emb, w1, b1, w2, b2);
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
        for (int t = 0; t < 4; ++t) {
            double ns = 0.0;
            for (int j = 0; j < tt::kHidden; ++j) {
                const double diff = double(out[static_cast<size_t>(t) * tt::kHidden + j]) -
                                    double(half_to_f32(emb[static_cast<size_t>(ids[t]) * tt::kHidden + j]));
                ns += diff * diff;
            }
            CHECK(std::fabs(ns - 1.0) < 1e-4, "text row must be unit L2 norm added to embedding");
        }
        for (int j = 0; j < tt::kHidden; ++j) {
            CHECK(out[static_cast<size_t>(4) * tt::kHidden + j] ==
                  half_to_f32(emb[static_cast<size_t>(tt::kTtsEosId) * tt::kHidden + j]), "row 4 must be tts_eos");
            CHECK(out[static_cast<size_t>(5) * tt::kHidden + j] ==
                  half_to_f32(emb[static_cast<size_t>(tt::kTtsBosId) * tt::kHidden + j]), "row 5 must be tts_bos");
        }
    }
    {
        std::vector<int32_t> ids = {7, 3, 10001};
        std::vector<float> out;
        tt::build_condition_cpu_ref(ids.data(), hidden.data(), 3, false,
                                    emb.data(), vocab, w1.data(), b1.data(), w2.data(), b2.data(), out);
        CHECK(out.size() == 4u * tt::kHidden, "eot=false n_text=3 must produce 4 rows");
        for (int j = 0; j < tt::kHidden; ++j)
            CHECK(out[static_cast<size_t>(3) * tt::kHidden + j] ==
                  half_to_f32(emb[static_cast<size_t>(tt::kTtsBosId) * tt::kHidden + j]), "row 3 must be tts_bos");
        bool row3_is_eos = true;
        for (int j = 0; j < tt::kHidden; ++j)
            if (out[static_cast<size_t>(3) * tt::kHidden + j] !=
                half_to_f32(emb[static_cast<size_t>(tt::kTtsEosId) * tt::kHidden + j])) row3_is_eos = false;
        CHECK(!row3_is_eos, "eot=false must omit <|tts_eos|>");
    }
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
        try { tt::build_condition_cpu_ref(nullptr, nullptr, 0, true, emb.data(), 100, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::out_of_range&) { ++throws; }
        try { tt::build_condition_cpu_ref(nullptr, nullptr, 0, false, emb.data(), 100, w1.data(), b1.data(), w2.data(), b2.data(), out); } catch (const std::out_of_range&) { ++throws; }
        CHECK(throws == 7, "invalid condition inputs must throw 7 times");
    }
    std::printf("PASS condition_ref\n");
}

// Independent full-vocab vector<int> frequency reference (never calls header helper).
static void ref_rep_penalty(float* logits, int vocab, const std::vector<int32_t>& recent_codes,
                            int window, float penalty) {
    if (!logits || vocab <= 0 || recent_codes.empty() || window <= 0) return;
    if (!std::isfinite(penalty) || penalty <= 0.0f)
        throw std::invalid_argument("repetition penalty must be finite and positive");
    if (penalty == 1.0f) return;
    const size_t count = std::min(recent_codes.size(), static_cast<size_t>(window));
    const size_t start = recent_codes.size() - count;
    std::vector<int> freq(static_cast<size_t>(vocab), 0);
    for (size_t i = start; i < recent_codes.size(); ++i) {
        const int32_t token = recent_codes[i];
        if (token >= 0 && token < vocab) freq[static_cast<size_t>(token)]++;
    }
    for (int i = 0; i < vocab; ++i) {
        if (freq[static_cast<size_t>(i)] > 0) {
            const float alpha = std::pow(penalty, static_cast<float>(freq[static_cast<size_t>(i)]));
            if (!std::isfinite(alpha) || alpha <= 0.0f)
                throw std::range_error("repetition penalty factor overflow");
            if (logits[i] < 0.0f) logits[i] *= alpha;
            else logits[i] /= alpha;
        }
    }
}

static void compare_bits_or_die(const std::vector<float>& got, const std::vector<float>& want,
                                const std::string& label, int trial, int vocab, int window,
                                float penalty, const std::vector<int32_t>& hist) {
    CHECK(got.size() == want.size(), label + ": size mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(want[i])) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s bit mismatch trial=%d idx=%zu got=0x%08x want=0x%08x vocab=%d window=%d pen=%g hist_len=%zu",
                          label.c_str(), trial, i, std::bit_cast<uint32_t>(got[i]), std::bit_cast<uint32_t>(want[i]),
                          vocab, window, double(penalty), hist.size());
            throw std::runtime_error(buf);
        }
    }
}

static std::vector<float> make_logits(int vocab, int mode, std::mt19937& rng) {
    std::vector<float> logits(static_cast<size_t>(vocab));
    std::uniform_real_distribution<float> uni(-30.0f, 30.0f);
    for (int i = 0; i < vocab; ++i) {
        switch (mode % 8) {
            case 0: logits[static_cast<size_t>(i)] = uni(rng); break;
            case 1: logits[static_cast<size_t>(i)] = -std::fabs(uni(rng)) - 0.5f; break;  // negative only
            case 2: logits[static_cast<size_t>(i)] = std::fabs(uni(rng)) + 0.5f; break;   // positive only
            case 3: logits[static_cast<size_t>(i)] = (i % 3 == 0) ? 0.0f : ((i % 3 == 1) ? -0.0f : uni(rng)); break;
            case 4: logits[static_cast<size_t>(i)] = (i % 2 == 0) ? 1e-30f : -1e-30f; break;  // tiny magnitudes
            case 5: logits[static_cast<size_t>(i)] = (i % 2 == 0) ? 3e37f : -3e37f; break;    // large magnitudes
            case 6: logits[static_cast<size_t>(i)] = (i % 97 == 0) ? -std::numeric_limits<float>::infinity()
                                                     : ((i % 131 == 0) ? std::numeric_limits<float>::infinity() : uni(rng)); break;
            default: logits[static_cast<size_t>(i)] = (i % 4 == 0) ? -0.0f : ((i % 4 == 1) ? 0.0f : float((i % 9) - 4) * 0.5f); break;
        }
    }
    return logits;
}

static void run_rep_penalty_exhaustive() {
    int trials = 0;
    const int boundary_lengths[] = {0, 1, 2, 3, 14, 15, 16, 17, 18, 24, 25, 26, 31, 32, 33, 64, 129};
    const int vocabs[] = {1, 2, 5, 64, 657, 6562, 6563};
    const float penalties[] = {1.0f, 1.05f};

    // 1) Structured window-boundary and duplicate-placement cases (window=16 and neighbors).
    for (int window : {1, 7, 15, 16, 17, 25, 32}) {
        for (int n : boundary_lengths) {
            for (int vocab : vocabs) {
                for (float pen : penalties) {
                    for (int pat = 0; pat < 5; ++pat) {
                        std::vector<int32_t> hist;
                        const int tok_a = 0;
                        const int tok_b = vocab > 1 ? 1 : 0;
                        const int tok_c = vocab > 4 ? 4 : (vocab - 1);
                        for (int i = 0; i < n; ++i) {
                            switch (pat) {
                                case 0:  // duplicates straddling window edge: outside-window copies must not count
                                    hist.push_back((i % 3 == 0) ? tok_a : tok_b);
                                    break;
                                case 1:  // all identical token -> frequency = min(n, window)
                                    hist.push_back(tok_c);
                                    break;
                                case 2:  // all unique tokens in window, duplicates only before window start
                                    hist.push_back(static_cast<int32_t>(i));
                                    break;
                                case 3: {  // invalid IDs (negative, >= vocab, INT_MIN/MAX) mixed with valid repeats
                                    const int32_t bads[4] = {-1, vocab, std::numeric_limits<int32_t>::min(),
                                                             std::numeric_limits<int32_t>::max()};
                                    hist.push_back((i % 3 == 1) ? tok_a : ((i % 4 == 0) ? bads[i % 4] : bads[(i / 4) % 4]));
                                    break;
                                }
                                default: {  // exact boundary straddle: last outside-window slot + window start/end
                                    int32_t v = tok_b;
                                    if (i == n - window - 1) v = tok_a;
                                    if (i >= n - std::min(n, window)) v = ((i - (n - std::min(n, window))) % 2 == 0) ? tok_a : tok_b;
                                    hist.push_back(v);
                                    break;
                                }
                            }
                        }
                        // Sprinkle duplicates of tok_a at positions n-window-1 (just outside) explicitly.
                        if (n > window && pat == 4) hist[static_cast<size_t>(n - window - 1)] = tok_a;
                        if (hist.size() > 1u) {
                            hist[static_cast<size_t>(std::min<int>(n - 1, std::max(0, n - window)))] = tok_a;
                        }

                        std::mt19937 rng(static_cast<uint32_t>(1000 + trials));
                        std::vector<float> got = make_logits(vocab, (pat + n + vocab) % 8, rng);
                        std::vector<float> want = got;
                        const std::vector<int32_t> hist_copy = hist;
                        tt::apply_repetition_penalty_tts(got.data(), vocab, hist, window, pen);
                        ref_rep_penalty(want.data(), vocab, hist, window, pen);
                        compare_bits_or_die(got, want, "structured", trials, vocab, window, pen, hist);
                        CHECK(hist == hist_copy, "history vector must not be mutated");
                        ++trials;
                    }
                }
            }
        }
    }

    // 2) Explicit hand-placed straddle vectors at lengths 15, 16, 17, 25 on window=16.
    {
        for (int n : {15, 16, 17, 25}) {
            for (int vocab : {10, 6562}) {
                std::vector<int32_t> h(static_cast<size_t>(n), 3);
                if (n > 16) h[static_cast<size_t>(n - 17)] = 7;      // outside window
                if (n >= 17) h[static_cast<size_t>(n - 16)] = 7;     // first inside window
                h[static_cast<size_t>(n - 1)] = 7;                   // last inside window (freq 2 inside, 3 overall)
                h[static_cast<size_t>(0)] = (n == 16) ? 7 : 9;       // position 0 is inside only when n == 16
                std::mt19937 rng(99);
                std::vector<float> got = make_logits(vocab, 3, rng);
                std::vector<float> want = got;
                tt::apply_repetition_penalty_tts(got.data(), vocab, h, 16, 1.05f);
                ref_rep_penalty(want.data(), vocab, h, 16, 1.05f);
                compare_bits_or_die(got, want, "hand_straddle", n, vocab, 16, 1.05f, h);
                ++trials;
            }
        }
    }

    // 3) Broad random fuzz across history modes, lengths, windows, penalties, logit distributions.
    {
        std::mt19937 rng(0x75d5d5u);
        const int fuzz_windows[] = {16, 16, 16, 16, 15, 17, 25, 1, 2, 32};
        const int fuzz_vocabs[] = {1, 2, 3, 16, 128, 1024, 6562, 6563};
        const float fuzz_pens[] = {1.0f, 1.05f, 1.05f, 1.05f, 1.2f};
        for (int t = 0; t < 4000; ++t) {
            const int vocab = fuzz_vocabs[rng() % (sizeof(fuzz_vocabs) / sizeof(int))];
            const int window = fuzz_windows[rng() % (sizeof(fuzz_windows) / sizeof(int))];
            const float pen = fuzz_pens[rng() % (sizeof(fuzz_pens) / sizeof(int))];
            int len;
            switch (t % 6) {
                case 0: len = 15; break;
                case 1: len = 16; break;
                case 2: len = 17; break;
                case 3: len = 25; break;
                default: len = static_cast<int>(rng() % 90); break;
            }
            const int pool_size = 1 + static_cast<int>(rng() % 5);
            const int mode = t % 6;
            std::vector<int32_t> hist(static_cast<size_t>(len));
            std::vector<int32_t> pool(static_cast<size_t>(pool_size));
            for (int& p : pool) p = static_cast<int32_t>(rng() % static_cast<uint32_t>(vocab));
            for (int i = 0; i < len; ++i) {
                uint32_t r = rng();
                if (mode == 0) hist[static_cast<size_t>(i)] = static_cast<int32_t>(r % static_cast<uint32_t>(vocab));
                else if (mode == 1) hist[static_cast<size_t>(i)] = pool[r % static_cast<uint32_t>(pool_size)];
                else if (mode == 2) hist[static_cast<size_t>(i)] = pool[0];
                else if (mode == 3) {
                    const int32_t specials[5] = {-1, vocab, vocab + 100, -1000, pool[0]};
                    hist[static_cast<size_t>(i)] = (r % 4 == 0) ? specials[r % 4] : pool[r % static_cast<uint32_t>(pool_size)];
                } else if (mode == 4) hist[static_cast<size_t>(i)] = static_cast<int32_t>((i + t) % std::max(1, vocab));
                else hist[static_cast<size_t>(i)] = static_cast<int32_t>((r % 5 == 0) ? -1 : (r % static_cast<uint32_t>(vocab)));
            }
            std::vector<float> got = make_logits(vocab, t % 8, rng);
            std::vector<float> want = got;
            const std::vector<int32_t> hist_copy = hist;
            tt::apply_repetition_penalty_tts(got.data(), vocab, hist, window, pen);
            ref_rep_penalty(want.data(), vocab, hist, window, pen);
            compare_bits_or_die(got, want, "fuzz", t, vocab, window, pen, hist);
            CHECK(hist == hist_copy, "fuzz history vector must not be mutated");
            ++trials;
        }
    }

    // 4) No-op and exception contracts (unchanged public semantics).
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        std::vector<float> base(64);
        for (int i = 0; i < 64; ++i) base[static_cast<size_t>(i)] = float(i - 32) * 0.25f;
        std::vector<float> noop = base;
        tt::apply_repetition_penalty_tts(noop.data(), 64, {5, 6}, 16, 1.0f);
        tt::apply_repetition_penalty_tts(noop.data(), 64, {5, 6}, 0, 1.5f);
        tt::apply_repetition_penalty_tts(noop.data(), 64, {5, 6}, -3, 1.5f);
        tt::apply_repetition_penalty_tts(noop.data(), 64, {}, 16, 1.5f);
        tt::apply_repetition_penalty_tts(nullptr, 64, {5}, 16, 1.5f);
        tt::apply_repetition_penalty_tts(noop.data(), 0, {5}, 16, 1.5f);
        compare_bits_or_die(noop, base, "noop", -1, 64, 16, 1.0f, {5, 6});

        int pthrows = 0;
        for (float bad : {0.0f, -1.0f, nan_v, inf_v, -inf_v}) {
            std::vector<float> tmp = {1.0f, 2.0f};
            try { tt::apply_repetition_penalty_tts(tmp.data(), 2, {0}, 16, bad); } catch (const std::invalid_argument&) { ++pthrows; }
        }
        {
            std::vector<float> tmp(64, 1.0f);
            try { tt::apply_repetition_penalty_tts(tmp.data(), 64, {5, 5}, 16, 1e30f); } catch (const std::range_error&) { ++pthrows; }
        }
        CHECK(pthrows == 6, "bad penalties + overflow must throw 6 times");
    }

    std::printf("PASS rep_exhaustive trials=%d\n", trials);
}

static void run_sampling() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    {
        tt::TtsGenParams params;
        params.max_new = 26;
        params.min_new = 5;
        params.temperature = 0.0f;
        params.repetition_penalty = 1.05f;
        params.repetition_window = 16;
        params.seed = 42;
        std::mt19937 rng(42);

        // Greedy tie-break -> lowest token ID (including ties at negative and zero logits).
        for (float tie_val : {9.0f, 0.0f, -17.25f}) {
            std::vector<float> logits(tt::kCodeVocab, tie_val - 2.0f);
            logits[300] = tie_val; logits[42] = tie_val; logits[77] = tie_val;
            logits[6561] = tie_val - 5.0f;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 0, params, {}, rng) == 42,
                  "greedy tie must select lowest token ID");
        }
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
        {
            std::vector<float> logits(tt::kCodeVocab, 0.0f);
            logits[4218] = 14.0f; logits[4299] = 13.7f;
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 0, params, {4218}, rng) == 4218,
                  "t=0 must skip repetition penalty");
            CHECK(tt::sample_tts_token(logits.data(), tt::kCodeVocab, 1, params, {4218, 4218}, rng) == 4299,
                  "t>0 repetition penalty must flip argmax to 4299");
            // Last-16 window boundary: token 500 appears 17 times with the oldest copy outside last 16
            // plus once inside -> freq=1 inside; token 501 appears twice inside -> freq=2 inside.
            std::vector<float> l3(tt::kCodeVocab, 0.0f);
            l3[500] = 10.0f; l3[501] = 9.0f;
            std::vector<int32_t> hist(17, 500);
            hist.push_back(501); hist.push_back(501);
            // Last 16 of hist (18 entries): drops index 0 -> {500 x15, 501, 501}: freq(500)=15.
            tt::TtsGenParams p3 = params; p3.repetition_penalty = 1.05f;
            const int32_t sel = tt::sample_tts_token(l3.data(), tt::kCodeVocab, 1, p3, hist, rng);
            // freq(500)=15 vs freq(501)=2 -> 10/1.05^15 (~4.83) vs 9/1.05^2 (~8.16) -> 501 wins.
            CHECK(sel == 501, "window slicing in sample_tts_token must use last 16 entries only");
        }
    }

    {
        tt::TtsGenParams params;
        params.temperature = 0.0f;
        params.min_new = 0;
        params.repetition_penalty = 1.05f;
        params.repetition_window = 16;
        std::mt19937 rng(7);
        int throws = 0;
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
        for (float bt : {nan_v, inf_v, -inf_v}) {
            tt::TtsGenParams bad = params; bad.temperature = bt;
            std::vector<float> l = {1.0f, 2.0f};
            try { (void)tt::sample_tts_token(l.data(), 2, 0, bad, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
        }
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
            std::vector<float> with_neg_inf = {1.0f, -inf_v, 0.5f, -inf_v};
            for (int i = 0; i < 64; ++i) {
                auto copy = with_neg_inf;
                const int32_t s = tt::sample_tts_token(copy.data(), 4, 0, stoc, {}, rng);
                CHECK(s == 0 || s == 2, "stochastic sampling must never select -inf logit");
            }
        }
        {
            tt::TtsGenParams bad_pen = params; bad_pen.repetition_penalty = nan_v;
            std::vector<float> l = {1.0f, 2.0f};
            try { (void)tt::sample_tts_token(l.data(), 2, 1, bad_pen, {0}, rng); } catch (const std::invalid_argument&) { ++throws; }
            bad_pen.repetition_penalty = -2.0f;
            try { (void)tt::sample_tts_token(l.data(), 2, 1, bad_pen, {0}, rng); } catch (const std::invalid_argument&) { ++throws; }
            try { (void)tt::sample_tts_token(nullptr, 2, 0, params, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
            try { (void)tt::sample_tts_token(l.data(), 0, 0, params, {}, rng); } catch (const std::invalid_argument&) { ++throws; }
        }
        CHECK(throws == 13, "expected 13 NaN/Inf/arg exception checks");

        tt::TtsGenParams stoc = params;
        stoc.temperature = 0.9f;
        stoc.seed = 42;
        std::mt19937 r1(42), r2(42), r3(987654321u);
        const float base[4] = {1.0f, 1.15f, 0.85f, 0.7f};
        std::vector<int32_t> seq1, seq2, seq3;
        for (int i = 0; i < 128; ++i) {
            std::vector<float> a(base, base + 4), b(base, base + 4), c(base, base + 4);
            seq1.push_back(tt::sample_tts_token(a.data(), 4, 0, stoc, {}, r1));
            seq2.push_back(tt::sample_tts_token(b.data(), 4, 0, stoc, {}, r2));
            seq3.push_back(tt::sample_tts_token(c.data(), 4, 0, stoc, {}, r3));
        }
        CHECK(seq1 == seq2, "same mt19937 seed must give identical sampled sequence");
        CHECK(seq1 != seq3, "different mt19937 seed must give different sampled sequence");
    }
    std::printf("PASS sampling\n");
}

static std::vector<uint8_t> read_exact_bytes(const std::string& path, size_t expected) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK(static_cast<bool>(f), "cannot open " + path);
    CHECK(f.tellg() == static_cast<std::streamsize>(expected), "bad byte size for " + path);
    f.seekg(0);
    std::vector<uint8_t> buf(expected);
    CHECK(static_cast<bool>(f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected))),
          "short read " + path);
    return buf;
}

static void run_fixture(const std::string& dir) {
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
    params.min_new = 5; params.max_new = 26; params.temperature = 0.0f;
    params.repetition_penalty = 1.05f; params.repetition_window = 16; params.seed = 42;
    std::mt19937 rng(42);
    std::vector<float> work = logits;
    const int32_t sel = tt::sample_tts_token(work.data(), 6562, 2, params, {3704, 4299}, rng);
    CHECK(sel == 4218, "step2 selected token after repetition penalty must be 4218");
    std::printf("PASS fixture\n");
}

int main(int argc, char** argv) {
    try {
        CHECK(argc >= 2, "usage: probe <condition_ref|sampling|rep_exhaustive|fixture> [fix_dir]");
        const std::string mode = argv[1];
        if (mode == "condition_ref") run_condition_ref();
        else if (mode == "sampling") run_sampling();
        else if (mode == "rep_exhaustive") run_rep_penalty_exhaustive();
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


def _online_attn_step(state, score, value, dim=4):
    """Guarded online-softmax step: neg_inf leading/masked scores never produce NaN."""
    neg_inf = -math.inf
    m, l, acc = state
    m_new = max(m, score)
    alpha = 0.0 if m == neg_inf else math.exp(m - m_new)
    beta = 0.0 if score == neg_inf else math.exp(score - m_new)
    l_new = l * alpha + beta
    acc_new = [acc[i] * alpha + beta * value[i] for i in range(dim)]
    assert math.isfinite(l_new), f"partial l became non-finite: {l_new}"
    assert all(math.isfinite(x) for x in acc_new), f"partial acc became non-finite: {acc_new}"
    return (m_new, l_new, acc_new)


def _split_kv_partial(start, end, query_pos, scores, values):
    """Compute one contiguous split partial; empty or fully -inf-masked splits give m=-inf, l=0."""
    m, l, acc = -math.inf, 0.0, [0.0] * 4
    for j in range(start, end):
        score = scores[j] if j <= query_pos else -math.inf
        m, l, acc = _online_attn_step((m, l, acc), score, values[j])
    return (m, l, acc)


def _merge_split_partials(partials):
    """Sequentially merge (m, l, acc) partials with -inf/empty guards (no cross-partial NaN)."""
    neg_inf = -math.inf
    m_tot, l_tot, acc_tot = neg_inf, 0.0, [0.0] * 4
    for m_p, l_p, acc_p in partials:
        if l_p == 0.0 or m_p == neg_inf:
            assert math.isfinite(l_p) and all(math.isfinite(x) for x in acc_p)
            continue
        if m_tot == neg_inf:
            m_tot, l_tot = m_p, l_p
            acc_tot = list(acc_p)
            continue
        m_new = max(m_tot, m_p)
        a_old = math.exp(m_tot - m_new)
        a_part = math.exp(m_p - m_new)
        m_tot = m_new
        l_tot = l_tot * a_old + l_p * a_part
        acc_tot = [acc_tot[i] * a_old + acc_p[i] * a_part for i in range(4)]
        assert math.isfinite(l_tot) and all(math.isfinite(x) for x in acc_tot)
    return (m_tot, l_tot, acc_tot)


def _reference_softmax(scores, query_pos, dim_values):
    valid = [j for j in range(len(scores)) if j <= query_pos and scores[j] != -math.inf]
    if not valid:
        return None
    mx = max(scores[j] for j in valid)
    exps = [math.exp(scores[j] - mx) for j in valid]
    denom = sum(exps)
    out = []
    for d in range(4):
        out.append(sum(e * dim_values[j][d] for e, j in zip(exps, valid)) / denom)
    return out


def _collect_keys(doc, key):
    """Collect every value stored under `key` anywhere in a nested JSON document."""
    found = []
    if isinstance(doc, dict):
        for k, v in doc.items():
            if k == key:
                found.append(v)
            found.extend(_collect_keys(v, key))
    elif isinstance(doc, list):
        for item in doc:
            found.extend(_collect_keys(item, key))
    return found


_F32 = struct.Struct("<f")


def _f32(x):
    """Round a Python float to IEEE-754 binary32 (matching device float arithmetic)."""
    return _F32.unpack(_F32.pack(x))[0]


def _extract_struct_body(clean_src, struct_name):
    """Extract the brace-balanced body of `struct <struct_name> ... { ... }` from comment-free source."""
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\b[^{{]*\{{", clean_src)
    if m is None:
        raise AssertionError(f"struct {struct_name} not found in minicpmo_tts.hpp")
    depth = 0
    for pos in range(m.end() - 1, len(clean_src)):
        ch = clean_src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return clean_src[m.end():pos]
    raise AssertionError(f"unbalanced braces in struct {struct_name}")


def _dot8_f32(w8, x8):
    """FP32 accumulation of an 8-wide dot product (matches dot_half8_float8 accumulation)."""
    acc = 0.0
    for w, xv in zip(w8, x8):
        acc = _f32(acc + _f32(w * xv))
    return acc


def _square_sum8_f32(x8):
    acc = 0.0
    for v in x8:
        acc = _f32(acc + _f32(v * v))
    return acc


def _sg_reduce_sum_f32(vals16):
    """Butterfly-style sub-group sum over 16 FP32 lanes (order used by sycl::reduce_over_group)."""
    cur = list(vals16)
    width = 16
    while width > 1:
        half = width // 2
        nxt = []
        for base in range(0, len(cur), width):
            for j in range(half):
                nxt.append(_f32(cur[base + j] + cur[base + half + j]))
        cur = nxt
        width = half
    return cur[0]


def _sg_rms_fused_sim(x, rms_w, weights_cols, eps):
    """CPU simulation of the v2 fused SG-RMS decode loop (square_sum8 + dot(x*rms_w) then * rms_scale).

    Returns (outputs, scale). `weights_cols` is a list of output-column weight vectors of
    length len(x); len(x) must be a multiple of kLaneStride=128 and kHidden=768 for exact lane geometry.
    """
    hidden = len(x)
    lanes = 16
    lane_stride = 128
    lane_squares = [0.0] * lanes
    lane_accs = [[0.0] * len(weights_cols) for _ in range(lanes)]
    for lane in range(lanes):
        for i in range(lane * 8, hidden, lane_stride):
            x8 = x[i:i + 8]
            rw8 = rms_w[i:i + 8]
            lane_squares[lane] = _f32(lane_squares[lane] + _square_sum8_f32(x8))
            lo = [_f32(x8[j] * rw8[j]) for j in range(4)]
            hi = [_f32(x8[j] * rw8[j]) for j in range(4, 8)]
            for t, wcol in enumerate(weights_cols):
                contrib = _f32(_dot8_f32(wcol[i:i + 4], lo) + _dot8_f32(wcol[i + 4:i + 8], hi))
                lane_accs[lane][t] = _f32(lane_accs[lane][t] + contrib)
    sq_sum = _sg_reduce_sum_f32(lane_squares)
    mean_plus_eps = _f32(_f32(sq_sum / float(hidden)) + _f32(eps))
    scale = _f32(1.0 / _f32(math.sqrt(mean_plus_eps)))
    outs = []
    for t in range(len(weights_cols)):
        red = _sg_reduce_sum_f32([lane_accs[l][t] for l in range(lanes)])
        outs.append(_f32(red * scale))
    return outs, scale


class Stage5DCpuTests(unittest.TestCase):
    _tmp = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage5d_cpu_")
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
        src = cls._tmpdir / "stage5d_probe.cpp"
        exe = cls._tmpdir / "stage5d_probe"
        src.write_text(PROBE_SRC, encoding="utf-8")
        cmd = [
            CXX, "-std=c++20", "-O2",
            "-DB70_MINICPMO_CPU_ONLY",
            f"-I{ARCANE / 'include'}",
            f"-I{ARCANE / 'include/runtime'}",
            f"-I{ARCANE / 'include/loaders'}",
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
        # Raw-text #endif check: strip_comments would erase the trailing guard comment.
        self.assertRegex(raw, r"(?m)^[ \t]*#endif\b[^\n]*B70_MINICPMO_CPU_ONLY[^\n]*$",
                         "raw-text closing #endif for B70_MINICPMO_CPU_ONLY guard must be intact")
        n_open = len(re.findall(r"^[ \t]*#[ \t]*(?:if|ifdef|ifndef)\b", clean, flags=re.M))
        n_close = len(re.findall(r"^[ \t]*#[ \t]*endif\b", clean, flags=re.M))
        self.assertEqual(n_open, n_close, "preprocessor #if/#ifdef/#ifndef vs #endif count must balance")

        # Zero process environment reads or env_* helper calls anywhere.
        self.assertIsNone(re.search(r"\bgetenv\s*\(", clean),
                          "minicpmo_tts.hpp must not call getenv(")
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean),
                          "minicpmo_tts.hpp must not call env_* helpers")

        # Forbidden approximate/native/fast-math/atomic/reinterpret-cast constructs.
        for pat, label in (
            (r"native\s*::", "native::"),
            (r"approx", "approx"),
            (r"rsqrt", "rsqrt"),
            (r"\batomic\w*\b", "atomic"),
            (r"fast_math", "fast_math"),
            (r"\breinterpret_cast\b", "reinterpret_cast"),
        ):
            self.assertIsNone(re.search(pat, clean),
                              f"minicpmo_tts.hpp must not contain forbidden construct {label}")

        # SIMD16 + 128 GRF properties required on kernels; never grf_size<256>.
        self.assertIn("grf_size<128>", nospace, "grf_size<128> must be present in minicpmo_tts.hpp")
        self.assertIn("sub_group_size<16>", nospace,
                      "sub_group_size<16> must be present in minicpmo_tts.hpp")
        self.assertIsNone(re.search(r"grf_size<256>", nospace),
                          "grf_size<256> must not be requested in minicpmo_tts.hpp")

        # Leading-NaN / -inf online-softmax guard must remain intact.
        self.assertRegex(clean, r"\bscore\s*==\s*neg_inf\b",
                         "score == neg_inf guard must remain in attention/softmax")
        self.assertRegex(clean, r"\bneg_inf\b", "neg_inf constant guard must remain present")

        # Public API surface used by CPU tests and the standalone GPU harness.
        # New private helper/kernel names added by Track A are explicitly not constrained here.
        self.assertRegex(clean, r"\bclass\s+TtsTalker\b")
        for method in ("load", "reset_kv", "build_condition", "prefill_embeddings",
                       "step_code", "generate_unit", "vram_bytes"):
            self.assertRegex(clean, rf"\b{method}\s*\(", f"TtsTalker::{method} must remain present")
        for fn in ("apply_repetition_penalty_tts", "sample_tts_token", "build_condition_cpu_ref"):
            self.assertRegex(clean, rf"\b{fn}\s*\(", f"public helper {fn} must remain present")
        self.assertIsNotNone(re.search(r"\bkCodeVocab\s*=\s*6562\b", clean),
                             "kCodeVocab = 6562 must remain intact")
        self.assertIsNotNone(re.search(r"\bkEosCode\s*=\s*6561\b", clean),
                             "kEosCode = 6561 must remain intact")

    # ---- 2. Host CPU reference and sampling/repetition helpers (g++ C++20) ----
    def test_build_condition_cpu_ref(self):
        self.assertIn("PASS condition_ref", self.run_probe("condition_ref"))

    def test_sampling_and_tiebreak_helpers(self):
        self.assertIn("PASS sampling", self.run_probe("sampling"))

    def test_repetition_penalty_last16_duplicate_skip_bit_exact(self):
        out = self.run_probe("rep_exhaustive")
        self.assertIn("PASS rep_exhaustive trials=", out)

    def test_oracle_tts_fixture_layout_and_step2_penalty(self):
        needed = ["tts_text_ids.i32", "tts_thinker_emb.f32", "tts_cond.f32",
                  "tts_codes.i32", "tts_logits_step2.f32"]
        missing = [str(FIX_DIR / f) for f in needed if not (FIX_DIR / f).is_file()]
        if missing:
            self.skipTest("missing oracle TTS fixtures: " + ", ".join(missing))
        self.assertIn("PASS fixture", self.run_probe("fixture", FIX_DIR))

    # ---- 3. Wave-75M5D v2 static decode contract + SG-RMS / Split-K / QKV proofs ----
    def test_stage5d_v2_decode_static_contract(self):
        raw = TTS_HPP.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        nospace = re.sub(r"\s+", "", clean)

        # Pass-1 standalone decode norm / GEMV kernels and their switches are fully removed.
        for ident in ("RmsNormDecodeKernel", "GemvF16DecodeKernel", "kSingleSubGroupDecodeNorm",
                      "kDecodeTile", "kNarrowDecodeTile", "launch_gemv_decode"):
            self.assertIsNone(re.search(rf"\b{ident}\b", clean),
                              f"removed pass-1 symbol {ident} must not appear in minicpmo_tts.hpp")
        self.assertIsNone(re.search(r"\brms_norm\s*\(", clean),
                          "standalone rms_norm(...) launcher must be removed")

        # v2 tile/split constants.
        for pat in (r"\bkSimd\s*=\s*16\b", r"\bkGroupColumns\s*=\s*8\b",
                    r"\bkLaneStride\s*=\s*kSimd\s*\*\s*8\b",
                    r"\bkPairTile\s*=\s*2\b", r"\bkGateUpDecodeTile\s*=\s*2\b",
                    r"\bkHeadDecodeTile\s*=\s*4\b", r"\bkSplitKColumns\s*=\s*4\b",
                    r"\bkSplitK\s*=\s*2\b", r"\bkKvSplits\s*=\s*kGroupColumns\b"):
            self.assertRegex(clean, pat)

        # Fused SG-RMS helpers and decode kernels present; prefill RmsNormKernel retained.
        for pat in (r"\bsquare_sum8\s*\(", r"\brms_scale\s*\(",
                    r"\bstruct\s+GemvF16SplitKDecodeKernel\b",
                    r"\bstruct\s+GemvF16RmsDecodeKernel\b",
                    r"\bstruct\s+FusedQkvRopeStoreKvDecodeKernel\b",
                    r"\bstruct\s+FusedGateUpSwigluDecodeKernel\b",
                    r"\bstruct\s+RmsNormKernel\b"):
            self.assertRegex(clean, pat)

        # rms_scale reduces square over the whole sub-group and applies kHidden mean + epsilon.
        m_scale = re.search(r"inline\s+float\s+rms_scale\s*\([^)]*\)\s*\{([^}]*)\}", clean)
        self.assertIsNotNone(m_scale)
        scale_ns = re.sub(r"\s+", "", m_scale.group(1))
        self.assertIn("sycl::reduce_over_group(sg,square,sycl::plus<float>())", scale_ns)
        self.assertIn("1.0f/sycl::sqrt(sum/static_cast<float>(kHidden)+epsilon)", scale_ns)

        # Decode launch geometry and dispatch sites.
        self.assertIn("decode_range(3*kHidden,detail::kPairTile)", nospace)
        self.assertIn("decode_range(kFFN,detail::kGateUpDecodeTile)", nospace)
        self.assertIn("constexprinttile=detail::kHeadDecodeTile;", nospace)
        self.assertIn("decode_range(kCodeVocab,tile)", nospace)
        self.assertIn("GemvF16RmsDecodeKernel<tile,kCodeVocab%tile!=0>", nospace)
        self.assertIn("rows!=1||k%detail::kLaneStride!=0||n%detail::kSplitKColumns!=0", nospace)
        self.assertIn("GemvF16SplitKDecodeKernel<detail::kSplitKColumns,detail::kSplitK>", nospace)
        self.assertIn("sycl::local_accessor<float,1>smem(sycl::range<1>(Kernel::kSlmFloats),handler)", nospace)
        # Decode forward_layers feeds raw residual x straight into fused QKV and gate/up.
        self.assertIn("project_qkv(block,x,q,k_cache,v_cache,tokens,base_position);", nospace)
        self.assertIn("gate_up(block,x,gate,tokens);", nospace)

    def test_sg_rms_single_pass_math_equivalence(self):
        rng = random.Random(0x5D75D02)
        hidden = 768

        rms_variants = {
            "ones": [1.0] * hidden,
            "pos": [_f32(rng.uniform(0.25, 2.5)) for _ in range(hidden)],
            "signed": [_f32(rng.choice((0.0, 1.0, -1.0)) * rng.uniform(0.0, 2.0)) for _ in range(hidden)],
            "tiny_w": [_f32(rng.uniform(0.5, 1.5) * 1e-4) for _ in range(hidden)],
            "huge_w": [_f32(rng.uniform(0.5, 1.5) * 1e4) for _ in range(hidden)],
        }

        x_cases = []
        x_cases.append(("normal", [_f32(rng.uniform(-3.0, 3.0)) for _ in range(hidden)], [1e-6]))
        x_cases.append(("tiny_x_eps1e-6", [_f32(rng.uniform(-1.0, 1.0) * 1e-15) for _ in range(hidden)], [1e-6]))
        x_cases.append(("tiny_x_eps1e-20", [_f32(rng.uniform(-1.0, 1.0) * 1e-15) for _ in range(hidden)], [1e-20, 1e-30]))
        x_cases.append(("underflow_x2_eps1e-30", [_f32(rng.uniform(-1.0, 1.0) * 1e-30) for _ in range(hidden)], [1e-6, 1e-30]))
        x_cases.append(("huge_x_1e15", [_f32(rng.uniform(-1.0, 1.0) * 1e15) for _ in range(hidden)], [1e-6, 1e-30]))
        x_cases.append(("huge_x_1e17", [_f32(rng.uniform(-1.0, 1.0) * 1e17) for _ in range(hidden)], [1e-6, 1e-30]))
        x_cases.append(("all_zero", [0.0] * hidden, [1e-6, 1e-20]))
        for spike_pos in (0, 7, 8, 127, 128, 511, 767):
            sp = [0.0] * hidden
            sp[spike_pos] = -1e12 if spike_pos % 2 else 1e12
            x_cases.append((f"spike_{spike_pos}", sp, [1e-6, 1e-24]))
        mixed = [(_f32(1e12 * math.sin(i * 0.37)) if (i // 128) % 2 == 0
                  else _f32(1e-12 * math.cos(i * 0.23))) for i in range(hidden)]
        x_cases.append(("mixed_lane_scales", mixed, [1e-6, 1e-30]))

        w_cols = [
            [_f32(rng.uniform(-0.08, 0.08)) for _ in range(hidden)],
            [_f32(rng.uniform(-1.0, 1.0)) for _ in range(hidden)],
            [_f32(rng.uniform(-80.0, 80.0)) for _ in range(hidden)],
            [1.0 if i == 0 else 0.0 for i in range(hidden)],
            [1.0 if i == hidden - 1 else (-1.0 if i == hidden - 2 else 0.0) for i in range(hidden)],
        ]

        checked = 0
        for label, x, eps_list in x_cases:
            for rw_name, rms_w in rms_variants.items():
                for eps in eps_list:
                    outs, scale = _sg_rms_fused_sim(x, rms_w, w_cols, eps)
                    self.assertTrue(math.isfinite(scale) and scale > 0.0, f"{label}/{rw_name}: bad scale {scale}")
                    scale64 = 1.0 / math.sqrt(sum(float(v) * float(v) for v in x) / hidden + eps)
                    # Kernel's scale must match true RMS scale within FP32 rounding (and sqrt approx).
                    self.assertTrue(math.isclose(scale, scale64, rel_tol=1e-5),
                                    f"{label}/{rw_name}/eps={eps}: scale {scale} != {scale64}")

                    for t, w in enumerate(w_cols):
                        out = outs[t]
                        self.assertTrue(math.isfinite(out), f"{label}/{rw_name}: non-finite output")
                        dot_x_rw = sum(w[i] * x[i] * rms_w[i] for i in range(hidden))
                        # 1) scale * dot(W, x * rms_w) and 2) dot(W, x * scale * rms_w) (float64 exact).
                        ref_scaled_dot = scale * dot_x_rw
                        ref_dot_scaled = sum(w[i] * (x[i] * scale64 * rms_w[i]) for i in range(hidden))
                        # 3) Materialized FP32 h = (x * rms_w) * scale followed by FP32 dot.
                        h_mat = [_f32(_f32(x[i] * rms_w[i]) * scale) for i in range(hidden)]
                        ref_mat_h = sum(w[i] * h_mat[i] for i in range(hidden))

                        l1 = sum(abs(w[i] * x[i] * rms_w[i]) for i in range(hidden)) * abs(scale64)
                        tol = 5e-4 * l1
                        if l1 == 0.0:
                            self.assertEqual(out, 0.0, f"{label}: zero L1 must give exact zero output")
                            continue
                        for ref in (ref_scaled_dot, ref_dot_scaled, ref_mat_h):
                            self.assertLessEqual(abs(out - ref), tol,
                                                 f"{label}/{rw_name}/{t}/eps={eps}: got={out} ref={ref} tol={tol}")
                        checked += 1

        self.assertGreaterEqual(checked, 450)
        # Non-vacuity: wrong power of scale (scale^2 or no scale) must fail the tolerance above.
        x_norm = x_cases[0][1]
        rms_w = rms_variants["signed"]
        outs, scale = _sg_rms_fused_sim(x_norm, rms_w, w_cols[:1], 1e-6)
        w = w_cols[0]
        dot_x_rw = sum(w[i] * x_norm[i] * rms_w[i] for i in range(hidden))
        l1 = sum(abs(w[i] * x_norm[i] * rms_w[i]) for i in range(hidden)) * scale
        self.assertGreater(abs(scale * scale * dot_x_rw - scale * dot_x_rw), 5e-4 * l1)
        self.assertGreater(abs(dot_x_rw - scale * dot_x_rw), 5e-4 * l1)
        self.assertTrue(math.isclose(outs[0], scale * dot_x_rw, rel_tol=1e-4))

    def test_code_head_rms_gemv_and_gateup_decode_coverage(self):
        clean = strip_comments(TTS_HPP.read_text(encoding="utf-8"))

        # --- code_head: GemvF16RmsDecodeKernel<4, true>, kHeadDecodeTile = 4 ---
        body = _extract_struct_body(clean, "GemvF16RmsDecodeKernel")
        nospace = re.sub(r"\s+", "", body)
        self.assertLess(nospace.index("if(column0>=n)return;"), nospace.index("square_sum8("))
        self.assertLess(nospace.index("if(column0>=n)return;"), nospace.index("rms_scale("))
        self.assertLess(nospace.index("if(column0>=n)return;"), nospace.index("reduce_over_group("))
        self.assertIn("valid=PartialTile?sycl::min(OutTile,n-column0):OutTile", nospace)
        self.assertIn("if(!PartialTile||t<valid)", nospace)
        self.assertIn("if(lane==0)y[column0+t]=sum;", nospace)

        n = 6562  # kCodeVocab: 6562 % 4 = 2 != 0 -> PartialTile must be true.
        self.assertNotEqual(n % 4, 0)
        tile = 4  # kHeadDecodeTile
        sgs_per_wg = 8
        wg_cols = sgs_per_wg * tile
        grid1 = (n + wg_cols - 1) // wg_cols
        self.assertEqual(grid1, 206)
        writes = [0] * n
        active = []
        for gid in range(grid1):
            for sg_id in range(sgs_per_wg):
                col0 = tile * (gid * sgs_per_wg + sg_id)
                # SG-uniform early return: all 16 lanes take identical branch.
                self.assertEqual(len({col0 >= n for _ in range(16)}), 1)
                if col0 >= n:
                    continue
                valid = min(tile, n - col0) if (n % tile != 0) else tile
                self.assertGreaterEqual(valid, 1)
                active.append((gid, sg_id, col0, valid))
                for t in range(valid):
                    col = col0 + t
                    self.assertTrue(0 <= col < n)
                    writes[col] += 1
        self.assertEqual(writes, [1] * n)
        self.assertEqual(grid1 * sgs_per_wg - len(active), 7)
        self.assertEqual(active[-1], (205, 0, 6560, 2))

        # Functional check of the partial tail SG (valid=2): slots t>=2 must never be read/written.
        rng = random.Random(0x6562)
        x = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(768)]
        rms_w = [_f32(rng.uniform(0.2, 1.8)) for _ in range(768)]
        w_cols = [[_f32(rng.uniform(-0.5, 0.5)) for _ in range(768)] for _ in range(4)]
        col0, valid = 6560, 2
        got = []
        scale = None
        outs, scale = _sg_rms_fused_sim(x, rms_w, w_cols[:valid], 1e-6)
        for t in range(valid):
            ref = sum(w_cols[t][i] * x[i] * rms_w[i] for i in range(768)) * (
                1.0 / math.sqrt(sum(v * v for v in x) / 768.0 + 1e-6))
            l1 = sum(abs(w_cols[t][i] * x[i] * rms_w[i]) for i in range(768)) * abs(scale)
            self.assertLessEqual(abs(outs[t] - ref), 5e-4 * l1)
            got.append(col0 + t)
        self.assertEqual(got, [6560, 6561])

        # --- FusedGateUpSwigluDecodeKernel: kGateUpDecodeTile = 2 ---
        gbody = _extract_struct_body(clean, "FusedGateUpSwigluDecodeKernel")
        gns = re.sub(r"\s+", "", gbody)
        self.assertIn("square_sum8(x_lo,x_hi)", gns)
        self.assertIn("rms_scale(sg,square,epsilon)", gns)
        self.assertIn("*scale", gns)
        self.assertIn("sycl::exp(-g)", gns)
        self.assertNotIn("group_barrier", gns)

        kffn = 3072
        gate_tile = 2
        gate_wgs = (kffn + sgs_per_wg * gate_tile - 1) // (sgs_per_wg * gate_tile)
        self.assertEqual(gate_wgs, 192)
        self.assertEqual(gate_wgs * sgs_per_wg, 1536)
        col_writes = [0] * kffn
        for gid in range(gate_wgs):
            for sg_id in range(sgs_per_wg):
                column0 = gate_tile * (gid * sgs_per_wg + sg_id)
                self.assertEqual(column0 % 2, 0)
                for t in range(gate_tile):
                    col = column0 + t
                    self.assertTrue(0 <= col < kffn)
                    col_writes[col] += 1
        self.assertEqual(col_writes, [1] * kffn)

        # Functional SwiGLU on h = rms_norm(x): silu(g_norm) * u_norm matches reference within FP32 tol.
        gate_cols = [[_f32(rng.uniform(-0.4, 0.4)) for _ in range(768)] for _ in range(2)]
        up_cols = [[_f32(rng.uniform(-0.4, 0.4)) for _ in range(768)] for _ in range(2)]
        outs_g, scale = _sg_rms_fused_sim(x, rms_w, gate_cols, 1e-6)
        outs_u, _ = _sg_rms_fused_sim(x, rms_w, up_cols, 1e-6)
        scale64 = 1.0 / math.sqrt(sum(v * v for v in x) / 768.0 + 1e-6)
        h64 = [x[i] * rms_w[i] * scale64 for i in range(768)]
        for t in range(2):
            g_ref = sum(gate_cols[t][i] * h64[i] for i in range(768))
            u_ref = sum(up_cols[t][i] * h64[i] for i in range(768))
            ref_swiglu = g_ref / (1.0 + math.exp(-g_ref)) * u_ref
            g = outs_g[t]
            got_swiglu = g / (1.0 + math.exp(-g)) * outs_u[t]
            self.assertTrue(math.isclose(got_swiglu, ref_swiglu, rel_tol=2e-4, abs_tol=1e-6))

    def test_splitk_interleaved_k_partition_unroll_and_tail(self):
        cols_per_wg = 4
        split_k = 2
        k_simd = 16
        k_lane_stride = 128
        stride = split_k * k_lane_stride
        self.assertEqual(stride, 256)
        self.assertEqual(cols_per_wg * split_k, 8)  # 8 SGs per WG = kGroupColumns
        self.assertEqual(cols_per_wg * split_k * k_simd, 128)  # kLocal work-items per WG

        clean = strip_comments(TTS_HPP.read_text(encoding="utf-8"))
        body = _extract_struct_body(clean, "GemvF16SplitKDecodeKernel")
        nospace = re.sub(r"\s+", "", body)
        self.assertIn("kSlmFloats=ColsPerWg*SplitK", nospace)
        self.assertIn("kLocal=ColsPerWg*SplitK*kSimd", nospace)
        self.assertIn("stride=SplitK*kLaneStride", nospace)
        self.assertIn("for(;i+stride<k;i+=2*stride)", nospace)
        self.assertIn("if(i<k)acc0+=", nospace)
        # Work-group barrier is unconditional (no return in operator() before it) and precedes SLM merge.
        op_body = nospace[nospace.index("voidoperator()("):]
        self.assertNotIn("return", op_body[:op_body.index("sycl::group_barrier(item.get_group());")])
        self.assertIn("if(lane==0)smem[local_column*SplitK+sk]=partial;", nospace)
        self.assertIn("if(sk!=0||lane!=0)return;", nospace)
        pos_s0 = nospace.index("floatsum=smem[local_column*SplitK];")
        pos_sn = nospace.index("sum+=smem[local_column*SplitK+s+1];")
        pos_bias = nospace.index("if(bias)sum+=bias[column];")
        pos_res = nospace.index("if(residual)sum+=residual[column];")
        pos_wr = nospace.index("y[column]=sum;")
        self.assertTrue(pos_s0 < pos_sn < pos_bias < pos_res < pos_wr)

        # SG -> (local_column, sk) mapping inside a work-group.
        lc_to_sk = {}
        for sg_id in range(8):
            local_column = sg_id // split_k
            sk = sg_id % split_k
            self.assertLess(local_column, cols_per_wg)
            self.assertLess(sk, split_k)
            slm_slot = local_column * split_k + sk
            self.assertTrue(0 <= slm_slot < cols_per_wg * split_k)
            lc_to_sk.setdefault(local_column, []).append(sk)
        self.assertEqual(sorted(lc_to_sk), [0, 1, 2, 3])
        self.assertTrue(all(sorted(v) == [0, 1] for v in lc_to_sk.values()))

        # Interleaved K partitioning: kLaneStride=128 blocks assigned round-robin to sk.
        saw_tail_true = saw_tail_false = False
        for k in (768, 2048, 3072, 384, 640, 1152, 4096):
            self.assertEqual(k % k_lane_stride, 0)
            element_owners = {}
            block_owners = {sk: [] for sk in range(split_k)}
            for sk in range(split_k):
                # Loop trip count / tail predicate must be uniform across all 16 lanes of the SG.
                loop_counts = set()
                tail_flags = set()
                sk_blocks = []
                for lane in range(k_simd):
                    i = sk * k_lane_stride + lane * 8
                    trips = 0
                    while i + stride < k:
                        self.assertTrue(0 <= i and i + 8 <= k, f"OOB w0 lane={lane} i={i} k={k}")
                        self.assertTrue(0 <= i + stride and i + stride + 8 <= k,
                                        f"OOB w1 lane={lane} i={i} stride={stride} k={k}")
                        for idx in range(i, i + 8):
                            self.assertNotIn(idx, element_owners, f"overlap at idx={idx} k={k}")
                            element_owners[idx] = sk
                        for idx in range(i + stride, i + stride + 8):
                            self.assertNotIn(idx, element_owners, f"overlap at idx={idx + stride} k={k}")
                            element_owners[idx] = sk
                        if lane == 0:
                            sk_blocks.append((i // k_lane_stride, (i + stride) // k_lane_stride))
                        trips += 1
                        i += 2 * stride
                    loop_counts.add(trips)
                    tail_flags.add(i < k)
                    if i < k:
                        self.assertTrue(0 <= i and i + 8 <= k, f"OOB tail lane={lane} i={i} k={k}")
                        for idx in range(i, i + 8):
                            self.assertNotIn(idx, element_owners, f"overlap tail idx={idx} k={k}")
                            element_owners[idx] = sk
                        if lane == 0:
                            sk_blocks.append(i // k_lane_stride)
                self.assertEqual(len(loop_counts), 1, f"k={k} sk={sk}: non-uniform loop count across lanes")
                self.assertEqual(len(tail_flags), 1, f"k={k} sk={sk}: non-uniform tail flag across lanes")
                tail_taken = next(iter(tail_flags))
                if tail_taken:
                    saw_tail_true = True
                else:
                    saw_tail_false = True
                # Each lane reads the same 8-element-aligned chunks of each 128-block: verify via lane 0 blocks.
                expected_blocks = [b for b in range(k // k_lane_stride) if b % split_k == sk]
                flat_blocks = sorted({b for pair_or_b in sk_blocks
                                      for b in (pair_or_b if isinstance(pair_or_b, tuple) else (pair_or_b,))})
                self.assertEqual(flat_blocks, expected_blocks,
                                 f"k={k} sk={sk}: block ownership {flat_blocks} != interleaved {expected_blocks}")
                block_owners[sk] = flat_blocks

            self.assertEqual(set(element_owners.keys()), set(range(k)),
                             f"k={k}: Split-K reads must cover 0..k-1 with zero gaps and zero OOB")
            self.assertEqual(len(element_owners), k)
            # Block ownership across sk is a disjoint exact cover of 0..(k/128 - 1).
            all_blocks = block_owners[0] + block_owners[1]
            self.assertEqual(sorted(all_blocks), list(range(k // k_lane_stride)))

        # Required shapes explicitly checked with expected tail behavior documented:
        # k=768 -> 6 blocks (3 per split, odd) -> tail executes for BOTH sk=0 and sk=1.
        # k=2048 -> 16 blocks (8 per split, even) and k=3072 -> 24 blocks (12 per split) -> no tail.
        self.assertTrue(saw_tail_true and saw_tail_false)
        for k, expected_tail in ((768, True), (2048, False), (3072, False)):
            for sk in (0, 1):
                i0 = sk * k_lane_stride
                while i0 + stride < k:
                    i0 += 2 * stride
                self.assertEqual(i0 < k, expected_tail, f"k={k} sk={sk} tail predicate mismatch")

        # Work-group column bijection for n = 768 (attn_out, ffn_down, semantic projectors).
        n = 768
        groups = n // cols_per_wg
        self.assertEqual(groups, 192)
        col_writes = [0] * n
        for wg in range(groups):
            for local_column in range(cols_per_wg):
                column = wg * cols_per_wg + local_column
                self.assertTrue(0 <= column < n)
                col_writes[column] += 1
        self.assertEqual(col_writes, [1] * n)

    def test_splitk_deterministic_ascending_merge_and_math(self):
        rng = random.Random(0x5C217)
        k_lane_stride = 128
        split_k = 2
        stride = split_k * k_lane_stride

        def simulate_split_partials(k, w_row, x_row):
            partials = {}
            for sk in range(split_k):
                lane_acc0 = [0.0] * 16
                lane_acc1 = [0.0] * 16
                for lane in range(16):
                    acc0, acc1 = 0.0, 0.0
                    i = sk * k_lane_stride + lane * 8
                    while i + stride < k:
                        d0 = sum(w_row[i + j] * x_row[i + j] for j in range(8))
                        d1 = sum(w_row[i + stride + j] * x_row[i + stride + j] for j in range(8))
                        acc0 = _f32(acc0 + _f32(d0))
                        acc1 = _f32(acc1 + _f32(d1))
                        i += 2 * stride
                    if i < k:
                        d0 = sum(w_row[i + j] * x_row[i + j] for j in range(8))
                        acc0 = _f32(acc0 + _f32(d0))
                    lane_acc0[lane], lane_acc1[lane] = acc0, acc1
                lane_tot = [_f32(a0 + a1) for a0, a1 in zip(lane_acc0, lane_acc1)]
                partials[sk] = _sg_reduce_sum_f32(lane_tot)
            return partials

        for k in (768, 2048, 3072):
            for mode in ("normal", "cancellation", "huge", "tiny"):
                if mode == "normal":
                    x_row = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(k)]
                    w_row = [_f32(rng.uniform(-0.5, 0.5)) for _ in range(k)]
                    bias = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(8)]
                    residual = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(8)]
                elif mode == "cancellation":
                    # Alternating large +/- values amplify merge-order rounding differences.
                    x_row = [_f32((1e4 if i % 2 == 0 else -1e4) * (1.0 + 1e-4 * ((i % 17) - 8))) for i in range(k)]
                    w_row = [_f32(1.0 + 1e-3 * ((i % 13) - 6)) for i in range(k)]
                    bias = [_f32(3.5 + 0.1 * i) for i in range(8)]
                    residual = [_f32(-2.25 + 0.05 * i) for i in range(8)]
                elif mode == "huge":
                    x_row = [_f32(rng.uniform(-1.0, 1.0) * 1e10) for _ in range(k)]
                    w_row = [_f32(rng.uniform(-1.0, 1.0) * 1e-6) for _ in range(k)]
                    bias = [_f32(0.125 * i) for i in range(8)]
                    residual = [_f32(-0.25 * i) for i in range(8)]
                else:
                    x_row = [_f32(rng.uniform(-1.0, 1.0) * 1e-10) for _ in range(k)]
                    w_row = [_f32(rng.uniform(-1.0, 1.0) * 1e6) for _ in range(k)]
                    bias = [_f32(1e-4 * i) for i in range(8)]
                    residual = [_f32(-2e-4 * i) for i in range(8)]

                # Exact float64 reference per column: dot(W, x) + bias + residual.
                for col in range(4):
                    w_col = [_f32(w_row[(i + col * 37) % k] * (1.0 + 0.001 * col)) for i in range(k)]
                    # Store partials into SLM in arbitrary completion orders (including sk=1 first).
                    part = simulate_split_partials(k, w_col, x_row)
                    ref_bit_patterns = set()
                    l1 = sum(abs(w_col[i] * x_row[i]) for i in range(k))
                    ref64 = sum(w_col[i] * x_row[i] for i in range(k)) + bias[col] + residual[col]
                    for seed in range(12):
                        order = list(range(split_k))
                        random.Random(1000 * seed + col).shuffle(order)
                        smem = [None] * split_k
                        for sk in order:
                            smem[sk] = part[sk]  # writer slot is indexed by sk, never arrival order
                        # Reader (sk==0, lane==0) always adds ascending sk = 0, 1.
                        s = smem[0]
                        for sk in range(1, split_k):
                            s = _f32(s + smem[sk])
                        s = _f32(s + bias[col])
                        s = _f32(s + residual[col])
                        ref_bit_patterns.add(struct.pack("<f", s))
                        self.assertLessEqual(abs(s - ref64), 5e-4 * (l1 + abs(bias[col]) + abs(residual[col])) + 1e-20)
                    self.assertEqual(len(ref_bit_patterns), 1,
                                     "ascending-sk SLM merge must be bit-identical across completion schedules")

        # Non-vacuity of schedule independence: naive arrival-order SLM sum would NOT be invariant.
        found_order_sensitive = False
        for trial in range(200):
            p0 = _f32(rng.uniform(1e5, 1e6))
            p1 = _f32(-p0 * rng.uniform(0.9999, 1.0001))
            p2_small = _f32(rng.uniform(-5.0, 5.0))
            a = _f32(_f32(p0 + p1) + p2_small)
            b = _f32(_f32(p2_small + p1) + p0)
            if a != b:
                found_order_sensitive = True
                break
        self.assertTrue(found_order_sensitive,
                        "test must demonstrate that ignoring slot order changes FP32 rounding")

    def test_split_qkv_index_bijection_and_rope_v_unrotated(self):
        clean = strip_comments(TTS_HPP.read_text(encoding="utf-8"))
        body = _extract_struct_body(clean, "FusedQkvRopeStoreKvDecodeKernel")
        nospace = re.sub(r"\s+", "", body)

        self.assertIn("kColumnGroups=kHidden/(kPairTile*kGroupColumns)", nospace)
        self.assertIn("which=group/kColumnGroups", nospace)
        self.assertIn("kPairTile*((group%kColumnGroups)*kGroupColumns+", nospace)
        self.assertIn("which==0?q_weight:(which==1?k_weight:v_weight)", nospace)
        # V branch must store v0/v1 directly to v_cache and return before any RoPE angle load.
        pos_v_branch = nospace.index("if(which==2){")
        pos_rope_load = nospace.index("rope_table+")
        self.assertLess(pos_v_branch, pos_rope_load)
        v_branch_ns = nospace[pos_v_branch:pos_rope_load]
        self.assertIn("v_cache[cell]=static_cast<sycl::half>(v0);", v_branch_ns)
        self.assertIn("v_cache[cell+1]=static_cast<sycl::half>(v1);", v_branch_ns)
        self.assertIn("return;", v_branch_ns)
        self.assertNotIn("cosine", v_branch_ns)
        # Q/K rotation math and target buffers.
        self.assertIn("rotated0=v0*cosine-v1*sine;", nospace)
        self.assertIn("rotated1=v0*sine+v1*cosine;", nospace)
        self.assertIn("if(which==0){q[column]=rotated0;q[column+1]=rotated1;}", nospace)
        self.assertIn("k_cache[cell]=static_cast<sycl::half>(rotated0);", nospace)
        self.assertIn("k_cache[cell+1]=static_cast<sycl::half>(rotated1);", nospace)

        hidden = 768
        head_dim = 64
        rope_pairs = head_dim // 2  # 32
        k_pair_tile = 2
        k_group_columns = 8  # SGs per WG
        k_column_groups = hidden // (k_pair_tile * k_group_columns)  # 48 per matrix

        self.assertEqual(k_column_groups, 48)
        group_columns = k_group_columns * k_pair_tile  # 16 columns per WG
        num_wgs = (3 * hidden + group_columns - 1) // group_columns
        sgs_total = num_wgs * k_group_columns
        self.assertEqual(num_wgs, 144)
        self.assertEqual(sgs_total, 1152)

        owners = {0: [-1] * hidden, 1: [-1] * hidden, 2: [-1] * hidden}  # matrix -> column -> sg_linear
        pair_owners = {0: {}, 1: {}, 2: {}}
        wg_which = []

        for gid in range(num_wgs):
            whichs_in_wg = set()
            for sg_id in range(k_group_columns):
                sg_linear = gid * k_group_columns + sg_id
                which = gid // k_column_groups
                whichs_in_wg.add(which)
                self.assertIn(which, (0, 1, 2))
                column = k_pair_tile * ((gid % k_column_groups) * k_group_columns + sg_id)
                self.assertEqual(column, 2 * ((gid % 48) * 8 + sg_id))
                self.assertTrue(0 <= column and column + 1 < hidden)
                self.assertEqual(column % 2, 0)
                pair = (column % head_dim) // 2
                pair_next = ((column + 1) % head_dim) // 2
                self.assertEqual(pair, pair_next, "RoPE pair must share the same frequency index")
                self.assertTrue(0 <= pair < rope_pairs)
                self.assertEqual(column // head_dim, (column + 1) // head_dim,
                                 "pair must never cross a head boundary")
                for c in (column, column + 1):
                    self.assertEqual(owners[which][c], -1, f"overlap in matrix {which} column {c}")
                    owners[which][c] = sg_linear
                pair_owners[which].setdefault(pair, 0)
                pair_owners[which][pair] += 1
            self.assertEqual(len(whichs_in_wg), 1, "which must be uniform across all SGs in a work-group")
            wg_which.append(next(iter(whichs_in_wg)))

        # First 48 WGs -> Q, next 48 -> K, last 48 -> V.
        self.assertEqual(wg_which, [0] * 48 + [1] * 48 + [2] * 48)

        expected_pairs = list(range(0, hidden, 2))
        self.assertEqual(len(expected_pairs), 384)
        for which, name in ((0, "Q"), (1, "K"), (2, "V")):
            self.assertTrue(all(o >= 0 for o in owners[which]),
                            f"{name} columns 0..767 must each be written")
            # Exact local-SG bijection: pair (2*p, 2*p+1) belongs to this matrix's p-th SG (0..383).
            for p in range(384):
                self.assertEqual(owners[which][2 * p], which * 384 + p,
                                 f"{name} pair index p={p} must map bijectively to local SG {p}")
                self.assertEqual(owners[which][2 * p + 1], which * 384 + p,
                                 f"{name} pair (2p,2p+1) must belong to one SG (no split rotation)")
            self.assertEqual(pair_owners[which], {p: 12 for p in range(rope_pairs)},
                             f"{name}: each of the 32 RoPE frequencies must appear in 12 heads")
            pair_starts = sorted({c for c in range(0, hidden, 2) if owners[which][c] >= 0})
            self.assertEqual(pair_starts, expected_pairs)

        # Cache cell bounds across positions up to max_ctx.
        max_ctx = 4096
        for pos in (0, 1, 17, 37, 511, 4095):
            for which in (0, 1, 2):
                cells = set()
                for gid in range(num_wgs):
                    if gid // k_column_groups != which:
                        continue
                    for sg_id in range(k_group_columns):
                        col = 2 * ((gid % k_column_groups) * k_group_columns + sg_id)
                        cell = pos * hidden + col
                        for c in (cell, cell + 1):
                            self.assertTrue(pos * hidden <= c < (pos + 1) * hidden)
                            self.assertTrue(0 <= c < max_ctx * hidden)
                            cells.add(c)
                self.assertEqual(len(cells), hidden)

        # Functional proof: V unrotated vs Q/K rotated with fused SG-RMS normalization.
        rng = random.Random(0x90FE75)
        x = [_f32(rng.uniform(-2.5, 2.5)) for _ in range(hidden)]
        rms_w = [_f32(rng.uniform(0.3, 1.7)) for _ in range(hidden)]
        position = 37
        eps = 1e-6
        scale64 = 1.0 / math.sqrt(sum(v * v for v in x) / hidden + eps)

        for which, name in ((0, "Q"), (1, "K"), (2, "V")):
            for col in (0, 2, 62, 64, 130, 766):
                # Find the SG that owns this pair.
                gid_local = col // 2
                gid = which * k_column_groups + gid_local // k_group_columns
                sg_id = gid_local % k_group_columns
                col_sim = k_pair_tile * ((gid % k_column_groups) * k_group_columns + sg_id)
                self.assertEqual(col_sim, col)

                w0 = [_f32(0.05 * math.sin((col + 1) * 0.017 * (j + 1) + which)) for j in range(hidden)]
                w1 = [_f32(0.05 * math.cos((col + 2) * 0.013 * (j + 1) - which)) for j in range(hidden)]
                (v0, v1), _scale = _sg_rms_fused_sim(x, rms_w, [w0, w1], eps)
                pair = (col % head_dim) // 2
                angle = position * (10000.0 ** (-2.0 * pair / head_dim)) + 0.35
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                rot0 = _f32(v0 * cos_a - v1 * sin_a)
                rot1 = _f32(v0 * sin_a + v1 * cos_a)

                # Independent reference from exact float64 projection of normalized input.
                r0_ref = sum(w0[j] * x[j] * rms_w[j] for j in range(hidden)) * scale64
                r1_ref = sum(w1[j] * x[j] * rms_w[j] for j in range(hidden)) * scale64
                l1_0 = sum(abs(w0[j] * x[j] * rms_w[j]) for j in range(hidden)) * scale64
                l1_1 = sum(abs(w1[j] * x[j] * rms_w[j]) for j in range(hidden)) * scale64

                if which == 2:
                    # V: unrotated values match unrotated reference; rotating V would visibly break it.
                    self.assertLessEqual(abs(v0 - r0_ref), 5e-4 * l1_0 + 1e-30)
                    self.assertLessEqual(abs(v1 - r1_ref), 5e-4 * l1_1 + 1e-30)
                    rot_err = (abs(rot0 - r0_ref) / max(l1_0, 1e-30) + abs(rot1 - r1_ref) / max(l1_1, 1e-30))
                    self.assertGreater(rot_err, 1e-3,
                                       f"V pair col={col} would differ if rotated (test non-vacuous)")
                else:
                    # Q and K: rotated values match rotation of reference projection (and differ from unrotated).
                    ref_rot0 = r0_ref * cos_a - r1_ref * sin_a
                    ref_rot1 = r0_ref * sin_a + r1_ref * cos_a
                    scale_bound = max(l1_0, l1_1, abs(ref_rot0), abs(ref_rot1), 1e-20)
                    self.assertLessEqual(abs(rot0 - ref_rot0), 2e-3 * scale_bound)
                    self.assertLessEqual(abs(rot1 - ref_rot1), 2e-3 * scale_bound)
                    unrot_err = (abs(rot0 - r0_ref) + abs(rot1 - r1_ref)) / scale_bound
                    self.assertGreater(unrot_err, 1e-3,
                                       f"{name} pair col={col} must actually be rotated")

    # ---- 4. Pure-Python independent index/bounds proofs ----------------------
    def test_gemv_outtile_index_bounds_python_proof(self):
        """Generic OutTile partial-tile bounds (covers GemvF16Kernel prefill & OutTile logic)."""
        sgs_per_wg = 8
        lanes = 16
        n_cases = [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                   255, 256, 257, 768, 3072, 6560, 6561, 6562, 6563]
        row_cases = [1, 2, 3, 4, 5, 7, 16, 17, 33]

        for out_tile in (4, 2):
            wg_cols = sgs_per_wg * out_tile
            for n in n_cases:
                grid1 = (n + wg_cols - 1) // wg_cols
                col_writes = [0] * n
                active_sg_ids = []
                last_wg_idle = 0

                for wg in range(grid1):
                    wg_idle_after_last = 0
                    seen_active_in_wg = False
                    for sg in range(sgs_per_wg):
                        sg_linear = wg * sgs_per_wg + sg
                        col0 = wg * wg_cols + sg * out_tile
                        valid = min(out_tile, n - col0) if col0 < n else 0
                        active = col0 < n

                        # The early-return skip predicate must be SG-uniform (lane-independent):
                        # every lane computes the same skip decision, so collectives run with
                        # all 16 lanes or are skipped by all 16 lanes (never partial SG collectives).
                        lane_skips = [col0 >= n for _lane in range(lanes)]
                        self.assertEqual(len(set(lane_skips)), 1,
                                         "Gemv early-return skip must be uniform across SG lanes")
                        participants = sum(0 if s else 1 for s in lane_skips)
                        self.assertIn(participants, (0, lanes),
                                      "reduce_over_group must never be reached by a partial SG")

                        self.assertEqual(valid, max(0, min(out_tile, n - col0)))
                        if active:
                            self.assertGreaterEqual(valid, 1)
                            self.assertEqual(participants, lanes)
                            active_sg_ids.append((sg_linear, col0, valid))
                            seen_active_in_wg = True
                            self.assertEqual((col0 - sg_linear * out_tile), 0,
                                             "col0 must map linearly to SG slot without overlap")
                            for j in range(valid):
                                col = col0 + j
                                self.assertTrue(0 <= col < n, f"OOB column write {col} for n={n}")
                                col_writes[col] += 1
                        else:
                            self.assertEqual(valid, 0)
                            self.assertEqual(participants, 0,
                                             "idle SG must skip before any collective")
                            wg_idle_after_last += 1
                    if wg == grid1 - 1:
                        last_wg_idle = wg_idle_after_last if seen_active_in_wg else sgs_per_wg

                self.assertEqual(col_writes, [1] * n,
                                 f"every column in [0,{n}) must be written exactly once (OutTile={out_tile})")
                self.assertEqual(len(active_sg_ids), (n + out_tile - 1) // out_tile)
                # Active SG linear IDs are contiguous from 0.
                self.assertEqual([x[0] for x in active_sg_ids], list(range(len(active_sg_ids))))

                # Row-tile bounds (SingleRow row_tile=1 and multi-row row_tile=4).
                for row_tile in (1, 4):
                    for rows in row_cases:
                        row_writes = [0] * rows
                        grid0_rows = (rows + row_tile - 1) // row_tile
                        for wg0 in range(grid0_rows):
                            r0 = wg0 * row_tile
                            r_count = min(row_tile, rows - r0)
                            self.assertGreaterEqual(r_count, 1)
                            for t in range(row_tile):
                                if t < r_count:
                                    r = r0 + t
                                    self.assertTrue(0 <= r < rows)
                                    row_writes[r] += 1
                        self.assertEqual(row_writes, [1] * rows)

                if n == 6562:
                    expected_grid1 = 206 if out_tile == 4 else 411
                    self.assertEqual(grid1, expected_grid1)
                    last_sg_linear, last_col0, last_valid = active_sg_ids[-1]
                    self.assertEqual(last_col0, 6560,
                                     f"last active SG col0 must be 6560 (OutTile={out_tile})")
                    self.assertEqual(last_valid, 2)
                    self.assertEqual(last_sg_linear % sgs_per_wg, 0,
                                     "last active SG must be sg_id=0 of last WG")
                    self.assertEqual(last_wg_idle, 7,
                                     f"7 idle SGs must skip before collectives (OutTile={out_tile})")
                    # Also verify total trailing idle SGs in the whole grid equals 7.
                    trailing_idle = grid1 * sgs_per_wg - len(active_sg_ids)
                    self.assertEqual(trailing_idle, 7)

    def test_pair_per_sg_qkv_index_bounds_python_proof(self):
        hidden = 768
        head_dim = 64
        heads = 12
        kv_heads = 12
        theta = 10000.0
        sgs_total = 384
        wgs_total = 48
        self.assertEqual(heads, kv_heads)
        self.assertEqual(heads * head_dim, hidden)
        self.assertEqual(hidden // 2, sgs_total, "one pair (2 columns) per SG -> 384 SGs for 768 cols")
        self.assertEqual(sgs_total // wgs_total, 8)
        self.assertEqual(wgs_total * 8, sgs_total, "48 WGs x 8 SGs = 384 SGs exactly (no idle SGs)")
        sgs_per_wg = 8

        owner_q = [-1] * hidden
        owner_k = [-1] * hidden
        owner_v = [-1] * hidden
        pair_freq_counts = {}

        for g in range(sgs_total):
            wg, sg_in_wg = divmod(g, sgs_per_wg)
            self.assertLess(wg, wgs_total)
            self.assertEqual(wg * sgs_per_wg + sg_in_wg, g)
            col0 = 2 * g
            col1 = 2 * g + 1
            self.assertTrue(0 <= col0 < col1 < hidden)
            head = col0 // head_dim
            pair_in_head0 = (col0 % head_dim) // 2
            pair_in_head1 = (col1 % head_dim) // 2
            self.assertEqual(head, g // 32)
            self.assertEqual(pair_in_head0, g % 32)
            self.assertEqual(pair_in_head0, pair_in_head1,
                             "RoPE pair (2i, 2i+1) shares frequency and head")
            self.assertEqual(col0 // head_dim, col1 // head_dim,
                             "RoPE pair must never straddle a head boundary")
            pair_freq_counts[pair_in_head0] = pair_freq_counts.get(pair_in_head0, 0) + 1

            for owner in (owner_q, owner_k, owner_v):
                self.assertEqual(owner[col0], -1)
                self.assertEqual(owner[col1], -1)
                owner[col0] = g
                owner[col1] = g

        for name, owner in (("Q", owner_q), ("K", owner_k), ("V", owner_v)):
            self.assertTrue(all(0 <= g < sgs_total for g in owner))
            self.assertEqual(sorted(owner), [i // 2 for i in range(hidden)],
                             f"{name} columns [0,768) must be owned pairwise by SGs [0,384)")
            for g in range(sgs_total):
                self.assertEqual(owner[2 * g], g)
                self.assertEqual(owner[2 * g + 1], g,
                                 f"{name} RoPE pair must belong to a single SG (in-register pair rotation, no SLM exchange)")
        self.assertEqual(set(pair_freq_counts.keys()), set(range(32)))
        self.assertTrue(all(c == heads for c in pair_freq_counts.values()),
                        "each of the 32 RoPE frequencies must appear once per head (12 times)")

        # Multi-token / prefill cache row coverage & KV bounds across WG row tiles.
        max_ctx = 4096
        for row_tile in (1, 4):
            for tokens in (1, 2, 3, 4, 5, 16, 17, 20, 33):
                for base_pos in (0, 1, 15, 511, 4096 - tokens):
                    kv_pairs_written = {}
                    for wg0 in range((tokens + row_tile - 1) // row_tile):
                        r0 = wg0 * row_tile
                        r_count = min(row_tile, tokens - r0)
                        for t in range(r_count):
                            cache_row = base_pos + r0 + t
                            self.assertTrue(0 <= cache_row < base_pos + tokens)
                            self.assertLess(cache_row, max_ctx)
                            for g in range(sgs_total):
                                col0 = 2 * g
                                theta_val = theta ** (-2.0 * ((col0 % head_dim) // 2) / head_dim)
                                angle = (base_pos + r0 + t) * theta_val
                                self.assertTrue(math.isfinite(angle))
                                for c in (col0, col0 + 1):
                                    key = (cache_row, c)
                                    kv_pairs_written[key] = kv_pairs_written.get(key, 0) + 1
                    self.assertEqual(len(kv_pairs_written), tokens * hidden)
                    self.assertTrue(all(v == 1 for v in kv_pairs_written.values()),
                                    f"K/V cache positions must be written exactly once (row_tile={row_tile})")
                    self.assertEqual(min(r for r, _ in kv_pairs_written), base_pos)
                    self.assertEqual(max(r for r, _ in kv_pairs_written), base_pos + tokens - 1)
                    self.assertEqual(min(c for _, c in kv_pairs_written), 0)
                    self.assertEqual(max(c for _, c in kv_pairs_written), hidden - 1)

    def test_split_kv_8split_attention_python_proof(self):
        # Sanity: -inf - (-inf) is NaN, which is why m == neg_inf and score == neg_inf guards are mandatory.
        self.assertTrue(math.isnan(-math.inf - (-math.inf)))

        rng = random.Random(0x5D75D)
        s_required = [1, 2, 7, 8, 9, 15, 16, 17, 64, 512]
        s_extra = [3, 4, 5, 6, 10, 31, 63, 127, 1024]

        for S in s_required + s_extra:
            # Balanced contiguous 8-split partition over KV positions [0, S).
            bounds = []
            start = 0
            for k in range(8):
                length = S // 8 + (1 if k < (S % 8) else 0)
                end = start + length
                bounds.append((start, end))
                start = end
            self.assertEqual(bounds[0][0], 0)
            self.assertEqual(bounds[-1][1], S)
            for k in range(7):
                self.assertEqual(bounds[k][1], bounds[k + 1][0])
            lengths = [e - s for s, e in bounds]
            non_empty_lens = [ln for ln in lengths if ln > 0]
            empty_count = sum(1 for ln in lengths if ln == 0)
            self.assertEqual(empty_count, max(0, 8 - S),
                             f"S={S}: exactly {max(0, 8 - S)} splits must be empty")
            self.assertEqual(empty_count, lengths.count(0))
            self.assertLessEqual(max(non_empty_lens) - min(non_empty_lens), 1)

            # Values V[j] (4-wide per lane group, deterministic bounded floats).
            values = [[math.sin(0.13 * j + 0.7 * d) + 0.3 * math.cos(0.29 * j - 0.2 * d)
                       for d in range(4)] for j in range(S)]

            # Score distributions covering extreme magnitudes, monotonic growth (online m rescale), spikes.
            score_sets = [
                [rng.uniform(-6.0, 6.0) for _ in range(S)],
                [rng.uniform(-80.0, 80.0) for _ in range(S)],
                [-50.0 + 100.0 * j / max(1, S - 1) for j in range(S)],   # increasing: m grows late
                [50.0 - 100.0 * j / max(1, S - 1) for j in range(S)],    # decreasing: early max
                [0.0] * S,                                                # constant logits
            ]
            spike = [(-200.0) * (S - 1) // max(1, S - 1) for _ in range(S)]
            for idx in ((S * 7) // 8, S - 1):
                spike[idx] = 120.0
            score_sets.append(spike)

            for scores in score_sets:
                # 1) Pure single-row decode at pos = S - 1 (all keys 0..S-1 unmasked).
                partials = [_split_kv_partial(s, e, S - 1, scores, values) for s, e in bounds]
                for (s, e), (m_p, l_p, acc_p) in zip(bounds, partials):
                    if s == e:
                        self.assertEqual(m_p, -math.inf)
                        self.assertEqual(l_p, 0.0)
                        self.assertEqual(acc_p, [0.0, 0.0, 0.0, 0.0])
                        # Empty split fed into merge alone must not create NaN either.
                        merged_empty = _merge_split_partials([(m_p, l_p, acc_p)])
                        self.assertEqual(merged_empty[1], 0.0)
                merged = _merge_split_partials(partials)
                self.assertGreater(merged[1], 0.0)
                ref = _reference_softmax(scores, S - 1, values)
                self.assertIsNotNone(ref)
                for got_x, ref_x in zip([acc / merged[1] for acc in merged[2]], ref):
                    self.assertTrue(math.isfinite(got_x))
                    self.assertAlmostEqual(got_x, ref_x, delta=1e-11 * max(1.0, abs(ref_x)))

                # 2) Causal multi-row positions pos < S - 1: trailing j > pos are -inf (fully masked splits).
                causal_positions = sorted({0, 1, min(S - 1, 6), min(S - 1, 7), min(S - 1, 8),
                                           min(S - 1, 15), min(S - 1, 16), S // 2, S - 1})
                for pos in causal_positions:
                    p_parts = [_split_kv_partial(s, e, pos, scores, values) for s, e in bounds]
                    for (s, e), (m_p, l_p, _) in zip(bounds, p_parts):
                        if s > pos:
                            self.assertEqual(m_p, -math.inf, "fully causally masked split must have m=-inf")
                            self.assertEqual(l_p, 0.0)
                    m_tot, l_tot, acc_tot = _merge_split_partials(p_parts)
                    self.assertGreater(l_tot, 0.0)
                    ref_c = _reference_softmax(scores, pos, values)
                    for got_x, ref_x in zip([acc / l_tot for acc in acc_tot], ref_c):
                        self.assertTrue(math.isfinite(got_x))
                        self.assertAlmostEqual(got_x, ref_x, delta=1e-11 * max(1.0, abs(ref_x)))

                # 3) Leading -inf prefix masks: scores[0:prefix] = -inf before finite scores.
                for prefix in {0, 1, 2, 7, 8, 15, 16, 17, S // 2}:
                    if prefix >= S:
                        continue
                    masked_scores = [(-math.inf if j < prefix else scores[j]) for j in range(S)]
                    p_parts = [_split_kv_partial(s, e, S - 1, masked_scores, values) for s, e in bounds]
                    for (s, e), (m_p, l_p, acc_p) in zip(bounds, p_parts):
                        if e <= prefix:
                            self.assertEqual(m_p, -math.inf)
                            self.assertEqual(l_p, 0.0)
                        self.assertTrue(math.isfinite(l_p) and all(math.isfinite(x) for x in acc_p))
                    m_tot, l_tot, acc_tot = _merge_split_partials(p_parts)
                    self.assertGreater(l_tot, 0.0)
                    ref_p = _reference_softmax(masked_scores, S - 1, values)
                    for got_x, ref_x in zip([acc / l_tot for acc in acc_tot], ref_p):
                        self.assertTrue(math.isfinite(got_x))
                        self.assertAlmostEqual(got_x, ref_x, delta=1e-11 * max(1.0, abs(ref_x)))

    # ---- 4. Repo cleanliness: no probe leftovers or repo-local build files ----
    def test_repo_cleanliness_no_leftover_artifacts(self):
        self.assertTrue(self.ensure_probe().is_file())
        self.assertFalse(REPO in self._tmpdir.parents or self._tmpdir == REPO,
                         f"probe temp dir must live outside repo, got {self._tmpdir}")

        # Self-contained: no /tmp paths referenced by probe.
        self.assertNotIn("/tmp", PROBE_SRC)

        pycache = ARCANE / "tests" / "__pycache__"
        if pycache.exists():
            leftovers = list(pycache.glob("test_minicpmo55_stage5d*"))
            self.assertEqual(leftovers, [], f"unexpected __pycache__ artifacts: {leftovers}")
        for pattern in ("*.o", "*.so", "stage5d_probe*", "*stage5d*.o"):
            found = [p for p in (ARCANE / "tests").glob(pattern)
                     if p.name != "test_minicpmo55_stage5d_cpu.py"]
            self.assertEqual(found, [], f"unexpected build artifacts in arcane/tests: {found}")

        # Filesystem allowlist check without invoking git.
        candidates = []
        for base in (REPO, REPO / "results", ARCANE / "tests", ARCANE):
            for p in base.iterdir():
                low = p.name.lower()
                if "stage5d" in low or "75m5d" in low:
                    candidates.append(p)
        unexpected = sorted(
            str(p.relative_to(REPO)) for p in set(candidates)
            if str(p.relative_to(REPO)) not in STAGE5D_ALLOWLIST
        )
        self.assertEqual(unexpected, [], f"unexpected stage5d scratch files outside allowlist: {unexpected}")

    # ---- 5. Receipt consistency check (skips cleanly until receipt exists) ----
    def test_stage5d_receipt_consistency_if_present(self):
        if not RECEIPT_JSON.is_file():
            self.skipTest("stage5d receipt not written yet: " + str(RECEIPT_JSON))
        doc = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
        self.assertIsInstance(doc, dict)
        self.assertTrue(doc, "receipt JSON must not be empty")

        # 1) Any stats object with retained samples must have consistent mean/median/min/max.
        def check_stats_objects(node):
            if isinstance(node, dict):
                samples = node.get("samples")
                if isinstance(samples, list) and samples and all(isinstance(x, (int, float)) for x in samples):
                    for s in samples:
                        self.assertTrue(math.isfinite(s), "non-finite sample in receipt")
                    expected = {
                        "median": statistics.median(samples),
                        "mean": statistics.fmean(samples),
                        "min": min(samples),
                        "max": max(samples),
                    }
                    for key, val in expected.items():
                        if key in node and isinstance(node[key], (int, float)):
                            self.assertTrue(
                                math.isclose(node[key], val, rel_tol=1e-5, abs_tol=1e-4),
                                f"receipt {key}={node[key]} disagrees with {len(samples)} retained samples ({val})",
                            )
                for v in node.values():
                    check_stats_objects(v)
            elif isinstance(node, list):
                for item in node:
                    check_stats_objects(item)

        check_stats_objects(doc)

        # 2) Resource & parity gates (verified wherever present; never require unwritten keys).
        for v in _collect_keys(doc, "vram_bytes"):
            self.assertIsInstance(v, int)
            self.assertGreater(v, 0)

        for key, val in list(self._walk_items(doc)):
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if key == "build_condition_cos" or re.fullmatch(r"(?:logits_)?step[0-4]_cos", key):
                    self.assertGreaterEqual(val, 0.999999, f"{key}={val} below 0.999999 parity gate")
                if key in ("logits_step1_to_4_min_cos",):
                    self.assertGreaterEqual(val, 0.999999)
                if key in ("reset_kv_bit_exact_max_abs", "prefill_remainder_max_abs",
                           "prefill_lengths_1_to_33_max_abs"):
                    self.assertEqual(val, 0.0, f"{key} must be bit-exact 0.0")
            if key == "unit0_exact_codes":
                self.assertEqual(val, "25/25")
            if key == "unit0_matched_codes":
                self.assertEqual(val, 25)
            if key == "long_kv_all_finite":
                self.assertIs(val, True)

        # 3) Bandwidth and RTF internal consistency (median or mean base both accepted).
        step_obj = doc.get("step_code_ms")
        if step_obj is not None:
            step_meds = []
            if isinstance(step_obj, dict):
                step_meds = [step_obj[k] for k in ("median", "mean") if k in step_obj]
            elif isinstance(step_obj, (int, float)):
                step_meds = [step_obj]
            for v in _collect_keys(doc, "step_code_gbps"):
                self.assertTrue(math.isfinite(v) and v > 0)
                if step_meds and all(m > 0 for m in step_meds):
                    expected_vals = [387.566592 / m for m in step_meds]  # 387,566,592 B = 0.387566592 GB
                    self.assertTrue(any(math.isclose(v, e, rel_tol=1e-4) for e in expected_vals),
                                    f"step_code_gbps={v} inconsistent with step_code_ms={step_meds}")

        unit_obj = doc.get("unit_25_ms")
        if unit_obj is not None and isinstance(doc.get("rtf"), (int, float)):
            unit_bases = ([unit_obj[k] for k in ("median", "mean") if k in unit_obj]
                          if isinstance(unit_obj, dict) else [unit_obj])
            rtf = doc["rtf"]
            self.assertTrue(math.isfinite(rtf) and rtf > 0)
            if unit_bases and all(u > 0 for u in unit_bases):
                expected_rtfs = [u / 1000.0 for u in unit_bases]  # 25 codes x 40 ms = 1000 ms audio
                self.assertTrue(any(math.isclose(rtf, e, rel_tol=1e-4) for e in expected_rtfs),
                                f"rtf={rtf} inconsistent with unit_25_ms={unit_bases}")

    @staticmethod
    def _walk_items(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k, v
                yield from Stage5DCpuTests._walk_items(v)
        elif isinstance(node, list):
            for item in node:
                yield from Stage5DCpuTests._walk_items(item)


if __name__ == "__main__":
    unittest.main(verbosity=2)
