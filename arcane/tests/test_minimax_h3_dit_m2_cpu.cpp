// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// arcane/tests/test_minimax_h3_dit_m2_cpu.cpp — Wave-60A host-only gate for the MiniMax-H3 DiT pipeline: RoPE-96, the packed layout,
// patchify, noise, the graph around the blocks and the two-schedule Euler loop. No SYCL, no GPU, no environment reads.
//
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models
//     arcane/tests/test_minimax_h3_dit_m2_cpu.cpp -o test_minimax_h3_dit_m2_cpu && ./test_minimax_h3_dit_m2_cpu
//
// The position hashes, the noise values and the refined text were checked against diffusers' MiniMax-H3 and torch on a CPU
// (2026-12-28).

#include "minimax_h3_pipeline.hpp"

#include <deque>
#include <iostream>
#include <set>

namespace {

namespace h3 = b70::minimax_h3;
namespace vid = b70::kernels::video;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& label, const std::string& extra = "") {
    ++g_checks;
    g_failures += !ok;
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << label << (extra.empty() ? "" : "  (" + extra + ")") << '\n';
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ULL;
    return h;
}

struct Rng {
    std::mt19937_64 gen;
    float unit() { return static_cast<float>(static_cast<double>(gen() >> 11) * 0x1p-52 - 1.0); }      // [-1, 1)
    std::vector<uint16_t> bf16(size_t n, float scale, float bias = 0.0f) {
        std::vector<uint16_t> v(n);
        for (uint16_t& e : v) e = vid::f32_to_bf16(bias + scale * unit());
        return v;
    }
    std::vector<float> f32(size_t n, float scale) {
        std::vector<float> v(n);
        for (float& e : v) e = scale * unit();
        return v;
    }
    std::vector<uint16_t> f16(size_t n) {                                                               // magnitudes in [2^-5, 2^-2)
        std::vector<uint16_t> v(n);
        for (uint16_t& e : v) {
            const uint64_t r = gen();
            e = static_cast<uint16_t>((r & 0x8000u) | (10 + (r >> 20) % 3) << 10 | (r & 1023u));
        }
        return v;
    }
};

double rel_l2(const std::vector<double>& want, const std::vector<double>& got) {
    if (want.size() != got.size()) return 1e9;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += (want[i] - got[i]) * (want[i] - got[i]);
        den += want[i] * want[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 1e9;
}
std::vector<double> widen(std::span<const uint16_t> v) {
    std::vector<double> out;
    for (const uint16_t e : v) out.push_back(vid::bf16_to_f32(e));
    return out;
}
std::vector<double> widen(const std::vector<float>& v) { return {v.begin(), v.end()}; }

// ---------------------------------------------------------------------------------------------------------------------
// A small random model
// ---------------------------------------------------------------------------------------------------------------------
struct Model {
    h3::MiniMaxH3PipelineConfig c;
    h3::MiniMaxH3PipelineWeights w;
    std::deque<std::vector<uint16_t>> u16;      // stable addresses
    std::deque<std::vector<float>> f32;

    explicit Model(uint64_t seed) {
        h3::MiniMaxH3DitConfig& d = c.dit;
        d.hidden = 48;
        d.heads = 2;
        d.head_dim = 64;                        // 48 rotated channels, 16 fixed ones
        d.inner = 128;
        d.ffn = 80;
        d.blocks = 2;
        d.refiner_blocks = 2;
        d.text_dim = 40;
        d.rope_freq_dim = 8;
        d.adaln_table_rows = 17;
        c.video_channels = 3;
        c.audio_channels = 5;
        Rng rng{std::mt19937_64(seed)};
        const auto fill = [&](const std::string& name, const std::vector<int64_t>& shape, bool f16, const uint16_t** slot16, const float** slot32) {
            size_t n = 1;
            for (const int64_t s : shape) n *= static_cast<size_t>(s);
            const float scale = shape.size() == 2 ? 1.7f / std::sqrt(static_cast<float>(shape[1])) : 0.2f;
            if (slot32) *slot32 = f32.emplace_back(rng.f32(n, scale)).data();
            else if (f16) *slot16 = u16.emplace_back(rng.f16(n)).data();
            else *slot16 = u16.emplace_back(rng.bf16(n, scale, name.find("norm") != std::string::npos ? 1.0f : 0.0f)).data();
        };
        for (const auto& t : h3::minimax_h3_head_tensors(c, w.head)) fill(t.name, t.shape, false, t.slot16, t.slot32);
        for (const auto& t : h3::minimax_h3_tail_tensors(c, w.tail)) fill(t.name, t.shape, t.dtype == h3::StDtype::F16, t.slot16, t.slot32);
        w.blocks.resize(static_cast<size_t>(d.blocks));
        for (auto& b : w.blocks)
            for (const auto& t : h3::minimax_h3_block_tensors(d, b)) fill(t.name, t.shape(), t.f16, t.slot, nullptr);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The model again in doubles, without rounding, written from the reference's equations and sharing no code with the CPU reference
// ---------------------------------------------------------------------------------------------------------------------
using Mat = std::vector<std::vector<double>>;       // rows of doubles

struct Oracle {
    const Model& m;

    static double at(const uint16_t* w, size_t i) { return vid::bf16_to_f32(w[i]); }
    static double at(const float* w, size_t i) { return w[i]; }

    template <class W>
    static std::vector<double> linear(const std::vector<double>& x, const W* w, const W* b, int out) {
        std::vector<double> y;
        for (int n = 0; n < out; ++n) {
            double s = b ? at(b, static_cast<size_t>(n)) : 0.0;
            for (size_t k = 0; k < x.size(); ++k) s += x[k] * at(w, static_cast<size_t>(n) * x.size() + k);
            y.push_back(s);
        }
        return y;
    }
    static std::vector<double> rms(std::vector<double> x, const uint16_t* w) {
        double s = 0.0;
        for (const double e : x) s += e * e;
        for (size_t i = 0; i < x.size(); ++i) x[i] *= at(w, i) / std::sqrt(s / static_cast<double>(x.size()) + 1e-5);
        return x;
    }
    // AdaLN row p of [rows][hidden]: W lerp(table, t) + b.
    std::vector<double> adaln(double t, const uint16_t* w, const uint16_t* b, int p) const {
        const int D = m.c.dit.hidden, rows = m.c.dit.adaln_table_rows;
        const double pos = t * (rows - 1);
        const int lo = std::min(static_cast<int>(pos), rows - 2);
        std::vector<double> out;
        for (int i = p * D; i < (p + 1) * D; ++i) {
            double s = h3::f16_to_f32(b[i]);
            for (int k = 0; k < 8; ++k) {
                const double a = m.w.tail.t_table[lo * 8 + k], z = m.w.tail.t_table[(lo + 1) * 8 + k];
                s += h3::f16_to_f32(w[i * 8 + k]) * (a + (z - a) * (pos - lo));
            }
            out.push_back(s);
        }
        return out;
    }
    // positions is empty for the refiner.
    Mat attention(const Mat& x, const h3::MiniMaxH3BlockWeights& w, const std::vector<double>& positions) const {
        const auto& d = m.c.dit;
        const size_t H = static_cast<size_t>(d.heads), E = static_cast<size_t>(d.head_dim), F = static_cast<size_t>(d.rope_freq_dim);
        std::vector<Mat> qkv;       // [token][3 * heads][head_dim]
        for (size_t t = 0; t < x.size(); ++t) {
            const std::vector<double> all = linear<uint16_t>(x[t], w.qkv, nullptr, 3 * d.inner);
            Mat heads;
            for (size_t h = 0; h < 3 * H; ++h) {
                std::vector<double> v(all.begin() + static_cast<std::ptrdiff_t>(h * E), all.begin() + static_cast<std::ptrdiff_t>((h + 1) * E));
                if (h < 2 * H) v = rms(v, h < H ? w.q_norm : w.k_norm);
                if (h < 2 * H && !positions.empty()) {
                    // The reference: angles (t, h, w) concatenated with themselves, x cos + rotate_half(x) sin on the leading channels.
                    std::vector<double> angle;
                    for (int twice = 0; twice < 2; ++twice)
                        for (size_t axis = 0; axis < 3; ++axis)
                            for (size_t f = 0; f < F; ++f)
                                angle.push_back(positions[t * 3 + axis] / std::pow(10000.0, static_cast<double>(2 * f) / static_cast<double>(2 * F)));
                    const size_t R = angle.size();
                    std::vector<double> half;
                    for (size_t i = 0; i < R; ++i) half.push_back(i < R / 2 ? -v[i + R / 2] : v[i - R / 2]);
                    for (size_t i = 0; i < R; ++i) v[i] = v[i] * std::cos(angle[i]) + half[i] * std::sin(angle[i]);
                }
                heads.push_back(v);
            }
            qkv.push_back(heads);
        }
        Mat out;
        for (size_t t = 0; t < x.size(); ++t) {
            std::vector<double> joined;
            for (size_t h = 0; h < H; ++h) {
                std::vector<double> p, acc(E, 0.0);
                double sum = 0.0;
                for (size_t j = 0; j < x.size(); ++j) {
                    double s = 0.0;
                    for (size_t e = 0; e < E; ++e) s += qkv[t][h][e] * qkv[j][H + h][e];
                    p.push_back(std::exp(s / std::sqrt(static_cast<double>(E))));
                    sum += p.back();
                }
                for (size_t j = 0; j < x.size(); ++j)
                    for (size_t e = 0; e < E; ++e) acc[e] += p[j] / sum * qkv[j][2 * H + h][e];
                joined.insert(joined.end(), acc.begin(), acc.end());
            }
            out.push_back(linear<uint16_t>(joined, w.out, nullptr, d.hidden));
        }
        return out;
    }
    std::vector<double> mlp(const std::vector<double>& x, const h3::MiniMaxH3BlockWeights& w) const {
        const size_t F = static_cast<size_t>(m.c.dit.ffn);
        const std::vector<double> both = linear<uint16_t>(x, w.fc1, nullptr, 2 * m.c.dit.ffn);
        std::vector<double> y;
        for (size_t i = 0; i < F; ++i) y.push_back(both[i] / (1.0 + std::exp(-both[i])) * both[F + i]);
        return linear<uint16_t>(y, w.fc2, nullptr, m.c.dit.hidden);
    }
    Mat text(std::span<const uint16_t> states) const {
        Mat x;
        const size_t K = static_cast<size_t>(m.c.dit.text_dim);
        for (size_t t = 0; t < states.size() / K; ++t) x.push_back(linear(widen(states.subspan(t * K, K)), m.w.head.condition_w, m.w.head.condition_b, m.c.dit.hidden));
        for (const auto& w : m.w.head.refiner) {
            Mat n;
            for (const auto& r : x) n.push_back(rms(r, w.norm1));
            const Mat a = attention(n, w, {});
            for (size_t t = 0; t < x.size(); ++t) {
                for (size_t i = 0; i < x[t].size(); ++i) x[t][i] += a[t][i];
                const std::vector<double> f = mlp(rms(x[t], w.norm2), w);
                for (size_t i = 0; i < x[t].size(); ++i) x[t][i] += f[i];
            }
        }
        for (auto& r : x) r = rms(r, m.w.head.refiner_norm);
        return x;
    }
    // Sequence order: text, audio, video. Returns the velocities, video rows first.
    std::vector<double> forward(const Mat& refined, const std::vector<double>& positions, double tv, double ta, const std::vector<float>& video,
                                const std::vector<float>& audio) const {
        const size_t VK = static_cast<size_t>(m.c.video_dim()), AK = static_cast<size_t>(m.c.audio_channels);
        const size_t texts = refined.size(), audios = audio.size() / AK;
        Mat x = refined;
        const auto add = [&](const std::vector<float>& rows, size_t K, const float* w, const float* b) {
            for (size_t i = 0; i < rows.size(); i += K) {
                const auto first = rows.begin() + static_cast<std::ptrdiff_t>(i);
                x.push_back(linear(std::vector<double>(first, first + static_cast<std::ptrdiff_t>(K)), w, b, m.c.dit.hidden));
            }
        };
        add(audio, AK, m.w.head.audio_w, m.w.head.audio_b);
        add(video, VK, m.w.head.video_w, m.w.head.video_b);
        const auto kind = [&](size_t t) { return t < texts ? 1 : t < texts + audios ? 2 : 0; };
        const auto time = [&](size_t t) { return kind(t) == 2 ? ta : tv; };
        const auto modulate = [](std::vector<double> v, const std::vector<double>& shift, const std::vector<double>& scale) {
            for (size_t i = 0; i < v.size(); ++i) v[i] = v[i] * (1.0 + scale[i]) + shift[i];
            return v;
        };
        for (const auto& w : m.w.blocks) {
            const auto param = [&](size_t t, int p) { return adaln(time(t), w.adaln_w, w.adaln_b, kind(t) * 6 + p); };
            Mat n;
            for (size_t t = 0; t < x.size(); ++t) n.push_back(modulate(rms(x[t], w.norm1), param(t, 0), param(t, 1)));
            const Mat a = attention(n, w, positions);
            for (size_t t = 0; t < x.size(); ++t) {
                const auto g1 = param(t, 2), g2 = param(t, 5);
                for (size_t i = 0; i < x[t].size(); ++i) x[t][i] += g1[i] * a[t][i];
                const auto f = mlp(modulate(rms(x[t], w.norm2), param(t, 3), param(t, 4)), w);
                for (size_t i = 0; i < x[t].size(); ++i) x[t][i] += g2[i] * f[i];
            }
        }
        std::vector<double> v, s;
        for (size_t t = texts; t < x.size(); ++t) {
            const auto& w = m.w.tail;
            const auto y = modulate(rms(x[t], w.norm), adaln(time(t), w.adaln_w, w.adaln_b, 0), adaln(time(t), w.adaln_w, w.adaln_b, 1));
            const bool sound = kind(t) == 2;
            const auto out = linear(y, sound ? w.audio_w : w.video_w, sound ? w.audio_b : w.video_b, static_cast<int>(sound ? AK : VK));
            (sound ? s : v).insert((sound ? s : v).end(), out.begin(), out.end());
        }
        v.insert(v.end(), s.begin(), s.end());
        return v;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
void test_rope() {
    std::cout << "RoPE-96\n";
    const h3::MiniMaxH3DitConfig d;
    const std::vector<float> positions = {0.0f, 0.0f, 0.0f, 64.0f, 4.0f, 27.5f, 113.33333f, -3.25f, 12.0f};
    const h3::MiniMaxH3Rope r = h3::build_minimax_h3_rope(d, positions);
    check(r.half == 48 && r.tokens == 3 && r.cos.size() == 3 * 48 && r.sin.size() == 3 * 48, "the default table has 48 pairs: 16 t, 16 h, 16 w");

    constexpr int kHeads = 2;
    Rng rng{std::mt19937_64(5)};
    const std::vector<uint16_t> x = rng.bf16(3 * kHeads * 128, 3.0f);
    std::vector<uint16_t> cos(3 * kHeads * 48), sin(cos.size()), got = x, want = x;
    h3::expand_minimax_h3_rope(r.cos, r.half, kHeads, 0, 3, cos.data());
    h3::expand_minimax_h3_rope(r.sin, r.half, kHeads, 0, 3, sin.data());
    h3::minimax_h3_rope_partial_cpu(got.data(), cos.data(), sin.data(), 3, kHeads, 128, 48);
    // The reference: emb = cat(freqs, freqs); x[:96] * cos + cat(-x[48:96], x[:48]) * sin, every step rounded to BF16.
    const auto bf = [](float v) { return vid::bf16_to_f32(vid::f32_to_bf16(v)); };
    size_t wrong_pairing = 0;
    for (size_t t = 0; t < 3; ++t)
        for (size_t h = 0; h < kHeads; ++h) {
            const size_t at = (t * kHeads + h) * 128;
            for (size_t i = 0; i < 96; ++i) {
                const size_t f = i % 48;
                const float inv = 1.0f / std::pow(10000.0f, static_cast<float>(2 * (f % 16)) / 32.0f), angle = positions[t * 3 + f / 16] * inv;
                const float half = i < 48 ? -vid::bf16_to_f32(x[at + i + 48]) : vid::bf16_to_f32(x[at + i - 48]);
                want[at + i] = vid::f32_to_bf16(bf(vid::bf16_to_f32(x[at + i]) * bf(std::cos(angle))) + bf(half * bf(std::sin(angle))));
            }
            for (size_t i = 0; i < 48; ++i) {       // the (i, i + 64) pairing of Wave 59
                const float a = vid::bf16_to_f32(x[at + i]), b = vid::bf16_to_f32(x[at + i + 64]);
                const size_t k = (t * kHeads + h) * 48 + i;
                wrong_pairing += vid::f32_to_bf16(bf(vid::bf16_to_f32(cos[k]) * a) - bf(vid::bf16_to_f32(sin[k]) * b)) != got[at + i];
            }
        }
    check(got == want, "pairs (i, i + 48) match rotate_half over the leading 96 channels bit for bit");
    bool fixed = true, moved = false;
    for (size_t v = 0; v < 3 * kHeads; ++v)
        for (size_t i = 0; i < 128; ++i) {
            if (i >= 96) fixed &= got[v * 128 + i] == x[v * 128 + i];
            else moved |= got[v * 128 + i] != x[v * 128 + i];
        }
    check(fixed && moved, "channels 96 .. 127 are untouched");
    check(wrong_pairing > 100, "the (i, i + 64) pairing would be noticed", std::to_string(wrong_pairing) + " of 288 values differ");
    check(throws([&] { h3::minimax_h3_rope_partial_cpu(got.data(), cos.data(), sin.data(), 3, kHeads, 128, 65); }) &&
              throws([&] { h3::minimax_h3_rope_partial_cpu(got.data(), cos.data(), sin.data(), 3, kHeads, 128, 0); }) &&
              throws([&] { h3::minimax_h3_rope_partial_cpu(got.data(), got.data() + 8, sin.data(), 3, kHeads, 128, 48); }) &&
              throws([&] { h3::MiniMaxH3Rope bad = r; bad.half = 64; h3::check_minimax_h3_rope(d, bad); }),
          "too many pairs, no pairs, overlapping tables and a 64-pair table are refused");
}

void test_layout() {
    std::cout << "Packed layout\n";
    const h3::MiniMaxH3PipelineConfig c;
    const h3::MiniMaxH3Geometry g = h3::minimax_h3_geometry(124, 544, 960);
    check(g.latent_frames == 37 && g.latent_height == 34 && g.latent_width == 60 && g.audio_latents == 207, "960 x 544 x 124 is 37 x 34 x 60 and 207");
    check(h3::minimax_h3_align_frames(124) == 124 && h3::minimax_h3_align_frames(125) == 141 && h3::minimax_h3_align_frames(1) == 5 &&
              h3::minimax_h3_align_frames(6) == 22 && h3::minimax_h3_geometry(110, 544, 960).latent_frames == 37 &&
              h3::minimax_h3_geometry(345, 544, 960).latent_frames == 102,
          "frame counts snap up to 17 n + 5");
    check(throws([] { h3::minimax_h3_geometry(107, 544, 960); }) && throws([] { h3::minimax_h3_geometry(346, 544, 960); }) &&
              throws([] { h3::minimax_h3_geometry(124, 540, 960); }) && throws([] { h3::minimax_h3_geometry(124, 0, 960); }),
          "clips outside 5 to 15 seconds and sides that are not multiples of 32 are refused");

    struct Golden {
        h3::MiniMaxH3Geometry g;
        int text, tokens;
        uint64_t hash;
    };
    for (const Golden& e : {Golden{g, 46, 19330, 13060108977406067022ULL}, Golden{g, 64, 19348, 10935680311962952046ULL},
                            Golden{{7, 10, 14, 33}, 5, 316, 16850969606038423075ULL}, Golden{{107, 48, 84, 603}, 300, 109362, 11075275588223914995ULL},
                            Golden{{2, 2, 2, 8}, 1, 19, 4184031371507376106ULL}}) {
        const h3::MiniMaxH3PackedLayout l = h3::build_minimax_h3_layout(c, e.g, e.text);
        const int audio = e.g.audio_latents * 2;
        bool ok = l.tokens == e.tokens && !throws([&] { h3::check_minimax_h3_layout(l); });
        for (int i = 0; ok && i < l.tokens; ++i) ok = l.token_tags[static_cast<size_t>(i)] == (i < e.text ? 1 : i < e.text + audio ? 2 : 0);
        ok = ok && l.text_indices.front() == 0 && l.audio_indices.front() == e.text && l.video_indices.front() == e.text + audio &&
             l.video_indices.back() == e.tokens - 1 && std::is_sorted(l.video_indices.begin(), l.video_indices.end());
        check(ok, std::to_string(e.text) + " text rows: " + std::to_string(e.tokens) + " rows, [text | audio | video], tags 1, 2, 0");
        check(fnv(l.position_ids.data(), l.position_ids.size() * 8) == e.hash, "its positions equal the reference's doubles bit for bit");
    }

    const h3::MiniMaxH3PackedLayout l = h3::build_minimax_h3_layout(c, g, 46);
    const auto start = h3::minimax_h3_row_timesteps(l, 0.0f, 0.0f), later = h3::minimax_h3_row_timesteps(l, 0.1f, 0.3f),
               swapped = h3::minimax_h3_row_timesteps(l, 0.9f, 0.5f);
    bool rows = start.timesteps == std::vector<float>{0.0f} && later.timesteps == std::vector<float>{0.1f, 0.3f} &&
                swapped.timesteps == std::vector<float>{0.5f, 0.9f};
    for (size_t i = 0; rows && i < l.token_tags.size(); ++i) {
        const int tag = l.token_tags[i], sound = tag == 2;
        rows = start.timestep_indices[i] == 0 && start.adaln_indices[i] == tag && later.timestep_indices[i] == sound &&
               later.adaln_indices[i] == sound * 3 + tag && swapped.timestep_indices[i] == 1 - sound;
    }
    check(rows, "timesteps are distinct and ascending; adaln_indices = timestep_indices * 3 + token_tags");
    const auto segments = h3::minimax_h3_segments(later.adaln_indices);
    check(segments.size() == 3 && segments[0].row == 1 && segments[1].row == 5 && segments[1].count == 414 && segments[2].row == 0 &&
              segments[2].count == 18870,
          "one AdaLN segment per modality");
    check(throws([&] { auto b = l; b.video_indices[3] = b.video_indices[4]; h3::check_minimax_h3_layout(b); }) &&
              throws([&] { auto b = l; b.audio_indices[0] = b.tokens; h3::check_minimax_h3_layout(b); }) &&
              throws([&] { auto b = l; b.text_indices[0] = -1; h3::check_minimax_h3_layout(b); }) &&
              throws([&] { auto b = l; b.token_tags[0] = 0; h3::check_minimax_h3_layout(b); }) &&
              throws([&] { h3::build_minimax_h3_layout(c, {3, 5, 6, 7}, 4); }) && throws([&] { h3::build_minimax_h3_layout(c, g, 0); }) &&
              throws([&] { h3::minimax_h3_row_timesteps(l, std::nanf(""), 0.0f); }),
          "repeated, foreign and mistagged rows, odd latents and bad timesteps are refused");
}

void test_latents() {
    std::cout << "Latents and noise\n";
    const h3::MiniMaxH3PipelineConfig c;
    const h3::MiniMaxH3Geometry g{3, 4, 6, 7};
    std::vector<float> video(g.video_elems(c)), audio(g.audio_elems(c)), vr(video.size()), ar(audio.size()), back(video.size()), aback(audio.size());
    for (size_t i = 0; i < video.size(); ++i) video[i] = static_cast<float>(i);
    for (size_t i = 0; i < audio.size(); ++i) audio[i] = static_cast<float>(i);
    h3::minimax_h3_patchify_video(c, g, video, vr);
    h3::minimax_h3_patchify_audio(c, g, audio, ar);
    // reshape(C, T, 1, H/2, 2, W/2, 2).permute(T, H/2, W/2, C, 1, 2, 2)
    bool order = true;
    for (size_t t = 0; t < 3; ++t)
        for (size_t h = 0; h < 4; ++h)
            for (size_t w = 0; w < 6; ++w)
                for (size_t ch = 0; ch < 24; ++ch)
                    order &= vr[((t * 2 + h / 2) * 3 + w / 2) * 96 + ch * 4 + h % 2 * 2 + w % 2] == video[((ch * 3 + t) * 4 + h) * 6 + w];
    for (size_t s = 0; s < 2; ++s)
        for (size_t ch = 0; ch < 32; ++ch)
            for (size_t t = 0; t < 7; ++t) order &= ar[(s * 7 + t) * 32 + ch] == audio[(s * 32 + ch) * 7 + t];
    check(order, "rows are frame, height, width by channel, y, x; audio rows are channel-major");
    h3::minimax_h3_unpatchify_video(c, g, vr, back);
    h3::minimax_h3_unpatchify_audio(c, g, ar, aback);
    check(back == video && aback == audio, "unpatchify inverts patchify exactly");
    check(throws([&] { h3::minimax_h3_patchify_video(c, g, audio, vr); }) && throws([&] { h3::minimax_h3_unpatchify_audio(c, g, ar, back); }),
          "wrong sizes are refused");

    // torch.randn from manual_seed(7): 1728 video values, then 10 x 5 audio ones, whose last 16 come from a second draw.
    h3::MiniMaxH3PipelineConfig small = c;
    small.audio_channels = 25;
    const h3::MiniMaxH3Latents n = h3::minimax_h3_noise(small, {3, 4, 6, 1}, 7);
    const float head[] = {1.6440084f, 0.707963645f, 0.873333275f, 1.34148896f}, tail[] = {0.93029815f, -0.344576865f, -0.115094662f, -0.181515992f};
    float worst = 0.0f;
    for (size_t i = 0; i < 4; ++i) worst = std::max({worst, std::fabs(n.audio[i] - head[i]), std::fabs(n.audio[46 + i] - tail[i])});
    check(worst < 1e-6f, "a seed draws torch.randn's values, video first and audio second", "max difference " + std::to_string(worst));
    const auto a = h3::minimax_h3_noise(c, g, 11), b = h3::minimax_h3_noise(c, g, 11), other = h3::minimax_h3_noise(c, g, 12);
    double mean = 0.0, square = 0.0;
    for (const float v : a.video) mean += v, square += double{v} * v;
    mean /= static_cast<double>(a.video.size());
    square /= static_cast<double>(a.video.size());
    check(a.video == b.video && a.audio == b.audio && a.video != other.video && std::fabs(mean) < 0.1 && std::fabs(square - 1.0) < 0.15,
          "noise is a function of the seed, with mean 0 and variance 1");
}

void test_graph() {
    std::cout << "Graph\n";
    const h3::MiniMaxH3PipelineConfig real;
    h3::MiniMaxH3PipelineWeights rw;
    const auto head = h3::minimax_h3_head_tensors(real, rw.head);
    const auto tail = h3::minimax_h3_tail_tensors(real, rw.tail);
    std::set<std::string> names;
    uint64_t bytes = 0;
    for (const auto* list : {&head, &tail})
        for (const auto& t : *list) names.insert(t.name), bytes += t.bytes();
    check(head.size() == 23 && tail.size() == 8 && names.size() == 31 && names.count("token_refiner.blocks.1.mlp.fc2.weight") == 1,
          "31 tensors outside the blocks; with 50 x 10 and rope.inv_freq the 532 of the file", std::to_string(bytes) + " bytes");

    const Model m(20261228);
    const h3::MiniMaxH3Geometry g{3, 4, 6, 5};
    const h3::MiniMaxH3PackedLayout l = h3::build_minimax_h3_layout(m.c, g, 4);
    Rng rng{std::mt19937_64(99)};
    const std::vector<uint16_t> states = rng.bf16(4 * 40, 1.5f);
    const h3::MiniMaxH3Latents noise = h3::minimax_h3_noise(m.c, g, 3);
    const Oracle oracle{m};
    const std::vector<uint16_t> text = h3::run_minimax_h3_text_cpu_ref(m.c, m.w.head, states);
    const Mat refined = oracle.text(states);
    std::vector<double> flat;
    for (const auto& r : refined) flat.insert(flat.end(), r.begin(), r.end());
    const double text_err = rel_l2(flat, widen(text));
    check(text_err < 0.02, "condition_proj and the token refiner match the double-precision model", "rel_l2 " + std::to_string(text_err));
    // diffusers' MiniMaxH3TokenRefiner in BF16 on these weights, with an FP32 softmax, gives exactly these bits.
    check(fnv(text.data(), text.size() * 2) == 17719789596707618981ULL, "the refined text equals the reference implementation's bit for bit");

    const h3::MiniMaxH3Rope rope = h3::build_minimax_h3_rope(m.c.dit, l.positions_f32());
    const auto run = [&](const h3::MiniMaxH3PipelineWeights& w, const h3::MiniMaxH3Rope& r, float tv, float ta) {
        std::vector<float> v(noise.video.size()), a(noise.audio.size());
        h3::run_minimax_h3_forward_cpu_ref(m.c, w, l, r, text, tv, ta, noise.video, noise.audio, v, a);
        v.insert(v.end(), a.begin(), a.end());
        return v;
    };
    for (const auto& [tv, ta] : {std::pair{0.0f, 0.0f}, std::pair{0.21f, 0.52f}, std::pair{0.93f, 1.0f}}) {
        const double err = rel_l2(oracle.forward(refined, l.position_ids, tv, ta, noise.video, noise.audio), widen(run(m.w, rope, tv, ta)));
        check(err < 0.015, "a forward pass matches it at t = " + std::to_string(tv) + ", " + std::to_string(ta), "rel_l2 " + std::to_string(err));
    }
    // The comparison must be able to fail.
    const std::vector<double> want = oracle.forward(refined, l.position_ids, 0.21, 0.52, noise.video, noise.audio);
    h3::MiniMaxH3PipelineWeights bad = m.w;
    std::swap(bad.tail.video_b, bad.tail.audio_b);
    std::swap(bad.blocks[0], bad.blocks[1]);
    h3::MiniMaxH3Rope still = rope;
    std::fill(still.cos.begin(), still.cos.end(), vid::f32_to_bf16(1.0f));
    std::fill(still.sin.begin(), still.sin.end(), uint16_t{0});
    const double blocks_err = rel_l2(want, widen(run({m.w.head, bad.blocks, m.w.tail}, rope, 0.21f, 0.52f)));
    const double rope_err = rel_l2(want, widen(run(m.w, still, 0.21f, 0.52f)));
    const double time_err = rel_l2(want, widen(run(m.w, rope, 0.52f, 0.21f)));
    check(blocks_err > 0.03 && rope_err > 0.03 && time_err > 0.03, "swapped blocks, no RoPE and swapped timesteps do not",
          std::to_string(blocks_err) + ", " + std::to_string(rope_err) + ", " + std::to_string(time_err));

    const h3::MiniMaxH3Scheduler scheduler{3, 12.0f, 3.0f};
    h3::MiniMaxH3Latents once = noise, twice = noise, by_hand = noise;
    h3::run_minimax_h3_pipeline_cpu_ref(m.c, m.w, l, states, scheduler, once);
    h3::run_minimax_h3_pipeline_cpu_ref(m.c, m.w, l, states, scheduler, twice);
    const std::vector<float> sv = scheduler.video_sigmas(), sa = scheduler.audio_sigmas();
    for (size_t i = 0; i < 3; ++i) {
        std::vector<float> v(noise.video.size()), a(noise.audio.size());
        h3::run_minimax_h3_forward_cpu_ref(m.c, m.w, l, rope, text, 1.0f - sv[i], 1.0f - sa[i], by_hand.video, by_hand.audio, v, a);
        h3::MiniMaxH3Scheduler::euler_step(by_hand.video, v, sv[i], sv[i + 1]);
        h3::MiniMaxH3Scheduler::euler_step(by_hand.audio, a, sa[i], sa[i + 1]);
    }
    check(once.video == twice.video && once.audio == twice.audio && once.video == by_hand.video && once.audio == by_hand.audio &&
              once.video != noise.video,
          "the 3-step clip repeats exactly and equals its steps taken by hand");
    check(throws([&] { h3::run_minimax_h3_pipeline_cpu_ref(m.c, m.w, l, std::span(states).first(80), scheduler, once); }) &&
              throws([&] { h3::MiniMaxH3Latents x = noise; x.audio.pop_back(); h3::run_minimax_h3_pipeline_cpu_ref(m.c, m.w, l, states, scheduler, x); }) &&
              throws([&] { run({m.w.head, {m.w.blocks[0]}, m.w.tail}, rope, 0.0f, 0.0f); }) &&
              throws([&] { run({m.w.head, m.w.blocks, {}}, rope, 0.0f, 0.0f); }),
          "missing text, audio, blocks and final weights are refused");
}

void test_schedule() {
    std::cout << "Schedules and placement\n";
    const h3::MiniMaxH3Scheduler s;
    const std::vector<float> sv = s.video_sigmas(), sa = s.audio_sigmas();
    bool grid = sv.size() == 51 && sa.size() == 51 && sv.front() == 1.0f && sa.front() == 1.0f && sv.back() == 0.0f && sa.back() == 0.0f;
    for (size_t i = 0; grid && i < 51; ++i) {
        const double u = 1.0 - static_cast<double>(i) / 50.0;
        grid = std::fabs(sv[i] - 12.0 * u / (1.0 + 11.0 * u)) < 1e-6 && std::fabs(sa[i] - 3.0 * u / (1.0 + 2.0 * u)) < 1e-6;
    }
    check(grid, "50 evaluations; sigma = shift u / (1 + (shift - 1) u) with shift 12 for video and 3 for audio");

    // Velocities that depend on each stream's own t; the exact Euler sum is known.
    std::vector<float> video = {0.5f, -1.0f}, audio = {2.0f};
    double wv = 0.0, wa = 0.0;
    for (size_t i = 0; i < 50; ++i) {
        wv += (double{sv[i]} - sv[i + 1]) * (1.0 + (1.0 - sv[i]));
        wa += (double{sa[i]} - sa[i + 1]) * (3.0 - (1.0 - sa[i]));
    }
    int calls = 0, steps = 0;
    bool ordered = true;
    h3::minimax_h3_denoise(
        s, video, audio,
        [&](float tv, float ta, std::span<float> v, std::span<float> a) {
            ordered &= calls == 0 ? tv == 0.0f && ta == 0.0f : ta > tv;
            ++calls;
            std::fill(v.begin(), v.end(), 1.0f + tv);
            std::fill(a.begin(), a.end(), 3.0f - ta);
        },
        [&](int step, int of) { steps += step == calls - 1 && of == 50; });
    check(calls == 50 && steps == 50 && ordered && std::fabs(video[0] - (0.5 + wv)) < 1e-5 && std::fabs(video[1] - (-1.0 + wv)) < 1e-5 &&
              std::fabs(audio[0] - (2.0 + wa)) < 1e-5,
          "each stream is integrated down its own schedule; both start at t = 0 and audio leads after that");
    check(throws([&] {
              h3::minimax_h3_denoise(s, video, audio, [](float, float, std::span<float> v, std::span<float> a) {
                  std::fill(v.begin(), v.end(), 0.0f);
                  a[0] = std::nanf("");
              });
          }),
          "a velocity that is not finite stops the loop");

    using Ranges = std::vector<std::pair<int, int>>;
    const std::vector<int> two = {25}, bad_order = {30, 20}, bad_end = {50};
    check(h3::minimax_h3_stage_ranges(50, 2, two) == Ranges{{0, 25}, {25, 50}} && h3::minimax_h3_stage_ranges(50, 1) == Ranges{{0, 50}} &&
              h3::minimax_h3_stage_ranges(50, 4) == Ranges{{0, 12}, {12, 25}, {25, 37}, {37, 50}} && h3::minimax_h3_stage_ranges(50, 6).size() == 6,
          "blocks are placed on 1, 2, 4 and 6 cards");
    check(throws([&] { h3::minimax_h3_stage_ranges(50, 3, two); }) && throws([&] { h3::minimax_h3_stage_ranges(50, 3, bad_order); }) &&
              throws([&] { h3::minimax_h3_stage_ranges(50, 2, bad_end); }) && throws([] { h3::minimax_h3_stage_ranges(3, 4); }) &&
              throws([] { h3::MiniMaxH3PipelineLimits{}.validate(); }),
          "wrong split counts, unordered splits, empty cards and missing limits are refused");
}

} // namespace

int main() {
    std::cout << "MiniMax-H3 M2 DiT pipeline CPU gate (Wave-60A, host-only)\n";
    try {
        test_rope();
        test_layout();
        test_latents();
        test_graph();
        test_schedule();
    } catch (const std::exception& e) {
        std::cout << "  FAIL  unexpected exception: " << e.what() << '\n';
        ++g_failures;
    }
    std::cout << "\nSUMMARY: checks=" << g_checks << " fail=" << g_failures << (g_failures ? " -> FAIL" : " -> PASS") << '\n';
    return g_failures ? 1 : 0;
}
