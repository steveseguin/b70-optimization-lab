// tests/test_qwen35_mrope.cpp — Wave-15G: native 3D M-RoPE for Qwen35Graph picture rows (qwen35_vision.hpp).
//
// Host checks (no device): the channel -> axis map against ggml_mrope_cache_init (interleaved IMROPE and contiguous
// MROPE), MropeLayout validation, and MropePlanner positions against an independent re-implementation of HF
// Qwen2-VL / Qwen3-VL get_rope_index (text-only identity, one picture, several pictures, the same picture twice,
// pictures split across forward chunks of every size, post-picture decode at seq + delta).
// Device check (optional, CPU only by default): q35_vision::launch_mrope against a double-precision host rotation,
// and its text rows (t == h == w) bit-identical to the shared xe2_ops launch_rope at the same positions. Without a
// usable SYCL device the device check prints SKIPPED.
//
// Build + run (CPU OpenCL device, no GPU):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off -Wno-overriding-option \
//        experiments/own-xpu-runtime/b70-engine/tests/test_qwen35_mrope.cpp -o /tmp/test_qwen35_mrope
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu /tmp/test_qwen35_mrope

#include "../src/models/qwen35_vision.hpp"
#include "../../shared/xe2_ops.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace b70::q35_vision;

static int g_fail = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

// ---- ggml_mrope_cache_init's axis choice, written the way ggml writes it (theta_t/h/w/e selection per i0).
static int ggml_axis(int i0, const int sections[4], bool is_imrope) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w = sections[1] + sections[0];
    const int sector = (i0 / 2) % sect_dims;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections[1]) return 1;
        else if (sector % 3 == 2 && sector < 3 * sections[2]) return 2;
        else if (sector % 3 == 0 && sector < 3 * sections[0]) return 0;
        return 3;
    }
    int axis = 0;
    if (sector >= sections[0] && sector < sec_w) axis = 1;
    else if (sector >= sec_w && sector < sec_w + sections[2]) axis = 2;
    else if (sector >= sec_w + sections[2]) axis = 3;
    return axis;
}

static void test_axis_map() {
    const int qwen35[4] = {11, 11, 10, 0};   // qwen35.rope.dimension_sections (Qwen3.8-27B Q8_0 GGUF)
    int count[4] = {0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        const int a = mrope_axis(i, 11, 11, 10, 0, true);
        CHECK(a == ggml_axis(2 * i, qwen35, true), "imrope pair %d axis %d", i, a);
        CHECK(a == i % 3, "imrope pair %d is not t/h/w = i %% 3 (got %d)", i, a);
        ++count[a];
    }
    CHECK(count[0] == 11 && count[1] == 11 && count[2] == 10 && count[3] == 0, "imrope counts %d %d %d %d", count[0],
          count[1], count[2], count[3]);
    const int qwen2vl[4] = {16, 24, 24, 0};  // Qwen2-VL contiguous layout (rope_dim 128)
    for (int i = 0; i < 64; ++i) {
        const int a = mrope_axis(i, 16, 24, 24, 0, false);
        CHECK(a == ggml_axis(2 * i, qwen2vl, false), "mrope pair %d axis %d", i, a);
        CHECK(a == (i < 16 ? 0 : i < 40 ? 1 : 2), "mrope pair %d axis %d", i, a);
    }
    // The same sections give different channels in the two conventions: pair 1 is h interleaved, t contiguous.
    CHECK(mrope_axis(1, 11, 11, 10, 0, true) == 1 && mrope_axis(1, 11, 11, 10, 0, false) == 0, "conventions differ");

    MropeLayout lay;
    lay.s[0] = 11; lay.s[1] = 11; lay.s[2] = 10; lay.s[3] = 0;
    CHECK(lay.check(64).empty(), "qwen35 layout rejected: %s", lay.check(64).c_str());
    CHECK(!lay.check(128).empty(), "sum 32 accepted for rope_dim 128");
    lay.s[3] = 2;
    CHECK(!lay.check(68).empty(), "e section accepted");
    MropeLayout contig;
    contig.interleaved = false;
    contig.s[0] = 16; contig.s[1] = 24; contig.s[2] = 24;
    CHECK(contig.check(128).empty(), "contiguous layout rejected");
    MropeLayout bad;  // interleaved needs s0 >= s1 >= s2 coverage: [4, 4, 24] leaves pairs without an axis
    bad.s[0] = 4; bad.s[1] = 4; bad.s[2] = 24;
    CHECK(!bad.check(64).empty(), "uncovered interleaved layout accepted");
}

// ---- Independent HF get_rope_index (Qwen2-VL / Qwen3-VL, images): segments of text or a (t, h, w) merged grid.
struct Seg {
    int text = 0;          // > 0: that many text tokens
    int pic = -1;          // >= 0: index into the picture table
};
using Pos3 = std::array<int, 3>;

static std::vector<Pos3> hf_rope_index(const std::vector<Seg>& segs, const std::vector<MropePicture>& pics) {
    std::vector<Pos3> out;
    int st = 0;
    for (const Seg& s : segs) {
        if (s.pic < 0) {
            for (int j = 0; j < s.text; ++j) out.push_back({st + j, st + j, st + j});
            st += s.text;
        } else {
            const MropePicture& p = pics[size_t(s.pic)];
            int mx = 0;
            for (int t = 0; t < p.grid_t; ++t)
                for (int h = 0; h < p.grid_h; ++h)
                    for (int w = 0; w < p.grid_w; ++w) {
                        out.push_back({st + t, st + h, st + w});
                        mx = std::max({mx, st + t, st + h, st + w});
                    }
            st = mx + 1;
        }
    }
    return out;
}

struct Seq {
    std::vector<int32_t> ids;
    std::vector<int> pic_of;   // -1 text
};
static Seq tokens_of(const std::vector<Seg>& segs, const std::vector<MropePicture>& pics) {
    Seq q;
    int text_id = 100;
    for (const Seg& s : segs) {
        if (s.pic < 0) {
            for (int j = 0; j < s.text; ++j) { q.ids.push_back(text_id++); q.pic_of.push_back(-1); }
        } else {
            const MropePicture& p = pics[size_t(s.pic)];
            const int n = p.grid_t * p.grid_h * p.grid_w;
            for (int k = 0; k < n; ++k) { q.ids.push_back(p.first_id + k); q.pic_of.push_back(s.pic); }
        }
    }
    return q;
}

// Runs the planner over seq in chunks of `chunk` rows, then `decode` single text rows. Compares every row with the
// reference (decode rows continue the reference's text positions).
static void run_case(const char* name, const std::vector<Seg>& segs, const std::vector<MropePicture>& pics, int chunk,
                     int decode) {
    std::vector<Seg> full = segs;
    full.push_back(Seg{decode, -1});
    const auto ref = hf_rope_index(full, pics);
    const Seq q = tokens_of(full, pics);
    const int n_prompt = int(q.ids.size()) - decode;
    MropePlanner pl, fast;
    std::vector<int32_t> pos, fast_pos;
    int mism = 0;
    auto check_rows = [&](int seq0, int M, bool all_text, int pos0) {
        for (int m = 0; m < M; ++m) {
            const Pos3& r = ref[size_t(seq0 + m)];
            int t, h, w, e;
            if (all_text) {
                t = h = w = e = pos0 + m;
            } else {
                t = pos[size_t(0) * M + m]; h = pos[size_t(1) * M + m]; w = pos[size_t(2) * M + m]; e = pos[size_t(3) * M + m];
            }
            if (t != r[0] || h != r[1] || w != r[2] || e != t) {
                if (mism++ < 5)
                    std::fprintf(stderr, "  %s chunk %d row %d: got (%d,%d,%d,%d) want (%d,%d,%d)\n", name, chunk, seq0 + m,
                                 t, h, w, e, r[0], r[1], r[2]);
            }
            if (q.pic_of[size_t(seq0 + m)] < 0 && !all_text)
                CHECK(t == h && h == w, "%s text row %d not equal on all axes", name, seq0 + m);
        }
    };
    auto plan = [&](int seq0, int M) {
        auto lookup = [&](int m) -> const MropePicture* {
            const int p = q.pic_of[size_t(seq0 + m)];
            return p < 0 ? nullptr : &pics[size_t(p)];
        };
        int pos0 = -1;
        const bool all_text = pl.plan(seq0, M, q.ids.data() + seq0, lookup, pos, pos0);
        bool any_pic = false;
        for (int m = 0; m < M; ++m) any_pic |= q.pic_of[size_t(seq0 + m)] >= 0;
        CHECK(all_text == !any_pic, "%s: all_text flag wrong at %d", name, seq0);
        if (all_text) CHECK(pos0 == seq0 + pl.delta(), "%s: pos0 %d != seq %d + delta %d", name, pos0, seq0, pl.delta());
        // Exercise the scalar continuation and ensure it does not touch staged positions.
        const auto staged_before = fast_pos;
        int fast_base = -1;
        if (any_pic) {
            CHECK(!fast.plan(seq0, M, q.ids.data() + seq0, lookup, fast_pos, fast_base), "%s: picture path", name);
            CHECK(fast_pos == pos, "%s: picture axes differ at %d", name, seq0);
        } else {
            fast_base = fast.plan_text(seq0);
            CHECK(fast_pos == staged_before, "%s: scalar path overwrote staging", name);
        }
        CHECK(fast_base == pos0 && fast.delta() == pl.delta() && fast.run_open() == pl.run_open(),
              "%s: fast and reference planner disagree at %d", name, seq0);
        check_rows(seq0, M, all_text, pos0);
    };
    for (int off = 0; off < n_prompt; off += chunk) plan(off, std::min(chunk, n_prompt - off));
    for (int k = 0; k < decode; ++k) {
        plan(n_prompt + k, 1);
        // Post-picture decode is exactly the 1D continuation: rope position = seq + delta, delta constant.
        CHECK(n_prompt + k + pl.delta() == ref[size_t(n_prompt + k)][0], "%s decode %d", name, k);
    }
    // delta = last rope position + 1 - sequence length (HF mrope_position_deltas).
    if (!ref.empty())
        CHECK(pl.delta() == ref.back()[0] + 1 - int(ref.size()), "%s: delta %d != HF %d", name, pl.delta(),
              ref.back()[0] + 1 - int(ref.size()));
    CHECK(mism == 0, "%s chunk %d: %d mismatching rows", name, chunk, mism);
}

static void test_planner() {
    // Text only: idle planner, positions = sequence index (the unchanged 1D path).
    {
        MropePlanner pl;
        std::vector<int32_t> ids(300), pos;
        for (int i = 0; i < 300; ++i) ids[size_t(i)] = i;
        auto none = [](int) -> const MropePicture* { return nullptr; };
        for (int off = 0; off < 300; off += 37) {
            int pos0 = -1;
            const int M = std::min(37, 300 - off);
            CHECK(pl.plan(off, M, ids.data() + off, none, pos, pos0), "text chunk not all text");
            CHECK(pos0 == off, "text pos0 %d != %d", pos0, off);
            for (int a = 0; a < MROPE_AXES; ++a)
                for (int m = 0; m < M; ++m) CHECK(pos[size_t(a) * M + m] == off + m, "text axis %d row %d", a, off + m);
        }
        CHECK(pl.idle() && pl.delta() == 0, "text-only planner left idle state");
    }
    const int32_t id0 = int32_t(1) << 30;
    std::vector<MropePicture> pics = {
        {id0, 1, 12, 16},          // 192 rows, wide
        {id0 + 192, 1, 24, 6},     // 144 rows, tall
        {id0 + 336, 1, 1, 1},      // 1 row (extent 1 = rows: delta unchanged)
        {id0 + 337, 2, 3, 2},      // grid_t = 2 (temporal axis)
        {id0 + 349, 1, 23, 23},    // 529 rows: spans several 256-row chunks
    };
    const std::vector<std::vector<Seg>> cases = {
        {{5, -1}, {0, 0}, {7, -1}},                              // one picture between text
        {{0, 1}, {3, -1}},                                       // picture first
        {{4, -1}, {0, 0}, {0, 1}, {2, -1}, {0, 2}, {0, 3}, {9, -1}},  // back-to-back pictures, 1-row picture, grid_t 2
        {{2, -1}, {0, 0}, {0, 0}, {1, -1}},                      // the same picture twice in a row
        {{11, -1}, {0, 4}, {3, -1}, {0, 1}, {1, -1}},            // long picture across chunks + another
        {{6, -1}, {0, 4}},                                       // prompt ends inside / right after a picture
    };
    const char* names[] = {"one", "first", "multi", "twice", "long", "tail"};
    for (size_t c = 0; c < cases.size(); ++c)
        for (int chunk : {1, 2, 7, 64, 255, 256, 100000}) run_case(names[c], cases[c], pics, chunk, 5);

    // Spot values for the spec example: 5 text, a 12 x 16 picture at base 5, text after at 5 + 16 = 21.
    {
        const auto ref = hf_rope_index({{5, -1}, {0, 0}, {2, -1}}, pics);
        CHECK(ref[5] == (Pos3{5, 5, 5}) && ref[5 + 15] == (Pos3{5, 5, 20}) && ref[5 + 16] == (Pos3{5, 6, 5}) &&
                  ref[5 + 191] == (Pos3{5, 16, 20}) && ref[5 + 192] == (Pos3{21, 21, 21}),
              "reference spot values");
        MropePlanner pl;
        const Seq q = tokens_of({{5, -1}, {0, 0}, {2, -1}}, pics);
        std::vector<int32_t> pos;
        int pos0 = 0;
        auto lookup = [&](int m) -> const MropePicture* { return q.pic_of[size_t(m)] < 0 ? nullptr : &pics[0]; };
        pl.plan(0, int(q.ids.size()), q.ids.data(), lookup, pos, pos0);
        CHECK(pl.delta() == 16 - 192, "delta after one 12 x 16 picture = %d", pl.delta());
        pl.reset();
        CHECK(pl.idle(), "reset() does not clear the planner");
    }
    // A row outside its picture grid is refused.
    {
        MropePlanner pl;
        std::vector<int32_t> pos;
        const int32_t bad = pics[2].first_id + 1;
        int pos0 = 0;
        bool threw = false;
        try { pl.plan(0, 1, &bad, [&](int) { return &pics[2]; }, pos, pos0); } catch (const std::out_of_range&) { threw = true; }
        CHECK(threw, "out-of-grid row accepted");
    }
}

// ---- Device: launch_mrope vs a double host rotation, and its text rows vs launch_rope (bit-exact).
static void test_device() {
    sycl::device dev;
    try {
        dev = sycl::device(sycl::default_selector_v);
    } catch (const std::exception& e) {
        std::printf("SKIPPED device check: no SYCL device (%s)\n", e.what());
        return;
    }
    if (dev.is_gpu() && !std::getenv("B70_TEST_MROPE_GPU")) {
        std::printf("SKIPPED device check: default device is a GPU (set ONEAPI_DEVICE_SELECTOR=opencl:cpu, or "
                    "B70_TEST_MROPE_GPU=1 to use it)\n");
        return;
    }
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("device check on: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    const int H = 3, HD = 256, RD = 64;
    const float theta = 1.0e7f;   // qwen35.rope.freq_base
    MropeLayout lay;
    lay.s[0] = 11; lay.s[1] = 11; lay.s[2] = 10;
    // Rows: 3 text rows at 40..42, 6 rows of a 2 x 3 picture at base 43, 2 text rows at 46, 47; one row at a large
    // position (picture row with distinct axes far into a long context).
    struct Row { int t, h, w; };
    const std::vector<Row> rows = {{40, 40, 40}, {41, 41, 41}, {42, 42, 42}, {43, 43, 43}, {43, 43, 44}, {43, 43, 45},
                                   {43, 44, 43}, {43, 44, 44}, {43, 44, 45}, {46, 46, 46}, {47, 47, 47},
                                   {200000, 200017, 200031}};
    const int M = int(rows.size());
    std::vector<int32_t> pos(size_t(MROPE_AXES) * M);
    for (int m = 0; m < M; ++m) {
        pos[size_t(m)] = rows[size_t(m)].t;
        pos[size_t(M) + m] = rows[size_t(m)].h;
        pos[size_t(2 * M) + m] = rows[size_t(m)].w;
        pos[size_t(3 * M) + m] = rows[size_t(m)].t;
    }
    std::vector<float> x(size_t(M) * H * HD);
    std::mt19937 rng(15);
    std::uniform_real_distribution<float> U(-2.0f, 2.0f);
    for (auto& v : x) v = U(rng);

    float* d_buf = sycl::malloc_device<float>(x.size(), q);
    float* d_ref = sycl::malloc_device<float>(x.size(), q);
    int32_t* d_pos = sycl::malloc_device<int32_t>(pos.size(), q);
    q.memcpy(d_buf, x.data(), x.size() * sizeof(float)).wait_and_throw();
    q.memcpy(d_pos, pos.data(), pos.size() * sizeof(int32_t)).wait_and_throw();
    launch_mrope(q, d_buf, d_pos, M, H, HD, RD, theta, lay);
    std::vector<float> y(x.size());
    q.memcpy(y.data(), d_buf, y.size() * sizeof(float)).wait_and_throw();

    // (1) Rows with t == h == w (5 text rows + the picture's first row) are bit-identical to the shared 1D
    //     launch_rope (neox) at the same position.
    int text_rows = 0, bit_diff = 0;
    for (int m = 0; m < M; ++m) {
        const Row r = rows[size_t(m)];
        if (r.t != r.h || r.h != r.w) continue;
        ++text_rows;
        q.memcpy(d_ref, x.data() + size_t(m) * H * HD, size_t(H) * HD * sizeof(float)).wait_and_throw();
        b70::launch_rope(q, d_ref, 1, H, HD, RD, r.t, theta, true, nullptr);
        std::vector<float> z(size_t(H) * HD);
        q.memcpy(z.data(), d_ref, z.size() * sizeof(float)).wait_and_throw();
        bit_diff += std::memcmp(z.data(), y.data() + size_t(m) * H * HD, z.size() * sizeof(float)) != 0;
    }
    CHECK(text_rows == 6 && bit_diff == 0, "text rows vs launch_rope: %d of %d differ", bit_diff, text_rows);

    // (2) Every row against a double-precision rotation with the per-pair axis position; pass-through dims untouched.
    double max_err = 0.0;
    int untouched_diff = 0;
    for (int m = 0; m < M; ++m)
        for (int h = 0; h < H; ++h) {
            const float* in = x.data() + (size_t(m) * H + h) * HD;
            const float* out = y.data() + (size_t(m) * H + h) * HD;
            for (int i = 0; i < RD / 2; ++i) {
                const int a = i % 3;   // interleaved [11, 11, 10]: pair i -> t, h, w by i % 3
                const int p = a == 0 ? rows[size_t(m)].t : a == 1 ? rows[size_t(m)].h : rows[size_t(m)].w;
                const double freq = std::pow(double(theta), -2.0 * i / RD);
                const double ang = double(p) * freq;
                const double r0 = in[i] * std::cos(ang) - in[i + RD / 2] * std::sin(ang);
                const double r1 = in[i] * std::sin(ang) + in[i + RD / 2] * std::cos(ang);
                // fp32 angle rounding dominates far into the context: about 2^-24 * p * |x| (|x| <= 2) per pair.
                const double tol = 1e-5 + 2.4e-7 * double(p);
                const double e = std::max(std::fabs(r0 - out[i]), std::fabs(r1 - out[i + RD / 2]));
                max_err = std::max(max_err, e / tol);
                CHECK(e <= tol, "row %d head %d pair %d err %.3g tol %.3g", m, h, i, e, tol);
            }
            untouched_diff += std::memcmp(in + RD, out + RD, size_t(HD - RD) * sizeof(float)) != 0;
        }
    CHECK(untouched_diff == 0, "%d heads changed dims past rope_dim", untouched_diff);

    // (3) Picture rows really use distinct axes: a row with (43, 43, 44) differs from 1D rope at 43 only on w pairs.
    {
        q.memcpy(d_ref, x.data() + size_t(4) * H * HD, size_t(H) * HD * sizeof(float)).wait_and_throw();
        b70::launch_rope(q, d_ref, 1, H, HD, RD, 43, theta, true, nullptr);
        std::vector<float> z(size_t(H) * HD);
        q.memcpy(z.data(), d_ref, z.size() * sizeof(float)).wait_and_throw();
        int wrong = 0;
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < RD / 2; ++i) {
                const float* got = y.data() + (size_t(4) * H + h) * HD;
                const float* one = z.data() + size_t(h) * HD;
                const bool same = got[i] == one[i] && got[i + RD / 2] == one[i + RD / 2];
                // w pairs (i % 3 == 2) must move, except pairs whose angle change is below fp32 resolution.
                if (i % 3 != 2 && !same) ++wrong;
                if (i % 3 == 2 && same && i < 12) ++wrong;
            }
        CHECK(wrong == 0, "picture row axis split wrong on %d pairs", wrong);
    }
    sycl::free(d_buf, q);
    sycl::free(d_ref, q);
    sycl::free(d_pos, q);
    std::printf("device check: text rows bit-exact vs launch_rope (%d rows), max err / tolerance %.3g\n", text_rows, max_err);
}

int main() {
    test_axis_map();
    test_planner();
    try {
        test_device();
    } catch (const sycl::exception& e) {
        std::printf("SKIPPED device check: SYCL error (%s)\n", e.what());
    }
    if (g_fail) {
        std::fprintf(stderr, "test_qwen35_mrope: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_qwen35_mrope: OK\n");
    return 0;
}
