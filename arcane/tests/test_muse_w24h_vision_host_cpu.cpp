#include "muse_glimmer_vision_host.hpp"
#include <filesystem>
#include <iostream>
#include <numeric>

using namespace b70::muse::vision;
namespace {
int checks = 0;
#define CHECK(...) do { ++checks; if (!(__VA_ARGS__)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (0)

template<class F> void rejects(F run) {
    try { run(); } catch (const std::exception&) { ++checks; return; }
    throw std::runtime_error("invalid input accepted");
}

void test_size() {
    CHECK(grid_size(896,896) == ImageSize{896,896});
    CHECK(grid_size(100,100) == ImageSize{112,112}); // same aspect, prefer more tokens
    CHECK(grid_size(500,1100) == ImageSize{504,1120});
    CHECK(grid_size(1100,500) == ImageSize{1120,504});
    CHECK(grid_size(1,1) == ImageSize{28,28});
    CHECK(grid_size(4000,3000) == ImageSize{2044,1540});
    CHECK(grid_size(9999999,6666666) == ImageSize{2184,1456});
    CHECK(grid_size(2000000000,2000000000) == ImageSize{1792,1792});
    CHECK(grid_size(2000,2000,16,3,25) == ImageSize{240,240});
    CHECK(grid_size(1000000,1) == ImageSize{999992,28}); // reference fallback
    for (int w = 17; w <= 5000; w += 113) {
        for (int h = 13; h <= 5000; h += 227) {
            auto [x,y] = grid_size(w,h);
            CHECK(x > 0 && y > 0 && x % 28 == 0 && y % 28 == 0 && x / 28 * (y / 28) <= 4096);
        }
    }
    rejects([] { grid_size(1,0); });
    rejects([] { grid_size(1,1,14,0); });
    rejects([] { grid_size(1,1,14,2,0); });
}

void test_plan(int w, int h, int win = 32, int merge = 2) {
    auto p = build_grid_plan(w,h,win,merge);
    CHECK(p.n_tok == w*h && p.n_out == w*h/(merge*merge));
    for (auto* v : {&p.sp_perm, &p.inv_perm, &p.ds_perm, &p.pos_w, &p.pos_h})
        CHECK(v->size() == size_t(p.n_tok));
    const int nx = (w+win-1)/win, ny = (h+win-1)/win;
    CHECK(p.sp_window_offsets.size() == size_t(nx*ny) && p.sp_window_lens.size() == size_t(nx*ny));
    std::vector<int> sp(w*h), ds(w*h);
    int off = 0;
    for (int j = 0; j < nx*ny; ++j) {
        const int x = (j%nx)*win, y = (j/nx)*win;
        const int width = std::min(win,w-x), height = std::min(win,h-y);
        CHECK(p.sp_window_offsets[j] == off && p.sp_window_lens[j] == width*height);
        for (int k = 0; k < width*height; ++k) {
            const int i = off+k;
            const int orig = (y+k/width)*w + x+k%width;
            CHECK(p.sp_perm[i] == orig && ++sp[orig] == 1);
            CHECK(p.inv_perm[orig] == i);
            CHECK(p.pos_w[i] == orig%w+1 && p.pos_h[i] == orig/w+1);
            const int d = p.ds_perm[i];
            CHECK(d >= 0 && d < w*h && ++ds[d] == 1);
            CHECK((d/w/merge)*(w/merge) + d%w/merge == i/(merge*merge));
            CHECK((d/w%merge)*merge + d%w%merge == i%(merge*merge));
        }
        off += p.sp_window_lens[j];
    }
    CHECK(off == p.n_tok);
}

void test_grids() {
    test_plan(2,2);
    test_plan(32,32);
    test_plan(64,64);
    test_plan(40,30);
    test_plan(34,66);
    test_plan(128,128);
    test_plan(15,21,4,3);
    rejects([] { build_grid_plan(35,32); });
    rejects([] { build_grid_plan(2,2,0); });
    rejects([] { build_grid_plan(1000000,1000000); });
    int global = 0, sparse = 0;
    for (int i = 0; i < 50; ++i) {
        CHECK(is_global_layer(i) == (i%4 == 3 || i == 49));
        is_global_layer(i) ? ++global : ++sparse;
    }
    CHECK(global == 13 && sparse == 37 && is_global_layer(49));
}

void test_interpolation() {
    std::vector<float> table(32*32*3);
    for (int i = 0; i < int(table.size()); ++i) table[i] = float((i*17 % 137)-70)/13;
    CHECK(interpolate_pos_embd(table,32,32,3) == table);
    auto small = interpolate_pos_embd(table,16,16,3);
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
            for (int c = 0; c < 3; ++c) {
                int i = (2*y*32+2*x)*3+c;
                CHECK(small[(y*16+x)*3+c] == (table[i]+table[i+3]+table[i+96]+table[i+99])*.25f);
            }

    // Half-pixel center at (x=1,y=1) maps to (0.7,1.5). Use four
    // channels of one-hot corner values to check each coefficient alone.
    std::vector<float> basis(32*32*4);
    for (int k = 0; k < 4; ++k) basis[((1+k/2)*32+k%2)*4+k] = 1;
    auto weights = interpolate_pos_embd(basis,40,24,4);
    const float dx = 1.5f / 1.25f - .5f;
    for (int k = 0; k < 4; ++k) CHECK(weights[41*4+k] == (k%2 ? dx : 1-dx)*.5f);

    auto out = interpolate_pos_embd(table,40,24,3);
    for (int y = 0; y < 24; ++y) {
        for (int x = 0; x < 40; ++x) {
            const float u = (x+.5f)/1.25f-.5f, v = (y+.5f)/.75f-.5f;
            const int ix = std::max(0,int(u)), iy = int(v);
            const float fx = std::max(0.f,u-ix), fy = v-iy;
            for (int c = 0; c < 3; ++c) {
                float expected = 0;
                for (int j = 0; j < 4; ++j) {
                    const int k = (iy+j/2)*32 + std::min(ix+j%2,31);
                    expected += table[3*k+c] * (j%2 ? fx : 1-fx) * (j/2 ? fy : 1-fy);
                }
                CHECK(out[(40*y+x)*3+c] == expected);
            }
        }
    }
    rejects([&] { interpolate_pos_embd(table,1,1,2); });
}

void test_rgb() {
    std::vector<uint8_t> src(4*3*3);
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(43*i+17);
    auto compare = [](const std::vector<float>& out, const std::vector<uint8_t>& pixels) {
        CHECK(out.size() == pixels.size());
        for (size_t i = 0; i < out.size(); ++i) CHECK(out[i] == (pixels[i]/255.f-.5f)/.5f);
    };
    compare(preprocess_rgb_stretch_bilinear(src,4,3,4,3), src);
    // Pillow Image.resize, RGB uint8, no padding. Rounding occurs between passes.
    compare(preprocess_rgb_stretch_bilinear(src,4,3,3,2),
            {58,101,144,85,128,171,111,154,197,63,106,149,90,133,176,116,159,202});
    compare(preprocess_rgb_stretch_lanczos(src,4,3,3,2),
            {64,107,150,84,127,170,103,146,189,70,113,156,90,133,176,109,152,195});
    compare(preprocess_rgb_stretch_bilinear(std::array<uint8_t,6>{0,1,255,255,2,0},2,1,3,1),
            {0,1,255,128,2,128,255,2,0});
    rejects([&] { preprocess_rgb_stretch_bilinear(src,4,2,2,2); });
}

void test_operators() {
    const std::vector<float> a{.5f,1,-1,5}, b{.5f,-2,0,-5};
    CHECK(sum_temporal_patch_conv(a,b) == std::vector<float>{1,-1,-1,0});
    rejects([&] { sum_temporal_patch_conv(a,{}); });
    auto p = build_grid_plan(4,2);
    std::vector<float> src(8*1536);
    std::iota(src.begin(),src.end(),0.f);
    const auto shuffled = pixel_shuffle_ref(src,p);
    CHECK(shuffled.size() == 2*6144);
    constexpr int gather[] = {0,1,4,5,2,3,6,7};
    for (int i = 0; i < 8; ++i)
        for (int c = 0; c < 1536; ++c)
            CHECK(shuffled[(i/4)*6144 + c*4+i%4] == gather[i]*1536+c);
    p.ds_perm[3] = 8;
    rejects([&] { pixel_shuffle_ref(src,p); });

    std::array<int32_t,2> w{3,11}, h{7,1};
    std::vector<float> q(2*16*96);
    for (int i = 0; i < int(q.size()); ++i) q[i] = float(i%19-9);
    const auto original = q;
    apply_rope_2d_ref(q,w,h);
    for (int row = 0; row < 32; ++row) {
        float x = w[row/16], y = h[row/16];
        for (int i = 0; i < 48; i += 2) {
            auto pair = [&](int k, float angle) {
                const float a = original[k], b = original[k+1];
                CHECK(q[k] == a*std::cos(angle) - b*std::sin(angle));
                CHECK(q[k+1] == b*std::cos(angle) + a*std::sin(angle));
            };
            pair(row*96+i,x);
            pair(row*96+i+48,y);
            x *= std::pow(1e4f,-1.f/24);
            y *= std::pow(1e4f,-1.f/24);
        }
    }
    rejects([&] { apply_rope_2d_ref(q,w,h,16,94); });
}

void test_disk() {
    namespace fs = std::filesystem;
    const fs::path root = "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF";
    const auto projector = root / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
    const auto text = root / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    if (fs::exists(projector)) {
        MuseProjectorHeader gg(projector.string());
        const auto cfg = validate_mmproj(gg);
        CHECK(cfg.projector_type == "muse-glimmer-1.5" && gg.tensors.size() == 810);
        CHECK(cfg.head_dim * cfg.head_count == cfg.embedding_length && cfg.head_dim == 96);
        CHECK(cfg.patch_temporal == 2 && cfg.sparse_factor == 4 && cfg.rope_theta == 10000.f);
        CHECK(cfg.pgrid == 32 && cfg.projection_dim == 6656 && cfg.merge == 2);
        std::array<int,31> types{};
        for (const auto& entry : gg.tensors) ++types.at(entry.second.type);
        CHECK(types[b70::GGML_F32] == 507 && types[b70::GGML_Q4_1] == 200 &&
              types[b70::GGML_Q8_0] == 100 && types[b70::GGML_BF16] == 3);
        std::cout << cfg.projector_type << " validated " << gg.tensors.size() << " tensors\n";
        gg.rgb.at("clip.vision.image_std")[2] = 0;
        rejects([&] { validate_mmproj(gg); });
        gg.rgb.at("clip.vision.image_std")[2] = .5f;
        auto& v = gg.tensors.at("v.blk.49.attn_v.weight");
        v.type = b70::GGML_Q4_1;
        rejects([&] { validate_mmproj(gg); });
        v.type = b70::GGML_Q8_0;
        auto& mm = gg.tensors.at("mm.2.weight");
        std::swap(mm.ne[0],mm.ne[1]);
        rejects([&] { validate_mmproj(gg); });
        std::swap(mm.ne[0],mm.ne[1]);
        gg.meta_i.at("clip.vision.spatial_merge_size") = 1;
        rejects([&] { validate_mmproj(gg); });
        gg.meta_i.at("clip.vision.spatial_merge_size") = 2;
        gg.meta_s.at("clip.vision.projector_type") = "muse-glimmer";
        rejects([&] { validate_mmproj(gg); });
        gg.meta_s.at("clip.vision.projector_type") = cfg.projector_type;
        CHECK(validate_mmproj(gg).block_count == 50);
        gg.tensors.erase("v.patch_embd.weight.1");
        rejects([&] { validate_mmproj(gg); });
    } else std::cout << "SKIPPED missing " << projector << '\n';
    if (fs::exists(text)) {
        b70::GGUFFile gg(text.string(), b70::GGUFFile::SingleFileOnly{});
        auto ids = resolve_vision_token_ids(gg);
        rejects([&] { validate_mmproj(gg); });
        CHECK(ids.image_start == 200080 && ids.patch == 200092 && ids.image_end == 200081);
        std::cout << "image_start=" << ids.image_start << " patch=" << ids.patch
                  << " image_end=" << ids.image_end << '\n';
    } else std::cout << "SKIPPED missing " << text << '\n';
}
} // namespace

int main() try {
    test_size();
    test_grids();
    test_interpolation();
    test_rgb();
    test_operators();
    test_disk();
    std::cout << "MUSE_VISION_HOST_PASS checks=" << checks << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
