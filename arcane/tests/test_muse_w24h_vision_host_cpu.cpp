#include "muse_glimmer_vision_host.hpp"
#include <filesystem>
#include <fstream>
#include <functional>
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

// Synthetic projector files: a complete header followed by a sparse data
// section, so a 3.8 GB BF16 file costs a few KB of disk.
struct Synthetic {
    struct Tensor { std::string name; std::vector<uint64_t> ne; uint32_t type; uint64_t offset = 0; };
    std::vector<std::pair<std::string,std::string>> keys; // name, wire type + value
    std::vector<Tensor> tensors;
    uint64_t align = 32;
    int64_t resize = 0;                       // added to the correct file size
    std::function<void(Synthetic&)> relocate; // runs after offsets are assigned

    template<class T> static std::string raw(T v) { return {reinterpret_cast<const char*>(&v), sizeof(v)}; }
    static std::string text(const std::string& v) { return raw(uint64_t(v.size())) + v; }
    static std::string u32(uint32_t v) { return raw(4u) + raw(v); }
    static std::string str(const std::string& v) { return raw(8u) + text(v); }
    static std::string flag(bool v) { return raw(7u) + raw(uint8_t(v)); }
    static std::string rgb(float v) { return raw(9u) + raw(6u) + raw(uint64_t(3)) + raw(v) + raw(v) + raw(v); }

    // proj(name) picks the type of each projection and mm.* weight.
    Synthetic(uint32_t file_type, const std::function<uint32_t(const std::string&)>& proj) {
        keys = {{"general.architecture",str("clip")}, {"general.type",str("mmproj")},
                {"general.name",str("Muse Glimmer 1.5 30B vision projector (for INT4)")},
                {"general.size_label",str("1.9B")}, {"general.file_type",u32(file_type)},
                {"general.quantization_version",u32(2)}, {"clip.has_vision_encoder",flag(true)},
                {"clip.use_gelu",flag(true)}, {"clip.vision.projector_type",str("muse-glimmer-1.5")},
                {"clip.vision.projection_dim",u32(6656)}, {"clip.vision.image_size",u32(896)},
                {"clip.vision.patch_size",u32(14)}, {"clip.vision.embedding_length",u32(1536)},
                {"clip.vision.feed_forward_length",u32(8960)}, {"clip.vision.block_count",u32(50)},
                {"clip.vision.attention.head_count",u32(16)}, {"clip.vision.spatial_merge_size",u32(2)},
                {"clip.vision.attention.layer_norm_epsilon",raw(6u)+raw(1e-5f)},
                {"clip.vision.image_mean",rgb(.5f)}, {"clip.vision.image_std",rgb(.5f)}};
        auto f32 = [&](const std::string& n, std::vector<uint64_t> d) { tensors.push_back({n,std::move(d),b70::GGML_F32}); };
        auto weight = [&](const std::string& n, uint64_t in, uint64_t out) { tensors.push_back({n,{in,out},proj(n)}); };
        for (auto n : {"v.patch_embd.weight","v.patch_embd.weight.1"}) f32(n,{14,14,3,1536});
        f32("v.position_embd.weight",{1536,1024});
        auto norm = [&](const std::string& n) { f32(n+".weight",{1536}); f32(n+".bias",{1536}); };
        norm("v.pre_ln"); norm("v.post_ln");
        for (int i = 0; i < 50; ++i) {
            const auto b = "v.blk." + std::to_string(i) + ".";
            norm(b+"ln1"); norm(b+"ln2");
            for (auto [n,in,out] : {std::tuple{"attn_q",1536,1536}, {"attn_k",1536,1536}, {"attn_v",1536,1536},
                                    {"attn_out",1536,1536}, {"ffn_up",1536,8960}, {"ffn_down",8960,1536}}) {
                weight(b+n+".weight",in,out);
                f32(b+n+".bias",{uint64_t(out)});
            }
        }
        weight("mm.0.weight",6144,4096); weight("mm.1.weight",4096,4096); weight("mm.2.weight",4096,6656);
    }
    Tensor& at(const std::string& n) {
        for (auto& t : tensors) if (t.name == n) return t;
        throw std::logic_error(n);
    }
    void key(const std::string& n, const std::string& v) {
        for (auto& k : keys) if (k.first == n) { k.second = v; return; }
        keys.emplace_back(n,v);
    }
    void write(const std::filesystem::path& path) {
        uint64_t end = 0;
        for (auto& t : tensors) {
            t.offset = (end + align - 1) / align * align;
            uint64_t n = 1;
            for (auto d : t.ne) n *= d;
            // Bytes per 256 values. Unknown types only need some plausible size.
            const uint64_t b = t.type == b70::GGML_F32 ? 1024 : t.type == b70::GGML_Q8_0 ? 272 :
                               t.type == b70::GGML_Q4_1 ? 160 : t.type == b70::GGML_Q4_K ? 144 : 512;
            end = t.offset + n * b / 256;
        }
        if (relocate) relocate(*this);
        std::string h = raw(0x46554747u) + raw(3u) + raw(uint64_t(tensors.size())) + raw(uint64_t(keys.size()));
        for (auto& [n,v] : keys) h += text(n) + v;
        for (auto& t : tensors) {
            h += text(t.name) + raw(uint32_t(t.ne.size()));
            for (auto d : t.ne) h += raw(d);
            h += raw(t.type) + raw(t.offset);
        }
        const uint64_t size = (h.size() + align - 1) / align * align + end;
        std::ofstream(path,std::ios::binary) << h;
        std::filesystem::resize_file(path, size + resize);
    }
};

void test_admission() {
    namespace fs = std::filesystem;
    using namespace b70;
    using S = Synthetic;
    struct TempFile {
        fs::path path = fs::temp_directory_path() /
            ("muse_w24h_" + std::to_string(uintptr_t(this)) + "_" + std::to_string(std::rand()) + ".gguf");
        ~TempFile() { std::error_code ec; fs::remove(path,ec); }
    } tmp;
    auto int4 = [](const std::string& n) -> uint32_t {
        if (n.starts_with("mm.")) return GGML_BF16;
        return n.find("attn_v") != n.npos || n.find("ffn_down") != n.npos ? GGML_Q8_0 : GGML_Q4_1;
    };
    auto all = [](uint32_t type) { return [type](const std::string&) { return type; }; };
    auto vit_q8 = [](const std::string& n) -> uint32_t { return n.starts_with("mm.") ? GGML_BF16 : GGML_Q8_0; };
    int turn = 0;
    auto mixed = [&](const std::string&) -> uint32_t { return ++turn % 2 ? GGML_BF16 : GGML_Q8_0; };

    // Returns {F32, Q4_1, Q8_0, BF16} tensor counts.
    auto admit = [&](S s, bool shared_loader = true) {
        s.write(tmp.path);
        MuseProjectorHeader gg(tmp.path.string());
        CHECK(validate_mmproj(gg).block_count == 50 && gg.tensors.size() == 810);
        std::array<int,4> n{};
        for (const auto& [name,t] : gg.tensors) {
            ++n[t.type == GGML_F32 ? 0 : t.type == GGML_Q4_1 ? 1 : t.type == GGML_Q8_0 ? 2 : 3];
            CHECK(uintptr_t(t.host_ptr - gg.file.data) % s.align == 0);
            CHECK(t.host_ptr + t.nbytes <= gg.file.data + gg.file.size);
        }
        if (shared_loader) { // GGUFFile cannot size Q4_1 rows
            GGUFFile general(tmp.path.string(), GGUFFile::SingleFileOnly{});
            CHECK(validate_mmproj(general).projection_dim == 6656);
        }
        return n;
    };
    using Counts = std::array<int,4>;
    CHECK(admit(S(3,int4),false) == Counts{507,200,100,3});
    CHECK(admit(S(32,all(GGML_BF16))) == Counts{507,0,0,303});
    CHECK(admit(S(7,vit_q8)) == Counts{507,0,300,3});
    CHECK(admit(S(7,all(GGML_Q8_0))) == Counts{507,0,303,0});
    const auto mix = admit(S(7,mixed));
    CHECK(mix[0] == 507 && mix[1] == 0 && mix[2] == 151 && mix[3] == 152);
    // Descriptive keys as written by other publishers, including string arrays.
    S labelled(32,all(GGML_BF16));
    labelled.key("general.name",S::str("Muse Glimmer 1.5 30B"));
    std::erase_if(labelled.keys,[](auto& k) { return k.first == "general.size_label"; });
    labelled.key("general.quantized_by",S::str("someone"));
    labelled.key("general.base_model.count",S::u32(1));
    labelled.key("general.tags",S::raw(9u)+S::raw(8u)+S::raw(uint64_t(2))+S::text("a")+S::text("image-text-to-text"));
    CHECK(admit(labelled)[3] == 303);
    std::erase_if(labelled.keys,[](auto& k) { return k.first == "general.quantization_version"; });
    CHECK(admit(labelled)[3] == 303); // only meaningful with quantized tensors
    S wide(32,all(GGML_BF16));
    wide.align = 64;
    wide.key("general.alignment",S::u32(64));
    CHECK(admit(wide)[3] == 303);

    // Every rejection must say what is wrong.
    using Words = std::initializer_list<std::string_view>;
    auto refused = [&](const char* loader, auto load, Words words) {
        std::string what;
        try { load(); } catch (const std::exception& e) { what = e.what(); }
        if (what.empty())
            throw std::runtime_error(std::string(loader) + " accepted a bad projector, wanted: " + std::string(*words.begin()));
        for (auto w : words)
            if (what.find(w) == what.npos)
                throw std::runtime_error(std::string(loader) + " message '" + what + "' lacks '" + std::string(w) + "'");
        ++checks;
    };
    auto refuse = [&](S s, Words words) {
        s.write(tmp.path);
        refused("MuseProjectorHeader", [&] { validate_mmproj(MuseProjectorHeader(tmp.path.string())); }, words);
    };
    // The same file through both loaders. GGUFFile itself catches some of
    // these first, in its own words.
    auto refuse_both = [&](S s, Words words, Words shared) {
        refuse(std::move(s), words);
        refused("GGUFFile", [&] { validate_mmproj(GGUFFile(tmp.path.string(), GGUFFile::SingleFileOnly{})); }, shared);
    };
    auto bf16 = [&](auto change) { S s(32,all(GGML_BF16)); change(s); return s; };
    auto q8 = [&](auto change) { S s(7,all(GGML_Q8_0)); change(s); return s; };
    auto typed = [&](const char* name, uint32_t type) { return bf16([&](S& s) { s.at(name).type = type; }); };

    // Types. The Q4_K_M message is the one users will meet, so check all of it.
    refuse(S(15,all(GGML_Q4_K)), {"v.blk.0.attn_q.weight","Q4_K (GGML type 12)","Q8_0","BF16","INT4"});
    refuse(typed("v.blk.31.ffn_up.weight",GGML_Q4_K), {"v.blk.31.ffn_up.weight","Q4_K"});
    refuse(typed("mm.1.weight",GGML_Q6_K), {"mm.1.weight","Q6_K"});
    refuse(typed("v.blk.3.attn_k.weight",GGML_F16), {"v.blk.3.attn_k.weight","F16"});
    refuse(typed("v.blk.3.attn_k.weight",99), {"v.blk.3.attn_k.weight","type 99"});
    refuse(typed("v.blk.3.attn_k.weight",GGML_F32), {"v.blk.3.attn_k.weight","F32"});
    refuse(typed("v.blk.49.attn_v.weight",GGML_Q4_1), {"v.blk.49.attn_v.weight","Q4_1"});
    refuse(typed("mm.0.weight",GGML_Q4_1), {"mm.0.weight","Q4_1"});
    refuse(typed("v.position_embd.weight",GGML_BF16), {"v.position_embd.weight","BF16","expected F32"});
    refuse(typed("v.patch_embd.weight",GGML_BF16), {"v.patch_embd.weight","BF16"});
    refuse(typed("v.patch_embd.weight.1",GGML_Q8_0), {"v.patch_embd.weight.1"});
    refuse(typed("v.blk.8.ln2.bias",GGML_BF16), {"v.blk.8.ln2.bias","BF16"});
    refuse(S(15,all(GGML_BF16)), {"general.file_type"});

    // Shapes and the tensor set.
    refuse(bf16([](S& s) { std::swap(s.at("mm.2.weight").ne[0],s.at("mm.2.weight").ne[1]); }), {"shape","mm.2.weight"});
    refuse(q8([](S& s) { std::swap(s.at("v.blk.5.ffn_up.weight").ne[0],s.at("v.blk.5.ffn_up.weight").ne[1]); }),
           {"shape","v.blk.5.ffn_up.weight"});
    refuse(q8([](S& s) { s.at("v.blk.5.attn_q.weight").ne[0] = 1520; }), {"v.blk.5.attn_q.weight"});
    refuse(bf16([](S& s) { s.at("v.blk.5.attn_q.weight").ne = {1536,1536,1}; }), {"shape","v.blk.5.attn_q.weight"});
    refuse(bf16([](S& s) { s.at("v.pre_ln.bias").ne = {1024}; }), {"shape","v.pre_ln.bias"});
    refuse(bf16([](S& s) { s.at("v.pre_ln.bias").ne = {0}; }), {"v.pre_ln.bias"});
    refuse(bf16([](S& s) { s.at("v.pre_ln.bias").ne = {uint64_t(1)<<62,8}; }), {"v.pre_ln.bias"});
    refuse(bf16([](S& s) { s.tensors.pop_back(); }), {"missing tensor mm.2.weight"});
    refuse(bf16([](S& s) { s.tensors.push_back({"mm.0.bias",{4096},GGML_F32}); }), {"unexpected tensor mm.0.bias"});
    refuse(bf16([](S& s) { s.tensors.push_back(s.tensors.front()); }), {"duplicate tensor v.patch_embd.weight"});

    // Offsets, alignment and file bounds.
    auto moved = [&](auto change) { return bf16([&](S& s) { s.relocate = change; }); };
    refuse_both(moved([](S& t) { t.at("v.blk.9.attn_q.bias").offset += 16; }),
                {"v.blk.9.attn_q.bias"}, {"Muse vision","v.blk.9.attn_q.bias"});
    refuse_both(moved([](S& t) { t.at("mm.1.weight").offset = uint64_t(1)<<40; }),
                {"mm.1.weight"}, {"out of bounds","mm.1.weight"});
    refuse_both(moved([](S& t) { t.at("mm.1.weight").offset = ~uint64_t(31); }),
                {"mm.1.weight"}, {"out of bounds","mm.1.weight"});
    refuse_both(moved([](S& t) { t.at("mm.1.weight").offset = t.at("mm.0.weight").offset; }),
                {"overlapping"}, {"Muse vision","overlapping"});
    // One aligned step into the previous tensor, not a shared start.
    refuse_both(moved([](S& t) { t.at("mm.2.weight").offset -= 32; }), {"overlapping"}, {"Muse vision","overlapping"});
    refuse_both(bf16([](S& s) { s.resize = -32; }), {"mm.2.weight"}, {"out of bounds","mm.2.weight"});
    refuse_both(q8([](S& s) { s.resize = -1; }), {"mm.2.weight"}, {"out of bounds","mm.2.weight"});
    auto declared = [&](uint32_t a) { return bf16([&](S& s) { s.key("general.alignment",S::u32(a)); }); };
    for (uint32_t a : {0u,48u}) refuse_both(declared(a), {"general.alignment"}, {"Invalid GGUF alignment"});
    for (uint32_t a : {1u,16u}) refuse_both(declared(a), {"general.alignment"}, {"Muse vision","general.alignment"});
    // Aligned to 32 but not to the 64 bytes that the header promises. Both
    // loaders accept the same file without the move.
    auto wide_moved = [&](uint64_t by) {
        return bf16([&](S& s) {
            s.align = 64;
            s.key("general.alignment",S::u32(64));
            s.relocate = [by](S& t) { t.at("mm.2.weight").offset += by; };
            s.resize = 64;
        });
    };
    CHECK(admit(wide_moved(0))[3] == 303);
    refuse_both(wide_moved(32), {"mm.2.weight"}, {"Muse vision","mm.2.weight"});

    // Metadata. Drop, then corrupt, each key the encoder relies on.
    const S reference(7,all(GGML_Q8_0));
    for (const auto& [name,value] : reference.keys) {
        if (name == "general.name" || name == "general.size_label") continue;
        refuse(q8([&](S& s) { std::erase_if(s.keys,[&](auto& k) { return k.first == name; }); }), {name});
        refuse(q8([&](S& s) { s.key(name,S::raw(10u)+S::raw(uint64_t(1))); }), {name}); // wrong wire type
        refuse(q8([&](S& s) { s.key(name,value.substr(0,value.size()-1) + char(value.back()^1)); }), {name});
        refuse(q8([&](S& s) { s.keys.emplace_back(name,value); }), {"duplicate key",name});
    }
    refuse(q8([](S& s) { s.key("clip.vision.window_size",S::u32(8)); }), {"clip.vision.window_size"});
    refuse(q8([](S& s) { s.key("general.tags",S::raw(9u)+S::raw(8u)+S::raw(~uint64_t(0))); }), {"metadata"});

    // A file cut anywhere inside its header must fail without reading past it.
    S(32,all(GGML_BF16)).write(tmp.path);
    for (uintmax_t size : {40000u,20000u,2000u,500u,100u,24u,23u,4u,1u}) {
        fs::resize_file(tmp.path,size);
        rejects([&] { MuseProjectorHeader gg(tmp.path.string()); });
    }
}

void test_disk(const std::filesystem::path& root, bool required) {
    namespace fs = std::filesystem;
    const auto projector = root / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
    const auto text = root / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    if (required && (!fs::is_regular_file(projector) || !fs::is_regular_file(text)))
        throw std::runtime_error("Expected the Muse INT4 model and projector together in " + root.string());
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

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("usage: test_muse_w24h_vision_host_cpu [GGUF directory]");
    test_size();
    test_grids();
    test_interpolation();
    test_rgb();
    test_operators();
    test_admission();
    test_disk(argc == 2 ? argv[1] : "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF", argc == 2);
    std::cout << "MUSE_VISION_HOST_PASS checks=" << checks << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
