// Wave-24L: standalone host/AOT/Card-5 gate for Muse uniform-Q4_K VNNI tiles.
#include "../src/models/xe2_q4k_muse_vnni_dpas.hpp"
#include "../src/models/xe2_q4k_muse_bf16x2_dpas.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace vnni = b70::q4k_muse_vnni;
namespace {
int checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

void put32(uint8_t* p, uint32_t v) { std::memcpy(p,&v,4); }

std::vector<uint8_t> weights(int n, int k, uint32_t seed = 7) {
    std::vector<uint8_t> w(size_t(n) * (k / 256) * 144);
    for (int row = 0; row < n; ++row) for (int b = 0; b < k / 256; ++b) {
        uint8_t* p = w.data() + (size_t(row) * (k / 256) + b) * 144;
        const uint16_t d = uint16_t(0x2600 + ((row + b) & 7));
        const uint16_t dm = uint16_t(0x1980 + ((row + 2 * b) & 3));
        std::memcpy(p,&d,2); std::memcpy(p+2,&dm,2);
        put32(p+4,0x01010101u);
        const uint32_t m = (row + 3 * b) & 63u;
        put32(p+8,(m | ((m & 48u) << 2)) * 0x01010101u);
        put32(p+12,(1u | ((m & 15u) << 4)) * 0x01010101u);
        for (int i = 0; i < 128; ++i) p[16+i] = uint8_t(seed + 37 * row + 71 * b + 19 * i);
    }
    return w;
}

std::vector<float> input(int m, int k) {
    std::vector<float> x(size_t(m) * k);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * .013f) * .2f + float(int(i % 11) - 5) * .001f;
    return x;
}

// Keep host storage aligned for the packed tile type.
struct Packed {
    std::vector<vnni::PackedUniformQ4KTile16x256> tiles;
    Packed(int n, int k) : tiles(vnni::packed_bytes(n,k) / vnni::kTileBytes) {}
    uint8_t* data() { return reinterpret_cast<uint8_t*>(tiles.data()); }
    size_t size() const { return tiles.size() * sizeof(tiles[0]); }
};

float dequant(const uint8_t* p, int col) {
    uint32_t h[4]; std::memcpy(h,p,16);
    const float d = b70::f16_bits_to_f32(uint16_t(h[0]));
    const float neg = -b70::f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u);
    return d * float(vnni::raw_nibble(p,col)) + neg;
}

float bf_round(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return std::bit_cast<float>(rounded & 0xffff0000u);
}

// When planes != 0, DPAS multiplies both d*q and neg_min by the BF16 activation plane(s).
std::vector<float> reference(const std::vector<uint8_t>& w, const std::vector<float>& x,
                             int n, int k, int m, int planes = 0) {
    std::vector<float> y(size_t(m) * n), rounded = x;
    if (planes) for (float& v : rounded) {
        const float hi = bf_round(v);
        v = planes == 1 ? hi : hi + bf_round(v - hi);
    }
    for (int row = 0; row < n; ++row) for (int token = 0; token < m; ++token) {
        double sum = 0;
        for (int b = 0; b < k / 256; ++b) {
            const uint8_t* src = w.data() + (size_t(row) * (k / 256) + b) * 144;
            uint32_t h[4];
            std::memcpy(h,src,sizeof(h));
            const float d = b70::f16_bits_to_f32(uint16_t(h[0]));
            const float neg = -b70::f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u);
            for (int col = 0; col < 256; ++col) {
                const size_t i = size_t(token) * k + b * 256 + col;
                const int code = (src[16 + (col / 64) * 32 + col % 32] >> (4 * ((col / 32) % 2))) & 15;
                sum += double(rounded[i]) * (d * code + neg);
            }
        }
        y[size_t(token) * n + row] = float(sum);
    }
    return y;
}

void accuracy(const std::vector<float>& got, const std::vector<float>& ref, int planes) {
    require(got.size() == ref.size(),"accuracy size");
    double dot = 0, aa = 0, bb = 0;
    float max_abs = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), "nonfinite result");
        max_abs = std::max(max_abs,std::abs(got[i]-ref[i]));
        dot += double(got[i])*ref[i]; aa += double(got[i])*got[i]; bb += double(ref[i])*ref[i];
    }
    const double cos = dot / std::sqrt(std::max(1.e-30,aa*bb));
    if (planes == 2) require(max_abs < 1.e-3f,"two-plane max_abs");
    else require(cos >= .9999,"one-plane cosine");
}

// Model the transposed 8-word load and the four K16 steps. Compare every
// interleaved BF16 pair's integer codes directly against the original block.
void check_transpose(const vnni::PackedUniformQ4KTile16x256& tile, const uint8_t* raw, size_t stride) {
    for (int grp = 0; grp < 4; ++grp) {
        uint32_t tr[128];
        for (int r = 0; r < 16; ++r) for (int j = 0; j < 8; ++j)
            tr[j*16+r] = tile.q[r][8*grp+j];
        for (int sub = 0; sub < 4; ++sub) {
            uint16_t codes[256] = {};
            for (int j = 0; j < 4; ++j) for (int r = 0; r < 16; ++r) {
                const uint32_t u = tr[(sub&1)*64+j*16+r] >> ((sub&2) ? 4 : 0);
                codes[j*64+2*r]      =  u        & 15u;
                codes[j*64+2*r+1]    = (u >>  8) & 15u;
                codes[j*64+2*r+32]   = (u >> 16) & 15u;
                codes[j*64+2*r+33]   = (u >> 24) & 15u;
            }
            for (int k = 0; k < 16; ++k) for (int r = 0; r < 16; ++r)
                require(codes[(k/2)*32+2*r+(k&1)] == vnni::raw_nibble(raw+r*stride,64*grp+16*sub+k),
                        "K16 VNNI pair order");
        }
    }
}

void host_tests() {
    require(!vnni::vnni_verify(3,50512,5), "small M crossover");
    require(!vnni::vnni_verify(4,16368,5), "small width crossover");
    require(vnni::vnni_verify(4,16384,5), "wide M=4 crossover");
    require(!vnni::vnni_verify(4,202048,6), "higher minimum disables wide M=4 crossover");
    require(vnni::vnni_verify(5,128,5), "default M=5 crossover");
    require(vnni::vnni_verify(2,128,2), "custom crossover");
    require(vnni::vnni_verify(7,202048,5), "DFlash-2 head crossover");
    for (int width : {640,2032,2048,2064,2080,2560,6656,19968,50512}) for (int m = 9; m <= 256; ++m) {
        const int tiles = (m+7)/8, mt = vnni::prefill_mtiles(m);
        const bool wide = vnni::prefill_wide(m,width);
        require(mt == (m <= 64 ? 1 : 2),"prefill tile count");
        require(wide == (m > 64 && width >= 2048),"wide prefill dispatch");
        require(vnni::prefill_wide(m,width,32|128|256) == wide,"aligned prefill4 dispatch");
        require(!vnni::prefill_wide(m,width,32|144|256),"unaligned prefill4 dispatch");
        if (wide) {
            const int gx = int(vnni::prefill_wide_workers(width));
            require(gx % 4 == 0 && (gx-4)*32 < width && gx*32 >= width,"wide N coverage");
        }
        const int group_size = wide ? 2 : 8;
        const int workers = wide ? (tiles+3)/4*2 : vnni::prefill_workers(tiles,mt);
        require(workers % group_size == 0 && (workers-group_size)*mt < tiles,"whole prefill groups");
        int visits[256] = {};
        for (int worker = 0; worker < workers; ++worker) {
            const int base = worker*mt*8;
            for (int i = base; i < std::min(m,base+mt*8); ++i) ++visits[i];
        }
        for (int i = 0; i < m; ++i) require(visits[i] == 1,"prefill row coverage");
    }
    for (int n : {16,32,48}) for (int k : {256,512,768}) {
        auto raw = weights(n,k);
        // Break the synthetic low nibble's 16-byte period so a swapped
        // K16 half cannot pass the transposed load check by coincidence.
        for (size_t i = 0; i < raw.size(); i += 144)
            for (int j = 0; j < 128; ++j) raw[i+16+j] ^= uint8_t(j/16);
        Packed packed(n,k);
        std::memset(packed.data(), 0xa5, packed.size());
        require(vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),n,k,packed.data()),"uniform pack");
        const size_t stride = size_t(k/256)*144;
        for (int row = 0; row < n; row += 16) for (int b = 0; b < k/256; ++b)
            check_transpose(packed.tiles[size_t(row/16)*(k/256)+b],raw.data()+row*stride+b*144,stride);
        require(packed.size() * 144 == raw.size() * 136,"2176/2304 byte ratio");
        for (int row = 0; row < n; ++row) for (int b = 0; b < k / 256; ++b) {
            const auto* src = raw.data() + (size_t(row) * (k / 256) + b) * 144;
            const auto* t = &packed.tiles[size_t(row / 16) * (k / 256) + b];
            uint32_t h[4]; std::memcpy(h,src,16);
            require(t->d[row&15] == b70::f16_bits_to_f32(uint16_t(h[0])),"exact d");
            require(t->neg_min[row&15] == -b70::f16_bits_to_f32(uint16_t(h[0]>>16))*float(h[2]&63u),"exact min");
            require(std::memcmp(t->q[row&15],src+16,128) == 0,"row-major Q4_K payload");
            for (int half = 0; half < 2; ++half) for (int lane = 0; lane < 16; ++lane) {
                uint32_t word;
                std::memcpy(&word, src + 4 * (4 + half * 16 + lane), sizeof(word));
                require(vnni::simt_word(t,row&15,half,lane) == word,"SIMT raw word round trip");
            }
        }
        auto bad = raw; bad[4] = 0;
        require(!vnni::pack_uniform_q4k_rows_to_vnni(bad.data(),n,k,packed.data()),"nonuniform rejection");
        auto ref = reference(raw,input(2,k),n,k,2);
        require(ref.size() == size_t(2*n),"FP32 reference");
    }
    auto raw = weights(16,256);
    Packed out(16,256);
    require(!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),17,256,out.data()),"N%16 rejection");
    require(!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),16,128,out.data()),"short K rejection");
    require(!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),16,384,out.data()),"K%256 rejection");
    require(!vnni::pack_uniform_q4k_rows_to_vnni(nullptr,16,256,out.data()),"null source rejection");
    require(!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),16,256,nullptr),"null destination rejection");
    Packed extra(32,256);
    require(!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),16,256,extra.data()+1),"misaligned destination");
    {
        constexpr int chunk = 2048, count = chunk + 48, k = 19968, stride = k / 256 * 144;
        auto rows = weights(count,k);
        Packed whole(count,k), staged(chunk,k), serial(count,k);
        require(vnni::uniform_rows(rows.data(),count,k),"parallel uniform scan");
        require(vnni::pack_uniform_q4k_rows_to_vnni(rows.data(),count,k,whole.data()),"parallel pack");
        for (int row = 0; row < count; row += 16) {
            const auto* src = rows.data() + size_t(row) * stride;
            require(vnni::uniform_rows(src,16,k),"single tile scan");
            require(vnni::pack_uniform_q4k_rows_to_vnni(src,16,k,
                    serial.data() + vnni::packed_bytes(row,k)),"single tile pack");
        }
        require(std::memcmp(whole.data(),serial.data(),whole.size()) == 0,"parallel vs serial tiles");
        for (int row = 0; row < count; row += chunk) {
            const int nr = std::min(chunk,count - row);
            std::memset(staged.data(),0xa5,staged.size());
            require(vnni::pack_uniform_q4k_rows_to_vnni(rows.data()+size_t(row)*stride,nr,k,staged.data()),
                    "staged pack");
            const auto bytes = vnni::packed_bytes(nr,k);
            require(std::memcmp(staged.data(),serial.data()+vnni::packed_bytes(row,k),bytes) == 0,
                    "staged chunk identity");
            require(std::all_of(staged.data()+bytes,staged.data()+staged.size(),
                                [](uint8_t v){ return v == 0xa5; }),"tail staging guard");
        }
        rows[rows.size()-144+4] = 0;
        require(!vnni::uniform_rows(rows.data(),count,k),"parallel nonuniform tail scan");
        require(!vnni::pack_uniform_q4k_rows_to_vnni(rows.data(),count,k,whole.data()),
                "parallel nonuniform tail pack");
    }
    // Host FP32 comparison of one/two BF16 activation planes and exact SIMT dequant.
    const int n=16,k=256,m=8; auto x=input(m,k); auto ref=reference(raw,x,n,k,m);
    for (int planes : {1,2}) {
        std::vector<float> got(size_t(m)*n,0.f);
        for (int row=0;row<n;++row) for (int token=0;token<m;++token) for (int col=0;col<k;++col) {
            const float a=x[size_t(token)*k+col], hi=bf_round(a), lo=planes==2?bf_round(a-hi):0.f;
            got[size_t(token)*n+row] += (hi+lo)*dequant(raw.data()+size_t(row)*144,col);
        }
        accuracy(got,ref,planes);
    }
    for (int ks : {1,2,4,8}) {
        require(vnni::choose_ks(ks,8,16,2048)==ks,"K-split selector");
        require(vnni::choose_ks(ks,8,17,2048)==0,"K-split N guard");
    }
    for (int n : {128, 256}) {
        require(vnni::select_project_ks(8,n,2048) == 8, "small-N occupancy");
        require(vnni::select_gate_up_ks(8,n,2048) == 8, "small-N gate occupancy");
        for (int m = 1; m <= 8; ++m)
            require(vnni::select_project_ks(m,n,6656) == 8, "Muse K/V occupancy");
    }
    for (int blocks : {26,78}) for (int ks : {1,2,4,8}) {
        int begin = vnni::partition_start(blocks,0,ks);
        require(begin == 0, "first split starts at block zero");
        for (int part = 1; part <= ks; ++part) {
            const int end = vnni::partition_start(blocks,part,ks);
            require(end - begin >= blocks / ks && end - begin <= (blocks + ks - 1) / ks,
                    "balanced whole-block split");
            begin = end;
        }
        require(begin == blocks, "last split covers the final block");
    }
    require(vnni::select_project_ks(8,6656,19968)==4, "down_tp1 occupancy");
    require(vnni::select_gate_up_ks(8,4992,6656)==4, "ff_tp4 occupancy within dual partial cap");
    require(vnni::select_project_ks(8,4096,6656)==8, "wq_tp1 occupancy");
    require(vnni::select_project_ks(8,6656,4096)==4, "wo_tp1 occupancy");
    const int ns[4] = {128,128,128,128};
    require(vnni::select_project4_ks(8,ns,2048) == 8, "four-way occupancy");
    const int wide[4] = {2048,2048,2048,2048};
    require(!vnni::choose_ks(8,8,vnni::project4_width(wide),2048), "combined partial capacity");
    require(vnni::select_ks(8,8,vnni::project4_width(wide),2048) == 4, "reduce oversized split");
    require(vnni::select_project_ks(8,50512,6656) == 1, "unsplit head needs no partials");
    require(!vnni::choose_ks(8,8,8192,2048), "partial capacity");
    require(vnni::select_project_ks(8,256,512) == 2, "small K limits split");
    std::printf("HOST_W24L_VNNI_PASS checks=%d tile_bytes=%d\n",checks,vnni::kTileBytes);
}

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_XE_LPG
struct Buffer {
    sycl::queue& q;
    void* p;
    Buffer(sycl::queue& q, size_t bytes) : q(q), p(sycl::aligned_alloc_device(64,bytes,q)) {
        require(p,"USM allocation");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p,q); }
    template<class T> T* as() { return static_cast<T*>(p); }
};

struct Matrix {
    int n;
    std::vector<uint8_t> raw;
    Packed packed;
    Buffer rw, pw;
    b70::DevWeight weight;

    Matrix(sycl::queue& q, int n, int k, unsigned seed = 7)
        : n(n), raw(weights(n,k,seed)), packed(n,k), rw(q,raw.size()), pw(q,packed.size()),
          weight{rw.as<uint8_t>(),b70::GGML_Q4_K,n,k,1,size_t(k/256*144),0,raw.size()} {
        require(vnni::pack_uniform_q4k_rows_to_vnni(raw.data(),n,k,packed.data()),"GPU pack");
        q.memcpy(rw.p,raw.data(),raw.size());
        q.memcpy(pw.p,packed.data(),packed.size());
    }
};

std::vector<float> read(sycl::queue& q, const float* p, size_t count) {
    std::vector<float> values(count);
    q.memcpy(values.data(),p,count*sizeof(float)).wait_and_throw();
    return values;
}

void exact(sycl::queue& q, const float* a, const float* b, int count, const char* what) {
    const auto expected = read(q,a,count);
    const auto got = read(q,b,count);
    require(std::memcmp(expected.data(),got.data(),count*sizeof(float)) == 0,what);
}

void check_dpas(sycl::queue& q, const float* y, const std::vector<float>& ref, const char* what) {
    auto got = read(q,y,ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(std::abs(got[i] - ref[i]) < 1.e-3f + 1.e-5f * std::abs(ref[i]))) {
            std::fprintf(stderr,"%s i=%zu got=%g expected=%g\n",what,i,got[i],ref[i]);
            throw std::runtime_error(what);
        }
        ++checks;
    }
}

// Check the whole output, including the unused rows after partial M tiles.
// weights() is periodic over 256 rows. Verify that fact before reusing the
// FP32 reference so large-N coverage does not require a huge host GEMM.
void wide_prefill(sycl::queue& q) {
    constexpr int k = 6656, max_m = 256, period = 256;
    constexpr int ns[] = {640,2560,6656,19968};
    auto host_x = input(max_m,k);
    Buffer dx(q,host_x.size()*4), pack(q,2*max_m*k*sizeof(vnni::bf16)), sums(q,max_m*(k/256)*4);
    q.memcpy(dx.p,host_x.data(),host_x.size()*4);
    Matrix matrices[] = {{q,ns[0],k,43},{q,ns[1],k,29},{q,ns[2],k,127},{q,ns[3],k,71}};
    const uint8_t* w[4];
    float* y[4];
    std::vector<float> ref[4];
    constexpr int stride_m = max_m + 8;
    Buffer out(q,stride_m*vnni::project4_width(ns)*4);
    for (int i = 0, off = 0; i < 4; ++i) {
        const auto& raw = matrices[i].raw;
        const size_t repeat = size_t(period)*(k/256)*144;
        require(std::memcmp(raw.data(),raw.data()+repeat,raw.size()-repeat)==0,"weight periodicity");
        ref[i] = reference(raw,host_x,period,k,max_m);
        w[i] = matrices[i].pw.as<uint8_t>();
        y[i] = out.as<float>() + off;
        off += stride_m*ns[i];
    }
    auto* x = dx.as<float>();
    auto* p = pack.as<vnni::bf16>();
    auto* sx = sums.as<float>();
    float worst_abs = 0;
    double min_cos = 1;
    for (int m : {9,17,48,65,128,131,255,256}) for (int planes : {1,2}) {
        vnni::pack_prefill_input(q,x,p,sx,m,k,planes);
        for (bool fused : {false,true}) {
            q.memset(out.p,0xff,stride_m*vnni::project4_width(ns)*4);
            if (fused) vnni::dpas_prefill4(q,w,x,y,ns,k,m,p,sx,planes,true);
            else for (int i = 0; i < 4; ++i)
                vnni::dpas_prefill(q,w[i],x,y[i],ns[i],k,m,p,sx,planes,true);
            for (int i = 0; i < 4; ++i) {
                const int n = ns[i];
                auto values = read(q,y[i],stride_m*n);
                double dot = 0, aa = 0, bb = 0;
                float err = 0;
                for (int token = 0; token < m; ++token) for (int row = 0; row < n; ++row) {
                    const float a = values[token*n+row], b = ref[i][token*period+row%period];
                    require(std::isfinite(a),"nonfinite prefill");
                    err = std::max(err,std::abs(a-b));
                    dot += double(a)*b;
                    aa += double(a)*a;
                    bb += double(b)*b;
                }
                require(std::all_of(values.begin()+m*n,values.end(),
                        [](float v){ return std::bit_cast<uint32_t>(v) == 0xffffffffu; }),"prefill overstore");
                if (planes == 2) {
                    worst_abs = std::max(worst_abs,err);
                    require(err < 1.e-3f,"prefill two-plane max_abs");
                } else {
                    const double cos = dot / std::sqrt(aa*bb);
                    min_cos = std::min(min_cos,cos);
                    require(cos >= .9999,"prefill one-plane cosine");
                }
            }
        }
    }
    std::printf("PREFILL_NUMERICS_PASS M=9,17,48,65,128,131,255,256 N=640,2560,6656,19968 "
                "K=%d two_max_abs=%.9g one_min_cos=%.9g\n",k,worst_abs,min_cos);
}

void gpu_tests(sycl::queue& q) {
    Buffer partials(q,vnni::kMaxPartialsFloats*sizeof(float));
    // Nine 16-column groups exercise both projection boundaries and padded workers.
    constexpr int ns[4] = {32,32,16,64};
    constexpr int n = ns[0], total = ns[0]+ns[1]+ns[2]+ns[3];
    for (int k : {256,512,768,2048,6656,19968}) {
        Matrix matrices[] = {{q,ns[0],k,7},{q,ns[1],k,53},{q,ns[2],k,29},{q,ns[3],k,71}};
        const b70::DevWeight* raw[4];
        const uint8_t* packed[4];
        Buffer expected(q,8*total*4), got(q,8*total*4);
        float *a[4], *y[4];
        for (int i = 0, off = 0; i < 4; ++i) {
            raw[i] = &matrices[i].weight;
            packed[i] = matrices[i].pw.as<uint8_t>();
            a[i] = expected.as<float>() + off;
            y[i] = got.as<float>() + off;
            off += 8 * ns[i];
        }
        auto host_x = input(8,k);
        Buffer dx(q,host_x.size()*4), pack(q,16*k*sizeof(vnni::bf16)), sums(q,8*(k/256)*4);
        q.memcpy(dx.p,host_x.data(),host_x.size()*4);
        auto* x = dx.as<float>();
        auto* p = pack.as<vnni::bf16>();
        auto* sx = sums.as<float>();
        auto poison = [&]{ q.memset(got.p,0xff,8*total*4); };
        if (k == 256) {
            auto rejected = [](auto fn) {
                try { fn(); } catch (const std::invalid_argument&) { return true; }
                return false;
            };
            const uint8_t* missing[4] = {packed[0], packed[1], nullptr, packed[3]};
            require(rejected([&]{ vnni::simt_project4(q,missing,x,y,ns,k,1); }), "SIMT x4 null weight");
            require(rejected([&]{ vnni::simt_project4(q,packed,x,y,{32,32,15,64},k,1); }), "SIMT x4 width");
            require(rejected([&]{ vnni::simt_gate_up_swiglu(q,packed[0],nullptr,x,y[0],n,k,1); }),
                    "SIMT gate/up null weight");
            require(rejected([&]{ vnni::simt_gate_up_swiglu(q,packed[0],packed[1],x,y[0],n,k-1,1); }),
                    "SIMT gate/up short block");
        }
        auto check_simt = [&]<int M>() {
            // R=0 exercises production dispatch alongside the forced row counts.
            b70::q4k_uniform::project(q,*raw[0],x,a[0],M, ::b70::prof_emit);
            for (int r : {0,1,2,4}) {
                poison();
                if (r) vnni::simt_project_m<M>(q,packed[0],x,y[0],n,k,r);
                else vnni::simt_project(q,packed[0],x,y[0],n,k,M);
                exact(q,a[0],y[0],M*n,"SIMT 0-ULP project");
            }
            b70::q4k_uniform::project4(q,raw,x,a,M, ::b70::prof_emit);
            for (int r : {0,1,2,4}) {
                poison();
                if (r) vnni::simt_project4_m<M>(q,packed,x,y,ns,k,r);
                else vnni::simt_project4(q,packed,x,y,ns,k,M);
                for (int i = 0; i < 4; ++i) exact(q,a[i],y[i],M*ns[i],"SIMT 0-ULP project4");
            }
            b70::q4k_uniform::gate_up_swiglu(q,*raw[0],*raw[1],x,a[0],M, ::b70::prof_emit);
            for (int r : {0,1,2,4}) {
                poison();
                if (r) vnni::simt_gate_m<M>(q,packed[0],packed[1],x,y[0],n,k,r);
                else vnni::simt_gate_up_swiglu(q,packed[0],packed[1],x,y[0],n,k,M);
                exact(q,a[0],y[0],M*n,"SIMT 0-ULP gate/up");
            }
        };
        check_simt.template operator()<1>();
        check_simt.template operator()<2>();
        check_simt.template operator()<3>();
        check_simt.template operator()<4>();
        check_simt.template operator()<5>();
        check_simt.template operator()<6>();
        check_simt.template operator()<7>();
        check_simt.template operator()<8>();
        for (int m = 1; m <= 8; ++m) {
            for (int planes : {1,2}) {
                std::vector<float> refs[4];
                for (int i = 0; i < 4; ++i)
                    refs[i] = reference(matrices[i].raw,host_x,ns[i],k,m,planes);
                auto gate = refs[0];
                for (int i = 0; i < m*n; ++i)
                    gate[i] = (gate[i] / (1.f + std::exp(-gate[i]))) * refs[1][i];
                for (int ks : {1,2,4,8}) {
                    // K=2048 covers equal partitions and K=6656/19968 cover 26/78-block tails.
                    if (!vnni::choose_ks(ks,m,total,k)) continue;
                    auto* part = ks == 1 ? nullptr : partials.as<float>();
                    for (bool stream : {false,true}) {
                        poison();
                        vnni::dpas_project(q,packed[0],x,p,sx,part,y[0],n,k,m,planes,ks,false,stream);
                        check_dpas(q,y[0],refs[0],"DPAS project");
                        poison();
                        vnni::dpas_project4(q,packed,x,p,sx,part,y,ns,k,m,planes,ks,true,stream);
                        for (int i = 0; i < 4; ++i) check_dpas(q,y[i],refs[i],"DPAS project4");
                        poison();
                        vnni::dpas_gate_up_swiglu(q,packed[0],packed[1],x,p,sx,part,y[0],n,k,m,
                                                  planes,ks,false,stream);
                        check_dpas(q,y[0],gate,ks == 4 ? "DpasGateUpPartials KS=4" : "DPAS gate/up");
                    }
                }
            }
        }
    }
    std::printf("SIMT_EXACT_PASS M=1..8 requested_R=auto,1,2,4 project=0ULP project4=0ULP gate_up=0ULP\n");
    auto check_prefill = [&](int k, const int (&widths)[4], std::initializer_list<int> batches) {
        const int max_m = *std::max_element(batches.begin(), batches.end());
        const int padded = (max_m + 7) / 8 * 8;
        auto host_x = input(max_m,k);
        Buffer dx(q,host_x.size()*4), pack(q,2*padded*k*sizeof(vnni::bf16)), sums(q,padded*(k/256)*4);
        q.memcpy(dx.p,host_x.data(),host_x.size()*4);
        Matrix matrices[] = {{q,widths[0],k,43},{q,widths[1],k,29},{q,widths[2],k,127},{q,widths[3],k,71}};
        const uint8_t* w[4];
        float* y[4];
        const int width = vnni::project4_width(widths);
        Buffer out(q,max_m*width*4);
        for (int i = 0, off = 0; i < 4; ++i) {
            w[i] = matrices[i].pw.as<uint8_t>();
            y[i] = out.as<float>() + off;
            off += max_m*widths[i];
        }
        auto* x = dx.as<float>();
        auto* p = pack.as<vnni::bf16>();
        auto* sx = sums.as<float>();
        for (int m : batches) {
            for (int planes : {1,2}) {
                std::vector<float> refs[4];
                q.memset(out.p,0xff,max_m*width*4);
                for (int i = 0; i < 4; ++i) {
                    refs[i] = reference(matrices[i].raw,host_x,widths[i],k,m,planes);
                    vnni::dpas_prefill(q,w[i],x,y[i],widths[i],k,m,p,sx,planes,i != 0);
                    check_dpas(q,y[i],refs[i],"DPAS prefill");
                }
                for (bool reuse : {false,true}) {
                    q.memset(out.p,0xff,max_m*width*4);
                    if (!reuse) q.memset(pack.p,0xff,2*padded*k*sizeof(vnni::bf16));
                    vnni::dpas_prefill4(q,w,x,y,widths,k,m,p,sx,planes,reuse);
                    for (int i = 0; i < 4; ++i) check_dpas(q,y[i],refs[i],"DPAS prefill4");
                }
            }
        }
    };
    // Exercise uneven tile boundaries and a 78-block K tail.
    check_prefill(768,{16,32,48,16},{9,15,16,17,32,64,128,256});
    // Padded wide work-groups, a 16-column tail, and a misaligned interior boundary.
    check_prefill(256,{2080,32,32,32},{64,65});
    check_prefill(256,{2064,16,32,32},{65});
    check_prefill(256,{32,32,32,2064},{65});
    check_prefill(19968,{64,32,32,64},{17});
    wide_prefill(q);
    std::printf("GPU_W24L_VNNI_NUMERICS_PASS checks=%d\n",checks);
}

double time4(sycl::queue& q, const std::function<void()>& fn) {
    q.wait_and_throw();
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) fn();
    q.wait_and_throw();
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/4;
}

// Compare wall time, since raw and packed weights have different byte counts.
// Check each R against the raw output before timing. M=8 omits R=4 to keep
// the accumulator footprint bounded. The ABBA pair uses production dispatch.
template<class Raw, class PackedOp>
void simt_abba(sycl::queue& q, const char* op, const char* kind, int n, int k, int m,
               float* output, Raw raw, PackedOp packed) {
    const bool gate = std::strcmp(kind,"gate_up") == 0;
    const int count = m*n;
    auto* expected = output + count;
    raw();
    q.memcpy(expected,output,count*sizeof(float));
    const int choices = m == 8 ? 2 : 3;
    const int rows[] = {1,2,4};
    for (int i = -1; i < choices; ++i) {
        q.memset(output,0xff,count*sizeof(float));
        packed(i < 0 ? 0 : rows[i]);
        exact(q,expected,output,count,"SIMT benchmark variant parity");
    }
    auto selected = [&]{ packed(0); };
    const double a0 = time4(q,raw);
    const double b0 = time4(q,selected);
    const double b1 = time4(q,selected);
    const double a1 = time4(q,raw);
    const double a = (a0+a1)*.5, b = (b0+b1)*.5;
    double times[3] = {};
    for (int pass : {0,1}) for (int j = 0; j < choices; ++j) {
        const int i = pass ? choices-1-j : j;
        times[i] += .5*time4(q,[&]{ packed(rows[i]); });
    }
    const size_t blocks = size_t(n)*(k/256)*(gate ? 2 : 1);
    std::printf("SIMT_ABBA op=%s M=%d kind=%s N=%d K=%d raw_us=%.3f vnni_us=%.3f "
                "raw_GBs=%.3f vnni_GBs=%.3f speedup=%.4f r1_us=%.3f r2_us=%.3f",
                op,m,kind,n,k,a,b,blocks*144/(a*1.e3),blocks*136/(b*1.e3),a/b,times[0],times[1]);
    if (choices == 3) std::printf(" r4_us=%.3f",times[2]);
    std::printf("\n");
}

void benchmark(sycl::queue& q) {
    struct Shape { const char* name; int n,k; };
    const Shape shapes[] = {
        {"wq_tp1",4096,6656}, {"wk_tp1",256,6656}, {"ff_tp1",19968,6656}, {"wo_tp1",6656,4096},
        {"down_tp1",6656,19968}, {"wq_tp4",1024,6656}, {"ff_tp4",4992,6656}, {"head_tp4",50512,6656}
    };
    for (const auto& [name,n,k] : shapes) {
        Matrix matrix(q,n,k);
        auto host_x = input(256,k);
        Buffer dx(q,host_x.size()*4), pack(q,2*256*k*sizeof(vnni::bf16)), sums(q,256*(k/256)*4),
               partials(q,vnni::kMaxPartialsFloats*4), output(q,256*n*4);
        q.memcpy(dx.p,host_x.data(),host_x.size()*4);
        auto* w = matrix.pw.as<uint8_t>();
        auto* x = dx.as<float>();
        auto* p = pack.as<vnni::bf16>();
        auto* sx = sums.as<float>();
        auto* part = partials.as<float>();
        auto* y = output.as<float>();
        // Effective GB/s = one physical weight read per projection, independent of M.
        const auto raw_gbs = [&](double us){ return matrix.raw.size() / (us * 1.e3); };
        const auto packed_gbs = [&](double us){ return matrix.packed.size() / (us * 1.e3); };
        if (n != 256 && n != 1024 && n != 4992) {
            Matrix up(q,n,k,71);
            auto compare = [&]<int M>() {
                simt_abba(q,name,"project",n,k,M,y,
                    [&]{ b70::q4k_uniform::project(q,matrix.weight,x,y,M, ::b70::prof_emit); },
                    [&](int r){
                        if (r) vnni::simt_project_m<M>(q,w,x,y,n,k,r);
                        else vnni::simt_project(q,w,x,y,n,k,M);
                    });
                simt_abba(q,name,"gate_up",n,k,M,y,
                    [&]{ b70::q4k_uniform::gate_up_swiglu(q,matrix.weight,up.weight,x,y,M, ::b70::prof_emit); },
                    [&](int r){
                        if (r) vnni::simt_gate_m<M>(q,w,up.pw.as<uint8_t>(),x,y,n,k,r);
                        else vnni::simt_gate_up_swiglu(q,w,up.pw.as<uint8_t>(),x,y,n,k,M);
                    });
            };
            compare.template operator()<1>();
            compare.template operator()<4>();
            compare.template operator()<8>();
        }
        for (int m : {1,4,8}) {
            const int ks = vnni::select_project_ks(m,n,k);
            // Every timed projection includes its own input pack. Run forward then
            // reverse so each pair of methods is ordered A B B A.
            const std::function<void()> methods[] = {
                [&]{ b70::q4k_uniform::project(q,matrix.weight,x,y,m, ::b70::prof_emit); },
                [&]{ vnni::dpas_project(q,w,x,p,sx,part,y,n,k,m,2,ks,false,false); },
                [&]{ vnni::dpas_project(q,w,x,p,sx,part,y,n,k,m,1,ks,false,false); },
                [&]{ vnni::dpas_project(q,w,x,p,sx,part,y,n,k,m,1,ks,false,true); },
                [&]{ b70::q4k_muse_bf16x2::project(q,matrix.weight.ptr,x,p,sx,y,n,k,m,part); }
            };
            const int count = m == 8 ? 5 : 4;
            double us[5] = {};
            for (int i = 0; i < count; ++i) methods[i]();
            for (int i = 0; i < count; ++i) us[i] = time4(q,methods[i]);
            for (int i = count-1; i >= 0; --i) us[i] = (us[i] + time4(q,methods[i])) * .5;
            std::printf("ABBA op=%s M=%d N=%d K=%d KS=%d raw_us=%.3f raw_GBs=%.3f "
                        "two_us=%.3f two_GBs=%.3f one_us=%.3f one_GBs=%.3f stream_us=%.3f stream_GBs=%.3f",
                        name,m,n,k,ks,us[0],raw_gbs(us[0]),us[1],packed_gbs(us[1]),
                        us[2],packed_gbs(us[2]),us[3],packed_gbs(us[3]));
            if (m == 8) std::printf(" bf16x2_us=%.3f bf16x2_GBs=%.3f",us[4],raw_gbs(us[4]));
            std::printf("\n");
        }
        for (int m : {32,128,256}) for (int planes : {2,1}) {
            auto pack_input = [&]{ vnni::pack_prefill_input(q,x,p,sx,m,k,planes); };
            pack_input();
            const double pack_us = time4(q,pack_input);
            const size_t pack_bytes = size_t(m)*k*(sizeof(float)+planes*sizeof(vnni::bf16)) + m*(k/256)*sizeof(float);
            std::printf("PACK op=%s M=%d K=%d planes=%d us=%.3f GBs=%.3f\n",
                        name,m,k,planes,pack_us,pack_bytes/(pack_us*1.e3));
            auto run = [&]{ vnni::dpas_prefill(q,w,x,y,n,k,m,p,sx,planes,true); };
            run();
            const double us = time4(q,run);
            std::printf("PREFILL op=%s M=%d N=%d K=%d planes=%d us=%.3f GBs=%.3f\n",
                        name,m,n,k,planes,us,packed_gbs(us));
        }
        if (n == 19968 || n == 4992) {
            Matrix up(q,n,k,71);
            constexpr int m = 8;
            const int ks = vnni::select_gate_up_ks(m,n,k);
            for (int planes : {2,1}) {
                auto run = [&]{ vnni::dpas_gate_up_swiglu(q,w,up.pw.as<uint8_t>(),x,p,sx,part,y,n,k,m,planes,ks); };
                run();
                const double us = time4(q,run);
                std::printf("GATE_UP op=%s M=%d N=%d K=%d KS=%d planes=%d us=%.3f GBs=%.3f\n",
                            name,m,n,k,ks,planes,us,2*packed_gbs(us));
            }
        }
    }
    for (int tp : {1,4}) {
        constexpr int k = 6656;
        const int nq = 4096/tp, nkv = tp == 1 ? 256 : 128;
        const int widths[4] = {nq,nkv,nkv,nq};
        const int width = vnni::project4_width(widths);
        Matrix matrices[] = {{q,nq,k,7},{q,nkv,k,53},{q,nkv,k,29},{q,nq,k,71}};
        auto host_x = input(256,k);
        Buffer dx(q,host_x.size()*4), pack(q,2*256*k*sizeof(vnni::bf16)), sums(q,256*(k/256)*4),
               out(q,256*width*4);
        q.memcpy(dx.p,host_x.data(),host_x.size()*4);
        const uint8_t* w[4];
        float* y[4];
        for (int i = 0, off = 0; i < 4; ++i) {
            w[i] = matrices[i].pw.as<uint8_t>();
            y[i] = out.as<float>() + off;
            off += 256*widths[i];
        }
        auto* x = dx.as<float>();
        auto* p = pack.as<vnni::bf16>();
        auto* sx = sums.as<float>();
        auto compare4 = [&]<int M>() {
            const b70::DevWeight* raw[4];
            float* dst[4];
            for (int i = 0, off = 0; i < 4; ++i) {
                raw[i] = &matrices[i].weight;
                dst[i] = out.as<float>() + off;
                off += M*widths[i];
            }
            simt_abba(q,tp == 1 ? "qkvg_tp1" : "qkvg_tp4","project4",width,k,M,dst[0],
                [&]{ b70::q4k_uniform::project4(q,raw,x,dst,M, ::b70::prof_emit); },
                [&](int r){
                    if (r) vnni::simt_project4_m<M>(q,w,x,dst,widths,k,r);
                    else vnni::simt_project4(q,w,x,dst,widths,k,M);
                });
        };
        compare4.template operator()<1>();
        compare4.template operator()<4>();
        compare4.template operator()<8>();
        for (int m : {32,128,256}) for (int planes : {2,1}) {
            vnni::pack_prefill_input(q,x,p,sx,m,k,planes);
            auto run = [&]{ vnni::dpas_prefill4(q,w,x,y,widths,k,m,p,sx,planes,true); };
            run();
            const double us = time4(q,run);
            std::printf("PREFILL4 op=qkvg_tp%d M=%d N=%d K=%d planes=%d us=%.3f GBs=%.3f\n",
                        tp,m,width,k,planes,us,vnni::packed_bytes(width,k)/(us*1.e3));
        }
    }
    std::printf("BENCH_W24L_VNNI_PASS\n");
}
#endif
#endif
}

int main(int argc,[[maybe_unused]] char**argv){
    if(argc==1){host_tests();return 0;}
#ifdef B70_SHARED_HOST_ONLY
    if (argc == 2 && std::string(argv[1]) == "--stream-policy") {
        const bool small = vnni::vnni_streaming_for(4096,6656);
        const bool large = vnni::vnni_streaming_for(50512,6656);
        std::printf("STREAM_POLICY wq=%d head=%d\n", int(small), int(large));
        return 0;
    }
#endif
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    if (std::string(argv[1]) == "--gpu") {
        try {
            sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
            if (argc>2 && std::string(argv[2])=="--bench") benchmark(q);
            else gpu_tests(q);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr,"W24L_GPU_FAIL %s\n",e.what());
            return 1;
        }
    }
#endif
    throw std::invalid_argument("usage: test_muse_w24l_vnni_1plane_gpu [--gpu [--bench]]");
}
