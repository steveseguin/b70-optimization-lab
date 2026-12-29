#!/usr/bin/env python3
"""Run the dense DPAS launcher and kernels on CPU, including SLM and barriers.

The dot product models VNNI indexing with scalar FP32 adds. Hardware DPAS
rounding and performance require a separate device check.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

INC = Path(__file__).resolve().parents[1] / "include"
HEADER = INC / "kernels/dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp"

# Host substitutes for the SYCL primitives used by this header. Each work-item
# gets a CPU thread. The queue can also record large shapes without running them.
HOST = r"""
#include "gguf.hpp"
#include "kernel_plan_config.hpp"
#include <array>
#include <barrier>
#include <cassert>
#include <functional>
#include <iostream>
#include <random>
#include <thread>
#include <utility>

#define ESIMD_INLINE inline
#define SYCL_ESIMD_KERNEL
#define SYCL_ESIMD_FUNCTION
namespace sycl {
using half = _Float16;
struct event { int id; };
template<int> struct range { size_t n, k; };
template<int D> struct nd_range { range<D> global, local; };
template<int> struct nd_item {
    int lane[2], group[2];
    int get_local_id(int i) const { return lane[i]; }
    int get_group(int i) const { return group[i]; }
};
namespace ext::oneapi::experimental {
struct properties_tag {};
struct properties { int grf; };
}
namespace ext::intel::experimental { template<int N> constexpr int grf_size = N; }

struct Launch {
    int rc, tiles, gn, split, panels, rows;
    const float* x;
    float* y;
    nd_range<2> grid;
};
struct queue {
    bool execute = false;
    std::vector<Launch> calls;
    bool is_in_order() const { return true; }
    template<class Kernel> event parallel_for(nd_range<2> grid, const Kernel& kernel);
};
}
namespace b70 {
int emitted = 0;
using ProfEmitFn = sycl::event (*)(sycl::event);
sycl::event prof_emit(sycl::event e) { assert(e.id == ++emitted); return e; }
}

namespace sycl::ext::intel::esimd {
template<class T, int N> struct simd;

// IQ4_XS writes pairs of half values through a writable dword view.
struct word_view {
    half* data;
    template<int C, int S> auto select(int start) {
        static_assert(S == 1);
        struct dest {
            half* p;
            void operator=(const simd<uint32_t,C>& v) { std::memcpy(p, v.data.data(), C*4); }
        };
        return dest{data + 2*start};
    }
};
template<class T, int N> struct simd {
    std::array<T,N> data{};
    simd() = default;
    simd(T value) { data.fill(value); }
    simd(std::array<T,N> v) : data(v) {}
    template<class U> simd(const simd<U,N>& v) {
        for (int i=0; i<N; ++i) data[i] = static_cast<T>(v[i]);
    }
    T& operator[](int i) { return data.at(i); }
    T operator[](int i) const { return data.at(i); }
    template<int C, int S> auto select(int start) const {
        simd<T,C> v;
        for (int i=0; i<C; ++i) v[i] = data.at(start+i*S);
        return v;
    }
    template<int C, int S> auto select(int start) {
        struct slice : simd<T,C> {
            simd<T,N>& base;
            int offset;
            void operator=(const simd<T,C>& v) {
                for (int i=0; i<C; ++i) base[offset+i*S] = v[i];
            }
        };
        return slice{std::as_const(*this).template select<C,S>(start), *this, start};
    }
    template<class U> auto bit_cast_view() {
        if constexpr (std::is_same_v<T,half> && std::is_same_v<U,uint32_t>)
            return word_view{data.data()};
        else return std::bit_cast<simd<U,sizeof(data)/sizeof(U)>>(data);
    }
#define BINARY(OP) friend simd operator OP(simd a, const simd& b) { \
    for (int i=0; i<N; ++i) { a[i] = a[i] OP b[i]; } return a; }
    BINARY(+) BINARY(-) BINARY(*) BINARY(&) BINARY(|) BINARY(<<) BINARY(>>)
#undef BINARY
    simd operator-() const { return simd(T(0)) - *this; }
    void operator+=(const simd& v) { *this = *this + v; }
    void operator|=(const simd& v) { *this = *this | v; }
};
template<int N> auto min(simd<float,N> a, float b) {
    for (auto& v : a.data) v = std::min(v,b);
    return a;
}
template<int N> auto max(simd<float,N> a, float b) {
    for (auto& v : a.data) v = std::max(v,b);
    return a;
}
template<class T, int N> simd<T,N> block_load(const T* p) {
    simd<T,N> v;
    std::memcpy(v.data.data(), p, N*sizeof(T));
    return v;
}
template<class T, int N> void block_store(T* p, const simd<T,N>& v) {
    std::memcpy(p, v.data.data(), N*sizeof(T));
}

std::array<uint8_t,65536> slm;
thread_local std::barrier<>* sync_point;
thread_local unsigned limit;
thread_local int barriers;
template<unsigned Size> void slm_init() { limit = Size; }
void barrier() { ++barriers; sync_point->arrive_and_wait(); }
template<class T, int N> void slm_block_store(unsigned off, const simd<T,N>& v) {
    assert(off + sizeof(T)*N <= limit);
    std::memcpy(slm.data()+off, v.data.data(), sizeof(T)*N);
}
template<class T, int N> simd<T,N> slm_block_load(unsigned off) {
    assert(off + sizeof(T)*N <= limit);
    simd<T,N> v;
    std::memcpy(v.data.data(), slm.data()+off, sizeof(T)*N);
    return v;
}
template<class T, int N> simd<T,N> slm_gather(const simd<uint32_t,N>& offsets) {
    simd<T,N> v;
    for (int i=0; i<N; ++i) v[i] = slm_block_load<T,1>(offsets[i])[0];
    return v;
}
namespace xmx {
template<int Depth, int RC, class T>
auto dpas(simd<T,RC*16> acc, const simd<half,256>& b, const simd<half,RC*16>& a) {
    static_assert(Depth == 8);
    for (int m=0; m<RC; ++m) for (int n=0; n<16; ++n) for (int k=0; k<16; ++k)
        acc[m*16+n] += float(a[m*16+k]) * float(b[(k/2*16+n)*2+k%2]);
    return acc;
}
}
}
namespace sycl::ext::intel::experimental::esimd {
using sycl::ext::intel::esimd::simd;
template<int N> auto fma(simd<float,N> a, simd<float,N> b, simd<float,N> c) {
    for (int i=0; i<N; ++i) c[i] = std::fma(a[i],b[i],c[i]);
    return c;
}
template<class T, int W, int H, int B, bool Transpose, bool Vnni>
auto lsc_load_2d(const T* p, unsigned width, unsigned height, unsigned pitch, int x, int y) {
    static_assert(B == 1 && !Transpose && !Vnni);
    assert(x >= 0 && (x+W)*sizeof(T) <= width+1 && width == pitch && y == 0);
    simd<T,W*H> v;
    for (int r=0; r<H && unsigned(r)<=height; ++r)
        std::copy_n(p+r*((pitch+1)/sizeof(T))+x, W, v.data.begin()+r*W);
    return v;
}
}
namespace b70::dense_kquant_iq4xs_dpas {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = es::xmx;
using hf = sycl::half;
template<class T, int N> auto load_stream_cached(const T* p) { return es::block_load<T,N>(p); }
"""

CHECKS = r"""
namespace d = b70::dense_kquant_iq4xs_dpas;
using namespace b70;
constexpr uint32_t types[] = {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_XS};

void run_groups(sycl::nd_range<2> r, int expected_barriers,
                const std::function<void(sycl::nd_item<2>)>& run) {
    using namespace sycl::ext::intel::esimd;
    std::barrier sync(r.local.n*r.local.k);
    for (int i=0; i<int(r.global.n/r.local.n); ++i)
    for (int j=0; j<int(r.global.k/r.local.k); ++j) {
        slm.fill(0xcd);
        std::vector<std::jthread> threads;
        for (int n=0; n<int(r.local.n); ++n) for (int k=0; k<int(r.local.k); ++k)
            threads.emplace_back([&,n,k] {
                sync_point = &sync;
                run({{n,k},{i,j}});
                assert(barriers == expected_barriers);
            });
    }
}

template<class Kernel>
sycl::event sycl::queue::parallel_for(nd_range<2> grid, const Kernel& kernel) {
    using L = typename Kernel::Layout;
    constexpr int rc = L{0,0,0,1}.row() / L::PANELS;
    constexpr int gn = L::WORKERS / (L::SPLIT * L::PANELS);
    static_assert(L::PANELS > 1 || L::BYTES <= 20*1024);
    static_assert(L::TILES > 1 || L::STAGE == 0);
    calls.push_back({rc,L::TILES,gn,L::SPLIT,L::PANELS,kernel.M,kernel.X,kernel.Y,grid});
    if (execute) {
        int rounds = (kernel.K/256+L::SPLIT-1)/L::SPLIT;
        int fixed = (L::LUT && L::WORKERS>1) + (L::SPLIT>1);
        run_groups(grid, fixed + (L::PANELS>1 ? 2*rounds-1 : 0), kernel);
    }
    return {int(calls.size())};
}

// Original partition count, independent of the new tile and panel choices.
int original_split(uint32_t t, int n, int k, int m) {
    if (k > 4096) {
        if (m<=4 && n>=4096 && k%1280==0) return 5;
        return n>=65536 ? 8 : 4;
    }
    if (n>=65536) return 1;
    if (n>=4096) return t==GGML_Q6_K && k>=2048 ? 4 : 2;
    return k==4096 ? 16 : k>=2048 ? 4 : 2;
}

constexpr auto flag = "B70_DENSE_DPAS_PREFILL_MT";
constexpr auto tail_flag = "B70_DENSE_DPAS_BOUNDED_TAIL";
void dispatch() {
    alignas(64) static float x[97*17408], y[97*80];
    alignas(16) uint8_t w[16]{};
    int cases = 0;
    for (int mt : {-1,0,1}) for (int btail : {-1,0,1}) {
        if (mt<0) unsetenv(flag);
        else setenv(flag, mt ? "1" : "0", 1);
        if (btail<0) unsetenv(tail_flag);
        else setenv(tail_flag, btail ? "1" : "0", 1);
        const bool tail_on = btail != 0;
        for (uint32_t t : types) for (bool verify : {false,true})
        for (int k : {256,1792,2048,2304,3840,4096,4352,5120,6144,6400,17408})
        for (int geom : {16,32,48,80,4080,4096,5120,65520,65536,151936})
        for (int m : {1,2,3,4,5,8,9,15,16,17,23,24,25,31,32,33,47,48,49,57,63,64,95,97}) {
            VerifyScope scope(verify);
            const int n = std::min(geom,80);
            const int split = original_split(t,geom,k,verify ? 1 : m);
            const int tiles = split==4 && geom>=32 ? 2 : 1;
            auto cfg = d::select_cfg(t,geom,k,m,verify_mode_on());
            assert(cfg.wg_k==split && cfg.n_tiles==tiles);
            if (tiles==2) assert(cfg.wg_n==(geom>=4096 && k%1024==0 ? 2 : 1));
            sycl::queue q;
            sycl::event last{};
            emitted = 0;
            assert(d::launch_dense_dpas_m8(q,t,w,x,y,n,k,m,nullptr,false,&last,geom==n ? 0 : geom,
                                           kernel_plan::dense_dpas_plan(m),prof_emit));
            int row = 0;
            for (auto c : q.calls) {
                int left = m-row;
                bool multi = mt!=0 && !verify && tiles==2 && left>=16;
                bool bounded_mt3 = multi && tail_on && left<24 && left>=17;
                int panels = !multi ? 1
                    : bounded_mt3 ? 3
                    : std::min(4,left/8);
                int rows = panels==1 ? std::min(left,8)
                    : bounded_mt3 ? left
                    : (panels==4 ? left/32*32 : panels*8);
                int gn = panels>1 ? 1 : cfg.wg_n;
                assert(c.tiles==tiles && c.split==split && c.panels==panels && c.gn==gn);
                assert(c.rows==rows && c.rc==(panels>1 ? 8 : (rows<=4 ? 4 : 8)));
                assert(c.x==x+row*k && c.y==y+row*n);
                assert(c.grid.local.n==size_t(gn*panels) && c.grid.local.k==size_t(split));
                assert(c.grid.global.n==size_t((n/16+gn*tiles-1)/(gn*tiles))*c.grid.local.n);
                int gm = bounded_mt3 ? 1 : (panels==1 ? 1 : rows/(8*panels));
                assert(c.grid.global.k==size_t(gm)*split);
                row += rows;
            }
            assert(row==m && last.id==emitted && emitted==int(q.calls.size()));
            ++cases;
        }
    }
    // Confirm exact 448 shapes (rem 17..23) save 1 launch and 8,960 bounded tail rows across M=1..2048 (#400).
    VerifyScope scope_off(false);
    setenv(flag, "1", 1);
    int saved_launches = 0;
    size_t bounded_tail_rows = 0;
    for (int m = 1; m <= 2048; ++m) {
        sycl::queue q0, q1;
        setenv(tail_flag, "0", 1);
        emitted = 0;
        assert(d::launch_dense_dpas_m8(q0, GGML_Q4_K, w, x, y, 80, 4352, m, nullptr, false, nullptr, 4096,
                                       kernel_plan::dense_dpas_plan(m), prof_emit));
        setenv(tail_flag, "1", 1);
        emitted = 0;
        assert(d::launch_dense_dpas_m8(q1, GGML_Q4_K, w, x, y, 80, 4352, m, nullptr, false, nullptr, 4096,
                                       kernel_plan::dense_dpas_plan(m), prof_emit));
        if (q1.calls.size() < q0.calls.size()) {
            assert(q0.calls.size() - q1.calls.size() == 1);
            ++saved_launches;
            bounded_tail_rows += size_t(q1.calls.back().rows);
        }
    }
    assert(saved_launches == 448 && bounded_tail_rows == 8960);
    unsetenv(tail_flag);
    std::cout << "PASS " << cases << " dispatch cases + 448 bounded MT3 shapes (8,960 rows)\n";
}

// Scalar oracle on the original GGUF rows. Recover integer codes with the
// canonical decoder at unit scale so FP32 scaling happens after each dot.
struct Block {
    float code[256], scale[16]{}, minimum[8]{};
};
Block decode(uint32_t t, const uint8_t* p) {
    Block b;
    uint8_t unit[210];
    std::memcpy(unit, p, ggml_block_bytes(t));
    const int off = t==GGML_Q6_K ? 208 : 0;
    const float d = f16_bits_to_f32(rd_u16(p+off));
    const uint16_t one = 0x3c00;
    std::memcpy(unit+off, &one, 2);
    if (t==GGML_Q6_K) {
        for (int i=0; i<16; ++i) b.scale[i] = d*std::bit_cast<int8_t>(p[192+i]);
        std::fill_n(unit+192,16,1);
    } else if (t==GGML_IQ4_XS) {
        for (int i=0; i<8; ++i) {
            int lo = (p[4+i/2] >> (i%2*4)) & 15;
            int hi = (rd_u16(p+2) >> (2*i)) & 3;
            b.scale[i] = d*(lo + 16*hi - 32);
        }
        // Signed scale 1 encodes as 33.
        std::fill_n(unit+2,2,0xaa);
        std::fill_n(unit+4,4,0x11);
    } else {
        for (int i=0; i<8; ++i) {
            uint8_t sc, mn;
            get_scale_min_k4(i,p+4,sc,mn);
            b.scale[i] = d*sc;
            b.minimum[i] = f16_bits_to_f32(rd_u16(p+2))*mn;
        }
        std::fill_n(unit+2,2,0);
        std::fill_n(unit+4,12,1);
    }
    dequant_row(t,unit,b.code,256);
    return b;
}

float scalar(uint32_t t, const Block* w, const float* x, int nb, int split) {
    float partial[16]{};
    const int width = t==GGML_Q6_K ? 16 : 32;
    for (int b=0; b<nb; ++b) {
        float& acc = partial[b%split];
        for (int i=0; i<256; i+=width) {
            const float* a = x+b*256+i;
            float dot = 0;
            for (int j=0; j<width; ++j)
                dot += float(_Float16(std::clamp(a[j],-65504.f,65504.f))) * w[b].code[i+j];
            if (t==GGML_Q4_K || t==GGML_Q5_K) {
                float sum[16];
                for (int j=0; j<16; ++j) sum[j] = a[j]+a[j+16];
                for (int n=8; n; n/=2) for (int j=0; j<n; ++j) sum[j] = sum[2*j]+sum[2*j+1];
                acc = std::fma(-w[b].minimum[i/32],sum[0],acc);
            }
            acc = std::fma(w[b].scale[i/width],dot,acc);
        }
    }
    float result = partial[0];
    for (int i=1; i<split; ++i) result += partial[i];
    return result;
}

int outputs = 0, changed = 0;
bool same(float a, float b) { return std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(b); }

template<uint32_t T>
void parity(int k, std::mt19937& rng) {
    // Use the #287 control's seed and 48-column prefix (one padded N tile).
    constexpr int n = 48, max_m = 64, bytes = d::block_bytes(T);
    const int nb = k/256, band = 16*nb*bytes;
    std::vector<uint8_t> raw(band), packed(n*nb*bytes);
    std::vector<Block> weights;
    for (int g=0; g<n/16; ++g) {
        for (auto& v : raw) v = uint8_t(rng());
        for (int pos=0; pos<band; pos+=bytes) {
            auto set_scale = [&](int offset) {
                uint16_t bits = 0x1400u + rng()%0x2000u;
                std::memcpy(raw.data()+pos+offset,&bits,2);
            };
            set_scale(T==GGML_Q6_K ? 208 : 0);
            if (T==GGML_Q4_K || T==GGML_Q5_K) set_scale(2);
            weights.push_back(decode(T,raw.data()+pos));
        }
        for (int p=0; p<band/2; ++p) {
            auto src = d::raw_halfword_for_xmx<T>(p,nb);
            std::memcpy(packed.data()+g*band+2*p,raw.data()+2*src,2);
        }
    }
    alignas(64) static float x[5120*max_m], initial[n*max_m], bias[n], y[n*max_m+16];
    auto randomize = [&](float* p, int count) {
        for (int i=0; i<count; ++i) p[i] = (int(rng()%100001)-50000)/17013.f;
    };
    randomize(x,k*max_m);
    randomize(initial,n*max_m);
    randomize(bias,n);
    auto check = [&](int geom, int m, bool verify, bool mt, bool btail=false, bool add=true) {
        setenv(flag,mt ? "1" : "0",1);
        setenv(tail_flag,btail ? "1" : "0",1);
        VerifyScope scope(verify);
        sycl::queue q;
        q.execute = true;
        emitted = 0;
        std::copy_n(initial,n*max_m,y);
        std::fill_n(y+n*m,16,-1234.f);
        assert(d::launch_dense_dpas_m8(q,T,packed.data(),x,y,n,k,m,add ? bias : nullptr,add,nullptr,geom,
                                       kernel_plan::dense_dpas_plan(m),prof_emit));
        const int split = original_split(T,geom,k,verify ? 1 : m);
        for (int pos=0; pos<n*m; ++pos) {
            auto ref = [&](int lanes) {
                float v = scalar(T,weights.data()+pos%n*nb,x+pos/n*k,nb,lanes);
                return add ? (v+bias[pos%n])+initial[pos] : v;
            };
            const float expected = ref(split);
            if (!same(y[pos],expected)) {
                std::cerr << "type=" << T << " geometry=" << geom << " K=" << k << " M=" << m
                          << " verify=" << verify << " MT=" << mt << " btail=" << btail << " split=" << split
                          << " row=" << pos/n << " col=" << pos%n << std::hexfloat
                          << " got=" << y[pos] << " expected=" << expected << '\n';
                std::abort();
            }
            if (k==5120 && m==1) changed += !same(y[pos],ref(4));
            ++outputs;
        }
        for (int i=0; i<16; ++i) assert(y[n*m+i]==-1234.f);
    };
    if (k==5120) {
        check(5120,1,false,false);
        check(5120,4,false,true);
        check(5120,17,true,true);
        check(5120,5,false,false);
        // 32 + 24 + 1 when enabled. Even the final row keeps the prefill split.
        for (bool mt : {false,true}) check(5120,57,false,mt);
        check(65536,17,false,true);
    } else if (k==4352) {
        // With 17 blocks, three workers per panel are idle in the last round.
        for (int m : {16,17,23,24,25,31,49,63,64}) for (bool mt : {false,true})
            for (bool bt : {false,true}) check(4096,m,false,mt,bt);
        check(n,7,true,true,false,false);
    } else {
        check(n,3,false,false,false,false);
        check(65536,5,false,true);
    }
}

int main() {
    dispatch();
    std::mt19937 rng(170287318);
    for (int k : {256,512,2048,4096,4352,5120}) {
        parity<GGML_Q4_K>(k,rng);
        parity<GGML_Q5_K>(k,rng);
        parity<GGML_Q6_K>(k,rng);
        parity<GGML_IQ4_XS>(k,rng);
    }
    assert(changed==166);
    std::cout << "PASS " << outputs << " bit-exact CPU results across four formats\n"
              << "CONTROL " << changed << "/192 differ if K=5120 uses four sums instead of five\n";
}
"""


def host_source():
    src = HEADER.read_text()

    def section(start, end):
        first = src.index(start)
        return src[first:src.index(end, first)]

    # Keep the packing map, eligibility, math, SLM, kernels and dispatch intact.
    return "\n".join((
        HOST,
        section("inline constexpr size_t block_bytes", "template <uint32_t WType, bool Inverse>"),
        section("inline bool is_dense_dpas_eligible", "template <bool Inverse>"),
        src[src.index("template <int RC>\nESIMD_INLINE es::simd<hf, RC * 16> load_x_tile_hf"):],
        CHECKS,
    ))


class DenseDpasCPU(unittest.TestCase):
    def test_dense(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "dense_cpu"
            subprocess.run([
                "g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                "-ffp-contract=off", "-pthread", "-DB70_SHARED_HOST_ONLY",
                "-I", str(INC / "runtime"), "-I", str(INC / "loaders"),
                "-x", "c++", "-", "-o", str(exe),
            ], input=host_source(), text=True, check=True)
            subprocess.run([exe], check=True, timeout=60)


if __name__ == "__main__":
    unittest.main()
