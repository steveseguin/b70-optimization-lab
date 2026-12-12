#!/usr/bin/env python3
"""Execute the production PTQ1 kernels on CPU with SG16 collectives and FP contraction off."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]

# Only SYCL's execution primitives are modeled. Both sides use the same SG16
# reduction tree; shuffles, work-group barriers, and SLM run across real lanes.
HOST_SYCL = r"""
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
namespace sycl {
using std::exp;
using std::min;
using std::plus;
using float4 = std::array<float, 4>;
namespace ext::oneapi::experimental {
struct properties_tag {};
template<int N> constexpr int sub_group_size = N;
struct properties { properties(int,int) {} };
}
namespace ext::intel::experimental { template<int N> constexpr int grf_size = N; }
struct lanes {
    std::barrier<> ready{16};
    uint32_t word[16]{};
};
struct sub_group {
    lanes& shared;
    int index, lane;
    int get_group_linear_id() const { return index; }
    int get_local_linear_id() const { return lane; }
};
template<class T, class F> T collective(sub_group sg, T value, F read) {
    sg.shared.word[sg.lane] = std::bit_cast<uint32_t>(value);
    sg.shared.ready.arrive_and_wait();
    T result = read(sg.shared.word);
    sg.shared.ready.arrive_and_wait();
    return result;
}
template<class T> T select_from_group(sub_group sg, T value, unsigned lane) {
    return collective(sg, value, [=](auto words){ return std::bit_cast<T>(words[lane]); });
}
template<class T> T group_broadcast(sub_group sg, T value, unsigned lane) {
    return select_from_group(sg, value, lane);
}
template<class T> T permute_group_by_xor(sub_group sg, T value, unsigned mask) {
    return select_from_group(sg, value, sg.lane ^ mask);
}
float reduce_over_group(sub_group sg, float v, plus<float> add) {
    return collective(sg, v, [&](auto words) {
        float a[16];
        for (int i=0; i<16; ++i) a[i] = std::bit_cast<float>(words[i]);
        for (int stride=8; stride; stride/=2)
            for (int i=0; i<stride; ++i) a[i] = add(a[i], a[i+stride]);
        return a[0];
    });
}
template<int> struct nd_item {
    size_t group;
    int local;
    std::barrier<>& barrier;
    lanes& sg;
    size_t get_group(int) const { return group; }
    std::barrier<>& get_group() const { return barrier; }
    int get_local_linear_id() const { return local; }
    sub_group get_sub_group() const { return {sg,local/16,local%16}; }
};
void group_barrier(std::barrier<>& b) { b.arrive_and_wait(); }
template<int> struct range { size_t size; range(size_t n):size(n) {} };
template<int> struct nd_range { size_t global, local; nd_range(size_t g,size_t l):global(g),local(l) {} };
struct handler {
    template<class Kernel> void parallel_for(nd_range<1> range, Kernel kernel) {
        assert(range.local % 16 == 0 && range.local <= 128);
        std::barrier<> barrier(range.local);
        lanes subgroups[8];
        std::vector<std::jthread> workers;
        for (int i=0; i<int(range.local); ++i) workers.emplace_back([&,i] {
            for (size_t g=0; g<range.global/range.local; ++g) {
                kernel(nd_item<1>{g,i,barrier,subgroups[i/16]});
                barrier.arrive_and_wait();
            }
        });
    }
};
template<class T,int> struct local_accessor {
    std::shared_ptr<T[]> data;
    local_accessor(range<1> size,handler&):data(new T[size.size]) {}
    T& operator[](size_t i) const { return data[i]; }
};
namespace info::device { struct local_mem_size {}; }
struct device { template<class T> size_t get_info() const { return 65536; } };
struct queue : handler {
    bool is_in_order() const { return true; }
    device get_device() const { return {}; }
    template<class F> void submit(F f) { f(*this); }
};
}
"""

TESTS = r"""
using namespace b70;
void exact(const std::vector<float>& got, const std::vector<float>& expected, const char* name) {
    for (size_t i=0; i<expected.size(); ++i)
        if (std::bit_cast<uint32_t>(got.at(i)) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error(std::string(name) + " bit mismatch at " + std::to_string(i));
}

void check_codec() {
    for (unsigned v=0; v<256; ++v) {
        std::array<uint32_t,7> words{};
        auto* block = reinterpret_cast<uint8_t*>(words.data());
        for (unsigned i=0; i<28; ++i) block[i] = uint8_t(v + 17*i);
        for (int lane=0; lane<16; ++lane) {
            auto geom = ptq1::lane_geom(lane);
            auto lo = words[geom.w0], hi = words[geom.w1];
            float weights[8];
            ptq1::decode8(ptq1::lane_decode(lane),lo,hi,weights);
            auto check = [&]<int t>() {
                const int j=8*lane+t;
                auto [byte,digit]=ptq10::trit_position(j);
                int lut=((ptq10::trit5_lut[block[byte]] >> (2*digit)) & 3) - 1;
                assert(lut == ptq1::decode_trit<t>(geom,lo,hi));
                assert(lut == weights[t] && lut == ptq10::trit_at(block,j));
            };
            [&]<size_t... t>(std::index_sequence<t...>) {
                (check.template operator()<t>(), ...);
            }(std::make_index_sequence<8>());
        }
    }
}

void check_fwht(sycl::queue& q, std::mt19937& rng) {
    constexpr int M=2, K=2048;
    std::vector<float> x(M*K), signs(K), actual(M*K), reference(M*K);
    for (auto& v:x) v=std::uniform_real_distribution<float>(-1,1)(rng) *
                       std::ldexp(1.0f, int(rng()%31)-15);
    for (size_t i=0; i<x.size(); i+=11) x[i]=-0.0f;
    for (auto& v:signs) v=(rng() & 1) ? -1.0f : 1.0f;
    for (bool inverse:{false,true}) for (bool permute:{false,true}) {
        if (inverse && permute) continue;
        int hd=32, nk=16, rep=permute?4:0;
        std::fill(actual.begin(),actual.end(),NAN);
        ptq10::launch_fwht(q,x.data(),signs.data(),actual.data(),M,K,inverse,hd,nk,rep);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float,1> tile(1024,h);
            h.parallel_for({(M*K/1024)*16,16},
                ptq10::PrismFwhtKernel{x.data(),signs.data(),reference.data(),K,1024,
                                       1/32.0f,inverse,hd,nk,rep,tile});
        });
        exact(actual,reference,"FWHT");
    }
}

void check_tiles(sycl::queue& q, std::mt19937& rng) {
    static_assert(ptq1::kWgSg==8);
    constexpr int N=19, K=384;
    auto weights = [&] {
        std::vector<uint32_t> words(N*(K/128)*7);
        for (size_t i=0; i<words.size(); ++i) {
            words[i]=rng();
            if (i%7==6) words[i]=(words[i]&0xffffu) | ((0x2800u+rng()%0x1000u)<<16);
        }
        return words;
    };
    auto gw=weights(), uw=weights();
    auto gate=reinterpret_cast<const uint8_t*>(gw.data()), up=reinterpret_cast<const uint8_t*>(uw.data());
    for (int m:{1,5,9}) {
        std::vector<float> x(K*m), bias(N), original(N*m+1);
        for (auto* vec:{&x,&bias,&original})
            for (auto& v:*vec) v=std::uniform_real_distribution<float>(-1,1)(rng);
        auto actual=original, expected=original, g=original, u=original;
        ptq10::launch_gemm(q,gate,x.data(),expected.data(),N,K,m,bias.data(),true);
        assert(ptq1::try_launch_gemm(q,gate,x.data(),actual.data(),N,K,m,bias.data(),true,GGML_PTQ1_0));
        exact(actual,expected,"tile");
        // Exercise the wide-N R=4 kernels on a short row tail as well.
        if (m < 8) {
            actual=original;
            if (m==1)
                ptq1::launch_tile<4,1,false>(q,gate,nullptr,x.data(),actual.data(),N,K,m,bias.data(),true);
            else
                ptq1::launch_tile<4,4,false>(q,gate,nullptr,x.data(),actual.data(),N,K,m,bias.data(),true);
            exact(actual,expected,"wide-N tile");
        }
        ptq10::launch_gemm(q,gate,x.data(),g.data(),N,K,m);
        ptq10::launch_gemm(q,up,x.data(),u.data(),N,K,m);
        for (int i=0; i<m*N; ++i) expected[i]=(g[i]/(1.0f+std::exp(-g[i])))*u[i];
        assert(ptq1::launch_ptq1_gate_up_swiglu(q,gate,up,x.data(),actual.data(),N,K,m));
        exact(actual,expected,"gate/up SwiGLU");
    }
}
int main() {
    std::mt19937 rng(1616);
    sycl::queue q;
    check_codec();
    check_fwht(q,rng);
    check_tiles(q,rng);
}
"""


class Ptq1FastCPU(unittest.TestCase):
    def test_kernels(self):
        # Compile both real headers, substituting the CPU implementation for SYCL.
        headers = (ARCANE / "src/models/ptq10_ops.hpp", ARCANE / "include/kernels/quant/xe2_ptq1.hpp")
        code = HOST_SYCL
        for path in headers:
            code += f'\n#line 1 "{path}"\n' + "\n".join(
                "" if line.startswith(("#include <sycl/", "#pragma once")) else line
                for line in path.read_text().splitlines()
            )
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "ptq1_cpu"
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-O1", "-ffp-contract=off",
                            "-fno-strict-aliasing", "-pthread", "-DB70_SHARED_HOST_ONLY",
                            "-I", str(ARCANE / "include/loaders"), "-I", str(ARCANE / "include/runtime"),
                            "-x", "c++", "-", "-o", str(exe)], input=code + "\n" + TESTS,
                           text=True, check=True)
            env = dict(os.environ, B70_PTQ1_FAST="1", B70_PTQ1_FAST_FWHT="1", B70_PTQ1_FUSE_GU="1")
            subprocess.run([exe], env=env, check=True, timeout=60)


if __name__ == "__main__":
    unittest.main()
