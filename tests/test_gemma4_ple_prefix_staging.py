#!/usr/bin/env python3
"""Test Gemma 4 PLE mixed strides with the actual kernel body and CPU SYCL stubs."""
import os
import re
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "experiments/own-xpu-runtime/b70-engine/src/models"

STUB = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "gguf.hpp"
namespace sycl {
namespace ext::oneapi::experimental {
struct properties_tag {};
template<class... P> struct properties { properties(P...) {} };
template<int N> constexpr int sub_group_size=0;
}
namespace ext::intel::experimental { template<int N> constexpr int grf_size=0; }

template<int D> struct nd_range { size_t global, local; };
struct event {};
struct subgroup {
    size_t local;
    int get_local_linear_id() const { return local%16; }
    size_t get_group_linear_id() const { return local/16; }
};
template<int D> struct nd_item {
    size_t group, local;
    subgroup get_sub_group() const { return {local}; }
    size_t get_group(int) const { return group; }
};
template<class T> using plus=std::plus<T>;
// The test uses E=1: lane zero is the only contributing/writing lane.
float reduce_over_group(subgroup, float x, plus<float>) { return x; }
float rsqrt(float x) { return 1/std::sqrt(x); }
struct queue {
    size_t groups=0;
    bool is_in_order() const { return true; }
    template<class F> event parallel_for(nd_range<1> range, F f) {
        groups=range.global/range.local;
        for(size_t g=0;g<groups;++g)
            for(size_t lane=0;lane<range.local;++lane) f(nd_item<1>{g,lane});
        return {};
    }
};
}
"""

TEST = r"""
namespace b70 {
struct GraphChoice {
    @PREDICATE@
    bool has_ple, trim_ple_token_staging;
    int n_layer_kv_from_start, ple_total_dim;
    uint32_t ple_emb_type;
    struct { int n_layers, n_embd_per_layer; } cfg;
    int width(bool wide, bool kv_only) const {
        @WIDTH@
        return token_dim;
    }
};
}
int main(){
    size_t checks=0, choices=0;
    for (const auto type : {b70::GGML_F32,b70::GGML_Q4_K,b70::GGML_IQ4_XS,b70::GGML_Q8_0_P}) {
        for(const bool has_ple:{false,true}) for(const bool flag:{false,true})
        for(const bool wide:{false,true}) for(const bool kv_only:{false,true})
        for(const int writers:{15,35}) for(const int dim:{255,256}) {
            b70::GraphChoice mode{has_ple,flag,writers,35*dim,type,{35,dim}};
            const bool aligned = type == b70::GGML_F32 || dim==256;
            const bool eligible = type != b70::GGML_Q8_0_P && aligned;
            const int expected=has_ple&&flag&&!wide&&kv_only&&writers<35&&eligible?writers*dim:35*dim;
            assert(mode.width(wide,kv_only)==expected);
            ++choices;
        }
    }
    constexpr float stale=-999.0f;
    for(const int full : {35,42}) for(const int M : {1,2,7,8,32,33,255,256}){
        constexpr int E=1;
        const int live=full==35?15:24;
        std::vector<float> p(full*M),t(full*M),short_t(live*M);
        for(int m=0;m<M;++m) for(int l=0;l<full;++l){
            p[m*full+l]=0.01f+float(m*full+l)*0.0007f;
            t[m*full+l]=float(m*full-l)*0.0004f;
            if(l<live) short_t[m*live+l]=t[m*full+l];
        }
        const float w=1.25f;
        std::vector<float> base(full*M+1,stale),out(full*M+1,stale);
        sycl::queue q;
        b70::launch_gemma4_ple_prepare_local(q,p.data(),t.data(),&w,base.data(),M,full,E,0.01f,0.7f,1.5f);
        const size_t original_groups=q.groups;
        b70::launch_gemma4_ple_prepare_local<true>(q,p.data(),short_t.data(),&w,out.data(),M,live,E,0.01f,0.7f,1.5f,full);
        assert(q.groups==static_cast<size_t>((M*live+15)/16));
        assert(q.groups<=original_groups);
        for(int i=0;i<M*live;++i){assert(base[i]!=stale&&base[i]==out[i]); ++checks;}
        for(int i=M*live;i<=M*full;++i) assert(out[i]==stale);
        bool rejected=false;
        try { b70::launch_gemma4_ple_prepare_local<true>(q,p.data(),short_t.data(),&w,out.data(),M,live,E,0.01f,0.7f,1.5f,live-1); }
        catch(const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    std::cout<<checks<<" Gemma4 mixed-stride prepare rows match; "<<choices<<" staging choices passed\n";
}
"""


def main():
    source = (MODELS / "gemma4_ple_ops.hpp").read_text(encoding="utf-8")
    begin = source.index("namespace b70 {")
    end = source.index("// Bit-exact fusion", begin)
    graph = (MODELS / "gemma4_graph.hpp").read_text(encoding="utf-8")
    pred_match = re.search(r"static bool gemma4_ple_can_decode_prefix\([^)]*\)\s*\{.*?\n    \}", graph, re.S)
    assert pred_match, "gemma4_ple_can_decode_prefix helper not found"
    predicate = pred_match.group(0)
    width = graph[graph.index("const int writer_ple_dim"):graph.index("if (has_ple) {", graph.index("const int writer_ple_dim"))]
    cases = TEST.replace("@PREDICATE@", predicate).replace("@WIDTH@", width)
    # TP moved the embedding output behind a rank alias. The projection output
    # must still use the full PLE row stride, regardless of token staging width.
    calls = re.findall(
        r"\b(?:launch_gemm\s*\(\s*q\s*,\s*ple_model_proj\.type\s*,\s*ple_model_proj\.ptr"
        r"|project\s*\(\s*q\s*,\s*ple_model_proj)\s*,([^;]*?)\)\s*;",
        graph,
    )
    assert len(calls) == 1, "expected one Gemma PLE model projection"
    input_row, *shape = [arg.strip() for arg in calls[0].split(",")]
    assert input_row in ("d_x", "rk.d_x"), "PLE projection must read the embedding output"
    assert shape == ["d_ple_proj", "ple_total_dim", "cfg.n_embd", "M"], "PLE projection must keep its full stride"
    assert "static_cast<size_t>(tok) * ple_row_bytes" in graph
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "test.cpp"
        binary = Path(tmp) / "test"
        fixture.write_text(STUB + source[begin:end] + "}\n" + cases, encoding="utf-8")
        command = shlex.split(os.environ.get("CXX", "c++"))
        flags = shlex.split(os.environ.get("CXXFLAGS", ""))
        subprocess.run(command + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"] +
                       flags + ["-DB70_SHARED_HOST_ONLY", "-I", str(MODELS / "../../../shared"),
                                str(fixture), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
