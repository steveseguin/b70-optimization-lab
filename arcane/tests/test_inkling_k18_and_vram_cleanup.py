#!/usr/bin/env python3
"""CPU-only Inkling feedback, exact TP, workspace and controller regressions.

Compile the production arithmetic and host methods with CPU stand-ins for the
queue, work groups, tensor mapping and device allocator. No oneAPI required.
"""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ARCANE = Path(__file__).resolve().parents[1]
INCLUDE = ARCANE / "include"


def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def method(text, signature):
    return section(text, "    " + signature, "\n    }\n") + "\n    }\n"


def source():
    graph, wide = [(ARCANE / f"src/models/inkling2_{name}.hpp").read_text() for name in ("graph", "wide")]
    ops = (ARCANE / "src/models/xe2_inkling_ops.hpp").read_text()
    nv = (INCLUDE / "kernels/quant/xe2_nvfp4.hpp").read_text()
    dm = (INCLUDE / "kernels/norm_hc/xe2_depth_mix.hpp").read_text()
    tp = (INCLUDE / "runtime/tp_p2p_ink.hpp").read_text()
    feedback = section(ops, "struct FeedbackMessages {", "\n};") + "\n};"
    feedback = re.sub(r"        auto get\(sycl::ext::.*?\n        }", "", feedback, flags=re.S)
    for model in (graph, wide):
        assert "alloc<float>(feedback_mix.cells(max_step))" in model
        assert "if (batch_messages) prepare_decode_messages(bank, bank_last, m);" in model
        assert "if (feedback && batch_messages)" in model
    exact = section(graph, "if (exact_sums) {", "// Slot values in the expert workspace")
    assert "group_offsets, skip_tp_local_combine)" in exact and "verify_raw.dn, skip_combine)" in exact
    assert "format, group_offsets, write_y, skip_combine)" in graph
    parts = {
        "feedback": feedback,
        "mac": section(dm, "inline float mac(", "\n}") + "\n}",
        "packers": section(dm, "inline bool pack_ctl_down_host", "namespace detail {"),
        "pack_layer": method(wide, "void pack_layer_controls("),
        "visit": section(wide, "    struct VisitWeights {", "\n    };") + "\n    };",
        "workspace": section(nv, "struct Workspace {", "    Workspace()") + "};",
        "tiles": section(nv, "inline int max_tiles_for(", "inline void free_workspace"),
        "init_moe": method(graph, "void init_moe("),
        "combine": section(nv, "struct CombineK {", "#undef B70_NVFP4_PROPS").replace("B70_NVFP4_PROPS", ""),
        "prefill": section(ops, "    if (skip_combine) return;", "    prof_emit(q.parallel_for"),
        "tail": section(ops, "    if (skip_combine && write_y)", "    prof_emit(q.parallel_for"),
        "pick": section(tp, "template<int TP>\ninline const float *pick(", "using f4 ="),
        "exchange": section(tp, "template<int TP, bool Split> struct ExactCombine :", "// ESIMD twins"),
        "matches": method(graph, "bool picture_projector_matches("),
        "resolve": section(graph, "        std::vector<ink_state::PictureSlot> new_pictures;", "        usable = false;"),
    }
    cpp = CPP
    for key, code in parts.items():
        cpp = cpp.replace(f"@{key}@", code)
    return cpp


CPP = r"""
#include "platform.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <vector>
using namespace b70;
using Floats = std::vector<float>;
constexpr int N = 2304;
std::mt19937 rng(135);
float sample() { return std::uniform_real_distribution<float>(-1.7f, 1.7f)(rng); }

// Subgroup xor distances 8,4,2,1 followed by sixteen partials in ascending order.
float reduce256(float *v) {
    float sum = 0;
    for (int s = 0; s < 256; s += 16) {
        for (int d = 8; d; d /= 2)
            for (int l = 0; l < d; ++l) v[s+l] += v[s+l+d];
        sum += v[s];
    }
    return sum;
}

namespace sycl {
using std::fma; using std::exp; using std::fmax; using std::sqrt;
struct sub_group {};
template<int> struct nd_item {
    int group, lane;
    int get_group_linear_id() const { return group; }
    int get_local_linear_id() const { return lane; }
    int get_global_id(int i) const { return i ? lane : group; }
    sub_group get_sub_group() const { return {}; }
};
template<int> struct nd_range { size_t global, local; };
struct handler {
    float lanes[4][256], sums[4];
    template<class Kernel> void parallel_for(nd_range<1> r, Kernel k) {
        assert(r.local == 256 && r.global % r.local == 0);
        for (int g = 0; g < int(r.global / r.local); ++g) {
            std::fill_n(sums, 4, 0.f);
            // Replay after collecting all lanes. K18 has one independent reduction stage per kernel.
            for (int pass = 0; pass < 2; ++pass)
                for (int l = 0; l < 256; ++l) k({g,l});
        }
    }
};
template<class T, int> struct local_accessor { int length; handler &h; };
struct queue {
    int launches = 0;
    template<class F> int submit(F f) { handler h; f(h); return ++launches; }
};
}
void prof_emit(int) {}
namespace depth_mix {
constexpr int WG = 256, RANK = 64;
namespace detail {
@mac@
float wg_sum_at(sycl::nd_item<1> it, sycl::sub_group, float x, const sycl::local_accessor<float,1>& a, int base) {
    assert(base >= 0 && base % 16 == 0 && base + 16 <= a.length);
    int i = base / 16;
    a.h.lanes[i][it.lane] = x;
    if (it.lane == 255) a.h.sums[i] = reduce256(a.h.lanes[i]);
    return a.h.sums[i];
}
}
@packers@
}
@feedback@

// Independent two-state block_mix reference, evaluated one query at a time.
float dot(const float *a, const float *b) {
    float lane[256]{};
    for (int i = 0; i < N; ++i) lane[i%256] = std::fma(a[i], b[i], lane[i%256]);
    return reduce256(lane);
}
float inverse(const float *x) { return 1.f / std::sqrt(dot(x,x) / N + 1e-6f); }
void block_mix(const float *a, const float *b, const float *query, float *out) {
    float x[N], y[N], ia = inverse(a), ib = inverse(b);
    for (int i = 0; i < N; ++i) { x[i] = a[i]*ia; y[i] = b[i]*ib; }
    const float scale = 1.f / std::sqrt(float(N));
    float p = dot(x,query)*scale, q = dot(y,query)*scale, hi = std::max(p,q);
    p = std::exp(p-hi); q = std::exp(q-hi);
    const float inv = 1.f / (p+q);
    for (int i = 0; i < N; ++i) out[i] = std::fma(y[i], q*inv, std::fma(x[i], p*inv, 0.f));
}

void feedback_test(int m) {
    Floats a(m*N), b(m*N), res(24*N), kv(24*N), saved(m), inv(2*m), ref(48*m*N), out(ref.size());
    for (auto *v : {&a,&b,&res,&kv}) std::generate(v->begin(), v->end(), sample);
    if (m > 1) std::fill_n(b.data(), N, 0.f);
    for (int t = 0; t < m; ++t) {
        saved[t] = inverse(a.data()+t*N);
        int j = 0;
        for (int p = 0; p < 12; ++p)
            for (auto *queries : {res.data(),kv.data()})
                for (int u = 0; u < 2; ++u)
                    block_mix(a.data()+t*N, b.data()+t*N, queries+(2*p+u)*N, ref.data()+(j++*m+t)*N);
    }
    sycl::queue queue;
    for (bool wide : {false,true}) {
        FeedbackMessages mix(wide);
        assert(mix.max_rows == 32 && mix.cells(m) == out.size() && mix.cells(512) == 48*32*N);
        for (bool reuse : {false,true}) {
            std::fill(inv.begin(), inv.end(), NAN);
            std::fill(out.begin(), out.end(), NAN);
            mix.launch(queue, a.data(), b.data(), res.data(), kv.data(), reuse ? saved.data() : nullptr,
                       inv.data(), out.data(), m);
            assert(std::memcmp(ref.data(), out.data(), out.size()*sizeof(float)) == 0);
            for (int t = 0; t < m; ++t) {
                assert(inv[t] == inverse(b.data()+t*N));
                assert(reuse ? std::isnan(inv[m+t]) : inv[m+t] == saved[t]);
            }
        }
        assert(queue.launches == 4);
        queue.launches = 0;
    }
}

namespace nvfp4 {
constexpr int TS = 16, SMALL_SLOTS = 64;
@workspace@
@tiles@
namespace detail {
constexpr int LEAD_W = 6;
@combine@
}
}
struct Rank {
    static constexpr int width = N, expert_width = N/2, top_k = 8, batch = 512, experts_per_layer = 128;
    bool official_layout, exact_sums, compact_nv = true;
    nvfp4::Workspace nv_ws{};
    int32_t *route_ids = nullptr, *group_offsets = nullptr;
    uint16_t *grouped_hidden = nullptr;
    float *expert_hidden = nullptr, *route_weights = nullptr, *router_logits = nullptr;
    size_t bytes = 0;
    template<class T> T* alloc(size_t n) { static T dummy; bytes += sizeof(T)*n; return &dummy; }
    @init_moe@
};

// Run the actual local combine guards and exact rank kernels on a strip of 16 columns.
namespace tp {
constexpr int width = 16;
struct Props {};
using f4 = float __attribute__((vector_size(16), may_alias));
const f4 &load4(const float *p) { return *reinterpret_cast<const f4*>(p); }
@pick@
@exchange@
void local(bool tail, bool skip_combine, bool write_y, const nvfp4::Workspace &ws, const int *ids,
           const float *wts, const float *ds, float *out, int m) {
    using namespace nvfp4::detail;
    if (tail) {
        const int M = m, E = width;
        const float *wt = wts;
        @tail@
        for (int t=0; t<m; ++t) for (int c=0; c<width; ++c) combine({t,c});
    } else {
        constexpr int k = 8, e = width, nexp = 128;
        @prefill@
        for (int t=0; t<m; ++t) for (int c=0; c<width; ++c) combine({t,c});
    }
}
template<int TP> void check(int m, bool tail) {
    const int n = m*width;
    std::vector<int> ids(8*m), map(128), local_ids(8*m);
    Floats rows(n*8), weights(m*8), scales(128), ref(n), out(n);
    for (auto *v : {&rows,&weights,&scales}) std::generate(v->begin(), v->end(), sample);
    const float *ds = tail ? nullptr : scales.data();
    for (int i=0; i<128; ++i) map[i] = i%TP;
    for (int i=0; i<8*m; ++i) ids[i] = int(rng()%128);
    nvfp4::Workspace ws;
    ws.y = rows.data();
    local(tail, false, false, ws, ids.data(), weights.data(), ds, ref.data(), m);
    Floats slots[4], done[4];
    for (int r=0; r<TP; ++r) {
        slots[r].assign(n*8,NAN);
        for (int i=0; i<8*m; ++i)
            if (map[ids[i]] == r) std::copy_n(rows.data()+i*width, width, slots[r].data()+i*width);
    }
    for (bool skip : {false,true}) {
        for (int r=0; r<TP; ++r) {
            for (int i=0; i<8*m; ++i) local_ids[i] = map[ids[i]] == r ? ids[i] : -1;
            std::fill(out.begin(), out.end(), NAN);
            ws.y = slots[r].data();
            local(tail, skip, true, ws, local_ids.data(), weights.data(), ds, out.data(), m);
            for (float v : out) assert(std::isnan(v) == skip);
            done[r].assign(n,NAN);
            ExactCombine<TP,true> sum{{}, slots[0].data(),slots[1].data(),slots[2].data(),slots[3].data(),
                                       ids.data(),map.data(),weights.data(),ds,done[r].data(),m,r};
            for (int t=0; t<m; ++t) for (int c=0; c<width/4; ++c) sum({t,c});
        }
        GatherRows<TP> gather{{}, done[0].data(),done[1].data(),done[2].data(),done[3].data(),
                               ids.data(),map.data(),out.data(),m};
        for (int t=0; t<m; ++t) for (int c=0; c<width/4; ++c) gather({t,c});
        assert(std::memcmp(ref.data(),out.data(),n*sizeof(float)) == 0);
    }
}
}

namespace ink_wide_loop_detail {
static bool is_loop_alias(const std::map<std::string, int64_t>&) { return false; }
}

struct ControllerTest {
    static constexpr int block_width = N;
    static const char* controller_stem(bool per_block, int j) {
        static constexpr const char* kLegacy[4] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
        static constexpr const char* kLocal[4] = {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"};
        return (per_block ? kLocal : kLegacy)[j];
    }
    @visit@
    VisitWeights visit_weights[24];
    struct File { void release_pages(const void*,size_t) {} } file;
    struct TensorInfo { std::string name; const uint8_t *host_ptr; size_t nbytes; File *file_ptr; };
    struct {
        std::map<std::string,int64_t> meta_i;
        std::map<std::string,TensorInfo> tensors;
        const TensorInfo &require(const std::string& key) const { return tensors.at(key); }
    } gg;
    std::map<std::string,const uint8_t*> weights;
    std::vector<std::vector<uint8_t>> allocations;
    size_t uploaded = 0;
    template<class T> T* alloc(size_t bytes) { return allocations.emplace_back(bytes).data(); }
    void upload(uint8_t* dst, const void* src, size_t bytes) {
        assert(allocations.back().size() == bytes);
        std::memcpy(dst,src,bytes);
        uploaded += bytes;
    }
    @pack_layer@
    void check(bool exact) {
        auto &w = visit_weights[6];
        w.prefix = "blk.6.";
        std::map<std::string,Floats> raw;
        for (auto mod : {"attn","k","v","mlp"}) for (auto kind : {"down","gain","forget"}) {
            auto name = w.prefix + "loop_" + mod + "_" + kind + ".weight";
            auto &v = raw[name];
            v.resize(N*64*(name.ends_with("down.weight") ? 2 : 1));
            for (float& f : v) f = std::bit_cast<float>(uint32_t(rng()) << 16);
            gg.tensors[name] = {name,reinterpret_cast<const uint8_t*>(v.data()),v.size()*4,&file};
        }
        if (!exact) raw.at("blk.6.loop_mlp_forget.weight").back() = std::bit_cast<float>(1u);
        pack_layer_controls(6);
        assert(w.packed_control == exact && allocations.size() == 12 && weights.size() == 12);
        assert(uploaded*12 == size_t(exact ? 54 : 108)*1024*1024);
        int j = 0;
        for (auto mod : {"attn","k","v","mlp"}) {
            for (auto kind : {"down","gain","forget"}) {
                auto name = w.prefix + "loop_" + mod + "_" + kind + ".weight";
                const auto &v = raw.at(name);
                const auto *dst = weights.at(name);
                bool down = name.ends_with("down.weight");
                assert(dst == (down ? w.down[j] : name.ends_with("gain.weight") ? w.gain[j] : w.forget[j]));
                if (!exact) { assert(std::memcmp(dst,v.data(),v.size()*4) == 0); continue; }
                for (size_t i = 0; i < v.size(); ++i) {
                    size_t row = i/64, pair = (i%64)/2;
                    size_t word = down ? i/2 : (row/16*32 + pair)*16 + row%16;
                    uint32_t bits;
                    std::memcpy(&bits, dst+word*4, 4);
                    bits = (i%2 ? bits : bits << 16) & 0xffff0000u;
                    assert(bits == std::bit_cast<uint32_t>(v[i]));
                }
            }
            ++j;
        }
    }
};

namespace ink_state { struct PictureSlot { uint64_t pos, digest; }; }
struct Pictures {
    struct Picture { int count; std::optional<uint64_t> projector_id; };
    struct Encoder { uint64_t mode = 1; uint64_t projector_identity() const { return mode; } } encoder, *vision = &encoder;
    static constexpr int picture_id0 = 100, vocab = 80, position = 0;
    std::map<uint32_t,Picture> pics{{4,{3,1}}, {7,{1,std::nullopt}}};
    std::map<int,uint64_t> picture_digests{{104,1},{105,2},{106,3},{107,4}};
    bool is_picture(int id) const { return picture_digests.contains(id); }
    @matches@
    void step(int id) {
        const int tokens[] = {1,id}, m = 2;
        @resolve@
        assert(new_pictures.size() == 1);
    }
};

int main() {
    unsetenv("B70_INK_K18"); unsetenv("B70_INK_K18_M32");
    for (int m : {1,8,9,16,24,32}) feedback_test(m);
    setenv("B70_INK_K18_M32","0",1);
    assert(FeedbackMessages(false).max_rows == 8 && FeedbackMessages(false).use_norms);
    assert(FeedbackMessages(true).max_rows == 8 && !FeedbackMessages(true).use_norms);
    std::cout << "K18 0 ULP for all 48 messages at M/W 1,8,9,16,24,32 with and without saved RMS. Switch OK.\n";
    for (int m : {9,16,24,32,33,256,512}) for (bool tail : {false,true}) {
        tp::check<2>(m,tail); tp::check<4>(m,tail);
    }
    std::cout << "TP2/TP4 prefill with and without local combines matches one-card slot order.\n";
    Rank general{false,false}, compact{true,false}, exact{true,true};
    general.init_moe(); compact.init_moe(); exact.init_moe();
    assert(general.expert_hidden && general.route_ids && general.route_weights && general.router_logits);
    assert(!general.nv_ws.parts && !general.grouped_hidden && !general.nv_ws.hparts && !general.nv_ws.y);
    assert(compact.nv_ws.parts && compact.grouped_hidden && compact.nv_ws.hparts && compact.nv_ws.y);
    assert(exact.nv_ws.parts && exact.grouped_hidden && exact.nv_ws.hparts && !exact.nv_ws.y);
    assert(compact.bytes - general.bytes >= 164*1024*1024);
    ControllerTest{}.check(true);
    ControllerTest{}.check(false);
    Pictures pics;
    pics.step(104); pics.step(106);
    pics.encoder.mode = 2;
    try { pics.step(105); assert(false); } catch (const std::invalid_argument&) {}
    pics.step(107);
    pics.pics.at(4).projector_id = 2;
    pics.step(105);
    std::cout << "Workspace dispatch, controller halfwords, full-layer F32 fallback and stale picture rejection OK.\n";
}
"""


def test_inkling_k18_and_vram_cleanup():
    with tempfile.TemporaryDirectory(prefix="inkling-k18-") as tmp:
        exe = Path(tmp) / "host"
        subprocess.run(shlex.split(os.environ.get("CXX", "g++")) + [
            "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
            f"-I{INCLUDE / 'runtime'}", "-x", "c++", "-", "-o", str(exe)], input=source(), text=True, check=True)
        subprocess.run([str(exe)], cwd=tmp, check=True)


if __name__ == "__main__":
    test_inkling_k18_and_vram_cleanup()
