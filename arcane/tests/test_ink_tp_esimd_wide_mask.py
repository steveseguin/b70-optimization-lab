#!/usr/bin/env python3
"""Pure-CPU host verification of Wave-16X Track B:
1. 0-ULP bitwise FP32 equivalence of all 5 ESIMD 128-byte burst kernels in
   arcane/include/runtime/tp_p2p_ink.hpp (ReduceRowsEsimdK, ExactCombineEsimdK,
   GatherRowsEsimdK, WoFoldEsimdK, WoReduceEsimdK) against their SIMT twins across
   TP=2 and TP=4, including -0.0f sign preservation and escale * wts non-contraction.
2. Issue #128 Arm A (Inkling2WideGraph::supports_wide_mask / forward_wide_batch_masked)
   skipping the vocabulary head when all needs_logits[b] == 0 while advancing slot
   positions/parities identically and honoring B70_WIDE_SKIP_UNUSED_LM=0.
3. Wave-16Y (#128 Arm A): NativeInklingEngine::decode_wide_masked (inkling2_tu.cpp) checks the mask length and
   the wide request, resets reused slots (pos 0 on a slot holding a sequence) before
   Inkling2WideGraph::forward_wide_batch_masked, and b70_engine's WN dispatch can see it.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TP_HDR = ROOT / "include/runtime/tp_p2p_ink.hpp"
WIDE_HDR = ROOT / "src/models/inkling2_wide.hpp"
INK_TU = ROOT / "src/models/inkling2_tu.cpp"
FACTORIES_HDR = ROOT / "src/models/model_factories.hpp"
ENGINE_TOOL = ROOT / "tools/b70_engine.cpp"


def _extract_between(src: str, start_marker: str, end_marker: str) -> str:
    i = src.find(start_marker)
    assert i >= 0, f"Missing marker: {start_marker}"
    j = src.find(end_marker, i)
    assert j >= 0, f"Missing marker: {end_marker}"
    return src[i:j]


class InkTpEsimdWideMaskTest(unittest.TestCase):
    def test_esimd_twins_0ulp_and_wide_mask(self) -> None:
        tp_src = TP_HDR.read_text(encoding="utf-8")
        wide_src = WIDE_HDR.read_text(encoding="utf-8")

        # Verify expected Wave-16X symbols exist in live headers
        for sym in (
            "ReduceRowsEsimdK",
            "ExactCombineEsimdK",
            "GatherRowsEsimdK",
            "WoFoldEsimdK",
            "WoReduceEsimdK",
            "B70_INK_TP_ESIMD",
            "burst::rounded",
        ):
            self.assertIn(sym, tp_src)
        for sym in ("supports_wide_mask", "forward_wide_batch_masked", "B70_WIDE_SKIP_UNUSED_LM"):
            self.assertIn(sym, wide_src)

        burst_and_reduce = _extract_between(
            tp_src,
            "template<int TP> struct ReduceRows : Props {",
            "// One-token rows: the sum goes straight",
        )
        exact_block = _extract_between(
            tp_src,
            "template<int TP>\ninline const float *pick(",
            "inline void check_src(",
        )
        # Compile only the CPU-modeled twins; native-only kernels may sit between them.
        wo_fold_block = "".join(
            _extract_between(tp_src, marker, "\n};\n") + "\n};\n"
            for marker in (
                "template<int TP, bool Tail> struct WoFold : Props {",
                "template<int TP> struct WoFoldEsimdK : burst::Props {",
            )
        )
        wo_reduce_block = _extract_between(
            tp_src,
            "template<int TP, bool Tail> struct WoReduce : Props {",
            "inline void wo_reduce(",
        )
        wide_mask_block = _extract_between(
            wide_src,
            "bool supports_wide_batch() const override",
            "};\n\n} // namespace b70",
        )

        cpp = f"""
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#define SYCL_ESIMD_FUNCTION
#define SYCL_ESIMD_KERNEL

namespace b70 {{
inline bool env_flag(const char* name, bool def) {{
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}}
}}

namespace sycl {{
template<class T, int N> struct vec {{
    std::array<T, N> d{{}};
    vec() = default;
    explicit vec(T v) {{ d.fill(v); }}
    T& operator[](int i) {{ return d[i]; }}
    const T& operator[](int i) const {{ return d[i]; }}
    friend vec operator+(const vec& a, const vec& b) {{
        vec r; for (int i = 0; i < N; ++i) r[i] = a[i] + b[i]; return r;
    }}
    friend vec operator*(const vec& a, T s) {{
        vec r; for (int i = 0; i < N; ++i) r[i] = a[i] * s; return r;
    }}
    vec& operator+=(const vec& b) {{
        for (int i = 0; i < N; ++i) d[i] = d[i] + b[i];
        return *this;
    }}
}};
template<int D> struct nd_item {{
    size_t g0 = 0, g1 = 0;
    size_t get_global_id(int d) const {{ return d == 0 ? g0 : g1; }}
    size_t get_global_linear_id() const {{ return g0; }}
}};
template<int D> struct nd_range {{
    size_t g, l;
    nd_range(size_t g_, size_t l_) : g(g_), l(l_) {{}}
}};
namespace ext {{
namespace oneapi::experimental {{
struct properties_tag {{}};
template<class... Ts> struct properties {{ explicit properties(Ts...) {{}} }};
}}
namespace intel {{
namespace experimental {{
template<int N> struct grf_size_t {{}};
template<int N> inline constexpr grf_size_t<N> grf_size{{}};
}}
namespace esimd {{
template<int N> struct alignment_t {{}};
template<int N> inline constexpr alignment_t<N> alignment{{}};
template<class... Ts> struct properties {{ explicit properties(Ts...) {{}} }};
template<class T, int N> struct simd;
template<class Dst, class Src, int N> struct view_t {{
    const simd<Src, N>* s;
}};
template<class T, int N> struct simd {{
    std::array<T, N> d{{}};
    simd() = default;
    explicit simd(T v) {{ d.fill(v); }}
    template<class Src>
    explicit simd(view_t<T, Src, N> vw) {{
        static_assert(sizeof(T) == sizeof(Src));
        for (int i = 0; i < N; ++i) d[i] = std::bit_cast<T>(vw.s->d[i]);
    }}
    template<class Dst>
    view_t<Dst, T, N> bit_cast_view() const {{ return view_t<Dst, T, N>{{this}}; }}
    friend simd operator+(const simd& a, const simd& b) {{
        simd r; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i]; return r;
    }}
    friend simd operator*(const simd& a, T s) {{
        simd r; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * s; return r;
    }}
    friend simd operator^(const simd& a, T s) {{
        simd r; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] ^ s; return r;
    }}
    simd& operator+=(const simd& b) {{
        for (int i = 0; i < N; ++i) d[i] = d[i] + b.d[i];
        return *this;
    }}
}};
template<class T, int N, class P>
inline simd<T, N> block_load(const T* p, P) {{
    simd<T, N> r;
    std::memcpy(r.d.data(), p, sizeof(T) * N);
    return r;
}}
template<class T, int N, class P>
inline void block_store(T* p, const simd<T, N>& v, P) {{
    std::memcpy(p, v.d.data(), sizeof(T) * N);
}}
}} // namespace esimd
}} // namespace intel
}} // namespace ext
}} // namespace sycl

namespace b70 {{
namespace inkling_ops {{
namespace compact_decode {{ struct Convolution {{ void store(int, float) const {{}} }}; }}
struct ProjectionTail {{ const float *w = nullptr, *in = nullptr; float *state = nullptr; void store(int, float) const {{}} }};
}}
namespace ink_p2p {{
constexpr int width = 2304;
struct Props {{}};
struct SlotPlace {{
    template<int Mode> uint32_t ranks(const int32_t*) const {{ return 0; }}
}};
inline int slot_rank(uint32_t, int) {{ return 0; }}
template<int TP>
inline float tree_sum(float a, float b, float c, float d) {{
    if constexpr (TP == 2) {{ (void)c; (void)d; return a + b; }}
    else return (a + b) + (c + d);
}}
using b70::env_flag;

{burst_and_reduce}
{exact_block}
{wo_fold_block}
{wo_reduce_block}

}} // namespace ink_p2p
}} // namespace b70

struct ModelGraphBase {{
    virtual ~ModelGraphBase() = default;
    virtual bool supports_wide_batch() const {{ return false; }}
    virtual int max_wide_slots() const {{ return 1; }}
    virtual int slot_ctx_limit() const {{ return 0; }}
    virtual void forward_wide_batch(const int32_t*, const int32_t*, const int32_t*, int, int32_t*) {{}}
    virtual bool supports_wide_mask() const {{ return false; }}
    virtual void forward_wide_batch_masked(const int32_t*, const int32_t*, const int32_t*, int, const uint8_t*, int32_t*) {{}}
}};

namespace b70 {{
struct FakeWide : ModelGraphBase {{
    int nslots = 8, capacity = 2048;
    std::vector<int> seq_position = std::vector<int>(8, 5);
    std::vector<int> seq_parity = std::vector<int>(8, 1);
    int last_B = 0;
    bool last_head = true;
    int valid_rows = -1;
    void check_slot(int s) const {{ if (s < 0 || s >= nslots) throw std::invalid_argument("bad slot"); }}
    void decode_wide(const int32_t* slots, const int32_t*, int B, int32_t* out_ids, bool head = true) {{
        last_B = B;
        last_head = head;
        for (int i = 0; i < B; ++i) {{
            out_ids[i] = head ? (100 + i) : -1;
            ++seq_position[size_t(slots[i])];
            seq_parity[size_t(slots[i])] ^= 1;
        }}
        valid_rows = head ? B : 0;
    }}
    {wide_mask_block}
}};
}}

static void assert_0ulp(const std::vector<float>& a, const std::vector<float>& b, const char* tag) {{
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {{
        const uint32_t ua = std::bit_cast<uint32_t>(a[i]);
        const uint32_t ub = std::bit_cast<uint32_t>(b[i]);
        if (ua != ub) {{
            std::fprintf(stderr, "0-ULP MISMATCH in %s at %zu: %08x vs %08x\\n", tag, i, ua, ub);
            std::abort();
        }}
    }}
}}

template<int TP>
static void run_tp_suite(std::mt19937& rng) {{
    using namespace b70::ink_p2p;
    constexpr int m = 3;
    const size_t n = size_t(m) * width;
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    auto make_buf = [&](size_t sz) {{
        std::vector<float> v(sz);
        for (size_t i = 0; i < sz; ++i) {{
            v[i] = dist(rng) * std::ldexp(1.0f, int(rng() % 19) - 9);
            if (i % 29 == 0) v[i] = -0.0f;
        }}
        return v;
    }};

    // 1) ReduceRows vs ReduceRowsEsimdK & WoReduce vs WoReduceEsimdK
    auto r0 = make_buf(n), r1 = make_buf(n), r2 = make_buf(n), r3 = make_buf(n);
    std::vector<float> ref(n, NAN), got(n, NAN);
    ReduceRows<TP> kr{{{{}}, r0.data(), r1.data(), r2.data(), r3.data(), ref.data(), n}};
    for (size_t i = 0; i < n; ++i) kr(sycl::nd_item<1>{{i, 0}});
    const size_t bursts = n / burst::lanes;
    ReduceRowsEsimdK<TP> kre{{{{}}, r0.data(), r1.data(), r2.data(), r3.data(), got.data(), bursts}};
    for (size_t i = 0; i < bursts; ++i) kre(sycl::nd_item<1>{{i, 0}});
    assert_0ulp(ref, got, "ReduceRows");

    std::fill(ref.begin(), ref.end(), NAN);
    std::fill(got.begin(), got.end(), NAN);
    WoReduce<TP, false> kw{{{{}}, r0.data(), r1.data(), r2.data(), r3.data(), ref.data(), {{}}, m}};
    for (size_t i = 0; i < n / 4; ++i) kw(sycl::nd_item<1>{{i, 0}});
    WoReduceEsimdK<TP> kwe{{{{}}, r0.data(), r1.data(), r2.data(), r3.data(), got.data(), m}};
    for (size_t i = 0; i < size_t(m) * burst::chunks; ++i) kwe(sycl::nd_item<1>{{i, 0}});
    assert_0ulp(ref, got, "WoReduce");

    // 2) WoFold vs WoFoldEsimdK (both r0_prefolded = false and true, testing -0.0f preservation!)
    constexpr int segs = 12 / TP;
    auto s0 = make_buf(segs * n), s1 = make_buf(segs * n), s2 = make_buf(segs * n), s3 = make_buf(segs * n);
    for (bool prefolded : {{false, true}}) {{
        std::fill(ref.begin(), ref.end(), NAN);
        std::fill(got.begin(), got.end(), NAN);
        WoFold<TP, false> kf{{{{}}, s0.data(), s1.data(), s2.data(), s3.data(), ref.data(), {{}}, m, prefolded}};
        for (size_t i = 0; i < n / 4; ++i) kf(sycl::nd_item<1>{{i, 0}});
        WoFoldEsimdK<TP> kfe{{{{}}, s0.data(), s1.data(), s2.data(), s3.data(), got.data(), m, prefolded}};
        for (size_t i = 0; i < size_t(m) * burst::chunks; ++i) kfe(sycl::nd_item<1>{{i, 0}});
        assert_0ulp(ref, got, prefolded ? "WoFold(prefolded)" : "WoFold(full)");
    }}

    // 3) ExactCombine (Split=false & Split=true, escale=nullptr & non-null) + GatherRows
    auto e0 = make_buf(8 * n), e1 = make_buf(8 * n), e2 = make_buf(8 * n), e3 = make_buf(8 * n);
    auto wts = make_buf(m * 8), escale = make_buf(128);
    std::vector<int32_t> ids(m * 8), emap(128);
    for (int e = 0; e < 128; ++e) emap[e] = e % TP;
    for (int i = 0; i < m * 8; ++i) ids[i] = int32_t(rng() % 128);

    for (const float* esc : {{static_cast<const float*>(nullptr), static_cast<const float*>(escale.data())}}) {{
        std::fill(ref.begin(), ref.end(), 123.0f);
        std::fill(got.begin(), got.end(), 123.0f);
        ExactCombine<TP, false> kc{{{{}}, e0.data(), e1.data(), e2.data(), e3.data(), ids.data(), emap.data(), wts.data(), esc, ref.data(), m, -1}};
        for (size_t t = 0; t < size_t(m); ++t)
            for (size_t c4 = 0; c4 < width / 4; ++c4) kc(sycl::nd_item<2>{{t, c4}});
        ExactCombineEsimdK<TP, false> kce{{{{}}, e0.data(), e1.data(), e2.data(), e3.data(), ids.data(), emap.data(), wts.data(), esc, got.data(), m, -1, 0u}};
        for (size_t i = 0; i < size_t(m) * burst::chunks; ++i) kce(sycl::nd_item<1>{{i, 0}});
        assert_0ulp(ref, got, "ExactCombine(Split=false)");

        for (int self = 0; self < TP; ++self) {{
            std::fill(ref.begin(), ref.end(), -77.0f);
            std::fill(got.begin(), got.end(), -77.0f);
            ExactCombine<TP, true> kcs{{{{}}, e0.data(), e1.data(), e2.data(), e3.data(), ids.data(), emap.data(), wts.data(), esc, ref.data(), m, self}};
            for (size_t t = 0; t < size_t(m); ++t)
                for (size_t c4 = 0; c4 < width / 4; ++c4) kcs(sycl::nd_item<2>{{t, c4}});
            ExactCombineEsimdK<TP, true> kcse{{{{}}, e0.data(), e1.data(), e2.data(), e3.data(), ids.data(), emap.data(), wts.data(), esc, got.data(), m, self, 0u}};
            for (size_t i = 0; i < size_t(m) * burst::chunks; ++i) kcse(sycl::nd_item<1>{{i, 0}});
            assert_0ulp(ref, got, "ExactCombine(Split=true)");
        }}
    }}

    std::fill(ref.begin(), ref.end(), NAN);
    std::fill(got.begin(), got.end(), NAN);
    GatherRows<TP> kg{{{{}}, r0.data(), r1.data(), r2.data(), r3.data(), ids.data(), emap.data(), ref.data(), m}};
    for (size_t t = 0; t < size_t(m); ++t)
        for (size_t c4 = 0; c4 < width / 4; ++c4) kg(sycl::nd_item<2>{{t, c4}});
    GatherRowsEsimdK<TP> kge{{{{}}, r0.data(), r1.data(), r2.data(), r3.data(), ids.data(), emap.data(), got.data(), m}};
    for (size_t i = 0; i < size_t(m) * burst::chunks; ++i) kge(sycl::nd_item<1>{{i, 0}});
    assert_0ulp(ref, got, "GatherRows");
}}

int main() {{
    std::mt19937 rng(20261624);
    run_tp_suite<2>(rng);
    run_tp_suite<4>(rng);

    // 4) Test Inkling2WideGraph::forward_wide_batch_masked (#128 Arm A)
    b70::FakeWide fw;
    assert(fw.supports_wide_mask());
    const int32_t toks[3] = {{11, 22, 33}};
    const int32_t slots[3] = {{0, 2, 5}};
    int32_t pos[3] = {{5, 5, 5}};
    const uint8_t zero_mask[3] = {{0, 0, 0}};
    const uint8_t one_mask[3] = {{0, 1, 0}};
    int32_t out[3] = {{9, 9, 9}};

    const bool keep_head = std::getenv("B70_WIDE_SKIP_UNUSED_LM") != nullptr;
    fw.forward_wide_batch_masked(toks, slots, pos, 3, zero_mask, out);
    assert(fw.last_head == keep_head && fw.valid_rows == (keep_head ? 3 : 0));
    for (int i = 0; i < 3; ++i) assert(out[i] == (keep_head ? 100 + i : -1));
    assert(fw.seq_position[0] == 6 && fw.seq_position[2] == 6 && fw.seq_position[5] == 6);
    assert(fw.seq_parity[0] == 0 && fw.seq_parity[2] == 0 && fw.seq_parity[5] == 0);

    int32_t pos2[3] = {{6, 6, 6}};
    fw.forward_wide_batch_masked(toks, slots, pos2, 3, one_mask, out);
    assert(fw.last_head && fw.valid_rows == 3);
    assert(out[0] == 100 && out[1] == 101 && out[2] == 102);

    int32_t pos3[3] = {{7, 7, 7}};
    fw.forward_wide_batch_masked(toks, slots, pos3, 3, nullptr, out);
    assert(fw.last_head && fw.valid_rows == 3);
    assert(out[0] == 100 && out[1] == 101 && out[2] == 102);
    assert(fw.seq_position[0] == 8 && fw.seq_position[2] == 8 && fw.seq_position[5] == 8);
    assert(fw.seq_parity[0] == 0 && fw.seq_parity[2] == 0 && fw.seq_parity[5] == 0);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_ink_esimd"
            cxx = os.environ.get("CXX", "g++")
            subprocess.run(
                [cxx, "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                check=True,
            )
            env = os.environ.copy()
            env.pop("B70_WIDE_SKIP_UNUSED_LM", None)
            subprocess.run([str(exe)], env=env, check=True, timeout=30)
            subprocess.run([str(exe)], env={**env, "B70_WIDE_SKIP_UNUSED_LM": "0"},
                           check=True, timeout=30)

    def test_native_inkling_engine_decode_wide_masked(self) -> None:
        tu_src = INK_TU.read_text(encoding="utf-8")
        self.assertIn("void decode_wide_masked(", FACTORIES_HDR.read_text(encoding="utf-8"))
        self.assertIn("requires { eng.decode_wide_masked(toks, slots, pos_arr, needs, out_next); }",
                      ENGINE_TOOL.read_text(encoding="utf-8"))
        body = _extract_between(tu_src, "void NativeInklingEngine::decode_wide_masked(", "\n}\n") + "\n}\n"
        cpp = f"""
#include <cassert>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {{
struct ModelGraph {{ virtual ~ModelGraph() = default; }};
struct Inkling2WideGraph : ModelGraph {{
    std::vector<int> pos = std::vector<int>(4, 0);
    std::vector<std::string> log;
    int seq_pos(int s) const {{ return pos[size_t(s)]; }}
    void reset_seq(int s) {{ log.push_back("reset" + std::to_string(s)); pos[size_t(s)] = 0; }}
    void forward_wide_batch_masked(const int32_t*, const int32_t* slots, const int32_t* pos_arr, int B,
                                   const uint8_t* needs, int32_t* out) {{
        log.push_back("masked" + std::to_string(B));
        bool any = false;
        for (int b = 0; b < B; ++b) any = any || needs[b] != 0;
        for (int b = 0; b < B; ++b) {{
            assert(pos[size_t(slots[b])] == pos_arr[b]);   // a reused slot was reset first
            out[b] = any ? 100 + b : -1;
            pos[size_t(slots[b])] = pos_arr[b] + 1;
        }}
    }}
}};
struct NativeInklingEngine {{
    std::unique_ptr<ModelGraph> graph = std::make_unique<Inkling2WideGraph>();
    std::string err;
    std::string wide_request_error(const std::vector<int32_t>&, const std::vector<int32_t>&,
                                   const std::vector<int32_t>&) const {{ return err; }}
    void decode_wide_masked(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                            const std::vector<int32_t>& pos_arr, const std::vector<uint8_t>& needs_logits,
                            std::vector<int32_t>& out_next);
}};
{body}
}} // namespace b70

static bool throws(b70::NativeInklingEngine& e, std::vector<uint8_t> needs) {{
    std::vector<int32_t> out;
    try {{ e.decode_wide_masked({{1, 2}}, {{1, 2}}, {{0, 3}}, needs, out); }}
    catch (const std::invalid_argument& ex) {{ return std::string(ex.what()).rfind("decode_wide_masked: ", 0) == 0; }}
    return false;
}}

int main() {{
    b70::NativeInklingEngine e;
    auto* w = static_cast<b70::Inkling2WideGraph*>(e.graph.get());
    w->pos = {{0, 7, 3, 0}};
    std::vector<int32_t> out;
    e.decode_wide_masked({{11, 22}}, {{1, 2}}, {{0, 3}}, {{0, 0}}, out);
    assert((w->log == std::vector<std::string>{{"reset1", "masked2"}}));
    assert(out.size() == 2 && out[0] == -1 && out[1] == -1);
    assert(w->pos[1] == 1 && w->pos[2] == 4);
    e.decode_wide_masked({{11, 22}}, {{1, 2}}, {{1, 4}}, {{0, 1}}, out);
    assert(out[0] == 100 && out[1] == 101 && w->log.size() == 3);
    w->log.clear();
    assert(throws(e, {{1}}));                     // one mask row for two tokens
    e.err = "slot 9 is out of range";
    assert(throws(e, {{1, 1}}));
    assert(w->log.empty());                       // nothing reset or run on a rejected request
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_ink_decode_wide_masked"
            cxx = os.environ.get("CXX", "g++")
            subprocess.run(
                [cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
