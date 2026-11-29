#pragma once
// moe_wide_plan.hpp: the chunk plan of the compact wide NVFP4 expert path (xmx_moe_wide.hpp, steps of 9-32
// independent tokens), host and device. No SYCL and no device state: the device planner (xw::plan_wide) and the host
// test (tools/test_wide_moe.cpp) call the same functions, so the test checks the index arithmetic the card runs.
//
// From moe_group's grouping (experts ascending, slots ascending inside an expert; expert e's cnt slots at sorted
// positions start_e .. start_e + cnt - 1 of slots[]), each expert becomes ceil(cnt / 8) chunks: whole chunks of 8 rows
// and one remainder of 1-7 rows. A chunk of n rows runs XSmall3's body<body_rows(n)> (1, 2, 4 or 8 DPAS rows). Its
// segment sums go to padded rows p0 .. p0 + body_rows(n) - 1: the expert's padded rows start at p0_e (the prefix sum
// of padded_of over the lower experts) and its chunk j at p0_e + 8 j, so the slot at sorted position start_e + i has
// padded row p0_e + i (spad) and sorted position start_e + i (spos). Inputs (P), H (Hp) and segment sums all use spad;
// each chunk's rounded tail rows are explicit BF16 zeros, so body<M> never reads another expert's rows.
#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace ink::xw {
constexpr int CH = 8;        // rows per chunk: XSmall3's widest body (body<8>)
constexpr int TOK_MAX = 32;  // tokens per step of the wide path (the planner itself takes any K)
constexpr int NE_MAX = 256;  // experts: one planner work-group of 256 lanes, one lane per expert

// XSmall3's body for a chunk of n rows (1 <= n <= 8): the rows its DPAS tiles hold (XSmall3::operator()'s choice)
constexpr int body_rows(int n) { return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8; }
constexpr int chunks_of(int cnt) { return cnt > 0 ? (cnt + CH - 1) / CH : 0; }
// padded rows of an expert with cnt slots: its whole chunks of 8, then its remainder's body rows
constexpr int padded_of(int cnt) { return cnt > 0 ? cnt / CH * CH + (cnt % CH ? body_rows(cnt % CH) : 0) : 0; }
// Bounds over every routing of K slots to ne experts. padded_of(n) <= 8 n / 5 for every n >= 1 (equality at n = 5),
// so the padded rows are at most floor(8 K / 5): 204 at K = 128 (B 16), 409 at K = 256 (B 32), reached by 5-slot
// experts. Chunks: ceil(n / 8) <= 1 + (n - 1) / 8, so at most A + (K - A) / 8 with A = min(ne, K) active experts
// (128 at K = 128, 144 at K = 256 with 128 experts).
constexpr int padded_bound(int K) {
    return K > 0 ? static_cast<int>((static_cast<uint64_t>(K) * 8u) / 5u) : 0;
}
constexpr int chunk_bound(int K, int ne) {
    const int a = K < ne ? K : ne;
    return K > 0 && ne > 0 ? a + (K - a) / CH : 0;
}
constexpr int C_CHUNKS = 0, C_VALID = 1, C_PADDED = 2, C_N = 3; // count[]: chunks, grouped (valid) slots, padded rows
struct Plan { // device arrays (xmx_moe_wide.hpp Wide) or host arrays (the test)
    int32_t *count = nullptr;                                         // [C_N]
    int32_t *cexp = nullptr, *cs0 = nullptr, *cn = nullptr, *cp0 = nullptr; // [chunk_bound]: expert, first sorted position, rows, first padded row
    int32_t *spad = nullptr, *spos = nullptr;                         // [K]: slot s's padded row, its sorted position (-1: no expert)
};
inline bool id_valid(int32_t id, int ne) { return id >= 0 && id < ne; }
// expert e: cnt >= 1 slots at slots[start ..], its chunks from c0, its padded rows from p0 (exclusive prefix sums of
// cnt, chunks_of, padded_of over the lower experts)
inline void plan_expert(const Plan &w, int e, int cnt, int start, int c0, int p0, const int32_t *slots) {
    for (int j = 0; j * CH < cnt; ++j) {
        const int r = cnt - j * CH;
        w.cexp[c0 + j] = e;
        w.cs0[c0 + j] = start + j * CH;
        w.cn[c0 + j] = r < CH ? r : CH;
        w.cp0[c0 + j] = p0 + j * CH;
    }
    for (int i = 0; i < cnt; ++i) {
        const int s = slots[start + i];
        w.spad[s] = p0 + i;
        w.spos[s] = start + i;
    }
}
// slot s with an id outside [0, ne): in no group (moe_group skips it), so no chunk row; its maps say so
inline void plan_invalid(const Plan &w, const int32_t *ids, int s, int ne) {
    if (!id_valid(ids[s], ne)) { w.spad[s] = -1; w.spos[s] = -1; }
}
// Host-checked layout for carving an entire Wide (including its plan) from one 256-byte-aligned allocation.
// Offsets and sizes are bytes. The arithmetic is shared by xmx_moe_wide.hpp and test_multi_plan.cpp.
struct WideScratchLayout {
    size_t p_off = 0, hp_off = 0, s_off = 0, plan_off = 0, total = 0;
    size_t p_bytes = 0, hp_bytes = 0, s_bytes = 0, plan_bytes = 0;
};
inline size_t wide_align256(size_t v) {
    if (v > SIZE_MAX - 255) throw std::overflow_error("wide scratch: byte overflow");
    return (v + 255) / 256 * 256;
}
inline size_t wide_bytes(size_t n, size_t size) {
    if (size && n > SIZE_MAX / size) throw std::overflow_error("wide scratch: byte overflow");
    return n * size;
}
inline size_t wide_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::overflow_error("wide scratch: byte overflow");
    return a + b;
}
inline WideScratchLayout wide_scratch_layout(int ne, int kmax, int E, int nff) {
    if (ne <= 0 || ne > NE_MAX || kmax <= 0 || E <= 0 || nff <= 0 || E % 128 || nff % 64)
        throw std::runtime_error("wide scratch: shapes (ne 1-256, E % 128, nff % 64)");
    const size_t prs = (static_cast<size_t>(kmax) * 8u) / 5u;
    const size_t a = static_cast<size_t>(kmax < ne ? kmax : ne);
    const size_t cb = a + (static_cast<size_t>(kmax) - a) / CH;
    const size_t ngu = ((size_t)E / 16 + 15) / 16, ndn = ((size_t)nff / 16 + 15) / 16;
    WideScratchLayout l;
    l.p_bytes = wide_bytes(wide_bytes(wide_bytes(3, prs), (size_t)E), 2);
    l.hp_bytes = wide_bytes(wide_bytes(wide_bytes(3, prs), (size_t)nff), 2);
    const size_t sg = wide_bytes(wide_bytes(wide_bytes(ngu, prs), (size_t)2 * nff), 4);
    const size_t sd = wide_bytes(wide_bytes(wide_bytes(ndn, prs), (size_t)E), 4);
    l.s_bytes = sg > sd ? sg : sd;
    l.plan_bytes = wide_bytes(wide_add(wide_add(C_N, wide_bytes(4, cb)), wide_bytes(2, (size_t)kmax)), 4);
    l.hp_off = wide_align256(l.p_bytes);
    l.s_off = wide_add(wide_align256(l.hp_off), wide_align256(l.hp_bytes));
    l.plan_off = wide_add(wide_align256(l.s_off), wide_align256(l.s_bytes));
    l.total = wide_add(wide_align256(l.plan_off), l.plan_bytes);
    return l;
}
inline Plan wide_plan_carve(int ne, int kmax, void *base, size_t bytes) {
    if (ne <= 0 || ne > NE_MAX || kmax <= 0)
        throw std::runtime_error("wide scratch: invalid plan counts");
    const size_t a = static_cast<size_t>(kmax < ne ? kmax : ne);
    const size_t cb = a + (static_cast<size_t>(kmax) - a) / CH;
    const size_t need = wide_bytes(wide_add(wide_add(C_N, wide_bytes(4, cb)), wide_bytes(2, (size_t)kmax)), 4);
    if (!base || reinterpret_cast<uintptr_t>(base) % alignof(int32_t) || bytes < need)
        throw std::runtime_error("wide scratch: plan alignment or size");
    Plan p;
    p.count = static_cast<int32_t *>(base);
    p.cexp = p.count + C_N; p.cs0 = p.cexp + cb; p.cn = p.cs0 + cb; p.cp0 = p.cn + cb;
    p.spad = p.cp0 + cb; p.spos = p.spad + kmax;
    return p;
}
struct WideScratchCarve {
    WideScratchLayout layout;
    uint8_t *P = nullptr, *Hp = nullptr, *S = nullptr;
    Plan plan;
};
inline WideScratchCarve wide_scratch_carve(int ne, int kmax, int E, int nff, void *base, size_t bytes) {
    WideScratchCarve c;
    c.layout = wide_scratch_layout(ne, kmax, E, nff);
    if (!base || reinterpret_cast<uintptr_t>(base) % 256 || bytes < c.layout.total)
        throw std::runtime_error("wide scratch: base alignment or size");
    uint8_t *b = static_cast<uint8_t *>(base);
    c.P = b + c.layout.p_off; c.Hp = b + c.layout.hp_off; c.S = b + c.layout.s_off;
    c.plan = wide_plan_carve(ne, kmax, b + c.layout.plan_off, c.layout.plan_bytes);
    return c;
}
} // namespace ink::xw
