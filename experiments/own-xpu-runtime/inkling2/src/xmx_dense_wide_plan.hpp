// xmx_dense_wide_plan.hpp: the geometry and index maps of the compact wide attention-projection kernels
// (xmx_dense_wide.hpp: steps of 9-32 tokens on the Q8E / Q6E / BFE attention matrices), free of SYCL so that the host
// test (tools/test_wide_dense.cpp) checks the very functions the kernels and their launcher call.
//
// One launch runs jobs (xd::EJobs: matrices with the same number of inputs). A work-group is one block of 16 rows of
// one job; its TS x ng threads (ng = cols / 256): thread lid = ts * ng + gi computes group gi (256 inputs) for the NT
// token tiles (8 tokens each) from tile ts * NT. Inputs: the three bf16 parts in xd::splite<MP>'s PE layout with
// MP = 8 NT TS tokens (tokens past the step's are zero there). Tiles past the step's last token are skipped: their
// rows are zeros and never stored. The group sums go to local memory, then thread tt (< tiles_live) folds token tile
// tt: total = 0, total = total + group sum g for g = 0, 1, ... (the order of xd::dense / XDGroupEJ).
#pragma once
#include <cstddef>
#include <cstdint>

namespace ink::xdw {
constexpr int TOK_MIN = 9, TOK_MAX = 32;   // the steps these kernels are for (1-8 tokens keep xd::dgroupej)
constexpr int NGM = 12;                    // groups of 256 inputs per row block, at most (3,072 inputs)
constexpr int JMAX = 8;                    // jobs per launch (xd::EJ_MAX)
enum { WK_Q8 = 0, WK_BF = 1, WK_Q6 = 2 };  // = xd::EK_Q8 / EK_BF / EK_Q6 (checked in xmx_dense_wide.hpp)
// bytes per (16 rows, group of 256 inputs): Q8E (xd::TG), Q6E (xd::TG6), BFE (16 steps x 512)
constexpr int UNIT_Q8 = 4352, UNIT_Q6 = 5120, UNIT_BF = 8192;
constexpr int TILE_F = 128;                // floats in one 8-token x 16-row accumulator tile
constexpr int TILE_B = TILE_F * 4;         // its local-memory bytes

constexpr int mp_for(int n) { return n <= 16 ? 16 : 32; } // the parts width for a step of n (9-32) tokens
constexpr int tiles_live(int mst) { return (mst + 7) / 8; }
constexpr int unit_bytes(int kind) { return kind == WK_BF ? UNIT_BF : kind == WK_Q6 ? UNIT_Q6 : UNIT_Q8; }
constexpr bool cols_ok(int cols) { return cols >= 256 && cols % 256 == 0 && cols / 256 <= NGM; }
// local memory is sized for 9 groups (inputs <= 2,304) or 12 (<= 3,072): more work-groups fit beside each other
constexpr int ng_class(int ng) { return ng <= 9 ? 9 : 12; }
constexpr int slm_bytes(int ngc, int ntt) { return ngc * ntt * TILE_B; }
constexpr uint32_t slm_off(int ntt, int gi, int tile) { return (uint32_t)((gi * ntt + tile) * TILE_B); }

// xd::splite<MP>'s PE layout (xmx_esimd.hpp): value e of token t, step s (0, 1) of block j (0-7) of group g, one part
constexpr size_t pe_index(int mp, int g, int j, int s, int t, int e) {
    return ((((size_t)g * 8 + j) * 2 + s) * (size_t)mp + (size_t)t) * 16 + (size_t)e;
}
constexpr size_t pe_part(int mp, int cols) { return (size_t)cols * (size_t)mp; } // part stride
constexpr size_t pe_group(int mp, int g) { return pe_index(mp, g, 0, 0, 0, 0); }
// the 8 x 16 A operand (row-major: token, then input) of token tile tl, step s of block j, from the group's first value
constexpr size_t pe_tile(int mp, int j, int s, int tl) { return pe_index(mp, 0, j, s, 8 * tl, 0); }

// a job's weight unit (row block r16, group gi)
constexpr size_t unit_off(int kind, int r16, int ng, int gi) { return ((size_t)r16 * (size_t)ng + (size_t)gi) * (size_t)unit_bytes(kind); }
// inside a Q8E / Q6E unit: block j's 512 code bytes (Q6E: its steps 2j and 2j + 1); the code of input k (0-31 of the
// block) and row n at code_block(j) + code_byte(k, n)
constexpr int code_block(int j) { return 512 * j; }
constexpr int code_byte(int k, int n) { return 64 * (k / 4) + 4 * n + k % 4; }
// "pairs" (XDGroupEJ): dword kk (0-7) of step s's operand takes input 2kk's 16 codes from the int8 region at
// pair_off(s, kk) (stride 4, one per row) and input 2kk + 1's from pair_off(s, kk) + 1
constexpr int pair_off(int s, int kk) { return 64 * (4 * s + kk / 2) + 2 * (kk % 2); }
constexpr int q8_scale(int j) { return 4096 + 32 * j; }  // block j's 16 row scales (halves, row n at + 2n)
constexpr int q6_scale(int j) { return 4096 + 128 * j; } // steps 2j, 2j + 1: 32 floats (step 2j + s, row n at + 64 s + 4n)
constexpr int bf_step(int j, int s) { return 1024 * j + 512 * s; } // BFE: dword kk n = (input 2kk, row n) | (2kk + 1, n) << 16

// xd::EJob::lk = ldy | rows << 14 | kind << 28; the kind is the whole unsigned high nibble (0-15), so that a packed
// kind 3-15 reaches refuse() as itself instead of aliasing a valid kind (a mask of 3 would read kind 4 as Q8E)
constexpr int lk_ldy(int lk) { return lk & 0x3fff; }
constexpr int lk_rows(int lk) { return (lk >> 14) & 0x3fff; }
constexpr int lk_kind(int lk) { return (int)((uint32_t)lk >> 28); }
constexpr int lk_pack(int ldy, int rows, int kind) { return (int)((uint32_t)ldy | (uint32_t)rows << 14 | (uint32_t)kind << 28); }
// the job of work-group w: the last job whose first row block is <= w (XDGroupEJ's search)
constexpr int job_of(const int *rb0, int nj, int w) {
    int jn = 0;
    for (int k = 1; k < JMAX; ++k)
        if (k < nj && w >= rb0[k]) jn = k;
    return jn;
}
// a BF job's last block of 16 rows may hold only 8 (rows % 16 == 8): those 8 are stored
constexpr bool half_block(int rows, int r16) { return rows - r16 * 16 < 16; }
// cm = cols | mst << 16 (one int: XDGroupEJ's packing; a second int member made IGC 2026.1 crash)
constexpr int cm_pack(int cols, int mst) { return cols | (mst << 16); }
constexpr int cm_cols(int cm) { return cm & 0xffff; }
constexpr int cm_mst(int cm) { return cm >> 16; }

struct JobDesc { int kind, rows, ldy; uintptr_t W, P, y; };
// why the launcher refuses a launch (nullptr: accepted); mp = the kernel's parts width
inline const char *refuse(const JobDesc *jd, int nj, int cols, int mst, int mp) {
    if (nj < 1 || nj > JMAX) return "jobs: 1-8 per launch";
    if (!cols_ok(cols)) return "inputs: a multiple of 256, at most 3,072";
    if (mst < 1 || mst > mp) return "tokens: 1 to the parts width";
    for (int k = 0; k < nj; ++k) {
        const JobDesc &j = jd[k];
        if (j.kind != WK_Q8 && j.kind != WK_BF && j.kind != WK_Q6) return "job kind";
        if (j.rows < 1 || j.rows >= (1 << 14) || j.rows % (j.kind == WK_BF ? 8 : 16)) return "job rows";
        if (j.ldy < j.rows || j.ldy >= (1 << 14) || j.ldy % 4) return "job row stride";
        if (!j.W || !j.P || !j.y || j.W % 16 || j.P % 16 || j.y % 16) return "job pointers (16-byte aligned)";
    }
    return nullptr;
}
// why the launcher refuses a packed job table (xd::EJobs or the host test's copy: j[k].W / P / y / lk / rb0, nj, nrb),
// decoded exactly as the kernel decodes it; ngk = the kernel's local-memory groups (NG); nullptr: accepted
template <class Jobs> inline const char *refuse_jobs(const Jobs &jb, int cols, int mst, int mp, int ngk) {
    if (jb.nj < 1 || jb.nj > JMAX) return "jobs: 1-8 per launch";
    JobDesc jd[JMAX] = {};
    for (int k = 0; k < jb.nj; ++k) {
        const int lk = jb.j[k].lk;
        jd[k] = JobDesc{lk_kind(lk), lk_rows(lk), lk_ldy(lk), reinterpret_cast<uintptr_t>(jb.j[k].W), reinterpret_cast<uintptr_t>(jb.j[k].P),
                        reinterpret_cast<uintptr_t>(jb.j[k].y)};
    }
    if (const char *why = refuse(jd, jb.nj, cols, mst, mp)) return why; // (kinds first: nothing below reads a refused one)
    if (cols / 256 > ngk) return "more groups than the kernel's local memory holds";
    int nrb = 0;
    for (int k = 0; k < jb.nj; ++k) {
        if (jb.j[k].rb0 != nrb) return "job row blocks out of order";
        nrb += (jd[k].rows + 15) / 16;
    }
    if (nrb != jb.nrb) return "row block count";
    return nullptr;
}
// the four kernel shapes: <NT, TS> = token tiles per thread, threads per group
struct Shape { int nt, ts; };
constexpr Shape SHAPES[4] = {{2, 1}, {1, 2}, {4, 1}, {2, 2}};
constexpr const char *SHAPE_NAME[4] = {"wide16<2,1>", "wide16<1,2>", "wide32<4,1>", "wide32<2,2>"};
constexpr int shape_mp(int s) { return 8 * SHAPES[s].nt * SHAPES[s].ts; }
} // namespace ink::xdw
