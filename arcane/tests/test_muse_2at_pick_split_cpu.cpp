// Wave-2AT: pure-host verification of b70::muse::iqstrip::pick_split() with gemm_v2 = false (Wave-2AS, B70_MUSE_IQ_STRIP_GEMM_V2=0) and true.
// Decoupled: no icpx, no GPU, no build.sh. Compile with g++ from the repo root (/home/steve/llm-optimizations):
//   g++ -std=c++20 -O2 -Wall -Wextra -Wno-deprecated-declarations
//   -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels
//   -Iarcane/src -Iarcane/src/models plus -Iarcane/include/kernels/<subdir> for each subdirectory
//   and -isystem /opt/intel/oneapi/compiler/latest/include, source arcane/tests/test_muse_2at_pick_split_cpu.cpp.
// (-isystem oneAPI include is only for <sycl/sycl.hpp>, which xe2_iquant_gguf.hpp includes unconditionally;
//  B70_SHARED_HOST_ONLY + muted_launch keep every device launch out of codegen, so -lsycl is not needed.)

#define B70_SHARED_HOST_ONLY 1
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"

template <size_t>
inline sycl::event muted_launch() { return {}; }
#define prof_emit(...) ::muted_launch<sizeof(__VA_ARGS__)>()
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"
#undef prof_emit
#include "../src/models/muse_glimmer_iq_strip_q8p.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace st = b70::muse::iqstrip;

namespace {

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kL2CapM256 = size_t(16) << 20;   // M=256 L2 working-set cap: 16 MiB
static_assert(st::kL2SetOneTeam == kL2CapM256 && st::kMaxChunk == 2048 && st::kMaxChunkOneTeam == 4096);
// StripQ8pTeamKernel on dev::Wide: 32 threads per work-group (hardware cap 64 threads/work-group),
// covering kTeamRows x kTeamCols = 256 x 64 of y per work-group.
constexpr int kTeamThreads = 32;

constexpr uint32_t kTypes[] = {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S, b70::GGML_Q2_K,   b70::GGML_Q3_K,  b70::GGML_IQ4_XS,
                               b70::GGML_Q2_0,  b70::GGML_IQ1_S,   b70::GGML_IQ1_M, b70::GGML_IQ2_XS, b70::GGML_IQ2_XXS};

struct Shape {
    int N, K;   // W[N, K]
    const char* name;
};
constexpr Shape kShapes[] = {{19968, 6656, "gate_up"}, {6656, 19968, "down"}, {4096, 6656, "qkv_gate"}, {6656, 4096, "wo"}};
constexpr int kMs[] = {256, 384, 512, 1024, 2048};

struct Mode {
    const char* name;
    bool use_p32, chain_all, include_sums;
};
std::vector<Mode> modes_for(uint32_t t) {
    std::vector<Mode> m;
    if (st::supported_type(t, true)) m.push_back({"p32", true, false, false});
    if (st::supported_type(t, false)) {
        m.push_back({"p256", false, false, false});
        m.push_back({"chain_all", false, true, false});
        m.push_back({"chain_all+sums", false, true, true});
    }
    return m;
}

int checks = 0, failures = 0;
std::string ctx;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 40) std::printf("FAIL [%s] %s\n", ctx.c_str(), what);
    }
}

// Production: pick_split() with gemm_v2. In p32 (and Q2_K) it must be pick_split() without.
inline st::Split split_v2(uint32_t t, int M, int N, int K, size_t room, const Mode& mode) {
    return st::pick_split(t, M, N, K, room, mode.use_p32, st::kL2Set, mode.include_sums, mode.chain_all, true);
}
bool takes_v2(uint32_t t, const Mode& mode) { return st::math_of(t, mode.use_p32, mode.chain_all) == st::Math::chain; }

bool part_is_valid(int K, int k) {
    bool found = false;
    st::each_part(K, [&](int, int kk) {
        if (kk == k) found = true;
    });
    return found;
}

// Verifies exact partition of [0,N)x[0,K) with zero overlap on a 64 x 256 tile grid (all strip bounds are multiples of
// 64 in N and 256 in K here), plus WG, alignment, strip <= room (x has its own, or plan() has taken it off)
// and, for gemm_v2, strip+x+y <= 14 MiB, 16 MiB at M=256.
void check_schedule(uint32_t t, int M, Shape s, st::Split sp, size_t room, const Mode& mode, bool candidate) {
    if (!sp.n) {
        check(sp.k == 0, "refusal sets both n and k to 0");
        return;
    }
    check(sp.n % 64 == 0, "strip n is a multiple of 64");
    check(sp.n >= std::min(st::pad64(s.N), st::kMinChunk), "strip n >= least");
    check(sp.n <= std::min(candidate && M <= st::kTeamRows ? st::kMaxChunkOneTeam : st::kMaxChunk, st::pad64(s.N)), "strip n <= min(max chunk, pad64(N))");
    check(sp.k % 256 == 0 && sp.k > 0 && sp.k <= s.K, "part k is a multiple of 256 in (0, K]");
    check(part_is_valid(s.K, sp.k), "part k comes from each_part(K)");

    const st::Math math = st::math_of(t, mode.use_p32, mode.chain_all);
    const bool p32 = math == st::Math::p32;
    const bool sums = math == st::Math::mins || (mode.include_sums && !p32);
    const int gw = s.N / 64, gh = s.K / 256;   // all four Muse N are multiples of 64, all K multiples of 256
    std::vector<uint8_t> cover(size_t(gw) * size_t(gh), 0u);
    const int gy = (M + st::kTeamRows - 1) / st::kTeamRows;

    long long tiles = 0;
    for (int n0 = 0; n0 < s.N; n0 += sp.n) {
        const int tn = std::min(sp.n, s.N - n0);
        check(tn > 0 && tn % 16 == 0, "strip tile width positive and multiple of 16");
        check((tn + st::kTeamCols - 1) / st::kTeamCols <= 64, "WG count along N <= 64");
        check(kTeamThreads <= 64, "work-group thread count WG <= 64");
        if (M <= 512) check(((tn + st::kTeamCols - 1) / st::kTeamCols) * gy <= 64, "tile WGs <= 64 for M <= 512");
        for (int k0 = 0; k0 < s.K; k0 += sp.k) {
            const int tk = std::min(sp.k, s.K - k0);
            check(tk > 0 && tk % 256 == 0, "K part tile positive and multiple of 256");
            const size_t strip_b = st::strip_bytes(t, tn, tk, mode.use_p32, mode.chain_all);
            const size_t act_b = st::act_bytes(M, tk, p32, sums), y_b = size_t(M) * size_t(tn) * sizeof(float);
            check(strip_b <= room, "strip fits room on every tile (baseline contract)");
            if (candidate && M == 256) check(strip_b + act_b + y_b <= kL2CapM256, "M=256 strip+x+y <= 16 MiB L2 cap");
            if (candidate) check(strip_b + act_b + y_b <= (M == 256 ? kL2CapM256 : st::kL2Set), "candidate working set within L2 budget");

            const int cx0 = n0 / 64, cx1 = (n0 + tn) / 64, cy0 = k0 / 256, cy1 = (k0 + tk) / 256;
            check(n0 % 64 == 0 && (n0 + tn) % 64 == 0 && k0 % 256 == 0 && (k0 + tk) % 256 == 0, "tile bounds on 64x256 grid");
            for (int cy = cy0; cy < cy1; ++cy)
                for (int cx = cx0; cx < cx1; ++cx) {
                    uint8_t& c = cover[size_t(cy) * size_t(gw) + size_t(cx)];
                    if (c < 255u) ++c;
                }
            ++tiles;
        }
    }
    size_t covered = 0, overlaps = 0;
    for (uint8_t c : cover) {
        if (c == 1u) ++covered;
        else if (c > 1u) ++overlaps;
    }
    check(cover.size() == size_t(gw) * size_t(gh) && covered == cover.size() && overlaps == 0, "full [0,N)x[0,K) coverage, zero tile overlap");
    check(tiles == int64_t((s.N + sp.n - 1) / sp.n) * ((s.K + sp.k - 1) / sp.k), "tile count matches ceil(N/n)*ceil(K/k)");
}

std::string split_str(st::Split s, int N) {
    std::string out = "(" + std::to_string(s.n) + "," + std::to_string(s.k) + ")";
    if (s.n > 0) {
        out += " strips=";
        const int cnt = (N + s.n - 1) / s.n;
        out += std::to_string(cnt);
        if (cnt <= 8) {
            out += " [";
            int rem = N;
            for (int i = 0; i < cnt; ++i) {
                const int w = std::min(s.n, rem);
                out += std::to_string(w);
                if (i + 1 < cnt) out += "+";
                rem -= w;
            }
            out += "]";
        } else {
            out += " tail=" + std::to_string(N % s.n);
        }
    }
    return out;
}

}  // namespace

int main() {
    static_assert(sizeof(kTypes) / sizeof(kTypes[0]) == 11, "all 11 types");
    static_assert(st::kTeamCols == 64 && st::kTeamRows == 256 && kTeamThreads == 32, "team geometry");

    const size_t rooms[] = {8 * kMiB, 12 * kMiB, 16 * kMiB, 20 * kMiB, 28 * kMiB, 36 * kMiB};

    // 1. Baseline pick_split across 4 Muse shapes, 5 Ms, all 11 types, multiple modes and rooms.
    for (Shape sh : kShapes) {
        for (int M : kMs) {
            for (uint32_t t : kTypes) {
                for (const Mode& mode : modes_for(t)) {
                    const size_t minb = st::min_strip_bytes(t, sh.N, sh.K, mode.use_p32, mode.chain_all);
                    const size_t extra[] = {minb - 1, minb, minb + 4096};
                    for (int r = -1; r < int(sizeof(rooms) / sizeof(rooms[0])) + 3; ++r) {
                        const size_t room = r < 0 ? minb + 7 : (r < int(sizeof(rooms) / sizeof(rooms[0])) ? rooms[r] : extra[r - int(sizeof(rooms) / sizeof(rooms[0]))]);
                        ctx = std::string("baseline ") + sh.name + " M=" + std::to_string(M) + " t=" + std::to_string(t) + " " + mode.name + " room=" + std::to_string(room);
                        const st::Split a = st::pick_split(t, M, sh.N, sh.K, room, mode.use_p32, st::kL2Set, mode.include_sums, mode.chain_all);
                        const st::Split b = st::pick_split(t, M, sh.N, sh.K, room, mode.use_p32, st::kL2Set, mode.include_sums, mode.chain_all);
                        check(a.n == b.n && a.k == b.k, "pick_split is deterministic");
                        check((room >= minb) == (a.n != 0), "pick_split non-zero iff room >= min_strip_bytes");
                        check_schedule(t, M, sh, a, room, mode, false);
                        ctx = std::string("gemm_v2 ") + sh.name + " M=" + std::to_string(M) + " t=" + std::to_string(t) + " " + mode.name + " room=" + std::to_string(room);
                        const st::Split w = split_v2(t, M, sh.N, sh.K, room, mode), w2 = split_v2(t, M, sh.N, sh.K, room, mode);
                        check(w.n == w2.n && w.k == w2.k, "gemm_v2 is deterministic");
                        check((room >= minb) == (w.n != 0), "gemm_v2 non-zero iff room >= min_strip_bytes");
                        if (!takes_v2(t, mode)) check(w.n == a.n && w.k == a.k, "gemm_v2 changes nothing for p32 and mins");
                        // Nothing within the L2 budget (x and y alone may be past it): the strips are those of the other estimate.
                        const st::Split own = takes_v2(t, mode) ? st::pick_split_v2(t, M, sh.N, sh.K, room, st::kL2Set, mode.include_sums, mode.chain_all) : st::Split{};
                        check(own.n ? w.n == own.n && w.k == own.k : w.n == a.n && w.k == a.k, "gemm_v2 falls back to the other estimate");
                        check_schedule(t, M, sh, w, room, mode, own.n != 0);
                        if (takes_v2(t, mode) && M <= 512 && room >= 8 * kMiB) check(own.n != 0, "gemm_v2 has strips of its own at the rooms of the graph");
                    }
                }
            }
        }
    }

    // 2. Known reference static_asserts from iq_strip_q8p.hpp, re-checked at run time.
    ctx = "reference static_assert values";
    check(st::split_is(st::pick_split(b70::GGML_IQ3_S, 512, 19968, 6656, 8 * kMiB), 2048, 3328), "IQ3_S gate_up 512");
    check(st::split_is(st::pick_split(b70::GGML_IQ3_S, 512, 4096, 6656, 8 * kMiB), 2048, 3328), "IQ3_S qkv_gate 512");
    check(st::split_is(st::pick_split(b70::GGML_IQ3_S, 512, 6656, 19968, 28 * kMiB), 1664, 4096), "IQ3_S down 512 p32");
    check(st::split_is(st::pick_split(b70::GGML_IQ3_S, 512, 6656, 4096, 36 * kMiB), 1664, 4096), "IQ3_S wo 512");
    check(st::split_is(st::pick_split(b70::GGML_Q3_K, 512, 19968, 6656, 8 * kMiB, false), 2048, 3328), "Q3_K gate_up 512 p256");
    check(st::split_is(st::pick_split(b70::GGML_Q2_K, 512, 19968, 6656, 8 * kMiB, false), 2048, 3328), "Q2_K gate_up 512 p256");
    check(st::split_is(st::pick_split(b70::GGML_Q3_K, 512, 6656, 19968, 28 * kMiB, false), 1920, 4096), "Q3_K down 512 p256");
    check(st::split_is(st::pick_split(b70::GGML_Q2_K, 512, 6656, 19968, 28 * kMiB, false), 1664, 4096), "Q2_K down 512 p256");
    check(st::split_is(st::pick_split(b70::GGML_IQ2_S, 512, 19968, 6656, 8 * kMiB, false, st::kL2Set, true, true), 2048, 3328), "IQ2_S gate_up sums chain_all");
    check(st::split_is(st::pick_split(b70::GGML_IQ2_S, 512, 6656, 19968, 28 * kMiB, false, st::kL2Set, false, true), 1920, 4096), "IQ2_S down chain_all");

    // 3. Required baseline confirmation: down (6656x19968), chain_all=true, IQ2_S and Q3_K -> (1920, 4096) = 3x1920+896.
    const Shape down = {6656, 19968, "down"};
    for (uint32_t t : {b70::GGML_IQ2_S, b70::GGML_Q3_K}) {
        ctx = std::string("down chain_all 3x1920+896 t=") + std::to_string(t);
        const st::Split b = st::pick_split(t, 512, down.N, down.K, 28 * kMiB, false, st::kL2Set, false, true);
        check(b.n == 1920 && b.k == 4096, "down chain_all baseline is (1920, 4096)");
        int widths[8] = {}, cnt = 0, rem = down.N;
        while (rem > 0 && cnt < 8) {
            widths[cnt++] = std::min(b.n, rem);
            rem -= widths[cnt - 1];
        }
        check(cnt == 4 && widths[0] == 1920 && widths[1] == 1920 && widths[2] == 1920 && widths[3] == 896 && rem == 0, "exact decomposition 3x1920+896");
        std::printf("BASELINE_CONFIRM down t=%u chain_all M=512 room=28MiB split=%s (3x1920+896 = %d)\n", t, split_str(b, down.N).c_str(), 3 * 1920 + 896);
    }

    // 4. gemm_v2 in chain_all, with the rooms of the graph: 8 MiB for gate_up and qkv_gate, the rest of 39 MiB behind x for down and wo.
    struct Want { int shape, M; st::Split off, on; };
    const Want wants[] = {{0, 512, {2048, 3328}, {2048, 3328}}, {0, 256, {2048, 3328}, {3328, 2304}}, {1, 512, {1920, 4096}, {1664, 4096}}, {1, 256, {1664, 5120}, {3328, 3328}},
                          {2, 512, {2048, 3328}, {2048, 3328}}, {2, 256, {2048, 3328}, {2048, 3328}}, {3, 512, {1920, 4096}, {1920, 4096}}, {3, 256, {1664, 4096}, {3328, 2048}}};
    const Mode chain_all{"chain_all", false, true, false};
    for (uint32_t t : {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S, b70::GGML_Q3_K}) {
        for (const Want& w : wants) {
            const Shape sh = kShapes[w.shape];
            const size_t room = sh.K == 6656 ? 8 * kMiB : size_t(512) * 19968 * 4 - st::act_bytes(w.M, sh.K, false, false);
            const st::Split off = st::pick_split(t, w.M, sh.N, sh.K, room, false, st::kL2Set, false, true, false), on = split_v2(t, w.M, sh.N, sh.K, room, chain_all);
            ctx = std::string("graph ") + sh.name + " t=" + std::to_string(t) + " M=" + std::to_string(w.M);
            check(st::split_is(off, w.off.n, w.off.k), "gemm_v2=0 has the strips of Wave-2AS");
            check(st::split_is(on, w.on.n, w.on.k), "gemm_v2=1 has its own");
            const size_t work = st::strip_bytes(t, on.n, on.k, false, true) + st::act_bytes(w.M, on.k, false, false) + size_t(w.M) * on.n * sizeof(float);
            check(work <= (w.M == 256 ? kL2CapM256 : st::kL2Set), "working set within the L2 budget");
            std::printf("GRAPH %-8s t=%-2u M=%d  gemm_v2=0 %s -> gemm_v2=1 %s  work=%.2f MiB\n", sh.name, t, w.M, split_str(off, sh.N).c_str(), split_str(on, sh.N).c_str(),
                        double(work) / double(kMiB));
        }
    }

    std::printf("test_muse_2at_pick_split_cpu %s checks=%d failures=%d\n", (failures == 0 && checks > 0) ? "PASS" : "FAIL", checks, failures);
    return failures == 0 && checks > 0 ? 0 : 1;
}
