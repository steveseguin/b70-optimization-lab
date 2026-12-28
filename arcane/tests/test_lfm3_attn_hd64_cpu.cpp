// Pure-CPU test for Wave-LFM2 b70::lfm3::attn_hd64::* host helpers and lfm3_graph.hpp wiring contract.
//
// Build & run (no SYCL / GPU required; -DB70_SHARED_HOST_ONLY; INCS = "-Iarcane/include -Iarcane/include/runtime
// -Iarcane/include/loaders -Iarcane/include/kernels/quant -Iarcane/src -Iarcane/src/models"):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY $INCS arcane/tests/test_lfm3_attn_hd64_cpu.cpp -o /tmp/test_lfm3_attn_hd64_cpu
//   /tmp/test_lfm3_attn_hd64_cpu            (run from repo root or from arcane/tests)
//
// Also validates arcane/src/models/lfm3_graph.hpp source wiring:
//   - #include "lfm3_attn_hd64.hpp" inside an active #ifndef B70_XE_LPG region
//   - attn_hd64_fast_allowed(outer_verify): head_dim 64, enabled, not Lossless, no outer verify mode, no prompt lookup
//   - forward_rows() reads verify_mode_on() before its own VerifyScope and hands it to run_layers()
//   - run_layers() passes attn_hd64_fast_allowed(outer_verify) && !verifying to every try_launch_attn_hd64<...>(...)
//   - hc_key() sets bit (1u << 26) from the same predicate, and quality_mode for head_dim 64
//   - d_bcx allocation sized >= MAX_PREFILL_CHUNK * 3 * n_embd

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if !__has_include("../src/models/lfm3_attn_hd64.hpp")
#error "Required header ../src/models/lfm3_attn_hd64.hpp is missing; refusing to build stub"
#endif
#include "../src/models/lfm3_attn_hd64.hpp"

namespace {

namespace m = b70::lfm3::attn_hd64;

static_assert(m::kHd == 64, "kHd must be 64");
static_assert(m::kMaxSplits == 128, "kMaxSplits must be 128");
static_assert(m::kMaxLsc2dHeight == 16777215, "kMaxLsc2dHeight must be 16777215");
static_assert(m::kScratchFloatsPerHeadSplit == 66, "kScratchFloatsPerHeadSplit must be 66");

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 100) std::cerr << "FAIL: " << msg << "\n";
    }
}

const char* route_name(m::Hd64Route r) {
    switch (r) {
        case m::Hd64Route::Fallback: return "Fallback";
        case m::Hd64Route::Exact: return "Exact";
        case m::Hd64Route::Fa2Xmx: return "Fa2Xmx";
        case m::Hd64Route::DecodeSplit: return "DecodeSplit";
    }
    return "Unknown";
}

const char* const kEnvNames[] = {
    "B70_LFM3_ATTN_HD64",
    "B70_LFM3_ATTN_HD64_FA2",
    "B70_FA_XMX",
    "B70_GQA_SPLITK",
    "B70_LFM3_ATTN_HD64_SPLITS",
};
constexpr int kNumEnvVars = 5;

struct EnvGuard {
    bool was_set[kNumEnvVars];
    std::string saved[kNumEnvVars];

    EnvGuard() {
        for (int i = 0; i < kNumEnvVars; ++i) {
            const char* v = std::getenv(kEnvNames[i]);
            was_set[i] = (v != nullptr);
            if (v) saved[i] = v;
        }
    }
    ~EnvGuard() {
        for (int i = 0; i < kNumEnvVars; ++i) {
            if (was_set[i]) ::setenv(kEnvNames[i], saved[i].c_str(), 1);
            else ::unsetenv(kEnvNames[i]);
        }
    }
    void clear_all() {
        for (int i = 0; i < kNumEnvVars; ++i) ::unsetenv(kEnvNames[i]);
    }
};

void set_kv(const char* key, const char* val) { ::setenv(key, val, 1); }

// 128-byte-aligned pointer views over owned std::vector storage (never dereferenced by host-only route helpers).
struct AlignedBytes {
    std::vector<uint8_t> storage;
    uintptr_t base = 0;

    explicit AlignedBytes(size_t bytes = 4096) : storage(bytes + 256u, 0u) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(storage.data());
        base = (p + 127u) & ~uintptr_t(127u);
    }
    uintptr_t aligned(size_t offset = 0) const { return base + offset; }
};

struct RouteArgs {
    bool q8_kv = false;
    AlignedBytes qb{8192}, kb{65536}, vb{65536}, kscb{4096}, vscb{4096}, ob{8192};
    const float* Q = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    const void* k_sc = nullptr;
    const void* v_sc = nullptr;
    float* out = nullptr;
    int M = 32;
    int pos0 = 128;
    int n_heads = 32;
    int n_kv_heads = 8;
    int head_dim = 64;
    int swa_window = 0;
    bool allow_fast = true;

    RouteArgs() { reset_ptrs(); }
    void reset_ptrs() {
        Q = reinterpret_cast<const float*>(qb.aligned());
        out = reinterpret_cast<float*>(ob.aligned());
        k_ptr = reinterpret_cast<const void*>(kb.aligned());
        v_ptr = reinterpret_cast<const void*>(vb.aligned());
        k_sc = reinterpret_cast<const void*>(kscb.aligned());
        v_sc = reinterpret_cast<const void*>(vscb.aligned());
    }
    m::Hd64Route call(const m::Hd64EnvConfig& env) const {
        return m::select_hd64_route(q8_kv, Q, k_ptr, v_ptr, k_sc, v_sc, out, M, pos0, n_heads, n_kv_heads,
                                    head_dim, swa_window, allow_fast, env);
    }
};

std::string strip_ws(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
    }
    return out;
}

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return !out.empty();
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    return lines;
}

std::string strip_line_comments(const std::string& text) {
    std::string out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        const size_t pos = line.find("//");
        if (pos != std::string::npos) line.erase(pos);
        out += line;
        out.push_back('\n');
    }
    return out;
}

void test_parse_hd64_env() {
    EnvGuard guard;
    guard.clear_all();

    {
        const m::Hd64EnvConfig d = m::parse_hd64_env();
        check(d.enabled == true && d.fa2_enabled == true && d.global_fa_xmx == true &&
                  d.global_splitk == true && d.split_override == 0,
              "parse_hd64_env defaults with all 5 env vars unset");
    }

    struct BoolField {
        const char* env_name;
        size_t field_idx;  // 0=enabled, 1=fa2_enabled, 2=global_fa_xmx, 3=global_splitk
    };
    const BoolField bool_fields[] = {
        {"B70_LFM3_ATTN_HD64", 0},
        {"B70_LFM3_ATTN_HD64_FA2", 1},
        {"B70_FA_XMX", 2},
        {"B70_GQA_SPLITK", 3},
    };
    auto get_field = [](const m::Hd64EnvConfig& c, size_t idx) -> bool {
        switch (idx) {
            case 0: return c.enabled;
            case 1: return c.fa2_enabled;
            case 2: return c.global_fa_xmx;
            default: return c.global_splitk;
        }
    };

    for (const BoolField& bf : bool_fields) {
        for (const char* falsy : {"0", "f", "F"}) {
            guard.clear_all();
            set_kv(bf.env_name, falsy);
            const m::Hd64EnvConfig c = m::parse_hd64_env();
            bool others_ok = true;
            for (size_t j = 0; j < 4; ++j) {
                if (j != bf.field_idx && !get_field(c, j)) others_ok = false;
            }
            check(get_field(c, bf.field_idx) == false && others_ok && c.split_override == 0,
                  std::string(bf.env_name) + "=" + falsy + " sets only that flag false (other defaults intact)");
        }
        for (const char* truthy : {"1", "0"}) {
            guard.clear_all();
            set_kv(bf.env_name, truthy);
            const m::Hd64EnvConfig c = m::parse_hd64_env();
            const bool want = std::strcmp(truthy, "1") == 0;
            check(get_field(c, bf.field_idx) == want,
                  std::string(bf.env_name) + "=" + truthy + " parses expected boolean");
        }
    }

    // All four boolean toggles off simultaneously.
    guard.clear_all();
    for (const BoolField& bf : bool_fields) set_kv(bf.env_name, "0");
    {
        const m::Hd64EnvConfig c = m::parse_hd64_env();
        check(!c.enabled && !c.fa2_enabled && !c.global_fa_xmx && !c.global_splitk,
              "all four HD64 boolean env toggles = 0 parse false");
    }

    struct SplitCase { const char* val; int expected; bool exact; };
    const SplitCase split_cases[] = {
        {nullptr, 0, true},   // default (auto)
        {"-1", 0, true},      // invalid negative -> 0 (auto)
        {"0", 0, true},       // 0 = auto
        {"1", 1, true},
        {"16", 16, true},
        {"64", 64, true},
        {"128", 128, true},
        {"129", 0, true},     // above kMaxSplits -> invalid -> 0
        {"-128", 0, true},
        {"1000", 0, true},
        {"abc", 0, true},     // non-numeric -> 0
        {"16x", 0, true},     // trailing garbage must not parse as 16
    };
    for (const SplitCase& sc : split_cases) {
        guard.clear_all();
        if (sc.val) set_kv("B70_LFM3_ATTN_HD64_SPLITS", sc.val);
        const m::Hd64EnvConfig c = m::parse_hd64_env();
        if (sc.exact) {
            check(c.split_override == sc.expected,
                  std::string("B70_LFM3_ATTN_HD64_SPLITS=") + (sc.val ? sc.val : "<unset>") +
                      " -> split_override=" + std::to_string(c.split_override) +
                      " expected " + std::to_string(sc.expected));
        } else {
            check(c.split_override >= 0 && c.split_override <= 128, "split_override in range");
        }
        // SPLITS must not disturb boolean fields.
        check(c.enabled && c.fa2_enabled && c.global_fa_xmx && c.global_splitk,
              "split_override env does not alter boolean env fields");
    }
}

void test_choose_hd64_splits() {
    constexpr size_t kDbxFloats = size_t(256) * 3u * 2048u;  // 1,572,864 floats (d_bcx on n_embd=2048)
    static_assert(kDbxFloats == 1572864u, "d_bcx float count exact arithmetic");
    check(kDbxFloats == 1572864u, "d_bcx sizing arithmetic 256*3*2048 == 1572864 floats");

    // seq_len < 128 -> 1
    for (int seq : {1, 32, 64, 127}) {
        for (int M : {1, 8}) {
            const int s = m::choose_hd64_splits(seq, 32, 8, M, kDbxFloats, 0, true);
            check(s == 1, "choose_hd64_splits seq_len<128 returns 1 (seq=" + std::to_string(seq) +
                              " M=" + std::to_string(M) + " got " + std::to_string(s) + ")");
        }
    }

    // global_splitk = false -> 1
    for (int seq : {127, 128, 512, 1536, 4096, 16384, 65536, 131072}) {
        for (int M : {1, 4, 8}) {
            const int s = m::choose_hd64_splits(seq, 32, 8, M, kDbxFloats, 0, false);
            check(s == 1, "choose_hd64_splits global_splitk=false returns 1 (seq=" + std::to_string(seq) + ")");
        }
    }

    // Cap <= 128 and floor >= 1 across wide shapes / scratch sizes.
    const size_t huge_scratch = size_t(1) << 32;
    for (int seq : {128, 512, 4096, 131072, 524288, 2097152}) {
        for (int M : {1, 2, 8, 32}) {
            const int s = m::choose_hd64_splits(seq, 32, 8, M, huge_scratch, 0, true);
            check(s >= 1 && s <= 128, "choose_hd64_splits bounded in [1,128] for large scratch (seq=" +
                                          std::to_string(seq) + " s=" + std::to_string(s) + ")");
        }
    }

    // Monotonic non-decreasing auto progression across exact boundary triplets.
    const int seqs[] = {127, 128, 511, 512, 1535, 1536, 4095, 4096, 16383, 16384, 65535, 65536, 131072};
    for (int M : {1, 4, 8}) {
        int prev = 0;
        int first_long = 0;
        int last_long = 0;
        for (size_t i = 0; i < sizeof(seqs) / sizeof(seqs[0]); ++i) {
            const int s = m::choose_hd64_splits(seqs[i], 32, 8, M, huge_scratch, 0, true);
            check(s >= 1 && s <= 128, "auto splits within [1,128] at seq=" + std::to_string(seqs[i]));
            check(i == 0 || s >= prev, "auto splits monotonic non-decreasing at seq=" + std::to_string(seqs[i]) +
                                           " prev=" + std::to_string(prev) + " cur=" + std::to_string(s));
            if (seqs[i] == 127) check(s == 1, "auto progression starts at 1 for seq=127");
            if (seqs[i] == 128) first_long = s;
            last_long = s;
            prev = s;
        }
        check(last_long > 1 && last_long >= first_long,
              "auto progression grows for 131072-token sequences (s=" + std::to_string(last_long) + ")");
    }

        // Scratch-bound capping with exact kScratchFloatsPerHeadSplit (= 66) arithmetic.
        // For a single row (M=1) d_bcx = 1,572,864 floats easily covers H=32, splits=128:
        //   32 * 128 * 66 = 270,336 floats (<= 1,572,864 by 5.82x).
        // When M rows share scratch (per-row partials), exact requirement for M=8, H=32, splits=128 is:
        //   8 * 32 * 128 * 66 = 2,162,688 floats — verified at its exact boundary below.
        {
            const int s_m1 = m::choose_hd64_splits(131072, 32, 8, 1, kDbxFloats, 128, true);
            check(s_m1 == 128, "d_bcx (1,572,864 floats) covers M=1 H=32 splits=128 with 5.8x headroom (got " +
                                   std::to_string(s_m1) + ")");
            const size_t m1_partial_floats = size_t(32) * size_t(128) * size_t(m::kScratchFloatsPerHeadSplit);
            const size_t m8_partial_floats = size_t(8) * size_t(32) * size_t(128) * size_t(m::kScratchFloatsPerHeadSplit);
            check(m1_partial_floats == 270336u && m1_partial_floats <= kDbxFloats,
                  "M=1 scratch arithmetic 32*128*66 = 270,336 <= 1,572,864");
            check(m8_partial_floats == 2162688u,
                  "M=8 exact scratch arithmetic 8*32*128*66 = 2,162,688 floats");
            const int s_m8_exact = m::choose_hd64_splits(131072, 32, 8, 8, m8_partial_floats, 128, true);
            check(s_m8_exact == 128, "exact M=8 scratch (2,162,688 floats) covers splits=128 (got " +
                                         std::to_string(s_m8_exact) + ")");
            const int s_m8_short = m::choose_hd64_splits(131072, 32, 8, 8, m8_partial_floats - 1, 128, true);
            check(s_m8_short >= 1 && s_m8_short < 128, "one float below exact M=8 split-128 scratch drops below 128 (got " +
                                                         std::to_string(s_m8_short) + ")");
            // Whatever fits at d_bcx size, exact per-row scratch bound must hold for returned r > 1.
            const int s_m8_dbx = m::choose_hd64_splits(131072, 32, 8, 8, kDbxFloats, 128, true);
            check(s_m8_dbx >= 1 && s_m8_dbx <= 128 &&
                      (s_m8_dbx == 1 || size_t(8) * 32u * size_t(s_m8_dbx) * size_t(m::kScratchFloatsPerHeadSplit) <= kDbxFloats),
                  "M=8 result at d_bcx scratch respects exact M*H*r*66 <= scratch_floats arithmetic (got r=" +
                      std::to_string(s_m8_dbx) + ")");

        // Find exact scratch threshold that still allows splits=128 via binary search on the monotone predicate.
        const int s_zero = m::choose_hd64_splits(131072, 32, 8, 8, 0, 128, true);
        check(s_zero >= 1 && s_zero < 128, "tiny/zero scratch forces fewer than 128 splits (got " +
                                              std::to_string(s_zero) + ")");
        size_t lo = 1, hi = m8_partial_floats;  // predicate: choose(..., mid, override=128) == 128
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (m::choose_hd64_splits(131072, 32, 8, 8, mid, 128, true) == 128) hi = mid;
            else lo = mid + 1;
        }
        const size_t min_scratch_for_128 = lo;
        check(min_scratch_for_128 == m8_partial_floats,
              "minimum scratch threshold for M=8 H=32 128 splits equals 2,162,688 floats (got " +
                  std::to_string(min_scratch_for_128) + ")");
        check(m::choose_hd64_splits(131072, 32, 8, 8, min_scratch_for_128, 128, true) == 128,
              "scratch == min_scratch_for_128 yields exactly 128 splits");
        if (min_scratch_for_128 > 1) {
            const int below = m::choose_hd64_splits(131072, 32, 8, 8, min_scratch_for_128 - 1, 128, true);
            check(below >= 1 && below <= 127,
                  "scratch one float below threshold drops below 128 splits (got " + std::to_string(below) + ")");
        }
        // Monotonicity in scratch budget across a logarithmic sweep.
        int prev_s = 0;
        for (size_t scratch : {size_t(1024), size_t(16384), size_t(65536), size_t(131072), size_t(262144),
                               size_t(524288), kDbxFloats, huge_scratch}) {
            const int s = m::choose_hd64_splits(131072, 32, 8, 8, scratch, 0, true);
            check(s >= 1 && s <= 128 && s >= prev_s,
                  "auto splits non-decreasing with scratch_floats (scratch=" + std::to_string(scratch) + ")");
            prev_s = s;
        }
    }

    // override_splits handling: explicit valid splits 1..128 (powers of two) honored when seq & scratch allow.
    for (int ov : {1, 2, 4, 8, 16, 32, 64, 128}) {
        const int s = m::choose_hd64_splits(32768, 32, 8, 1, huge_scratch, ov, true);
        check(s == ov, "override_splits=" + std::to_string(ov) + " honored exactly (got " + std::to_string(s) + ")");
    }
    {
        const int s_auto = m::choose_hd64_splits(8192, 32, 8, 1, huge_scratch, 0, true);
        const int s_ov0 = m::choose_hd64_splits(8192, 32, 8, 1, huge_scratch, 0, true);
        const int s_ov_big = m::choose_hd64_splits(8192, 32, 8, 1, huge_scratch, 256, true);
        check(s_ov0 == s_auto && s_ov0 >= 1 && s_ov0 <= 128, "override_splits=0 means auto selection");
        check(s_ov_big >= 1 && s_ov_big <= 128, "out-of-range override_splits=256 stays capped <= 128 (got " +
                                                   std::to_string(s_ov_big) + ")");
    }
}

void test_split_policy() {
    const struct { int seq, want; } autos[] = {{1, 1},     {127, 1},   {128, 1},   {511, 1},    {512, 32},
                                               {513, 32},  {1535, 32}, {1536, 64}, {1537, 64},  {131072, 64},
                                               {INT_MAX, 64}};
    for (const auto& c : autos)
        check(m::auto_hd64_splits(c.seq) == c.want, "auto_hd64_splits(" + std::to_string(c.seq) + ") = " +
                                                        std::to_string(m::auto_hd64_splits(c.seq)) + " expected " +
                                                        std::to_string(c.want));

    // hd64_row_splits(row_len, n_splits of the launch, override).
    const struct { int len, n, ov, want; } rows[] = {
        {100, 64, 0, 1},   {511, 64, 0, 1},   {512, 64, 0, 32},   {1535, 64, 0, 32},  {1536, 64, 0, 64},
        {1536, 128, 0, 64}, {1536, 16, 0, 16}, {512, 16, 0, 16},   {512, 1, 0, 1},
        {5, 16, 16, 5},    {16, 16, 16, 16},  {200, 16, 16, 16},  {200, 128, 128, 128}, {127, 128, 128, 127},
        {200, 1, 1, 1},    {1, 128, 128, 1},
    };
    for (const auto& c : rows)
        check(m::hd64_row_splits(c.len, c.n, c.ov) == c.want,
              "hd64_row_splits(" + std::to_string(c.len) + "," + std::to_string(c.n) + "," + std::to_string(c.ov) + ") = " +
                  std::to_string(m::hd64_row_splits(c.len, c.n, c.ov)) + " expected " + std::to_string(c.want));

    const size_t huge = size_t(1) << 32;
    for (int seq : {128, 512, 1536, 131072}) {
        for (int ov : {1, 16, 64, 128})
            check(m::choose_hd64_splits(seq, 32, 8, 1, huge, ov, false) == 1,
                  "global_splitk=false beats override=" + std::to_string(ov) + " at seq=" + std::to_string(seq));
        check(m::choose_hd64_splits(seq, 32, 8, 1, huge, 1, true) == 1, "override=1 gives one split at seq=" + std::to_string(seq));
        check(m::choose_hd64_splits(seq, 32, 8, 1, huge, 0, true) == m::auto_hd64_splits(seq),
              "override=0 with ample scratch is auto_hd64_splits at seq=" + std::to_string(seq));
        check(m::choose_hd64_splits(seq, 32, 8, 1, 0, 16, true) == 1, "no scratch gives one split at seq=" + std::to_string(seq));
    }
    check(m::choose_hd64_splits(127, 32, 8, 1, huge, 16, true) == 1, "override=16 below kMinSplitKeys gives one split");
    check(m::choose_hd64_splits(128, 32, 8, 1, huge, 16, true) == 16, "override=16 at kMinSplitKeys gives 16 splits");
}

void test_select_hd64_route() {
    EnvGuard guard;
    guard.clear_all();
    const m::Hd64EnvConfig base_env = m::parse_hd64_env();

    for (bool q8_kv : {false, true}) {
        const std::string mode_tag = q8_kv ? " [Q8_KV=true]" : " [Q8_KV=false]";

        // Sanity baseline routes on 128B-aligned pointers and default env.
        {
            RouteArgs a;
            a.q8_kv = q8_kv;
            for (int M : {1, 2, 4, 8}) {
                for (int pos0 : {0, 63, 127, 128, 2048}) {
                    a.M = M; a.pos0 = pos0; a.allow_fast = true;
                    const m::Hd64Route r = a.call(base_env);
                    check(r == m::Hd64Route::DecodeSplit,
                          "M in [1,8] routes DecodeSplit" + mode_tag + " M=" + std::to_string(M) +
                              " pos0=" + std::to_string(pos0) + " got " + route_name(r));
                }
            }
            for (int M : {9, 16, 17, 31}) {
                for (int pos0 : {0, 128, 2048}) {
                    a.M = M; a.pos0 = pos0; a.allow_fast = true;
                    const m::Hd64Route r = a.call(base_env);
                    check(r == m::Hd64Route::Exact,
                          "M in [9,31] routes Exact" + mode_tag + " M=" + std::to_string(M) + " got " + route_name(r));
                }
            }
            for (int M : {32, 33, 64, 255, 256}) {
                a.M = M; a.pos0 = 128; a.allow_fast = true;
                const m::Hd64Route r = a.call(base_env);
                check(r == m::Hd64Route::Fa2Xmx,
                      "M >= 32 aligned KV + default env routes Fa2Xmx" + mode_tag + " M=" + std::to_string(M) +
                          " got " + route_name(r));
            }
        }

        // allow_fast=false ALWAYS Exact (never Fa2Xmx / DecodeSplit) for every non-fallback shape.
        for (int M : {1, 2, 7, 8, 9, 16, 31, 32, 33, 255, 256}) {
            for (int pos0 : {0, 15, 128, 2048}) {
                for (int fast_flags = 0; fast_flags < 2; ++fast_flags) {
                    RouteArgs a;
                    a.q8_kv = q8_kv; a.M = M; a.pos0 = pos0; a.allow_fast = false;
                    m::Hd64EnvConfig env = base_env;
                    if (fast_flags == 1) {
                        env.fa2_enabled = false;
                        env.global_fa_xmx = false;
                        env.split_override = 32;
                    }
                    const m::Hd64Route r = a.call(env);
                    check(r == m::Hd64Route::Exact,
                          "allow_fast=false ALWAYS Exact" + mode_tag + " M=" + std::to_string(M) +
                              " pos0=" + std::to_string(pos0) + " got " + route_name(r));
                }
            }
        }

        // enabled=false -> Fallback (both allow_fast values).
        {
            m::Hd64EnvConfig env = base_env;
            env.enabled = false;
            for (bool af : {false, true}) {
                for (int M : {1, 8, 32, 256}) {
                    RouteArgs a; a.q8_kv = q8_kv; a.M = M; a.allow_fast = af;
                    const m::Hd64Route r = a.call(env);
                    check(r == m::Hd64Route::Fallback,
                          "enabled=false -> Fallback" + mode_tag + " got " + route_name(r));
                }
            }
        }

        // HD != 64, swa != 0, M <= 0, pos0 < 0, pos0 + M overflow.
        for (int hd : {32, 128, 0, -64}) {
            for (int M : {1, 8, 32}) {
                RouteArgs a; a.q8_kv = q8_kv; a.head_dim = hd; a.M = M;
                check(a.call(base_env) == m::Hd64Route::Fallback,
                      "head_dim != 64 -> Fallback" + mode_tag + " hd=" + std::to_string(hd));
            }
        }
        for (int swa : {1, 64, 512, 4096}) {
            for (int M : {1, 8, 32}) {
                RouteArgs a; a.q8_kv = q8_kv; a.swa_window = swa; a.M = M;
                check(a.call(base_env) == m::Hd64Route::Fallback,
                      "swa_window != 0 -> Fallback" + mode_tag + " swa=" + std::to_string(swa));
            }
        }
        for (int M : {0, -1, -8}) {
            RouteArgs a; a.q8_kv = q8_kv; a.M = M;
            check(a.call(base_env) == m::Hd64Route::Fallback,
                  "M <= 0 -> Fallback" + mode_tag + " M=" + std::to_string(M));
        }
        for (int pos0 : {-1, -64, -100000, std::numeric_limits<int>::min()}) {
            RouteArgs a; a.q8_kv = q8_kv; a.pos0 = pos0; a.M = 4;
            check(a.call(base_env) == m::Hd64Route::Fallback,
                  "pos0 < 0 -> Fallback" + mode_tag + " pos0=" + std::to_string(pos0));
        }
        {
            const int imax = std::numeric_limits<int>::max();
            const int overflow_pairs[][2] = {{imax - 4, 16}, {imax - 1, 4}, {imax, 32}, {16777216, 256}};
            for (const auto& pr : overflow_pairs) {
                if (pr[0] > imax - pr[1]) {
                    RouteArgs a; a.q8_kv = q8_kv; a.pos0 = pr[0]; a.M = pr[1];
                    check(a.call(base_env) == m::Hd64Route::Fallback,
                          "pos0 + M int overflow -> Fallback" + mode_tag);
                }
            }
        }

        // n_heads % n_kv_heads != 0 and gqa % 4 != 0.
        const int bad_heads[][2] = {{30, 8}, {32, 7}, {33, 8}, {20, 8}, {32, 16}, {24, 8}, {32, 32}, {48, 8}};
        for (const auto& hk : bad_heads) {
            const int nh = hk[0], nkh = hk[1];
            for (int M : {1, 8, 32}) {
                RouteArgs a; a.q8_kv = q8_kv; a.n_heads = nh; a.n_kv_heads = nkh; a.M = M;
                const m::Hd64Route r = a.call(base_env);
                check(r == m::Hd64Route::Fallback,
                      "n_heads%n_kv_heads!=0 or gqa%4!=0 -> Fallback" + mode_tag + " nh=" +
                          std::to_string(nh) + " nkv=" + std::to_string(nkh) + " got " + route_name(r));
            }
        }

        // Null pointers: Q/out/k/v in both KV modes; k_sc/v_sc required non-null for q8_kv=true.
        for (int M : {1, 8, 32}) {
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M; a.Q = nullptr;
                check(a.call(base_env) == m::Hd64Route::Fallback, "Q=nullptr -> Fallback" + mode_tag);
            }
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M; a.out = nullptr;
                check(a.call(base_env) == m::Hd64Route::Fallback, "out=nullptr -> Fallback" + mode_tag);
            }
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M; a.k_ptr = nullptr;
                check(a.call(base_env) == m::Hd64Route::Fallback, "k=nullptr -> Fallback" + mode_tag);
            }
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M; a.v_ptr = nullptr;
                check(a.call(base_env) == m::Hd64Route::Fallback, "v=nullptr -> Fallback" + mode_tag);
            }
            if (q8_kv) {
                {
                    RouteArgs a; a.q8_kv = true; a.M = M; a.k_sc = nullptr;
                    check(a.call(base_env) == m::Hd64Route::Fallback, "k_sc=nullptr -> Fallback [Q8_KV=true]");
                }
                {
                    RouteArgs a; a.q8_kv = true; a.M = M; a.v_sc = nullptr;
                    check(a.call(base_env) == m::Hd64Route::Fallback, "v_sc=nullptr -> Fallback [Q8_KV=true]");
                }
            }

            // Misaligned pointers: odd byte address for KV (misaligned even for half / 2-byte scales), +2B for float.
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                a.Q = reinterpret_cast<const float*>(a.qb.aligned(2));
                check(a.call(base_env) == m::Hd64Route::Fallback, "misaligned Q (+2B) -> Fallback" + mode_tag);
            }
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                a.out = reinterpret_cast<float*>(a.ob.aligned(2));
                check(a.call(base_env) == m::Hd64Route::Fallback, "misaligned out (+2B) -> Fallback" + mode_tag);
            }
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                a.k_ptr = reinterpret_cast<const void*>(a.kb.aligned(1));
                check(a.call(base_env) == m::Hd64Route::Fallback, "misaligned k (+1B) -> Fallback" + mode_tag);
            }
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                a.v_ptr = reinterpret_cast<const void*>(a.vb.aligned(1));
                check(a.call(base_env) == m::Hd64Route::Fallback, "misaligned v (+1B) -> Fallback" + mode_tag);
            }
            if (q8_kv) {
                {
                    RouteArgs a; a.q8_kv = true; a.M = M;
                    a.k_sc = reinterpret_cast<const void*>(a.kscb.aligned(1));
                    check(a.call(base_env) == m::Hd64Route::Fallback, "misaligned k_sc (+1B) -> Fallback [Q8_KV=true]");
                }
                {
                    RouteArgs a; a.q8_kv = true; a.M = M;
                    a.v_sc = reinterpret_cast<const void*>(a.vscb.aligned(1));
                    check(a.call(base_env) == m::Hd64Route::Fallback, "misaligned v_sc (+1B) -> Fallback [Q8_KV=true]");
                }
            }
        }

        // fa2_enabled=false / global_fa_xmx=false routes M >= 32 to Exact.
        for (int toggle = 0; toggle < 2; ++toggle) {
            m::Hd64EnvConfig env = base_env;
            if (toggle == 0) env.fa2_enabled = false;
            else env.global_fa_xmx = false;
            for (int M : {32, 33, 64, 256}) {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                const m::Hd64Route r = a.call(env);
                check(r == m::Hd64Route::Exact,
                      std::string(toggle == 0 ? "fa2_enabled=false" : "global_fa_xmx=false") +
                          " routes M>=32 to Exact" + mode_tag + " got " + route_name(r));
            }
        }

        // max_k > kMaxLsc2dHeight (16777215) falls back from Fa2Xmx to Exact (M >= 32).
        {
            for (int M : {32, 64, 256}) {
                RouteArgs at_bound; at_bound.q8_kv = q8_kv;
                at_bound.M = M;
                at_bound.pos0 = m::kMaxLsc2dHeight - M + 1;  // max_k = pos0 + M - 1 == 16777215
                const m::Hd64Route r_bound = at_bound.call(base_env);
                check(r_bound == m::Hd64Route::Fa2Xmx,
                      "max_k == kMaxLsc2dHeight allowed for Fa2Xmx" + mode_tag + " got " + route_name(r_bound));

                RouteArgs over; over.q8_kv = q8_kv; over.M = M;
                over.pos0 = m::kMaxLsc2dHeight - M + 2;  // max_k == 16777216
                const m::Hd64Route r_over = over.call(base_env);
                check(r_over == m::Hd64Route::Exact,
                      "max_k > 16777215 routes Fa2Xmx->Exact" + mode_tag + " got " + route_name(r_over));
            }
            RouteArgs far_pos; far_pos.q8_kv = q8_kv; far_pos.M = 32; far_pos.pos0 = 20000000;
            check(far_pos.call(base_env) == m::Hd64Route::Exact,
                  "pos0=20M, M=32 -> Exact (max_k LSC limit)" + mode_tag);
        }

        // Q8 scale offsets are 32 bits wide: with 64 K/V heads a row has 256 bytes of scales, and 2^24 rows are 2^32 bytes.
        {
            RouteArgs a; a.q8_kv = q8_kv; a.n_heads = 256; a.n_kv_heads = 64; a.M = 32;
            a.pos0 = 16777215 - a.M;   // 2^24 - 1 rows: 4294967040 bytes
            check(a.call(base_env) == m::Hd64Route::Fa2Xmx, "scale offsets just below 2^32 -> Fa2Xmx" + mode_tag);
            a.pos0 += 1;               // 2^24 rows; max_k == kMaxLsc2dHeight still passes, so only the scales decide
            check(a.call(base_env) == (q8_kv ? m::Hd64Route::Exact : m::Hd64Route::Fa2Xmx),
                  "scale offsets of 2^32 -> Exact for Q8 only" + mode_tag);
        }

        // The pitch of a 2D block message ends at 2^24 bytes.
        {
            const int at = (1 << 24) / (q8_kv ? 64 : 128);
            RouteArgs a; a.q8_kv = q8_kv; a.M = 32; a.pos0 = 0;
            a.n_kv_heads = at; a.n_heads = 4 * at;
            check(a.call(base_env) == m::Hd64Route::Fa2Xmx, "pitch == 2^24 -> Fa2Xmx" + mode_tag);
            a.n_kv_heads = at + 1; a.n_heads = 4 * (at + 1);
            check(a.call(base_env) == m::Hd64Route::Exact, "pitch > 2^24 -> Exact" + mode_tag);
        }

        // n_heads * 64 has to fit an int.
        {
            const int kvh = INT_MAX / 64 / 4;
            RouteArgs a; a.q8_kv = q8_kv; a.M = 1; a.pos0 = 0;
            a.n_kv_heads = kvh; a.n_heads = 4 * kvh;
            check(a.call(base_env) == m::Hd64Route::DecodeSplit, "largest n_heads <= INT_MAX / 64 accepted" + mode_tag);
            a.n_kv_heads = kvh + 1; a.n_heads = 4 * (kvh + 1);
            check(a.n_heads > INT_MAX / 64, "fixture n_heads is above INT_MAX / 64");
            check(a.call(base_env) == m::Hd64Route::Fallback, "n_heads > INT_MAX / 64 -> Fallback" + mode_tag);
        }

        // M >= 32 with 8B-aligned (non-64B) KV -> Exact (both all-KV 8B offset and K-only / V-only 8B offset).
        for (int M : {32, 33, 64, 256}) {
            {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                a.k_ptr = reinterpret_cast<const void*>(a.kb.aligned(8));
                a.v_ptr = reinterpret_cast<const void*>(a.vb.aligned(8));
                a.k_sc = reinterpret_cast<const void*>(a.kscb.aligned(8));
                a.v_sc = reinterpret_cast<const void*>(a.vscb.aligned(8));
                check((reinterpret_cast<uintptr_t>(a.k_ptr) % 8u) == 0u &&
                          (reinterpret_cast<uintptr_t>(a.k_ptr) % 64u) != 0u,
                      "test fixture KV pointer is 8B-aligned and non-64B-aligned");
                const m::Hd64Route r = a.call(base_env);
                check(r == m::Hd64Route::Exact,
                      "M>=32 with 8B-aligned (non-64B) KV -> Exact" + mode_tag + " got " + route_name(r));
            }
            for (int which = 0; which < 2; ++which) {
                RouteArgs a; a.q8_kv = q8_kv; a.M = M;
                if (which == 0) a.k_ptr = reinterpret_cast<const void*>(a.kb.aligned(24));
                else a.v_ptr = reinterpret_cast<const void*>(a.vb.aligned(24));
                const m::Hd64Route r = a.call(base_env);
                check(r == m::Hd64Route::Exact,
                      "M>=32 with only one of K/V 8B-aligned non-64B -> Exact" + mode_tag);
            }
        }
    }
}

// The whitespace-free body of the function whose whitespace-free head is given, or "" if there is none.
std::string norm_body(const std::string& norm, const std::string& head) {
    const size_t at = norm.find(head);
    if (at == std::string::npos) return {};
    const size_t open = at + head.size() - 1;   // head ends in '{'
    int depth = 0;
    for (size_t k = open; k < norm.size(); ++k) {
        if (norm[k] == '{') ++depth;
        else if (norm[k] == '}' && --depth == 0) return norm.substr(open, k - open + 1);
    }
    return {};
}

void test_source_contract() {
    const char* candidates[] = {
        "arcane/src/models/lfm3_graph.hpp",
        "src/models/lfm3_graph.hpp",
        "../src/models/lfm3_graph.hpp",
        "../../arcane/src/models/lfm3_graph.hpp",
    };
    std::string text, found_path;
    for (const char* p : candidates) {
        if (read_file(p, text)) {
            found_path = p;
            break;
        }
    }
    check(!found_path.empty(), "locate arcane/src/models/lfm3_graph.hpp from cwd (tried relative fallbacks)");
    if (found_path.empty()) return;

    // 1. #include "lfm3_attn_hd64.hpp" under an active #ifndef B70_XE_LPG.
    const std::vector<std::string> lines = split_lines(text);
    int include_count = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string t = trim(lines[i]);
        if (t.rfind("#include", 0) == 0 && t.find("\"lfm3_attn_hd64.hpp\"") != std::string::npos) {
            ++include_count;
            bool guarded = false;
            int depth = 0;
            for (size_t j = i; j-- > 0;) {
                const std::string lt = trim(lines[j]);
                const std::string nw = strip_ws(lt);
                if (nw.rfind("#endif", 0) == 0) {
                    ++depth;
                } else if (nw.rfind("#ifndef", 0) == 0 || nw.rfind("#ifdef", 0) == 0 || nw.rfind("#if", 0) == 0) {
                    if (depth == 0) {
                        guarded = (nw.rfind("#ifndefB70_XE_LPG", 0) == 0) ||
                                  (nw.find("B70_XE_LPG") != std::string::npos && nw.rfind("#if!defined", 0) == 0);
                        break;
                    }
                    --depth;
                }
            }
            check(guarded, "#include \"lfm3_attn_hd64.hpp\" enclosed by #ifndef B70_XE_LPG in " + found_path);
        }
    }
    check(include_count >= 1, "lfm3_graph.hpp contains #include \"lfm3_attn_hd64.hpp\"");

    const std::string code = strip_line_comments(text);

    const std::string norm = strip_ws(code);
    const auto has = [](const std::string& body, const char* what) { return body.find(what) != std::string::npos; };

    // 2a. The predicate that run_layers() and hc_key() share.
    {
        const std::string body = norm_body(norm, "boolattn_hd64_fast_allowed(boolouter_verify)constnoexcept{");
        check(!body.empty(), "lfm3_graph.hpp defines attn_hd64_fast_allowed(bool outer_verify) const noexcept");
        for (const char* term : {"cfg.head_dim==lfm3::attn_hd64::kHd", "attn_hd64_env_.enabled",
                                 "quality_mode_!=QualityMode::Lossless", "!outer_verify", "lookup_draft_k_==0"})
            check(has(body, term), std::string("attn_hd64_fast_allowed() tests ") + term);
        check(has(body, "#ifndefB70_XE_LPG") && has(body, "returnfalse;"), "attn_hd64_fast_allowed() is false with B70_XE_LPG");
    }

    // 2b. hc_key(): bit (1u << 26) from the predicate, and the quality mode of dense graphs with head_dim 64.
    {
        const std::string body = norm_body(norm, "HostCacheKeyhc_key()constnoexcept{");
        check(!body.empty(), "found the body of hc_key()");
        check(has(body, "if(attn_hd64_fast_allowed(verify_mode_on()))planar|=1u<<26;"),
              "hc_key() sets bit (1u << 26) from attn_hd64_fast_allowed(verify_mode_on())");
        check(has(body, "if(cfg.head_dim==lfm3::attn_hd64::kHd)key.quality_mode=int(quality_mode_);"),
              "hc_key() has the quality mode of every graph with head_dim 64");
        check(has(body, "if(leading_dense<cfg.n_layers)key.quality_mode=int(quality_mode_);"),
              "hc_key() still has the quality mode of MoE graphs");
    }

    // 2c. forward_rows() reads the verify mode of its caller before its own scope changes it, and passes it on.
    {
        const std::string body = norm_body(norm, "voidforward_rows(constint32_t*tokens,intM,intlogits_rows,boolverifying){");
        check(!body.empty(), "found the body of forward_rows()");
        const size_t capture = body.find("constboolouter_verify=verify_mode_on();");
        const size_t scope = body.find("VerifyScopescope(");
        const size_t layers = body.find("run_layers(");
        check(capture != std::string::npos && scope != std::string::npos && capture < scope,
              "forward_rows() captures outer_verify before VerifyScope");
        check(layers != std::string::npos && scope < layers &&
                  has(body, "run_layers(tokens,M,inline_tokens,int(verifying)|int(outer_verify)<<1);"),
              "forward_rows() passes verifying and outer_verify to run_layers()");
    }

    // 3. d_bcx sizing >= MAX_PREFILL_CHUNK * 3 * n_embd.
    {
        const size_t mpc_pos = code.find("MAX_PREFILL_CHUNK =");
        size_t mpc_val = 0;
        if (mpc_pos != std::string::npos) {
            const char* s = code.c_str() + mpc_pos + std::strlen("MAX_PREFILL_CHUNK =");
            while (*s == ' ' || *s == '\t') ++s;
            mpc_val = static_cast<size_t>(std::strtoull(s, nullptr, 10));
        }
        if (mpc_val == 0) {
            // Fallback: any digits after MAX_PREFILL_CHUNK =
            size_t eq = code.find("MAX_PREFILL_CHUNK");
            while (eq != std::string::npos) {
                size_t p = code.find('=', eq);
                if (p != std::string::npos && p - eq < 32) {
                    size_t d = p + 1;
                    while (d < code.size() && (code[d] == ' ' || code[d] == '\t' || code[d] == '\n')) ++d;
                    if (d < code.size() && std::isdigit(static_cast<unsigned char>(code[d]))) {
                        mpc_val = static_cast<size_t>(std::strtoull(code.c_str() + d, nullptr, 10));
                        break;
                    }
                }
                eq = code.find("MAX_PREFILL_CHUNK", eq + 1);
            }
        }
        check(mpc_val >= 256u, "MAX_PREFILL_CHUNK literal >= 256 parsed from source (got " + std::to_string(mpc_val) + ")");

        // Split into statements at ';' and inspect assignments to d_bcx.
        size_t pos = 0;
        int matching_alloc_stmts = 0;
        int total_assign_stmts = 0;
        while (pos < code.size()) {
            const size_t semi = code.find(';', pos);
            const std::string stmt = code.substr(pos, (semi == std::string::npos ? code.size() : semi) - pos);
            pos = (semi == std::string::npos ? code.size() : semi + 1);
            if (stmt.find("d_bcx") == std::string::npos) continue;
            std::string r = strip_ws(stmt);
            // Remove cfg. qualifier so cfg.n_embd and n_embd normalize identically.
            size_t cp = 0;
            while ((cp = r.find("cfg.", cp)) != std::string::npos) r.erase(cp, 4);
            const size_t assign = r.find("d_bcx=");
            if (assign == std::string::npos) continue;
            // Ignore pointer declarations like `float* d_bcx = ...`.
            if (assign > 0 && r[assign - 1] == '*') continue;
            ++total_assign_stmts;
            const std::string rhs = r.substr(assign + 5);
            const bool has_chunk = rhs.find("MAX_PREFILL_CHUNK") != std::string::npos;
            const bool has_3n = rhs.find("3*n_embd") != std::string::npos || rhs.find("n_embd*3") != std::string::npos;
            if (has_chunk && has_3n) ++matching_alloc_stmts;
        }
        check(total_assign_stmts >= 1, "found d_bcx assignment statement(s) in lfm3_graph.hpp");
        check(matching_alloc_stmts >= 1,
              "d_bcx allocation sizes >= MAX_PREFILL_CHUNK * 3 * n_embd (matched " +
                  std::to_string(matching_alloc_stmts) + " of " + std::to_string(total_assign_stmts) + ")");
    }

    // 4. Every try_launch_attn_hd64 call passes attn_hd64_fast, which run_layers() takes from the shared predicate.
    {
        size_t search = 0;
        int call_sites = 0;
        int passing_sites = 0;
        while ((search = code.find("try_launch_attn_hd64", search)) != std::string::npos) {
            // Skip occurrences inside preprocessor include lines (none here, code is lfm3_graph.hpp).
            size_t p = search + std::strlen("try_launch_attn_hd64");
            // Skip whitespace and optional <...> template argument list.
            while (p < code.size() && std::isspace(static_cast<unsigned char>(code[p]))) ++p;
            if (p < code.size() && code[p] == '<') {
                int ang = 0;
                for (; p < code.size(); ++p) {
                    if (code[p] == '<') ++ang;
                    else if (code[p] == '>') {
                        --ang;
                        if (ang == 0) { ++p; break; }
                    }
                }
            }
            while (p < code.size() && std::isspace(static_cast<unsigned char>(code[p]))) ++p;
            if (p >= code.size() || code[p] != '(') {
                search = p;
                continue;
            }
            // Extract balanced parentheses call text.
            int depth = 0;
            size_t end = p;
            for (; end < code.size(); ++end) {
                if (code[end] == '(') ++depth;
                else if (code[end] == ')') {
                    --depth;
                    if (depth == 0) { ++end; break; }
                }
            }
            const std::string call_norm = strip_ws(code.substr(search, end - search));
            ++call_sites;
            if (call_norm.find(",attn_hd64_fast,") != std::string::npos) {
                ++passing_sites;
            } else {
                std::cerr << "FAIL detail: try_launch_attn_hd64 call text = " << call_norm << "\n";
            }
            search = end;
        }
        const std::string body = norm_body(norm, "voidrun_layers(constint32_t*tokens,intM,boolinline_tokens,intverify_flags){");
        check(!body.empty(), "found the body of run_layers()");
        check(has(body, "constboolverifying=(verify_flags&1)!=0;") && has(body, "constboolouter_verify=(verify_flags&2)!=0;"),
              "run_layers() unpacks verifying and outer_verify");
        check(has(body, "constboolattn_hd64_fast=attn_hd64_fast_allowed(outer_verify)&&!verifying;"),
              "attn_hd64_fast = attn_hd64_fast_allowed(outer_verify) && !verifying");
        check(call_sites >= 1, "found >=1 try_launch_attn_hd64 call site(s) in lfm3_graph.hpp (got " +
                                   std::to_string(call_sites) + ")");
        check(call_sites >= 1 && passing_sites == call_sites,
              "all try_launch_attn_hd64 calls pass attn_hd64_fast (" +
                  std::to_string(passing_sites) + "/" + std::to_string(call_sites) + ")");
    }
}

}  // namespace

int main() {
    test_parse_hd64_env();
    test_choose_hd64_splits();
    test_split_policy();
    test_select_hd64_route();
    test_source_contract();

    if (g_failures != 0) {
        std::cerr << "FAIL: " << (g_checks - g_failures) << "/" << g_checks
                  << " checks passed (" << g_failures << " failures)\n";
        return 1;
    }
    std::cout << "PASS: " << (g_checks - g_failures) << "/" << g_checks << "\n";
    return 0;
}
