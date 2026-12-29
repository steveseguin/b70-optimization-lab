// Host-only checks for muse_glimmer_multislot.hpp (no SYCL, no GPU).
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/src/models arcane/tests/test_muse_multislot_cpu.cpp -o /tmp/test_muse_multislot_cpu
#include "muse_glimmer_multislot.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
#error "This host test is meant to be built with -DB70_SHARED_HOST_ONLY"
#endif

namespace {

using b70::muse::SlotKvLayout;
using b70::muse::WideSlotTable;
using b70::muse::build_wide_slot_table;
using b70::muse::kMaxWideSlots;
using b70::muse::kWideScratchFloats;
using b70::muse::kWideStripes;
using b70::muse::validate_wide_batch;
using b70::muse::wide_serial_splits;

unsigned long long g_checks = 0, g_fails = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_fails;                                                                \
            if (g_fails <= 50) std::printf("FAIL line %d: %s\n", __LINE__, #cond);     \
        }                                                                             \
    } while (0)

template <class F>
bool throws_overflow(F&& fn) {
    try {
        fn();
    } catch (const std::overflow_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

int serial_splits_formula(int row_len, int n_heads) {
    const int groups = (n_heads + 7) / 8;
    int s = std::min(32, std::max(1, (128 + groups - 1) / groups));
    s = std::min(s, std::max(1, row_len / 64));
    return std::max(1, std::min(s, int(kWideScratchFloats / (size_t(n_heads) * 130))));
}

// build_wide_slot_table()'s per_row_cap: whole-step scratch budget divided evenly across B rows.
int per_row_cap_formula(int B, int n_heads) {
    return std::max(1, int((kWideScratchFloats / (size_t(n_heads) * b70::muse::kWideRowSplitFloats)) / size_t(B)));
}

// Affine bijections (a*b + c) mod 16 with odd a are permutations of 0..15.
void make_perm(int out[16], int mult, int add) {
    for (int b = 0; b < 16; ++b) out[b] = (b * mult + add) & 15;
}

void test_layout() {
    static_assert(std::is_standard_layout_v<SlotKvLayout> && std::is_trivially_copyable_v<SlotKvLayout>);

    const int ctxs[] = {1, 2, 3, 4, 5, 1001, 4096, 4097, 8192, 16384, 131072};
    for (int ctx : ctxs) {
        for (int slots : {1, 2, 5, 8, 15, 16}) {
            for (int kv_dim : {256, 512, 1024}) {
                for (bool q8 : {false, true}) {
                    const SlotKvLayout L{slots, ctx, kv_dim, q8};
                    CHECK(L.valid());
                    const size_t pad4 = (size_t(ctx) + 3) / 4 * 4;
                    CHECK(L.kv_rows_pad4() == pad4);
                    CHECK(L.kv_rows_pad4() % 4 == 0);
                    CHECK(L.slot_kv_elems() == pad4 * size_t(kv_dim));
                    CHECK(L.slot_sc_elems() == (q8 ? pad4 * size_t(kv_dim) / 32 : 0));
                    CHECK(L.slot_sc_bytes() == L.slot_sc_elems() * 2);
                    if (q8 && kv_dim >= 256) CHECK(L.slot_sc_bytes() % 64 == 0);
                    const size_t elem_b = q8 ? 1 : 2;
                    CHECK(L.slot_side_bytes() == pad4 * size_t(kv_dim) * elem_b + L.slot_sc_bytes());
                    CHECK(L.total_kv_elems() == size_t(slots) * L.slot_kv_elems());
                    CHECK(L.total_sc_elems() == size_t(slots) * L.slot_sc_elems());
                    CHECK(L.total_bytes() == 2 * size_t(slots) * L.slot_side_bytes());
                    CHECK(SlotKvLayout::total_bytes(slots, ctx, kv_dim, q8) == L.total_bytes());
                }
            }
        }
    }

    // Q8 scale alignment edge: kv_dim=384 gives 12 half scales per row = 24 B; 4 padded rows = 96 B (not 64 B).
    const SlotKvLayout mis{2, 1, 384, true};
    CHECK(!mis.valid());
    CHECK(mis.kv_rows_pad4() == 4 && mis.slot_sc_bytes() == 96 && mis.slot_sc_bytes() % 64 != 0);
    CHECK(throws_overflow([&] { (void)mis.total_bytes(); }));
    const SlotKvLayout f16_384{2, 1, 384, false};
    CHECK(!f16_384.q8 && f16_384.valid());

    const int imax = std::numeric_limits<int>::max();
    const SlotKvLayout bads[] = {
        {0, 8, 256, false},      {-1, 8, 256, false},       {17, 8, 256, false},
        {17, 8192, 256, false},  {32, 8192, 512, true},     {16, 0, 256, false},
        {16, -1, 256, false},    {16, 8, 0, false},         {16, 8, -256, false},
        {16, 8, 31, false},      {16, 8, 33, false},        {16, imax, 256, false},
        {16, imax - 1, 256, false}, {imax, 8, 256, false},  {16, 8, imax - 1, false},
    };
    for (const auto& b : bads) {
        CHECK(!b.valid());
        CHECK(throws_overflow([&] { (void)b.total_bytes(); }));
        CHECK(throws_overflow([&] { (void)SlotKvLayout::total_bytes(b.slots, b.kv_rows, b.kv_dim, b.q8); }));
    }
    // kv_rows = INT_MAX - 3 = 2^31 - 4 is already divisible by 4 and is the largest accepted int.
    const SlotKvLayout edge{16, imax - 3, 32, false};
    CHECK(edge.kv_rows_pad4() == size_t(imax - 3));
    CHECK(edge.valid());
}

void test_validate() {
    int slot_pos[16] = {5, 127, 99, 127, 50, 129, 3, 10, 64, 200, 300, 400, 500, 600, 700, 800};
    int tokens[16], base_sid[16], base_pos[16];
    for (int i = 0; i < 16; ++i) {
        tokens[i] = 11 + i;
        base_sid[i] = (i * 5 + 3) & 15;   // odd multiplier 5 -> permutation of 0..15
        const int s = base_sid[i];
        base_pos[i] = (i % 3 == 0) ? 0 : (i % 3 == 1 ? slot_pos[s] : slot_pos[s] / 2);
    }
    {
        bool seen[16] = {};
        for (int i = 0; i < 16; ++i) {
            CHECK(base_sid[i] >= 0 && base_sid[i] < 16 && !seen[base_sid[i]]);
            seen[base_sid[i]] = true;
            CHECK(base_pos[i] >= 0 && base_pos[i] <= slot_pos[base_sid[i]]);
        }
    }

    auto ok = [&](int slots, int ctx, int B, const int* sid, const int* p) -> bool {
        const char* err = nullptr;
        return validate_wide_batch(slots, ctx, slot_pos, tokens, sid, p, B, &err) && err == nullptr;
    };

    // Every B from 1..16 is valid at slots=16, and slots=1..16 are each accepted at full occupancy.
    for (int B = 1; B <= 16; ++B) CHECK(ok(16, 2000, B, base_sid, base_pos));
    for (int slots = 1; slots <= 16; ++slots) {
        int ident[16] = {}, zero_p[16] = {};
        for (int i = 0; i < 16; ++i) ident[i] = i;
        CHECK(ok(slots, 2000, slots, ident, zero_p));
        if (slots < 16) CHECK(!ok(slots, 2000, slots + 1, ident, zero_p));
    }
    CHECK(!validate_wide_batch(1, 1, slot_pos, tokens, base_sid, base_pos, 1, nullptr));
    const int sid0[16] = {}, p0[16] = {};
    CHECK(ok(1, 1, 1, sid0, p0));

    const int* sp = slot_pos;
    CHECK(!validate_wide_batch(0, 2000, sp, tokens, base_sid, base_pos, 1, nullptr));
    CHECK(!validate_wide_batch(17, 2000, sp, tokens, base_sid, base_pos, 1, nullptr));
    CHECK(!validate_wide_batch(17, 2000, sp, tokens, base_sid, base_pos, 17, nullptr));
    CHECK(!validate_wide_batch(-1, 2000, sp, tokens, base_sid, base_pos, 1, nullptr));
    CHECK(!validate_wide_batch(16, 2000, sp, tokens, base_sid, base_pos, 17, nullptr));
    CHECK(!validate_wide_batch(16, 2000, sp, tokens, base_sid, base_pos, 0, nullptr));
    CHECK(!validate_wide_batch(16, 2000, sp, tokens, base_sid, base_pos, -1, nullptr));
    CHECK(!validate_wide_batch(4, 2000, sp, tokens, base_sid, base_pos, 5, nullptr));
    CHECK(!validate_wide_batch(16, 0, sp, tokens, base_sid, base_pos, 4, nullptr));
    CHECK(!validate_wide_batch(16, -5, sp, tokens, base_sid, base_pos, 4, nullptr));

    // Null buffers rejected independently (with err set on failure when provided, and safe with err=nullptr).
    const char* err = nullptr;
    CHECK(!validate_wide_batch(16, 2000, nullptr, tokens, base_sid, base_pos, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(16, 2000, sp, nullptr, base_sid, base_pos, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(16, 2000, sp, tokens, nullptr, base_pos, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(16, 2000, sp, tokens, base_sid, nullptr, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(16, 2000, nullptr, nullptr, nullptr, nullptr, 4, nullptr));

    int sid[16], pos[16];
    const auto load = [&] { std::memcpy(sid, base_sid, sizeof sid); std::memcpy(pos, base_pos, sizeof pos); };

    load(); sid[0] = -1;
    CHECK(!ok(16, 2000, 4, sid, pos));
    load(); sid[2] = 16;   // slot=16 out of range when slots=16
    CHECK(!ok(16, 2000, 4, sid, pos));
    load(); sid[15] = 16;
    CHECK(!ok(16, 2000, 16, sid, pos));
    load(); sid[2] = 15;   // highest valid slot index 15
    CHECK(ok(16, 2000, 4, sid, pos));
    load(); sid[2] = 8;    // slot == slots when slots=8
    CHECK(!ok(8, 2000, 4, sid, pos));

    // Duplicate slots in 0..15 rejected at any positions, including non-adjacent and highest lanes.
    int ident[16], zp[16] = {};
    for (int i = 0; i < 16; ++i) ident[i] = i;
    for (int i = 0; i < 16; ++i) {
        for (int j = i + 1; j < 16; ++j) {
            int d[16];
            std::memcpy(d, ident, sizeof d);
            d[j] = i;
            CHECK(!ok(16, 2000, 16, d, zp));
        }
    }
    load(); sid[0] = 0; sid[1] = 0;   // adjacent duplicate
    CHECK(!ok(16, 2000, 2, sid, zp));
    load(); sid[4] = sid[0];          // duplicate only outside [0, B) -> allowed
    CHECK(ok(16, 2000, 4, sid, pos));
    load(); sid[15] = sid[14] = sid[0]; // duplicates in unused tail -> allowed for B=4
    CHECK(ok(16, 2000, 4, sid, pos));

    slot_pos[3] = 1999;
    load(); pos[0] = 1999;            // pos == ctx - 1 (and == slot_pos[3])
    CHECK(ok(16, 2000, 4, sid, pos));
    load(); pos[0] = 2000;            // pos == ctx
    CHECK(!ok(16, 2000, 4, sid, pos));
    load(); pos[0] = 2001;            // pos > ctx
    CHECK(!ok(16, 2000, 4, sid, pos));
    load(); pos[0] = -1;
    CHECK(!ok(16, 2000, 4, sid, pos));
    slot_pos[3] = 127;

    load(); pos[1] = slot_pos[base_sid[1]] + 1;   // pos > slot_pos and pos != 0
    CHECK(!ok(16, 2000, 4, sid, pos));
    load(); pos[1] = slot_pos[base_sid[1]];       // pos == slot_pos
    CHECK(ok(16, 2000, 4, sid, pos));
    load(); pos[1] = 1;                          // rewrite earlier non-zero position
    CHECK(ok(16, 2000, 4, sid, pos));
}

void check_table_good(const WideSlotTable& t, int B, int n_heads, int swa_window, size_t stride,
                      const int* sid, const int* p, const int* kp, bool splitk) {
    const int per_row_cap = per_row_cap_formula(B, n_heads);
    CHECK(t.rows == B && t.swa_window == swa_window && t.kv_stride_rows == stride);
    CHECK(t.scratch_floats(n_heads) <= kWideScratchFloats);
    CHECK(t.total_splits <= uint32_t(kWideScratchFloats / (size_t(n_heads) * b70::muse::kWideRowSplitFloats)));

    uint32_t sum = 0;
    uint32_t expected_striped = 0;
    for (int b = 0; b < B; ++b) {
        CHECK(t.slot[b] == sid[b]);
        CHECK(t.pos[b] == p[b]);
        CHECK(t.kv_pos[b] == kp[b]);
        CHECK(t.base_row(b) == size_t(sid[b]) * stride);

        const int end = kp[b] + 1;
        const int len = swa_window > 0 ? std::min(end, swa_window) : end;
        const int serial = splitk ? wide_serial_splits(len, n_heads) : 0;
        const bool striped = serial == 0;
        if (striped) expected_striped |= 1u << b;

        const uint32_t want_splits = uint32_t(striped ? std::min(kWideStripes, len)
                                                     : std::min(serial, per_row_cap));
        CHECK(want_splits >= 1);
        CHECK(t.row_splits[b] == want_splits);
        CHECK(t.row_split_off[b] == sum);
        sum += want_splits;
    }
    CHECK(t.total_splits == sum);
    CHECK(t.striped == expected_striped);
    for (int b = B; b < kMaxWideSlots; ++b) {
        CHECK(t.row_split_off[b] == sum);
        CHECK(t.row_splits[b] == 0);
        CHECK(t.slot[b] == 0 && t.pos[b] == 0 && t.kv_pos[b] == 0);
    }

    // pick() and base_row() exact on all 16 lanes, including the unused tail.
    for (int i = 0; i < kMaxWideSlots; ++i) {
        CHECK(WideSlotTable::pick(t.slot, i) == t.slot[i]);
        CHECK(WideSlotTable::pick(t.pos, i) == t.pos[i]);
        CHECK(WideSlotTable::pick(t.kv_pos, i) == t.kv_pos[i]);
        CHECK(WideSlotTable::pick(t.row_splits, i) == t.row_splits[i]);
        CHECK(WideSlotTable::pick(t.row_split_off, i) == t.row_split_off[i]);
        CHECK(t.base_row(i) == size_t(t.slot[i]) * stride);
    }

    // row_of_split covers every split of every row exactly once, monotonically.
    std::vector<uint32_t> hits(size_t(B), 0);
    int prev = 0;
    for (uint32_t s = 0; s < t.total_splits; ++s) {
        const int m = t.row_of_split(s);
        CHECK(m >= 0 && m < B);
        if (m >= 0 && m < B) ++hits[size_t(m)];
        CHECK(m >= prev);
        prev = m;
    }
    for (int b = 0; b < B; ++b) CHECK(hits[size_t(b)] == t.row_splits[b]);
    // Every split boundary maps to the row starting there, and off-1 to the row ending there.
    for (int b = 1; b < B; ++b) {
        const uint32_t off = t.row_split_off[b];
        CHECK(off > t.row_split_off[b - 1]);
        CHECK(t.row_of_split(off) == b);
        CHECK(t.row_of_split(off - 1) == b - 1);
    }
    if (B > 0 && t.total_splits > 0) CHECK(t.row_of_split(t.total_splits - 1) == B - 1);
}

void test_pick_all_lanes() {
    constexpr int kConstArr[16] = {91, 82, 73, 64, 55, 46, 37, 28, 19, 110, 121, 132, 143, 154, 165, 176};
    static_assert(WideSlotTable::pick(kConstArr, 0) == 91);
    static_assert(WideSlotTable::pick(kConstArr, 8) == 19);
    static_assert(WideSlotTable::pick(kConstArr, 15) == 176);

    int arr[16];
    uint32_t uarr[16];
    for (int i = 0; i < 16; ++i) {
        arr[i] = 1000 + i * 37;
        uarr[i] = 0xA5000000u + uint32_t(i) * 101u;
    }
    for (int i = 0; i < 16; ++i) {
        CHECK(WideSlotTable::pick(arr, i) == 1000 + i * 37);
        CHECK(WideSlotTable::pick(uarr, i) == 0xA5000000u + uint32_t(i) * 101u);
    }
}

void test_wide_table() {
    CHECK(kMaxWideSlots == 16);
    CHECK(sizeof(WideSlotTable) == 344);
    static_assert(std::is_trivially_copyable_v<WideSlotTable> && std::is_standard_layout_v<WideSlotTable>);

    test_pick_all_lanes();

    // wide_serial_splits agrees with the independent host formula across lengths and head counts.
    for (int len : {0, 1, 64, 127, 128, 129, 512, 1024, 2047, 2048, 4096, 8192, 131072}) {
        for (int nh : {1, 8, 16, 24, 32, 48, 64, 128, 1024}) {
            CHECK(wide_serial_splits(len, nh) == (len < b70::muse::kWideShortKeys ? 0 : serial_splits_formula(len, nh)));
        }
    }

    const int lengths[] = {0, 1, 2, 63, 64, 126, 127, 128, 129, 1001, 2047, 2048, 4095, 4096, 4097, 8192, 16384, 131072};
    const int Bs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const int head_counts[] = {8, 16, 32, 64};
    const int swas[] = {0, 512, 2048};
    // 16 distinct permutations of 0..15.
    int perms[16][16];
    {
        const int mults[8] = {1, 3, 5, 7, 9, 11, 13, 15};
        for (int k = 0; k < 8; ++k) {
            make_perm(perms[k], mults[k], 0);
            make_perm(perms[8 + k], mults[k], 7);
        }
        for (int k = 0; k < 16; ++k) {
            bool seen[16] = {};
            for (int b = 0; b < 16; ++b) {
                const int s = perms[k][b];
                CHECK(s >= 0 && s < 16 && !seen[s]);
                seen[s] = true;
            }
        }
    }

    size_t stride = 132000;
    int pi = 0;
    for (int B : Bs) {
        for (int nh : head_counts) {
            for (int swa : swas) {
                for (int splitk_i = 0; splitk_i < 2; ++splitk_i) {
                    const bool splitk = splitk_i != 0;
                    const int* perm = perms[pi++ % 16];
                    // Sweep 1: all rows at the same length, across every listed length.
                    for (int L : lengths) {
                        int sid[16] = {}, p[16] = {}, kp[16] = {};
                        for (int b = 0; b < 16; ++b) { sid[b] = perm[b]; p[b] = L; kp[b] = L; }
                        WideSlotTable t;
                        std::memset(&t, 0x3C, sizeof t);
                        const WideSlotTable before = t;
                        const char* err = reinterpret_cast<const char*>(uintptr_t(1));
                        const bool ok = build_wide_slot_table(t, sid, p, kp, B, nh, swa, stride, splitk, &err);
                        const int len = swa > 0 ? std::min(L + 1, swa) : (L + 1);
                        const int serial = splitk ? wide_serial_splits(len, nh) : 0;
                        const int row_sp = serial == 0 ? std::min(kWideStripes, len)
                                                      : std::min(serial, per_row_cap_formula(B, nh));
                        const size_t est_floats = size_t(B * row_sp) * size_t(nh) * b70::muse::kWideRowSplitFloats;
                        if (est_floats > kWideScratchFloats) {
                            // Uniform rows never fit the split scratch: must fail closed without touching the table.
                            CHECK(!ok && err != nullptr && std::memcmp(&t, &before, sizeof t) == 0);
                        } else {
                            CHECK(ok && err == nullptr);
                            if (ok) check_table_good(t, B, nh, swa, stride, sid, p, kp, splitk);
                        }
                    }
                    // Sweep 2: mixed short and long (>= 4096) rows in one launch.
                    {
                        int sid[16] = {}, p[16] = {}, kp[16] = {};
                        for (int b = 0; b < 16; ++b) {
                            sid[b] = perm[b];
                            const int L = lengths[(b * 5 + pi) % int(std::size(lengths))];
                            p[b] = L; kp[b] = (b % 2 == 0) ? L : std::min(L, 4094);  // vary physical vs logical too
                        }
                        WideSlotTable t{}; const char* err = nullptr;
                        const bool ok = build_wide_slot_table(t, sid, p, kp, B, nh, swa, stride, splitk, &err);
                        CHECK(ok && err == nullptr);
                        if (ok) check_table_good(t, B, nh, swa, stride, sid, p, kp, splitk);
                    }
                }
            }
        }
    }
}

// Explicit B=1..16 long-context (>=4096), mixed striped + split-K, and 32-head full 32-split parity tests.
void test_long_context_caps_and_mixed() {
    constexpr int NH = 32;
    const int per_row_cap_16 = per_row_cap_formula(16, NH);
    CHECK(per_row_cap_16 == 32);
    CHECK(int(kWideScratchFloats / (NH * b70::muse::kWideRowSplitFloats)) == 512);
    for (int B = 1; B <= 16; ++B) CHECK(per_row_cap_formula(B, NH) >= 32);

    // 1. Pure long rows at ctx >= 4096 (lengths >= 2048 yield wide_serial_splits == 32 at 32 heads).
    for (int ctx : {4096, 8192, 16384}) {
        const size_t stride = size_t(ctx);
        for (int B = 1; B <= 16; ++B) {
            int sid[16] = {}, p[16] = {}, kp[16] = {};
            make_perm(sid, 5, 3);
            for (int b = 0; b < 16; ++b) {
                p[b] = 2048 + ((b * 977) % (ctx - 2048));
                kp[b] = p[b];   // key count = kp[b] + 1 >= 2049 -> 32 uncapped serial splits
            }
            WideSlotTable t{}; const char* err = nullptr;
            CHECK(build_wide_slot_table(t, sid, p, kp, B, NH, 0, stride, true, &err) && err == nullptr);
            for (int b = 0; b < B; ++b) {
                CHECK(t.row_splits[b] == 32u);
                CHECK((t.striped & (1u << b)) == 0u);
            }
            const uint32_t want_total = uint32_t(B * 32);
            CHECK(t.total_splits == want_total);
            if (B == 15) CHECK(t.total_splits == 480u);
            if (B == 16) CHECK(t.total_splits == 512u);
            CHECK(t.scratch_floats(NH) <= kWideScratchFloats);
            check_table_good(t, B, NH, 0, stride, sid, p, kp, true);
        }
    }

    // 2. Mixed striped (short keys < 128, or short SWA window < 128) + split-K rows at long positions/contexts.
    for (int swa : {0, 64, 96, 512}) {
        for (int B = 1; B <= 16; ++B) {
            int sid[16] = {}, p[16] = {}, kp[16] = {};
            make_perm(sid, 7, 11);
            for (int b = 0; b < 16; ++b) {
                const int kind = (b * 3 + B) % 5;
                if (kind == 0) {          // short row -> striped (16 or fewer stripes): len <= 120 < 128 even at swa=0
                    p[b] = b % 3; kp[b] = (b * 7) % 120;
                } else if (kind == 1) {   // long row >= 4096 -> split-K
                    p[b] = 8190; kp[b] = 8190;
                } else if (kind == 2) {   // 2048-key boundary
                    p[b] = 4095; kp[b] = 2047;
                } else {                  // medium 129..1024
                    p[b] = 5000 + b * 13; kp[b] = 512 + b * 17;
                }
            }
            const size_t stride = 16384;
            WideSlotTable t{}; const char* err = nullptr;
            const bool ok = build_wide_slot_table(t, sid, p, kp, B, NH, swa, stride, true, &err);
            CHECK(ok && err == nullptr);
            if (ok) check_table_good(t, B, NH, swa, stride, sid, p, kp, true);
        }
    }

    // 3. Mixed with splitk=false: every row is striped (min(kWideStripes, len) <= 16), even at B=16.
    {
        int sid[16], p[16] = {}, kp[16] = {};
        make_perm(sid, 11, 5);
        for (int b = 0; b < 16; ++b) kp[b] = (b % 2 == 0) ? 4096 + b : (b * 9);
        WideSlotTable t{}; const char* err = nullptr;
        CHECK(build_wide_slot_table(t, sid, p, kp, 16, NH, 0, 8192, false, &err) && err == nullptr);
        CHECK(t.total_splits <= 16u * uint32_t(kWideStripes));
        check_table_good(t, 16, NH, 0, 8192, sid, p, kp, false);
    }

    // 4. Higher head counts at B=16 also respect per-row scratch cap and stay inside kWideScratchFloats.
    for (int nh : {16, 32, 64, 128, 256}) {
        int sid[16], p[16], kp[16];
        for (int b = 0; b < 16; ++b) { sid[b] = 15 - b; p[b] = kp[b] = 16383; }
        WideSlotTable t{}; const char* err = nullptr;
        const bool ok = build_wide_slot_table(t, sid, p, kp, 16, nh, 0, 32768, true, &err);
        CHECK(ok && err == nullptr);
        if (ok) check_table_good(t, 16, nh, 0, 32768, sid, p, kp, true);
    }
}

void test_rejections() {
    // Invalid inputs fail closed: table bytes are never touched and err is set when provided.
    WideSlotTable orig{};
    for (size_t i = 0; i < sizeof(WideSlotTable); ++i) reinterpret_cast<unsigned char*>(&orig)[i] = 0x5A;
    WideSlotTable t;
    int sid[16], p[16], kp[16];
    for (int i = 0; i < 16; ++i) { sid[i] = i; p[i] = kp[i] = 10 * (i + 1); }
    const size_t stride = 132000;

    auto fail = [&](int B, int nh, int swa, size_t st, const int* s, const int* pp, const int* k, const char* tag) {
        std::memcpy(&t, &orig, sizeof t);
        const char* err = nullptr;
        const bool ok = build_wide_slot_table(t, s, pp, k, B, nh, swa, st, true, &err);
        ++g_checks;
        if (ok || err == nullptr || std::memcmp(&t, &orig, sizeof t) != 0) {
            ++g_fails;
            std::printf("FAIL fail-closed [%s]: ok=%d err=%s unchanged=%d\n", tag, int(ok), err ? err : "(null)",
                        int(std::memcmp(&t, &orig, sizeof t) == 0));
        }
        const bool ok2 = build_wide_slot_table(t, s, pp, k, B, nh, swa, st, true, nullptr);
        ++g_checks;
        if (ok2 || std::memcmp(&t, &orig, sizeof t) != 0) {
            ++g_fails;
            std::printf("FAIL fail-closed (null err) [%s]\n", tag);
        }
    };

    fail(0, 32, 0, stride, sid, p, kp, "B=0");
    fail(-1, 32, 0, stride, sid, p, kp, "B=-1");
    fail(17, 32, 0, stride, sid, p, kp, "B=17");
    fail(32, 32, 0, stride, sid, p, kp, "B=32");
    fail(2, 0, 0, stride, sid, p, kp, "n_heads=0");
    fail(2, -1, 0, stride, sid, p, kp, "n_heads=-1");
    fail(2, 1025, 0, stride, sid, p, kp, "n_heads=1025");
    fail(2, 32, -1, stride, sid, p, kp, "swa_window<0");
    fail(2, 32, 0, 0, sid, p, kp, "kv_stride_rows=0");
    fail(2, 32, 0, size_t(std::numeric_limits<int>::max()) + 1, sid, p, kp, "kv_stride_rows>INT_MAX");
    fail(1, 32, 0, stride, nullptr, p, kp, "null slot_ids");
    fail(1, 32, 0, stride, sid, nullptr, kp, "null pos_arr");
    fail(1, 32, 0, stride, sid, p, nullptr, "null kv_pos");

    auto bad_slot = [&](const char* tag, int idx, int val) {
        int s2[16];
        std::memcpy(s2, sid, sizeof s2);
        s2[idx] = val;
        char name[64]; std::snprintf(name, sizeof name, "%s@%d=%d", tag, idx, val);
        fail(16, 32, 0, stride, s2, p, kp, name);
        if (idx < 4) fail(4, 32, 0, stride, s2, p, kp, name);
    };
    bad_slot("slot<0", 0, -1);
    bad_slot("slot==16", 0, 16);
    bad_slot("slot==16 last lane", 15, 16);
    bad_slot("slot>16", 3, 17);
    bad_slot("slot big", 9, 1000);
    // Bad slot IDs (out of range or duplicated) purely in the unread tail [B, 16) do not affect B=4.
    {
        int tail_bad[16];
        std::memcpy(tail_bad, sid, sizeof tail_bad);
        tail_bad[0] = 15;
        tail_bad[4] = 16; tail_bad[5] = 16; tail_bad[6] = 99; tail_bad[7] = tail_bad[0];
        WideSlotTable ok_t{}; const char* err = nullptr;
        CHECK(build_wide_slot_table(ok_t, tail_bad, p, kp, 4, 32, 0, stride, true, &err) && err == nullptr);
    }

    // Exhaustive duplicate rejection across all pairs of lanes in 0..15 at B=16.
    for (int i = 0; i < 16; ++i) {
        for (int j = i + 1; j < 16; ++j) {
            int s2[16];
            std::memcpy(s2, sid, sizeof s2);
            s2[j] = i;
            char name[64]; std::snprintf(name, sizeof name, "dup slot %d at rows %d,%d", i, i, j);
            fail(16, 32, 0, stride, s2, p, kp, name);
        }
    }
    // Duplicate slot 15 against slot 0 and slot 15 twice.
    {
        int s2[16];
        std::memcpy(s2, sid, sizeof s2);
        s2[0] = 15;   // now {15, 1, ..., 14, 15}: slot 15 twice (rows 0 and 15)
        fail(16, 32, 0, stride, s2, p, kp, "dup slot 15 endpoints");
        std::memcpy(s2, sid, sizeof s2);
        s2[15] = 14;  // {0, ..., 14, 14}: duplicate of slot 14 only in rows 14 and 15 (adjacent tail of B)
        fail(16, 32, 0, stride, s2, p, kp, "dup slot 14 adjacent tail");
        // The same duplicates outside [0, B) are NOT examined and are allowed.
        s2[15] = s2[1];
        WideSlotTable ok_t{}; const char* err = nullptr;
        CHECK(build_wide_slot_table(ok_t, s2, p, kp, 15, 32, 0, stride, true, &err) && err == nullptr);
    }

    // Position / slice bounds rejections.
    auto bad_pos = [&](bool is_kp, int idx, int val) {
        int p2[16], k2[16];
        std::memcpy(p2, p, sizeof p2); std::memcpy(k2, kp, sizeof k2);
        if (is_kp) k2[idx] = val; else p2[idx] = val;
        fail(16, 32, 0, stride, sid, p2, k2, is_kp ? "kv_pos bad" : "pos bad");
    };
    bad_pos(false, 0, -1);
    bad_pos(false, 15, -1);
    bad_pos(true, 1, -1);
    bad_pos(true, 2, int(stride));
    bad_pos(true, 0, std::numeric_limits<int>::max());

    // Scratch capacity overflow at large n_heads: 16 short rows (16 stripes each) at 1024 heads exceed 2M floats.
    {
        int sp16[16], lp_short[16], lp_long[16];
        for (int i = 0; i < 16; ++i) { sp16[i] = i; lp_short[i] = 10; lp_long[i] = 131072; }
        WideSlotTable t2{};
        std::memcpy(&t2, &orig, sizeof t2);
        const char* err = nullptr;
        CHECK(!build_wide_slot_table(t2, sp16, lp_short, lp_short, 16, 1024, 0, stride, true, &err) && err != nullptr);
        CHECK(std::memcmp(&t2, &orig, sizeof t2) == 0);
        // B=8 long rows at 1024 heads: wide_serial_splits caps to 15, per_row_cap=1 -> 8 splits, fits.
        CHECK(build_wide_slot_table(t2, sp16, lp_long, lp_long, 8, 1024, 0, stride, true, &err) && err == nullptr);
        CHECK(t2.scratch_floats(1024) <= kWideScratchFloats);
        // 64 heads at B=16 long rows: per_row_cap=16 -> 16*16=256 splits <= scratch cap 256.
        CHECK(build_wide_slot_table(t2, sp16, lp_long, lp_long, 16, 64, 0, stride, true, &err) && err == nullptr);
        CHECK(t2.scratch_floats(64) <= kWideScratchFloats && t2.total_splits <= 256u);
    }
}

} // namespace

int main() {
    test_layout();
    test_validate();
    test_wide_table();
    test_long_context_caps_and_mixed();
    test_rejections();
    std::printf("checks=%llu fails=%llu\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
