// Host-only checks for muse_glimmer_multislot.hpp (no SYCL, no GPU).
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include ... -Iarcane/src/models arcane/tests/test_muse_multislot_cpu.cpp -o /tmp/test_muse_multislot_cpu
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

void test_layout() {
    static_assert(std::is_standard_layout_v<SlotKvLayout> && std::is_trivially_copyable_v<SlotKvLayout>);

    const int ctxs[] = {1, 2, 3, 4, 5, 1001, 4096, 4097, 8192, 131072};
    for (int ctx : ctxs) {
        for (int slots : {1, 2, 5, 8}) {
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
        {0, 8, 256, false},      {-1, 8, 256, false},       {9, 8, 256, false},
        {8, 0, 256, false},      {8, -1, 256, false},       {8, 8, 0, false},
        {8, 8, -256, false},     {8, 8, 31, false},         {8, 8, 33, false},
        {8, imax, 256, false},   {8, imax - 1, 256, false},
        {imax, 8, 256, false},   {8, 8, imax - 1, false},
    };
    for (const auto& b : bads) {
        CHECK(!b.valid());
        CHECK(throws_overflow([&] { (void)b.total_bytes(); }));
        CHECK(throws_overflow([&] { (void)SlotKvLayout::total_bytes(b.slots, b.kv_rows, b.kv_dim, b.q8); }));
    }
    // kv_rows = INT_MAX - 3 = 2^31 - 4 is already divisible by 4 and is the largest accepted int.
    const SlotKvLayout edge{8, imax - 3, 32, false};
    CHECK(edge.kv_rows_pad4() == size_t(imax - 3));
    CHECK(edge.valid());
}

void test_validate() {
    int slot_pos[8] = {5, 127, 99, 127, 50, 129, 3, 10};
    const int tokens[8] = {11, 12, 13, 14, 15, 16, 17, 18};
    const int base_sid[8] = {3, 0, 7, 1, 5, 2, 6, 4};
    const int base_pos[8] = {0, 5, 0, 127, 129, 0, 0, 25};

    auto ok = [&](int slots, int ctx, int B, const int* sid, const int* p) -> bool {
        const char* err = nullptr;
        return validate_wide_batch(slots, ctx, slot_pos, tokens, sid, p, B, &err) && err == nullptr;
    };

    // Row 0: slot 3 at pos 0 (reuse of slot_pos[3]=127). Row 1: slot 0 at pos 5 (== slot_pos[0]=5).
    CHECK(ok(8, 200, 4, base_sid, base_pos));
    CHECK(ok(8, 200, 8, base_sid, base_pos));
    CHECK(!validate_wide_batch(1, 1, slot_pos, tokens, base_sid, base_pos, 1, nullptr));
    const int sid0[8] = {0, 0, 0, 0, 0, 0, 0, 0}, p0[8] = {};
    CHECK(ok(1, 1, 1, sid0, p0));

    const int* sp = slot_pos;
    CHECK(!validate_wide_batch(0, 200, sp, tokens, base_sid, base_pos, 1, nullptr));
    CHECK(!validate_wide_batch(9, 200, sp, tokens, base_sid, base_pos, 1, nullptr));
    CHECK(!validate_wide_batch(-1, 200, sp, tokens, base_sid, base_pos, 1, nullptr));
    CHECK(!validate_wide_batch(1, 200, sp, tokens, base_sid, base_pos, 2, nullptr));
    CHECK(!validate_wide_batch(8, 200, sp, tokens, base_sid, base_pos, 0, nullptr));
    CHECK(!validate_wide_batch(8, 200, sp, tokens, base_sid, base_pos, -1, nullptr));
    CHECK(!validate_wide_batch(4, 200, sp, tokens, base_sid, base_pos, 5, nullptr));
    CHECK(!validate_wide_batch(8, 0, sp, tokens, base_sid, base_pos, 4, nullptr));
    CHECK(!validate_wide_batch(8, -5, sp, tokens, base_sid, base_pos, 4, nullptr));

    // Null buffers rejected independently (with err set on failure when provided, and safe with err=nullptr).
    const char* err = nullptr;
    CHECK(!validate_wide_batch(8, 200, nullptr, tokens, base_sid, base_pos, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(8, 200, sp, nullptr, base_sid, base_pos, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(8, 200, sp, tokens, nullptr, base_pos, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(8, 200, sp, tokens, base_sid, nullptr, 4, &err) && err != nullptr);
    CHECK(!validate_wide_batch(8, 200, nullptr, nullptr, nullptr, nullptr, 4, nullptr));

    int sid[8], pos[8];
    const auto load = [&] { std::memcpy(sid, base_sid, sizeof sid); std::memcpy(pos, base_pos, sizeof pos); };

    load(); sid[0] = -1;
    CHECK(!ok(8, 200, 4, sid, pos));
    load(); sid[2] = 8;
    CHECK(!ok(8, 200, 4, sid, pos));
    load(); sid[2] = 4;   // slot == slots when slots=4
    CHECK(!ok(4, 200, 4, sid, pos));
    load(); sid[0] = 3; sid[2] = 3;   // non-adjacent duplicate of slot 3 (base_sid[0] is already 3; also make [1] dup)
    sid[0] = 2; sid[2] = 2;
    CHECK(!ok(8, 200, 4, sid, pos));
    load(); sid[0] = 0; sid[1] = 0;   // adjacent duplicate
    CHECK(!ok(8, 200, 2, sid, pos));
    load(); sid[4] = sid[0];          // duplicate only outside [0, B) -> allowed
    CHECK(ok(8, 200, 4, sid, pos));
    load(); sid[7] = sid[6] = sid[0]; // duplicates in unused tail -> allowed for B=4
    CHECK(ok(8, 200, 4, sid, pos));

    slot_pos[3] = 300;
    load(); pos[0] = 199;             // pos == ctx - 1
    CHECK(ok(8, 200, 4, sid, pos));
    load(); pos[0] = 200;             // pos == ctx
    CHECK(!ok(8, 200, 4, sid, pos));
    load(); pos[0] = 201;             // pos > ctx
    CHECK(!ok(8, 200, 4, sid, pos));
    load(); pos[0] = -1;
    CHECK(!ok(8, 200, 4, sid, pos));
    slot_pos[3] = 127;

    load(); pos[1] = 6;               // slot_ids[1]=0, slot_pos[0]=5 -> pos > slot_pos and pos != 0
    CHECK(!ok(8, 200, 4, sid, pos));
    load(); pos[1] = 5;               // pos == slot_pos
    CHECK(ok(8, 200, 4, sid, pos));
    load(); pos[1] = 1;               // rewrite earlier non-zero position
    CHECK(ok(8, 200, 4, sid, pos));
    slot_pos[0] = 5000;
    load(); pos[1] = 0;               // pos == 0 reuse even when slot_pos[s] > 0 and pos > ctx? keep < ctx
    CHECK(ok(8, 200, 4, sid, pos));
    slot_pos[0] = 5;
}

void check_table_good(const WideSlotTable& t, int B, int n_heads, int swa_window, size_t stride,
                      const int* sid, const int* p, const int* kp, bool splitk) {
    CHECK(t.rows == B && t.swa_window == swa_window && t.kv_stride_rows == stride);
    CHECK(t.scratch_floats(n_heads) <= kWideScratchFloats);

    uint32_t sum = 0;
    uint32_t expected_striped = 0;
    for (int b = 0; b < B; ++b) {
        CHECK(t.slot[b] == sid[b]);
        CHECK(t.pos[b] == p[b]);
        CHECK(t.kv_pos[b] == kp[b]);
        CHECK(t.base_row(b) == size_t(sid[b]) * stride);

        const int end = kp[b] + 1;
        const int len = swa_window > 0 ? std::min(end, swa_window) : end;
        const bool striped = !splitk || len < b70::muse::kWideShortKeys;
        if (striped) expected_striped |= 1u << b;

        const uint32_t want_splits = striped ? uint32_t(std::min(kWideStripes, len))
                                             : uint32_t(wide_serial_splits(len, n_heads));
        CHECK(want_splits >= 1);
        if (!striped && len >= b70::muse::kWideShortKeys) {
            CHECK(int(want_splits) == serial_splits_formula(len, n_heads));
        }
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

    // row_of_split covers every split of every row exactly once, monotonically.
    std::vector<uint32_t> hits(B, 0);
    int prev = 0;
    for (uint32_t s = 0; s < t.total_splits; ++s) {
        const int m = t.row_of_split(s);
        CHECK(m >= 0 && m < B);
        if (m >= 0 && m < B) ++hits[m];
        CHECK(m >= prev);
        prev = m;
    }
    for (int b = 0; b < B; ++b) CHECK(hits[b] == t.row_splits[b]);
    // Every split below total_splits maps inside a row interval, and the boundary just before belongs to previous row.
    for (int b = 1; b < B; ++b) {
        const uint32_t off = t.row_split_off[b];
        CHECK(t.row_of_split(off) == b);
        if (t.row_splits[b - 1] > 0 && off > 0) CHECK(t.row_of_split(off - 1) == b - 1);
    }
}

void test_wide_table() {
    CHECK(sizeof(WideSlotTable) == 184);
    static_assert(std::is_trivially_copyable_v<WideSlotTable> && std::is_standard_layout_v<WideSlotTable>);

    const int arr[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    for (int i = 0; i < 8; ++i) CHECK(WideSlotTable::pick(arr, i) == arr[i]);

    // Explicit short & long points plus full dense boundary sweep of positions.
    const int lengths[] = {0, 1, 2, 63, 64, 126, 127, 128, 129, 1001, 4095, 4096, 4097, 8192, 131072};
    const int Bs[] = {1, 2, 4, 5, 8};
    const int head_counts[] = {8, 16, 32, 64};
    const int swas[] = {0, 512, 2048};
    // Non-contiguous / permuted slot IDs (all entries 0..7 distinct).
    const int perms[8][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7}, {7, 2, 5, 0, 6, 1, 4, 3}, {3, 6, 1, 7, 2, 5, 0, 4},
        {5, 4, 3, 2, 1, 0, 7, 6}, {2, 7, 0, 5, 3, 6, 1, 4}, {1, 4, 6, 2, 7, 0, 5, 3},
        {6, 0, 4, 1, 5, 3, 7, 2}, {4, 3, 7, 6, 0, 2, 1, 5},
    };
    size_t stride = 132000;
    int pi = 0;
    for (int B : Bs) {
        for (int nh : head_counts) {
            for (int swa : swas) {
                for (int splitk_i = 0; splitk_i < 2; ++splitk_i) {
                    const bool splitk = splitk_i != 0;
                    const int* perm = perms[pi++ % 8];
                    // Sweep 1: all rows at the same length, across every listed length.
                    for (int L : lengths) {
                        int sid[8] = {}, p[8] = {}, kp[8] = {};
                        for (int b = 0; b < 8; ++b) { sid[b] = perm[b]; p[b] = L; kp[b] = L; }
                        WideSlotTable t{}; const char* err = reinterpret_cast<const char*>(uintptr_t(1));
                        const bool ok = build_wide_slot_table(t, sid, p, kp, B, nh, swa, stride, splitk, &err);
                        CHECK(ok && err == nullptr);
                        if (ok) check_table_good(t, B, nh, swa, stride, sid, p, kp, splitk);
                    }
                    // Sweep 2: mixed short (0, 1, 126, 127) and long (128, 4096, 131072) rows in one launch.
                    {
                        int sid[8] = {}, p[8] = {}, kp[8] = {};
                        for (int b = 0; b < 8; ++b) {
                            sid[b] = perm[b];
                            const int L = lengths[(b * 3 + pi) % int(std::size(lengths))];
                            p[b] = L; kp[b] = (b % 2 == 0) ? L : std::min(L, 4094);  // vary physical vs logical too
                        }
                        WideSlotTable t{}; const char* err = nullptr;
                        CHECK(build_wide_slot_table(t, sid, p, kp, B, nh, swa, stride, splitk, &err) && err == nullptr);
                        check_table_good(t, B, nh, swa, stride, sid, p, kp, splitk);
                    }
                }
            }
        }
    }

    // Invalid inputs fail closed: table bytes are never touched and err is set when provided.
    WideSlotTable orig{};
    for (size_t i = 0; i < sizeof(WideSlotTable); ++i) reinterpret_cast<unsigned char*>(&orig)[i] = 0x5A;
    WideSlotTable t;
    int sid[8] = {0, 1, 2, 3, 4, 5, 6, 7}, p[8] = {10, 20, 30, 40, 50, 60, 70, 80}, kp[8] = {10, 20, 30, 40, 50, 60, 70, 80};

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
        // Also callable with err == nullptr.
        const bool ok2 = build_wide_slot_table(t, s, pp, k, B, nh, swa, st, true, nullptr);
        ++g_checks;
        if (ok2 || std::memcmp(&t, &orig, sizeof t) != 0) {
            ++g_fails;
            std::printf("FAIL fail-closed (null err) [%s]\n", tag);
        }
    };

    fail(0, 32, 0, stride, sid, p, kp, "B=0");
    fail(-1, 32, 0, stride, sid, p, kp, "B=-1");
    fail(9, 32, 0, stride, sid, p, kp, "B=9");
    fail(2, 0, 0, stride, sid, p, kp, "n_heads=0");
    fail(2, -1, 0, stride, sid, p, kp, "n_heads=-1");
    fail(2, 1025, 0, stride, sid, p, kp, "n_heads=1025");
    fail(2, 32, -1, stride, sid, p, kp, "swa_window<0");
    fail(2, 32, 0, 0, sid, p, kp, "kv_stride_rows=0");
    fail(2, 32, 0, size_t(std::numeric_limits<int>::max()) + 1, sid, p, kp, "kv_stride_rows>INT_MAX");
    fail(1, 32, 0, stride, nullptr, p, kp, "null slot_ids");
    fail(1, 32, 0, stride, sid, nullptr, kp, "null pos_arr");
    fail(1, 32, 0, stride, sid, p, nullptr, "null kv_pos");

    auto bad_case = [&](const char* tag, int idx, int which, int val) {
        int s2[8], p2[8], k2[8];
        std::memcpy(s2, sid, sizeof s2); std::memcpy(p2, p, sizeof p2); std::memcpy(k2, kp, sizeof k2);
        if (which == 0) s2[idx] = val;
        else if (which == 1) p2[idx] = val;
        else k2[idx] = val;
        char name[64]; std::snprintf(name, sizeof name, "%s@%d=%d", tag, idx, val);
        fail(4, 32, 0, stride, s2, p2, k2, name);
    };
    bad_case("slot<0", 0, 0, -1);
    bad_case("slot==8", 0, 0, 8);
    bad_case("slot>8", 3, 0, 9);
    bad_case("dup last row", 3, 0, 0);      // slot_ids[0]=0, slot_ids[3]=0: duplicate discovered at b=B-1
    bad_case("pos<0", 0, 1, -1);
    bad_case("pos<0 last", 3, 1, -1);
    bad_case("kv_pos<0", 1, 2, -1);
    bad_case("kv_pos>=stride", 2, 2, int(stride));
    bad_case("kv_pos>>stride", 0, 2, std::numeric_limits<int>::max());

    // Scratch capacity overflow at large n_heads: 8 short rows (16 stripes each) at 1024 heads exceed 2M floats.
    {
        int sp8[8] = {0, 1, 2, 3, 4, 5, 6, 7}, lp_short[8] = {10, 10, 10, 10, 10, 10, 10, 10}, lp_long[8];
        for (int& v : lp_long) v = 131072;
        WideSlotTable t2{}; std::memcpy(&t2, &orig, sizeof t2);
        const char* err = nullptr;
        CHECK(!build_wide_slot_table(t2, sp8, lp_short, lp_short, 8, 1024, 0, stride, true, &err) && err != nullptr);
        CHECK(std::memcmp(&t2, &orig, sizeof t2) == 0);
        // Long rows cap splits so scratch fits <= kWideScratchFloats.
        CHECK(build_wide_slot_table(t2, sp8, lp_long, lp_long, 8, 1024, 0, stride, true, &err) && err == nullptr);
        CHECK(t2.scratch_floats(1024) <= kWideScratchFloats);
    }
}

} // namespace

int main() {
    test_layout();
    test_validate();
    test_wide_table();
    std::printf("checks=%llu fails=%llu\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
