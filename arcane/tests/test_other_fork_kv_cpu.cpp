// arcane/tests/test_other_fork_kv_cpu.cpp
// Standalone SYCL-free C++20 host unit test for b70::fork_kv helpers in
// arcane/src/models/other_models_wide_cache_api.hpp (Wave-P2A).
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iarcane/src/models arcane/tests/test_other_fork_kv_cpu.cpp -o /tmp/test_other_fork_kv_cpu && /tmp/test_other_fork_kv_cpu

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "other_models_wide_cache_api.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL line " << line << ": " << msg << "\n";
    }
}

#define CHECK(c) check((c), #c, __LINE__)

template <class Ex, class Fn>
void check_throws(Fn&& fn, const char* msg, int line) {
    try {
        fn();
    } catch (const Ex&) {
        ++g_pass;
        return;
    } catch (const std::exception& e) {
        ++g_fail;
        std::cerr << "FAIL line " << line << ": " << msg << " threw wrong exception: " << e.what() << "\n";
        return;
    }
    ++g_fail;
    std::cerr << "FAIL line " << line << ": " << msg << " did not throw\n";
}

#define CHECK_THROWS(Ex, fn) check_throws<Ex>((fn), #fn, __LINE__)

using namespace b70::fork_kv;

void test_check_args() {
    const int slot_len[18] = {100, 0, 5, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100};
    const int ok_dst[3] = {1, 2, 3};
    check_args(0, 100, ok_dst, 3, 8, 256, slot_len);
    ++g_pass;

    // Max kMaxDst=16 destinations allowed
    int sixteen[16];
    for (int i = 0; i < 16; ++i) sixteen[i] = i + 1;
    check_args(0, 1, sixteen, 16, 17, 256, slot_len);
    ++g_pass;

    // Reject null dst, n_dst out of range
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, nullptr, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, ok_dst, 0, 8, 256, slot_len); });
    int seventeen[17];
    for (int i = 0; i < 17; ++i) seventeen[i] = i + 1;
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, seventeen, 17, 18, 256, slot_len); });

    // Reject src out of range
    CHECK_THROWS(std::invalid_argument, [&] { check_args(-1, 1, ok_dst, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(8, 1, ok_dst, 1, 8, 256, slot_len); });

    // Reject dst out of range, dst == src, duplicate dst
    int bad_neg[1] = {-1};
    int bad_oob[1] = {8};
    int bad_self[2] = {1, 0};
    int bad_dup[3] = {1, 2, 1};
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, bad_neg, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, bad_oob, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, bad_self, 2, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 1, bad_dup, 3, 8, 256, slot_len); });

    // Reject n_pos out of range or exceeding slot_len[src]
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 0, ok_dst, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, -5, ok_dst, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 257, ok_dst, 1, 8, 256, slot_len); });
    CHECK_THROWS(std::invalid_argument, [&] { check_args(0, 101, ok_dst, 1, 8, 256, slot_len); });
    int d3[1] = {3};
    CHECK_THROWS(std::invalid_argument, [&] { check_args(1, 1, d3, 1, 8, 256, slot_len); }); // empty src, distinct dst
    CHECK_THROWS(std::invalid_argument, [&] { check_args(2, 6, d3, 1, 8, 256, slot_len); });
    // Exact boundary n_pos == slot_len[2]
    check_args(2, 5, d3, 1, 8, 256, slot_len);
    ++g_pass;
}

void test_make_plan_and_find_span() {
    alignas(16) uint8_t buf_a[4096]{};
    alignas(16) uint8_t buf_b[4096]{};
    alignas(16) uint8_t buf_c[4096]{};

    // Plane 0: 16B aligned (wide), 16B row * 64 rows = 1024 B (1 group)
    // Plane 1: 16B aligned (wide), 16B row * 1025 rows would exceed; use 256B row * 100 rows = 25600 B (2 groups of 16 KiB)
    // Plane 2: narrow (20B row, not 16B aligned), 10 rows = 200 B (1 group of 2 KiB)
    // Plane 3: narrow (odd row0*row_bytes alignment: base + 12*3 = +36, mod 16 != 0, mod 2 == 0)
    std::vector<ForkPlane> planes = {
        {buf_a, 16, 2048, 4, 64},
        {buf_b, 256, 32768, 8, 100},
        {buf_c, 20, 4096, 1, 10},
        {buf_c + 2, 12, 4096, 3, 5},
    };
    const ForkPlan plan = make_plan(planes);
    CHECK(plan.n_wide == 2);
    CHECK(plan.n_narrow == 2);
    CHECK(plan.spans.size() == 4);
    CHECK(plan.wide_groups == 1 + 2);   // 1024 -> 1 group, 25600 -> 2 groups (ceil(25600/16384)=2)
    CHECK(plan.narrow_groups == 1 + 1);
    CHECK(plan.span_bytes() == 4 * sizeof(ForkSpan));

    CHECK(plan.spans[0].base == buf_a + 4 * 16);
    CHECK(plan.spans[0].bytes == 1024);
    CHECK(plan.spans[0].first_group == 0);

    CHECK(plan.spans[1].base == buf_b + 8 * 256);
    CHECK(plan.spans[1].bytes == 25600);
    CHECK(plan.spans[1].first_group == 1);

    CHECK(plan.spans[2].base == buf_c + 20);
    CHECK(plan.spans[2].bytes == 200);
    CHECK(plan.spans[2].first_group == 0);

    CHECK(plan.spans[3].base == buf_c + 2 + 36);
    CHECK(plan.spans[3].bytes == 60);
    CHECK(plan.spans[3].first_group == 1);

    // find_span binary search across wide & narrow
    CHECK(find_span(plan.spans.data(), plan.n_wide, 0) == 0);
    CHECK(find_span(plan.spans.data(), plan.n_wide, 1) == 1);
    CHECK(find_span(plan.spans.data(), plan.n_wide, 2) == 1);

    CHECK(find_span(plan.spans.data() + plan.n_wide, plan.n_narrow, 0) == 0);
    CHECK(find_span(plan.spans.data() + plan.n_wide, plan.n_narrow, 1) == 1);

    // Many spans stress test for find_span
    std::vector<ForkSpan> many;
    uint64_t g = 0;
    for (uint32_t i = 0; i < 84; ++i) {
        ForkSpan s{};
        s.first_group = g;
        many.push_back(s);
        g += (i % 3) + 1;
    }
    for (uint32_t i = 0; i < 84; ++i) {
        const uint64_t next = (i + 1 < 84) ? many[i + 1].first_group : g;
        for (uint64_t grp = many[i].first_group; grp < next; ++grp) {
            CHECK(find_span(many.data(), 84, grp) == i);
        }
    }

    // Invalid planes throw logic_error
    CHECK_THROWS(std::logic_error, [&] { make_plan({{nullptr, 16, 1024, 0, 1}}); });
    CHECK_THROWS(std::logic_error, [&] { make_plan({{buf_a, 16, 1024, 0, 0}}); });
    CHECK_THROWS(std::logic_error, [&] { make_plan({{buf_a, 0, 1024, 0, 1}}); });
    CHECK_THROWS(std::logic_error, [&] { make_plan({{buf_a, 16, 1024, 60, 10}}); }); // overflow stride
    CHECK_THROWS(std::logic_error, [&] { make_plan({{buf_a, 3, 1024, 0, 1}}); });   // odd byte count
    CHECK_THROWS(std::logic_error, [&] { make_plan({{buf_a + 1, 16, 1024, 0, 1}}); }); // odd base
    CHECK_THROWS(std::logic_error, [&] { make_plan({{buf_a, 16, 1025, 0, 1}}); });  // odd stride
    // Genuine uint64_t wrap protection for row0 * row_bytes + bytes (even 16B-aligned stride, < kMaxGroups!)
    CHECK_THROWS(std::logic_error, [&] {
        make_plan({{buf_a, 0xFFFFFFF0u, UINT64_MAX - 15ull, 0xFFFFFFFFu, 18u}});
    });
    // Single huge 16B-aligned plane exceeding INT_MAX / kGroupItems * 16 KiB (~128 GiB)
    CHECK_THROWS(std::length_error, [&] {
        make_plan({{buf_a, 0x80000000u, UINT64_MAX - 15ull, 0, 0x20000u}});
    });
    // Cumulative 2-plane group-limit overflow (each plane individually < kMaxGroups, sum > kMaxGroups)
    CHECK_THROWS(std::length_error, [&] {
        constexpr uint64_t kStride128G = 0x2000000000ull; // 128 GiB, 16B aligned
        make_plan({
            {buf_a, 0x40000000u, kStride128G, 0, 100u}, // 100 GiB = 6,553,600 groups
            {buf_b, 0x40000000u, kStride128G, 0, 50u},  // 50 GiB = 3,276,800 groups (sum = 9,830,400 > 8,388,607)
        });
    });
    // Empty plan is valid
    const ForkPlan empty = make_plan({});
    CHECK(empty.n_wide == 0 && empty.n_narrow == 0 && empty.wide_groups == 0 && empty.narrow_groups == 0);
}

void test_item_offset_bijection() {
    for (const uint32_t elem : {kWideBytes, kNarrowBytes}) {
        const uint64_t per_group = uint64_t(kGroupItems) * kItemReads;
        const uint64_t total_elems = 3 * per_group;
        std::vector<uint8_t> seen(total_elems, 0);
        for (uint64_t g = 0; g < 3; ++g) {
            for (uint32_t item = 0; item < kGroupItems; ++item) {
                const uint64_t o0 = item_offset(g, item, elem);
                CHECK(o0 % elem == 0);
                for (uint32_t r = 0; r < kItemReads; ++r) {
                    const uint64_t off = o0 + uint64_t(r) * kLanes * elem;
                    const uint64_t idx = off / elem;
                    CHECK(idx < total_elems);
                    CHECK(seen[idx] == 0);
                    seen[idx] = 1;
                }
            }
        }
        bool all_seen = true;
        for (uint8_t s : seen) all_seen = all_seen && (s == 1);
        CHECK(all_seen);
    }
}

void test_host_copy_simulation() {
    // End-to-end CPU simulation of ForkKvBroadcastKernel logic with mixed wide+narrow planes.
    constexpr int kSlots = 4;
    constexpr uint32_t kWideRow = 256, kWideRows = 80;
    constexpr uint32_t kNarrowRow = 20, kNarrowRows = 7;
    std::vector<uint8_t> kv_w(kSlots * kWideRow * kWideRows, 0xAA);
    std::vector<uint8_t> kv_n(kSlots * kNarrowRow * kNarrowRows, 0xBB);
    CHECK(reinterpret_cast<uintptr_t>(kv_w.data()) % 16 == 0);

    std::vector<uint8_t> src_w_orig(kWideRow * kWideRows);
    std::vector<uint8_t> src_n_orig(kNarrowRow * kNarrowRows);
    for (uint32_t i = 0; i < kWideRow * kWideRows; ++i) {
        const uint8_t v = uint8_t((i * 37 + 13) & 0xFF);
        kv_w[1 * kWideRow * kWideRows + i] = v;
        src_w_orig[i] = v;
    }
    for (uint32_t i = 0; i < kNarrowRow * kNarrowRows; ++i) {
        const uint8_t v = uint8_t((i * 53 + 7) & 0xFF);
        kv_n[1 * kNarrowRow * kNarrowRows + i] = v;
        src_n_orig[i] = v;
    }

    const uint32_t row0_w = 5, nrows_w = 70;
    const uint32_t row0_n = 1, nrows_n = 5;
    const ForkPlan plan = make_plan({
        {kv_w.data(), kWideRow, kWideRow * kWideRows, row0_w, nrows_w},
        {kv_n.data(), kNarrowRow, kNarrowRow * kNarrowRows, row0_n, nrows_n},
    });
    CHECK(plan.n_wide == 1 && plan.n_narrow == 1);
    const int src = 1;
    const int dsts[2] = {0, 3};

    auto run_sim = [&](const ForkSpan* spans, uint32_t n_spans, uint64_t groups, uint32_t elem) {
        for (uint64_t g = 0; g < groups; ++g) {
            const ForkSpan& sp = spans[find_span(spans, n_spans, g)];
            for (uint32_t item = 0; item < kGroupItems; ++item) {
                const uint64_t o0 = item_offset(g - sp.first_group, item, elem);
                for (uint32_t r = 0; r < kItemReads; ++r) {
                    const uint64_t off = o0 + uint64_t(r) * kLanes * elem;
                    if (off >= sp.bytes) continue;
                    for (int d : dsts) {
                        for (uint32_t b = 0; b < elem; ++b) {
                            sp.base[uint64_t(d) * sp.slot_stride + off + b] =
                                sp.base[uint64_t(src) * sp.slot_stride + off + b];
                        }
                    }
                }
            }
        }
    };
    run_sim(plan.spans.data(), plan.n_wide, plan.wide_groups, kWideBytes);
    run_sim(plan.spans.data() + plan.n_wide, plan.n_narrow, plan.narrow_groups, kNarrowBytes);

    // Check copied rows match exactly and untouched rows/slots stay sentinel
    for (int d : dsts) {
        for (uint32_t r = 0; r < kWideRows; ++r) {
            for (uint32_t c = 0; c < kWideRow; ++c) {
                const size_t o = size_t(d) * kWideRow * kWideRows + r * kWideRow + c;
                const size_t s = size_t(src) * kWideRow * kWideRows + r * kWideRow + c;
                if (r >= row0_w && r < row0_w + nrows_w) CHECK(kv_w[o] == kv_w[s]);
                else CHECK(kv_w[o] == 0xAA);
            }
        }
        for (uint32_t r = 0; r < kNarrowRows; ++r) {
            for (uint32_t c = 0; c < kNarrowRow; ++c) {
                const size_t o = size_t(d) * kNarrowRow * kNarrowRows + r * kNarrowRow + c;
                const size_t s = size_t(src) * kNarrowRow * kNarrowRows + r * kNarrowRow + c;
                if (r >= row0_n && r < row0_n + nrows_n) CHECK(kv_n[o] == kv_n[s]);
                else CHECK(kv_n[o] == 0xBB);
            }
        }
    }
    // Source slot 1 completely immutable
    for (uint32_t i = 0; i < kWideRow * kWideRows; ++i) CHECK(kv_w[1 * kWideRow * kWideRows + i] == src_w_orig[i]);
    for (uint32_t i = 0; i < kNarrowRow * kNarrowRows; ++i) CHECK(kv_n[1 * kNarrowRow * kNarrowRows + i] == src_n_orig[i]);
    // Slot 2 untouched
    for (uint32_t i = 0; i < kWideRow * kWideRows; ++i) CHECK(kv_w[2 * kWideRow * kWideRows + i] == 0xAA);
    for (uint32_t i = 0; i < kNarrowRow * kNarrowRows; ++i) CHECK(kv_n[2 * kNarrowRow * kNarrowRows + i] == 0xBB);
}

} // namespace

int main() {
    test_check_args();
    test_make_plan_and_find_span();
    test_item_offset_bijection();
    test_host_copy_simulation();
    std::cout << "test_other_fork_kv_cpu: passed=" << g_pass << " failed=" << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
