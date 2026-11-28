#include "../src/multi_plan.hpp"

#include <climits>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace ink::multi;

static int checks = 0;

static void check(bool ok, const std::string &what) {
    ++checks;
    if (!ok) throw std::runtime_error("test_multi_plan: " + what);
}

template <class F> static void must_throw(F &&f, const std::string &what) {
    bool caught = false;
    try { f(); } catch (const std::exception &) { caught = true; }
    check(caught, what);
}

static_assert(plan_flash_groups(32, 64, 1024).group_size == 16);
static_assert(plan_flash_groups(32, 64, 1024).group_count == 2);
static_assert(plan_flash_groups(32, 65, 1024).group_size == 15);
static_assert(!plan_flash_groups(32, 65, 64).direct);
static_assert(plan_flash_groups(32, 18, 544).group_size == 30);
static_assert(flash_group(plan_flash_groups(32, 18, 544), 1).rows == 2);
static_assert(plan_flash_groups(16, 3, 34).group_size == 11);
static_assert(flash_group(plan_flash_groups(16, 3, 34), 1).rows == 5);
static_assert(phase1a_slot_bytes(8192).swa == 335544320);
static_assert(phase1a_slot_bytes(8192).full == 268435456);
static_assert(phase1a_slot_bytes(8192).total == 611647488);
static_assert(phase1a_workspace(32, 8192, 611967416, false).total == 667308472);
static_assert(phase1a_workspace(32, 8192, 611967416, true).total == 667320760);

int main() {
    try {
        for (int s = 1; s <= 32; ++s) {
            validate_admission(s, 32);
            for (int b = 1; b <= 32; ++b) {
                std::vector<int> rows(b);
                std::iota(rows.begin(), rows.end(), 0);
                auto valid = [&] { validate_rows(rows.data(), b, s, 32, 4096, true, [](int x) { return x * 17; }); };
                if (b <= s) valid();
                else must_throw(valid, "B must not exceed S");
                if (b > 1) must_throw([&] { validate_rows(rows.data(), b, 32, b - 1, 4096, true, [](int) { return 0; }); },
                                      "B must not exceed T");
            }
        }
        for (int bad : {0, -1, 33, 65}) must_throw([&] { validate_slot_count(bad); }, "invalid slot count");
        must_throw([] { validate_admission(1, 0); }, "zero ubatch");

        const int one[1] = {0};
        validate_rows(one, 1, 1, 1, 1, true, [](int) { return 0; });
        must_throw([&] { validate_rows(one, 1, 1, 1, 1, true, [](int) { return 1; }); }, "full slot");
        must_throw([&] { validate_rows(one, 1, 1, 1, 1, false, [](int) { return 0; }); }, "missing descriptors");
        must_throw([&] { validate_rows(nullptr, 1, 1, 1, 1, true, [](int) { return 0; }); }, "null rows");
        const int dup[2] = {1, 1}, neg[1] = {-1}, outside[1] = {32};
        must_throw([&] { validate_rows(dup, 2, 32, 32, 4096, true, [](int) { return 0; }); }, "duplicate slot");
        must_throw([&] { validate_rows(neg, 1, 32, 32, 4096, true, [](int) { return 0; }); }, "negative slot");
        must_throw([&] { validate_rows(outside, 1, 32, 32, 4096, true, [](int) { return 0; }); }, "slot past S");
        must_throw([&] { validate_rows(one, 1, 1, 1, 1, true, [](int) { return -1; }); }, "negative position");

        for (int ring : {128, 1024, 2048, 4096}) check(phase1a_ring_supported(ring), "power-of-two ring");
        for (int ring : {-1, 0, 3, 1152, 2047}) {
            check(!phase1a_ring_supported(ring), "non-power-of-two ring");
            must_throw([&] { validate_phase1a_ring(ring); }, "unsupported Phase 1A ring");
        }

        const int block_cases[] = {1, 2, 7, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, INT_MAX};
        const uint64_t cap_cases[] = {0, 1, 2, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
                                      1023, 1024, 1025, 2047, 2048, 2049, 65536, std::numeric_limits<uint64_t>::max()};
        for (int b = 1; b <= 32; ++b)
            for (int mb : block_cases)
                for (uint64_t cap : cap_cases) {
                    const FlashPlan p = plan_flash_groups(b, mb, cap);
                    const uint64_t room = cap / (uint64_t)mb;
                    const int expected_g = (int)std::min<uint64_t>(b, std::max<uint64_t>(1, room));
                    check(p.rows == b && p.group_size == expected_g, "group size equation");
                    check(p.group_count == (b - 1) / expected_g + 1, "group count equation");
                    check(p.direct == ((uint64_t)mb <= cap), "direct boundary");
                    int visited = 0;
                    for (int gi = 0; gi < p.group_count; ++gi) {
                        const FlashGroup g = flash_group(p, gi);
                        check(g.first == visited && g.rows >= 1 && g.rows <= p.group_size, "contiguous groups");
                        visited += g.rows;
                        if (p.direct) check(flash_group_fits(g.rows, mb, cap), "direct group must fit");
                        else check(!flash_group_fits(g.rows, mb, cap), "oversized row must chunk");
                    }
                    check(visited == b, "groups cover every row once");
                    must_throw([&] { flash_group(p, -1); }, "negative group index");
                    must_throw([&] { flash_group(p, p.group_count); }, "past-end group index");
                }
        must_throw([] { plan_flash_groups(0, 1, 1); }, "zero flash rows");
        must_throw([] { plan_flash_groups(33, 1, 100); }, "too many flash rows");
        must_throw([] { plan_flash_groups(1, 0, 1); }, "zero blocks");
        const FlashPlan edge = plan_flash_groups(32, 65, 32 * 65 - 1);
        check(edge.group_size == 31 && edge.group_count == 2, "capacity minus one");
        check(plan_flash_groups(32, 65, 32 * 65).group_count == 1, "exact capacity");
        const FlashPlan huge = plan_flash_groups(32, INT_MAX, std::numeric_limits<uint64_t>::max());
        check(huge.group_count == 1 && huge.direct, "overflow-free huge capacity");
        check(flash_group_fits(32, INT_MAX, std::numeric_limits<uint64_t>::max()), "division-based fit");

        const SlotBytes slot = phase1a_slot_bytes(8192);
        check(slot.swa == 40ull * 2048 * 4096 && slot.swa == 335544320, "SWA equation");
        check(slot.full == 16384ull * (8192 + 8192) && slot.full == 268435456, "full KV equation");
        check(slot.convolution == 7667712, "both convolution banks");
        check(slot.total == 611647488, "per-slot total");
        check(phase1a_slot_bytes(8191).full == 16384ull * (8191 + 8192), "unaligned V stride");
        check(phase1a_slot_bytes(8192, 512).swa == 83886080, "power-of-two 512 ring");
        must_throw([] { phase1a_slot_bytes(8192, 1152); }, "1152 ring belongs to Phase 1B");
        must_throw([] { phase1a_slot_bytes(0); }, "zero slot capacity");
        must_throw([] { phase1a_slot_bytes(std::numeric_limits<uint64_t>::max()); }, "slot byte overflow");

        const uint64_t increments[] = {21137408, 27686912, 41513984, 55341056};
        check(phase1a_workspace(1, 8192).logits == 8ull * 804096, "legacy eight-row logits floor");
        const int widths[] = {8, 16, 24, 32};
        for (int i = 0; i < 4; ++i) {
            const Workspace per_row = phase1a_workspace(widths[i], 8192, 0, false);
            const Workspace batched = phase1a_workspace(widths[i], 8192);
            check(per_row.total == increments[i], "blueprint incremental workspace");
            check(batched.total - per_row.total == (uint64_t)512 * std::max(0, widths[i] - 8), "batched argmax delta");
        }
        check(phase1a_workspace(8, 8192, 611967416, false).total + 8388608 == 641493432,
              "S8 blueprint staging reconciliation");
        const Workspace w = phase1a_workspace(32, 8192, 611967416);
        check(w.descriptors == 73728 && w.bias == 3145728 && w.logits == 25731072, "S32 metadata and logits");
        check(w.positions == 32768 && w.parts == 26357760 && w.argmax_delta == 12288, "S32 position, parts, argmax");
        check(w.dec_rows == 32 && w.total == 667320760, "S32 Phase 1A ledger");
        check(phase1a_workspace(32, 8192, 611967416, false).total + 8388608 == 675697080,
              "blueprint total includes Phase 1B staging");
        must_throw([] { phase1a_workspace(0, 8192); }, "zero workspace slots");
        must_throw([] { phase1a_workspace(33, 8192); }, "wide workspace overflow slots");
        must_throw([] { phase1a_workspace(32, 0); }, "zero workspace capacity");
        must_throw([] { phase1a_workspace(32, std::numeric_limits<uint64_t>::max()); }, "workspace overflow");
        must_throw([] { checked_mul(std::numeric_limits<uint64_t>::max(), 2); }, "multiply overflow");
        must_throw([] { checked_add(std::numeric_limits<uint64_t>::max(), 1); }, "add overflow");

        std::cout << "test_multi_plan: PASS (" << checks << " checks, B=1..32, S=1..32)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
