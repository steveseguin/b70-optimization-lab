// Host-only CPU tests for #680: ordered physical PCI BDF selector for standalone multi-GPU launches.
// No SYCL or Level Zero runtime required; compiles cleanly with g++ -fsanitize=address,undefined.
#include "../include/runtime/pci_bdf.hpp"
#include "../tools/b70_cli_args.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int checks = 0;

void check(bool cond, const char* expr, int line) {
    ++checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_parse_pci_bdf() {
    std::string out;
    CHECK(b70::parse_pci_bdf("0000:34:00.0", out) && out == "0000:34:00.0");
    CHECK(b70::parse_pci_bdf("0000:3A:1F.7", out) && out == "0000:3a:1f.7");
    CHECK(b70::parse_pci_bdf("ABCD:FF:1f.0", out) && out == "abcd:ff:1f.0");
    CHECK(b70::parse_pci_bdf("0001:00:00.1", out) && out == "0001:00:00.1");

    // Reject short BDF (missing domain), wrong widths, whitespace, bad separators, out-of-range fields.
    const std::vector<std::string> bad = {
        "",
        "34:00.0",          // missing domain (ambiguous on multi-domain hosts)
        "000:34:00.0",      // 3-digit domain
        "00000:34:00.0",    // 5-digit domain
        "0000:3:00.0",      // 1-digit bus
        "0000:34:0.0",      // 1-digit device
        "0000:34:00.00",    // 2-digit function
        "0000:34:20.0",     // device > 0x1f
        "0000:34:00.8",     // function > 7
        "0000:34:00.a",     // function > 7
        "0000:gg:00.0",     // non-hex
        " 0000:34:00.0",    // leading space
        "0000:34:00.0 ",    // trailing space
        "0000-34-00.0",     // wrong separator
        "0000:34:00:0",     // wrong separator
    };
    for (const auto& s : bad) {
        std::string sentinel = "unchanged";
        CHECK(!b70::parse_pci_bdf(s, sentinel) && sentinel == "unchanged");
    }
}

void test_parse_pci_cards_and_exclusivity() {
    std::vector<std::string> out;
    CHECK(b70::parse_pci_cards("0000:81:00.0,0000:03:00.0", out).empty());
    CHECK((out == std::vector<std::string>{"0000:81:00.0", "0000:03:00.0"}));

    // Uppercase normalization + exact requested order preserved.
    CHECK(b70::parse_pci_cards("0001:AB:1F.7,0000:00:01.0", out).empty());
    CHECK((out == std::vector<std::string>{"0001:ab:1f.7", "0000:00:01.0"}));

    // Reject empty, empty items, malformed, and duplicates (including case variants).
    CHECK(!b70::parse_pci_cards("", out).empty());
    CHECK(!b70::parse_pci_cards("0000:34:00.0,", out).empty());
    CHECK(!b70::parse_pci_cards(",0000:34:00.0", out).empty());
    CHECK(!b70::parse_pci_cards("34:00.0", out).empty());
    CHECK(!b70::parse_pci_cards("0000:34:00.0,0000:34:00.0", out).empty());
    CHECK(!b70::parse_pci_cards("0000:3a:00.0,0000:3A:00.0", out).empty());

    // Mutual exclusivity with ordinal selectors (--card / --cards / --replica-cards).
    CHECK(b70::check_pci_ordinal_exclusivity(false, true, false, false).empty());
    CHECK(b70::check_pci_ordinal_exclusivity(false, false, true, false).empty());
    CHECK(b70::check_pci_ordinal_exclusivity(true, false, false, false).empty());
    CHECK(!b70::check_pci_ordinal_exclusivity(true, true, false, false).empty());
    CHECK(!b70::check_pci_ordinal_exclusivity(true, false, true, false).empty());
    CHECK(!b70::check_pci_ordinal_exclusivity(true, false, false, true).empty());
}

void test_shuffled_ordinals_and_reverse_order() {
    // Shuffled runtime enumeration: physical bus order != runtime ordinal order.
    const std::vector<std::string> visible = {
        "0000:81:00.0",  // ordinal 0
        "0000:03:00.0",  // ordinal 1
        "0000:41:00.0",  // ordinal 2
        "0000:c1:00.0",  // ordinal 3
    };
    b70::ResolvedPciCards res;
    const std::string err = b70::resolve_pci_cards({"0000:41:00.0", "0000:03:00.0", "0000:c1:00.0"}, visible, res);
    CHECK(err.empty());
    CHECK((res.ordinals == std::vector<int>{2, 1, 3}));
    CHECK((res.bdfs == std::vector<std::string>{"0000:41:00.0", "0000:03:00.0", "0000:c1:00.0"}));
    CHECK(b70::format_card_load_tag(res.ordinals, res.bdfs) ==
          "2 [0000:41:00.0],1 [0000:03:00.0],3 [0000:c1:00.0]");
    CHECK(b70::format_pci_rank_map(res.ordinals, res.bdfs) ==
          "rank0=2[0000:41:00.0],rank1=1[0000:03:00.0],rank2=3[0000:c1:00.0]");
    CHECK(b70::format_pci_bdfs_cap(res.bdfs) == " pci_bdfs=0000:41:00.0,0000:03:00.0,0000:c1:00.0");

    // Reverse order: never auto-sorted or reordered.
    b70::ResolvedPciCards fwd, rev;
    CHECK(b70::resolve_pci_cards({"0000:03:00.0", "0000:81:00.0"}, visible, fwd).empty());
    CHECK(b70::resolve_pci_cards({"0000:81:00.0", "0000:03:00.0"}, visible, rev).empty());
    CHECK((fwd.ordinals == std::vector<int>{1, 0}));
    CHECK((rev.ordinals == std::vector<int>{0, 1}));
    CHECK(b70::format_pci_rank_map(fwd.ordinals, fwd.bdfs) == "rank0=1[0000:03:00.0],rank1=0[0000:81:00.0]");
    CHECK(b70::format_pci_rank_map(rev.ordinals, rev.bdfs) == "rank0=0[0000:81:00.0],rank1=1[0000:03:00.0]");
}

void test_affinity_masks() {
    // Simulated ZE_AFFINITY_MASK / ONEAPI_DEVICE_SELECTOR subset: only two cards visible at ordinals 0 and 1.
    const std::vector<std::string> masked_visible = {
        "0000:41:00.0",  // masked runtime ordinal 0
        "0000:81:00.0",  // masked runtime ordinal 1
    };
    b70::ResolvedPciCards res;
    CHECK(b70::resolve_pci_cards({"0000:81:00.0", "0000:41:00.0"}, masked_visible, res).empty());
    CHECK((res.ordinals == std::vector<int>{1, 0}));

    // Requesting a card masked out by runtime filter must fail closed (no fallback).
    const std::string err = b70::resolve_pci_cards({"0000:03:00.0"}, masked_visible, res);
    CHECK(!err.empty());
    CHECK(err.find("0000:03:00.0") != std::string::npos);
    CHECK(err.find("0=0000:41:00.0") != std::string::npos);
}

void test_duplicate_domains_and_ambiguous_visible() {
    // Distinct PCI domains sharing identical bus:device.function must resolve cleanly without colliding.
    const std::vector<std::string> multi_domain = {
        "0000:34:00.0",
        "0001:34:00.0",
        "0002:34:00.0",
    };
    b70::ResolvedPciCards res;
    CHECK(b70::resolve_pci_cards({"0002:34:00.0", "0000:34:00.0"}, multi_domain, res).empty());
    CHECK((res.ordinals == std::vector<int>{2, 0}));
    CHECK((res.bdfs == std::vector<std::string>{"0002:34:00.0", "0000:34:00.0"}));

    // Two visible ordinals reporting the exact same full BDF -> ambiguous, must fail closed.
    const std::vector<std::string> dup_visible = {
        "0000:34:00.0",
        "0000:41:00.0",
        "0000:34:00.0",
    };
    const std::string amb_err = b70::resolve_pci_cards({"0000:34:00.0"}, dup_visible, res);
    CHECK(!amb_err.empty());
    CHECK(amb_err.find("ambiguous") != std::string::npos);
    CHECK(amb_err.find("0,2") != std::string::npos);
}

void test_unavailable_and_missing_address() {
    b70::ResolvedPciCards res;

    // Empty runtime enumeration.
    const std::string none_err = b70::resolve_pci_cards({"0000:34:00.0"}, {}, res);
    CHECK(!none_err.empty());
    CHECK(none_err.find("no runtime-visible GPUs") != std::string::npos);

    // All visible devices lack PCI BDF properties -> explicit refusal, never ordinal fallback.
    const std::string all_missing = b70::resolve_pci_cards({"0000:34:00.0"}, {"", ""}, res);
    CHECK(!all_missing.empty());
    CHECK(all_missing.find("unavailable") != std::string::npos);
    CHECK(all_missing.find("refusing ordinal fallback") != std::string::npos);

    // Partial missing addresses: visible device with address still resolves to its exact ordinal,
    // while missing target reports the missing-address device count honestly.
    const std::vector<std::string> partial = {"", "0000:34:00.0", ""};
    CHECK(b70::resolve_pci_cards({"0000:34:00.0"}, partial, res).empty());
    CHECK((res.ordinals == std::vector<int>{1}));
    const std::string unavail = b70::resolve_pci_cards({"0000:99:00.0"}, partial, res);
    CHECK(!unavail.empty());
    CHECK(unavail.find("0000:99:00.0") != std::string::npos);
    CHECK(unavail.find("2 visible device(s) reported no PCI address") != std::string::npos);
}

void test_post_load_confirmation_fail_closed() {
    // Preflight succeeds with ordered 2-card selection.
    const std::vector<std::string> visible = {"0000:81:00.0", "0000:03:00.0"};
    b70::ResolvedPciCards res;
    CHECK(b70::resolve_pci_cards({"0000:03:00.0", "0000:81:00.0"}, visible, res).empty());
    CHECK((res.ordinals == std::vector<int>{1, 0}));

    // 1. Exact nonempty cardinality & rank order -> passes (including uppercase normalization).
    CHECK(b70::verify_loaded_pci_bdfs(true, res.bdfs, {"0000:03:00.0", "0000:81:00.0"}).empty());
    CHECK(b70::verify_loaded_pci_bdfs(true, res.bdfs, {"0000:03:00.0", "0000:81:00.0"}).empty());
    CHECK(b70::verify_loaded_pci_bdfs(true, {"0000:3a:00.0"}, {"0000:3A:00.0"}).empty());

    // 2. Preflight success + post-load empty (e.g. skipped Xe-LPG or failed L0 query) -> MUST FAIL CLOSED.
    const std::string empty_err = b70::verify_loaded_pci_bdfs(true, res.bdfs, {});
    CHECK(!empty_err.empty());
    CHECK(empty_err.find("unavailable") != std::string::npos);
    CHECK(empty_err.find("refusing unconfirmed launch") != std::string::npos);

    // 3. Preflight success + post-load different order -> MUST FAIL CLOSED.
    const std::string order_err = b70::verify_loaded_pci_bdfs(true, res.bdfs, {"0000:81:00.0", "0000:03:00.0"});
    CHECK(!order_err.empty());
    CHECK(order_err.find("mismatch") != std::string::npos);
    CHECK(order_err.find("rank 0") != std::string::npos);

    // 4. Preflight success + post-load wrong cardinality (too few or too many) -> MUST FAIL CLOSED.
    const std::string short_err = b70::verify_loaded_pci_bdfs(true, res.bdfs, {"0000:03:00.0"});
    CHECK(!short_err.empty());
    CHECK(short_err.find("count mismatch") != std::string::npos);
    const std::string long_err = b70::verify_loaded_pci_bdfs(true, res.bdfs, {"0000:03:00.0", "0000:81:00.0", "0000:41:00.0"});
    CHECK(!long_err.empty());
    CHECK(long_err.find("count mismatch") != std::string::npos);

    // 5. Preflight success + post-load partial missing/empty rank address -> MUST FAIL CLOSED.
    const std::string missing_rank_err = b70::verify_loaded_pci_bdfs(true, res.bdfs, {"0000:03:00.0", ""});
    CHECK(!missing_rank_err.empty());
    CHECK(missing_rank_err.find("rank 1") != std::string::npos);

    // 6. Legacy ordinal launch (pci_cards_given == false) stays unchanged even when loaded_bdfs is empty.
    CHECK(b70::verify_loaded_pci_bdfs(false, {}, {}).empty());
    CHECK(b70::verify_loaded_pci_bdfs(false, res.bdfs, {}).empty());
    CHECK(b70::verify_loaded_pci_bdfs(false, res.bdfs, {"0000:81:00.0", "0000:03:00.0"}).empty());

    // 7. Simulated rank-context recorder lifecycle (mirrors ModelGraphBase + DeviceContext).
    struct FakeGraph {
        std::vector<std::string> recorded;
        std::vector<std::string>* prev = nullptr;
        FakeGraph() {
            prev = b70::active_graph_pci_bdfs_sink();
            b70::active_graph_pci_bdfs_sink() = &recorded;
        }
        ~FakeGraph() { stop(); }
        void stop() {
            if (b70::active_graph_pci_bdfs_sink() == &recorded) {
                b70::active_graph_pci_bdfs_sink() = prev;
            }
            prev = nullptr;
        }
    };
    {
        FakeGraph g;
        b70::record_created_rank_pci_bdf("0000:03:00.0");
        b70::record_created_rank_pci_bdf("0000:81:00.0");
        g.stop();
        // Stray DeviceContext creation after stop() must not pollute the loaded graph's rank list.
        b70::record_created_rank_pci_bdf("0000:99:00.0");
        CHECK((g.recorded == std::vector<std::string>{"0000:03:00.0", "0000:81:00.0"}));
        CHECK(b70::verify_loaded_pci_bdfs(true, res.bdfs, g.recorded).empty());
    }
    CHECK(b70::active_graph_pci_bdfs_sink() == nullptr);
}

void test_old_ordinal_behavior_preserved() {
    std::vector<int> cards;
    CHECK(b70::cli::parse_cards("2,0,3,1", cards).empty());
    CHECK((cards == std::vector<int>{2, 0, 3, 1}));
    CHECK(!b70::cli::parse_cards("0,0", cards).empty());
    CHECK(!b70::cli::parse_cards("-1", cards).empty());
    CHECK(!b70::cli::parse_cards("0000:34:00.0", cards).empty());
}

} // namespace

int main() {
    test_parse_pci_bdf();
    test_parse_pci_cards_and_exclusivity();
    test_shuffled_ordinals_and_reverse_order();
    test_affinity_masks();
    test_duplicate_domains_and_ambiguous_visible();
    test_unavailable_and_missing_address();
    test_post_load_confirmation_fail_closed();
    test_old_ordinal_behavior_preserved();
    std::printf("PCI_BDF_SELECTOR_680 PASS (%d checks)\n", checks);
    return 0;
}
