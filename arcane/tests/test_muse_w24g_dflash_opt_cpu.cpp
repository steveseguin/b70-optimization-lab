// Host policy and shape checks for the Muse DFlash-2 drafter.
#include "muse_glimmer_dflash.hpp"
#include "muse_glimmer_graph.hpp"
#include <cstdio>
#include <string_view>

namespace df = b70::muse::df2;
namespace bf = b70::q4k_muse_bf16x2;
using b70::QualityMode;
using df::resolve_spec_policy;

static_assert(int(QualityMode::Lossless) == 0 && int(QualityMode::Balanced) == 1 && int(QualityMode::Speed) == 2);
static int checks = 0;
#define CHECK(ok) do { if (!(ok)) throw std::runtime_error("line " + std::to_string(__LINE__) + \
    " failed: " #ok); ++checks; } while (false)

static void expect(df::SpecPolicy policy, int start, int lo, int hi, bool adaptive) {
    CHECK(policy.start == start && policy.lo == lo && policy.hi == hi && policy.adaptive == adaptive);
}

static void rejects(auto run, std::string_view message) {
    try {
        run();
    } catch (const std::invalid_argument& e) {
        CHECK(std::string_view(e.what()).find(message) != std::string_view::npos);
        return;
    }
    throw std::runtime_error("accepted invalid " + std::string(message));
}

static void policies() {
    for (int mode : {0, 1, 2}) {
        for (bool bf16x2 : {false, true}) for (bool xmx : {false, true}) {
            for (bool explicit_spec : {false, true})
                expect(resolve_spec_policy(mode, false, explicit_spec, 99, "bad", "bad", bf16x2, xmx), 0, 0, 0, false);
            for (int k = 1; k <= 15; ++k) {
                expect(resolve_spec_policy(mode, true, true, k, nullptr, "6,3,7", bf16x2, xmx), k, k, k, false);
                expect(resolve_spec_policy(mode, true, true, k, "1,15", "5", bf16x2, xmx), k, 1, 15, true);
            }
            expect(resolve_spec_policy(mode, true, false, 6, "2,4", "7", bf16x2, xmx), 3, 2, 4, true);
            expect(resolve_spec_policy(mode, true, false, 6, "3,3", nullptr, bf16x2, xmx), 3, 3, 3, false);
            const auto automatic = [&](const char* bal) {
                return resolve_spec_policy(mode, true, false, 7, "", bal, bf16x2, xmx);
            };
            if (mode == 1 && bf16x2 && xmx) {
                expect(automatic(nullptr), 6, 3, 15, true);
                expect(automatic(""), 6, 3, 15, true);
                expect(automatic("7"), 7, 7, 7, false);
                expect(automatic("15"), 15, 15, 15, false);
                expect(automatic("6,3,7"), 6, 3, 7, true);
                expect(automatic("12,4,15"), 12, 4, 15, true);
                expect(automatic("4,4,4"), 4, 4, 4, false);
                expect(automatic("1,1,15"), 1, 1, 15, true);
                expect(automatic("15,1,15"), 15, 1, 15, true);
            } else if (mode == 2 && bf16x2 && xmx) {
                expect(automatic(nullptr), 15, 15, 15, false);
                expect(automatic(""), 15, 15, 15, false);
                expect(automatic("7"), 7, 7, 7, false);
                expect(automatic("15"), 15, 15, 15, false);
                expect(automatic("6,3,7"), 6, 3, 7, true);
                expect(automatic("12,4,15"), 12, 4, 15, true);
                expect(resolve_spec_policy(2, true, false, 3, "", "6,3,7", bf16x2, xmx, "12,4,15"), 12, 4, 15, true);
                expect(resolve_spec_policy(2, true, false, 3, "", nullptr, bf16x2, xmx, "11"), 11, 11, 11, false);
            } else {
                expect(automatic(nullptr), 3, 3, 3, false);
                expect(automatic("7"), 3, 3, 3, false);
            }
        }
    }

    // A mode switch reuses the last start value as input, never as an explicit override.
    b70::muse::Quality quality;
    int k = 3;
    for (int mode : {1, 0, 2, 0}) {
        CHECK(quality.set(mode));
        const auto policy = resolve_spec_policy(int(quality.mode), true, false, k, nullptr, nullptr, true, true, nullptr);
        if (mode == 1) expect(policy, 6, 3, 15, true);
        else if (mode == 2) expect(policy, 15, 15, 15, false);
        else expect(policy, 3, 3, 3, false);
        k = policy.start;
    }
}

static void invalid_policies() {
    for (const char* bad : {"0", "16", "-1", "5,6,7", "6,3,5", "6,0,7", "6,3,16", "6,3,7x", "abc",
                            "7x", "6,3", "6,,7", "6,3,", "6,3,7,1", "7 ", "4294967302", "999999999999999999999"}) {
        // The constructor also runs this parser before loading a Lossless graph.
        rejects([&] { df::parse_bal_spec(bad); }, "B70_MUSE_BAL_SPEC");
        rejects([&] { resolve_spec_policy(1, true, false, 3, nullptr, bad, true, true); }, "B70_MUSE_BAL_SPEC");
        rejects([&] { df::parse_speed_spec(bad); }, "B70_MUSE_SPEED_SPEC");
        rejects([&] { resolve_spec_policy(2, true, false, 3, nullptr, nullptr, true, true, bad); }, "B70_MUSE_SPEED_SPEC");
    }
    for (const char* bad : {"0,3", "3,16", "4,7", "1,2", "3", "3,", "1,7x", "1,7,2", "abc"})
        rejects([&] { resolve_spec_policy(2, true, false, 6, bad, "7", true, true); }, "B70_MUSE_DEPTH_ADAPT");
    rejects([] { resolve_spec_policy(0, true, true, 6, "1,5", nullptr, false, false); }, "B70_MUSE_DEPTH_ADAPT");
    for (int k : {-1, 0, 16})
        rejects([&] { resolve_spec_policy(1, true, true, k, nullptr, "7", true, true); }, "--spec");
}

static void scratch_limits() {
    constexpr int capacity = std::max(df::embd, df::ff);
    static_assert(capacity == 19968 && df::features == 33280);
    CHECK(df::bf16x2_fits(df::embd, capacity));
    CHECK(df::bf16x2_fits(df::ff, capacity));
    CHECK(!df::bf16x2_fits(df::embd, 0));
    CHECK(!df::bf16x2_fits(capacity + 1, capacity));
    // Even a hypothetical wider FC that clears the Wave-24E kernel crossover cannot fit.
    CHECK(bf::choose_project_ks(8, df::ff, df::features, false) > 0);
    CHECK(!bf::choose_project_ks(8, df::ff, df::features, true));
    CHECK(!df::bf16x2_fits(df::features, capacity));
    for (int drafts = 1; drafts < 8; ++drafts) {
        for (int tp : {1, 2, 4}) {
            CHECK((bf::choose_project_ks(drafts, df::vocab / tp, df::embd, false) > 0) == (drafts >= 6));
            CHECK((bf::choose_gate_up_ks(drafts + 1, df::ff / tp, df::embd, false) > 0) == (tp == 1 && drafts >= 5));
        }
    }
    for (int drafts = 1; drafts < 8; ++drafts) {
        CHECK(bf::choose_project_ks(drafts, df::vocab, df::embd, true) == 0);
        CHECK(bf::choose_gate_up_ks(drafts + 1, df::ff, df::embd, true) == (drafts >= 5 ? 1 : 0));
        CHECK(bf::choose_gate_up_ks(drafts + 1, df::ff / 2, df::embd, true) == (drafts >= 6 ? 2 : 0));
        CHECK(bf::choose_gate_up_ks(drafts + 1, df::ff / 4, df::embd, true) == (drafts >= 4 ? 4 : 0));
    }
}

int main() {
    policies();
    invalid_policies();
    scratch_limits();
    std::printf("MUSE_W24G_DFLASH_OPT_CPU_PASS %d checks\n", checks);
}
