// test_vram_cap_cpu.cpp — B70_VRAM_CAP_MIB, host only (no SYCL, no GPU).
//
// Runs the production parser, precedence and arithmetic: device.hpp's SYCL-free part (parse_vram_cap_mib, the compute_*
// formulas behind DeviceContext, the rank-order apply helpers) and dsv41_ep.hpp (parse_dsv41_vram_cap_mib,
// resolve_dsv41_vram_caps). FakeDevice stands in for DeviceContext and calls the same formulas.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY=1
//       -Iarcane/include/runtime arcane/tests/test_vram_cap_cpu.cpp -o test_vram_cap_cpu -pthread
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "device.hpp"
#include "dsv41_ep.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using V = std::vector<uint32_t>;
constexpr size_t MiB = size_t{1} << 20;
constexpr size_t kMax = std::numeric_limits<size_t>::max();
constexpr size_t kHw = 32640 * MiB, kReserve = 512 * MiB;

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

// Throws std::invalid_argument whose message contains every `needle`.
template <class F>
bool rejects(F&& f, std::vector<std::string> needles) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        for (const auto& n : needles)
            if (std::string(e.what()).find(n) == std::string::npos) return false;
        return true;
    } catch (...) {
    }
    return false;
}

struct FakeDevice {
    int card_idx = 0;
    size_t hw = kHw, cap = 0, used = 0, reserve = kReserve;
    int sets = 0;
    void set_vram_cap_mib(uint32_t mib) { cap = b70::compute_vram_cap_bytes(mib, hw); ++sets; }
    size_t total() const { return b70::compute_total_mem(hw, cap); }
    size_t limit() const { return b70::compute_vram_limit(total(), reserve); }
    size_t vmm_reserve() const { return b70::compute_vmm_reserve_bytes(hw, limit()); }
    size_t free(size_t hw_free, size_t extra = 0) const {
        return b70::compute_effective_free_mem(hw_free, cap, used, extra);
    }
};

void test_parse() {
    using b70::parse_vram_cap_mib;
    for (size_t n : {size_t{0}, size_t{1}, size_t{4}, size_t{8}, size_t{9}, size_t{99}})
        check(parse_vram_cap_mib(nullptr, n).empty() && parse_vram_cap_mib("", n).empty(), "unset/empty, any rank count");
    check(parse_vram_cap_mib("16384", 1) == V{16384}, "one rank");
    check(parse_vram_cap_mib("16384", 6) == V(6, 16384), "single value expands");
    check(parse_vram_cap_mib("1", 8) == V(8, 1), "eight ranks");
    check(parse_vram_cap_mib("32768,24576,16384,12288", 4) == V{32768, 24576, 16384, 12288}, "per rank, in order");
    check(b70::kMaxVramCapMib == (1u << 24) && parse_vram_cap_mib("16777216", 2) == V(2, 1u << 24), "largest cap");
    check(parse_vram_cap_mib("0016384", 1) == V{16384}, "leading zeros are digits");

    for (const char* bad : {"0", "00", "16777217", "4294967296", "99999999999999999999999", "+16384", "-1", "-16384", " ",
                            " 16384", "16384 ", "16384\n", "\t16384", "16384MiB", "16k", "abc", "0x4000", "1e4", "16384.5",
                            ",", ",,", "16384,", ",16384", "16384,,16384", "16384, 16384", "16384,0", "16384;16384",
                            "16384,16384,", "16384,16384,x"})
        for (size_t n : {size_t{1}, size_t{2}})
            check(rejects([&] { (void)parse_vram_cap_mib(bad, n); }, {"B70_VRAM_CAP_MIB: "}),
                  std::string("rejects '") + bad + "' for " + std::to_string(n));
    check(rejects([] { (void)parse_vram_cap_mib("16384,0", 2); }, {"'0' is not a MiB count in [1, 16777216]"}), "names the token");
    check(rejects([] { (void)parse_vram_cap_mib("1,2", 4); }, {"B70_VRAM_CAP_MIB: 2 values for 4 ranks (give 1 or 4)"}), "too few");
    check(rejects([] { (void)parse_vram_cap_mib("1,2,3", 2); }, {"3 values for 2 ranks"}), "too many");
    check(rejects([] { (void)parse_vram_cap_mib("1,2", 1); }, {"2 values for 1 ranks"}), "a list for one rank");
    check(rejects([] { (void)parse_vram_cap_mib("1", 0); }, {"rank count outside [1, 8]"}), "zero ranks");
    check(rejects([] { (void)parse_vram_cap_mib("1", 9); }, {"rank count outside [1, 8]"}), "nine ranks");
    check(rejects([] { (void)parse_vram_cap_mib("x", 1, "OTHER_CAP"); }, {"OTHER_CAP: 'x'"}), "custom variable name");
}

void test_formulas() {
    using namespace b70;
    check(compute_vram_cap_bytes(0, kHw) == 0, "0 clears the cap");
    check(compute_vram_cap_bytes(16384, kHw) == 16384 * MiB, "cap below the hardware");
    check(compute_vram_cap_bytes(32639, kHw) == 32639 * MiB, "one MiB below the hardware");
    check(compute_vram_cap_bytes(32640, kHw) == 0, "cap equal to the hardware is no cap");
    check(compute_vram_cap_bytes(kMaxVramCapMib, kHw) == 0, "cap above the hardware is no cap");
    check(compute_total_mem(kHw, 0) == kHw && compute_total_mem(kHw, 16384 * MiB) == 16384 * MiB &&
              compute_total_mem(kHw, kHw) == kHw && compute_total_mem(kHw, kHw + 1) == kHw, "total_mem");

    check(compute_vram_limit(kHw, kReserve) == kHw - kReserve, "limit keeps the reserve");
    check(compute_vram_limit(513 * MiB, kReserve) == MiB, "limit just above the reserve");
    check(compute_vram_limit(kReserve, kReserve) == 0 && compute_vram_limit(256 * MiB, kReserve) == 0,
          "a card no larger than the reserve allows nothing");
    check(vram_alloc_fits(0, 0, 0) && !vram_alloc_fits(0, 0, 1), "a zero limit is a limit");
    check(vram_alloc_fits(100, 60, 40) && !vram_alloc_fits(100, 60, 41) && !vram_alloc_fits(100, 101, 0), "alloc boundary");
    check(!vram_alloc_fits(100, 60, kMax) && !vram_alloc_fits(100, kMax, 60), "alloc check does not wrap");

    check(compute_vmm_reserve_bytes(kHw, kHw - kReserve) == kReserve, "no cap: the plain reserve");
    check(compute_vmm_reserve_bytes(kHw, kHw) == 0, "no cap and B70_MEM_RESERVE_MB=0: no reserve");
    check(compute_vmm_reserve_bytes(kHw, 0) == kHw, "a zero limit reserves the whole card");

    check(compute_effective_free_mem(30000 * MiB, 0, 5 * MiB, 7 * MiB) == 30000 * MiB, "no cap: hardware value");
    check(compute_effective_free_mem(kMax, 0, kMax, kMax) == kMax, "no cap ignores tracking");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, 6000 * MiB) == 10384 * MiB, "cap less tracked use");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, 6000 * MiB, 384 * MiB) == 10000 * MiB, "extra_tracked");
    check(compute_effective_free_mem(100 * MiB, 16384 * MiB, 0) == 100 * MiB, "never above the hardware value");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, 16384 * MiB) == 0, "full");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, 16000 * MiB, 385 * MiB) == 0, "over the cap");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, MiB, kMax) == 0, "extra_tracked overflow saturates");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, kMax, kMax) == 0, "both at the maximum");
    check(compute_effective_free_mem(30000 * MiB, 16384 * MiB, kMax, 1) == 0, "wrap to exactly 0 saturates");
}

// What VmmKvPool::create_pages admits: hw_free - reserve. The hardware use may grow to exactly cap - reserve.
void test_vmm_reserve() {
    FakeDevice d;
    for (uint32_t cap : {0u, 12288u, 16384u, 24576u, 32640u}) {
        for (size_t reserve : {size_t{0}, 256 * MiB, kReserve, 2048 * MiB}) {
            d.reserve = reserve;
            d.set_vram_cap_mib(cap);
            const size_t used = 9000 * MiB, hw_free = kHw - used;
            const size_t admitted = hw_free > d.vmm_reserve() ? hw_free - d.vmm_reserve() : 0;
            check(used + admitted == d.total() - reserve, "VMM fills exactly to the capped limit: cap " +
                  std::to_string(cap) + " reserve " + std::to_string(reserve / MiB));
            // A planner on effective_free_mem subtracts the plain reserve and reaches the same bytes.
            d.used = used;
            check(d.free(hw_free) - (d.total() - d.limit()) == admitted, "planner and VMM agree");
            // Subtracting the VMM reserve from an effective value would count the capped-off part twice.
            if (d.cap) check(d.vmm_reserve() - (d.total() - d.limit()) == kHw - d.cap, "the difference is the capped-off part");
            d.used = 0;
        }
    }
    d.reserve = kReserve;
    d.set_vram_cap_mib(400);
    check(d.limit() == 0 && d.vmm_reserve() == kHw, "cap below the reserve: no VMM page either");
}

void test_rank_order() {
    const auto open = [] {
        std::vector<FakeDevice> v(3);   // --cards 5,0,3
        v[0].card_idx = 5; v[1].card_idx = 0; v[2].card_idx = 3;
        return v;
    };
    const char* const env = "B70_VRAM_CAP_MIB";
    ::unsetenv(env);
    auto d = open();
    check(b70::apply_vram_caps_from_env(d).empty() && !d[0].sets && !d[1].sets && !d[2].sets, "unset leaves the devices alone");
    ::setenv(env, "", 1);
    check(b70::apply_vram_caps_from_env(d).empty() && b70::apply_vram_cap_from_env(d[0], 0, 1) == 0 && !d[0].sets, "empty too");

    ::setenv(env, "12288,16384,24576", 1);
    check(b70::apply_vram_caps_from_env(d) == V{12288, 16384, 24576}, "returns the caps");
    check(d[0].cap == 12288 * MiB && d[1].cap == 16384 * MiB && d[2].cap == 24576 * MiB, "indexed by rank, not by card");
    auto one = open();
    for (size_t r = 0; r < 3; ++r) check(b70::apply_vram_cap_from_env(one[r], r, 3) == (V{12288, 16384, 24576})[r], "per-rank form");
    check(one[0].cap == d[0].cap && one[1].cap == d[1].cap && one[2].cap == d[2].cap, "both forms agree");
    auto bad = open();
    check(rejects([&] { (void)b70::apply_vram_cap_from_env(bad[0], 0, 1); }, {"3 values for 1 ranks"}) && !bad[0].sets,
          "a list is rejected on one card");

    ::setenv(env, "16384", 1);
    d = open();
    b70::apply_vram_caps_from_env(d);
    check(d[0].cap == 16384 * MiB && d[2].cap == 16384 * MiB, "one value for every rank");
    ::setenv(env, "16384,oops,16384", 1);
    check(rejects([&] { (void)b70::apply_vram_caps_from_env(bad); }, {"B70_VRAM_CAP_MIB: 'oops'"}) &&
              !bad[0].sets && !bad[1].sets, "a bad list changes no device");
    ::unsetenv(env);
    ::setenv("OTHER_CAP", "8192", 1);
    check(b70::apply_vram_caps_from_env(bad, "OTHER_CAP") == V(3, 8192), "custom variable");
    ::unsetenv("OTHER_CAP");
    bool threw = false;
    try { b70::apply_vram_caps(bad, V{1, 2}); } catch (const std::logic_error&) { threw = true; }
    check(threw, "apply_vram_caps count mismatch");
}

void test_dsv41() {
    namespace ep = b70::dsv41_ep;
    // The constructor's sequence: parse the DeepSeek variable, then resolve against the raw universal one.
    const auto resolve = [](const char* dsv41, const char* universal, int n) {
        return ep::resolve_dsv41_vram_caps(ep::parse_dsv41_vram_cap_mib(dsv41, n), universal, n);
    };
    check(ep::parse_dsv41_vram_cap_mib("12288", 6) == V(6, 12288), "delegates");
    check(rejects([] { (void)ep::parse_dsv41_vram_cap_mib("1,2", 4); },
                  {"B70_DSV41_VRAM_CAP_MIB: 2 values for 4 ranks (give 1 or 4)"}) &&
              rejects([] { (void)ep::parse_dsv41_vram_cap_mib("0", 4); },
                      {"B70_DSV41_VRAM_CAP_MIB: '0' is not a MiB count in [1, 16777216]"}) &&
              rejects([] { (void)ep::parse_dsv41_vram_cap_mib("1", -1); },
                      {"B70_DSV41_VRAM_CAP_MIB: rank count outside [1, 8]"}), "Wave-22W messages unchanged");

    auto c = resolve(nullptr, nullptr, 6);
    check(c.mib.empty() && !c.from_universal && !c.overrides, "neither set");
    c = resolve("", "", 99);
    check(c.mib.empty() && !c.from_universal && !c.overrides, "both empty");
    c = resolve("", "16384", 6);
    check(c.mib == V(6, 16384) && c.from_universal && !c.overrides, "universal alone");
    c = resolve("12288", nullptr, 6);
    check(c.mib == V(6, 12288) && !c.from_universal && !c.overrides, "DeepSeek alone");
    c = resolve("12288,24576", "16384", 2);
    check(c.mib == V{12288, 24576} && !c.from_universal && c.overrides, "DeepSeek wins over the universal cap");
    c = resolve("16384", "16384", 2);
    check(c.mib == V(2, 16384) && c.overrides, "equal values still report the override");

    check(rejects([&] { (void)resolve("12288", "16384,", 2); }, {"B70_VRAM_CAP_MIB: ''"}), "the overridden variable is validated");
    check(rejects([&] { (void)resolve("12288", "1,2,3", 2); }, {"B70_VRAM_CAP_MIB: 3 values for 2 ranks"}), "its count too");
    check(rejects([&] { (void)resolve("12288x", "16384", 2); }, {"B70_DSV41_VRAM_CAP_MIB: '12288x'"}), "bad DeepSeek value is no fallback");
    check(rejects([&] { (void)resolve("bad", "worse", 2); }, {"B70_DSV41_VRAM_CAP_MIB"}), "both bad");
    check(rejects([&] { (void)resolve(nullptr, "16384", 9); }, {"rank count outside"}), "nine ranks");
}

}  // namespace

int main() {
    test_parse();
    test_formulas();
    test_vmm_reserve();
    test_rank_order();
    test_dsv41();
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
