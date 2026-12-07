#include "../src/models/inkling2_spec_cost.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <string_view>

namespace {

constexpr double defaults[8] = {9.5, 13.9, 16.2, 17.5, 19.1, 20.3, 21.5, 22.6};

void expect(const char* setting, bool applied, std::initializer_list<double> prefix = {}) {
    double costs[8];
    std::copy_n(defaults, 8, costs);
    const bool result = b70::inkling_spec::apply_cost_override(setting, costs);
    assert(result == applied);

    double checked[8];
    std::copy_n(defaults, 8, checked);
    bool did_apply = false;
    bool rejected = false;
    try {
        did_apply = b70::inkling_spec::apply_checked_cost_override(setting, checked);
    } catch (const std::invalid_argument& error) {
        rejected = true;
        assert(std::string_view(error.what()).starts_with("INK_SPEC_COST"));
    }
    assert(rejected == (!applied && setting && *setting));
    assert(did_apply == applied);
    assert(std::equal(std::begin(checked), std::end(checked), std::begin(costs)));
    std::size_t i = 0;
    for (const double v : prefix) assert(costs[i++] == v);
    for (; i < 8; ++i) assert(costs[i] == defaults[i]);
}

}  // namespace

int main() {
    for (const char* invalid : std::array<const char*, 18>{
             nullptr, "", " ", "nan", "inf", "-inf", "0", "-0", "-1", "13ms",
             "1,2,garbage", "1,,2", "1,", ",1", "1,2,3,4,5,6,7,8,9", "1e999", "1e-999", "1e-310"}) {
        expect(invalid, false);
    }
    expect("11.5", true, {11.5});
    expect(" 11.5 \t, 1.5e1\t", true, {11.5, 15});
    expect("1,2,3,4,5,6,7,8", true, {1, 2, 3, 4, 5, 6, 7, 8});
    std::cout << "21 Inkling cost override cases passed (including attach-time validation)\n";
}
