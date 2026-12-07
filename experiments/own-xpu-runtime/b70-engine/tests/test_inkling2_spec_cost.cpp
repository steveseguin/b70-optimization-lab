#include "../src/models/inkling2_spec_cost.hpp"

#include <array>
#include <cassert>
#include <iostream>

namespace {

constexpr double defaults[8] = {9.5, 13.9, 16.2, 17.5, 19.1, 20.3, 21.5, 22.6};

void expect(const char* setting, bool applied, std::initializer_list<double> prefix = {}) {
    double costs[8];
    std::copy_n(defaults, 8, costs);
    const bool result = b70::inkling_spec::apply_cost_override(setting, costs);
    assert(result == applied);
    std::size_t i = 0;
    for (const double v : prefix) assert(costs[i++] == v);
    for (; i < 8; ++i) assert(costs[i] == defaults[i]);
}

}  // namespace

int main() {
    for (const char* invalid : std::array<const char*, 17>{
             nullptr, "", " ", "nan", "inf", "-inf", "0", "-0", "-1", "13ms",
             "1,2,garbage", "1,,2", "1,", ",1", "1,2,3,4,5,6,7,8,9", "1e999", "1e-999"}) {
        expect(invalid, false);
    }
    expect("11.5", true, {11.5});
    expect(" 11.5 \t, 1.5e1\t", true, {11.5, 15});
    expect("1,2,3,4,5,6,7,8", true, {1, 2, 3, 4, 5, 6, 7, 8});
    std::cout << "20 Inkling cost override cases passed\n";
}
