// CPU-only regression for the post-draft verifier ceiling. This does not run
// the DeepSeek graph or establish GPU token parity.
#include "../src/models/deepseek41_verify_width.hpp"

#include <cassert>
#include <iostream>

int main() {
    using namespace b70::dsv41_verify_width;
    unsigned cases = 0;
    for (int depth = 1; depth <= 5; ++depth) {
        assert(parse_cap(nullptr, depth) == depth);
        ++cases;
        for (int wanted = 1; wanted <= 9; ++wanted) {
            const char arg[] = {static_cast<char>('0' + wanted), 0};
            if (wanted > depth) {
                bool rejected = false;
                try { (void)parse_cap(arg, depth); }
                catch (const std::invalid_argument&) { rejected = true; }
                assert(rejected);
                ++cases;
                continue;
            }
            const int verify_cap = parse_cap(arg, depth);
            for (int budget = 0; budget <= depth; ++budget) {
                for (int produced = 0; produced <= budget; ++produced) {
                    const int kept = limit_proposals(produced, verify_cap);
                    assert(kept == (produced < wanted ? produced : wanted));
                    assert(kept >= 0 && kept <= produced && kept <= budget);
                    assert(limit_proposals(produced, parse_cap(nullptr, depth)) == produced);
                    ++cases;
                }
            }
        }
    }
    for (const char* bad : {"", "0", " 3", "3 ", "+3", "-3", "3.0", "3x", "03", "123456789999"}) {
        bool rejected = false;
        try { (void)parse_cap(bad, 5); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
        ++cases;
    }
    std::cout << "DeepSeek41 DSpark verify cap: " << cases << " CPU cases passed\n";
}
