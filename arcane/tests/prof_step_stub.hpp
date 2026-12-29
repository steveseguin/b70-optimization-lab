// SPDX-License-Identifier: MIT-0
#pragma once
// No-op doubles of runtime/prof_step.hpp for CPU tests that compile sections of a graph header without SYCL.
// They behave as the real scopes do with B70_PROF unset: nothing is submitted, waited for or printed.
#include <cstddef>

struct GraphProf {
    std::nullptr_t step = nullptr;
    bool in_prefill = false;
    explicit GraphProf(const char*) {}
    std::nullptr_t rank(int) const noexcept { return nullptr; }
    void report() {}
};
struct ProfStep {
    int tokens;
    ProfStep(GraphProf&, auto&, bool, int n) : tokens(n) {}
    ~ProfStep() {}
};
struct ProfSection {
    ProfSection(auto&, std::nullptr_t) {}
    ~ProfSection() {}
    void next(const char*, size_t = 0) {}
    void span(const char*) {}
    void sync(const char*) {}
    void host(const char*) {}
    void end() {}
};
