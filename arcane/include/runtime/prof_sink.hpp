// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/prof_sink.hpp — thread-local event sink that kernel launchers report to (no cost while no sink is set).
// Env-free, so kernel headers may include it. ProfAccum and ScopedProfSink, which install a sink when B70_PROF=1,
// live in runtime/device.hpp.

#include <cstring>
#include <sycl/sycl.hpp>

namespace b70 {

struct ProfAccum;   // runtime/device.hpp

struct ProfSubSink {
    ProfAccum* acc = nullptr;
    const char* label = nullptr;
    const char* sub_label = nullptr;
    double pending_bytes = 0.0;
    void (*add)(ProfAccum&, const char*, sycl::event, double) = nullptr;   // set together with acc
};

inline ProfSubSink& prof_sub_sink() {
    thread_local ProfSubSink s;
    return s;
}

inline void prof_set_sub_phase(const char* sub_lbl, double bytes) {
    auto& s = prof_sub_sink();
    if (s.acc && s.label && std::strcmp(s.label, "moe_ffn_xmx") == 0) {
        s.sub_label = sub_lbl;
        s.pending_bytes = bytes;
    }
}

inline sycl::event prof_emit(sycl::event ev) {
    auto& s = prof_sub_sink();
    if (s.acc) {
        double b = s.pending_bytes;
        s.pending_bytes = 0.0;
        s.add(*s.acc, s.sub_label ? s.sub_label : s.label, ev, b);
    }
    return ev;
}

} // namespace b70
