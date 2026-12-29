// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/prof_step.hpp — the B70_PROF=1 step and section scopes of a model graph, on top of ProfAccum (device.hpp).
// With B70_PROF unset every scope is a test of one flag or one null pointer: no allocation, submission or wait.
// Diagnostics only: with it set, each step ends in a queue wait and span() adds barriers.

#include "device.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>

namespace b70 {

// The two reports of a graph, [B70_PROF:<family>_prefill] and [B70_PROF:<family>_decode]. Card 0 only.
struct GraphProf {
    ProfAccum prefill, decode;
    ProfAccum* step = nullptr;   // of the running step
    bool in_prefill = false;     // profiler-only prefill hint; does not affect TP wire selection

    explicit GraphProf(const std::string& family) : prefill(family + "_prefill"), decode(family + "_decode") {}
    ProfAccum* rank(int r) const noexcept { return r == 0 ? step : nullptr; }
    // Print what was collected since the last report. An accumulator without steps prints nothing.
    void report() {
        for (ProfAccum* a : {&prefill, &decode}) {
            if (!a->on) continue;
            a->report(stderr);
            a->reset_all();
        }
    }
};

// One prompt chunk or one decode step. A step opened inside another one belongs to the outer step.
struct ProfStep {
    GraphProf& prof;
    sycl::queue& q;
    ProfAccum* acc = nullptr;
    int tokens = 0;
    int uncaught = 0;
    double t0 = 0.0;

    ProfStep(GraphProf& p, sycl::queue& queue, bool is_prefill, int n) : prof(p), q(queue), tokens(n) {
        ProfAccum& a = is_prefill ? p.prefill : p.decode;
        if (!a.on || p.step) return;
        acc = p.step = &a;
        uncaught = std::uncaught_exceptions();
        t0 = now_s();
    }
    ~ProfStep() {
        if (!acc) return;
        prof.step = nullptr;
        if (std::uncaught_exceptions() != uncaught || (tokens <= 0 && acc->pending.empty())) {
            acc->pending.clear();
            return;
        }
        try {
            q.wait();
            acc->collect((now_s() - t0) * 1e3, tokens);
        } catch (...) {
            acc->pending.clear();
        }
    }
    ProfStep(const ProfStep&) = delete;
    ProfStep& operator=(const ProfStep&) = delete;
};

// Consecutive sections of a step on one in-order queue; each one ends where the next begins. acc may be null.
struct ProfSection {
    enum class Kind : uint8_t { None, ElapsedSpan, TpSync, HostWall };
    sycl::queue& q;
    ProfAccum* const acc;
    std::optional<ScopedProfSink> sink;
    std::optional<sycl::event> first;
    const char* label = nullptr;
    Kind kind = Kind::None;
    double host_t0 = 0.0;

    ProfSection(sycl::queue& queue, ProfAccum* a) : q(queue), acc(a) {}
    // For launchers that report their events through prof_emit.
    void next(const char* name, size_t bytes = 0) {
        if (!acc) return;
        end();
        sink.emplace(acc, name, double(bytes));
    }
    // Elapsed GPU barrier interval for kernels that do not emit events; kept separate from busy/launch counts.
    void span(const char* name) {
        if (!acc) return;
        end();
        label = name;
        kind = Kind::ElapsedSpan;
        first = q.ext_oneapi_submit_barrier();
    }
    // Collective/TP synchronization span booked into tp_sync (not busy, not a kernel launch bucket).
    void sync(const char* name) {
        if (!acc) return;
        end();
        label = name;
        kind = Kind::TpSync;
        first = q.ext_oneapi_submit_barrier();
    }
    // Host wall-clock interval (e.g. sampling that performs CPU work and/or synchronous memcpy waits).
    void host(const char* name) {
        if (!acc) return;
        end();
        label = name;
        kind = Kind::HostWall;
        host_t0 = now_s();
    }
    void end() {
        if (!acc) return;
        sink.reset();
        if (kind == Kind::HostWall) {
            acc->add_host(label, (now_s() - host_t0) * 1e3);
            kind = Kind::None;
            return;
        }
        if (!first) {
            kind = Kind::None;
            return;
        }
        sycl::event last = q.ext_oneapi_submit_barrier();
        if (kind == Kind::TpSync) acc->add_sync_pair(label, *first, std::move(last), 0.0, false);
        else                      acc->add_elapsed_span(label, *first, std::move(last));
        first.reset();
        kind = Kind::None;
    }
    ~ProfSection() {
        try { end(); } catch (...) {}
    }
    ProfSection(const ProfSection&) = delete;
    ProfSection& operator=(const ProfSection&) = delete;
};

} // namespace b70
