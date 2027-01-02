#!/usr/bin/env python3
"""LFM3 full VMM reset ordering with the real reset code and a fake queue/driver."""
import os
from pathlib import Path
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>
POLICY
using namespace b70;

constexpr int ZE_RESULT_SUCCESS = 0;
namespace vmm_detail {
void check(int rc, const char* op) { if (rc) throw std::runtime_error(op); }
size_t round_up(size_t n, size_t a) { return (n+a-1)/a*a; }
}

struct Queue {
    int clears = 0, waits = 0;
    bool dirty = false, fail = false;
    void memset(float*, int, size_t) { ++clears; dirty = true; }
    void wait_and_throw() { ++waits; if (fail) throw std::runtime_error("drain"); dirty = false; }
};
struct Driver {
    Queue* queue = nullptr;
    int fail_after = -1;
    std::vector<size_t> unmapped;
    int zeVirtualMemUnmap_fn(int, size_t address, size_t) {
        assert(!queue->dirty);
        if (int(unmapped.size()) == fail_after) return 1;
        unmapped.push_back(address);
        return 0;
    }
};
struct State {
    struct { int ctx = 0; size_t page = 1; } native;
    Queue& queue;
    Driver api;
    std::vector<std::vector<size_t>> slots;
    std::vector<size_t> free;
    mutable std::mutex mutex;
    bool rollback_failed = false;
    explicit State(Queue& q) : queue(q) { api.queue = &q; }
LOCK
    size_t addr(size_t slot, size_t row) const { return 256*slot+row; }
UNMAP
};
struct Pool {
    State s;
    explicit Pool(Queue& q) : s(q) {}
    State& state() { return s; }
    size_t page_size() { return s.native.page; }
    size_t committed_bytes(int slot) const { return s.slots.at(slot).size() * s.native.page; }
    size_t total_committed_bytes() const {
        size_t total = 0;
        for (const auto& slot : s.slots) total += slot.size() * s.native.page;
        return total;
    }
    size_t free_pool_bytes() const { return s.free.size() * s.native.page; }
    size_t total_physical_allocated_bytes() const { return total_committed_bytes() + free_pool_bytes(); }
    size_t physical_create_count() const { return total_physical_allocated_bytes() / s.native.page; }
RELEASE
};
struct Device { Queue q; };
struct Base { virtual void reset() = 0; };
struct Graph : Base {
    struct Layer { float* conv_state; };
    Device* dev;
    float conv = 1;
    std::vector<Layer> layers{{&conv}, {nullptr}, {&conv}};
    struct { int n_embd = 2; } cfg;
    Pool* vmm_kv;
    int vmm_slots, cur_pos = 17, vmm_committed_pos = 23;
    int max_ctx = 32768;
    size_t vmm_row_bytes = 1;
    bool vmm_healthy_ = true;
    int d_conv() const noexcept { return 6; }
    struct { void on_reset() {} } hc;
    std::vector<int32_t> lookup_hist_;
    struct { void clear() {} } lookup_;
    bool seq_had_picture_ = true;  // Wave-16P picture state; reset() must clear it.
    size_t last_cut_len_ = 7;      // Wave-#817 pre-<think> cut state; reset() must clear it.
    Graph(Device& d, Pool* p, int n) : dev(&d), vmm_kv(p), vmm_slots(n) {}
RESET
};

int main(int argc, char**) {
    const bool batched = argc == 2;
    for (int scenario : {0, 1, 2, 3, 4, 5, 6}) {
        Device dev;
        Pool pool(dev.q);
        const bool disabled = scenario == 5;
        if (!disabled) {
            pool.s.slots.resize(22);
            if (scenario != 0) for (size_t s = 0; s < 22; ++s) {
                if (scenario == 1 || s % 2 == 0)
                    pool.s.slots[s] = {pool.s.addr(s, 0), pool.s.addr(s, 1)};
            }
        }
        const auto original = pool.s.slots;
        if (scenario == 3) dev.q.fail = true;
        if (scenario == 4) pool.s.api.fail_after = 3;
        pool.s.rollback_failed = scenario == 6;
        Graph graph(dev, disabled ? nullptr : &pool, int(original.size()));
        bool threw = false;
        try { graph.reset(); } catch (const std::exception&) { threw = true; }
        assert(graph.cur_pos == 0);
        assert(!graph.seq_had_picture_);
        assert(graph.last_cut_len_ == 0);
        assert(dev.q.clears == 2);
        assert(threw == (scenario == 3 || scenario == 4 || scenario == 6));
        size_t drained = 0, old_waits = 1;
        auto remain = original;
        if (scenario != 3 && scenario != 6) for (size_t slot = 0; slot < original.size(); ++slot) {
            if (remain[slot].empty()) continue;
            ++old_waits;
            while (!remain[slot].empty() && !(scenario == 4 && drained == 3)) {
                assert(pool.s.api.unmapped.at(drained) == remain[slot].back());
                assert(pool.s.free.at(drained) == remain[slot].back());
                remain[slot].pop_back();
                ++drained;
            }
            if (scenario == 4 && drained == 3) break;
        }
        assert(pool.s.slots == remain);
        assert(pool.s.free.size() == drained && pool.s.api.unmapped.size() == drained);
        assert(dev.q.waits == int(batched ? 1 : old_waits));
        assert(dev.q.dirty == (scenario == 3));
        assert(graph.vmm_committed_pos == (disabled ? 23 : 0));
        assert(graph.vmm_healthy_ == !threw);
        if (scenario == 3 || scenario == 4) {
            dev.q.fail = false;
            pool.s.api.fail_after = -1;
            graph.reset();
            assert(graph.vmm_healthy_);
            for (auto& slot : pool.s.slots) assert(slot.empty());
            assert(pool.s.free.size() == 22);
        }
    }
    std::cout << "7 LFM3 reset cases passed (" << (batched ? "single drain" : "legacy") << ")\n";
}
"""


def extract(text, begin, end):
    pos = text.index(begin)
    return text[pos:text.index(end, pos)]


def main():
    vmm = (ENGINE / "include/runtime/xe2_vmm_kv.hpp").read_text()
    graph = (ENGINE / "src/models/lfm3_graph.hpp").read_text()
    cpp = HARNESS.replace("UNMAP", extract(vmm, "        void unmap_to(", "        size_t trim("))
    cpp = cpp.replace("POLICY", next(line for line in graph.splitlines() if "lfm3_vmm_keep_227.hpp" in line))
    lock = extract(vmm, "        auto lock() const", "        State(sycl::queue")
    if "        void require_available()" in vmm:
        lock = extract(vmm, "        void require_available()", "        State(sycl::queue")
    cpp = cpp.replace("LOCK", lock)
    cpp = cpp.replace("RELEASE", extract(vmm, "    size_t release_slot(", "    size_t shrink_free_pool("))
    cpp = cpp.replace("RESET", extract(graph, "    void reset() override {", "    int current_pos()"))
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "test.cpp", Path(tmp) / "test"
        src.write_text(cpp)
        flags = []
        if os.getenv("SANITIZE") == "1":
            flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
        subprocess.run(
            [os.getenv("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-DB70_HAS_L0_BCS_INTEROP", f"-I{ENGINE / 'src/models'}", *flags, str(src), "-o", str(exe)],
            check=True,
        )
        for toggle in (None, "0", "true", "1"):
            env = dict(os.environ)
            env.pop("B70_LFM3_BATCH_VMM_RESET", None)
            env["B70_LFM3_KEEP_FIRST_KV_PAGE"] = "0"
            env["B70_LFM3_VMM_STATS"] = "0"
            if toggle is not None:
                env["B70_LFM3_BATCH_VMM_RESET"] = toggle
            subprocess.run([str(exe), *(["batched"] if toggle != "0" else [])], env=env, check=True)


if __name__ == "__main__":
    main()
