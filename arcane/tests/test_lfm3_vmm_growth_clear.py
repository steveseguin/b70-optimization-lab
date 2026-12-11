#!/usr/bin/env python3
"""Compile the exact LFM3 growth method against a host-only VMM stub."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
GRAPH = ENGINE / "src/models/lfm3_graph.hpp"
text = GRAPH.read_text()
begin = text.index("    void ensure_vmm_kv(int end_pos) {")
end = text.index("\n    }\n", begin) + len("\n    }")
program = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
using std::size_t;
constexpr size_t page = 2 * 1024 * 1024;
constexpr int planes = 22;
struct Pool {
    std::array<size_t, planes> mapped{};
    int fail = -1;
    long maps = 0, clears = 0, waits = 0;
    size_t cleared_bytes = 0;
    size_t ensure_committed(int s, size_t bytes, bool zero_new = true) {
        const size_t target = (bytes + page - 1) / page * page;
        if (target <= mapped[s]) return mapped[s];
        if (s == fail) throw std::runtime_error("test map failure");
        maps += (target - mapped[s]) / page;
        if (zero_new) {
            ++clears;
            ++waits;
            cleared_bytes += target - mapped[s];
        }
        return mapped[s] = target;
    }
};
struct Graph {
    Pool* vmm_kv = nullptr;
    int vmm_slots = planes, vmm_committed_pos = 0, max_ctx = 32768;
    size_t vmm_row_bytes = 0;
""" + text[begin:end] + r"""
};
int main(int argc, char** argv) {
    assert(argc == 4);
    const size_t row = std::strtoul(argv[1], nullptr, 10);
    const bool expected_clear = argv[2][0] == '1';
    const char mode = argv[3][0];
    Pool p;
    Graph g;
    g.vmm_row_bytes = row;
    if (mode == 's') {
        g.ensure_vmm_kv(1);
        assert(g.vmm_committed_pos == 0 && p.maps == 0);
        return 0;
    }
    g.vmm_kv = &p;
    const int rows = page / row;
    const int expected_operations = mode == 'r' || mode == 'f' ? 3 * planes : 2 * planes;
    g.ensure_vmm_kv(1);
    assert(g.vmm_committed_pos == rows);
    g.ensure_vmm_kv(rows);
    assert(p.maps == planes);
    if (mode == 'f') {
        p.fail = 5;
        try { g.ensure_vmm_kv(rows + 1); assert(false); }
        catch (const std::runtime_error&) {}
        assert(g.vmm_committed_pos == rows && p.maps == planes + 5);
        p.fail = -1;
    }
    g.ensure_vmm_kv(rows + 1);
    assert(g.vmm_committed_pos == 2 * rows && p.maps == 2 * planes);
    for (auto mapped : p.mapped) assert(mapped == 2 * page);
    if (mode == 'r' || mode == 'f') {
        p.mapped.fill(0);  // model the unchanged full-release reset
        g.vmm_committed_pos = 0;
        g.ensure_vmm_kv(1);
        assert(g.vmm_committed_pos == rows);
    }
    assert(p.maps == expected_operations);
    const auto clear_ops = expected_clear ? expected_operations : 0;
    assert(p.clears == clear_ops && p.waits == clear_ops);
    assert(p.cleared_bytes == page * clear_ops);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    cpp = Path(tmp) / "lfm3_growth.cpp"
    exe = Path(tmp) / "lfm3_growth"
    cpp.write_text(program)
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    flags = shlex.split(os.environ.get("CXXFLAGS", ""))
    subprocess.run([*cxx, "-std=c++20", "-DB70_HAS_L0_BCS_INTEROP",
                    "-Wall", "-Wextra", "-Werror", *flags, str(cpp), "-o", str(exe)], check=True)
    count = 0
    for setting in (None, "0", "true", "10", "1"):
        env = os.environ.copy()
        env.pop("B70_LFM3_SKIP_NEW_KV_CLEAR", None)
        if setting is not None:
            env["B70_LFM3_SKIP_NEW_KV_CLEAR"] = setting
        for row in ("512", "1024"):
            for mode in ("normal", "restart", "failure", "static"):
                subprocess.run([str(exe), row, "0" if setting == "1" else "1", mode],
                               env=env, check=True)
                count += 1
    subprocess.run([*cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    *flags, str(cpp), "-o", str(exe)], check=True)
    env = {**os.environ, "B70_LFM3_SKIP_NEW_KV_CLEAR": "1"}
    subprocess.run([str(exe), "1024", "0", "static"], env=env, check=True)
    print(f"{count} LFM3 VMM growth cases and one non-Level Zero stub case passed")
