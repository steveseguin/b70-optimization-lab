#!/usr/bin/env python3
"""Exercise the production PLE placement code on a host without SYCL."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

GRAPH = Path(__file__).resolve().parents[1] / "src/models/qwen4_graph.hpp"
HARNESS = r"""
using namespace b70;
using Rows = std::vector<uint32_t>;
using Budgets = std::vector<size_t>;

bool feasible(const Rows& rows, const Budgets& available, size_t scratch, size_t chunk) {
    Budgets bytes(available.size()), segs(available.size());
    auto enumerate = [&](auto&& self, size_t h) -> bool {
        if (h == rows.size()) return true;
        const size_t count = (rows[h] + chunk - 1) / chunk;
        for (size_t r = 0; r < bytes.size(); ++r) {
            if (bytes[r] + rows[h] + scratch > available[r] || segs[r] + count > 64) continue;
            bytes[r] += rows[h];
            segs[r] += count;
            if (self(self, h + 1)) return true;
            segs[r] -= count;
            bytes[r] -= rows[h];
        }
        return false;
    };
    return enumerate(enumerate, 0);
}

void same(const PleVramPlan& a, const PleVramPlan& b) {
    assert(a.heads_resident == b.heads_resident && a.heads_total == b.heads_total);
    assert(a.full_need_max == b.full_need_max && a.table_bytes == b.table_bytes);
    assert(a.need_bytes == b.need_bytes && a.segs.size() == b.segs.size());
    for (size_t i = 0; i < a.segs.size(); ++i) {
        const auto& x = a.segs[i];
        const auto& y = b.segs[i];
        assert(std::tie(x.row_lo, x.row_hi, x.head, x.rank, x.local) ==
               std::tie(y.row_lo, y.row_hi, y.head, y.rank, y.local));
    }
}

bool check(const Rows& rows, const Budgets& available, size_t scratch, size_t chunk) {
    Rows offsets;
    uint32_t end = 0;
    for (uint32_t count : rows) { offsets.push_back(end); end += count; }
    Budgets byte_budgets = available;
    for (auto& b : byte_budgets) b *= 2;
    const auto greedy = ple_vram_plan(offsets, rows, rows.size(), 2, end, byte_budgets, 2*chunk, 2*scratch);
    const auto full = ple_vram_plan(offsets, rows, rows.size(), 2, end, byte_budgets, 2*chunk, 2*scratch, true);
    assert(full.full() == feasible(rows, available, scratch, chunk));
    if (!full.full() || greedy.full()) same(full, greedy);
    if (full.full()) {
        Budgets bytes(available.size()), segments(available.size());
        std::vector<int> owners(rows.size(), -1);
        std::vector<uint32_t> covered(rows.size(), 0);
        uint32_t next = 0;
        for (const auto& seg : full.segs) {
            const size_t h = seg.head, r = seg.rank;
            assert(h < rows.size() && r < available.size());
            assert(seg.row_lo == next && seg.row_hi > seg.row_lo);
            assert(seg.row_lo >= offsets[h] && seg.row_hi <= offsets[h] + rows[h]);
            const size_t count = seg.row_hi - seg.row_lo;
            assert(count <= chunk && seg.local == static_cast<int>(segments[r]++));
            assert(segments[r] <= 64);
            if (owners[h] >= 0) assert(owners[h] == seg.rank);
            owners[h] = seg.rank;
            covered[h] += count;
            bytes[r] += count * 2;
            assert(ple_vram_find(full.segs, seg.row_lo) == &seg);
            assert(ple_vram_find(full.segs, seg.row_hi - 1) == &seg);
            assert((ple_vram_code(seg, seg.row_hi - 1) >> PLE_VRAM_LOCAL_BITS) ==
                   static_cast<uint32_t>(seg.local));
            next = seg.row_hi;
        }
        assert(next == end && covered == rows && bytes == full.table_bytes);
        assert(!ple_vram_find(full.segs, end));
        for (size_t r = 0; r < bytes.size(); ++r) {
            assert(full.need_bytes[r] == (bytes[r] ? bytes[r] + scratch*2 : 0));
            assert(full.need_bytes[r] <= available[r]*2);
        }
    }
    return full.full() && !greedy.full();
}

int main() {
    assert(check({3,4,4,5}, {9,9}, 1, 8));
    assert(!check({3,4,4,5}, {9,8}, 1, 8));
    assert(!check({65,1,1}, {100,100}, 1, 1));  // segment limit, not byte capacity
    assert(check({24,32,32,40}, {130,130}, 1, 1)); // 64 segments per rank
    assert(!check(Rows(16, 10), {44,44,44,44}, 4, 3));
    const Rows off{0,3,7,20}, rows{3,4,4,5};
    same(ple_vram_plan(off, rows, 4, 2, 16, {18,18}, 16, 2),
         ple_vram_plan(off, rows, 4, 2, 16, {18,18}, 16, 2, true));

    std::mt19937 rng(2308);
    int rescued = 0;
    constexpr int trials = 4000;
    for (int i = 0; i < trials; ++i) {
        Rows shape(3 + rng()%7);
        for (auto& n : shape) n = 1 + rng()%45;
        Budgets budgets(2 + rng()%3);
        for (auto& b : budgets) b = 20 + rng()%110;
        const size_t scratch = rng()%8, chunk = 1 + rng()%12;
        rescued += check(shape, budgets, scratch, chunk);
    }
    assert(rescued > 0);
    std::cout << trials << " oracle cases; " << rescued << " greedy misses recovered\n";
}
"""

def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else GRAPH).read_text()
    start = src.index("inline constexpr uint32_t PLE_VRAM_LOCAL_BITS")
    end = src.index("// out[k] = raw row codes[k]", start)
    prelude = """#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <tuple>
#include <vector>
"""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "test.cpp"
        binary = Path(tmp) / "test"
        source.write_text(prelude + "namespace b70 {\n" + src[start:end] + "}\n" + HARNESS)
        flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"] if os.getenv("SANITIZE") == "1" else []
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall",
                        "-Wextra", "-Werror", *flags, source, "-o", binary], check=True)
        subprocess.run([binary], check=True)

if __name__ == "__main__":
    main()
