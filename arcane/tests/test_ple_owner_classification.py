"""CPU lifecycle test of Qwen4's opt-in all-owner PLE gather."""
import os
from pathlib import Path
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
SOURCE = ENGINE / "src/models/qwen4_graph.hpp"
HARNESS = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace sycl {
struct queue {
    std::vector<std::function<void()>> pending;
    int fail_copy = 0, copies = 0, gathers = 0;
    bool fail_wait = false;
    void memcpy(void* dst, const void* src, size_t bytes) {
        if (++copies == fail_copy) throw std::runtime_error("copy submit failed");
        pending.push_back([=] { std::memcpy(dst, src, bytes); });
    }
    void wait() {
        for (auto& f : pending) f();
        pending.clear();
    }
    void wait_and_throw() {
        wait();
        if (fail_wait) throw std::runtime_error("queue wait failed");
    }
};
}

static bool env_flag(const char* key, bool default_value) {
    const char* value = std::getenv(key);
    return value ? std::string(value) == "1" : default_value;
}
static void dequant_row(uint32_t, const uint8_t* bytes, float* dst, int dims) {
    assert(dims == 1);
    uint16_t row;
    std::memcpy(&row, bytes, sizeof(row));
    *dst = float(row);
}

SEGMENT
static size_t segment_lookups = 0;
LOOKUP

inline void launch_ple_vram_gather(sycl::queue& q, const uint64_t* bases, const uint32_t* codes, int n,
                                   uint32_t units16, uint16_t* out) {
    assert(units16 == 1);
    ++q.gathers;
    q.pending.push_back([=] {
        for (int i = 0; i < n; ++i) {
            const uint32_t code = codes[i];
            const auto* rows = reinterpret_cast<const uint16_t*>(uintptr_t(bases[code >> PLE_VRAM_LOCAL_BITS]));
            out[i] = rows[code & ((1u << PLE_VRAM_LOCAL_BITS) - 1u)];
        }
    });
}
GATHER

constexpr int TP_MAX_RANKS = 4;
struct Runtime {
    bool ple_vram_on = true;
    int tp = 4;
    size_t ple_row_bytes = 2;
    uint32_t ple_table_type = 0;
    int ple_head_dim = 1;
    float ple_scale = 0.5f;
    std::vector<PleVramSeg> ple_vram_segs;
    std::vector<std::unique_ptr<PleVramCard>> ple_vram_ranks;
    std::vector<float> ple_host_buf;
    FETCH
};

int main() {
    std::mt19937 rng(81424);
    constexpr int cap = 4098;
    std::array<std::vector<uint32_t>, 4> dev_codes;
    std::array<std::vector<uint16_t>, 4> dev_raw;
    std::array<std::vector<uint64_t>, 4> bases;
    std::array<uint16_t, 160> weights;
    for (int i = 0; i < 160; ++i) weights[i] = uint16_t(i * 31 + 17);
    Runtime x;
    x.ple_host_buf.resize(cap);
    size_t slots_checked = 0;

    for (int tp : {1, 2, 4}) {
        x.tp = tp;
        x.ple_vram_ranks.clear();
        for (int r = 0; r < tp; ++r) {
            auto c = std::make_unique<PleVramCard>();
            c->q.emplace();
            c->cap_rows = cap;
            c->h_codes.reserve(cap);
            c->h_slot.reserve(cap);
            c->h_raw.resize(cap * 2);
            dev_codes[r].resize(cap);
            dev_raw[r].resize(cap);
            bases[r].resize(PLE_VRAM_MAX_SEGS_PER_RANK);
            c->d_bases = bases[r].data();
            c->d_codes = dev_codes[r].data();
            c->d_raw = dev_raw[r].data();
            x.ple_vram_ranks.push_back(std::move(c));
        }
        for (int n : {16, 255, 256, 4096}) {
            for (int trial = 0; trial < 80; ++trial) {
                x.ple_vram_segs.clear();
                for (auto& card : x.ple_vram_ranks) card->active = false;
                std::array<int, 4> local{};
                const int mode = trial % 4;
                for (int h = 0; h < 16; ++h) {
                    if (mode == 1 && h % 3 == 0) continue;
                    const int owner = mode == 2 ? 0 : h % tp;
                    // Two segments per head, adjacent at the exact boundary.
                    for (int start : {0, 6}) {
                        const int lo = h * 10 + start, hi = h * 10 + (start == 0 ? 6 : 10);
                        const int k = local[owner]++;
                        bases[owner][k] = uint64_t(reinterpret_cast<uintptr_t>(weights.data() + lo));
                        x.ple_vram_segs.push_back({lo, hi, h, owner, k});
                    }
                    x.ple_vram_ranks[owner]->active = true;
                }
                std::vector<int32_t> rows(n + 2);
                for (int i = 1; i <= n; ++i) {
                    if (mode == 3) rows[i] = 160;
                    else rows[i] = i % 13 == 0 ? rows[i - 1] : int32_t(rng() % 163) - 1;
                }
                const int only = trial % 5 == 0 ? trial % tp : -1;
                const auto verify = [&] {
                    std::fill(x.ple_host_buf.begin(), x.ple_host_buf.end(), -1.0f);
                    std::array<int, 4> old{};
                    for (int r = 0; r < tp; ++r) old[r] = x.ple_vram_ranks[r]->q->gathers;
                    const size_t before = segment_lookups;
                    x.ple_vram_fetch(rows.data(), 1, n + 1, only);
                    int passes = 0;
                    for (int r = 0; r < tp; ++r)
                        passes += x.ple_vram_ranks[r]->active && (only < 0 || only == r);
                    if (env_flag("B70_PLE_VRAM_CLASSIFY_ONCE", false) && tp > 1 && only < 0 && n >= 256) passes = 1;
                    assert(segment_lookups - before == size_t(passes * n));
                    std::array<std::vector<int>, 4> expected_slots;
                    std::array<std::vector<uint32_t>, 4> expected_codes;
                    for (int i = 0; i < n + 2; ++i) {
                        const auto it = std::find_if(x.ple_vram_segs.begin(), x.ple_vram_segs.end(),
                            [&](const auto& s) { return rows[i] >= s.row_lo && rows[i] < s.row_hi; });
                        if (i == 0 || i > n || it == x.ple_vram_segs.end() || (only >= 0 && it->rank != only)) {
                            assert(x.ple_host_buf[i] == -1.0f);
                        } else {
                            assert(x.ple_host_buf[i] == float(weights[rows[i]]) * 0.5f);
                            expected_slots[it->rank].push_back(i);
                            expected_codes[it->rank].push_back((uint32_t(it->local) << 24) | uint32_t(rows[i] - it->row_lo));
                        }
                    }
                    for (int r = 0; r < tp; ++r) {
                        auto& card = *x.ple_vram_ranks[r];
                        assert(card.q->pending.empty());
                        assert(card.q->gathers - old[r] == int(!expected_slots[r].empty()));
                        if (card.active && (only < 0 || only == r)) {
                            assert(card.h_slot == expected_slots[r]);
                            assert(card.h_codes == expected_codes[r]);
                        }
                    }
                    slots_checked += n;
                };
                verify();

                if (n == 4096 && trial == 4) {
                    // Fail during D2H submission or the wait. All already-submitted queues must be drained.
                    auto& q = *x.ple_vram_ranks[tp - 1]->q;
                    for (int fail : {0, 1}) {
                        if (fail == 0) q.fail_copy = q.copies + 2;
                        else q.fail_wait = true;
                        bool threw = false;
                        try { x.ple_vram_fetch(rows.data(), 1, n + 1, only); }
                        catch (const std::runtime_error&) { threw = true; }
                        assert(threw);
                        q.fail_copy = 0;
                        q.fail_wait = false;
                        for (const auto& c : x.ple_vram_ranks) {
                            assert(c->q->pending.empty());
                            assert(c->mu.try_lock());
                            c->mu.unlock();
                        }
                        verify();
                    }
                }
            }
        }
    }
    std::cout << slots_checked << " slots matched\n";
}
"""


def main():
    source = SOURCE.read_text()

    def extract(start, end):
        i = source.index(start)
        return source[i:source.index(end, i)]

    test = HARNESS.replace("SEGMENT", extract("inline constexpr uint32_t PLE_VRAM_LOCAL_BITS", "struct PleVramPlan"))
    lookup = extract("inline const PleVramSeg* ple_vram_find", "// out[k] = raw row")
    lookup = lookup.replace("    auto it = std::upper_bound", "    ++segment_lookups;\n    auto it = std::upper_bound", 1)
    test = test.replace("LOOKUP", lookup)
    test = test.replace("GATHER", extract("struct PleVramCard", "#if defined(__linux__)"))
    test = test.replace("FETCH", extract("    void ple_vram_fetch(", "    // Rows from").strip())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        code, exe = work / "test.cpp", work / "test"
        code.write_text(test)
        flags = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
                 if os.getenv("SANITIZE") == "1" else [])
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        *flags, code, "-o", exe], check=True)
        for mode in ("0", "1"):
            subprocess.run([exe], env={**os.environ, "B70_PLE_VRAM_CLASSIFY_ONCE": mode}, check=True)


if __name__ == "__main__":
    main()
