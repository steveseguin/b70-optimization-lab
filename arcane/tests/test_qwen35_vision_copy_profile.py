#!/usr/bin/env python3
"""Exercise the actual vision copy instrumentation with CPU queues/events."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

MODELS = Path(__file__).resolve().parents[1] / "src/models"

CPP = r"""
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sycl::info::event_profiling {
struct command_start {};
struct command_end {};
}
bool profile = false, missing_timing = false;
int queries = 0, waits = 0, copies = 0;
bool b70_prof_enabled() { return profile; }

struct Event {
    void wait_and_throw() const { ++waits; }
    template <typename Tag> uint64_t get_profiling_info() const {
        assert(waits > 0);
        ++queries;
        if (missing_timing) throw std::runtime_error("no timestamp");
        return std::is_same_v<Tag, sycl::info::event_profiling::command_start> ? 1000 : 3500;
    }
};
struct Queue {
    void wait_and_throw() const { ++waits; }
    Event memcpy(void* dst, const void* src, size_t bytes) {
        ++copies;
        std::memcpy(dst, src, bytes);
        return {};
    }
};

void decode(Queue& q, const float* d_out, std::vector<float>& out) {
@DECODE@
}
struct Graph {
    struct Rank { float* d_x; };
    struct Dev { Queue q; };
    struct PictureSpan { int row, count; const float* data; };
    struct Config { int n_embd = 2; } cfg;
    struct Prof {
        std::vector<double> bytes;
        void add_event_detail(const char* label, Event, double n) {
            assert(std::strcmp(label, "image_h2d") == 0);
            bytes.push_back(n);
        }
    } *active_prof_ = nullptr;
    std::vector<Rank> ranks;
    std::vector<Dev> devs;

@UPLOAD@
};

int main() {
    Queue q;
    float input[4] = {1, 2, 3, 4};
    std::vector<float> output(4);
    decode(q, input, output);
    assert(queries == 0 && waits == 1 && copies == 1);
    assert(output == std::vector<float>({1, 2, 3, 4}));

    profile = true;
    decode(q, input, output);
    assert(queries == 2 && waits == 2 && copies == 2);
    missing_timing = true;
    decode(q, input, output);
    assert(queries == 3 && waits == 3 && copies == 3);

    float rank0[6] = {}, rank1[6] = {};
    Graph g;
    g.ranks = {{rank0}, {rank1}};
    g.devs.resize(2);
    const std::vector<Graph::PictureSpan> spans = {{0, 1, input}, {2, 1, input + 2}};
    g.write_picture_rows(0, spans);
    Graph::Prof acc;
    g.active_prof_ = &acc;
    g.write_picture_rows(1, spans);
    assert(acc.bytes.empty());
    g.write_picture_rows(0, spans);
    assert(acc.bytes == std::vector<double>({8, 8}));
    const float expected[6] = {1, 2, 0, 0, 3, 4};
    assert(std::memcmp(rank0, expected, sizeof(rank0)) == 0);
    assert(std::memcmp(rank1, expected, sizeof(rank1)) == 0);
    assert(waits == 3 && copies == 9);
    std::puts("Vision copy accounting, timing fallback and unchanged outputs passed");
}
"""


def section(source, start, end):
    first = source.index(start)
    return source[first:source.index(end, first)]


def main():
    vision = (MODELS / "qwen35_vision.hpp").read_text()
    graph = (MODELS / "qwen35_graph.hpp").read_text()
    cpp = (CPP
           .replace("@DECODE@", section(vision, "        const size_t output_bytes",
                                        "        last_s = "))
           .replace("@UPLOAD@", section(graph, "    void write_picture_rows(",
                                        "    // ---- Wave-13A")))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test.cpp"
        exe = Path(tmp) / "test"
        src.write_text(cpp)
        subprocess.run(shlex.split(os.environ.get("CXX", "c++"))
                       + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
                       + shlex.split(os.environ.get("CXXFLAGS", ""))
                       + [str(src), "-o", str(exe)], check=True)
        run = subprocess.run([str(exe)], stderr=subprocess.PIPE, text=True, check=True)
        assert run.stderr.splitlines() == ["[B70_PROF:qwen35_vision] image_d2h bytes=16 gpu_us=2.500"], run.stderr


if __name__ == "__main__":
    main()
