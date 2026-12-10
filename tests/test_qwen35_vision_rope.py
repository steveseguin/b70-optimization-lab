#!/usr/bin/env python3
"""CPU-only, bit-for-bit check of the native Qwen vision RoPE tables."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / (
    "experiments/own-xpu-runtime/b70-engine/src/models/qwen35_vision.hpp"
)
CPP = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

@GEOMETRY@
using Table = std::pair<std::vector<float>, std::vector<float>>;
Table generate(int gh, int gw, bool reference) {
    struct { int gh, gw; } geo{gh, gw};
    const int n = gh * gw, gw2 = gw / MERGE;
@COORDS@
    if (reference) {
@REFERENCE@
        return {std::move(cs), std::move(sn)};
    }
@ACTUAL@
    return {std::move(cs), std::move(sn)};
}

int main() {
    size_t words = 0;
    for (int gh : {2, 6, 12, 16, 32, 48, 64, 128, 256, 512}) {
        for (int gw : {2, 6, 12, 16, 32, 48, 64, 128, 256, 512}) {
            if (gh * gw > max_tokens_limit * MERGE * MERGE ||
                std::max(gh, gw) > 200 * std::min(gh, gw)) continue;
            const auto [old_cs, old_sn] = generate(gh, gw, true);
            const auto [cs, sn] = generate(gh, gw, false);
            for (size_t i = 0; i < cs.size(); ++i) {
                if (std::bit_cast<uint32_t>(cs[i]) != std::bit_cast<uint32_t>(old_cs[i]) ||
                    std::bit_cast<uint32_t>(sn[i]) != std::bit_cast<uint32_t>(old_sn[i])) {
                    throw std::runtime_error("Qwen vision RoPE float bits differ");
                }
                words += 2;
            }
        }
    }
    std::cout << words << " Qwen vision RoPE float words match\n";
}
"""
# Frozen Wave-14B loop: frequencies, float angles, double trig, and float outputs.
REFERENCE = r"""
        std::vector<float> cs(size_t(n) * HALF), sn(size_t(n) * HALF);
        float inv[HALF / 2];
        for (int j = 0; j < HALF / 2; ++j) inv[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(HALF));
        for (int p = 0; p < n; ++p)
            for (int i = 0; i < HALF; ++i) {
                const float ang = i < HALF / 2 ? float(py[size_t(p)]) * inv[i] : float(px[size_t(p)]) * inv[i - HALF / 2];
                cs[size_t(p) * HALF + size_t(i)] = float(std::cos(double(ang)));
                sn[size_t(p) * HALF + size_t(i)] = float(std::sin(double(ang)));
            }
"""


def section(source, opening, closing):
    first = source.index(opening)
    last = source.index(closing, first)
    return source[first:last]


def main():
    source = SOURCE.read_text(encoding="utf-8")
    dims = section(source, "inline constexpr int C = ", "// A picture's geometry")
    coords = section(source, "        std::vector<int> py(", "        // Resized, normalized")
    rope_start = source.index("        // RoPE tables:")
    rope = section(source[rope_start:], "        std::vector<float> cs", "        q.memcpy(d_pix")
    cpp = (CPP.replace("@GEOMETRY@", dims).replace("@COORDS@", coords)
           .replace("@REFERENCE@", REFERENCE).replace("@ACTUAL@", rope))
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / "vision_rope.cpp"
        binary = Path(directory) / "vision_rope"
        fixture.write_text(cpp, encoding="utf-8")
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        flags = shlex.split(os.environ.get("CXXFLAGS", ""))
        subprocess.run(compiler + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
                       + flags + [str(fixture), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
