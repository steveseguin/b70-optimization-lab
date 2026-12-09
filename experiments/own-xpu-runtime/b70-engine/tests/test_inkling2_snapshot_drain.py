#!/usr/bin/env python3
"""Exercise Inkling's queue-drain guard with stub queues (no SYCL)."""

import os
from pathlib import Path
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
#include <cassert>
#include <exception>
#include <utility>
#include <vector>

namespace sycl {
struct queue {
    int waits = 0;
    bool fail = false;
    void wait() {
        ++waits;
        if (fail) throw 27;
    }
};
}
PRODUCTION_GUARD

int main() {
    for (bool fail : {false, true}) {
        sycl::queue first{0, fail}, second;
        {
            DrainOnThrow guard(first);
            // A single-queue guard must not allocate a vector.
            assert(guard.queues.capacity() == 0);
        }
        assert(first.waits == 0);
        bool original_seen = false;
        try {
            DrainOnThrow guard(first);
            throw 19;
        } catch (int err) {
            original_seen = err == 19;
        }
        assert(original_seen && first.waits == 1);
        original_seen = false;
        try {
            DrainOnThrow guard(std::vector<sycl::queue*>{&first, &second});
            throw 19;
        } catch (int err) {
            original_seen = err == 19;
        }
        assert(original_seen && first.waits == 2 && second.waits == 1);
    }
}
"""


def main():
    source = (ENGINE / "src/models/inkling2_cache.hpp").read_text()
    start = source.index("struct DrainOnThrow {")
    end = source.index("\nstruct StateKernel", start)
    body = HARNESS.replace("PRODUCTION_GUARD", source[start:end])
    flags = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
             if os.getenv("SANITIZE") == "1" else [])
    with tempfile.TemporaryDirectory() as directory:
        cpp = Path(directory, "test.cpp")
        exe = Path(directory, "test")
        cpp.write_text(body)
        subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
                        "-Werror", *flags, str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
