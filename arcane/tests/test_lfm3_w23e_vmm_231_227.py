#!/usr/bin/env python3
"""Run LFM3's real reset, growth and forward paths against a CPU queue and fake L0."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"

# B70_PROF bookkeeping of forward_chunk, off.
PROF_STUB = """bool in_prefill_ = false;
    int prof_prefill_ = 0, prof_decode_ = 0;
    struct ProfStep { ProfStep(Graph&, int&, int) {} };
"""


def section(source, start, end):
    i = source.index(start)
    return source[i:source.index(end, i)]


def program():
    graph = (MODELS / "lfm3_graph.hpp").read_text()
    pool = (ARCANE / "include/runtime/xe2_vmm_kv.hpp").read_text()
    cpp = Path(__file__).with_suffix(".cpp").read_text()
    pieces = {
        "headers": section(graph, '#include "lfm3_vmm_zero_opt.hpp"', '#include "lfm3_q8p_moe.hpp"'),
        "lock": section(pool, "        void require_available()", "        State(sycl::queue"),
        "unmap": section(pool, "        void unmap_to(", "        State* pending_next"),
        "counters": section(pool, "    size_t page_size()", "    void* slot_ptr("),
        "release": section(pool, "    size_t release_slot(", "\n};"),
        "reset": section(graph, "    void reset() override", "    int current_pos()"),
        "grow": section(graph, "    void ensure_vmm_kv(", "    void validate_geometry("),
        "forward": PROF_STUB + section(graph, "    int32_t forward_chunk(", "    void decode_step_mtp("),
    }
    for key, code in pieces.items():
        marker = f"// @{key}@"
        assert cpp.count(marker) == 1
        cpp = cpp.replace(marker, code)
    return cpp


def main():
    flags = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{MODELS}",
             "-DB70_HAS_L0_BCS_INTEROP"]
    if os.getenv("SANITIZE") == "1":
        flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "test.cpp", Path(tmp) / "test"
        src.write_text(program())
        subprocess.run([*shlex.split(os.getenv("CXX", "c++")), *flags, str(src), "-o", str(exe)], check=True)
        result = subprocess.run([str(exe)], text=True, stderr=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(result.stderr)
        assert result.stderr.splitlines() == [
            "[LFM3-VMM] event=grow healthy=1 keep1=1 batch=1 committed_pos=4096 "
            "mapped_bytes=8388608 free_pool_bytes=0 physical_bytes=8388608 creates=4 unmapped_bytes=0",
            "[LFM3-VMM] event=reset healthy=1 keep1=1 batch=0 committed_pos=2048 "
            "mapped_bytes=4194304 free_pool_bytes=4194304 physical_bytes=8388608 creates=4 unmapped_bytes=4194304",
            "[LFM3-VMM] event=reset healthy=0 keep1=0 batch=1 committed_pos=0 "
            "mapped_bytes=0 free_pool_bytes=8388608 physical_bytes=8388608 creates=4 unmapped_bytes=4194304",
        ], result.stderr
        print("VMM stats: 3/3 exact")


if __name__ == "__main__":
    main()
