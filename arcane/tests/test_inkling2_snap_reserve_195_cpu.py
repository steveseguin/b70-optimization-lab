#!/usr/bin/env python3
"""Issue #195. Exercise the production snapshot path with CPU queues and real allocation failures."""
from pathlib import Path
import shutil
import subprocess
import tempfile

from arcane_include import ARCANE, include_flags
from inkling2_prefill_fixture import prefill_ring_guard

MODELS = ARCANE / "src/models"
FLAGS = ["-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{MODELS}", *include_flags()]


def harness():
    """Compile the actual graph and prefill methods against the small CPU rank fixture."""
    graph = (MODELS / "inkling2_graph.hpp").read_text()
    cache = (MODELS / "inkling2_cache.hpp").read_text()
    engine = (MODELS / "inkling2_tu.cpp").read_text()

    def section(start, end, source=graph):
        at = source.index(start)
        return source[at:source.index(end, at)]

    methods = {
        "prefill_guard": prefill_ring_guard(engine),
        "value_kernels": section("struct ValueRows :", "#endif // B70_SHARED_HOST_ONLY", cache),
        "queue_helpers": section("inline void copy_wait(", "struct StateKernel", cache),
        "wait_submitted": section("    static void wait_submitted(", "    // Drain every rank queue ("),
        "conv": section("    void conv_to_canonical(", "    // FP16 halfs of bs.loop_messages"),
        "kv": section("    static constexpr int state_piece =", "    void reset_blocks()"),
        "queues": section("    std::vector<sycl::queue*> all_queues()", "    // Taps of rows"),
        "wait": section("    Inkling2Rank& r0()", "    // Arg-max over the ranks"),
        "logits": section("    void copy_logits_row(", "    std::vector<float> logits_row("),
        "geometry": section("    ink_state::Geometry state_geometry()", "    // Keep up to WIN"),
        "state": section("    ink_state::Header state_header()", "    void reset() override"),
        "reset": section("    void reset() override", "    int32_t forward_chunk(").replace(" override", "", 1),
        "prefill": section("int32_t NativeInklingEngine::prefill(", "int32_t NativeInklingEngine::feed(",
                           engine).replace("NativeInklingEngine::prefill(", "prefill(", 1),
    }
    code = Path(__file__).with_suffix(".cpp").read_text()
    for key, body in methods.items():
        assert code.count(f"// @{key}") == 1
        code = code.replace(f"// @{key}", body)
    return code


def main():
    code = harness()
    with tempfile.TemporaryDirectory(prefix="inkling-195-") as tmp:
        exe = Path(tmp) / "test"
        for mode, flags in (
            ("optimized", ["-O2"]),
            ("ASan+UBSan", ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                            "-fno-omit-frame-pointer", "-no-pie"]),
        ):
            print(mode, flush=True)
            subprocess.run(["g++", *FLAGS, "-DB70_SHARED_HOST_ONLY=1", *flags, "-x", "c++", "-",
                            "-Wl,--wrap=_Znwm,--wrap=_ZnwmSt11align_val_t", "-o", exe],
                           input=code, text=True, cwd=tmp, check=True)
            result = subprocess.run([exe], text=True, stderr=subprocess.PIPE, cwd=tmp)
            if result.returncode:
                print(result.stderr)
                result.check_returncode()
            skipped = "[b70_engine] snapshot: skipped (4101 positions, host reservation failed)"
            lines = result.stderr.splitlines()
            assert lines.count(skipped) == 8 and sum("positions kept" in line for line in lines) == 8, lines
            assert len(lines) == 24 and sum("positions restored" in line for line in lines) == 8, lines
            assert not (Path(tmp) / "strict.cache").exists()
            print("PASS 8/8 skip diagnostics, 8/8 reset, capture and restore cycles", flush=True)

        icpx = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
        if Path(icpx).is_file():
            for target, flags in (
                ("BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
                ("Xe-LPG", ["-fsycl-targets=spir64", "-DB70_XE_LPG=1"]),
            ):
                subprocess.run([icpx, *FLAGS, "-fsycl", "-fsyntax-only", *flags, MODELS / "inkling2_tu.cpp"],
                               cwd=tmp, check=True)
                print(f"PASS {target} inkling2_tu.cpp syntax (-Werror)", flush=True)
        else:
            print("SKIPPED icpx BMG-G31 / Xe-LPG syntax checks (oneAPI unavailable)", flush=True)


if __name__ == "__main__":
    main()
