#!/usr/bin/env python3
"""#312. Exercise DenseGraph dispatch, staging and residual arithmetic without SYCL."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from arcane_include import ARCANE, include_flags
from test_w17c_lookup_polish_cpu import method, section

MODELS = ARCANE / "src/models"


def extract(tmp):
    dense = (MODELS / "dense_graph.hpp").read_text()
    runtime = ARCANE / "include/runtime"
    tp = (runtime / "tp_allreduce.hpp").read_text()
    hc = (runtime / "hc_glue.hpp").read_text()
    (tmp / "cache.inc").write_text(section(hc, "template <class Emit>\ninline void emit_kv(",
                                            "} // namespace b70::hc_glue"))
    (tmp / "transport.inc").write_text("\n".join(method(tp, sig) for sig in (
        "bool has_p2p()", "bool p2p_gpu_barrier_would_run(", "bool p2p_bf16_would_run(")))
    # Keep the peer load and sum implementation. Only the SYCL kernel properties are device-specific.
    kernel = section(tp, "template <int TP, class Wire = float>\nstruct TpP2pReduceF32Kernel", "// srcs[k]")
    (tmp / "peer.inc").write_text(kernel.replace(method(kernel, "auto get("), ""))
    tail = section(dense, "void validate_input_tokens(", "\n};\n\n} // namespace b70")
    wrapper = section(tail, "    // Hides ::b70::launch_gemm in this class", "    }\n")
    (tmp / "graph.inc").write_text("\n".join([
        section(dense, "bool supports_prompt_lookup()", "    // ckpt_digest"),
        section(dense, "void reset()", "    size_t total_vram_bytes()"),
        tail.replace(wrapper + "    }\n", ""),
    ]))
    # Use the constructor's real P2P storage request and host allocation, omitting logging.
    (tmp / "init.inc").write_text(
        section(dense, "lookup_draft_k_ = wide_slots", "        has_moe =") +
        section(dense, "if (tp > 1) {\n            allreduce.init(", '                std::fprintf') +
        section(dense, "} else {\n                const size_t count = static_cast<size_t>(cfg.n_embd);",
                '                std::fprintf') + "}\n(void)raw_l0;\n}\n")


class DenseWire(unittest.TestCase):
    def test_dispatch(self):
        with tempfile.TemporaryDirectory(prefix="dense-312-") as directory:
            tmp = Path(directory)
            extract(tmp)
            env = dict(os.environ, TMPDIR=directory, B70_PROMPT_LOOKUP="0")
            exe = tmp / "wire"
            subprocess.run([
                "g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                "-no-pie", "-DB70_SHARED_HOST_ONLY", *include_flags(), f"-I{MODELS}", f"-I{tmp}",
                Path(__file__).with_suffix(".cpp"), "-o", exe,
            ], check=True, env=env)
            subprocess.run([exe], cwd=tmp, check=True, env=env)


if __name__ == "__main__":
    unittest.main(verbosity=2)
