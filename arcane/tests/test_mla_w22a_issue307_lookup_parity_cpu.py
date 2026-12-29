#!/usr/bin/env python3
"""Issue #307. Run the MLA graph's real lookup, sampling and dispatch on host buffers."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags
from test_w17c_lookup_polish_cpu import CPP, method, section

MODELS = ARCANE / "src/models"
SOURCE = Path(__file__).with_suffix(".cpp")


def extract(tmp):
    graph = (MODELS / "mla_moe_graph.hpp").read_text()
    runtime = ARCANE / "include/runtime"
    kernels = ARCANE / "include/kernels"
    attn = (MODELS / "xe2_mla_attn.hpp").read_text()
    sampler = (kernels / "sampling/xe2_sampler.hpp").read_text()
    tp = (runtime / "tp_allreduce.hpp").read_text()
    hc = (runtime / "hc_glue.hpp").read_text()

    # Reuse W17C's CPU queue, device allocator and sampler launch doubles, without
    # its global new/delete instrumentation, graph doubles or simulated prefill.
    support = CPP[:CPP.index("// Count C++")] + section(CPP, "namespace sycl {", "namespace hc_glue {")
    support = support.replace("@sampler@", section(sampler, "struct RankLogits {", "#endif  // B70_SAMPLER_HAS_SYCL"))
    (tmp / "support.inc").write_text("\n".join([
        support, section(CPP, "static constexpr int vocab", "struct Lfm :"),
        section(tp, "inline constexpr size_t TP_BF16_WIRE_MAX_ELEMS", "inline void tp_reduce_bf16_scalar"),
        method(tp, "struct TpP2pDoubleBuffer {") + ";",
        "namespace hc_glue {",
        section(hc, "struct GraphHostCache {", "// Key fields"),
        section(hc, "template <class G>\nbool save_snapshot(", "} // namespace b70::hc_glue"), "}",
        "namespace mla { namespace detail {", method(attn, "inline int mla_split_block_size("), "}",
        method(attn, "inline int mla_attn_chunk_rows("), method(attn, "inline bool mla_prefill_dpas_profitable("), "}",
    ]))
    decode = method(attn, "inline bool launch_mla_absorbed_decode(")
    (tmp / "dpas.inc").write_text(section(decode, "const auto a64 =", "    if (use_dpas)"))
    (tmp / "transport.inc").write_text("\n".join(method(tp, s) for s in (
        "bool has_p2p()", "bool p2p_gpu_barrier_would_run(", "bool p2p_bf16_would_run(")))
    (tmp / "init.inc").write_text(
        section(graph, "if (num_slots != wide_slots", "        validate_config();") +
        "if (tp > 1 && !tp_comm.has_p2p()) {\n" +
        section(graph, "for (int r = 0; r < tp; ++r)\n                    if (host_bf16_shape()", "                std::fprintf") +
        "}\n")
    (tmp / "methods.inc").write_text("\n".join([
        section(graph, "static constexpr int latent", "    ModelConfig cfg;"),
        section(graph, "RuntimePromptLookup lookup_;", "    int speed_topk_"),
        section(graph, "void reserve_sampling_history(", "    static void set_layout("),
        section(graph, "bool set_runtime_option(", "private:"),
        method(graph, "static void require_launch("),
        method(graph, "void sum_and_add_residual_rank("), method(graph, "void attention("),
        section(graph, "int mtp_draft_count(", "    HostCacheKey hc_key()"),
        method(graph, "void hc_before_restore("), method(graph, "void hc_copy("),
        method(graph, "void hc_after_restore("),
    ]))


class MlaLookupParity(unittest.TestCase):
    def test_graph(self):
        with tempfile.TemporaryDirectory(prefix="mla-307-") as directory:
            tmp = Path(directory)
            extract(tmp)
            env = dict(os.environ, TMPDIR=directory, B70_HOST_CACHE="1", B70_HOST_CACHE_MB="1",
                       B70_HOST_CACHE_MIN="1", ARCANE_JSON_MASK_RANK_LOCAL="0")
            env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
            exe = tmp / "lookup"
            subprocess.run([
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                "-no-pie", "-DB70_SHARED_HOST_ONLY", *include_flags(), f"-I{MODELS}", f"-I{SOURCE.parent}", f"-I{tmp}",
                SOURCE, "-o", exe,
            ], check=True, env=env)
            subprocess.run([exe], cwd=tmp, check=True, env=env)


if __name__ == "__main__":
    unittest.main(verbosity=2)
