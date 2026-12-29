"""Optional 265K schedules. Build a private copy, leaving the engine target untouched."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
import build_xe_lpg_qwen4_chat as chat  # noqa: E402

KERNELS = TESTS.parent / "include/kernels"
SHARED = KERNELS / "dpas/xe2_gemv.hpp"
EXPERT = TESTS.parent / "src/models/xe_lpg_qwen4_expert.hpp"
CHECK = [
    "launch_moe_group_plan",
    "SortedMoeGateUpActScalarKernelILj12ELb0E",
    "SortedMoeGateUpActScalarKernelILj13ELb0E",
]
MAPPING = """        // The host limits this kernel to top-8, 512 rows, two rows per SG.
        static_assert(R == 2);
        int slot;
        int pair_i;
        if (layout == 1) {
            pair_i = (job >> 3) & 255;
            slot = (job >> 11) * 8 + (job & 7);
        } else if (layout == 2) {
            pair_i = job / total_pairs;
            slot = job - pair_i * total_pairs;
        } else {
            pair_i = job & 255;
            slot = job >> 8;
        }
        // Never read an unwritten sorted slot if the route contained an invalid expert.
        const int mk = tile_counts[1] == total_pairs ? sorted_slot[slot] : slot;"""

DISPATCH = """    static const int sorted_layout = env_int("B70_XE_LPG_QWEN4_SORTED", 0);
    if (sorted_layout < 0 || sorted_layout > 3)
        throw std::invalid_argument("B70_XE_LPG_QWEN4_SORTED requires 0, 1, 2 or 3");
    auto gate_up = [&]<uint32_t Type>() {
        if (sorted_layout != 0 && M >= 64) {
            constexpr int tile = 8;
            constexpr int max_pairs = 256 * active_experts;
            const int pairs = M * active_experts;
            MoeGroupPlan plan;
            plan.m_tile = tile;
            float *unused = nullptr;
            // Reserve once at the 256-token maximum to avoid a queue wait on later growth.
            moe_scratch_pool().acquire(q, moe_max_tiles_bound(max_pairs, tile, 0, expert_count),
                                       max_pairs, 0, plan, unused);
            plan.total_pairs = pairs;
            launch_moe_group_plan(q, exp_ids, M, active_experts, 0, expert_count, tile, plan);
            using K = SortedMoeGateUpActScalarKernel<Type, false>;
            constexpr int rows = expert_width / K::R;
            static_assert(rows == 256 && active_experts == 8);
            const size_t rb = ggml_row_bytes(Type, E);
            const size_t plane = rb * FF_exp;
            const int jobs = pairs * rows;
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(jobs) * B70_SG, K::WG_SG * B70_SG),
                K{W_gate, W_up, X, exp_ids, d_moe_act_scratch, rb, W_up ? plane : 2 * plane, plane,
                  jobs, rows, top_k, FF_exp, E, 0, expert_count,
                  plan.d_sorted_slot, plan.d_num_tiles, pairs, sorted_layout}));
            return;
        }"""


def once(string, key, replacement):
    if string.count(key) != 1:
        raise RuntimeError("review changed source: " + key)
    return string.replace(key, replacement)


def make_expert():
    ref = SHARED.read_text(encoding="utf8")
    start = ref.index(
        "template <uint32_t WType, bool USE_GEGLU>\nstruct MoeGateUpActScalarKernel {"
    )
    kernel = ref[start : ref.index("// Fused Expert Gate + Up + Activation", start)]
    kernel = once(
        kernel,
        "struct MoeGateUpActScalarKernel {",
        "struct SortedMoeGateUpActScalarKernel {",
    )
    fields = "    int total_jobs, pairs_per_exp, top_k, FF_exp, K, exp_lo, exp_hi;"
    kernel = once(
        kernel,
        fields,
        fields
        + "\n    const int32_t *sorted_slot, *tile_counts;\n    int total_pairs, layout;",
    )
    kernel = once(
        kernel,
        "        const int pair_i = job % pairs_per_exp;\n        const int mk     = job / pairs_per_exp;",
        MAPPING,
    )
    header = EXPERT.read_text(encoding="utf8")
    header = once(header, "    auto gate_up = [&]<uint32_t Type>() {", DISPATCH)
    return once(header, "inline void launch_ffn", kernel + "inline void launch_ffn")


def check_bijections():
    # Check host emulation of all three schedules, including ragged M but top-8 and 256 row pairs.
    for n in (64, 65, 127, 128, 129, 193, 255, 256):
        pairs = n * 8
        for mode in (1, 2, 3):
            seen = bytearray(256 * pairs)
            for j in range(len(seen)):
                if mode == 1:
                    p, s = (j >> 3) & 255, (j >> 11) * 8 + (j & 7)
                elif mode == 2:
                    p, s = divmod(j, pairs)
                else:
                    p, s = j & 255, j >> 8
                seen[s * 256 + p] += 1
            assert min(seen) == max(seen) == 1
    print("Sorted schedule bijective for tested M=64..256")


CHECK += ["launch_gemm_typedILj0ELi8ELb1E", "launch_gemm_typedILj30ELi8ELb1E"]


ORIGINAL = "        ::b70::launch_gemm(q, w.type, w.ptr, x, y, n, k, rows, bias, add);"
TILED = r"""        if (rows >= 8 && (w.type == GGML_F32 || w.type == GGML_BF16) &&
            env_flag("B70_XE_LPG_QWEN4_FULL", false)) {
            const int whole = rows / 8 * 8;
            if (w.type == GGML_F32)
                ::b70::launch_gemm_typed<GGML_F32,8,true>(q,w.ptr,x,y,n,k,whole,bias,add);
            else
                ::b70::launch_gemm_typed<GGML_BF16,8,true>(q,w.ptr,x,y,n,k,whole,bias,add);
            if (whole == rows) return;
            x += size_t(whole) * k;
            y += size_t(whole) * n;
            rows -= whole;
        }
"""


def stage(work):
    chat.sources(work)
    path = work / chat.GRAPH
    graph = path.read_text(encoding="utf8")
    if '#include "xe_lpg_qwen4_expert.hpp"' not in graph:
        raise ValueError("Review staged expert header selection")
    path.write_bytes(once(graph, ORIGINAL, TILED + ORIGINAL).encode("utf8"))
    (work / EXPERT.name).write_bytes(make_expert().encode("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify schedules and stage temporary sources only",
    )
    args = parser.parse_args()
    if not args.check and (
        sys.platform != "win32"
        or not args.build_dir
        or not args.output_dir
        or args.output_dir.exists()
    ):
        parser.error("Use Windows, a staged Xe-LPG build and a new output directory")
    check_bijections()
    with tempfile.TemporaryDirectory(prefix="qwen4-265k-") as tmp:
        work = Path(tmp)
        stage(work)
        if args.check:
            return
        dest = args.output_dir.resolve()
        chat.build_worker(
            args.build_dir.resolve(strict=True), dest, work, extra_images=CHECK
        )
    report = json.loads((dest / "images.json").read_bytes())
    if (
        not all(p in report["required"] for p in CHECK)
        or report["failures"]
        or report["list_only"]
        or report["device"] != "arl-s"
        or any(i["matrix"] or i["returncode"] for i in report["selected"])
    ):
        raise RuntimeError("Incomplete Xe-LPG image verification")


if __name__ == "__main__":
    main()
