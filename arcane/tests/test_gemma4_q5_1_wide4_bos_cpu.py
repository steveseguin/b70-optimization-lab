#!/usr/bin/env python3
"""CPU regressions for three Gemma-4 bugs found on a clean Windows install. No GPU and no icpx: g++ and source checks.

1. Q5_1 tensors (ffn_down_exps of 26B-A4B UD-Q4_K_XL) were refused while the GGUF was parsed.
2. --wide-bench 4 left the serial tokens: at four rows the MoE gate/up moved to XMX arithmetic.
3. --prompt ran without <bos>.
"""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
GRAPH = ARCANE / "src/models/gemma4_graph.hpp"
ENGINE = ARCANE / "tools/b70_engine.cpp"

Q5_1_CPP = r"""
#include "ggml_types.hpp"
#include <cmath>
#include <cstdio>
using namespace b70;

static float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const float v = e ? std::ldexp(float(1024 + f), e - 25) : std::ldexp(float(f), -24);
    return (h & 0x8000) ? -v : v;
}

int main() {
    static_assert(GGML_Q5_1 == 7);
    if (ggml_block_elems(7) != 32 || ggml_block_bytes(7) != 24 || std::string(ggml_type_name(7)) != "Q5_1") return 1;
    if (ggml_row_bytes(7, 704) != 528 || ggml_row_bytes(7, 2112) != 1584) return 2;
    try { ggml_row_bytes(7, 700); return 3; } catch (const std::runtime_error&) {}
    try { float x[32]; uint8_t b[24] = {}; dequant_row(7, b, x, 31); return 4; } catch (const std::invalid_argument&) {}
    // Neighbours without a kernel stay refused.
    for (uint32_t t : {3u, 9u}) { try { ggml_block_elems(t); return 5; } catch (const std::runtime_error&) {} }
    // dequantize_row_q5_1 of ggml-quants.c, in double: the exact value, rounded once.
    uint64_t s = 88172645463325252ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 24); };
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x3FF, 0x83FF, 0x400, 0x7BFF, 0xFBFF, 0x3C00, 0xBC00};
    for (int it = 0; it < 200000; ++it) {
        uint8_t blk[24];
        for (auto& b : blk) b = uint8_t(rnd());
        uint16_t d, m;
        do d = uint16_t(rnd()); while ((d & 0x7C00) == 0x7C00);
        do m = uint16_t(rnd()); while ((m & 0x7C00) == 0x7C00);
        if (it < 121) { d = edge[it / 11]; m = edge[it % 11]; }
        std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &m, 2);
        uint32_t qh; std::memcpy(&qh, blk + 4, 4);
        float got[32];
        dequant_row(GGML_Q5_1, blk, got, 32);
        for (int j = 0; j < 16; ++j) {
            const int x0 = (blk[8 + j] & 0x0F) | (((qh >> j) << 4) & 0x10);
            const int x1 = (blk[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
            const float w0 = float(double(half_to_float(d)) * x0 + double(half_to_float(m)));
            const float w1 = float(double(half_to_float(d)) * x1 + double(half_to_float(m)));
            if (std::memcmp(&w0, &got[j], 4) || std::memcmp(&w1, &got[j + 16], 4)) return 6;
        }
    }
    puts("ok");
}
"""

# launch_moe_ffn's choice for the gate/up stage of a layer with K-quant gate/up. Q5_0 and Q5_1 have no grouped kernel.
WIDE_CPP = r"""
#include "dispatch_m.hpp"
#include "moe_xmx_policy.hpp"
#include <cstdio>
enum Family { Serial, Grouped, Xmx };
static Family family(int M, bool grouped_down) {
    const int rows = b70::dispatch_m(M);
    if (rows >= 2 && grouped_down) return Grouped;
    return b70::detail::moe_stage_allow_xmx(true, true, false, false, true, false, rows) ? Xmx : Serial;
}
int main() {
    // Without the scope: the reported bug. M = 2 and 3 pass, M = 4 is the first row count on XMX.
    for (int M : {1, 2, 3}) if (family(M, false) != Serial) return 1;
    for (int M : {4, 8}) if (family(M, false) != Xmx) return 2;
    if (family(2, true) != Grouped) return 3;
    for (int M = 1; M <= b70::kVerifyChunkMax; ++M) {
        const b70::VerifyScope scope(M > 1 && M <= b70::kVerifyChunkMax);
        for (bool grouped : {false, true}) if (family(M, grouped) != Serial) return 4;
    }
    if (b70::verify_mode_on()) return 5;
    puts("ok");
}
"""

BOS_CPP = r"""
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>
namespace b70 {
struct GGUFTokenizer {
    std::string arch;
    int32_t bos_id = 2;
    bool add_bos = true;
    bool is_muse_arch() const { return arch == "muse-glimmer"; }
    std::vector<int32_t> encode(std::string_view text, bool add_special, bool parse_special) const {
        std::vector<int32_t> out;
        if (add_special && add_bos && bos_id >= 0) out.push_back(bos_id);
        if (parse_special && text.substr(0, 5) == "<bos>") { out.push_back(bos_id); text.remove_prefix(5); }
        for (char c : text) out.push_back(100 + c);
        return out;
    }
};
}
@HELPER@
using V = std::vector<int32_t>;
int main() {
    const int A = 100 + 'a';
    b70::GGUFTokenizer g{"gemma4"};
    if (encode_raw_prompt(g, "a") != V{2, A}) return 1;
    if (encode_raw_prompt(g, "<bos>a") != V{2, A}) return 2;
    if (encode_raw_prompt(g, "") != V{2}) return 3;
    g.add_bos = false;
    if (encode_raw_prompt(g, "a") != V{2, A}) return 4;
    g.bos_id = -1;
    if (encode_raw_prompt(g, "a") != V{A}) return 5;
    for (const char* arch : {"qwen35", "qwen4exp", "llama", "lfm2", "gemma3", "deepseek41", "glm4moelite"})
        for (bool add : {false, true})
            if (encode_raw_prompt({arch, 2, add}, "a") != V{A}) return 6;
    for (const char* arch : {"muse-glimmer", "nemochonk"}) {
        if (encode_raw_prompt({arch, 2, true}, "a") != V{2, A}) return 7;
        if (encode_raw_prompt({arch, 2, false}, "a") != V{A}) return 8;
    }
    puts("ok");
}
"""


def braced(text, start):
    """The brace-matched block after `start`, line comments removed."""
    text = re.sub(r"//[^\n]*", "", text[text.index(start):])
    open_at = text.index("{")
    depth = 0
    for i in range(open_at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[:i + 1]
    raise ValueError(f"unbalanced braces after {start!r}")


class Gemma4Regressions(unittest.TestCase):
    def run_cpp(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            cpp, exe = Path(tmp) / "t.cpp", Path(tmp) / "t"
            cpp.write_text(source)
            flags = [f"-I{ARCANE / d}" for d in ("include/runtime", "include/loaders")]
            build = subprocess.run(["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                                    *flags, str(cpp), "-o", str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stderr[-3000:])
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual((run.returncode, run.stdout), (0, "ok\n"), run.stderr)

    def test_q5_1_sizes_and_decode(self):
        self.run_cpp(Q5_1_CPP)

    def test_q5_1_is_wired_into_the_graph(self):
        src = GRAPH.read_text()
        project = braced(src, "void project(sycl::queue& q, const DevWeight& w")
        self.assertLess(project.index("gemma4_q5_1::launch_gemv"), project.index("b70::launch_gemm("))
        moe = src.index("lw.w_down_exps.type == GGML_Q5_1")
        self.assertLess(moe, src.index("gemma4_q5_1::launch_moe_down_reduce"))
        self.assertLess(moe, src.index("launch_moe_ffn(q, lw.w_gate_exps.type"))

    def test_wide_rows_use_the_serial_kernels(self):
        self.run_cpp(WIDE_CPP)
        wide = braced(GRAPH.read_text(), "void forward_wide_batch_masked(")
        scope = re.search(r"VerifyScope \w+\(B > 1 && B <= ::b70::kVerifyChunkMax\);", wide)
        self.assertIsNotNone(scope, "forward_wide_batch_masked selects kernels by the wide row count")
        layers, head = wide.index("run_layers("), wide.index("project(q, lm_head")
        self.assertTrue(scope.end() < layers < head)
        between = wide[scope.end():head]   # the scope must still be open at the head
        depth = low = 0
        for ch in between:
            depth += {"{": 1, "}": -1}.get(ch, 0)
            low = min(low, depth)
        self.assertEqual(low, 0)

    def test_prompt_starts_with_bos(self):
        src = ENGINE.read_text()
        self.assertIn("encode_raw_prompt(", src, "--prompt has no BOS handling")
        helper = braced(src, "static std::vector<int32_t> encode_raw_prompt(")
        self.run_cpp(BOS_CPP.replace("@HELPER@", helper))
        self.assertEqual(len(re.findall(r"= encode_raw_prompt\(\*?tok, prompt_text\)", src)), 2)
        self.assertNotRegex(src, r"encode\(prompt_text")


if __name__ == "__main__":
    unittest.main()
