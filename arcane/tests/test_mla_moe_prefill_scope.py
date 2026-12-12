"""Exercise the MLA dispatch predicates with the real host-only VerifyScope."""

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    graph = (ROOT / "src/models/mla_moe_graph.hpp").read_text()
    forward = graph.split("void forward_rows(", 1)[1].split("void sample_logits(", 1)[0]
    ffn = graph.split("void ffn(", 1)[1].split("off += n;", 1)[0]

    def extract(source, pattern):
        match = re.search(pattern, source)
        assert match, pattern
        return match[0]

    flag = extract(graph, r"const bool lossless_prefill_xmx\s*=[^;]+;")
    verify = extract(forward, r"const bool verify\s*=[^;]+;")
    scope = extract(forward, r"VerifyScope scope\([^;]+;")
    cache_mode = extract(graph, r"key\.quality_mode\s*=[^;]+;")
    moe_call = ffn.split("launch_moe_ffn(", 1)[1].split(");", 1)[0]
    exact_policy = moe_call.rsplit(",", 1)[1].strip()

    fixture = f"""
#include "dispatch_m.hpp"
#include "platform.hpp"
#include <algorithm>
#include <cassert>
#include <set>
using namespace b70;

int main() {{
    set_verify_chunk_width(kVerifyChunkMax);
    std::set<int> keys;
    for (QualityMode quality_mode_ : {{QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}}) {{
        for (const char* setting : {{static_cast<const char*>(nullptr), "1", "0"}}) {{
            if (setting) setenv("B70_MLA_LOSSLESS_PREFILL_XMX", setting, 1);
            else unsetenv("B70_MLA_LOSSLESS_PREFILL_XMX");
            {flag}
            const bool enabled = !setting || *setting == '1';
            assert(lossless_prefill_xmx == enabled);
            struct {{ int quality_mode; }} key;
            {cache_mode}
            assert(keys.insert(key.quality_mode).second == (!setting || !enabled));

            auto check = [&](int M, int logits_rows, bool expected) {{
                {verify}
                assert(verify == expected);  // value captured for every TP worker
                {scope}
                assert(verify_mode_on() == expected);
                assert(dispatch_m(M) == (expected ? 1 : M));
                assert(verify_chunk_cap(M, kVerifyChunkMax) == (expected ? std::min(M, 8) : M));
            }};
            const bool lossless = quality_mode_ == QualityMode::Lossless;
            check(1, 1, true);
            for (int M = 2; M <= 8; ++M) check(M, M, lossless);
            for (int M : {{8, 33, 64, 128, 255, 256}})
                for (int logits_rows : {{0, 1}}) check(M, logits_rows, lossless && !enabled);
            VerifyScope outer;
            check(256, 1, true);
        }}
    }}
    enum {{ GGML_Q8_0, GGML_IQ1_S }};
    struct Weight {{ int type; }};
    for (int gate : {{GGML_Q8_0, GGML_IQ1_S}})
        for (int down : {{GGML_Q8_0, GGML_IQ1_S}}) {{
            struct {{ Weight gate_exps, down_exps; }} l{{{{gate}}, {{down}}}};
            assert(({exact_policy}) == (gate == GGML_IQ1_S || down == GGML_IQ1_S));
        }}
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "mla_scope"
        subprocess.run(shlex.split(os.environ.get("CXX", "c++")) + [
            "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "include/runtime"),
            "-x", "c++", "-", "-o", str(exe),
        ], input=fixture, text=True, check=True)
        subprocess.run([exe], check=True)
    print("MLA prefill and lookup scope, cache identity, and IQ1_S policy passed")


if __name__ == "__main__":
    main()
