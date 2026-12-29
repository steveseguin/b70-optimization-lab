"""Exercise MLA dispatch with the real VerifyScope and check raw Q8_0 staging."""

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    graph = (ROOT / "src/models/mla_moe_graph.hpp").read_text()
    kernels = (ROOT / "src/models/xe2_mla_attn.hpp").read_text()
    attention = graph.split("void attention(", 1)[1].split("void ffn(", 1)[0]
    gemm = kernels.split("struct MlaHeadGemmXmxKernel", 1)[1].split("} // namespace detail", 1)[0]
    forward = graph.split("void forward_rows(", 1)[1].split("void sample_logits(", 1)[0]
    ffn = graph.split("void ffn(", 1)[1].split("off += n;", 1)[0]

    def extract(source, pattern):
        match = re.search(pattern, source)
        assert match, pattern
        return match[0]

    flag = extract(graph, r"const bool lossless_prefill_xmx\s*=[^;]+;")
    exact_iquant_flag = extract(graph, r"const bool lossless_exact_iquant_moe\s*=[^;]+;")
    head_flag = extract(graph, r"const bool head_gemm_xmx\s*=[^;]+;")
    attn_flag = extract(graph, r"const bool prefill_dpas\s*=[^;]+;")
    attn_min_wgs_flag = extract(graph, r"const int prefill_dpas_min_wgs\s*=[^;]+;")
    head_gate = extract(kernels, r"const bool use_head_xmx\s*=[^;]+;")
    attn_gate = extract(attention, r"const bool use_prefill_dpas\s*=[^;]+;")
    profitable = (
        "inline bool mla_prefill_dpas_profitable("
        + kernels.split("inline bool mla_prefill_dpas_profitable(", 1)[1].split("\n}\n", 1)[0]
        + "\n}"
    )
    exact = extract(attention, r"const bool exact2\s*=[^;]+;")
    assert attention.count("exact2, head_gemm_xmx, prof_.step ? ::b70::prof_emit : nullptr)") == 2
    assert attention.count("launch_mla_absorbed_prefill_dpas(") == 1
    verify = extract(forward, r"const bool verify\s*=[^;]+;")
    scope = extract(forward, r"VerifyScope scope\([^;]+;")
    cache_mode = extract(graph, r"key\.quality_mode\s*=[^;]+;")
    exact_iquant_fn = (
        "bool use_exact_iquant_moe("
        + graph.split("bool use_exact_iquant_moe(", 1)[1].split("\n    }\n", 1)[0]
        + "\n    }"
    )
    moe_call = ffn.split("launch_moe_ffn(", 1)[1].split(");", 1)[0]
    assert "use_exact_iquant_moe(l.gate_exps.type, l.down_exps.type)" in moe_call, moe_call

    # Exercise the device address expressions on the host. The gather and
    # scatter are emulated with scalar word accesses and checked byte by byte.
    q8 = gemm.split("if constexpr (Q8) {", 1)[1].split("} else {", 1)[0]
    assert "block_load" not in q8 and "lsc_load_2d" not in q8
    assert "gather<uint16_t, 16>(blk + 1, es::simd<uint32_t, 16>(0u, 2u))" in q8
    assert "pairs.template bit_cast_view<int8_t>()" in q8
    assert "offsets(first, 16u * 4u)" in gemm
    bank = extract(gemm, r"const uint8_t\* bank = [^;]+;")
    row = extract(gemm, r"const uint8_t\* row = [^;]+;")
    block = extract(q8, r"const auto\* blk = [^;]+;")
    scale = extract(q8, r"scale = [^;]+;").replace("sycl::bit_cast", "std::bit_cast")
    first = extract(gemm, r"const uint32_t first = [^;]+;")

    fixture = f"""
#include "dispatch_m.hpp"
#include "platform.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <set>
#include <vector>
using namespace b70;
namespace mla {{
{profitable}
}}

void check_q8(int K, int pad) {{
    using hf = _Float16;
    constexpr int BK = 32, N = 64;
    const size_t w_row_bytes = size_t(K / BK) * 34;
    std::vector<uint16_t> words(2 * N * w_row_bytes / 2 + pad);
    auto* W = reinterpret_cast<uint8_t*>(words.data() + pad);
    for (int b = 0; b < 2 * N * (K / BK); ++b) {{
        const hf d = hf((b % 251 - 125) / 128.f);
        std::memcpy(W + b * 34, &d, 2);
        for (int i = 0; i < BK; ++i) W[b * 34 + 2 + i] = uint8_t(b * 13 + i * 37);
    }}
    for (int h : {{0, 1}}) for (int n_base : {{0, 32}}) for (int k = 0; k < K; k += BK) {{
        {bank}
        std::array<hf, BK * 32> slm{{}};
        std::array<float, 32> scales;
        for (int col = 0; col < 32; ++col) {{
            {row}
            {block}
            float {scale}
            scales[col] = scale;
            {first}
            for (int j = 0; j < BK / 2; ++j) {{
                const auto pair = std::bit_cast<std::array<int8_t, 2>>(blk[1 + j]);
                const int dst = (first + j * 64) / 2;
                slm.at(dst) = hf(pair[0]);
                slm.at(dst + 1) = hf(pair[1]);
            }}
        }}
        for (int n = 0; n < 32; ++n) {{
            const uint8_t* ref = W + ((h * N + n_base + n) * (K / 32) + k / 32) * 34;
            hf d;
            std::memcpy(&d, ref, 2);
            assert(scales[n] == float(d));
            for (int i = 0; i < BK; ++i) {{
                const int idx = (n / 16) * 512 + (i / 2) * 32 + (n % 16) * 2 + i % 2;
                const float code = std::bit_cast<int8_t>(ref[i + 2]);
                assert(float(slm[idx]) == code);
                assert(scales[n] * float(slm[idx]) == float(d) * code);
            }}
        }}
    }}
}}

int main() {{
    for (int K : {{32, 192, 512}}) for (int pad = 0; pad < 8; ++pad) check_q8(K, pad);
    // Hardware-calibrated #338 crossover checks across (pos0, M, heads, exact2).
    assert(!mla::mla_prefill_dpas_profitable(15, 0, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(16, 0, 0, true));
    assert(!mla::mla_prefill_dpas_profitable(16, -1, 20, true));
    assert(!mla::mla_prefill_dpas_profitable(16, -1, 20, false));
    assert(mla::mla_prefill_dpas_profitable(16, 32768, 10, true));
    assert(mla::mla_prefill_dpas_profitable(16, 65536, 20, true));
    assert(mla::mla_prefill_dpas_profitable(16, 0, 10, false));
    assert(mla::mla_prefill_dpas_profitable(16, 8191, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(16, 8192, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(24, 8192, 20, false));
    assert(mla::mla_prefill_dpas_profitable(32, 8192, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(40, 8192, 10, false));
    assert(mla::mla_prefill_dpas_profitable(48, 8192, 10, false));
    assert(!mla::mla_prefill_dpas_profitable(16, 16384, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(32, 32768, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(33, 32768, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(48, 65536, 20, false));
    assert(mla::mla_prefill_dpas_profitable(56, 32768, 20, false));
    assert(mla::mla_prefill_dpas_profitable(64, 32768, 20, false));
    assert(!mla::mla_prefill_dpas_profitable(16, 32768, 10, false));
    assert(!mla::mla_prefill_dpas_profitable(64, 65536, 10, false));
    assert(mla::mla_prefill_dpas_profitable(80, 65536, 10, false));
    assert(mla::mla_prefill_dpas_profitable(256, 128000, 10, false));
    assert(mla::mla_prefill_dpas_profitable(16, 65536, 10, false, 4));
    assert(!mla::mla_prefill_dpas_profitable(32, 0, 10, false, 12));

    set_verify_chunk_width(kVerifyChunkMax);
    std::set<int> keys;
    for (QualityMode quality_mode_ : {{QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}}) {{
        for (int switches = 0; switches < 4; ++switches) {{
            if (switches & 1) unsetenv("B70_MLA_HEAD_GEMM_XMX");
            else setenv("B70_MLA_HEAD_GEMM_XMX", "0", 1);
            if (switches & 2) unsetenv("B70_MLA_PREFILL_DPAS");
            else setenv("B70_MLA_PREFILL_DPAS", "0", 1);
            unsetenv("B70_MLA_PREFILL_DPAS_MIN_WGS");
            {head_flag}
            {attn_flag}
            {attn_min_wgs_flag}
            assert(head_gemm_xmx == bool(switches & 1));
            assert(prefill_dpas == bool(switches & 2));
            assert(prefill_dpas_min_wgs == 0);
            {exact}
            const bool lossless = quality_mode_ == QualityMode::Lossless;
            assert(exact2 == lossless);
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
                    for (int heads : {{10, 20}}) {{
                        for (int pos0 : {{0, 8192, 32768}}) {{
                            {attn_gate}
                            const bool want_dpas = prefill_dpas && !expected &&
                                mla::mla_prefill_dpas_profitable(M, pos0, heads, exact2, prefill_dpas_min_wgs);
                            assert(use_prefill_dpas == want_dpas);
                            for (int K : {{15, 16, 48, 128, 192, 512}}) {{
                                {head_gate}
                                assert(use_head_xmx == (head_gemm_xmx && !expected && M >= 9 && K % 16 == 0));
                                // M=1 and --lookup 5 (one anchor + five drafts) stay on the original kernels.
                                if (M <= 8 || expected) assert(!use_head_xmx && !use_prefill_dpas);
                            }}
                        }}
                    }}
                }};
                check(1, 1, true);
                for (int M = 2; M <= 8; ++M) check(M, M, true);
                for (int M : {{8, 9, 15, 16, 17, 33, 64, 65, 128, 255, 256}})
                    for (int logits_rows : {{0, 1}}) check(M, logits_rows, lossless && !enabled);
                VerifyScope outer;
                for (int M : {{1, 6, 9, 16, 256}}) check(M, 1, true);
            }}
        }}
    }}
    assert(keys.size() == 24);
    enum {{ GGML_Q4_K, GGML_Q8_0, GGML_IQ3_S, GGML_IQ1_S }};
    struct MlaPolicyHarness {{
        QualityMode quality_mode_;
        bool lossless_exact_iquant_moe;
        {exact_iquant_fn}
    }};
    for (QualityMode qm : {{QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}}) {{
        for (const char* ex_env : {{static_cast<const char*>(nullptr), "0", "1"}}) {{
            if (ex_env) setenv("B70_MLA_LOSSLESS_EXACT_IQUANT", ex_env, 1);
            else unsetenv("B70_MLA_LOSSLESS_EXACT_IQUANT");
            {exact_iquant_flag}
            const bool ex_on = ex_env && *ex_env == '1';
            assert(lossless_exact_iquant_moe == ex_on);
            MlaPolicyHarness pol{{qm, lossless_exact_iquant_moe}};
            for (int gate : {{GGML_Q4_K, GGML_Q8_0, GGML_IQ3_S, GGML_IQ1_S}}) {{
                for (int down : {{GGML_Q4_K, GGML_Q8_0, GGML_IQ3_S, GGML_IQ1_S}}) {{
                    const bool iq1 = (gate == GGML_IQ1_S || down == GGML_IQ1_S);
                    const bool want = iq1 || (qm == QualityMode::Lossless && ex_on);
                    assert(pol.use_exact_iquant_moe(gate, down) == want);
                }}
            }}
        }}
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
    for token in ("reset_p2p_status()", "enqueue_p2p_timeout(", "check_p2p_timeout(", "verify_p2p_warmed_"):
        assert token in graph, f"missing #228 / mailbox gate token {token} in mla_moe_graph.hpp"
    print("MLA prefill and lookup scope, cache identity, IQ1_S policy and Q8_0 VNNI parity passed")


if __name__ == "__main__":
    main()
