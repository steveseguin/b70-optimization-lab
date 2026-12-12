"""Host CLI dependency and Q4_0 planar repack checks for Wave-17C."""
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .arcane_include import ARCANE, include_flags
else:
    from arcane_include import ARCANE, include_flags

FLAGS = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-Werror", *include_flags()]

# Reconstruct each original Q4_0 element from the output plane by its
# logical index. Neither the device unpacker nor the old repacker is used.
PROBE = r"""
#include "sampler_params.hpp"
#include "q4_0_p_repack.hpp"
#include <cassert>
#include <random>
#include <type_traits>

using namespace b70;
void check_repack(int K, int N) {
    const int blocks = K / 32;
    const size_t bytes = size_t(N) * blocks * 18;
    std::vector<uint8_t> src(bytes), dst(bytes + 16, 0xab);
    std::mt19937 rng(7 + K + N);
    for (auto& b : src) b = uint8_t(rng());
    TensorInfo t;
    t.type = GGML_Q4_0;
    t.n_dims = 2;
    t.ne[0] = K;
    t.ne[1] = 32;
    for (int start = 0; start < N; start += 32) {
        t.host_ptr = src.data() + start * blocks * 18;
        assert(q40p_eligible(t));
        q40_rows_to_q40p(t, start, N, dst.data());
    }
    for (int r = 0; r < N; ++r) for (int b = 0; b < blocks; ++b) {
        const uint8_t* block = src.data() + (r * blocks + b) * 18;
        const int off = N * (K / 2) + (b * N + r) * 2;
        assert(dst[off] == block[0] && dst[off + 1] == block[1]);
        for (int i = 0; i < 32; ++i) {
            const int val = (block[2 + i % 16] >> (4 * (i / 16))) & 15;
            const int word = (4 * b + i / 8) * N + r;
            const int packed = dst[word * 4 + i % 4];
            assert(((packed >> (4 * ((i / 4) % 2))) & 15) == val);
        }
    }
    for (size_t i = bytes; i < dst.size(); ++i) assert(dst[i] == 0xab);
    auto bad = t; bad.ne[0] = 255; assert(!q40p_eligible(bad));
    bad = t; bad.ne[0] = 257; assert(!q40p_eligible(bad));
    bad = t; bad.ne[1] = 33; assert(!q40p_eligible(bad));
    bad = t; bad.type = GGML_Q8_0; assert(!q40p_eligible(bad));
    bad = t; bad.n_dims = 3; assert(!q40p_eligible(bad));
    bad = t; bad.host_ptr = nullptr; assert(!q40p_eligible(bad));
}
int main() {
    using namespace b70::sampler;
    static_assert(std::is_trivially_copyable_v<SamplingParams>);
    SamplingParams p{};
    assert(p.is_greedy() && !p.has_post_filters() && validate_sampling_params(p).empty());
    p.top_p = 0;
    assert(!validate_sampling_params(p).empty());
    assert(mask_words(0) == 0 && mask_words(33) == 2 && mask_words(UINT32_MAX) == 134217728);
    const uint32_t masks[] = {1, 0, 2, 1};
    const AllowedMaskRows view{masks, 2, 33};
    view.validate(2);
    try { view.validate(3); assert(false); } catch (const std::invalid_argument&) {}
    try { check_masked_token(kNoToken); assert(false); } catch (const JsonDeadEnd&) {}
    check_repack(256, 32);
    check_repack(512, 64);
}
"""


class Decoupling(unittest.TestCase):
    def test_host_cli_dependencies(self):
        # Simulate the compiler macro so a guarded SYCL include fails on a plain host.
        with tempfile.TemporaryDirectory() as tmp:
            deps = Path(tmp) / "main.d"
            subprocess.run([*FLAGS, "-DSYCL_LANGUAGE_VERSION=202001", "-MD", "-MF", deps,
                            "-fsyntax-only", ARCANE / "tools/b70_engine.cpp"], cwd=tmp, check=True)
            files = deps.read_text()
            self.assertIn("sampler_params.hpp", files)
            for name in ("/sycl/", "xe2_sampler.hpp", "runtime/device.hpp"):
                self.assertNotIn(name, files)

    def test_params_and_q4_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "probe"
            subprocess.run([*FLAGS, "-DB70_SHARED_HOST_ONLY", "-x", "c++", "-", "-o", exe],
                           input=PROBE, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
