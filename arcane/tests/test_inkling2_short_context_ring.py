"""CPU regression for bounded native Inkling snapshot tap-ring allocation."""
import os
from pathlib import Path
from arcane_include import include_flags
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
#include "inkling2_cache.hpp"
#include <cassert>
#include <iostream>

namespace ink_state = b70::ink_state;
namespace ink_df2 {
// Use small rows in the fixture; keep all production indexing and window sizes.
inline constexpr int WIN = 2048, FCAT = 4;
}
namespace sycl {
struct queue {
    void memcpy(void* d, const void* s, size_t bytes) { std::memcpy(d, s, bytes); }
    void wait_and_throw() {}
};
}
struct Rank {
    struct Device { sycl::queue q; } dc;
    std::vector<float> storage;
    float* tap_ring = nullptr;
    float* taps = nullptr;
    template <class T> T* alloc(size_t elems) {
        storage.resize(elems, -1.0f);
        return storage.data();
    }
};
struct Draft {
    int first = -1, end = -1;
    void inject(const float* src, int p, int n) {
        if (first < 0) first = end = p;
        assert(p == end && n > 0);
        for (int j = 0; j < n; ++j)
            for (int d = 0; d < ink_df2::FCAT; ++d)
                assert(src[ink_df2::FCAT * j + d] == float(ink_df2::FCAT * (p + j) + d));
        end += n;
    }
};
struct Graph {
    bool keep_tap_ring_ = true;
    int capacity, position = 0, batch = 31, tap_lo = 0, tap_hi = 0;
    Rank rank;
    std::vector<Rank*> ranks;
    Draft draft;
    Draft* df2 = &draft;
    explicit Graph(int ctx) : capacity(ctx), ranks{&rank} {}
    Rank& r0() { return rank; }
    METHODS
    RING_PUT
    void restore_taps(int n, int tc, const b70::ink_state::State& st) {
        auto& d = r0();
        RESTORE
    }
};
static std::vector<float> rows(int first, int end) {
    std::vector<float> out(size_t(end - first) * ink_df2::FCAT);
    for (size_t i = 0; i < out.size(); ++i) out[i] = float(first * ink_df2::FCAT + int(i));
    return out;
}
int main() {
    using namespace ink_df2;
    for (const int ctx : {1, 73, 512, 1024, 1537, WIN - 1, WIN, WIN + 1, 4097, 65536}) {
        Graph g(ctx);
        g.keep_draft_context();
        assert(g.rank.storage.size() == size_t(std::min(ctx, WIN)) * FCAT);
        for (int n : {1, std::max(1, ctx - 1), ctx}) {
            for (int p = std::max(0, n - WIN); p < n;) {
                const int count = std::min(n - p, 31);
                const auto src = rows(p, p + count);
                g.ring_put(p, count, src.data());
                p += count;
            }
            g.position = n;
            g.tap_hi = n;
            g.tap_lo = std::max(0, n - WIN);
            const int tc = g.state_tap_rows();
            assert(tc == std::min(n, WIN - 1));
            const auto want = rows(n - tc, n);
            b70::ink_state::State st;
            st.taps.resize(want.size());
            b70::ink_state::slot_runs(n - tc, n, WIN - 1, [&](int64_t sl, int64_t first, int64_t count) {
                assert(size_t(sl + count) * FCAT <= g.rank.storage.size());
                std::copy_n(g.rank.tap_ring + size_t(sl) * FCAT, size_t(count) * FCAT,
                            st.taps.data() + size_t(first) * FCAT);
            });
            assert(std::equal(want.begin(), want.end(), st.taps.data()));
            Graph dest(ctx);
            dest.keep_draft_context();
            dest.restore_taps(n, tc, st);
            assert(dest.draft.first == n - tc && dest.draft.end == n && dest.tap_lo == n - tc);
        }
    }
    std::cout << "30 capacity/prompt pairs passed capture and restore\n";
}
"""


def main():
    source = (ENGINE / "src/models/inkling2_graph.hpp").read_text()

    def extract(start, end, offset=0):
        i = source.index(start, offset)
        return source[i:source.index(end, i)]

    defs = extract("    void keep_draft_context()", "    // The header of")
    defs += extract("    int state_tap_rows() const", "    // Taps of rows")
    ring = extract("    void ring_put(", "    Inkling2Rank& r0")
    restored = extract("                    if (d.tap_ring) {", " else {   // no ring kept:",
                       source.index("    int32_t restore_state("))
    prelude = """
namespace b70::ink_state {
template <class Q> void copy_wait(Q& q, void* d, const void* s, size_t bytes) {
    q.memcpy(d, s, bytes);
    q.wait_and_throw();
}
}
"""
    code = HARNESS.replace("#include <iostream>", "#include <iostream>\n" + prelude)
    code = code.replace("METHODS", defs).replace("RING_PUT", ring).replace("RESTORE", restored)
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        cpp, exe = work / "test.cpp", work / "test"
        cpp.write_text(code)
        flags = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
                 if os.getenv("SANITIZE") == "1" else [])
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DB70_SHARED_HOST_ONLY", "-I", ENGINE / "src/models", *include_flags(), *flags, cpp, "-o", exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()
