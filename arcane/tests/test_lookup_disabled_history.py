"""Check production lookup history guards with a host-only prefill/cache fixture."""

from pathlib import Path
import os
import shlex
import subprocess
import tempfile


def method(source, signature):
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 0
    for i in range(brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start:i + 1]
    raise AssertionError(signature)


ROOT = Path(__file__).resolve().parents[1]
CPP = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

struct Cache {
    struct Stats { size_t evaluated = 0; } last;
    std::vector<int32_t> tokens;
    void invalidate() { tokens.clear(); }
    void on_tokens(int, const int32_t* p, int n) { tokens.insert(tokens.end(), p, p+n); }
};

namespace hc_glue {
template<class Graph>
int32_t prefill(Graph& g, const int32_t* tokens, size_t n, int, int) {
    assert(g.prefilling());
    // Simulate restoring the first 3 positions, then running two new rows.
    int restored = g.use_cache ? 3 : 0;
    if (restored) {
        g.cur_pos += restored;
        g.hc.on_tokens(1, tokens, restored);
    }
    int rows = g.fail ? 2 : static_cast<int>(n) - restored;
    g.commit_tokens(tokens + restored, rows);
    if (g.fail) throw std::runtime_error("later prefill chunk failed");
    return 17;
}
}

template<class Graph>
void check() {
    const int32_t tokens[] = {1, 3, 5, 7, 9, 11, 13, 15, 17};
    for (int mode : {0, 5})
        for (bool cache : {false, true})
            for (bool fail : {false, true}) {
                Graph g;
                g.lookup_draft_k_ = mode;
                g.use_cache = cache;
                g.fail = fail;
                try {
                    assert(g.prefill_tokens(tokens, 8, 2) == 17);
                    assert(!fail);
                } catch (const std::runtime_error&) {
                    assert(fail);
                }
                assert(!g.prefilling());
                int committed = fail ? 2 + (cache ? 3 : 0) : 8;
                assert(g.cur_pos == committed);
                g.commit_tokens(tokens + committed, 1);
                assert(g.cur_pos == committed + 1);
                std::vector<int32_t> expected(tokens, tokens + committed + 1);
                assert(g.hc.tokens == expected);
                if (mode) {
                    assert(g.lookup_hist_ == expected);
                } else {
                    assert(g.lookup_hist_.empty());
                    assert(g.lookup_hist_.capacity() == 0);
                }
            }
}
"""


# Wave-16P: LFM3's prefill/commit read picture state and filter history through append_lookup_history.
# This fixture is text-only (no vision encoder), so the picture-prefill branch must never run.
LFM3_VISION_STUB = """
    struct {{ int vocab_size = 64; }} cfg;
    bool vision_ = false, seq_had_picture_ = false;
    size_t last_cut_len_ = 0;
    int32_t forward_chunk(const int32_t*, int, bool) {{ throw std::logic_error("unexpected picture prefill"); }}
    int32_t lfm3_prefill(const int32_t* tokens, size_t n, int max_chunk) {{
        return hc_glue::prefill(*this, tokens, n, max_chunk, chunk_limit);
    }}
    {append}
"""


def main():
    graph_types = (
        ("mla_moe_graph", "MlaMoeGraph", "in_prefill", None),
        ("lfm3_graph", "Lfm3Graph", "in_prefill_", LFM3_VISION_STUB),
    )
    for file_name, graph, prefill_flag, stub in graph_types:
        source = (ROOT / "src" / "models" / (file_name + ".hpp")).read_text()
        extra = stub.format(append=method(source, "void append_lookup_history(")) if stub else ""
        generated = CPP + f"""
struct {graph} {{
    int lookup_draft_k_ = 0, cur_pos = 0, max_ctx = 64;
    static constexpr int chunk_limit = 32, MAX_PREFILL_CHUNK = 32;
    static constexpr int wide_slots = 1;  // MLA forwards this value to its host cache.
    std::vector<int32_t> lookup_hist_;
    bool {prefill_flag} = false, use_cache = false, fail = false;
    bool prefilling() const {{ return {prefill_flag}; }}
    Cache hc;
{extra}
    {method(source, "void commit_tokens(")}
    {method(source, "int32_t prefill_tokens(").replace(" override", "")}
}};
int main() {{ check<{graph}>(); }}
"""
        with tempfile.TemporaryDirectory() as path:
            src = Path(path) / "test.cpp"
            exe = Path(path) / "test"
            src.write_text(generated)
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            extra = shlex.split(os.environ.get("CXXFLAGS", ""))
            subprocess.run(compiler + ["-std=c++20", "-Wall", "-Wextra", "-Werror"]
                           + extra + [str(src), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
        print(f"{graph}: 8 cases passed (host cache/queue fixture)")


if __name__ == "__main__":
    main()
