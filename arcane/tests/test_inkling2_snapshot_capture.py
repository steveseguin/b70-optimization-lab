"""CPU-only test of the production Inkling prefill/save/snapshot control flow."""
import os
from pathlib import Path
from arcane_include import include_flags
from inkling2_prefill_fixture import prefill_ring_guard
import subprocess
import sys
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
using namespace b70::ink_state;
namespace ink_state = b70::ink_state;  // production names, as inside namespace b70
using b70::env_int;
using Ids = std::vector<int32_t>;
struct Graph {
    int pos = 0;
    int captures = 0;
    bool sampling = false;
    bool keep_tap_ring_ = false;
    void set_keep_tap_ring(bool v) noexcept { keep_tap_ring_ = v; }
    bool keeps_tap_ring() const noexcept { return keep_tap_ring_; }
    bool sampling_active() const { return sampling; }
    size_t admission = 1000;
    int current_pos() const { return pos; }
    size_t capture_bytes() const { return admission; }
    Geometry state_geometry() const { return {}; }  // explicit cache-load is tested elsewhere
    bool state_matches(const State& s, const Ids& ids) const { return s.fits(ids); }
    int32_t restore_state(const State& s) { pos = int(s.h.n); return int32_t(s.h.next); }
    State capture_state(const Ids& ids) {
        assert(pos == static_cast<int>(ids.size()));
        ++captures;
        State s;
        s.h.n = ids.size();
        s.h.vocab = 8;
        s.h.next = 7;
        s.h.applications = 1;
        s.h.kv_width = 2;
        s.h.conv_stride = 4;
        s.h.count[0] = ids.size();
        s.tokens = ids;
        s.conv.resize(4);
        s.kv.resize(s.kv_halfs());
        std::fill_n(s.conv.data(), s.conv.count, 1.25f);
        std::fill_n(s.kv.data(), s.kv.count, uint16_t{0x3c00});
        s.logits.resize(8);
        for (int i = 0; i < 8; ++i) s.logits.data()[i] = float(i);
        return s;
    }
};
using Inkling2Graph = Graph;
// @prefill_guard
struct Subject {
    Graph g; Graph* graph = &g;
    std::string cache_load_path, cache_save_path;
    size_t max_ctx = 512;
    int cur_pos = 0;
    bool snapshots = true;
    Snapshot<Graph> snap;
    State held;
    struct Timing {
        size_t restored = 0, evaluated = 0;
        double restore_ms = 0, keep_ms = 0;
    } last_prefill;
    Subject* impl = this;
    static Graph* ink(Graph* p) { return p; }
    int32_t feed(const Ids& ids, size_t from) {
        assert(g.keeps_tap_ring());
        assert(from == static_cast<size_t>(g.pos));
        g.pos = int(ids.size());
        return g.sampling ? 5 : 7;
    }
    PRODUCTION_PREFILL
};

std::string bytes(const std::string& file) {
    std::ifstream f(file,std::ios::binary);
    assert(f);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string path = argv[1];
    const Ids ids(32, 3);
    ::setenv("INK_SNAP_MIN","16",1);
    ::setenv("INK_SNAP_MAX_MB","1",1);
    ::unsetenv("INK_SNAP");
    Subject both;
    both.cache_save_path = path+"/both";
    assert(both.prefill(ids)==7 && both.snap.st.tokens == ids);
    assert(!both.g.keeps_tap_ring());
    assert(both.g.captures == 1);
    assert(both.cache_save_path.empty());
    assert(both.last_prefill.restored == 0 && both.last_prefill.evaluated == ids.size());
    assert(both.last_prefill.keep_ms >= 0);
    const std::string original = bytes(path+"/both");
    assert(original.size() == both.snap.st.bytes());
    Subject only_file;
    only_file.snapshots = false;
    only_file.cache_save_path = path+"/file";
    assert(only_file.prefill(ids)==7 && only_file.g.captures==1 && !only_file.snap.st.held());
    assert(!only_file.g.keeps_tap_ring());
    assert(bytes(path+"/file") == original);
    Subject only_snap;
    assert(only_snap.prefill(ids)==7 && only_snap.g.captures==1 && only_snap.snap.st.tokens==ids);
    assert(!only_snap.g.keeps_tap_ring());
    Subject oversized;
    oversized.g.admission=(1u<<20)+1;
    oversized.cache_save_path = path+"/over";
    assert(oversized.prefill(ids)==7 && oversized.g.captures==1 && !oversized.snap.st.held());
    assert(!oversized.g.keeps_tap_ring());
    assert(bytes(path+"/over")==original);
    Subject small;
    small.cache_save_path=path+"/small";
    assert(small.prefill(Ids(15,3))==7 && small.g.captures==1 && !small.snap.st.held());
    assert(!small.g.keeps_tap_ring());
    Subject full_hit;
    full_hit.held=std::move(only_snap.snap.st);
    full_hit.cache_save_path=path+"/hit";
    assert(full_hit.prefill(ids)==7 && full_hit.g.captures==1 && !full_hit.snap.st.held());
    assert(!full_hit.g.keeps_tap_ring());
    assert(full_hit.last_prefill.restored==ids.size() && full_hit.last_prefill.evaluated==0);
    assert(bytes(path+"/hit")==original);
    Subject failed;
    failed.cache_save_path=path+"/does-not-exist/file";
    bool bad=false;
    try { failed.prefill(ids); } catch (const std::exception&) { bad=true; }
    assert(!failed.g.keeps_tap_ring());
    assert(bad && !failed.snap.st.held() && !failed.cache_save_path.empty());
    both.g.pos=0;
    Ids longer=ids;
    longer.push_back(2);
    assert(both.prefill(longer)==7 && both.g.captures==2 && both.snap.st.tokens==longer);
    assert(!both.g.keeps_tap_ring());
    assert(both.last_prefill.restored==ids.size() && both.last_prefill.evaluated==1);
    assert(bytes(path+"/both")==original);

    // Sampled requests must neither load nor retain a greedy next-token snapshot.
    both.g.pos = 0;
    both.g.sampling = true;
    both.cache_load_path = path+"/never-load";
    both.cache_save_path = path+"/never-save";
    assert(both.prefill(longer)==5 && both.g.captures==2);
    assert(!both.g.keeps_tap_ring());
    assert(both.last_prefill.restored==0 && both.last_prefill.evaluated==longer.size());
    assert(both.snap.st.tokens==longer && both.snap.st.h.next==7);
    assert(both.cache_load_path==path+"/never-load" && both.cache_save_path==path+"/never-save");
    assert(!std::ifstream(both.cache_save_path));
    both.g.pos = 0;
    both.g.sampling = false;
    both.cache_load_path.clear();
    both.cache_save_path.clear();
    assert(both.prefill(longer)==7 && both.g.captures==2);
    assert(!both.g.keeps_tap_ring());
    assert(both.last_prefill.restored==longer.size() && both.last_prefill.evaluated==0);
}
"""


def production_prefill(cpp):
    """NativeInklingEngine::prefill (out of line in src/models/inkling2_tu.cpp since Wave-8Z), as an in-class member."""
    head = "int32_t NativeInklingEngine::prefill(const std::vector<int32_t>& toks)"
    start = cpp.index("\n" + head) + 1
    end = cpp.index("\nint32_t NativeInklingEngine::feed(", start)
    return cpp[start:end].replace("NativeInklingEngine::prefill(", "prefill(", 1)


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ENGINE / "src/models/inkling2_tu.cpp"
    cpp = source.read_text()
    snippet = production_prefill(cpp)
    assert "last_prefill" in snippet
    prelude = """#include "inkling2_cache.hpp"
#include <cassert>
#include <chrono>
#include <fstream>
#include <iterator>
#include <optional>
"""
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        test = work / "test.cpp"
        exe = work / "test"
        test.write_text(prelude + HARNESS.replace("// @prefill_guard", prefill_ring_guard(cpp))
                        .replace("PRODUCTION_PREFILL", snippet))
        flags = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
                 if os.getenv("SANITIZE") == "1" else [])
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DB70_SHARED_HOST_ONLY", "-I", ENGINE / "src/models", *include_flags(), *flags, test, "-o", exe], check=True)
        subprocess.run([exe, work], check=True)


if __name__ == "__main__":
    main()
