"""CPU regressions for native Inkling cache-load reporting and restore."""
import os
from pathlib import Path
from arcane_include import include_flags
from inkling2_prefill_fixture import prefill_ring_guard
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
#include "inkling2_cache.hpp"
#include <cassert>
#include <chrono>
#include <fstream>

using namespace b70::ink_state;
namespace ink_state = b70::ink_state;  // production names, as inside namespace b70
using b70::env_int;
using Ids = std::vector<int32_t>;
static size_t read_bytes;
extern "C" ssize_t __real_read(int, void*, size_t);
extern "C" ssize_t __wrap_read(int fd, void* buf, size_t n) {
    const ssize_t r = __real_read(fd, buf, n);
    if (r > 0) read_bytes += size_t(r);
    return r;
}

static Geometry geometry() {
    Geometry g{};
    g.applications = 1;
    g.vocab = 8;
    g.kv_width = 128;
    g.conv_stride = 4;
    g.keep[0] = 1;
    return g;
}
struct Graph {
    bool sampling_active() const { return false; } // This harness tests the greedy cache path.
    bool keep_tap_ring_ = false;
    void set_keep_tap_ring(bool v) noexcept { keep_tap_ring_ = v; }
    bool keeps_tap_ring() const noexcept { return keep_tap_ring_; }
    int pos = 0;
    uint64_t picture = 42;
    int current_pos() const { return pos; }
    size_t capture_bytes() const { return 0; }
    Geometry state_geometry() const { return geometry(); }
    bool state_matches(const State& s, const Ids& ids) const {
        return s.fits(ids) && (s.pictures.empty() || s.pictures[0].digest == picture);
    }
    int32_t restore_state(const State& s) {
        assert(s.kv.count != 0 && s.kv.data()[0] == 0x3c00);
        pos = int(s.h.n);
        return int32_t(s.h.next);
    }
    State capture_state(const Ids&) { std::abort(); }
};
using Inkling2Graph = Graph;
// @prefill_guard
struct Subject {
    Graph g; Graph* graph = &g;
    std::string cache_load_path, cache_save_path;
    size_t max_ctx = 8192;
    int cur_pos = 0;
    bool snapshots = false;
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
        return 5;
    }
    void init_cache(const std::string& cache_load, bool serve_mode) {
        Graph* g = &this->g;
        PRODUCTION_STARTUP
    }
    PRODUCTION_PREFILL
};

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string file = argv[1];
    State s;
    s.tokens.assign(4096, 3);
    s.tokens[23] = picture_id0;
    s.pictures = {{23, 42}};
    s.h.picture_count = s.pictures.size();
    s.h.n = s.tokens.size();
    s.h.count[0] = s.tokens.size();
    s.h.applications = 1;
    s.h.vocab = 8;
    s.h.next = 7;
    s.h.kv_width = 128;
    s.h.conv_stride = 4;
    s.conv.resize(4);
    std::fill_n(s.conv.data(), s.conv.count, 0.0f);
    s.kv.resize(s.kv_halfs());
    std::fill_n(s.kv.data(), s.kv.count, uint16_t{0x3c00});
    s.logits.resize(8);
    for (int i = 0; i < 8; ++i) s.logits.data()[i] = float(i);
    assert(save_file(s, file) == s.bytes());

    const auto startup = [&](const char* cap, bool automatic) {
        assert(::setenv("INK_SNAP_MAX_MB", cap, 1) == 0);
        Subject x;
        x.snapshots = automatic;
        read_bytes = 0;
        x.init_cache(file, true);
        assert(x.held.tokens == s.tokens && x.held.bytes() == s.bytes() && read_bytes == s.bytes());
    };
    startup("1", true);
    startup("4", true);
    startup("4", false);

    Subject deferred;
    read_bytes = 0;
    deferred.init_cache(file, false);
    assert(read_bytes == 0 && !deferred.held.held() && deferred.cache_load_path == file);
    assert(::unsetenv("INK_SNAP_MAX_MB") == 0);

    const auto hit = [&](const Ids& ids, int expected) {
        Subject x;
        x.cache_load_path = file;
        read_bytes = 0;
        assert(x.prefill(ids) == expected);
        assert(!x.g.keeps_tap_ring());
        assert(x.last_prefill.restored == s.tokens.size());
        assert(x.last_prefill.evaluated == ids.size() - s.tokens.size());
        assert(x.cur_pos == int(ids.size()) && read_bytes == s.bytes());
    };
    hit(s.tokens, 7);
    Ids ids = s.tokens;
    ids.push_back(2);
    hit(ids, 5);

    const auto miss = [&](const Ids& input, uint64_t picture) {
        Subject x;
        x.cache_load_path = file;
        x.g.picture = picture;
        read_bytes = 0;
        try {
            x.prefill(input);
            std::abort();
        } catch (const std::invalid_argument& e) {
            assert(std::string(e.what()).find("the prompt does not start with its 4096 tokens") != std::string::npos);
        }
        assert(!x.g.keeps_tap_ring());
        assert(x.g.pos == 0 && x.last_prefill.restored == 0);
        const size_t prefix = sizeof(Header) + s.tokens.size() * sizeof(int32_t) + sizeof(PictureSlot);
        if (read_bytes != prefix) {
            std::fprintf(stderr, "cache mismatch read %zu bytes, expected %zu\n", read_bytes, prefix);
            std::exit(1);
        }
    };
    ids[0] = 4;
    miss(ids, 42);
    miss(Ids{3}, 42);
    miss(s.tokens, 99);

    // A matching prefix still requires the complete payload checksum.
    {
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        assert(f);
        f.seekp(-1, std::ios::end);
        f.put(0);
        assert(f);
    }
    Subject x;
    x.cache_load_path = file;
    read_bytes = 0;
    try {
        x.prefill(s.tokens);
        std::abort();
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("payload checksum mismatch") != std::string::npos);
    }
    assert(!x.g.keeps_tap_ring());
    assert(x.g.pos == 0 && read_bytes == s.bytes());
}
"""


def production_prefill(cpp):
    """NativeInklingEngine::prefill (out of line in src/models/inkling2_tu.cpp since Wave-8Z), as an in-class member."""
    head = "int32_t NativeInklingEngine::prefill(const std::vector<int32_t>& toks)"
    start = cpp.index("\n" + head) + 1
    end = cpp.index("\nint32_t NativeInklingEngine::feed(", start)
    return cpp[start:end].replace("NativeInklingEngine::prefill(", "prefill(", 1)


def main():
    source = ENGINE / "src/models/inkling2_tu.cpp"
    cpp = source.read_text()
    snippet = production_prefill(cpp)
    init = cpp.index("        if (!cache_load.empty()) {")
    init_end = cpp.index("        graph = std::move(g);", init)
    assert "load_file_checked_prefix" in snippet
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        test, exe = work / "test.cpp", work / "test"
        test.write_text(HARNESS.replace("// @prefill_guard", prefill_ring_guard(cpp))
                        .replace("PRODUCTION_PREFILL", snippet)
                        .replace("PRODUCTION_STARTUP", cpp[init:init_end]))
        flags = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
                 if os.getenv("SANITIZE") == "1" else [])
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DB70_SHARED_HOST_ONLY", "-I", ENGINE / "src/models", *include_flags(), *flags,
                        test, "-Wl,--wrap=read", "-o", exe], check=True)
        run = subprocess.run([exe, work / "fixture.ink"], check=True, text=True, stderr=subprocess.PIPE)
        lines = [line.split(" held_bytes=", 1)[-1] for line in run.stderr.splitlines()
                 if "positions held from" in line]
        assert lines == [
            "2114240 auto_enabled=1 auto_limit_bytes=1048576 auto_remaining_bytes=0",
            "2114240 auto_enabled=1 auto_limit_bytes=4194304 auto_remaining_bytes=2080064",
            "2114240 auto_enabled=0 auto_limit_bytes=4194304 auto_remaining_bytes=0",
        ], run.stderr


if __name__ == "__main__":
    main()
