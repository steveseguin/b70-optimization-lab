#!/usr/bin/env python3
"""Host-only CPU unit tests for #797 (max_slice_nums-aware host picture row cache in qwen35_graph.hpp).

Tests the Wave 1B #797 guard in arcane/src/models/qwen35_graph.hpp (Pic::max_slice_nums and the
slice-cap collision check in find_host_rows).

Covers:
  (a) Pic::max_slice_nums defaults to minicpmo_vision::MAX_SLICES (9).
  (b) add_minicpmo_picture captures & validates eff_max_slices via
      validate_max_slice_nums(minicpmo_vision_active_max_slices()) BEFORE lookup/read, sets
      pic.max_slice_nums = eff_max_slices, passes `host_timers ? &host_timers->sha256_rgb_ms : nullptr`
      as the 8th arg to read_rgb, and passes eff_max_slices as the 6th arg to encode_rgb.
  (c)+(d) Extracted find_host_rows / store_host_rows / require_row_mode compiled in a C++20 harness
      with -fsanitize=address,undefined -Werror, checking 9->1, 1->9, 9->4 image-id-collision
      rejections, 9->9 (and 1->1) hits, default-9 compatibility, audio lookup behavior, and
      precision mode switch (same max_slice_nums, changed projector_id -> re-encode + in-place
      store_host_rows with the same row count).
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
GRAPH_PATH = ARCANE / "src/models/qwen35_graph.hpp"
GRAPH = GRAPH_PATH.read_text(encoding="utf-8")
CXX = os.environ.get("CXX_HOST", "g++")


def block(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin:text.index(end, begin) + len(end)]


def compact_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


def call_args_list(body: str, fn_name: str) -> list[str]:
    """Return the top-level comma-separated argument lists of every call to `fn_name` in `body`."""
    results: list[str] = []
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", body):
        open_idx = body.index("(", m.start())
        depth = 0
        quote = None
        escaped = False
        arg_start = open_idx + 1
        args: list[str] = []
        for i in range(open_idx, len(body)):
            ch = body[i]
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                continue
            if ch in ('"', "'"):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    tail = body[arg_start:i].strip()
                    if tail or args:
                        args.append(tail)
                    results.append(args)
                    break
            elif ch == "," and depth == 1:
                args.append(body[arg_start:i].strip())
                arg_start = i + 1
        else:
            raise AssertionError(f"unbalanced parentheses in call to {fn_name}")
    if not results:
        raise AssertionError(f"call to {fn_name} not found")
    return results


HARNESS_SRC = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace b70 {
inline bool g_fast_fp16 = false;
inline bool vit_fast_fp16_enabled() { return g_fast_fp16; }
inline uint64_t vit_fast_fp16_identity(uint64_t base) { return base ^ 0x4650363149464650ull; }
}

namespace b70::minicpmo_slice_cache { enum class PrecisionMode : uint8_t { Lossless = 0, Balanced = 1, Speed = 2 }; }
namespace minicpmo_vision {
inline constexpr int MAX_SLICES = 9;
}

namespace minicpmo_canvas {
struct CanvasImageSpec { int thumb_tokens = 0; };
}

namespace q35_vision {
struct MropePicture { int32_t first_id = 0; int grid_t = 1, grid_h = 0, grid_w = 0; };
}

struct FakeVisionEncoder {
    uint64_t identity = 12345;
    uint64_t projector_identity() const { return identity; }
};
struct FakeQueue { void wait_and_throw() {} };
struct FakeDev { FakeQueue q; };
struct FakeCfg { int n_embd = 4; };

struct Graph {
    @MINICPMO_CONSTANTS@

    @PIC_STRUCT@

    struct PictureRow {
        const float* data;
        int32_t end_id;
        q35_vision::MropePicture pic;
        uint32_t key = 0;
        bool is_audio = false;
    };

    FakeCfg cfg;
    std::vector<FakeDev> devs = {FakeDev{}};
    std::unique_ptr<FakeVisionEncoder> vision_ = std::make_unique<FakeVisionEncoder>();
    bool minicpmo_vision_ = true;
    bool minicpmo_audio_ = true;
    int quality_mode = 0;
    static b70::minicpmo_slice_cache::PrecisionMode minicpmo_precision_mode(int m) {
        return b70::minicpmo_slice_cache::PrecisionMode(m);
    }
    std::unordered_map<uint32_t, Pic> pics_;
    std::unordered_map<uint32_t, Pic> auds_;
    std::unordered_map<int32_t, PictureRow> picture_rows;
    static constexpr int32_t picture_id0 = int32_t(1) << 30;
    int32_t next_picture_id_ = picture_id0;
    size_t picture_bytes_ = 0;
    size_t audio_bytes_ = 0;
    size_t picture_host_cap_ = size_t(256) << 20;
    uint64_t picture_clock_ = 0;

    void trim_picture_host_cache() {}
    void trim_audio_host_cache() {}

    @REQUIRE_PICTURE_MODE@

    @REQUIRE_ROW_MODE@

    @FIND_HOST_ROWS@

    @STORE_HOST_ROWS@
};

using Pic = Graph::Pic;

static Graph::Pic make_pic(int count, uint64_t projector_id, int max_slice_nums,
                           const std::string& raw_content, float seed) {
    Graph::Pic p;
    p.count = count;
    p.rows.resize(size_t(count) * size_t(4));
    for (size_t i = 0; i < p.rows.size(); ++i) p.rows[i] = seed + float(i);
    p.projector_id = projector_id;
    p.max_slice_nums = max_slice_nums;
    p.raw_content = raw_content;
    p.chunk_counts = {count};
    return p;
}

template <typename F>
static bool throws_with(F&& fn, const char* needle) {
    try {
        (void)fn();
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

template <typename F>
static bool throws_invalid(F&& fn) {
    try {
        (void)fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    // (a) Pic::max_slice_nums default is minicpmo_vision::MAX_SLICES (9).
    static_assert(minicpmo_vision::MAX_SLICES == 9, "MAX_SLICES stub is 9");
    CHECK(Pic{}.max_slice_nums == minicpmo_vision::MAX_SLICES);
    CHECK(Pic{}.max_slice_nums == 9);

    Graph g;
    b70::g_fast_fp16 = false;
    const uint64_t vis_exact = Graph::minicpmo_identity(Graph::kMiniCpmOVisionId, false);
    const uint64_t vis_fast = Graph::minicpmo_identity(Graph::kMiniCpmOVisionId, true);
    const uint64_t aud_exact = Graph::minicpmo_identity(Graph::kMiniCpmOAudioId, false);
    CHECK(vis_exact != vis_fast);

    // 9->9 hit on default-9 stored entry, including default-constructed Pic lookup.
    const Pic& held1 = g.store_host_rows(1, make_pic(8, vis_exact, 9, "rgb-A", 1.0f), false);
    CHECK(held1.count == 8 && held1.max_slice_nums == 9);
    Pic want9 = make_pic(8, vis_exact, 9, "rgb-A", 0.0f);
    const Pic* hit = g.find_host_rows(1, want9, false);
    CHECK(hit == &held1);
    CHECK(hit->max_slice_nums == 9 && hit->count == 8);
    CHECK(hit->rows[0] == 1.0f && hit->rows[31] == 32.0f);

    Pic default_want;
    default_want.raw_content = "rgb-A";
    default_want.projector_id = vis_exact;
    CHECK(default_want.max_slice_nums == 9);
    CHECK(g.find_host_rows(1, default_want, false) == &held1);

    // 9->1 and 9->4 collisions: rejected with image-id-collision, never return stale rows.
    Pic want1 = make_pic(2, vis_exact, 1, "rgb-A", 0.0f);
    Pic want4 = make_pic(4, vis_exact, 4, "rgb-A", 0.0f);
    CHECK(throws_with([&] { return g.find_host_rows(1, want1, false); }, "image-id-collision"));
    CHECK(throws_with([&] { return g.find_host_rows(1, want4, false); }, "image-id-collision"));
    CHECK(g.pics_.at(1).max_slice_nums == 9 && g.pics_.at(1).rows[0] == 1.0f);

    // 1->9 collision and 1->1 hit on key 2 (stored at max_slice_nums = 1).
    g.store_host_rows(2, make_pic(3, vis_exact, 1, "rgb-B", 50.0f), false);
    Pic want9_b = make_pic(8, vis_exact, 9, "rgb-B", 0.0f);
    CHECK(throws_with([&] { return g.find_host_rows(2, want9_b, false); }, "image-id-collision"));
    Pic want1_b = make_pic(3, vis_exact, 1, "rgb-B", 0.0f);
    const Pic* hit2 = g.find_host_rows(2, want1_b, false);
    CHECK(hit2 != nullptr && hit2->max_slice_nums == 1 && hit2->count == 3 && hit2->rows[0] == 50.0f);

    // 4->9 collision and 4->4 hit on key 3 (stored at max_slice_nums = 4).
    g.store_host_rows(3, make_pic(5, vis_exact, 4, "rgb-C", 70.0f), false);
    Pic want9_c = make_pic(8, vis_exact, 9, "rgb-C", 0.0f);
    CHECK(throws_with([&] { return g.find_host_rows(3, want9_c, false); }, "image-id-collision"));
    Pic want4_c = make_pic(5, vis_exact, 4, "rgb-C", 0.0f);
    CHECK(g.find_host_rows(3, want4_c, false) != nullptr);

    // raw_content mismatch on same max_slice_nums still image-id-collision.
    Pic want_other_raw = make_pic(8, vis_exact, 9, "rgb-DIFFERENT", 0.0f);
    CHECK(throws_with([&] { return g.find_host_rows(1, want_other_raw, false); }, "image-id-collision"));

    // Audio lookup behavior preserved: max_slice_nums is not a vision-slice gate for audio.
    g.store_host_rows(7, make_pic(4, aud_exact, 9, "wav-A", 100.0f), true);
    Pic awant_slices1 = make_pic(4, aud_exact, 1, "wav-A", 0.0f);
    const Pic* ahit = g.find_host_rows(7, awant_slices1, true);
    CHECK(ahit != nullptr && ahit->rows[0] == 100.0f && ahit->count == 4);
    CHECK(g.find_host_rows(7, make_pic(4, 0xdeadbeefull, 9, "wav-A", 0.0f), true) == nullptr);
    CHECK(throws_with([&] { return g.find_host_rows(7, make_pic(4, aud_exact, 9, "wav-OTHER", 0.0f), true); },
                      "audio-id-collision"));
    g.require_row_mode(7, true);  // audio precision matches -> no throw
    b70::g_fast_fp16 = true;
    CHECK(throws_invalid([&] { g.require_row_mode(7, true); return 0; }));
    b70::g_fast_fp16 = false;

    // Precision mode switch with same max_slice_nums (9): find returns nullptr (re-encode allowed, not
    // collision), require_row_mode guards stale precision, store_host_rows succeeds with same count.
    const int32_t first_id_before = held1.first_id;
    CHECK(g.find_host_rows(1, want9, false) != nullptr);
    g.require_row_mode(1, false);

    b70::g_fast_fp16 = true;
    CHECK(throws_invalid([&] { g.require_row_mode(1, false); return 0; }));
    Pic want9_fast = make_pic(8, vis_fast, 9, "rgb-A", 0.0f);
    CHECK(g.find_host_rows(1, want9_fast, false) == nullptr);

    const Pic& rest = g.store_host_rows(1, make_pic(8, vis_fast, 9, "rgb-A", 500.0f), false);
    CHECK(rest.count == 8 && rest.max_slice_nums == 9);
    CHECK(rest.first_id == first_id_before);
    CHECK(rest.projector_id == vis_fast);
    CHECK(rest.rows[0] == 500.0f && rest.rows[31] == 531.0f);
    g.require_row_mode(1, false);
    CHECK(g.find_host_rows(1, want9_fast, false) == &rest);
    CHECK(throws_with([&] { return g.find_host_rows(1, want1, false); }, "image-id-collision"));

    // Same precision-mode re-encode contract on a max_slice_nums = 1 entry (key 2).
    b70::g_fast_fp16 = false;
    g.require_row_mode(2, false);
    b70::g_fast_fp16 = true;
    Pic want1_b_fast = make_pic(3, vis_fast, 1, "rgb-B", 0.0f);
    CHECK(g.find_host_rows(2, want1_b_fast, false) == nullptr);
    const Pic& rest2 = g.store_host_rows(2, make_pic(3, vis_fast, 1, "rgb-B", 600.0f), false);
    CHECK(rest2.count == 3 && rest2.max_slice_nums == 1 && rest2.rows[0] == 600.0f);
    CHECK(g.find_host_rows(2, want1_b_fast, false) == &rest2);
    g.require_row_mode(2, false);

    // Wave 7 v2 (F3): require_row_mode rejects quality_mode drift even when fast_fp16 is unchanged.
    b70::g_fast_fp16 = false;
    g.store_host_rows(9, make_pic(2, vis_exact, 9, "rgb-Q", 1.0f), false);
    g.require_row_mode(9, false);
    g.quality_mode = 1;
    CHECK(throws_invalid([&] { g.require_row_mode(9, false); return 0; }));
    g.store_host_rows(9, make_pic(2, Graph::minicpmo_identity(Graph::kMiniCpmOVisionId, false, b70::minicpmo_slice_cache::PrecisionMode::Balanced), 9, "rgb-Q", 1.0f), false);
    g.require_row_mode(9, false);
    std::puts("all #797 host row cache checks passed");
    return 0;
}
"""


def build_harness_src() -> str:
    constants = block(GRAPH, "    static constexpr uint64_t kMiniCpmOVisionId", "\n    }\n")
    pic_struct = block(GRAPH, "    struct Pic {", "\n    };")
    req_pic_mode = block(GRAPH, "    void require_picture_mode(", "\n    }\n")
    req_row_mode = block(GRAPH, "    void require_row_mode(", "\n    }\n")
    find_rows = block(GRAPH, "    const Pic* find_host_rows(", "\n    }\n")
    store_rows = block(GRAPH, "    const Pic& store_host_rows(", "\n    }\n")
    return (HARNESS_SRC
            .replace("@MINICPMO_CONSTANTS@", constants)
            .replace("@PIC_STRUCT@", pic_struct)
            .replace("@REQUIRE_PICTURE_MODE@", req_pic_mode)
            .replace("@REQUIRE_ROW_MODE@", req_row_mode)
            .replace("@FIND_HOST_ROWS@", find_rows)
            .replace("@STORE_HOST_ROWS@", store_rows))


class Issue797HostRowCache(unittest.TestCase):
    def test_a_pic_max_slice_nums_default(self):
        pic_struct = block(GRAPH, "    struct Pic {", "\n    };")
        m = re.search(r"\bint\s+max_slice_nums\s*=\s*([^;]+);", pic_struct)
        self.assertIsNotNone(m, "Pic must declare `int max_slice_nums = ...`")
        default_expr = compact_ws(m.group(1))
        self.assertIn(default_expr, {"minicpmo_vision::MAX_SLICES", "MAX_SLICES", "9"})

    def test_b_add_minicpmo_picture_wiring(self):
        body = block(GRAPH, "    void add_minicpmo_picture(", "\n    }\n")
        eff_re = re.compile(
            r"\b(?:const\s+)?(?:int|auto)\s+eff_max_slices\s*=\s*"
            r"(?:minicpmo_vision::)?validate_max_slice_nums\s*\(\s*"
            r"(?:::b70::)?minicpmo_vision_active_max_slices\s*\(\s*\)\s*\)"
        )
        m_eff = eff_re.search(body)
        self.assertIsNotNone(
            m_eff, "eff_max_slices must be validated via validate_max_slice_nums(minicpmo_vision_active_max_slices())")

        m_assign = re.search(r"\bpic\.max_slice_nums\s*=\s*eff_max_slices\s*;", body)
        self.assertIsNotNone(m_assign, "add_minicpmo_picture must set pic.max_slice_nums = eff_max_slices;")

        pos_lookup = body.index("find_host_rows(")
        pos_read = body.index("read_rgb(")
        pos_encode = body.index("encode_rgb(")
        self.assertLess(m_eff.start(), pos_read, "eff_max_slices must be validated BEFORE read_rgb")
        self.assertLess(m_eff.start(), pos_lookup, "eff_max_slices must be validated BEFORE host row lookup")
        self.assertLess(m_assign.start(), pos_lookup, "pic.max_slice_nums must be set BEFORE find_host_rows lookup")
        self.assertLess(m_assign.start(), pos_encode, "pic.max_slice_nums must be set BEFORE encode_rgb")

        read_calls = call_args_list(body, "read_rgb")
        self.assertTrue(any(len(a) == 8 for a in read_calls), f"expected 8-arg read_rgb call, got {read_calls}")
        read8 = next(a for a in read_calls if len(a) == 8)
        self.assertEqual(compact_ws(read8[7]), "host_timers?&host_timers->sha256_rgb_ms:nullptr")

        enc_calls = call_args_list(body, "encode_rgb")
        self.assertTrue(any(len(a) >= 6 for a in enc_calls), f"expected encode_rgb with 6th arg, got {enc_calls}")
        for enc in enc_calls:
            if len(enc) >= 6:
                self.assertEqual(compact_ws(enc[5]), "eff_max_slices")

    def test_c_find_host_rows_source_guard(self):
        find_src = block(GRAPH, "    const Pic* find_host_rows(", "\n    }\n")
        self.assertIn("max_slice_nums", find_src)
        self.assertIn("image-id-collision", find_src)

    def test_d_extracted_host_cache_sanitized_harness(self):
        if shutil.which(CXX) is None:
            self.skipTest(f"C++ compiler {CXX} not available")
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "issue797_host_rows"
            cmd = [
                CXX, "-std=c++20", "-O1", "-g",
                "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined",
                "-x", "c++", "-", "-o", str(bin_path),
            ]
            build = subprocess.run(cmd, input=build_harness_src(), text=True, capture_output=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            env = dict(os.environ, UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=60, env=env)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("all #797 host row cache checks passed", proc.stdout)


if __name__ == "__main__":
    unittest.main()
