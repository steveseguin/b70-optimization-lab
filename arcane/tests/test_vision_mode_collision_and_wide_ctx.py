#!/usr/bin/env python3
"""CPU regression for #317 and #326. Run the graph methods with host memory and deterministic fake ViT outputs."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"


def section(source, start, stop):
    begin = source.index(start)
    return source[begin:source.index(stop, begin)]


def method(source, signature):
    return section(source, "    " + signature, "\n    }\n").replace(" override", "") + "\n    }\n"


def qwen_graph(source):
    return (section(source, "    struct Pic {", "    std::unique_ptr")
            + section(source, "    struct PictureRow {", "\n")
            + "".join(method(source, name) for name in (
                "void add_picture(", "void add_video(", "void materialize_picture(",
                "void trim_picture_host_cache(", "float* plan_picture_rows(")))


def harness():
    q4, q35, lfm, ink = [(MODELS / f"{name}_graph.hpp").read_text()
                         for name in ("qwen4", "qwen35", "lfm3", "inkling2")]
    qv, lv, iv = [(MODELS / f"{name}_vision.hpp").read_text() for name in ("qwen35", "lfm3", "inkling2")]
    assert q4.count("configure_slot_context();") == 2
    mtp = method(q4, "void forward_wide_batch_mtp(")
    budget = section(mtp, "const int budget =", ";") + ";"
    parts = {
        "wide": method(q4, "void configure_slot_context(") + method(q4, "void validate_wide_rows(")
                + method(q4, "int32_t prefill_slot_chunk("),
        "budget": budget,
        "qwen_io": section(qv, "inline constexpr int C =", "#ifndef B70_QWEN35_VISION_CPU_ONLY\n\nnamespace detail {")
                   + section(qv, "struct MropePicture {", "// Rope positions"),
        "lfm_io": section(lv, "class Sha256 {", "// Pillow ImagingResample"),
        "qwen_id": method(qv, "uint64_t projector_identity()"),
        "lfm_id": method(lv, "const std::array<uint8_t, 32>& projector_identity()"),
        "ink_id": method(iv, "uint64_t projector_identity()"),
        "q4": qwen_graph(q4),
        "q35": qwen_graph(q35),
        "lfm": section(lfm, "    static constexpr int32_t kPictureId0", "    std::unique_ptr")
               + method(lfm, "void add_picture(") + method(lfm, "size_t place_picture("),
        "ink": section(ink, "    struct Picture {", "    static_assert")
               + section(ink, "    static constexpr uint32_t picture_span", "    // The encoder on rank")
               + section(ink, "    void add_picture(int key,", "    // ---- Prefix state").replace(" override", ""),
    }
    cpp = CPP.replace("@qwen_graphs@", "\n".join(
        QWEN.replace("@name@", name).replace("@methods@", parts[name]) for name in ("q4", "q35")))
    for name, body in parts.items():
        cpp = cpp.replace(f"@{name}@", body)
    return cpp


QWEN = r"""
struct @name@ {
    static constexpr int picture_id0 = 100, picture_span = 10000;
    QEncoder encoder, *vision_ = &encoder;
    Device devs[2];
    int tp = 1;
    @methods@
    std::unordered_map<uint32_t, Pic> pics_;
    std::unordered_map<int32_t, PictureRow> picture_rows;
    int32_t next_picture_id_ = picture_id0;
    uint64_t picture_clock_ = 0;
    float slab[16]{}, *picture_slab_ = slab;
    size_t picture_slab_count_ = 0, picture_bytes_ = 0, picture_host_cap_ = sizeof(slab);

    void check(int rows, float value) {
        auto& p = pics_.at(7);
        assert(pics_.size() == 1 && picture_rows.size() == size_t(rows));
        assert(next_picture_id_ == picture_id0 + rows && p.first_id == picture_id0);
        assert(p.d_rows == (picture_slab_count_ ? slab : nullptr));
        assert(picture_bytes_ == (p.d_rows && tp == 1 ? 0 : rows * width * sizeof(float)));
        if (tp > 1) materialize_picture(p);  // populate the lazy peer shadow before switching again
        for (int r = 0; r < rows; ++r) {
            const float* row = picture_rows.at(p.first_id + r).data;
            assert(row == (p.d_rows ? p.d_rows : p.rows.data()) + r * width);
            assert(row[0] == value);
            if (tp > 1) assert(p.rows.at(r * width) == value);
        }
    }
};
"""

CPP = r"""
#include "dense_prefix_ckpt.hpp"
#include "dispatch_m.hpp"
#include "inkling2_vision.hpp"
#include "minicpmo_canvas.hpp"
#include "safetensors.hpp"
#include "vision_shm_ring_consumer.hpp"
#include <cassert>
#include <optional>

namespace b70 {
constexpr int width = 4;
struct { int n_embd = width, vocab_size = 100; } cfg;
struct NoVisionError {};
struct Device {
    struct Queue {
        void memcpy(float* dst, const float* src, size_t n) { std::memcpy(dst, src, n); }
        void wait_and_throw() {}
    } q;
};
namespace vit_preproc {
struct DeviceBytes {
    std::vector<float> data;
    uint8_t* reserve(Device&, size_t bytes) {
        data.resize(bytes / sizeof(float));
        return reinterpret_cast<uint8_t*>(data.data());
    }
};
}
namespace q35_vision { @qwen_io@ }
namespace lfm3_vision { @lfm_io@ }

struct EncodeFailure {};
struct Encoder {
    int calls = 0;
    bool fail = false;
    double last_seconds() const { return 0.25; }
    int max_picture_rows() const { return 2; }
    int write(float* out, int rows) {
        ++calls;
        std::fill_n(out, rows * width, vit_fast_fp16_enabled() ? 2.f : 1.f);
        if (fail) throw EncodeFailure{};  // even partially or fully written staging must be disposable
        return rows;
    }
};
struct QEncoder : Encoder {
    bool use_xmx = true;
    uint64_t identity = 10;
    @qwen_id@
    float scratch[2 * width]{};
    float* device_output_scratch() { return scratch; }
    int merge_size() const { return 2; }
    auto geometry(int w, int h) { return q35_vision::plan_geometry(w, h, 1, 2); }
    int encode_video(const uint8_t*, size_t, int n, int w, int h, std::vector<float>& host, float* out) {
        const int rows = geometry(w, h).rows * ((n + 1) / 2);
        assert(out != scratch || rows <= max_picture_rows());
        if (!out) host.resize(rows * width);
        return write(out ? out : host.data(), rows);
    }
};
@qwen_graphs@

struct LEncoder : Encoder {
    bool use_xmx = true;
    std::array<uint8_t, 32> identity{}, identity_fast = vit_fast_fp16_identity(identity);
    @lfm_id@
    auto geometry(int w, int h) { return lfm3_vision::plan_geometry(w, h, 16, 2, 1, 2); }
    int encode(const uint8_t*, size_t, int w, int h, float* out) { return write(out, geometry(w, h).rows); }
};
struct Lfm {
    LEncoder encoder, *vision_ = &encoder;
    Device device, *dev = &device;
    static size_t elems(int n, int m) { return size_t(n) * m; }
    @lfm@
    float picture_slab_[2 * width]{};
    size_t picture_slab_count_ = 2 * width;
    std::unordered_map<uint32_t, Pic> pics_;
    std::map<int32_t, uint32_t> picture_index_;
    int32_t next_picture_id_ = kPictureId0;
    uint64_t picture_clock_ = 0;
    void check(int rows, float value) {
        assert(next_picture_id_ == kPictureId0 + rows && picture_index_.at(kPictureId0) == 7);
        assert(pics_.size() == 1 && picture_index_.size() == 1 && pics_.at(7).offset == 0);
        for (float f : picture_slab_) assert(f == value);
    }
};

struct IEncoder : Encoder {
    bool xmx = true;
    uint64_t projector_id = 20;
    @ink_id@
    void encode(const uint8_t*, size_t, int w, int h, PageAlignedBuffer<float>& out, int& rows) {
        rows = ink_vision::check_image_geometry(w, h, max_picture_rows()).rows;
        out.resize(rows * width);
        write(out.data(), rows);
    }
};
struct Ink {
    IEncoder encoder, *vision = &encoder;
    static constexpr int32_t picture_id0 = ink_state::picture_id0;
    bool has_vision() const { return vision != nullptr; }
    int max_picture_rows() const { return vision->max_picture_rows(); }
    double last_picture_seconds() const { return vision->last_seconds(); }
    @ink@
    void check(int rows, float value) {
        assert(pics.size() == 1 && picture_bytes == rows * width * sizeof(float));
        assert(picture_rows.size() == size_t(rows) && picture_digests.size() == size_t(rows));
        for (int r = 0; r < rows; ++r) {
            const auto id = picture_id(7, r);
            const auto* row = picture_rows.at(id);
            assert(row == pics.at(7).rows.data() + r * width && row[0] == value);
            assert(picture_digest(id) == ink_state::Xxh64::of(row, width * sizeof(float)));
        }
    }
};

template<class G> void exercise(G& g, int frames = 1) {
    const int rows = frames == 1 ? 2 : 4;
    const auto path = std::to_string(frames) + ".rgb";
    std::string reply, prefix;
    auto put = [&](const std::string& file, int w, int h, int n) {
        if (n == 1) g.add_picture(7, w, h, file, reply);
        else if constexpr (requires { g.add_video(7, n, w, h, file, reply); })
            g.add_video(7, n, w, h, file, reply);
        else assert(false);
    };
    auto expect = [&](bool fast, bool cached) {
        set_vit_fast_fp16(fast);
        int before = g.encoder.calls;
        put(path, 64, 32, frames);
        assert(g.encoder.calls == before + !cached);
        assert(reply.starts_with("@@IMG 7 " + std::to_string(rows) + " "));
        const auto ids = reply.substr(0, reply.rfind(' ', reply.find('.') - 1));
        if (prefix.empty()) prefix = ids;
        assert(ids == prefix && reply.ends_with(" cached") == cached);
        g.check(rows, fast ? 2 : 1);
    };
    auto collision = [&](const std::string& file, int w, int h, int n) {
        int before = g.encoder.calls;
        try { put(file, w, h, n); assert(false); }
        catch (const std::invalid_argument& e) { assert(std::string_view(e.what()).starts_with("image-id-collision:")); }
        assert(g.encoder.calls == before);
    };
    expect(false, false);
    expect(false, true);
    collision(path + ".changed", 64, 32, frames);
    set_vit_fast_fp16(true);
    collision(path + ".changed", 64, 32, frames);
    collision(path, 32, 64, frames);
    if (frames == 4) collision("2.rgb", 64, 32, 2);
    g.encoder.fail = true;
    try { put(path, 64, 32, frames); assert(false); } catch (const EncodeFailure&) {}
    g.check(rows, 1);
    g.encoder.fail = false;
    expect(false, true);
    expect(true, false);
    expect(true, true);
    expect(false, false);
    expect(false, true);
}

struct Wide {
    bool json_active() const { return false; }
    int wide_slots = 4, max_ctx = 262144, top_k = 2048, kpool = 4, slot_ctx = 0;
    bool qsa_can_trigger = false;
    static constexpr int MAX_WIDE_SLOTS = 64;
    std::vector<int> slot_token_history[MAX_WIDE_SLOTS];
    void require_valid_weight_layout() {}
    bool wide_spec_layout() const { return false; }
    bool supports_slot_prefill() const { return true; }
    void validate_token_ids(const int32_t*, int, int) const {}
    int slot_chunk_rows() const { return 8; }
    int slot_chunk_pass(int, int pos, const int32_t*, int rows, bool) { return pos + rows; }
    @wide@
    int draft_budget(int pos) {
        const int b = 0, max_new[] = {8};
        @budget@
        return budget;
    }
};

void test_wide() {
    const char* name = "B70_WIDE_SLOT_CTX";
    auto check = [&](const char* env, int ctx, int expected, int slots = 4) {
        if (env) setenv(name, env, 1); else unsetenv(name);
        Wide g;
        g.max_ctx = ctx;
        g.wide_slots = slots;
        g.configure_slot_context();
        assert(g.slot_ctx == expected && g.max_ctx == expected);
        assert(g.qsa_can_trigger == (slots == 1 && expected > 2051));
        if (slots == 1) return;
        const int32_t tokens[2]{}, slot = slots - 1;
        int32_t pos = expected - 1;
        g.validate_wide_rows(tokens, &slot, &pos, 1);
        assert(g.draft_budget(pos) == 0 && g.draft_budget(pos - 1) == 1);
        g.slot_token_history[slot].resize(pos);
        assert(g.prefill_slot_chunk(slot, pos, tokens, 1, true) == expected);
        try { g.prefill_slot_chunk(slot, pos, tokens, 2, true); assert(false); }
        catch (const std::out_of_range&) {}
        ++pos;
        try { g.validate_wide_rows(tokens, &slot, &pos, 1); assert(false); }
        catch (const std::out_of_range&) {}
    };
    check(nullptr, 16384, 2048);
    check(nullptr, 1024, 1024);
    check("8192", 32768, 8192, 2);
    check("16384", 32768, 16384, 32);
    check("16384", 8192, 8192);
    // Issue #499: no 131072 cap; honored up to max_ctx (262144 native, 1M YaRN), clamped above it.
    check("262144", 262144, 262144);
    check("262144", 262144, 262144, 8);
    check("524288", 524288, 524288, 8);
    check("1048576", 1048576, 1048576, 8);
    check("1048576", 1048576, 1048576, 2);
    check("1048576", 262144, 262144, 8);
    check("524288", 262144, 262144, 64);
    check("131073", 262144, 131073);
    check(nullptr, 1048576, 2048, 8);
    check("8192", 32768, 32768, 1);
    check(nullptr, 2051, 2051, 1);
    check(nullptr, 2052, 2052, 1);
    for (const char* bad : {"0", "-1", "abc", "", "8192x", "2147483648", "+8192", " 8192", "8192 ", "1e6", "1048576.0", "99999999999"}) {
        setenv(name, bad, 1);
        try { Wide{}.configure_slot_context(); assert(false); }
        catch (const std::invalid_argument& e) { assert(std::string_view(e.what()).find(name) != std::string_view::npos); }
    }
}
} // namespace b70

int main() {
    using namespace b70;
    test_wide();
    for (int n : {1, 4}) for (int tp : {1, 2}) for (size_t capacity : {0, 16}) {
        q4 a;
        q35 b;
        a.tp = b.tp = tp;
        a.picture_slab_count_ = b.picture_slab_count_ = capacity;
        exercise(a, n);
        exercise(b, n);
    }
    Lfm lfm;
    Ink ink;
    exercise(lfm);
    exercise(ink);
}
"""


def test_vision_mode_collision_and_wide_ctx():
    with tempfile.TemporaryDirectory() as tmp:
        for n in (1, 2, 4):
            raw = bytes(64 * 32 * 3 * n)
            (Path(tmp) / f"{n}.rgb").write_bytes(raw)
            (Path(tmp) / f"{n}.rgb.changed").write_bytes(raw[:-1] + b"\x01")
        exe = Path(tmp) / "test"
        subprocess.run(shlex.split(os.environ.get("CXX", "g++")) + [
            "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-DB70_SHARED_HOST_ONLY",
            f"-I{MODELS}", f"-I{ARCANE / 'include/runtime'}", f"-I{ARCANE / 'include/loaders'}",
            "-x", "c++", "-", "-o", str(exe)], input=harness(), text=True, check=True)
        subprocess.run([str(exe)], cwd=tmp, env={**os.environ, "B70_VIT_FAST_FP16": "auto"}, check=True)


if __name__ == "__main__":
    test_vision_mode_collision_and_wide_ctx()
    print("PASS: Qwen4 wide context and all four vision caches (mode switches, collisions, failed refresh)")
