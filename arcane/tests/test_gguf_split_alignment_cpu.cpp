// Pure host C++20 unit test for GGUF per-file alignment and split-shard alignment
// consistency diagnostics (issue #744 / upstream llama.cpp #36147 / ce546230).
//
// Build & run on Linux/WSL:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/loaders -Iarcane/include/runtime
//       arcane/tests/test_gguf_split_alignment_cpu.cpp -o /tmp/test_gguf_split_alignment_cpu
//   /tmp/test_gguf_split_alignment_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif
#include "gguf.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
static int get_test_pid() { return _getpid(); }
#else
#include <unistd.h>
static int get_test_pid() { return static_cast<int>(getpid()); }
#endif

namespace {

int g_checks = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error(std::string("CHECK failed at line ") + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("arcane_gguf_align_test_" + tag + "_" + std::to_string(get_test_pid()));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    uint64_t len = static_cast<uint64_t>(s.size());
    append_pod(buf, len);
    buf.insert(buf.end(), s.begin(), s.end());
}

struct TensorSpec {
    std::string name;
    std::vector<float> values;
};

// Write a minimal valid GGUF v3 file whose header size is guaranteed to yield distinct
// data offsets for align=16, align=32, and align=256 (so reading back exact float payloads
// proves the exact per-file alignment was applied).
void write_gguf_file(
    const std::filesystem::path& path,
    std::optional<uint32_t> explicit_alignment,
    const std::vector<TensorSpec>& tensors,
    bool include_arch = true,
    std::optional<uint32_t> physical_alignment_override = std::nullopt
) {
    const uint64_t actual_align = physical_alignment_override.has_value()
        ? *physical_alignment_override
        : (explicit_alignment.has_value() ? *explicit_alignment : 32u);

    // Choose a short padding string KV if needed so header_end % 256 falls in (1, 16)
    // -> align_up(header_end, 16) != align_up(header_end, 32) != align_up(header_end, 256).
    auto build_with_pad = [&](size_t pad_len) {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        append_pod<uint32_t>(buf, 3u);
        append_pod<uint64_t>(buf, static_cast<uint64_t>(tensors.size()));

        uint64_t n_kv = 1u; // test.pad
        if (include_arch) ++n_kv;
        if (explicit_alignment.has_value()) ++n_kv;
        append_pod<uint64_t>(buf, n_kv);

        if (include_arch) {
            append_str(buf, "general.architecture");
            append_pod<uint32_t>(buf, 8u); // GGUF_TYPE_STRING
            append_str(buf, "qwen3");
        }
        if (explicit_alignment.has_value()) {
            append_str(buf, "general.alignment");
            append_pod<uint32_t>(buf, 4u); // GGUF_TYPE_UINT32
            append_pod<uint32_t>(buf, *explicit_alignment);
        }
        append_str(buf, "test.pad");
        append_pod<uint32_t>(buf, 8u);
        append_str(buf, std::string(pad_len, 'x'));

        uint64_t running_off = 0;
        for (const auto& t : tensors) {
            append_str(buf, t.name);
            append_pod<uint32_t>(buf, 1u); // n_dims = 1
            append_pod<uint64_t>(buf, static_cast<uint64_t>(t.values.size()));
            append_pod<uint32_t>(buf, b70::GGML_F32);
            append_pod<uint64_t>(buf, running_off);
            uint64_t nbytes = static_cast<uint64_t>(t.values.size()) * sizeof(float);
            running_off = (running_off + nbytes + actual_align - 1u) & ~(actual_align - 1u);
        }
        return buf;
    };

    size_t chosen_pad = 0;
    bool found_pad = false;
    for (size_t pad = 0; pad < 256; ++pad) {
        auto probe = build_with_pad(pad);
        const uint64_t h = static_cast<uint64_t>(probe.size());
        const uint64_t o16 = (h + 15u) & ~uint64_t(15u);
        const uint64_t o32 = (h + 31u) & ~uint64_t(31u);
        const uint64_t o64 = (h + 63u) & ~uint64_t(63u);
        const uint64_t o256 = (h + 255u) & ~uint64_t(255u);
        if (o16 < o32 && o32 < o64 && o64 < o256) {
            chosen_pad = pad;
            found_pad = true;
            break;
        }
    }
    CHECK(found_pad);

    std::vector<uint8_t> buf = build_with_pad(chosen_pad);
    const uint64_t data_off = (static_cast<uint64_t>(buf.size()) + actual_align - 1u) & ~(actual_align - 1u);
    // Fill alignment padding with non-zero sentinel bytes so reading at the wrong alignment fails loudly.
    buf.resize(static_cast<size_t>(data_off), 0xA5u);

    uint64_t running_off = 0;
    for (const auto& t : tensors) {
        const size_t target_pos = static_cast<size_t>(data_off + running_off);
        if (buf.size() < target_pos) buf.resize(target_pos, 0x5Au);
        const auto* raw = reinterpret_cast<const uint8_t*>(t.values.data());
        const size_t nbytes = t.values.size() * sizeof(float);
        buf.insert(buf.end(), raw, raw + nbytes);
        running_off = (running_off + static_cast<uint64_t>(nbytes) + actual_align - 1u) & ~(actual_align - 1u);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    CHECK(ofs.good());
}

void verify_f32_tensor(const b70::GGUFFile& g, const std::string& name, const std::vector<float>& expected) {
    const b70::TensorInfo* ti = g.find(name);
    CHECK(ti != nullptr);
    CHECK(ti->type == b70::GGML_F32);
    CHECK(ti->ne[0] == expected.size());
    CHECK(ti->nbytes == expected.size() * sizeof(float));
    std::vector<float> got(expected.size());
    std::memcpy(got.data(), ti->host_ptr, ti->nbytes);
    for (size_t i = 0; i < expected.size(); ++i) {
        CHECK(got[i] == expected[i]);
    }
}

void test_single_file_alignments(const std::filesystem::path& dir) {
    const std::vector<float> vals_imp = {1.25f, -2.5f, 3.75f, 4.0f};
    const std::vector<float> vals_16  = {10.5f, 20.25f, -30.75f, 40.125f};
    const std::vector<float> vals_256 = {100.0f, -200.5f, 300.25f, 400.75f};

    const auto p_imp = dir / "single_imp32.gguf";
    const auto p_16  = dir / "single_exp16.gguf";
    const auto p_256 = dir / "single_exp256.gguf";

    write_gguf_file(p_imp, std::nullopt, {{"t.imp", vals_imp}});
    write_gguf_file(p_16, 16u, {{"t.a16", vals_16}});
    write_gguf_file(p_256, 256u, {{"t.a256", vals_256}});

    b70::GGUFFile g_imp(p_imp.string());
    CHECK(g_imp.alignment == 32u);
    CHECK(g_imp.split_alignment_warnings.empty());
    verify_f32_tensor(g_imp, "t.imp", vals_imp);

    b70::GGUFFile g_16(p_16.string());
    CHECK(g_16.alignment == 16u);
    CHECK(g_16.split_alignment_warnings.empty());
    verify_f32_tensor(g_16, "t.a16", vals_16);

    b70::GGUFFile g_256(p_256.string());
    CHECK(g_256.alignment == 256u);
    CHECK(g_256.split_alignment_warnings.empty());
    verify_f32_tensor(g_256, "t.a256", vals_256);
}

void test_conforming_splits_no_warnings(const std::filesystem::path& dir) {
    const std::vector<float> s1_vals = {1.5f, 2.5f, 3.5f, 4.5f};
    const std::vector<float> s2_vals = {-5.25f, 6.75f, -7.125f, 8.5f};

    // 1. Both explicit 16
    {
        auto s1 = dir / "corr16-00001-of-00002.gguf";
        auto s2 = dir / "corr16-00002-of-00002.gguf";
        write_gguf_file(s1, 16u, {{"t.s1", s1_vals}});
        write_gguf_file(s2, 16u, {{"t.s2", s2_vals}});
        b70::GGUFFile g(s1.string());
        CHECK(g.split_alignment_warnings.empty());
        verify_f32_tensor(g, "t.s1", s1_vals);
        verify_f32_tensor(g, "t.s2", s2_vals);
    }

    // 2. Both explicit 256
    {
        auto s1 = dir / "corr256-00001-of-00002.gguf";
        auto s2 = dir / "corr256-00002-of-00002.gguf";
        write_gguf_file(s1, 256u, {{"t.s1", s1_vals}});
        write_gguf_file(s2, 256u, {{"t.s2", s2_vals}});
        b70::GGUFFile g(s1.string());
        CHECK(g.split_alignment_warnings.empty());
        verify_f32_tensor(g, "t.s1", s1_vals);
        verify_f32_tensor(g, "t.s2", s2_vals);
    }

    // 3. Genuine implicit 32 on both shards
    {
        auto s1 = dir / "imp32-00001-of-00002.gguf";
        auto s2 = dir / "imp32-00002-of-00002.gguf";
        write_gguf_file(s1, std::nullopt, {{"t.s1", s1_vals}});
        write_gguf_file(s2, std::nullopt, {{"t.s2", s2_vals}});
        b70::GGUFFile g(s1.string());
        CHECK(g.split_alignment_warnings.empty());
        verify_f32_tensor(g, "t.s1", s1_vals);
        verify_f32_tensor(g, "t.s2", s2_vals);
    }

    // 4. Explicit 32 + implicit 32 (both ways)
    {
        auto s1 = dir / "exp32imp-00001-of-00002.gguf";
        auto s2 = dir / "exp32imp-00002-of-00002.gguf";
        write_gguf_file(s1, 32u, {{"t.s1", s1_vals}});
        write_gguf_file(s2, std::nullopt, {{"t.s2", s2_vals}});
        b70::GGUFFile g1(s1.string());
        CHECK(g1.split_alignment_warnings.empty());
        verify_f32_tensor(g1, "t.s1", s1_vals);
        verify_f32_tensor(g1, "t.s2", s2_vals);

        b70::GGUFFile g2(s2.string());
        CHECK(g2.split_alignment_warnings.empty());
        verify_f32_tensor(g2, "t.s1", s1_vals);
        verify_f32_tensor(g2, "t.s2", s2_vals);
    }

    // 5. Mixed explicitly declared per-file alignments (16 + 256): per-file preserved, 0 warnings.
    {
        auto s1 = dir / "mixedexp-00001-of-00002.gguf";
        auto s2 = dir / "mixedexp-00002-of-00002.gguf";
        write_gguf_file(s1, 16u, {{"t.s1", s1_vals}});
        write_gguf_file(s2, 256u, {{"t.s2", s2_vals}});

        b70::GGUFFile g1(s1.string());
        CHECK(g1.alignment == 16u);
        CHECK(g1.split_alignment_warnings.empty());
        verify_f32_tensor(g1, "t.s1", s1_vals);
        verify_f32_tensor(g1, "t.s2", s2_vals);

        b70::GGUFFile g2(s2.string());
        CHECK(g2.alignment == 256u);
        CHECK(g2.split_alignment_warnings.empty());
        verify_f32_tensor(g2, "t.s1", s1_vals);
        verify_f32_tensor(g2, "t.s2", s2_vals);
    }
}

void test_malformed_split_diagnostic_both_open_orders(const std::filesystem::path& dir) {
    const std::vector<float> s1_vals = {11.0f, 22.0f, 33.0f, 44.0f};
    const std::vector<float> s2_vals = {55.5f, 66.5f, 77.5f, 88.5f};

    auto s1 = dir / "legacy-00001-of-00002.gguf";
    auto s2 = dir / "legacy-00002-of-00002.gguf";
    write_gguf_file(s1, 256u, {{"t.s1", s1_vals}});
    write_gguf_file(s2, std::nullopt, {{"t.s2", s2_vals}});

    // Open shard 1 first
    b70::GGUFFile g1(s1.string());
    CHECK(g1.split_alignment_warnings.size() == 1u);
    const std::string& w1 = g1.split_alignment_warnings[0];
    CHECK(w1.find("legacy-00002-of-00002.gguf") != std::string::npos);
    CHECK(w1.find("legacy-00001-of-00002.gguf") != std::string::npos);
    CHECK(w1.find("256") != std::string::npos);
    CHECK(w1.find("re-export") != std::string::npos);
    CHECK(w1.find("36147") != std::string::npos);
    // Per-file alignment must still be preserved (no silent global inheritance).
    verify_f32_tensor(g1, "t.s1", s1_vals);
    verify_f32_tensor(g1, "t.s2", s2_vals);

    // Open shard 2 first -> identical order-independent diagnostic + per-file values preserved.
    b70::GGUFFile g2(s2.string());
    CHECK(g2.split_alignment_warnings.size() == 1u);
    CHECK(g2.split_alignment_warnings[0] == w1);
    verify_f32_tensor(g2, "t.s1", s1_vals);
    verify_f32_tensor(g2, "t.s2", s2_vals);

    // 3-shard split where shards 2 and 3 omit general.alignment while shard 1 declares 64.
    const std::vector<float> s3_vals = {99.25f, -101.75f, 102.5f, 103.0f};
    auto m1 = dir / "tri-00001-of-00003.gguf";
    auto m2 = dir / "tri-00002-of-00003.gguf";
    auto m3 = dir / "tri-00003-of-00003.gguf";
    write_gguf_file(m1, 64u, {{"t.m1", s1_vals}});
    write_gguf_file(m2, std::nullopt, {{"t.m2", s2_vals}});
    write_gguf_file(m3, std::nullopt, {{"t.m3", s3_vals}});

    b70::GGUFFile gm(m3.string());
    CHECK(gm.split_alignment_warnings.size() == 1u);
    const std::string& wm = gm.split_alignment_warnings[0];
    CHECK(wm.find("tri-00002-of-00003.gguf") != std::string::npos);
    CHECK(wm.find("tri-00003-of-00003.gguf") != std::string::npos);
    CHECK(wm.find("64") != std::string::npos);
    verify_f32_tensor(gm, "t.m1", s1_vals);
    verify_f32_tensor(gm, "t.m2", s2_vals);
    verify_f32_tensor(gm, "t.m3", s3_vals);
}

// Explicitly test the original upstream llama.cpp (< #36147 / ce546230) malformed export:
// shard 1 declares general.alignment=256 (padded to 256), while shard 2 omits general.alignment
// KV metadata yet is physically padded to 256 bytes. GGUFFile must emit the order-independent
// ambiguity warning AND must NOT silently inherit or repair cross-shard alignment (shard 2 stays
// at its own default alignment 32, reading sentinel padding bytes rather than silently shifting to 256).
void test_old_malformed_physical256_no_kv_sibling(const std::filesystem::path& dir) {
    const std::vector<float> s1_vals  = {1.25f, 2.5f, 3.75f, 5.0f};
    const std::vector<float> s2_a     = {101.0f, 202.0f, 303.0f, 404.0f};
    const std::vector<float> s2_b     = {-11.5f, -22.5f, -33.5f, -44.5f};

    auto s1 = dir / "oldexport-00001-of-00002.gguf";
    auto s2 = dir / "oldexport-00002-of-00002.gguf";
    write_gguf_file(s1, 256u, {{"t.s1", s1_vals}});
    write_gguf_file(
        s2,
        std::nullopt,
        {{"t.s2_a", s2_a}, {"t.s2_b", s2_b}},
        /*include_arch=*/true,
        /*physical_alignment_override=*/256u
    );

    auto assert_no_silent_repair = [&](const b70::GGUFFile& g, const std::string& expected_warning) {
        CHECK(g.split_alignment_warnings.size() == 1u);
        const std::string& w = g.split_alignment_warnings[0];
        if (!expected_warning.empty()) {
            CHECK(w == expected_warning);
        }
        CHECK(w.find("oldexport-00002-of-00002.gguf") != std::string::npos);
        CHECK(w.find("oldexport-00001-of-00002.gguf") != std::string::npos);
        CHECK(w.find("256") != std::string::npos);
        CHECK(w.find("re-export") != std::string::npos);
        CHECK(w.find("36147") != std::string::npos);

        // Shard 1 declared alignment=256 explicitly -> its payload reads cleanly.
        verify_f32_tensor(g, "t.s1", s1_vals);

        // Shard 2 omitted general.alignment -> GGUFFile applies default 32 (no silent cross-shard inheritance).
        // Because the file was physically padded to 256 with 0xA5 sentinel bytes, the in-bounds read at offset 32
        // observes sentinel padding bytes rather than silently repairing/reading s2_a.
        const b70::TensorInfo* ti_a = g.find("t.s2_a");
        const b70::TensorInfo* ti_b = g.find("t.s2_b");
        CHECK(ti_a != nullptr && ti_b != nullptr);
        CHECK(ti_a->nbytes == s2_a.size() * sizeof(float));
        CHECK(ti_b->nbytes == s2_b.size() * sizeof(float));
        CHECK(std::memcmp(ti_a->host_ptr, s2_a.data(), ti_a->nbytes) != 0);
        const auto* raw_a = static_cast<const uint8_t*>(ti_a->host_ptr);
        for (size_t i = 0; i < ti_a->nbytes; ++i) {
            CHECK(raw_a[i] == 0xA5u);
        }
    };

    // Open shard 1 first
    b70::GGUFFile g1(s1.string());
    assert_no_silent_repair(g1, "");

    // Open shard 2 first -> identical order-independent diagnostic and no silent repair.
    b70::GGUFFile g2(s2.string());
    assert_no_silent_repair(g2, g1.split_alignment_warnings[0]);
}

void test_ple_sidecar_never_triggers_split_warning(const std::filesystem::path& dir) {
    const std::vector<float> base_vals = {3.25f, 6.5f, 9.75f, 13.0f};
    const std::vector<float> ple_vals  = {-0.5f, 0.25f, -0.125f, 0.0625f};

    // Case A: implicit-32 base + explicit-256 PLE sidecar
    {
        auto base = dir / "base_imp32.gguf";
        auto ple  = dir / "ple_exp256.gguf";
        write_gguf_file(base, std::nullopt, {{"t.base", base_vals}});
        write_gguf_file(ple, 256u, {{"per_layer_token_embd.weight", ple_vals}}, /*include_arch=*/false);

        b70::GGUFFile g(base.string(), ple.string());
        CHECK(g.split_alignment_warnings.empty());
        verify_f32_tensor(g, "t.base", base_vals);
        verify_f32_tensor(g, "per_layer_token_embd.weight", ple_vals);
    }

    // Case B: explicit-256 base + implicit-32 PLE sidecar
    {
        auto base = dir / "base_exp256.gguf";
        auto ple  = dir / "ple_imp32.gguf";
        write_gguf_file(base, 256u, {{"t.base", base_vals}});
        write_gguf_file(ple, std::nullopt, {{"per_layer_token_embd.weight", ple_vals}}, /*include_arch=*/false);

        b70::GGUFFile g(base.string(), ple.string());
        CHECK(g.split_alignment_warnings.empty());
        verify_f32_tensor(g, "t.base", base_vals);
        verify_f32_tensor(g, "per_layer_token_embd.weight", ple_vals);
    }

    // Case C: conforming 2-shard explicit-256 split + implicit-32 PLE sidecar -> 0 warnings
    {
        auto s1  = dir / "splitple-00001-of-00002.gguf";
        auto s2  = dir / "splitple-00002-of-00002.gguf";
        auto ple = dir / "splitple_sidecar.gguf";
        write_gguf_file(s1, 256u, {{"t.s1", base_vals}});
        write_gguf_file(s2, 256u, {{"t.s2", base_vals}});
        write_gguf_file(ple, std::nullopt, {{"per_layer_token_embd.weight", ple_vals}}, /*include_arch=*/false);

        b70::GGUFFile g(s1.string(), ple.string());
        CHECK(g.split_alignment_warnings.empty());
        verify_f32_tensor(g, "t.s1", base_vals);
        verify_f32_tensor(g, "t.s2", base_vals);
        verify_f32_tensor(g, "per_layer_token_embd.weight", ple_vals);
    }
}

} // namespace

int main() {
    TempDir tmp("suite");
    test_single_file_alignments(tmp.path);
    test_conforming_splits_no_warnings(tmp.path);
    test_malformed_split_diagnostic_both_open_orders(tmp.path);
    test_old_malformed_physical256_no_kv_sibling(tmp.path);
    test_ple_sidecar_never_triggers_split_warning(tmp.path);
    std::printf("GGUF_SPLIT_ALIGNMENT_CPU_PASS checks=%d\n", g_checks);
    return 0;
}
