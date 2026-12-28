// Plain C++20. No SYCL headers, model objects, or installed pack set required.
#define ARCANE_DYNAMIC_PACKS 1
#define ARCANE_PACK_ABI_ID "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
#include "pack_registry.hpp"

#include <cstdio>
#include <random>
#include <sstream>

using namespace arcane;
namespace fs = std::filesystem;

static_assert(std::is_standard_layout_v<PackV1> && std::is_trivially_copyable_v<PackV1>);
static_assert(std::is_standard_layout_v<InkOps> && std::is_trivially_copyable_v<InkOps>);

namespace {
constexpr const char* id = ARCANE_PACK_ABI_ID;
int checks = 0;
void check(bool ok) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "pack ABI check %d failed\n", checks);
        std::abort();
    }
}

// Typed non-null sentinels. Validation must never call a factory.
template <class R, class... Args> R unreachable(Args...) noexcept { std::abort(); }
template <class R, class... Args> auto stub(R (*)(Args...)) { return &unreachable<R, Args...>; }

template <class T, class Predicate, class... Fields> void check_slots(T& table, Predicate valid, Fields... fields) {
    ((table.*fields = stub(table.*fields)), ...);
    check(valid());
    auto omit = [&](auto field) {
        const auto saved = table.*field;
        table.*field = nullptr;
        check(!valid());
        table.*field = saved;
    };
    (omit(fields), ...);
}

void test_tables() {
    using P = PackV1;
    using I = InkOps;
    I ink{};
    P p{};
    p.abi = ARCANE_PACK_ABI_VERSION;
    p.bytes = sizeof(P);
    p.abi_id = id;
    p.family = Family::qwen35;
    auto valid = [&] { return accepts(&p, p.family, id); };
    check_slots(p, valid, &P::engine_card_bdfs, &P::engine_set_shared_multi_gpu,
                &P::engine_apply_xebit4_int8_prefill, &P::verify_chunk_width, &P::set_verify_chunk_width,
                &P::esimd_hc_up_enabled, &P::set_esimd_hc_up_enabled, &P::vit_fast_fp16_enabled,
                &P::set_vit_fast_fp16, &P::make_qwen35_graph);
    check(!accepts(nullptr, p.family, id));
    check(!accepts(&p, Family::lfm3, id));
    check(!accepts(&p, p.family, ""));
    check(!accepts(&p, p.family, "different"));
    auto bad = p;
    bad.abi++;
    check(!accepts(&bad, p.family, id));
    bad = p;
    bad.bytes--;
    check(!accepts(&bad, p.family, id));
    bad = p;
    bad.abi_id = nullptr;
    check(!accepts(&bad, p.family, id));
    bad.abi_id = "";
    check(!accepts(&bad, p.family, id));
    check(!accepts(&bad, p.family, ""));
    bad = p;
    bad.family = Family::muse;
    check(!accepts(&bad, p.family, id));

    p.family = Family::lfm3;
    check_slots(p, valid, &P::make_lfm3_graph);
    p.family = Family::muse;
    check_slots(p, valid, &P::check_muse_dflash_file, &P::make_muse_glimmer_graph);
    p.family = Family::nemochonk;
    check_slots(p, valid, &P::make_nemochonk_graph);
    p.family = Family::other_models;
    check_slots(p, valid, &P::make_dense_graph, &P::make_dense_graph_with_ckpt_digest, &P::make_gemma4_graph,
                &P::make_dense_graph_ops);
    p.family = Family::mla_moe;
    check_slots(p, valid, &P::make_mla_moe_graph, &P::make_deepseek41_graph, &P::dsv41_supports_wide_prefix_cache,
                &P::dsv41_restore_wide_slot_prefix);
    p.family = Family::qwen4;
    p.engine_set_shared_multi_gpu = nullptr;
    check_slots(p, valid, &P::make_qwen4_graph_safetensors, &P::make_qwen4_graph_gguf, &P::validate_qwen4_mtp_layer,
                &P::qwen4_supports_wide_prefix_cache, &P::qwen4_restore_wide_slot_prefix);
    p.family = Family::inkling2;
    p.ink = &ink;
    check_slots(
        ink, [&] { return ink.complete(); }, &I::create, &I::destroy, &I::host_cache_active, &I::finish_request,
        &I::is_picture, &I::add_picture, &I::image_test, &I::prefill, &I::feed, &I::wide_request_error,
        &I::decode_wide, &I::decode_wide_masked);
    check_slots(p, valid, &P::inkling2_supports_wide_prefix_cache, &P::inkling2_restore_wide_slot_prefix);
    ink.destroy = nullptr;
    check(!valid());
    p.ink = nullptr;
    check(!valid());
    p.engine_set_shared_multi_gpu = stub(p.engine_set_shared_multi_gpu);
    p.family = static_cast<Family>(99);
    check(!valid());
}

void test_routes() {
    auto routes = [](Family family, std::initializer_list<const char*> names) {
        for (auto name : names)
            check(family_for_arch(name) == family);
    };
    routes(Family::qwen4, {"qwen4exp"});
    routes(Family::qwen35, {"qwen35", "qwen35moe"});
    routes(Family::lfm3, {"lfm3", "lfm2", "lfm2moe"});
    routes(Family::muse, {"muse-glimmer"});
    routes(Family::mla_moe, {"deepseek2", "glm4moelite", "deepseek41"});
    routes(Family::inkling2, {"inkling2", "inkling2_loop"});
    routes(Family::nemochonk, {"nemochonk"});
    routes(Family::other_models, {"llama", "qwen2", "qwen3", "qwen3moe", "phi3", "minicpm5", "gemma4", "unknown"});
}

void rejects(auto fn, std::string_view reason = {}) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        check(std::string_view(e.what()).find(reason) != std::string_view::npos);
        return;
    }
    check(false);
}

void test_files() {
    using namespace packs;
    auto hash = [](std::string data) {
        std::istringstream in(data);
        return sha256(in);
    };
    const auto abc = hash("abc");
    check(abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check(hash("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check(hash(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    const std::string header = std::string("abi_id=") + id + "\n";
    std::string rows;
    for (auto file : filenames)
        rows += std::string(file) + " " + abc + "\n";
    const auto manifest = header + rows;
    auto parse = [](const std::string& text) {
        std::istringstream in(text);
        return parse_manifest(in);
    };
    auto m = parse(manifest);
    check(m.abi_id == id);
    for (const auto& digest : m.hashes)
        check(digest == abc);
    rejects([&] { parse(rows); }, "abi_id");
    rejects([&] { parse("abi_id=\n" + rows); });
    rejects([&] { parse("abi_id=" + std::string(64, 'g') + "\n" + rows); });
    rejects([&] { parse(header + manifest); });
    rejects([&] { parse(manifest + rows); }, "duplicate");
    rejects([&] { parse(header + rows.substr(rows.find('\n') + 1)); }, "missing");
    rejects([&] { parse(manifest + "libevil.so " + abc); }, "unknown");
    rejects([&] { parse(manifest + "\n"); });
    rejects([&] { parse(manifest + "trailing junk"); });
    auto corrupt = manifest;
    corrupt[corrupt.find(abc)] = 'g';
    rejects([&] { parse(corrupt); }, "sha256");
    rejects([&] { parse(manifest.substr(0, manifest.size() - 2)); }, "sha256");
    rejects([&] { packs::index(static_cast<Family>(0)); });
    rejects([&] { packs::index(static_cast<Family>(common_index + 1)); });
    const auto common_row = std::string(filenames[common_index]) + " " + abc + "\n";
    rejects([&] { parse(manifest.substr(0, manifest.size() - common_row.size())); }, "missing");
    rejects([&] { parse(manifest + common_row); }, "duplicate");
    rejects([&] { parse(header + "../" + common_row + rows); }, "unknown");

    const auto root = fs::temp_directory_path() / ("arcane-pack-test-" + std::to_string(std::random_device{}()));
    check(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};
    const auto dir = fs::canonical(root) / "packs";
    fs::create_directory(dir);
    check(pack_directory(dir.string().c_str()) == dir);
    rejects([&] { pack_directory("packs"); }, "absolute");
    rejects([&] { pack_directory(""); }, "absolute");
    rejects([&] { pack_directory((dir / ".." / "packs").string().c_str()); }, "absolute");
    const auto path = dir / filenames.front();
    const auto list = dir / "packs.manifest";
    auto verify = [&] { return verify_file(dir, read_manifest(dir, id), packs::index(Family::qwen4)); };
    rejects(verify); // Missing manifest.
    std::ofstream(list) << std::string(1025, 'x');
    rejects(verify, "oversized");
    std::ofstream(list) << manifest;
    rejects(verify); // Missing DSO.
    fs::create_directory(path);
    rejects(verify, "regular file");
    fs::remove(path);
    std::ofstream(path) << "abc";
    check(verify().file == path);
    const auto common = dir / filenames[common_index];
    auto verify_common = [&] { return verify_file(dir, read_manifest(dir, id), common_index); };
    rejects(verify_common);
    fs::create_symlink(path, common);
    rejects(verify_common, "symlink");
    fs::remove(common);
    std::ofstream(common) << "abc";
    check(verify_common().file == common);
    std::ofstream(common) << "abd";
    rejects(verify_common, "SHA-256");
    std::ofstream(common) << "abc";
    rejects([&] { checked_file(dir, "../packs/" + path.filename().string()); }, "filename");
    rejects([&] { pack_directory(path.string().c_str()); }, "directory");
#ifndef _WIN32
    // A concurrent atomic publication cannot substitute bytes after verification.
    {
        auto verified = verify();
        std::ofstream(dir / "replacement") << "bad";
        fs::rename(dir / "replacement", path);
        std::ifstream pinned(verified.load_path, std::ios::binary);
        check(sha256(pinned) == abc);
        rejects(verify, "SHA-256");
        std::ofstream(path) << "abc";
    }
#endif
    rejects([&] { read_manifest(dir, ""); }, "ABI ID");
    std::ofstream(list) << "abi_id=" << std::string(64, 'f') << "\n" << rows;
    rejects(verify, "ABI ID");
    std::ofstream(list) << manifest;
    std::ofstream(path, std::ios::app) << "!";
    rejects(verify, "SHA-256");
    fs::remove(path);
    std::ofstream(root / "outside") << "abc";
    fs::create_symlink(root / "outside", path);
    rejects(verify, "directly inside");
    fs::remove(path);
    fs::create_directory(dir / "nested");
    std::ofstream(dir / "nested" / "file") << "abc";
    fs::create_symlink(dir / "nested" / "file", path);
    rejects(verify, "directly inside");
    fs::remove(path);
    std::ofstream(dir / "sibling") << "abc";
    fs::create_symlink(dir / "sibling", path);
    rejects(verify, "symlink");
    fs::rename(list, root / "manifest");
    fs::create_symlink(root / "manifest", list);
    rejects(verify, "directly inside");
}
} // namespace

int main() {
    test_tables();
    test_routes();
    test_files();
    std::printf("PACK_ABI_CPU_PASS bytes=%zu checks=%d\n", sizeof(PackV1), checks);
}
