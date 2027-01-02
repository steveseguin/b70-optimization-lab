#pragma once
#ifdef ARCANE_DYNAMIC_PACKS

#include "runtime/pack_abi.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace arcane {

constexpr Family family_for_arch(std::string_view arch) noexcept {
    if (arch == "qwen4exp") return Family::qwen4;
    if (arch == "qwen35" || arch == "qwen35moe" || arch == "minicpmo5_5" || arch == "zyxt") return Family::qwen35;
    if (arch == "lfm3" || arch == "lfm2" || arch == "lfm2moe") return Family::lfm3;
    if (arch == "muse-glimmer") return Family::muse;
    if (arch == "deepseek2" || arch == "glm4moelite" || arch == "deepseek41") return Family::mla_moe;
    if (arch == "inkling2" || arch == "inkling2_loop") return Family::inkling2;
    if (arch == "nemochonk") return Family::nemochonk;
    return Family::other_models;
}

namespace packs {
namespace fs = std::filesystem;

#ifdef _WIN32
#define ARCANE_LIB(name) "arcane_" #name ".dll"
#else
#define ARCANE_LIB(name) "libarcane_" #name ".so"
#endif
// Indexed by the fixed ABI family number, never by a model-supplied path.
// The final entry registers shared device images only. It is never a Family.
inline constexpr size_t common_index = 8;
inline constexpr std::array<std::string_view, common_index + 1> filenames{
    ARCANE_LIB(qwen4), ARCANE_LIB(qwen35), ARCANE_LIB(lfm3), ARCANE_LIB(muse),
    ARCANE_LIB(other_models), ARCANE_LIB(mla_moe), ARCANE_LIB(inkling2),
    ARCANE_LIB(nemochonk), ARCANE_LIB(common)};
#undef ARCANE_LIB

inline size_t index(Family family) {
    const auto i = static_cast<uint32_t>(family) - 1u;
    if (i >= common_index) throw std::runtime_error("unknown Arcane pack family");
    return i;
}

inline fs::path executable_dir() {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!n || n >= path.size()) throw std::runtime_error("cannot resolve Arcane executable path");
    path.resize(n);
    return fs::canonical(path).parent_path();
#else
    return fs::canonical("/proc/self/exe").parent_path();
#endif
}

inline fs::path pack_directory(const char* override_path) {
    const fs::path dir = override_path ? fs::path(override_path) : executable_dir() / "packs";
    if (!dir.is_absolute() || std::find(dir.begin(), dir.end(), "..") != dir.end())
        throw std::runtime_error("B70_PACK_DIR must be an absolute directory without '..'");
    auto resolved = fs::canonical(dir);
    if (!fs::is_directory(resolved)) throw std::runtime_error("not a pack directory: " + resolved.string());
    return resolved;
}

inline fs::path checked_file(const fs::path& dir, std::string_view name) {
    if (fs::path(name).has_parent_path() || name == "." || name == "..")
        throw std::runtime_error("invalid pack filename");
    const auto raw = dir / name;
    const auto st = fs::symlink_status(raw);
    if (st.type() == fs::file_type::symlink)
        throw std::runtime_error("symlinks are not allowed directly inside the pack directory: " + raw.string());
    const auto file = fs::canonical(raw);
    if (file.parent_path() != dir || !fs::is_regular_file(file))
        throw std::runtime_error("expected a regular file directly inside the pack directory: " + file.string());
    return file;
}

struct Manifest {
    std::string abi_id;
    std::array<std::string, filenames.size()> hashes;
};

inline Manifest parse_manifest(std::istream& in) {
    const auto is_digest = [](std::string_view s) {
        return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == s.npos;
    };
    Manifest m;
    std::string line;
    if (!std::getline(in, line) || !line.starts_with("abi_id=") || !is_digest(line.substr(7)))
        throw std::runtime_error("packs.manifest: invalid or missing abi_id");
    m.abi_id = line.substr(7);
    while (std::getline(in, line)) {
        const auto space = line.find(' ');
        if (space == line.npos || !is_digest(line.substr(space + 1)))
            throw std::runtime_error("packs.manifest: expected <filename> <sha256>");
        const auto it = std::find(filenames.begin(), filenames.end(), line.substr(0, space));
        if (it == filenames.end()) throw std::runtime_error("packs.manifest: unknown pack filename");
        auto& hash = m.hashes[it - filenames.begin()];
        if (!hash.empty()) throw std::runtime_error("packs.manifest: duplicate " + std::string(*it));
        hash = line.substr(space + 1);
    }
    if (in.bad() || !in.eof()) throw std::runtime_error("packs.manifest: read failed");
    for (size_t i = 0; i < filenames.size(); ++i)
        if (m.hashes[i].empty()) throw std::runtime_error("packs.manifest: missing " + std::string(filenames[i]));
    return m;
}

// Reuse the portable C++ SHA-256 implementation already in dense_prefix_ckpt.hpp.
inline std::string sha256(std::istream& in) {
    b70::pckpt::Sha256 hash;
    std::array<char, 65536> buf;
    while (in) {
        in.read(buf.data(), buf.size());
        hash.update(buf.data(), static_cast<size_t>(in.gcount()));
    }
    if (in.bad() || !in.eof()) throw std::runtime_error("pack SHA-256 read failed");
    const auto digest = hash.finish();
    return b70::pckpt::hex(digest.data(), digest.size());
}

struct VerifiedPack {
    fs::path file, load_path;
#ifndef _WIN32
    // Pin the verified inode across atomic pack replacements. Keep the fd number
    // unique while loaded, since dlopen can also cache by the /proc path.
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> pin{nullptr, std::fclose};
#endif
};

inline Manifest read_manifest(const fs::path& dir, std::string_view expected_id) {
    const auto manifest = checked_file(dir, "packs.manifest");
    if (fs::file_size(manifest) > 1024) throw std::runtime_error("packs.manifest: oversized");
    std::ifstream in(manifest);
    if (!in) throw std::runtime_error("cannot read " + manifest.string());
    const auto m = parse_manifest(in);
    if (expected_id.empty() || m.abi_id != expected_id)
        throw std::runtime_error("packs.manifest: ABI ID mismatch");
    return m;
}

inline VerifiedPack verify_file(const fs::path& dir, const Manifest& m, size_t i) {
    VerifiedPack pack;
    pack.file = checked_file(dir, filenames.at(i));
#ifdef _WIN32
    pack.load_path = pack.file;
#else
    const int fd = ::open(pack.file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) throw std::runtime_error("cannot open pack: " + pack.file.string());
    pack.pin.reset(::fdopen(fd, "rb"));
    if (!pack.pin) {
        ::close(fd);
        throw std::runtime_error("cannot pin pack: " + pack.file.string());
    }
    pack.load_path = "/proc/self/fd/" + std::to_string(fd);
    if (fs::canonical(pack.load_path) != pack.file || !fs::is_regular_file(pack.load_path))
        throw std::runtime_error("pack changed while opening: " + pack.file.string());
#endif
    std::ifstream bytes(pack.load_path, std::ios::binary);
    if (!bytes) throw std::runtime_error("cannot read pack: " + pack.file.string());
    if (sha256(bytes) != m.hashes[i]) throw std::runtime_error("pack SHA-256 mismatch: " + pack.file.string());
    return pack;
}

} // namespace packs

inline const PackV1* load_pack(Family family) {
    struct Binding {
#ifdef _WIN32
        HMODULE handle = nullptr;
#else
        void* handle = nullptr;
        decltype(packs::VerifiedPack::pin) pin{nullptr, std::fclose};
#endif
        const PackV1* table = nullptr;
    };
    static std::mutex mutex;
    static std::array<Binding, packs::filenames.size()> bindings{};
    static std::string common_hash;
    std::lock_guard lock(mutex);
    auto& slot = bindings[packs::index(family)];
    if (slot.table) return slot.table;
    if (slot.handle) throw std::runtime_error("previous Arcane pack binding failed");
    constexpr std::string_view id = ARCANE_PACK_ABI_ID;
    auto dir = packs::pack_directory(std::getenv("B70_PACK_DIR"));
    const auto manifest = packs::read_manifest(dir, id);
    auto pack = packs::verify_file(dir, manifest, packs::index(family));

    // No DT_NEEDED lookup for common. Pin and hash both files from one manifest before
    // either constructor runs. Both register into the CLI's single resident libsycl.
    auto bind = [](Binding& dest, packs::VerifiedPack& file) {
#ifdef _WIN32
        dest.handle = LoadLibraryExW(file.load_path.c_str(), nullptr,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dest.handle) throw std::runtime_error("LoadLibraryExW failed: " + file.file.string());
#else
        ::dlerror();
        dest.handle = ::dlopen(file.load_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dest.handle) {
            const char* error = ::dlerror();
            throw std::runtime_error("dlopen " + file.file.string() + ": " + (error ? error : "unknown error"));
        }
        dest.pin = std::move(file.pin);
#endif
    };
    // Never unload, including on a bad getter. Reject a subsequent family from a
    // different publication if it would use the wrong resident device images.
    auto& common = bindings[packs::common_index];
    const auto& digest = manifest.hashes[packs::common_index];
    if (!common.handle) {
        auto images = packs::verify_file(dir, manifest, packs::common_index);
        bind(common, images);
        common_hash = digest;
    } else if (common_hash != digest) {
        throw std::runtime_error("packs.manifest: loaded common pack SHA-256 mismatch");
    }
    bind(slot, pack);
#ifdef _WIN32
    auto get = reinterpret_cast<ArcaneGetPack>(GetProcAddress(slot.handle, "arcane_get_pack_v1"));
#else
    ::dlerror();
    auto get = reinterpret_cast<ArcaneGetPack>(::dlsym(slot.handle, "arcane_get_pack_v1"));
    if (const char* error = ::dlerror()) throw std::runtime_error("dlsym " + pack.file.string() + ": " + error);
#endif
    if (!get) throw std::runtime_error("missing arcane_get_pack_v1: " + pack.file.string());
    const auto* table = get(ARCANE_PACK_ABI_VERSION);
    if (!accepts(table, family, id)) throw std::runtime_error("incompatible Arcane pack: " + pack.file.string());
    slot.table = table;
    return table;
}
} // namespace arcane
#endif // ARCANE_DYNAMIC_PACKS
