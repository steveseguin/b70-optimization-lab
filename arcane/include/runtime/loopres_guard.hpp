#pragma once
// Issue #524: Fail-closed refusal guard for LoopRes / Sabi-Noema checkpoints.
// Running a repeated-middle-layer checkpoint once silently degrades output.
// Host-only and SYCL-free so engine.hpp and b70_engine.cpp stay GPU-TU-clean.
#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace b70::loopres_guard {

inline std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return out;
}

inline bool is_native_loop_arch(std::string_view arch) {
    const std::string low = ascii_lower(arch);
    return low == "inkling2" || low == "inkling2_loop";
}

inline bool is_loopres_key(std::string_view key) {
    const std::string low = ascii_lower(key);
    static constexpr std::array<std::string_view, 6> kNeedles = {
        "loopres", "loop_res", "num_loop_passes", "loop_layers", "loop_start_layer", "loop_end_layer"};
    for (std::string_view n : kNeedles)
        if (low.find(n) != std::string::npos) return true;
    return false;
}

inline bool is_loopres_value(std::string_view val) {
    const std::string low = ascii_lower(val);
    static constexpr std::array<std::string_view, 4> kNeedles = {
        "loopres", "loop_res", "sabi-noema", "sabi_noema"};
    for (std::string_view n : kNeedles)
        if (low.find(n) != std::string::npos) return true;
    return false;
}

inline bool is_loopres_tensor(std::string_view name) {
    const std::string low = ascii_lower(name);
    if (low == "loop_res_query.weight" || low == "loop_kv_res_query.weight") return false;
    return low.find("loopres") != std::string::npos || low.find("loop_res") != std::string::npos;
}

inline bool is_identity_meta_key(std::string_view key) {
    return key == "general.architecture" || key == "general.name" || key == "general.basename" ||
           key == "general.finetune" || key == "general.description" || key == "general.repo_url";
}

[[noreturn]] inline void refuse(std::string_view reason) {
    throw std::invalid_argument(
        "Unsupported LoopRes checkpoint refused (Issue #524): " + std::string(reason) +
        ". Double-pass LoopRes execution is not implemented in Arcane; refusing to load rather than silently skipping the second pass.");
}

inline void check_sibling_adapter(const std::filesystem::path& base_dir) {
    const std::filesystem::path dir = base_dir.empty() ? std::filesystem::path(".") : base_dir;
    std::error_code ec;
    const auto adapter = dir / "loopres_adapter";
    if (std::filesystem::exists(adapter, ec) && !ec)
        refuse("found loopres_adapter at " + adapter.string());
}

inline void check_safetensors_dir(const std::string& dir_path) {
    const std::filesystem::path dir(dir_path);
    const auto cfg_path = dir / "config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_path, ec) && !ec) {
        std::ifstream f(cfg_path, std::ios::binary);
        const uintmax_t fsz = std::filesystem::file_size(cfg_path, ec);
        if (f && !ec && fsz <= (16ull << 20)) {
            std::string text(static_cast<size_t>(fsz), '\0');
            if (!fsz || f.read(text.data(), static_cast<std::streamsize>(fsz))) {
                const std::string low = ascii_lower(text);
                if (low.find("\"model_type\"") != std::string::npos &&
                    (low.find("\"inkling2\"") != std::string::npos ||
                     low.find("\"inkling2_loop\"") != std::string::npos))
                    return;
                check_sibling_adapter(dir);
                static constexpr std::array<std::string_view, 8> kMarkers = {
                    "loopres", "loopres_adapter", "num_loop_passes", "loop_layers",
                    "loop_start_layer", "loop_end_layer", "sabi_noema", "sabi-noema"};
                for (std::string_view m : kMarkers) {
                    if (low.find(m) != std::string::npos)
                        refuse("matched '" + std::string(m) + "' in " + cfg_path.string());
                }
                return;
            }
        }
    }
    check_sibling_adapter(dir);
}

inline void check_gguf(const GGUFFile& gguf, const std::string& gguf_path) {
    if (auto it = gguf.meta_s.find("general.architecture");
        it != gguf.meta_s.end() && is_native_loop_arch(it->second))
        return;
    if (!gguf_path.empty()) check_sibling_adapter(std::filesystem::path(gguf_path).parent_path());
    auto scan_keys = [](const auto& map) {
        for (const auto& [k, v] : map) {
            (void)v;
            if (is_loopres_key(k)) refuse("found GGUF metadata key '" + k + "'");
        }
    };
    scan_keys(gguf.meta_i);
    scan_keys(gguf.meta_f);
    scan_keys(gguf.meta_s);
    scan_keys(gguf.meta_ia);
    scan_keys(gguf.meta_sa);
    for (const char* name_key : {"general.architecture", "general.name", "general.basename",
                                 "general.finetune", "general.description", "general.repo_url"}) {
        auto it = gguf.meta_s.find(name_key);
        if (it != gguf.meta_s.end() && is_loopres_value(it->second))
            refuse(std::string("found LoopRes/Sabi-Noema marker in ") + name_key + "='" + it->second + "'");
    }
    for (const auto& [name, info] : gguf.tensors) {
        (void)info;
        if (is_loopres_tensor(name)) refuse("found LoopRes tensor '" + name + "'");
    }
}

inline void check_gguf_header_file(const std::string& path) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) {
        check_sibling_adapter(std::filesystem::path(path).parent_path());
        return;
    }
    auto rd_u32 = [&](uint32_t& v) { return bool(f.read(reinterpret_cast<char*>(&v), 4)); };
    auto rd_u64 = [&](uint64_t& v) { return bool(f.read(reinterpret_cast<char*>(&v), 8)); };
    auto rd_str = [&](std::string& s) {
        uint64_t n = 0;
        if (!rd_u64(n) || n > (1ull << 24)) return false;
        s.resize(static_cast<size_t>(n));
        return n == 0 || bool(f.read(s.data(), static_cast<std::streamsize>(n)));
    };
    auto skip_bytes = [&](uint64_t n) {
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return bool(f);
    };
    auto scalar_size = [](uint32_t t) -> uint64_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](auto&& self, uint32_t t, int depth = 0) -> bool {
        if (depth > 8) return false;
        if (t == 8) {
            uint64_t n = 0;
            return rd_u64(n) && n <= (1ull << 28) && skip_bytes(n);
        }
        if (t == 9) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!rd_u32(et) || !rd_u64(cnt) || cnt > (1ull << 24)) return false;
            if (et == 8 || et == 9) {
                for (uint64_t i = 0; i < cnt; ++i)
                    if (!self(self, et, depth + 1)) return false;
                return true;
            }
            const uint64_t es = scalar_size(et);
            if (!es || cnt > (1ull << 30) / es) return false;
            return skip_bytes(cnt * es);
        }
        const uint64_t es = scalar_size(t);
        return es > 0 && skip_bytes(es);
    };

    char magic[4]{};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!f.read(magic, 4) || std::string_view(magic, 4) != "GGUF" ||
        !rd_u32(version) || (version != 2 && version != 3) ||
        !rd_u64(n_tensors) || !rd_u64(n_kv) || n_tensors > (1ull << 20) || n_kv > (1ull << 20)) {
        check_sibling_adapter(std::filesystem::path(path).parent_path());
        return;
    }
    std::string key, val, pending_reason;
    bool kv_complete = true;
    for (uint64_t i = 0; i < n_kv; ++i) {
        if (!rd_str(key)) { kv_complete = false; break; }
        uint32_t vtype = 0;
        if (!rd_u32(vtype)) { kv_complete = false; break; }
        if (pending_reason.empty() && is_loopres_key(key))
            pending_reason = "found GGUF metadata key '" + key + "'";
        if (vtype == 8 && is_identity_meta_key(key)) {
            if (!rd_str(val)) { kv_complete = false; break; }
            if (key == "general.architecture" && is_native_loop_arch(val)) return;
            if (pending_reason.empty() && is_loopres_value(val))
                pending_reason = "found LoopRes/Sabi-Noema marker in " + key + "='" + val + "'";
        } else {
            if (!skip_val(skip_val, vtype, 0)) { kv_complete = false; break; }
        }
    }
    check_sibling_adapter(std::filesystem::path(path).parent_path());
    if (!pending_reason.empty()) refuse(pending_reason);
    if (!kv_complete) return;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint32_t nd = 0, tt = 0;
        uint64_t off = 0;
        if (!rd_str(key) || !rd_u32(nd) || nd > 8) return;
        if (is_loopres_tensor(key)) refuse("found LoopRes tensor '" + key + "'");
        if (!skip_bytes(uint64_t(nd) * 8) || !rd_u32(tt) || !rd_u64(off)) return;
    }
}

inline void check_path_pre_dispatch(const std::string& model_path) {
    if (model_path.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(model_path, ec) || ec) return;
    if (std::filesystem::is_directory(model_path, ec) && !ec) {
        check_safetensors_dir(model_path);
    } else {
        check_gguf_header_file(model_path);
    }
}

} // namespace b70::loopres_guard
