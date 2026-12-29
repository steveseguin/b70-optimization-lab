#pragma once
#include <filesystem>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

inline std::string voice_test_temp(const char* prefix) {
    const auto base = std::filesystem::temp_directory_path() / prefix;
#ifdef _WIN32
    std::string root = base.string() + std::to_string(::_getpid()) + "_";
    for (unsigned i = 0; i < 1024; ++i) {
        auto path = root + std::to_string(i);
        if (std::filesystem::create_directory(path)) return path;
    }
    throw std::runtime_error("cannot create temporary test directory");
#else
    auto path = base.string() + "XXXXXX";
    if (!::mkdtemp(path.data())) throw std::runtime_error("mkdtemp failed");
    return path;
#endif
}
