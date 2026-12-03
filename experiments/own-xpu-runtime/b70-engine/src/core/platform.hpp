#pragma once
// core/platform.hpp — Minimal OS abstraction (Linux mmap + page eviction / Windows CreateFileMapping seam).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace b70 {

struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
#if defined(_WIN32)
    HANDLE fh = INVALID_HANDLE_VALUE;
    HANDLE mh = nullptr;
#else
    int fd = -1;
#endif

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    explicit MappedFile(const std::string& path) { open(path); }
    ~MappedFile() { close(); }

    void open(const std::string& path) {
        close();
#if defined(_WIN32)
        fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh == INVALID_HANDLE_VALUE) throw std::runtime_error("Failed to open file: " + path);
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) { close(); throw std::runtime_error("Empty/unreadable file: " + path); }
        size = static_cast<size_t>(sz.QuadPart);
        mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) { close(); throw std::runtime_error("CreateFileMapping failed: " + path); }
        void* p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!p) { close(); throw std::runtime_error("MapViewOfFile failed: " + path); }
        data = static_cast<const uint8_t*>(p);
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open file: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(); throw std::runtime_error("Empty/unreadable file: " + path); }
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close(); throw std::runtime_error("mmap failed: " + path); }
        madvise(p, size, MADV_SEQUENTIAL);
        data = static_cast<const uint8_t*>(p);
#endif
    }

    void release_pages(const uint8_t* ptr, size_t len) const {
#if !defined(_WIN32)
        if (!data || !ptr || len == 0) return;
        size_t off = static_cast<size_t>(ptr - data);
        if (off >= size) return;
        if (off + len > size) len = size - off;
        const size_t ps = 4096;
        size_t a0 = off & ~(ps - 1);
        size_t a1 = (off + len + ps - 1) & ~(ps - 1);
        if (a1 > size) a1 = size;
        if (a1 > a0) {
            madvise(const_cast<uint8_t*>(data) + a0, a1 - a0, MADV_DONTNEED);
            if (fd >= 0) posix_fadvise(fd, static_cast<off_t>(a0), static_cast<off_t>(a1 - a0), POSIX_FADV_DONTNEED);
        }
#else
        (void)ptr; (void)len;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (data) { UnmapViewOfFile(data); data = nullptr; }
        if (mh) { CloseHandle(mh); mh = nullptr; }
        if (fh != INVALID_HANDLE_VALUE) { CloseHandle(fh); fh = INVALID_HANDLE_VALUE; }
#else
        if (data) { munmap(const_cast<uint8_t*>(data), size); data = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0;
    }
};

inline std::string env_str(const char* name, const char* fallback = "") {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string(fallback);
}

inline int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}

} // namespace b70
