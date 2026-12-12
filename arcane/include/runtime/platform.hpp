#pragma once
// shared/platform.hpp — OS / host memory / timing / affinity seam shared across B70 Xe2 runtimes.
// Zero SYCL dependency: safe in both SYCL device compilation and plain host g++ (-DB70_SHARED_HOST_ONLY).
//
// Hardware safety contract (matches inkling2/src/device.hpp & tp_sync_opt.hpp):
//   - Ordinary pageable 4096-byte aligned host RAM ONLY (no sycl::malloc_host, no mlock).
//   - Bounded page-cache release via madvise(MADV_DONTNEED) + posix_fadvise(POSIX_FADV_DONTNEED).

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
  #if defined(__linux__) && !defined(__SYCL_DEVICE_ONLY__)
    #include <pthread.h>
    #include <sched.h>
    #define B70_SHARED_LINUX_AFFINITY 1
  #endif
#endif

namespace b70 {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline int env_int(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return std::atoi(v);
}

inline bool env_flag(const char* name, bool default_val = false) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return std::atoi(v) != 0;
}

// 4096-byte page-aligned ordinary pageable RAM (ZERO mlock / ZERO USM-host).
constexpr size_t PAGE_ALIGN_BYTES = 4096u;

template <typename T>
struct PageAlignedBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    PageAlignedBuffer() = default;
    ~PageAlignedBuffer() { reset(); }
    PageAlignedBuffer(const PageAlignedBuffer&) = delete;
    PageAlignedBuffer& operator=(const PageAlignedBuffer&) = delete;
    PageAlignedBuffer(PageAlignedBuffer&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    PageAlignedBuffer& operator=(PageAlignedBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void resize(size_t n) {
        constexpr size_t mask = PAGE_ALIGN_BYTES - 1u;
        if (n > (SIZE_MAX - mask) / sizeof(T)) throw std::bad_array_new_length();
        if (n == count && ptr) return;
        reset();
        if (n == 0) return;
        size_t bytes = n * sizeof(T);
        size_t padded = (bytes + mask) & ~mask;
        ptr = static_cast<T*>(::operator new(padded, std::align_val_t{PAGE_ALIGN_BYTES}));
        count = n;
    }

    void reset() noexcept {
        if (ptr) {
            ::operator delete(ptr, std::align_val_t{PAGE_ALIGN_BYTES});
            ptr = nullptr;
            count = 0;
        }
    }

    T* data() noexcept { return ptr; }
    const T* data() const noexcept { return ptr; }
    T& operator[](size_t i) noexcept { return ptr[i]; }
    const T& operator[](size_t i) const noexcept { return ptr[i]; }
};

// Graceful RAII Linux CPU pinning (no-op on non-Linux or restricted affinity masks).
struct ScopedThreadPin {
#ifdef B70_SHARED_LINUX_AFFINITY
    cpu_set_t prev_{};
    bool pinned_ = false;
    explicit ScopedThreadPin(int rank_idx) {
        if (rank_idx < 0) return;
        cpu_set_t avail;
        CPU_ZERO(&avail);
        if (pthread_getaffinity_np(pthread_self(), sizeof(avail), &avail) != 0) return;
        prev_ = avail;
        int seen = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &avail)) {
                if (seen == rank_idx) {
                    cpu_set_t one;
                    CPU_ZERO(&one);
                    CPU_SET(cpu, &one);
                    if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0) pinned_ = true;
                    return;
                }
                ++seen;
            }
        }
    }
    ~ScopedThreadPin() {
        if (pinned_) pthread_setaffinity_np(pthread_self(), sizeof(prev_), &prev_);
    }
#else
    explicit ScopedThreadPin(int) {}
#endif
    ScopedThreadPin(const ScopedThreadPin&) = delete;
    ScopedThreadPin& operator=(const ScopedThreadPin&) = delete;
};

struct MappedFile {
    std::string path;
    const uint8_t* data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = nullptr;
#else
    int fd = -1;
#endif

    explicit MappedFile(const std::string& p_in, bool random_access = false) : path(p_in) {
#ifdef _WIN32
        (void)random_access;
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Failed to open GGUF: " + path);
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart <= 0)
            throw std::runtime_error("Empty or unreadable GGUF: " + path);
        size = static_cast<size_t>(sz.QuadPart);
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) throw std::runtime_error("CreateFileMapping failed: " + path);
        void* p = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!p) throw std::runtime_error("MapViewOfFile failed: " + path);
        data = static_cast<const uint8_t*>(p);
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("Empty or unreadable GGUF: " + path);
        }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("mmap failed: " + path);
        }
        ::madvise(p, size, random_access ? MADV_RANDOM : MADV_SEQUENTIAL);
        if (random_access) {
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
        data = static_cast<const uint8_t*>(p);
#endif
    }

    void advise_random(const uint8_t* ptr, size_t len) const {
#ifndef _WIN32
        if (!data || !ptr || len == 0) return;
        size_t off = static_cast<size_t>(ptr - data);
        size_t p0 = off & ~size_t(4095);
        size_t p1 = (off + len + 4095) & ~size_t(4095);
        if (p1 > size) p1 = size;
        if (p1 > p0) {
            ::madvise(const_cast<uint8_t*>(data) + p0, p1 - p0, MADV_RANDOM);
        }
#else
        (void)ptr; (void)len;
#endif
    }

    void advise_willneed(const uint8_t* ptr, size_t len) const {
#ifndef _WIN32
        if (!data || !ptr || len == 0) return;
        size_t off = static_cast<size_t>(ptr - data);
        size_t p0 = off & ~size_t(4095);
        size_t p1 = (off + len + 4095) & ~size_t(4095);
        if (p1 > size) p1 = size;
        if (p1 > p0) {
            ::madvise(const_cast<uint8_t*>(data) + p0, p1 - p0, MADV_WILLNEED);
        }
#else
        (void)ptr; (void)len;
#endif
    }

    ~MappedFile() {
#ifdef _WIN32
        if (data) UnmapViewOfFile(data);
        if (hMap) CloseHandle(hMap);
        if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
#else
        if (data && size) ::munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) ::close(fd);
#endif
    }

    // Evict already-uploaded mmap & page-cache pages immediately (vital on 16 GiB hosts loading 14-28 GB GGUFs!)
    void release_pages(const uint8_t* ptr, size_t len) const {
#ifndef _WIN32
        if (!data || !ptr || len == 0) return;
        size_t off = static_cast<size_t>(ptr - data);
        size_t p0 = off & ~size_t(4095);
        size_t p1 = (off + len) & ~size_t(4095);
        if (p1 > p0) {
            ::madvise(const_cast<uint8_t*>(data) + p0, p1 - p0, MADV_DONTNEED);
            if (fd >= 0) ::posix_fadvise(fd, static_cast<off_t>(p0), static_cast<off_t>(p1 - p0), POSIX_FADV_DONTNEED);
        }
#else
        (void)ptr; (void)len;
#endif
    }

#ifndef _WIN32
    // Direct pread helper matching inkling2/src/gguf.hpp (zero mmap page-cache / mmap_lock / PTE contention)
    void read_at(void* dst, size_t n, uint64_t off) const {
        uint8_t* d = static_cast<uint8_t*>(dst);
        while (n) {
            ssize_t g = ::pread(fd, d, n, static_cast<off_t>(off));
            if (g < 0 && errno == EINTR) continue; // No bytes consumed; retry the same range.
            if (g <= 0) throw std::runtime_error("MappedFile::read_at failed");
            d += g; n -= static_cast<size_t>(g); off += static_cast<uint64_t>(g);
        }
    }

    // Lockless async page-cache readahead on fd (zero mmap_lock / zero PTE allocation!)
    void advise_fd_willneed(uint64_t off, size_t len) const noexcept {
        if (fd < 0 || len == 0 || off >= size) return;
        const uint64_t p0 = off & ~uint64_t(4095u);
        uint64_t p1 = (off + len + 4095u) & ~uint64_t(4095u);
        if (p1 > size) p1 = size;
        if (p1 > p0) {
            (void)::posix_fadvise(fd, static_cast<off_t>(p0), static_cast<off_t>(p1 - p0), POSIX_FADV_WILLNEED);
        }
    }
#else
    void advise_fd_willneed(uint64_t, size_t) const noexcept {}
#endif

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
};

} // namespace b70
