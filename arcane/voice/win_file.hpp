#pragma once
// Native Windows position-independent file reads. One event per read, so
// parallel TensorViews never share a file position or completion event.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace arcane::voice::win {
struct Handle {
    HANDLE fd = INVALID_HANDLE_VALUE;
    explicit Handle(HANDLE h = INVALID_HANDLE_VALUE) noexcept : fd(h) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { if (fd && fd != INVALID_HANDLE_VALUE) ::CloseHandle(fd); }
};

inline uint64_t open_regular(Handle& file, const std::string& path, bool private_file = false) {
    const DWORD flags = FILE_FLAG_OVERLAPPED | (private_file ? FILE_FLAG_OPEN_REPARSE_POINT : 0);
    file.fd = ::CreateFileW(std::filesystem::path(path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, flags, nullptr);
    BY_HANDLE_FILE_INFORMATION info{};
    if (file.fd == INVALID_HANDLE_VALUE || ::GetFileType(file.fd) != FILE_TYPE_DISK ||
        !::GetFileInformationByHandle(file.fd, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
        (private_file && (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))) {
        throw std::runtime_error("cannot open regular file: " + path);
    }
    return (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
}

inline void pread_exact(HANDLE fd, void* dst, size_t n, uint64_t offset) {
    if (!n) return;
    Handle event(::CreateEventW(nullptr, TRUE, FALSE, nullptr));
    if (!event.fd) throw std::runtime_error("failed to create file read event");
    auto* out = static_cast<uint8_t*>(dst);
    while (n) {
        OVERLAPPED op{};
        op.Offset = static_cast<DWORD>(offset);
        op.OffsetHigh = static_cast<DWORD>(offset >> 32);
        op.hEvent = event.fd;
        const auto want = static_cast<DWORD>(std::min<size_t>(n, 16u << 20));
        DWORD got = 0;
        if ((!::ReadFile(fd, out, want, nullptr, &op) && ::GetLastError() != ERROR_IO_PENDING) ||
            !::GetOverlappedResult(fd, &op, &got, TRUE) || !got) {
            throw std::runtime_error("ReadFile failed or hit unexpected EOF");
        }
        n -= got;
        out += got;
        offset += got;
    }
}
} // namespace arcane::voice::win
