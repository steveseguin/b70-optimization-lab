// Linux host-only fault injection. From shared/:
// g++ -std=c++20 -pthread test_mapped_file_pread.cpp -Wl,--wrap=pread -o /tmp/test_mapped_file_pread
// /tmp/test_mapped_file_pread
#include "platform.hpp"

#include <array>
#include <cassert>
#include <cerrno>
#include <cstring>

namespace {
enum class Scenario { interrupted, io_error, eof };
int fixture_fd = -1;
Scenario scenario = Scenario::interrupted;
size_t calls = 0;
}

extern "C" ssize_t __real_pread(int, void*, size_t, off_t);

extern "C" ssize_t __wrap_pread(int fd, void* dst, size_t count, off_t off) {
    if (fd != fixture_fd) return __real_pread(fd, dst, count, off);
    const size_t call = calls++;
    if (scenario == Scenario::interrupted) {
        constexpr std::array<off_t, 4> offsets{2, 2, 4, 4};
        constexpr std::array<size_t, 4> counts{6, 6, 4, 4};
        assert(call < offsets.size() && off == offsets[call] && count == counts[call]);
        if (call == 0 || call == 2) {
            errno = EINTR;
            return -1;
        }
        if (call == 1) count = 2;
    } else if (scenario == Scenario::io_error) {
        assert(call == 0);
        errno = EIO;
        return -1;
    }
    return __real_pread(fd, dst, count, off);
}

int main() {
    char path[] = "/tmp/arcane-pread-test.XXXXXX";
    const int tmp = ::mkstemp(path);
    assert(tmp >= 0);
    const auto wrote = ::write(tmp, "0123456789", 10);
    assert(wrote == 10);
    ::close(tmp);

    const b70::MappedFile file(path);
    ::unlink(path);
    fixture_fd = file.fd;
    char data[] = "........";
    file.read_at(data + 1, 6, 2);
    assert(calls == 4 && std::strcmp(data, ".234567.") == 0);

    calls = 0;
    file.read_at(data, 0, 0);
    assert(calls == 0);

    const auto expect_failure = [&](Scenario s, size_t expected_calls, uint64_t off) {
        scenario = s;
        calls = 0;
        bool threw = false;
        try {
            file.read_at(data, 2, off);
        } catch (const std::runtime_error& e) {
            threw = std::strcmp(e.what(), "MappedFile::read_at failed") == 0;
        }
        assert(threw && calls == expected_calls);
    };
    expect_failure(Scenario::io_error, 1, 0);
    expect_failure(Scenario::eof, 2, 9); // A real one-byte read followed by real EOF.
}
